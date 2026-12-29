"""Per-burst features for classification.

For every complete burst in every processed capture:
    freq_offset_hz  measured burst centre frequency minus the 433.92 MHz target
    rise_time_s     10%-90% rise of the envelope at turn-on
    amp_mean        mean envelope while "on" (absolute, cu8-scaled units)
    amp_cv          envelope std / mean while "on" (scale-free)
    on_fraction     fraction of the burst the envelope is "on"

Labels (device, button, session) come from the raw .json metadata, the source of truth; burst
edges and channels come from the process summaries.

Run after `uv run process`:
    uv run features
"""

import argparse
from pathlib import Path

import numpy as np
from pydantic import BaseModel

from rf_emitter.bursts import Burst, channel_envelope, sustained_runs
from rf_emitter.capture import DATA_ROOT, load_metadata
from rf_emitter.iq import load_cu8
from rf_emitter.process import INTERIM_ROOT, PROCESSOR_VERSION, CaptureSummary

FEATURES_PATH = Path("data/processed/features.jsonl")
FEATURE_NAMES = ["freq_offset_hz", "rise_time_s", "amp_mean", "amp_cv", "on_fraction"]
# One smoothing length for every burst, so features are comparable across channels.
# 8 samples (~4 us) passes +-110 kHz: wide enough for both FSK tones and OOK edges.
# Rise times much shorter than this can't be resolved.
FEATURE_SMOOTH = 8
# Samples before the detected start, so the rise is measured from the noise floor.
PRE_START_S = 100e-6
# The "steady" on-level is the median envelope over this long after the start.
# Shorter than the remote's shortest OOK pulse (~250 us), so it stays inside one pulse.
STEADY_S = 200e-6
# "On" = envelope above this fraction of the burst's typical peak.
ON_FRACTION_OF_PEAK = 0.5


class BurstFeatures(BaseModel):
    capture: str
    session: str
    device: str  # label for "which transmitter"
    button: str | None  # label for "which button"; None if not recorded
    burst_index: int  # position among the capture's bursts, for tracing back
    channel_hz: float
    freq_offset_hz: float
    rise_time_s: float
    amp_mean: float
    amp_cv: float
    on_fraction: float

    def vector(self) -> list[float]:
        return [getattr(self, name) for name in FEATURE_NAMES]


def baseband(iq: np.ndarray, offset_hz: float, sample_rate_hz: float) -> np.ndarray:
    """Shift offset_hz to 0 Hz and smooth with the fixed feature filter."""
    t = np.arange(iq.size) / sample_rate_hz
    shifted = iq * np.exp(-2j * np.pi * offset_hz * t).astype(np.complex64)
    return np.convolve(shifted, np.ones(FEATURE_SMOOTH) / FEATURE_SMOOTH, mode="same")


def centre_offset_hz(bb: np.ndarray, sample_rate_hz: float) -> float:
    """Mean instantaneous frequency while the signal is on.

    For OOK that is the carrier; for balanced FSK (e.g. Manchester) it is midway
    between the tones. Phase change per sample -> Hz.
    """
    env = np.abs(bb)
    on = env[1:] > ON_FRACTION_OF_PEAK * np.percentile(env, 99)
    inst = np.angle(bb[1:] * np.conj(bb[:-1])) * sample_rate_hz / (2 * np.pi)
    return float(inst[on].mean())


def rise_time_s(env: np.ndarray, start: int, sample_rate_hz: float) -> float:
    """10%-90% rise time at turn-on. env[:start] is noise, start is the detected edge."""
    noise = float(np.median(env[: max(1, start // 2)]))
    window = env[start : start + round(STEADY_S * sample_rate_hz)]
    # Median of the "on" samples only: for OOK the window can be mostly gap, and a plain
    # median would then sit at the noise floor and swap the 10% and 90% levels.
    steady = float(np.median(window[window > ON_FRACTION_OF_PEAK * window.max()]))
    span = steady - noise

    def first_sustained(level: float) -> int:
        runs = sustained_runs(env, noise + level * span, FEATURE_SMOOTH)
        return runs[0][0] if runs else start

    return (first_sustained(0.9) - first_sustained(0.1)) / sample_rate_hz


def amplitude_stats(env: np.ndarray) -> tuple[float, float, float]:
    """(mean, coefficient of variation, on fraction) of the envelope within the burst."""
    on = env > ON_FRACTION_OF_PEAK * np.percentile(env, 99)
    level = env[on]
    return float(level.mean()), float(level.std() / level.mean()), float(on.mean())


def burst_features(
    iq: np.ndarray, burst: Burst, center_hz: float, target_hz: float, sample_rate_hz: float
) -> dict[str, float]:
    pre = min(burst.start_sample, round(PRE_START_S * sample_rate_hz))
    segment = iq[burst.start_sample - pre : burst.end_sample]
    bb = baseband(segment, burst.channel_hz - center_hz, sample_rate_hz)
    env = np.abs(bb)
    inside = bb[pre:]
    amp_mean, amp_cv, on_fraction = amplitude_stats(env[pre:])
    return {
        "channel_hz": burst.channel_hz,
        "freq_offset_hz": burst.channel_hz + centre_offset_hz(inside, sample_rate_hz) - target_hz,
        "rise_time_s": rise_time_s(env, pre, sample_rate_hz),
        "amp_mean": amp_mean,
        "amp_cv": amp_cv,
        "on_fraction": on_fraction,
    }


def capture_features(summary: CaptureSummary, raw_root: Path) -> list[BurstFeatures]:
    # Captures live at <raw_root>/<session folder>/<name>.cu8.
    cu8 = raw_root / Path(summary.capture).parent.name / Path(summary.capture).name
    meta = load_metadata(cu8.with_suffix(".json"))
    iq = load_cu8(cu8)
    return [
        BurstFeatures(
            capture=summary.capture,
            session=meta.session,
            device=meta.device,
            button=meta.button,
            burst_index=i,
            **burst_features(
                iq, burst, meta.center_freq_hz, meta.target_freq_hz, meta.sample_rate_hz
            ),
        )
        for i, burst in enumerate(summary.bursts)
        if not (burst.cut_at_start or burst.cut_at_end)  # cut bursts lack a real edge
    ]


def load_summaries(interim_root: Path) -> list[CaptureSummary]:
    summaries = []
    for path in sorted(interim_root.glob("*/*.summary.json")):
        summary = CaptureSummary.model_validate_json(path.read_text(encoding="utf-8"))
        if summary.processor_version != PROCESSOR_VERSION:
            raise SystemExit(f"{path} is out of date: run `uv run process` first")
        summaries.append(summary)
    return summaries


def write_features(rows: list[BurstFeatures], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(r.model_dump_json() + "\n" for r in rows), encoding="utf-8")


def load_features(path: Path) -> list[BurstFeatures]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [BurstFeatures.model_validate_json(line) for line in lines if line]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Extract per-burst features from processed captures.")
    p.add_argument("--raw-root", type=Path, default=DATA_ROOT)
    p.add_argument("--interim-root", type=Path, default=INTERIM_ROOT)
    p.add_argument("--out", type=Path, default=FEATURES_PATH)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    rows = [
        row
        for summary in load_summaries(args.interim_root)
        for row in capture_features(summary, args.raw_root)
    ]
    write_features(rows, args.out)
    print(f"{len(rows)} bursts -> {args.out}")
    for device in sorted({r.device for r in rows}):
        mine = np.array([r.vector() for r in rows if r.device == device])
        print(f"  {device} ({len(mine)} bursts), median per feature:")
        for name, value in zip(FEATURE_NAMES, np.median(mine, axis=0)):
            print(f"    {name:15s} {value:.4g}")


if __name__ == "__main__":
    main()
