"""Summarise and plot every capture in data/raw that hasn't been processed yet.

Raw captures are never modified; results go to data/interim/<session>/:
    <stem>.summary.json   label metadata + summary statistics
    <stem>.html           Plotly spectrogram
A capture counts as processed once both files exist and the summary was written by the
current PROCESSOR_VERSION, so re-running only picks up new captures, or every capture
after a version bump (use --force to redo everything).

Run with
    uv run process
"""

import argparse
import json
from pathlib import Path

import numpy as np
from pydantic import BaseModel

from rf_emitter.capture import DATA_ROOT, CaptureMetadata, load_metadata
from rf_emitter.iq import IQSummary, cu8_to_complex, load_cu8_raw, summarise
from rf_emitter.spectrogram import (
    DEFAULT_MAX_COLUMNS,
    frequency_axis_hz,
    make_figure,
    max_pool_frames,
    stft_power_db,
)

INTERIM_ROOT = Path("data/interim")
# Bump when the outputs change; summaries from older versions are then redone.
PROCESSOR_VERSION = 3
NFFT = 1024  # 2 kHz bins, 0.5 ms frames at 2.048 MS/s
# Ignore the receiver's DC spike at the tuned centre.
DC_EXCLUDE_HZ = 10e3
# How far a bin must rise above its own median to count as signal. Pure noise peaks
# around 14 dB over ~1e7 bin-frames, so 20 dB leaves a margin.
ACTIVE_THRESHOLD_DB = 20.0
# Hot bins closer than this are one channel, so both tones of an FSK pair merge.
CHANNEL_MERGE_HZ = 50e3
# A bin must be hot for this long in total to belong to a channel. Transmitters splatter
# across hundreds of kHz for ~1 ms at key-on; without this, a dozen presses' transients
# bridge separate channels into one.
MIN_CHANNEL_S = 20e-3


class Channel(BaseModel):
    center_hz: float  # power-weighted centre: midway between the tones for FSK
    offset_from_target_hz: float
    bandwidth_hz: float  # span of bins above threshold; coarse, NFFT-bin resolution
    peak_above_floor_db: float
    active_s: float  # total time the channel was above threshold


class CaptureSummary(BaseModel):
    processor_version: int
    capture: str  # path to the .cu8, relative to the repo
    metadata: CaptureMetadata
    iq: IQSummary
    channels: list[Channel]  # every frequency with signal, anywhere in the band
    peak_above_floor_db: float  # strongest non-DC excursion; ~14 dB means noise only
    # Signal in the first/last frame: a burst is probably cut off at that edge.
    signal_at_start: bool
    signal_at_end: bool


def summary_path(capture: Path, raw_root: Path, interim_root: Path) -> Path:
    """data/raw/s00/x.cu8 -> data/interim/s00/x.summary.json"""
    relative = capture.relative_to(raw_root)
    return (interim_root / relative).with_suffix(".summary.json")


def plot_path(capture: Path, raw_root: Path, interim_root: Path) -> Path:
    """data/raw/s00/x.cu8 -> data/interim/s00/x.html"""
    relative = capture.relative_to(raw_root)
    return (interim_root / relative).with_suffix(".html")


def summary_version(path: Path) -> int | None:
    """processor_version of a summary file, or None if it is missing or unreadable."""
    try:
        return json.loads(path.read_text(encoding="utf-8")).get("processor_version")
    except (OSError, ValueError, AttributeError):
        return None


def is_processed(capture: Path, raw_root: Path, interim_root: Path) -> bool:
    return (
        summary_version(summary_path(capture, raw_root, interim_root)) == PROCESSOR_VERSION
        and plot_path(capture, raw_root, interim_root).exists()
    )


def find_unprocessed(raw_root: Path, interim_root: Path, force: bool = False) -> list[Path]:
    """Captures with metadata alongside and (unless force) missing or stale outputs."""
    captures = sorted(p for p in raw_root.glob("*/*.cu8") if p.with_suffix(".json").exists())
    if force:
        return captures
    return [p for p in captures if not is_processed(p, raw_root, interim_root)]


def excess_db(power_db: np.ndarray) -> np.ndarray:
    """Power relative to each bin's median over time.

    The median is the bin's noise floor as long as signal is present less than half
    the time. Measuring each bin against itself also cancels the receiver's uneven
    response across the band.
    """
    return power_db - np.median(power_db, axis=0)


def non_dc_bins(freqs_hz: np.ndarray, center_hz: float) -> np.ndarray:
    return np.abs(freqs_hz - center_hz) > DC_EXCLUDE_HZ


def group_bins(mask: np.ndarray, max_gap: int) -> list[tuple[int, int]]:
    """Inclusive (first, last) index ranges of True runs, joining runs whose gap <= max_gap."""
    groups: list[tuple[int, int]] = []
    for i in np.flatnonzero(mask):
        if groups and i - groups[-1][1] <= max_gap + 1:
            groups[-1] = (groups[-1][0], int(i))
        else:
            groups.append((int(i), int(i)))
    return groups


def measure_channel(
    excess: np.ndarray, freqs_hz: np.ndarray, first: int, last: int, frame_s: float, target_hz: float
) -> Channel:
    band = excess[:, first : last + 1]
    active = band.max(axis=1) > ACTIVE_THRESHOLD_DB
    # Weight each bin by its average linear power above the floor while the channel is on.
    weights = np.clip(10 ** (band[active] / 10) - 1, 0, None).mean(axis=0)
    center = float(np.sum(weights * freqs_hz[first : last + 1]) / np.sum(weights))
    bin_hz = float(freqs_hz[1] - freqs_hz[0])
    return Channel(
        center_hz=center,
        offset_from_target_hz=center - target_hz,
        bandwidth_hz=float(freqs_hz[last] - freqs_hz[first]) + bin_hz,
        peak_above_floor_db=float(band.max()),
        active_s=float(active.sum() * frame_s),
    )


def find_channels(
    excess: np.ndarray, freqs_hz: np.ndarray, center_hz: float, frame_s: float, target_hz: float
) -> list[Channel]:
    hot_s = (excess > ACTIVE_THRESHOLD_DB).sum(axis=0) * frame_s
    sustained = (hot_s >= MIN_CHANNEL_S) & non_dc_bins(freqs_hz, center_hz)
    bin_hz = freqs_hz[1] - freqs_hz[0]
    groups = group_bins(sustained, max_gap=round(CHANNEL_MERGE_HZ / bin_hz))
    return [measure_channel(excess, freqs_hz, a, b, frame_s, target_hz) for a, b in groups]


def edge_activity(excess: np.ndarray, freqs_hz: np.ndarray, center_hz: float) -> tuple[bool, bool]:
    """Whether the first and last frames contain signal (outside the DC spike)."""
    frame_peak = excess[:, non_dc_bins(freqs_hz, center_hz)].max(axis=1)
    return bool(frame_peak[0] > ACTIVE_THRESHOLD_DB), bool(frame_peak[-1] > ACTIVE_THRESHOLD_DB)


def summarise_capture(
    capture: Path, meta: CaptureMetadata, raw: np.ndarray, power_db: np.ndarray
) -> CaptureSummary:
    freqs_hz = frequency_axis_hz(NFFT, meta.sample_rate_hz, meta.center_freq_hz)
    excess = excess_db(power_db)
    frame_s = NFFT / meta.sample_rate_hz
    at_start, at_end = edge_activity(excess, freqs_hz, meta.center_freq_hz)

    # Burst detection goes here once it exists: add the bursts to the summary
    # and bump PROCESSOR_VERSION.
    return CaptureSummary(
        processor_version=PROCESSOR_VERSION,
        capture=capture.as_posix(),
        metadata=meta,
        iq=summarise(raw),
        channels=find_channels(
            excess, freqs_hz, meta.center_freq_hz, frame_s, meta.target_freq_hz
        ),
        peak_above_floor_db=float(excess[:, non_dc_bins(freqs_hz, meta.center_freq_hz)].max()),
        signal_at_start=at_start,
        signal_at_end=at_end,
    )


def write_spectrogram(power_db: np.ndarray, meta: CaptureMetadata, path: Path) -> None:
    pooled_db, factor = max_pool_frames(power_db, DEFAULT_MAX_COLUMNS)
    freqs_hz = frequency_axis_hz(NFFT, meta.sample_rate_hz, meta.center_freq_hz)
    column_s = factor * NFFT / meta.sample_rate_hz
    path.parent.mkdir(parents=True, exist_ok=True)
    make_figure(pooled_db, freqs_hz, column_s, meta).write_html(path)


def write_summary(summary: CaptureSummary, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(summary.model_dump_json(indent=2), encoding="utf-8")


def process_capture(capture: Path, raw_root: Path, interim_root: Path) -> CaptureSummary:
    """Write the spectrogram and summary for one capture. The STFT is computed once for both."""
    meta = load_metadata(capture.with_suffix(".json"))
    raw = load_cu8_raw(capture)
    power_db = stft_power_db(cu8_to_complex(raw), NFFT)

    summary = summarise_capture(capture, meta, raw, power_db)
    write_spectrogram(power_db, meta, plot_path(capture, raw_root, interim_root))
    # Summary last: it marks the capture as done, so a crash mid-plot gets retried.
    write_summary(summary, summary_path(capture, raw_root, interim_root))
    return summary


def describe(summary: CaptureSummary) -> str:
    """One line per capture for the console."""
    channels = ", ".join(
        f"{c.center_hz / 1e6:.4f} MHz ({c.peak_above_floor_db:.0f} dB, {c.active_s:.2f} s)"
        for c in summary.channels
    ) or "no signal"
    edges = [
        name
        for name, cut in [("start", summary.signal_at_start), ("end", summary.signal_at_end)]
        if cut
    ]
    warning = f"; signal at {' and '.join(edges)} (burst cut off?)" if edges else ""
    return (
        f"{summary.metadata.device}: {channels}; "
        f"clipped {summary.iq.clip_fraction:.2%}{warning}"
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Summarise captures that have not been processed.")
    p.add_argument("--raw-root", type=Path, default=DATA_ROOT)
    p.add_argument("--interim-root", type=Path, default=INTERIM_ROOT)
    p.add_argument("--force", action="store_true", help="reprocess captures that have summaries")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    todo = find_unprocessed(args.raw_root, args.interim_root, args.force)
    print(f"{len(todo)} capture(s) to process")

    failed = 0
    for capture in todo:
        try:
            summary = process_capture(capture, args.raw_root, args.interim_root)
        # Unreadable file or invalid metadata (pydantic's ValidationError is a ValueError).
        except (OSError, ValueError) as exc:
            failed += 1
            print(f"FAILED {capture}: {exc}")
            continue
        print(f"{capture.name}: {describe(summary)}")

    print(f"done: {len(todo) - failed} processed, {failed} failed")


if __name__ == "__main__":
    main()
