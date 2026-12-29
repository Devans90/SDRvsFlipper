"""Record IQ from the RTL-SDR with rtl_sdr and save Pydantic metadata alongside.

Receive only: rtl_sdr cannot transmit.

Run with e.g.
    uv run capture --device garage_a --session s01 --distance 1.0 --gain 20 --seconds 5
    uv run capture --device yaris_fob --button unlock --session s02 --distance 1.0 --gain 10.7 --seconds 15
"""

import argparse
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from rf_emitter.iq import load_cu8_raw, summarise

TARGET_FREQ_HZ = 433.92e6
# Tune below the target so the remote sits at +offset, clear of the DC spike
# the receiver puts at the centre frequency.
DEFAULT_OFFSET_HZ = 300e3
# Comfortably wider than a 433 MHz remote, and reliable over USB without drops.
DEFAULT_SAMPLE_RATE_HZ = 2.048e6
RECEIVER = "NESDR SMArt v5"
DATA_ROOT = Path("data/raw")

SafeName = Annotated[str, Field(pattern=r"^[A-Za-z0-9_-]+$")]  # safe in file paths


class CaptureMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    device: SafeName  # the hardware that transmitted: the label for fingerprinting
    session: SafeName  # recording session: the unit for train/test splits
    # Which button was pressed (e.g. lock, unlock): the label for button classification.
    # None when unknown or not applicable, e.g. a Flipper replay.
    button: SafeName | None = None
    distance_m: float = Field(ge=0)
    gain_db: float = Field(gt=0)  # 0 means AGC in rtl_sdr; we always fix gain
    sample_rate_hz: float = Field(gt=0)
    center_freq_hz: float = Field(gt=0)
    target_freq_hz: float = Field(gt=0)
    duration_s: float = Field(gt=0)
    n_samples: int = Field(ge=0)  # actual complex samples in the file
    captured_at: datetime
    receiver: str = RECEIVER
    iq_format: Literal["cu8"] = "cu8"
    notes: str = ""


def center_freq_hz(target_hz: float, offset_hz: float) -> float:
    return target_hz - offset_hz


def n_samples_for(seconds: float, sample_rate_hz: float) -> int:
    return round(seconds * sample_rate_hz)


def rtl_sdr_command(
    out_path: Path, center_hz: float, sample_rate_hz: float, gain_db: float, n_samples: int
) -> list[str]:
    """Build the rtl_sdr argument list. -n counts complex samples (2 bytes each)."""
    return [
        "rtl_sdr",
        "-f", str(round(center_hz)),
        "-s", str(round(sample_rate_hz)),
        "-g", f"{gain_db:g}",
        "-n", str(n_samples),
        str(out_path),
    ]


def capture_paths(root: Path, session: str, device: str, captured_at: datetime) -> tuple[Path, Path]:
    stem = f"{device}_{captured_at:%Y%m%dT%H%M%SZ}"
    folder = root / session
    return folder / f"{stem}.cu8", folder / f"{stem}.json"


def save_metadata(meta: CaptureMetadata, path: Path) -> None:
    path.write_text(meta.model_dump_json(indent=2), encoding="utf-8")


def load_metadata(path: Path) -> CaptureMetadata:
    return CaptureMetadata.model_validate_json(path.read_text(encoding="utf-8"))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Record IQ at 433.92 MHz with rtl_sdr.")
    p.add_argument("--device", required=True, help="remote label, e.g. garage_a")
    p.add_argument("--session", required=True, help="recording session id, e.g. s01")
    p.add_argument("--button", help="button pressed, e.g. lock or unlock (one per capture)")
    p.add_argument("--distance", type=float, required=True, help="metres from antenna")
    p.add_argument("--gain", type=float, required=True, help="tuner gain in dB (fixed, no AGC)")
    p.add_argument("--seconds", type=float, default=5.0)
    p.add_argument("--sample-rate", type=float, default=DEFAULT_SAMPLE_RATE_HZ)
    p.add_argument("--offset", type=float, default=DEFAULT_OFFSET_HZ, help="Hz below target to tune")
    p.add_argument("--notes", default="")
    p.add_argument("--root", type=Path, default=DATA_ROOT)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if shutil.which("rtl_sdr") is None:
        sys.exit("rtl_sdr not found on PATH. Install the rtl-sdr tools first.")

    captured_at = datetime.now(UTC).replace(microsecond=0)
    cu8_path, json_path = capture_paths(args.root, args.session, args.device, captured_at)
    cu8_path.parent.mkdir(parents=True, exist_ok=True)

    center = center_freq_hz(TARGET_FREQ_HZ, args.offset)
    requested = n_samples_for(args.seconds, args.sample_rate)
    print(f"Recording {args.seconds:g} s at {center / 1e6:.3f} MHz -> {cu8_path}")
    subprocess.run(
        rtl_sdr_command(cu8_path, center, args.sample_rate, args.gain, requested), check=True
    )

    raw = load_cu8_raw(cu8_path)
    stats = summarise(raw)
    meta = CaptureMetadata(
        device=args.device,
        session=args.session,
        button=args.button,
        distance_m=args.distance,
        gain_db=args.gain,
        sample_rate_hz=args.sample_rate,
        center_freq_hz=center,
        target_freq_hz=TARGET_FREQ_HZ,
        duration_s=stats.n_samples / args.sample_rate,
        n_samples=stats.n_samples,
        captured_at=captured_at,
        notes=args.notes,
    )
    save_metadata(meta, json_path)

    print(f"Saved {json_path}")
    print(
        f"samples: {stats.n_samples} (requested {requested}), "
        f"mean |x|: {stats.mean_magnitude:.3f}, rms: {stats.rms:.3f}, "
        f"clipped: {stats.clip_fraction:.2%}"
    )
    if stats.n_samples < requested:
        print("WARNING: fewer samples than requested; capture was cut short.")
    if stats.clip_fraction > 0.001:
        print("WARNING: ADC clipping; lower --gain or move the remote further away.")


if __name__ == "__main__":
    main()
