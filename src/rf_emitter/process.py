"""Summarise and plot every capture in data/raw that hasn't been processed yet.

Raw captures are never modified; results go to data/interim/<session>/:
    <stem>.summary.json   label metadata, summary statistics, channels and bursts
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
import plotly.graph_objects as go
from pydantic import BaseModel

from rf_emitter.bursts import Burst, detect_bursts
from rf_emitter.capture import DATA_ROOT, CaptureMetadata, load_metadata
from rf_emitter.channels import Channel, excess_db, find_channels, non_dc_bins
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
PROCESSOR_VERSION = 6
NFFT = 1024  # 2 kHz bins, 0.5 ms frames at 2.048 MS/s
# Burst boxes on the spectrogram: white for complete bursts, dashed red for cut-off ones.
BURST_COLOR = "white"
CUT_BURST_COLOR = "red"


class CaptureSummary(BaseModel):
    processor_version: int
    capture: str  # path to the .cu8, relative to the repo
    metadata: CaptureMetadata
    iq: IQSummary
    channels: list[Channel]  # every frequency with signal, anywhere in the band
    peak_above_floor_db: float  # strongest non-DC excursion; ~14 dB means noise only
    bursts: list[Burst]  # in time order; sample indices into the .cu8's complex samples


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


def summarise_capture(
    capture: Path, meta: CaptureMetadata, raw: np.ndarray, iq: np.ndarray, power_db: np.ndarray
) -> CaptureSummary:
    fs, fc = meta.sample_rate_hz, meta.center_freq_hz
    freqs_hz = frequency_axis_hz(NFFT, fs, fc)
    excess = excess_db(power_db)
    channels = find_channels(excess, freqs_hz, fc, NFFT / fs, meta.target_freq_hz)
    return CaptureSummary(
        processor_version=PROCESSOR_VERSION,
        capture=capture.as_posix(),
        metadata=meta,
        iq=summarise(raw),
        channels=channels,
        peak_above_floor_db=float(excess[:, non_dc_bins(freqs_hz, fc)].max()),
        bursts=detect_bursts(iq, excess, freqs_hz, channels, fc, fs, NFFT),
    )


def add_burst_boxes(fig: go.Figure, bursts: list[Burst], channels: list[Channel]) -> None:
    """Outline each burst in time and frequency, numbered in time order."""
    bandwidth = {c.center_hz: c.bandwidth_hz for c in channels}
    for number, burst in enumerate(bursts, start=1):
        cut = burst.cut_at_start or burst.cut_at_end
        half_mhz = bandwidth[burst.channel_hz] / 2 / 1e6
        fig.add_shape(
            type="rect",
            x0=burst.start_s,
            x1=burst.end_s,
            y0=burst.channel_hz / 1e6 - half_mhz,
            y1=burst.channel_hz / 1e6 + half_mhz,
            line={
                "color": CUT_BURST_COLOR if cut else BURST_COLOR,
                "width": 1,
                "dash": "dash" if cut else "solid",
            },
            label={"text": str(number), "textposition": "top left", "font": {"size": 10}},
        )


def write_spectrogram(power_db: np.ndarray, summary: CaptureSummary, path: Path) -> None:
    meta = summary.metadata
    pooled_db, factor = max_pool_frames(power_db, DEFAULT_MAX_COLUMNS)
    freqs_hz = frequency_axis_hz(NFFT, meta.sample_rate_hz, meta.center_freq_hz)
    column_s = factor * NFFT / meta.sample_rate_hz
    fig = make_figure(pooled_db, freqs_hz, column_s, meta)
    add_burst_boxes(fig, summary.bursts, summary.channels)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(path)


def write_summary(summary: CaptureSummary, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(summary.model_dump_json(indent=2), encoding="utf-8")


def process_capture(capture: Path, raw_root: Path, interim_root: Path) -> CaptureSummary:
    """Write the spectrogram and summary for one capture. The STFT is computed once for both."""
    meta = load_metadata(capture.with_suffix(".json"))
    raw = load_cu8_raw(capture)
    iq = cu8_to_complex(raw)
    power_db = stft_power_db(iq, NFFT)

    summary = summarise_capture(capture, meta, raw, iq, power_db)
    write_spectrogram(power_db, summary, plot_path(capture, raw_root, interim_root))
    # Summary last: it marks the capture as done, so a crash mid-plot gets retried.
    write_summary(summary, summary_path(capture, raw_root, interim_root))
    return summary


def describe(summary: CaptureSummary) -> str:
    """One line per capture for the console."""
    channels = ", ".join(
        f"{c.center_hz / 1e6:.4f} MHz ({c.peak_above_floor_db:.0f} dB, {c.active_s:.2f} s)"
        for c in summary.channels
    ) or "no signal"
    bursts = summary.bursts
    cut = sum(b.cut_at_start or b.cut_at_end for b in bursts)
    cut_note = f", {cut} cut off at a capture edge" if cut else ""
    complete = [b.duration_s * 1e3 for b in bursts if not (b.cut_at_start or b.cut_at_end)]
    lengths = f" {min(complete):.1f}-{max(complete):.1f} ms" if complete else ""
    return (
        f"{summary.metadata.device}: {channels}; {len(bursts)} burst(s){lengths}{cut_note}; "
        f"clipped {summary.iq.clip_fraction:.2%}"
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
