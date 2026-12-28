"""Plot a capture as a Plotly spectrogram (HTML saved next to the capture).

Run with
    uv run spectrogram data/raw/s01/garage_a_20261228T200000Z.cu8
"""

import argparse
import math
import webbrowser
from pathlib import Path

import numpy as np
import plotly.graph_objects as go

from rf_emitter.capture import CaptureMetadata, load_metadata
from rf_emitter.iq import load_cu8

DEFAULT_NFFT = 1024
# Plotly struggles beyond a few thousand heatmap columns.
DEFAULT_MAX_COLUMNS = 1500


def stft_power_db(iq: np.ndarray, nfft: int) -> np.ndarray:
    """Non-overlapping Hann-windowed FFT frames. Returns (frames, nfft) in dB, DC centred."""
    n_frames = iq.size // nfft
    if n_frames == 0:
        raise ValueError(f"need at least {nfft} samples, got {iq.size}")
    frames = iq[: n_frames * nfft].reshape(n_frames, nfft) * np.hanning(nfft).astype(np.float32)
    spectrum = np.fft.fftshift(np.fft.fft(frames, axis=1), axes=1)
    return 10 * np.log10(np.abs(spectrum) ** 2 + 1e-12)


def max_pool_frames(power_db: np.ndarray, max_columns: int) -> tuple[np.ndarray, int]:
    """Merge groups of consecutive frames by taking the max.

    Max rather than mean so a burst shorter than the group still shows at full strength.
    Returns the pooled array and how many frames went into each column.
    """
    factor = max(1, math.ceil(power_db.shape[0] / max_columns))
    n_cols = power_db.shape[0] // factor
    trimmed = power_db[: n_cols * factor]
    return trimmed.reshape(n_cols, factor, power_db.shape[1]).max(axis=1), factor


def frequency_axis_hz(nfft: int, sample_rate_hz: float, center_hz: float) -> np.ndarray:
    return center_hz + np.fft.fftshift(np.fft.fftfreq(nfft, d=1 / sample_rate_hz))


def make_figure(
    pooled_db: np.ndarray, freqs_hz: np.ndarray, column_s: float, meta: CaptureMetadata
) -> go.Figure:
    times_s = np.arange(pooled_db.shape[0]) * column_s
    fig = go.Figure(
        go.Heatmap(
            x=times_s,
            y=freqs_hz / 1e6,
            z=pooled_db.T,
            colorscale="Viridis",
            colorbar={"title": "dB"},
        )
    )
    fig.add_hline(
        y=meta.target_freq_hz / 1e6,
        line={"dash": "dot", "color": "white", "width": 1},
        annotation_text=f"{meta.target_freq_hz / 1e6:.2f} MHz",
    )
    fig.update_layout(
        title=(
            f"{meta.device} · session {meta.session} · {meta.distance_m:g} m · "
            f"gain {meta.gain_db:g} dB · {meta.captured_at:%Y-%m-%d %H:%M:%S}Z"
        ),
        xaxis_title="time (s)",
        yaxis_title="frequency (MHz)",
    )
    return fig


def band_peak_above_floor_db(
    power_db: np.ndarray, freqs_hz: np.ndarray, target_hz: float, half_width_hz: float = 50e3
) -> float:
    """Strongest frame power near the target, relative to the median of that band.

    A quick sanity number for "is anything there", not burst detection.
    """
    in_band = np.abs(freqs_hz - target_hz) <= half_width_hz
    band = power_db[:, in_band].max(axis=1)
    return float(band.max() - np.median(band))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Plot a .cu8 capture as a spectrogram.")
    p.add_argument("capture", type=Path, help="path to .cu8 file (metadata .json alongside)")
    p.add_argument("--nfft", type=int, default=DEFAULT_NFFT)
    p.add_argument("--max-columns", type=int, default=DEFAULT_MAX_COLUMNS)
    p.add_argument("--open", action="store_true", help="open the HTML in a browser")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    meta = load_metadata(args.capture.with_suffix(".json"))
    iq = load_cu8(args.capture)

    power_db = stft_power_db(iq, args.nfft)
    pooled_db, factor = max_pool_frames(power_db, args.max_columns)
    freqs_hz = frequency_axis_hz(args.nfft, meta.sample_rate_hz, meta.center_freq_hz)
    column_s = factor * args.nfft / meta.sample_rate_hz

    print(f"IQ shape: {iq.shape}, STFT frames: {power_db.shape}, plotted: {pooled_db.shape}")
    peak = band_peak_above_floor_db(power_db, freqs_hz, meta.target_freq_hz)
    print(f"Peak near {meta.target_freq_hz / 1e6:.2f} MHz: {peak:.1f} dB above band median")

    out = args.capture.with_suffix(".html")
    make_figure(pooled_db, freqs_hz, column_s, meta).write_html(out)
    print(f"Saved {out}")
    if args.open:
        webbrowser.open(out.resolve().as_uri())


if __name__ == "__main__":
    main()
