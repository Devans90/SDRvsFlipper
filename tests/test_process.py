import json
from pathlib import Path

import numpy as np
import pytest

from rf_emitter.capture import save_metadata
from rf_emitter.process import (
    NFFT,
    PROCESSOR_VERSION,
    edge_activity,
    excess_db,
    find_channels,
    find_unprocessed,
    group_bins,
    main,
    plot_path,
    summary_path,
)
from rf_emitter.spectrogram import frequency_axis_hz, stft_power_db
from test_capture import make_meta

FS = 2.048e6
CENTER = 433.62e6
TARGET = 433.92e6
FRAME_S = NFFT / FS
N_FRAMES = 400


def write_capture(raw_root: Path, session: str, stem: str, iq: np.ndarray) -> Path:
    """Save complex IQ as cu8 with metadata, like the capture script does."""
    folder = raw_root / session
    folder.mkdir(parents=True, exist_ok=True)
    cu8 = folder / f"{stem}.cu8"
    interleaved = np.empty(iq.size * 2, dtype=np.float32)
    interleaved[0::2], interleaved[1::2] = iq.real, iq.imag
    np.clip(np.round(interleaved * 127.5 + 127.5), 0, 255).astype(np.uint8).tofile(cu8)
    save_metadata(make_meta(session=session, n_samples=iq.size), cu8.with_suffix(".json"))
    return cu8


def tone(offset_hz: float, n: int, amplitude: float = 0.5) -> np.ndarray:
    t = np.arange(n) / FS
    return (amplitude * np.exp(2j * np.pi * offset_hz * t)).astype(np.complex64)


def noise(n: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return ((rng.normal(size=n) + 1j * rng.normal(size=n)) * 0.01).astype(np.complex64)


def add_burst(iq: np.ndarray, offset_hz: float, first_frame: int, n_frames: int) -> None:
    """Add a tone over whole STFT frames, in place."""
    a, b = first_frame * NFFT, (first_frame + n_frames) * NFFT
    iq[a:b] += tone(offset_hz, b - a)


def analyse(iq: np.ndarray):
    excess = excess_db(stft_power_db(iq, NFFT))
    return excess, frequency_axis_hz(NFFT, FS, CENTER)


def mark_done(
    capture: Path, raw: Path, interim: Path, plot: bool = True, version: int = PROCESSOR_VERSION
) -> None:
    out = summary_path(capture, raw, interim)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"processor_version": version}))
    if plot:
        plot_path(capture, raw, interim).write_text("<html></html>")


def test_output_paths_mirror_raw_layout() -> None:
    capture, raw, interim = Path("data/raw/s00/x.cu8"), Path("data/raw"), Path("data/interim")
    assert summary_path(capture, raw, interim) == Path("data/interim/s00/x.summary.json")
    assert plot_path(capture, raw, interim) == Path("data/interim/s00/x.html")


def test_find_unprocessed_skips_done_and_metadata_less(tmp_path) -> None:
    raw, interim = tmp_path / "raw", tmp_path / "interim"
    done = write_capture(raw, "s01", "a", tone(300e3, 2048))
    new = write_capture(raw, "s01", "b", tone(300e3, 2048))
    orphan = raw / "s01" / "c.cu8"  # no .json: capture was interrupted
    orphan.write_bytes(b"\x80\x80")
    mark_done(done, raw, interim)

    assert find_unprocessed(raw, interim) == [new]
    assert find_unprocessed(raw, interim, force=True) == [done, new]


@pytest.mark.parametrize(
    "plot, version",
    [
        (False, PROCESSOR_VERSION),  # summary without a plot
        (True, PROCESSOR_VERSION - 1),  # written by an older version
    ],
)
def test_incomplete_or_stale_outputs_are_redone(tmp_path, plot, version) -> None:
    raw, interim = tmp_path / "raw", tmp_path / "interim"
    capture = write_capture(raw, "s01", "a", tone(300e3, 2048))
    mark_done(capture, raw, interim, plot=plot, version=version)
    assert find_unprocessed(raw, interim) == [capture]


def test_group_bins_joins_small_gaps() -> None:
    mask = np.array([0, 1, 1, 0, 0, 1, 0, 0, 0, 0, 1], dtype=bool)
    assert group_bins(mask, max_gap=2) == [(1, 5), (10, 10)]
    assert group_bins(np.zeros(5, dtype=bool), max_gap=2) == []


def test_noise_only_has_no_channels() -> None:
    excess, freqs = analyse(noise(NFFT * N_FRAMES))
    assert find_channels(excess, freqs, CENTER, FRAME_S, TARGET) == []


def test_fsk_pair_is_one_channel_centred_between_tones() -> None:
    iq = noise(NFFT * N_FRAMES)
    # Alternate tones 30 kHz apart, like the fob: centre is CENTER + 700 kHz.
    for k in range(40):
        add_burst(iq, 685e3 if k % 2 else 715e3, first_frame=50 + k * 4, n_frames=4)
    excess, freqs = analyse(iq)

    [channel] = find_channels(excess, freqs, CENTER, FRAME_S, TARGET)
    assert channel.center_hz == pytest.approx(CENTER + 700e3, abs=FS / NFFT)
    assert channel.offset_from_target_hz == pytest.approx(channel.center_hz - TARGET)
    assert channel.active_s == pytest.approx(160 * FRAME_S)
    assert channel.peak_above_floor_db > 40


def test_separate_bursts_on_two_channels_are_found_and_dc_ignored() -> None:
    iq = noise(NFFT * N_FRAMES) + 0.3  # strong DC offset, always present
    add_burst(iq, -34e3, first_frame=20, n_frames=60)
    add_burst(iq, 686e3, first_frame=100, n_frames=60)
    excess, freqs = analyse(iq)

    channels = find_channels(excess, freqs, CENTER, FRAME_S, TARGET)
    centres = [c.center_hz - CENTER for c in channels]
    assert centres == pytest.approx([-34e3, 686e3], abs=FS / NFFT)


def test_key_on_transients_do_not_bridge_channels() -> None:
    iq = noise(NFFT * N_FRAMES)
    rng = np.random.default_rng(1)
    for k, offset in enumerate([-34e3, 686e3] * 4):
        start = 10 + k * 22
        # One frame of broadband splatter spanning both channels, then the steady tone.
        a = start * NFFT
        iq[a : a + NFFT] += (rng.normal(size=NFFT) + 1j * rng.normal(size=NFFT)).astype(
            np.complex64
        )
        add_burst(iq, offset, first_frame=start + 1, n_frames=20)
    excess, freqs = analyse(iq)

    channels = find_channels(excess, freqs, CENTER, FRAME_S, TARGET)
    centres = [c.center_hz - CENTER for c in channels]
    assert centres == pytest.approx([-34e3, 686e3], abs=FS / NFFT)


def test_edge_activity_flags_cut_off_bursts() -> None:
    iq = noise(NFFT * N_FRAMES)
    add_burst(iq, 300e3, first_frame=N_FRAMES - 10, n_frames=10)  # runs to the end
    excess, freqs = analyse(iq)
    assert edge_activity(excess, freqs, CENTER) == (False, True)


def test_main_processes_once(tmp_path, capsys) -> None:
    raw, interim = tmp_path / "raw", tmp_path / "interim"
    iq = noise(NFFT * N_FRAMES)
    add_burst(iq, 306e3, first_frame=80, n_frames=60)
    cu8 = write_capture(raw, "s01", "garage_a_x", iq)
    args = ["--raw-root", str(raw), "--interim-root", str(interim)]

    main(args)
    summary = json.loads(summary_path(cu8, raw, interim).read_text())
    assert summary["metadata"]["device"] == "garage_a"
    assert len(summary["channels"]) == 1
    assert "<html" in plot_path(cu8, raw, interim).read_text(encoding="utf-8")

    main(args)  # second run: nothing new
    assert "0 capture(s) to process" in capsys.readouterr().out
