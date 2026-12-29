"""Burst detection on real captures, checked against timings measured by hand.

The expected values come from the earlier exploratory analysis (envelope and STFT
measurements, read off independently of this detector). data/ is gitignored, so these
tests skip on any machine without the captures.
"""

from functools import cache
from pathlib import Path

import pytest

from rf_emitter.bursts import Burst, detect_bursts
from rf_emitter.capture import load_metadata
from rf_emitter.channels import excess_db, find_channels
from rf_emitter.iq import load_cu8
from rf_emitter.process import NFFT
from rf_emitter.spectrogram import frequency_axis_hz, stft_power_db

RAW = Path(__file__).parents[1] / "data" / "raw"
# Most hand measurements used 125 us STFT frames, so allow a few frames either way.
TIME_TOL_S = 1e-3
# Edges checked sample by sample in the envelope get a much tighter tolerance.
SAMPLE_LEVEL_TOL_S = 50e-6
FREQ_TOL_HZ = 1e3
LOW, HIGH = 433.5863e6, 434.3061e6  # the fob's two channels


@cache
def bursts_in(name: str) -> tuple[list[Burst], float]:
    path = RAW / f"{name}.cu8"
    meta = load_metadata(path.with_suffix(".json"))
    fs, fc = meta.sample_rate_hz, meta.center_freq_hz
    iq = load_cu8(path)
    excess = excess_db(stft_power_db(iq, NFFT))
    freqs = frequency_axis_hz(NFFT, fs, fc)
    channels = find_channels(excess, freqs, fc, NFFT / fs, meta.target_freq_hz)
    return detect_bursts(iq, excess, freqs, channels, fc, fs, NFFT), fs


def needs(name: str):
    return pytest.mark.skipif(not (RAW / f"{name}.cu8").exists(), reason=f"{name} not captured here")


def check(bursts: list[Burst], fs: float, expected: list[tuple[float, float, float]]) -> None:
    """expected: (start_s, end_s, channel_hz) per burst, in time order."""
    assert len(bursts) == len(expected)
    for burst, (start_s, end_s, channel_hz) in zip(bursts, expected):
        assert burst.start_sample / fs == pytest.approx(start_s, abs=TIME_TOL_S)
        assert burst.end_sample / fs == pytest.approx(end_s, abs=TIME_TOL_S)
        assert burst.channel_hz == pytest.approx(channel_hz, abs=FREQ_TOL_HZ)


REMOTE = "s00/test_remote_20261228T200121Z"
FOB_TWO_PRESSES = "s00/yaris_fob_lock_20261228T201700Z"
FOB_SINGLE = "s01/yaris_fob_lock_singlepress_20261228T202746Z"
FOB_REPEATED = "s01/yaris_fob_20261228T203131Z"


@needs(REMOTE)
def test_flipper_replay_ook_two_presses_and_no_glitch() -> None:
    # Two 1315 ms OOK bursts. A one-sample spike at 2.418 s must not become a burst.
    bursts, fs = bursts_in(REMOTE)
    check(bursts, fs, [(0.7525, 2.068, 433.9259e6), (2.9925, 4.308, 433.9259e6)])
    # The first burst opens with a short pulse 14 samples into an STFT frame, then a
    # ~0.7 ms gap; inspected in the envelope at 0.752507 s. It was once missed.
    assert bursts[0].start_s == pytest.approx(0.752507, abs=SAMPLE_LEVEL_TOL_S)


@needs(FOB_TWO_PRESSES)
def test_fob_two_presses_on_different_channels() -> None:
    bursts, fs = bursts_in(FOB_TWO_PRESSES)
    check(bursts, fs, [(0.966, 2.145, LOW), (3.281, 4.732, HIGH)])


@needs(FOB_SINGLE)
def test_fob_single_press_is_one_burst() -> None:
    bursts, fs = bursts_in(FOB_SINGLE)
    check(bursts, fs, [(1.079, 2.134, LOW)])


@needs(FOB_REPEATED)
def test_fob_repeated_presses_alternate_and_last_is_cut_off() -> None:
    bursts, fs = bursts_in(FOB_REPEATED)
    starts = [1.379, 2.226, 3.010, 3.855, 4.738, 5.597, 6.492, 7.363,
              8.196, 9.005, 9.838, 10.733, 11.579, 12.412, 13.271, 14.129]  # fmt: skip
    complete = [(s, s + 0.7152, HIGH if k % 2 == 0 else LOW) for k, s in enumerate(starts)]

    assert len(bursts) == 17
    check(bursts[:16], fs, complete)
    # Fixed-length transmissions: any edge error shows up as a duration outlier.
    assert [b.duration_s for b in bursts[:16]] == pytest.approx([0.7150] * 16, abs=0.2e-3)
    last = bursts[16]
    assert last.cut_at_end and not last.cut_at_start
    assert last.channel_hz == pytest.approx(HIGH, abs=FREQ_TOL_HZ)  # alternation continues
    assert not any(b.cut_at_start or b.cut_at_end for b in bursts[:16])
