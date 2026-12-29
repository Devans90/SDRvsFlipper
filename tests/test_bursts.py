"""Burst detection on synthetic signals with exactly known edges."""

import numpy as np
import pytest

from rf_emitter.bursts import active_runs, smoothing_length
from synthetic import (
    CENTER,
    FS,
    NFFT,
    add_fsk,
    add_ook,
    channels_and_bursts,
    noise,
    samples,
    tone,
)

# Edge tolerance: the moving-average filter blurs edges by about its own length
# (~10-30 samples here), so 50 samples (~25 us) is comfortably sharp.
EDGE_TOL = 50


def test_active_runs_bridges_gaps_and_drops_short_runs() -> None:
    active = np.array([0, 1, 1, 0, 1, 0, 0, 0, 1, 1, 1], dtype=bool)
    assert active_runs(active, max_gap=1, min_len=1) == [(1, 5), (8, 11)]
    assert active_runs(active, max_gap=1, min_len=4) == [(1, 5)]
    assert active_runs(active, max_gap=3, min_len=1) == [(1, 11)]
    assert active_runs(np.zeros(4, dtype=bool), max_gap=1, min_len=1) == []


def test_smoothing_length() -> None:
    assert smoothing_length(FS, 60e3) == 30
    assert smoothing_length(FS, 2e6) == 4  # floor for very wide channels


def test_noise_only_has_no_bursts() -> None:
    channels, bursts = channels_and_bursts(noise(samples(0.3)))
    assert channels == []
    assert bursts == []


def test_ook_burst_edges_are_sample_accurate() -> None:
    iq = noise(samples(0.5))
    start = samples(0.2) + 123  # deliberately not on a frame boundary
    end = add_ook(iq, 306e3, start, n_bits=100)

    [channel], [burst] = channels_and_bursts(iq)
    assert abs(burst.start_sample - start) <= EDGE_TOL
    assert abs(burst.end_sample - end) <= EDGE_TOL
    assert burst.channel_hz == channel.center_hz
    assert not (burst.cut_at_start or burst.cut_at_end)
    assert burst.start_s == pytest.approx(burst.start_sample / FS)
    assert burst.duration_s == pytest.approx((end - start) / FS, abs=EDGE_TOL / FS)


@pytest.mark.parametrize(
    "start, end",
    [
        (samples(0.1) + 517, samples(0.35) + 41),  # ends 41 samples into a frame
        (200 * NFFT - 30, 450 * NFFT + 1000),  # starts 30 samples before a frame boundary
    ],
)
def test_fsk_burst_is_one_burst_with_accurate_edges(start: int, end: int) -> None:
    # Edges in a frame's first or last few samples are nearly invisible to the
    # Hann-windowed STFT, so the frame next to the burst can look quiet but isn't.
    iq = noise(samples(0.6))
    add_fsk(iq, 686e3, start, end)

    [channel], [burst] = channels_and_bursts(iq)
    assert channel.center_hz == pytest.approx(CENTER + 686e3, abs=2e3)
    assert abs(burst.start_sample - start) <= EDGE_TOL
    assert abs(burst.end_sample - end) <= EDGE_TOL


def test_short_first_pulse_at_a_frame_edge_is_the_start() -> None:
    # Like the Flipper capture: a short first pulse a few samples into a frame barely
    # registers through the Hann window, so the coarse run starts at the next pulse and
    # the frame holding the first pulse looks quiet. Refinement must still find it.
    iq = noise(samples(0.5))
    first = 200 * NFFT + 10
    iq[first : first + samples(60e-6)] += tone(306e3, samples(60e-6), amplitude=0.3)
    add_ook(iq, 306e3, first + samples(1.2e-3), n_bits=100)

    [burst] = channels_and_bursts(iq)[1]
    assert abs(burst.start_sample - first) <= EDGE_TOL


def test_weak_burst_still_found() -> None:
    # Amplitude 0.03 against noise 0.014 rms: ~7 dB per sample, ~35 dB per FFT bin.
    iq = noise(samples(0.5))
    start, end = samples(0.15), samples(0.3)
    add_fsk(iq, 300e3, start, end, amplitude=0.03)

    [burst] = channels_and_bursts(iq)[1]
    assert abs(burst.start_sample - start) <= 2 * EDGE_TOL
    assert abs(burst.end_sample - end) <= 2 * EDGE_TOL


def test_presses_alternating_between_channels_like_the_fob() -> None:
    iq = noise(samples(1.2))
    offsets = [686e3, -34e3, 686e3, -34e3]
    starts = [samples(0.05 + k * 0.25) for k in range(4)]  # 150 ms bursts, 100 ms gaps
    for offset, start in zip(offsets, starts):
        add_fsk(iq, offset, start, start + samples(0.15), seed=start)

    channels, bursts = channels_and_bursts(iq)
    assert len(channels) == 2
    assert [b.channel_hz - CENTER for b in bursts] == pytest.approx(offsets, abs=2e3)
    assert [abs(b.start_sample - s) <= EDGE_TOL for b, s in zip(bursts, starts)] == [True] * 4


def test_short_gap_is_one_burst_long_gap_is_two() -> None:
    iq = noise(samples(1.0))
    # A repeat gap inside one press (10 ms) ...
    end = add_ook(iq, 306e3, samples(0.1), n_bits=60)
    add_ook(iq, 306e3, end + samples(10e-3), n_bits=60, seed=3)
    # ... and a separate press 70 ms later.
    end = add_ook(iq, 306e3, samples(0.5), n_bits=60, seed=4)
    add_ook(iq, 306e3, end + samples(70e-3), n_bits=60, seed=5)

    assert len(channels_and_bursts(iq)[1]) == 3


def test_glitch_on_a_channel_is_not_a_burst() -> None:
    iq = noise(samples(0.5))
    add_fsk(iq, 306e3, samples(0.1), samples(0.3))
    add_fsk(iq, 306e3, samples(0.4), samples(0.4) + samples(1e-3))  # 1 ms blip

    assert len(channels_and_bursts(iq)[1]) == 1


def test_bursts_cut_off_by_the_capture_are_flagged() -> None:
    n = samples(0.5) + 300  # not a whole number of frames: the STFT drops the tail
    iq = noise(n)
    add_fsk(iq, 306e3, 0, samples(0.1))
    add_fsk(iq, 306e3, samples(0.35), n)

    first, last = channels_and_bursts(iq)[1]
    assert first.cut_at_start and not first.cut_at_end
    assert first.start_sample == 0
    assert last.cut_at_end and not last.cut_at_start
    assert last.end_sample == n
