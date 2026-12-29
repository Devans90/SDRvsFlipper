import numpy as np
import pytest

from rf_emitter.channels import find_channels, group_bins
from synthetic import CENTER, FRAME_S, FS, NFFT, TARGET, add_burst, analyse, noise

N_FRAMES = 400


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
