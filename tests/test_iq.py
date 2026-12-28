import numpy as np
import pytest

from rf_emitter.iq import cu8_to_complex, load_cu8, summarise
from rf_emitter.spectrogram import (
    band_peak_above_floor_db,
    frequency_axis_hz,
    max_pool_frames,
    stft_power_db,
)

FS = 2.048e6


def test_cu8_to_complex_interleaving_and_scaling() -> None:
    raw = np.array([255, 0, 0, 255, 128, 127], dtype=np.uint8)
    iq = cu8_to_complex(raw)
    assert iq.dtype == np.complex64
    assert iq.shape == (3,)
    np.testing.assert_allclose(iq.real, [1.0, -1.0, 0.5 / 127.5], atol=1e-6)
    np.testing.assert_allclose(iq.imag, [-1.0, 1.0, -0.5 / 127.5], atol=1e-6)


def test_cu8_to_complex_rejects_bad_input() -> None:
    with pytest.raises(ValueError):
        cu8_to_complex(np.zeros(3, dtype=np.uint8))
    with pytest.raises(ValueError):
        cu8_to_complex(np.zeros(4, dtype=np.int16))


def test_load_cu8_drops_dangling_byte(tmp_path) -> None:
    path = tmp_path / "x.cu8"
    np.array([128, 128, 128], dtype=np.uint8).tofile(path)
    assert load_cu8(path).shape == (1,)


def test_summarise_reports_clipping() -> None:
    raw = np.array([0, 255, 128, 128], dtype=np.uint8)
    stats = summarise(raw)
    assert stats.n_samples == 2
    assert stats.clip_fraction == pytest.approx(0.5)


def test_tone_lands_in_expected_bin() -> None:
    nfft, offset = 1024, 300e3
    t = np.arange(nfft * 8) / FS
    tone = np.exp(2j * np.pi * offset * t).astype(np.complex64)
    power = stft_power_db(tone, nfft)
    freqs = frequency_axis_hz(nfft, FS, center_hz=0.0)
    peak_hz = freqs[power.mean(axis=0).argmax()]
    assert abs(peak_hz - offset) <= FS / nfft


def test_frequency_axis_is_centred_on_tuner() -> None:
    freqs = frequency_axis_hz(1024, FS, center_hz=433.62e6)
    assert freqs[512] == pytest.approx(433.62e6)
    assert freqs[0] == pytest.approx(433.62e6 - FS / 2)


def test_max_pool_keeps_short_burst() -> None:
    power = np.full((100, 4), -100.0)
    power[37, 2] = 0.0  # one-frame burst
    pooled, factor = max_pool_frames(power, max_columns=10)
    assert factor == 10
    assert pooled.shape == (10, 4)
    assert pooled.max() == 0.0


def test_band_peak_sees_burst_above_noise() -> None:
    rng = np.random.default_rng(0)
    nfft, n_frames, offset = 256, 200, 300e3
    noise = (rng.normal(size=nfft * n_frames) + 1j * rng.normal(size=nfft * n_frames)) * 0.01
    t = np.arange(nfft * 20) / FS
    iq = noise.astype(np.complex64)
    iq[nfft * 100 : nfft * 120] += np.exp(2j * np.pi * offset * t)  # 20-frame burst
    power = stft_power_db(iq, nfft)
    freqs = frequency_axis_hz(nfft, FS, center_hz=0.0)
    assert band_peak_above_floor_db(power, freqs, target_hz=offset) > 20
