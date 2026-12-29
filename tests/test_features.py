import json

import numpy as np
import pytest

from rf_emitter import features, process
from rf_emitter.features import (
    amplitude_stats,
    baseband,
    burst_features,
    centre_offset_hz,
    load_features,
    rise_time_s,
)
from synthetic import (
    CENTER,
    FS,
    TARGET,
    add_fsk,
    channels_and_bursts,
    noise,
    samples,
    tone,
    write_capture,
)


def test_centre_of_a_tone() -> None:
    bb = baseband(noise(samples(0.05)) + tone(1234.0, samples(0.05)), 0.0, FS)
    assert centre_offset_hz(bb, FS) == pytest.approx(1234.0, abs=20)


def test_centre_of_balanced_fsk_is_between_tones() -> None:
    # Strictly alternating symbols so the two tones get equal time.
    per_symbol, n_symbols, centre = samples(340e-6), 200, 500.0
    freq = centre + 15e3 * np.repeat(np.tile([-1.0, 1.0], n_symbols // 2), per_symbol)
    iq = (0.5 * np.exp(2j * np.pi * np.cumsum(freq) / FS)).astype(np.complex64)
    assert centre_offset_hz(baseband(iq, 0.0, FS), FS) == pytest.approx(centre, abs=50)


def test_rise_time_of_a_linear_ramp() -> None:
    pre, ramp, hold = samples(100e-6), samples(100e-6), samples(1e-3)
    amplitude = np.r_[np.zeros(pre), np.linspace(0, 0.5, ramp), np.full(hold, 0.5)]
    iq = noise(amplitude.size) + (amplitude * np.exp(2j * np.pi * 0.0)).astype(np.complex64)
    env = np.abs(baseband(iq, 0.0, FS))
    # 10% to 90% of a linear ramp is 80% of its length.
    assert rise_time_s(env, pre, FS) == pytest.approx(80e-6, abs=4e-6)


def test_rise_time_when_the_steady_window_is_mostly_off() -> None:
    # OOK: a 50 us pulse (50 us ramp) then silence. The 200 us steady window is mostly
    # gap, which once made the "steady" level fall to the noise floor.
    pre, ramp, high, gap = samples(100e-6), samples(50e-6), samples(50e-6), samples(400e-6)
    amplitude = np.r_[np.zeros(pre), np.linspace(0, 0.5, ramp), np.full(high, 0.5), np.zeros(gap)]
    iq = noise(amplitude.size) + amplitude.astype(np.complex64)
    env = np.abs(baseband(iq, 0.0, FS))
    assert rise_time_s(env, pre, FS) == pytest.approx(40e-6, abs=4e-6)


def test_amplitude_stats_constant_envelope() -> None:
    env = np.abs(baseband(noise(samples(0.05)) + tone(0.0, samples(0.05)), 0.0, FS))
    mean, cv, on = amplitude_stats(env)
    assert mean == pytest.approx(0.5, rel=0.02)
    assert cv < 0.05
    assert on > 0.99


def test_amplitude_stats_ook_on_fraction() -> None:
    # 250 us pulses every 1 ms, ending on a pulse: on fraction = 100*250 / (99*1000 + 250).
    period, high = samples(1e-3), samples(250e-6)
    iq = noise(99 * period + high)
    for k in range(100):
        iq[k * period : k * period + high] += tone(0.0, high)
    _, _, on = amplitude_stats(np.abs(baseband(iq, 0.0, FS)))
    assert on == pytest.approx(100 * 250 / (99 * 1000 + 250), abs=0.01)


def test_burst_features_on_detected_fsk_burst() -> None:
    iq = noise(samples(0.5))
    add_fsk(iq, 300e3, samples(0.1), samples(0.3))
    [channel], [burst] = channels_and_bursts(iq)

    f = burst_features(iq, burst, CENTER, TARGET, FS)
    # Random symbols aren't perfectly balanced: allow ~3 standard errors of +-15 kHz/sqrt(N).
    assert f["freq_offset_hz"] == pytest.approx(CENTER + 300e3 - TARGET, abs=3e3)
    assert f["on_fraction"] > 0.95
    assert f["amp_cv"] < 0.1
    assert 0 <= f["rise_time_s"] < 20e-6  # synthetic burst switches on instantly


def test_main_writes_one_row_per_complete_burst(tmp_path) -> None:
    raw, interim, out = tmp_path / "raw", tmp_path / "interim", tmp_path / "features.jsonl"
    iq = noise(samples(0.6))
    add_fsk(iq, 306e3, samples(0.1), samples(0.25))
    add_fsk(iq, 306e3, samples(0.35), samples(0.5))
    add_fsk(iq, 306e3, samples(0.58), iq.size)  # cut off: excluded
    write_capture(raw, "s07", "garage_a_x", iq)
    process.main(["--raw-root", str(raw), "--interim-root", str(interim)])

    features.main(["--raw-root", str(raw), "--interim-root", str(interim), "--out", str(out)])

    rows = load_features(out)
    assert [(r.device, r.session, r.burst_index) for r in rows] == [
        ("garage_a", "s07", 0),
        ("garage_a", "s07", 1),
    ]
    assert all(np.isfinite(r.vector()).all() for r in rows)
    assert json.loads(out.read_text().splitlines()[0])["device"] == "garage_a"
