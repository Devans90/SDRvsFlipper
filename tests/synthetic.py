"""Synthetic IQ for tests: noise, tones, OOK and FSK bursts with known edges."""

from pathlib import Path

import numpy as np

from rf_emitter.bursts import Burst, detect_bursts
from rf_emitter.capture import save_metadata
from rf_emitter.channels import Channel, excess_db, find_channels
from rf_emitter.process import NFFT
from rf_emitter.spectrogram import frequency_axis_hz, stft_power_db
from test_capture import make_meta

FS = 2.048e6
CENTER = 433.62e6
TARGET = 433.92e6
FRAME_S = NFFT / FS


def samples(seconds: float) -> int:
    return round(seconds * FS)


def noise(n: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return ((rng.normal(size=n) + 1j * rng.normal(size=n)) * 0.01).astype(np.complex64)


def tone(offset_hz: float, n: int, amplitude: float = 0.5) -> np.ndarray:
    t = np.arange(n) / FS
    return (amplitude * np.exp(2j * np.pi * offset_hz * t)).astype(np.complex64)


def add_burst(iq: np.ndarray, offset_hz: float, first_frame: int, n_frames: int) -> None:
    """Add a tone over whole STFT frames, in place."""
    a, b = first_frame * NFFT, (first_frame + n_frames) * NFFT
    iq[a:b] += tone(offset_hz, b - a)


def add_ook(
    iq: np.ndarray, offset_hz: float, start: int, n_bits: int, amplitude: float = 0.5, seed: int = 1
) -> int:
    """PWM OOK like the test remote (~250/580 us high, ~1 ms per bit). Returns the end sample.

    Each bit ends with its high pulse's gap, so the burst's last sample is the end of the
    last pulse, and its first sample is the start of the first pulse.
    """
    rng = np.random.default_rng(seed)
    carrier = tone(offset_hz, iq.size, amplitude)
    pos, end = start, start
    for bit in rng.integers(0, 2, n_bits):
        high = samples(580e-6 if bit else 250e-6)
        iq[pos : pos + high] += carrier[pos : pos + high]
        end = pos + high
        pos += samples(1e-3)
    return end


def add_fsk(
    iq: np.ndarray, center_offset_hz: float, start: int, end: int, amplitude: float = 0.5,
    deviation_hz: float = 15e3, symbol_s: float = 340e-6, seed: int = 2,
) -> None:
    """Continuous-phase 2-FSK like the fob: constant envelope, tones at centre +- deviation."""
    rng = np.random.default_rng(seed)
    per_symbol = samples(symbol_s)
    symbols = rng.choice([-1.0, 1.0], size=(end - start) // per_symbol + 1)
    freq = center_offset_hz + deviation_hz * np.repeat(symbols, per_symbol)[: end - start]
    phase = 2 * np.pi * np.cumsum(freq) / FS
    iq[start:end] += (amplitude * np.exp(1j * phase)).astype(np.complex64)


def analyse(iq: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    excess = excess_db(stft_power_db(iq, NFFT))
    return excess, frequency_axis_hz(NFFT, FS, CENTER)


def channels_and_bursts(iq: np.ndarray) -> tuple[list[Channel], list[Burst]]:
    """The same steps process.py runs, on synthetic IQ."""
    excess, freqs = analyse(iq)
    channels = find_channels(excess, freqs, CENTER, FRAME_S, TARGET)
    return channels, detect_bursts(iq, excess, freqs, channels, CENTER, FS, NFFT)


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
