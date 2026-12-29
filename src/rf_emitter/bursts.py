"""Find bursts (one button press each) on each channel of a capture.

Two passes per channel:
1. Coarse, on STFT frames (0.5 ms): mark frames where the channel is above threshold,
   bridge short gaps (OOK pulses, repeat gaps inside one press) and drop runs too short
   to be a press (glitches, stray key-on splatter).
2. Fine, on samples: shift the channel to 0 Hz, smooth it to the channel's bandwidth and
   find where the envelope crosses 10% of the way from the noise floor to the peak.
   Sample-accurate edges keep the key-on transient, which is the best fingerprint.

Works for OOK (envelope switches on/off) and FSK (constant envelope, tones alternate),
because both are judged on power in the channel, not on how the data is coded.
"""

import numpy as np
from pydantic import BaseModel

from rf_emitter.channels import ACTIVE_THRESHOLD_DB, Channel, channel_bins

# Gaps shorter than this stay inside one burst. Bridges OOK gaps (<2 ms on the remote)
# and EV1527-style repeat gaps (~10 ms); separate fob presses were >= 69 ms apart.
MAX_GAP_S = 20e-3
# Active runs shorter than this are not presses: noise glitches, lone key-on splatter.
MIN_BURST_S = 5e-3
# Edge = first/last sample above noise + this fraction of (peak - noise): the usual
# "10% point" for rise time, early enough to include the transmitter's ramp-up.
EDGE_FRACTION = 0.1
# The smoothing filter must not be shorter than this many samples (very wide channels).
MIN_SMOOTH_SAMPLES = 4
# Frames outside each end of a run searched for the edge and a clean noise reference
# (2 ms). Shorter than MAX_GAP_S, so it can't reach into a separate burst.
REF_FRAMES = 4


class Burst(BaseModel):
    start_sample: int  # index into the capture's complex samples: use these to slice IQ
    end_sample: int  # exclusive
    start_s: float  # the same edges in seconds, for reading
    end_s: float
    duration_s: float
    channel_hz: float  # centre of the channel the burst was on
    peak_above_floor_db: float
    cut_at_start: bool  # touches the start of the capture: the real start is missing
    cut_at_end: bool


def active_runs(active: np.ndarray, max_gap: int, min_len: int) -> list[tuple[int, int]]:
    """Half-open (start, end) runs of True, bridging gaps <= max_gap, keeping runs >= min_len."""
    idx = np.flatnonzero(active)
    if idx.size == 0:
        return []
    breaks = np.flatnonzero(np.diff(idx) > max_gap + 1)
    starts = np.r_[idx[0], idx[breaks + 1]]
    ends = np.r_[idx[breaks], idx[-1]] + 1
    return [(int(a), int(b)) for a, b in zip(starts, ends) if b - a >= min_len]


def smoothing_length(sample_rate_hz: float, bandwidth_hz: float) -> int:
    """Moving-average length whose passband (-3 dB at ~0.44 fs/L) covers +-bandwidth/2.

    Shorter means sharper edges but more noise; this is the longest that keeps the
    whole channel.
    """
    return max(MIN_SMOOTH_SAMPLES, int(0.88 * sample_rate_hz / bandwidth_hz))


def channel_envelope(
    iq: np.ndarray, offset_hz: float, sample_rate_hz: float, smooth: int
) -> np.ndarray:
    """Magnitude of the signal after shifting offset_hz to 0 Hz and a moving average.

    The average is a low-pass filter: it keeps this channel and rejects the rest of the band.
    """
    t = np.arange(iq.size) / sample_rate_hz
    shifted = iq * np.exp(-2j * np.pi * offset_hz * t).astype(np.complex64)
    return np.abs(np.convolve(shifted, np.ones(smooth) / smooth, mode="same"))


def edge_threshold(env: np.ndarray, noise_ref: np.ndarray) -> float:
    """The 10% point, but never below the loudest noise in the quiet reference frame.

    For strong signals the 10% point is far above the noise. For weak ones it sinks into
    the noise and random peaks would cross it early, so the noise maximum takes over.
    """
    noise = float(np.median(noise_ref))
    return max(noise + EDGE_FRACTION * (float(env.max()) - noise), float(noise_ref.max()))


def sustained_runs(env: np.ndarray, threshold: float, min_len: int) -> list[tuple[int, int]]:
    """Stretches where env stays above threshold for at least min_len samples.

    A lone noise spike is shorter than the smoothing filter; real signal, even the
    shortest OOK pulse (~500 samples), is much longer.
    """
    return active_runs(env > threshold, max_gap=0, min_len=min_len)


def quietest_frame(env: np.ndarray, frame: int) -> np.ndarray:
    """The frame-long slice of env with the smallest maximum: the cleanest noise sample."""
    n = env.size // frame
    frames = env[: n * frame].reshape(n, frame)
    return frames[frames.max(axis=1).argmin()]


def refine_start(env: np.ndarray, n_ref: int, frame: int, min_len: int) -> int:
    """Start of the first sustained run. env[:n_ref] is the noise-reference region."""
    ref = quietest_frame(env[:n_ref], frame)
    runs = sustained_runs(env, edge_threshold(env, ref), min_len)
    return runs[0][0] if runs else n_ref


def refine_end(env: np.ndarray, n_ref: int, frame: int, min_len: int) -> int:
    """End of the last sustained run. The last n_ref samples are the noise-reference region."""
    ref = quietest_frame(env[env.size - n_ref :], frame)
    runs = sustained_runs(env, edge_threshold(env, ref), min_len)
    return runs[-1][1] if runs else env.size - n_ref


def detect_channel_bursts(
    iq: np.ndarray,
    excess: np.ndarray,
    freqs_hz: np.ndarray,
    channel: Channel,
    center_hz: float,
    sample_rate_hz: float,
    nfft: int,
) -> list[Burst]:
    band = excess[:, channel_bins(freqs_hz, channel)]
    frame_peak = band.max(axis=1)
    frame_s = nfft / sample_rate_hz
    runs = active_runs(
        frame_peak > ACTIVE_THRESHOLD_DB,
        max_gap=round(MAX_GAP_S / frame_s),
        min_len=round(MIN_BURST_S / frame_s),
    )
    n_frames = excess.shape[0]
    smooth = smoothing_length(sample_rate_hz, channel.bandwidth_hz)
    offset_hz = channel.center_hz - center_hz

    def envelope(first_frame: int, last_frame: int) -> tuple[np.ndarray, int]:
        a, b = first_frame * nfft, min(iq.size, last_frame * nfft)
        return channel_envelope(iq[a:b], offset_hz, sample_rate_hz, smooth), a

    bursts = []
    for f0, f1 in runs:
        cut_start, cut_end = f0 == 0, f1 >= n_frames
        # Each refinement window reaches REF_FRAMES frames outside the run, and the
        # quietest of those is the noise reference. Frames next to the run aren't safe:
        # the STFT's Hann window all but ignores a frame's edges, so a short pulse near a
        # frame edge can leave its frame "inactive". The whole window is searched, so
        # such a pulse still counts as the edge.
        if cut_start:
            start = 0
        else:
            first = max(0, f0 - REF_FRAMES)
            env, a = envelope(first, f0 + 2)
            start = a + refine_start(env, (f0 - first) * nfft, nfft, smooth)
        if cut_end:
            end = iq.size  # includes the partial frame the STFT dropped
        else:
            env, a = envelope(f1 - 2, f1 + REF_FRAMES)
            end = a + refine_end(env, env.size - 2 * nfft, nfft, smooth)
        bursts.append(
            Burst(
                start_sample=start,
                end_sample=end,
                start_s=start / sample_rate_hz,
                end_s=end / sample_rate_hz,
                duration_s=(end - start) / sample_rate_hz,
                channel_hz=channel.center_hz,
                peak_above_floor_db=float(frame_peak[f0:f1].max()),
                cut_at_start=cut_start,
                cut_at_end=cut_end,
            )
        )
    return bursts


def detect_bursts(
    iq: np.ndarray,
    excess: np.ndarray,
    freqs_hz: np.ndarray,
    channels: list[Channel],
    center_hz: float,
    sample_rate_hz: float,
    nfft: int,
) -> list[Burst]:
    """Bursts on every channel, in time order."""
    bursts = [
        burst
        for channel in channels
        for burst in detect_channel_bursts(
            iq, excess, freqs_hz, channel, center_hz, sample_rate_hz, nfft
        )
    ]
    return sorted(bursts, key=lambda b: b.start_sample)
