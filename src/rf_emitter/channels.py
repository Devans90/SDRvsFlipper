"""Find the frequencies in a capture that carry signal.

Works on the STFT (frames x bins, dB). Each bin is compared with its own median over
time, so a channel is "a group of bins that rise well above their usual level".
"""

import numpy as np
from pydantic import BaseModel

# Ignore the receiver's DC spike at the tuned centre.
DC_EXCLUDE_HZ = 10e3
# How far a bin must rise above its own median to count as signal. Pure noise peaks
# around 14 dB over ~1e7 bin-frames, so 20 dB leaves a margin.
ACTIVE_THRESHOLD_DB = 20.0
# Hot bins closer than this are one channel, so both tones of an FSK pair merge.
CHANNEL_MERGE_HZ = 50e3
# A bin must be hot for this long in total to belong to a channel. Transmitters splatter
# across hundreds of kHz for ~1 ms at key-on; without this, a dozen presses' transients
# bridge separate channels into one.
MIN_CHANNEL_S = 20e-3


class Channel(BaseModel):
    center_hz: float  # power-weighted centre: midway between the tones for FSK
    offset_from_target_hz: float
    bandwidth_hz: float  # span of bins above threshold; coarse, NFFT-bin resolution
    peak_above_floor_db: float
    active_s: float  # total time the channel was above threshold


def excess_db(power_db: np.ndarray) -> np.ndarray:
    """Power relative to each bin's median over time.

    The median is the bin's noise floor as long as signal is present less than half
    the time. Measuring each bin against itself also cancels the receiver's uneven
    response across the band.
    """
    return power_db - np.median(power_db, axis=0)


def non_dc_bins(freqs_hz: np.ndarray, center_hz: float) -> np.ndarray:
    return np.abs(freqs_hz - center_hz) > DC_EXCLUDE_HZ


def channel_bins(freqs_hz: np.ndarray, channel: Channel) -> np.ndarray:
    return np.abs(freqs_hz - channel.center_hz) <= channel.bandwidth_hz / 2


def group_bins(mask: np.ndarray, max_gap: int) -> list[tuple[int, int]]:
    """Inclusive (first, last) index ranges of True runs, joining runs whose gap <= max_gap."""
    groups: list[tuple[int, int]] = []
    for i in np.flatnonzero(mask):
        if groups and i - groups[-1][1] <= max_gap + 1:
            groups[-1] = (groups[-1][0], int(i))
        else:
            groups.append((int(i), int(i)))
    return groups


def measure_channel(
    excess: np.ndarray, freqs_hz: np.ndarray, first: int, last: int, frame_s: float, target_hz: float
) -> Channel:
    band = excess[:, first : last + 1]
    active = band.max(axis=1) > ACTIVE_THRESHOLD_DB
    # Weight each bin by its average linear power above the floor while the channel is on.
    weights = np.clip(10 ** (band[active] / 10) - 1, 0, None).mean(axis=0)
    center = float(np.sum(weights * freqs_hz[first : last + 1]) / np.sum(weights))
    bin_hz = float(freqs_hz[1] - freqs_hz[0])
    return Channel(
        center_hz=center,
        offset_from_target_hz=center - target_hz,
        bandwidth_hz=float(freqs_hz[last] - freqs_hz[first]) + bin_hz,
        peak_above_floor_db=float(band.max()),
        active_s=float(active.sum() * frame_s),
    )


def find_channels(
    excess: np.ndarray, freqs_hz: np.ndarray, center_hz: float, frame_s: float, target_hz: float
) -> list[Channel]:
    hot_s = (excess > ACTIVE_THRESHOLD_DB).sum(axis=0) * frame_s
    sustained = (hot_s >= MIN_CHANNEL_S) & non_dc_bins(freqs_hz, center_hz)
    bin_hz = freqs_hz[1] - freqs_hz[0]
    groups = group_bins(sustained, max_gap=round(CHANNEL_MERGE_HZ / bin_hz))
    return [measure_channel(excess, freqs_hz, a, b, frame_s, target_hz) for a, b in groups]
