"""Load and summarise raw IQ captures.

rtl_sdr writes interleaved unsigned 8-bit samples: I0 Q0 I1 Q1 ...
Each byte is 0..255 with zero signal at 127.5.
"""

from pathlib import Path

import numpy as np
from pydantic import BaseModel

CU8_MIDPOINT = 127.5


class IQSummary(BaseModel):
    n_samples: int
    mean_magnitude: float
    rms: float
    clip_fraction: float  # fraction of bytes pinned at 0 or 255: ADC saturation


def cu8_to_complex(raw: np.ndarray) -> np.ndarray:
    """Convert interleaved uint8 I/Q bytes to complex64 scaled to roughly [-1, 1]."""
    if raw.dtype != np.uint8:
        raise ValueError(f"expected uint8, got {raw.dtype}")
    if raw.size % 2:
        raise ValueError("odd number of bytes: I/Q pairs are incomplete")
    scaled = (raw.astype(np.float32) - CU8_MIDPOINT) / CU8_MIDPOINT
    return scaled[0::2] + 1j * scaled[1::2]


def load_cu8_raw(path: Path) -> np.ndarray:
    raw = np.fromfile(path, dtype=np.uint8)
    # A truncated capture can end mid-pair; drop the dangling byte.
    return raw[: raw.size - raw.size % 2]


def load_cu8(path: Path) -> np.ndarray:
    return cu8_to_complex(load_cu8_raw(path))


def summarise(raw: np.ndarray) -> IQSummary:
    iq = cu8_to_complex(raw)
    magnitude = np.abs(iq)
    return IQSummary(
        n_samples=iq.size,
        mean_magnitude=float(magnitude.mean()),
        rms=float(np.sqrt(np.mean(magnitude**2))),
        clip_fraction=float(np.mean((raw == 0) | (raw == 255))),
    )
