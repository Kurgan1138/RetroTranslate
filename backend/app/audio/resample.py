"""Mono mixdown + resampling for the audio pipeline (Task 3.1).

Pure numpy, fully offline-testable. The target format for VAD/Whisper per
``docs/03-ai-pipelines.md`` §3.1 is **16 kHz mono float32**.
"""

from __future__ import annotations

import numpy as np

TARGET_RATE = 16000


def to_mono(x: np.ndarray, channels: int) -> np.ndarray:
    """Average interleaved channels down to mono (identity for mono)."""
    if channels <= 1:
        return x
    n = (x.size // channels) * channels
    return x[:n].reshape(-1, channels).mean(axis=1).astype(np.float32)


def resample(x: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    """Linear-interpolation resample to *dst_rate* (fine for speech)."""
    if src_rate == dst_rate or x.size == 0:
        return x.astype(np.float32, copy=False)
    n_out = max(1, int(round(x.size * dst_rate / src_rate)))
    t = np.arange(n_out, dtype=np.float64) * (src_rate / dst_rate)
    return np.interp(t, np.arange(x.size, dtype=np.float64), x).astype(np.float32)


def to_target(x: np.ndarray, src_rate: int, channels: int,
              dst_rate: int = TARGET_RATE) -> np.ndarray:
    """Interleaved float32 -> mono float32 at *dst_rate*."""
    return resample(to_mono(x, channels), src_rate, dst_rate)