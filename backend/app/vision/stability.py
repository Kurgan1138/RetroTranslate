"""Pixel-hash stability gate for the vision pipeline (Task 1.3).

State machine per ``docs/03-ai-pipelines.md`` §1:

    IDLE -> CHANGING (typewriter printing) -> STABLE (unchanged >= debounce)

A ``FrameReady`` event is emitted only on the transition into STABLE, and
only when the frame hash differs from the last emitted (translated) frame —
so a held dialogue line fires exactly once, and a typewriter sequence fires
once after printing finishes.
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass
from enum import Enum, auto
from collections.abc import Callable

import numpy as np
from PIL import Image

from .preprocess import (
    NormalizedRoi,
    Roi,
    auto_upscale_factor,
    crop_roi,
    isolate_text,
    upscale_nearest,
)

DEFAULT_DEBOUNCE_MS = 200
#: Ignore tiny changes (blinking cursors, minor noise) below this fraction of
#: total crop pixels. Kept tight because thin white/yellow dialogue glyphs on a
#: wide black box can add an entire phrase while changing < 2% of pixels.
DEFAULT_DIFF_THRESHOLD = 0.004


class GateState(Enum):
    IDLE = auto()
    CHANGING = auto()
    STABLE = auto()


@dataclass(frozen=True)
class FrameReady:
    """A dialogue region that has finished changing and is ready for OCR."""

    hash: str
    image: Image.Image  # cropped + upscaled, ready for base64 encoding
    source_path: str | None
    timestamp: float


def frame_hash(img: Image.Image) -> str:
    """Fast exact pixel hash of *img* (blake2b over raw RGB bytes)."""
    return hashlib.blake2b(img.tobytes(), digest_size=16).hexdigest()


class StabilityGate:
    """Feeds cropped frames and emits ``FrameReady`` when they stabilize."""

    def __init__(
        self,
        roi: Roi | NormalizedRoi,
        *,
        upscale: int | None = None,
        debounce_ms: int = DEFAULT_DEBOUNCE_MS,
        text_filter: str = "none",
        diff_threshold: float = DEFAULT_DIFF_THRESHOLD,
        on_ready: Callable[[FrameReady], None] | None = None,
    ) -> None:
        if upscale is not None and upscale < 1:
            raise ValueError(f"upscale factor must be >= 1, got {upscale}")
        self._roi = roi
        self._upscale = upscale
        self._debounce_s = debounce_ms / 1000.0
        self._text_filter = text_filter
        self._diff_threshold = diff_threshold
        self._on_ready = on_ready
        self._state = GateState.IDLE
        self._last_hash: str | None = None
        self._last_arr: np.ndarray | None = None
        self._last_change: float = 0.0
        self._last_emitted: str | None = None
        self._last_emitted_arr: np.ndarray | None = None

    @property
    def state(self) -> GateState:
        return self._state

    @property
    def roi(self) -> Roi | NormalizedRoi:
        return self._roi

    def set_filter(self, mode: str) -> None:
        """Update the text-isolation filter used before hashing and emitting."""
        if mode != self._text_filter:
            self._text_filter = mode
            self.reset()

    def set_roi(self, roi: Roi | NormalizedRoi) -> None:
        """Update the active ROI and reset stability state."""
        self._roi = roi
        self.reset()

    def reset(self) -> None:
        """Forget all state (e.g. on ROM change)."""
        self._state = GateState.IDLE
        self._last_hash = None
        self._last_arr = None
        self._last_change = 0.0
        self._last_emitted = None
        self._last_emitted_arr = None

    def _is_similar(self, a: np.ndarray, b: np.ndarray | None) -> bool:
        if b is None or self._diff_threshold <= 0.0 or a.shape != b.shape:
            return False
        diff_ratio = float(np.any(np.abs(a - b) > 12, axis=-1).mean())
        return diff_ratio <= self._diff_threshold

    def feed(
        self,
        img: Image.Image,
        *,
        source_path: str | None = None,
        now: float | None = None,
    ) -> FrameReady | None:
        """Feed one full frame; returns the ``FrameReady`` event if emitted."""
        now = time.monotonic() if now is None else now
        crop = crop_roi(img, self._roi)
        if self._text_filter != "none":
            crop = isolate_text(crop, self._text_filter)
        h = frame_hash(crop)
        cur_arr = np.asarray(crop, dtype=np.int16) if self._diff_threshold > 0.0 else None

        if self._last_hash is None:
            # First frame establishes the baseline; nothing emitted yet.
            self._last_hash = h
            self._last_arr = cur_arr
            self._last_change = now
            return None

        unchanged = h == self._last_hash or (
            cur_arr is not None and self._is_similar(cur_arr, self._last_arr)
        )
        if unchanged:
            if (
                self._state is not GateState.STABLE
                and now - self._last_change >= self._debounce_s
            ):
                self._state = GateState.STABLE
                same_as_emitted = h == self._last_emitted or (
                    cur_arr is not None and self._is_similar(cur_arr, self._last_emitted_arr)
                )
                if not same_as_emitted:
                    return self._emit(h, crop, cur_arr, source_path, now)
            return None

        # Frame changed: restart the debounce window.
        self._last_hash = h
        self._last_arr = cur_arr
        self._last_change = now
        self._state = GateState.CHANGING
        return None

    def _emit(
        self,
        h: str,
        crop: Image.Image,
        cur_arr: np.ndarray | None,
        source_path: str | None,
        now: float,
    ) -> FrameReady:
        self._last_emitted = h
        self._last_emitted_arr = cur_arr
        factor = (
            self._upscale
            if self._upscale is not None
            else auto_upscale_factor(crop.width, crop.height)
        )
        ev = FrameReady(
            hash=h,
            image=upscale_nearest(crop, factor),
            source_path=source_path,
            timestamp=now,
        )
        if self._on_ready is not None:
            self._on_ready(ev)
        return ev