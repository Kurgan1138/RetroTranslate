"""Frame preprocessing for the vision pipeline (Task 1.3).

ROI cropping, nearest-integer upscaling of pixel fonts, and base64/PNG
encoding for the VLM, per ``docs/03-ai-pipelines.md`` §1.
"""

from __future__ import annotations

import base64
import io
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class Roi:
    """Dialogue-box region of interest in native frame pixels."""

    x: int
    y: int
    w: int
    h: int

    def __post_init__(self) -> None:
        if self.w <= 0 or self.h <= 0:
            raise ValueError(f"ROI must have positive size, got {self.w}x{self.h}")
        if self.x < 0 or self.y < 0:
            raise ValueError(f"ROI origin must be non-negative, got ({self.x}, {self.y})")

    def validate(self, img_w: int, img_h: int) -> None:
        if self.x + self.w > img_w or self.y + self.h > img_h:
            raise ValueError(
                f"ROI ({self.x}, {self.y}, {self.w}, {self.h}) exceeds frame "
                f"{img_w}x{img_h}"
            )

    def to_normalized(self, img_w: int, img_h: int) -> NormalizedRoi:
        """Convert this pixel ROI to resolution-independent [0, 1] fractions."""
        self.validate(img_w, img_h)
        return NormalizedRoi(
            x=self.x / img_w,
            y=self.y / img_h,
            w=self.w / img_w,
            h=self.h / img_h,
        )


@dataclass(frozen=True)
class NormalizedRoi:
    """Resolution-independent ROI in [0.0, 1.0] frame fractions."""

    x: float
    y: float
    w: float
    h: float

    def __post_init__(self) -> None:
        if self.w <= 0.0 or self.h <= 0.0:
            raise ValueError(f"NormalizedROI must have positive size, got {self.w}x{self.h}")
        if self.x < 0.0 or self.y < 0.0:
            raise ValueError(f"NormalizedROI origin must be >= 0, got ({self.x}, {self.y})")
        if self.x + self.w > 1.0 + 1e-9 or self.y + self.h > 1.0 + 1e-9:
            raise ValueError(
                f"NormalizedROI ({self.x}, {self.y}, {self.w}, {self.h}) exceeds 1.0"
            )

    def to_pixel_roi(self, img_w: int, img_h: int) -> Roi:
        """Resolve to clamped pixel coordinates for a frame of *img_w*x*img_h*."""
        x = max(0, min(img_w - 1, round(self.x * img_w)))
        y = max(0, min(img_h - 1, round(self.y * img_h)))
        w = max(1, min(img_w - x, round(self.w * img_w)))
        h = max(1, min(img_h - y, round(self.h * img_h)))
        return Roi(x=x, y=y, w=w, h=h)


def load_frame(path: str | Path) -> Image.Image:
    """Open a BizHawk ``capture_frame`` PNG as an RGB image."""
    with Image.open(path) as im:
        return im.convert("RGB")


def crop_roi(img: Image.Image, roi: Roi | NormalizedRoi) -> Image.Image:
    """Crop *img* to *roi* (pixel or normalized), validating bounds first."""
    px = roi.to_pixel_roi(img.width, img.height) if isinstance(roi, NormalizedRoi) else roi
    px.validate(img.width, img.height)
    return img.crop((px.x, px.y, px.x + px.w, px.y + px.h))


def auto_upscale_factor(width: int, height: int, *, max_dim: int = 1280) -> int:
    """Pick an integer nearest-neighbor scale factor based on crop size.

    Tiny 8-bit/16-bit dialogue crops (e.g. 224x56) get 2x-3x so pixel kanji
    stay crisp; already hi-res PSX/N64 crops (e.g. 560x140) stay at 1x.
    """
    if height <= 64 and width * 3 <= max_dim:
        return 3
    if height <= 128 and width * 2 <= max_dim:
        return 2
    return 1


def isolate_text(
    img: Image.Image,
    mode: str = "none",
    *,
    target_rgb: tuple[int, int, int] | None = None,
    tolerance: int = 85,
    lum_threshold: int = 200,
    max_saturation: int = 60,
    invert: bool = True,
) -> Image.Image:
    """Isolate foreground dialogue glyphs from translucent/busy backgrounds.

    Modes:
      - ``"none"``: return *img* unchanged.
      - ``"white"``: keep bright, low-saturation pixels (white/silver text).
      - ``"yellow"``: keep warm, saturated yellow/orange/gold pixels.
      - ``"color"``: keep pixels within Euclidean *tolerance* of *target_rgb*.

    When *invert* is True (default), matched text is rendered black on a pure
    white background (usually cleanest for VLMs/OCR).
    """
    if mode == "none":
        return img
    arr = np.asarray(img.convert("RGB"), dtype=np.int32)
    r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
    if mode == "white":
        lum = (r * 299 + g * 587 + b * 114) // 1000
        sat = np.maximum(np.maximum(r, g), b) - np.minimum(np.minimum(r, g), b)
        mask = (lum >= lum_threshold) & (sat <= max_saturation)
    elif mode == "yellow":
        sat = np.maximum(np.maximum(r, g), b) - np.minimum(np.minimum(r, g), b)
        mask = (r >= 170) & (g >= 100) & (b <= 115) & (r >= g - 15) & (sat >= 80)
    elif mode == "color":
        if target_rgb is None:
            raise ValueError("target_rgb is required for mode='color'")
        tr, tg, tb = target_rgb
        dist2 = (r - tr) ** 2 + (g - tg) ** 2 + (b - tb) ** 2
        mask = dist2 <= tolerance * tolerance
    else:
        raise ValueError(f"unknown isolate_text mode: {mode!r}")

    if invert:
        out = np.where(mask, np.uint8(0), np.uint8(255))
    else:
        out = np.where(mask, np.uint8(255), np.uint8(0))
    return Image.fromarray(out, mode="L").convert("RGB")


def upscale_nearest(img: Image.Image, factor: int) -> Image.Image:
    """Integer nearest-neighbor upscale (1x=no-op, 2x/3x for pixel fonts)."""
    if factor < 1:
        raise ValueError(f"upscale factor must be >= 1, got {factor}")
    if factor == 1:
        return img.copy()
    # Image.Resampling.NEAREST is the typed form of the legacy Image.NEAREST.
    return img.resize(
        (img.width * factor, img.height * factor), Image.Resampling.NEAREST
    )


def encode_png_b64(img: Image.Image) -> str:
    """Base64-encode *img* as a PNG payload."""
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def to_data_url(img: Image.Image) -> str:
    """Base64 PNG data URL suitable for OpenAI-compatible vision messages."""
    return f"data:image/png;base64,{encode_png_b64(img)}"