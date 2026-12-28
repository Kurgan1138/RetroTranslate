"""Vision pipeline: ROI crop, pixel-font upscale, stability gate (Task 1.3)."""

from .preprocess import (
    NormalizedRoi,
    Roi,
    auto_upscale_factor,
    crop_roi,
    detect_text_roi,
    encode_png_b64,
    isolate_text,
    load_frame,
    to_data_url,
    upscale_nearest,
)
from .stability import (
    DEFAULT_DEBOUNCE_MS,
    FrameReady,
    GateState,
    StabilityGate,
    frame_hash,
)

__all__ = [
    "DEFAULT_DEBOUNCE_MS",
    "FrameReady",
    "GateState",
    "NormalizedRoi",
    "Roi",
    "StabilityGate",
    "auto_upscale_factor",
    "crop_roi",
    "detect_text_roi",
    "encode_png_b64",
    "frame_hash",
    "isolate_text",
    "load_frame",
    "to_data_url",
    "upscale_nearest",
]