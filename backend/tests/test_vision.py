"""Offline tests for the vision pipeline (Task 1.3).

The headline test simulates a typewriter dialogue: frames whose cropped
region changes every step, then holds — exactly one FrameReady must fire
after printing finishes.
"""

from __future__ import annotations

import base64
import sys
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.vision import (  # noqa: E402
    FrameReady,
    GateState,
    NormalizedRoi,
    Roi,
    StabilityGate,
    auto_upscale_factor,
    crop_roi,
    encode_png_b64,
    frame_hash,
    isolate_text,
    load_frame,
    to_data_url,
    upscale_nearest,
)

W, H = 256, 224
ROI = Roi(x=0, y=152, w=256, h=64)


def typewriter_frame(step: int) -> Image.Image:
    """Black frame with a white 'text' bar growing by 8px per step."""
    img = Image.new("RGB", (W, H), (0, 0, 0))
    d = ImageDraw.Draw(img)
    if step > 0:
        d.rectangle((8, 160, 8 + step * 8, 200), fill=(255, 255, 255))
    return img


def gate(events: list[FrameReady] | None = None, **kw) -> StabilityGate:
    kw.setdefault("roi", ROI)
    if events is not None:
        kw["on_ready"] = events.append
    return StabilityGate(**kw)


# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------

def test_crop_roi_bounds_and_values():
    img = Image.new("RGB", (W, H), (0, 0, 0))
    img.putpixel((10, 20), (255, 0, 0))
    crop = crop_roi(img, Roi(10, 20, 30, 40))
    assert crop.size == (30, 40)
    assert crop.getpixel((0, 0)) == (255, 0, 0)

    with pytest.raises(ValueError):
        crop_roi(img, Roi(250, 220, 30, 40))  # exceeds frame
    with pytest.raises(ValueError):
        Roi(0, 0, 0, 10)  # zero width
    with pytest.raises(ValueError):
        Roi(-1, 0, 10, 10)  # negative origin


def test_upscale_nearest_blocks():
    img = Image.new("RGB", (2, 2), (0, 0, 0))
    img.putpixel((0, 0), (255, 0, 0))
    img.putpixel((1, 1), (255, 0, 0))
    up = upscale_nearest(img, 3)
    assert up.size == (6, 6)
    # Each source pixel became a crisp 3x3 block (nearest, not blurred).
    assert up.getpixel((0, 0)) == (255, 0, 0)
    assert up.getpixel((2, 2)) == (255, 0, 0)
    assert up.getpixel((3, 0)) == (0, 0, 0)  # source (1,0) block
    assert up.getpixel((0, 3)) == (0, 0, 0)  # source (0,1) block
    up1 = upscale_nearest(img, 1)
    assert up1.size == (2, 2)
    with pytest.raises(ValueError):
        upscale_nearest(img, 0)


def test_frame_hash_sensitivity():
    a = typewriter_frame(3)
    b = typewriter_frame(3)
    c = typewriter_frame(4)
    assert frame_hash(a) == frame_hash(b)
    assert frame_hash(a) != frame_hash(c)


def test_load_frame_and_encoding(tmp_path):
    src = typewriter_frame(5)
    p = tmp_path / "frame.png"
    src.save(p, format="PNG")
    loaded = load_frame(p)
    assert loaded.mode == "RGB"
    assert loaded.size == (W, H)

    url = to_data_url(loaded)
    assert url.startswith("data:image/png;base64,")
    raw = base64.b64decode(url.split(",", 1)[1])
    assert raw.startswith(b"\x89PNG")
    assert encode_png_b64(loaded) == url.split(",", 1)[1]


# ---------------------------------------------------------------------------
# Stability gate
# ---------------------------------------------------------------------------

def test_typewriter_emits_exactly_once_after_printing():
    """Done-when criterion: 1 FrameReady after the typewriter finishes."""
    events: list[FrameReady] = []
    g = gate(events, upscale=2)

    t = 0.0
    for step in range(10):  # printing: a new frame every 50ms
        assert g.feed(typewriter_frame(step), now=t) is None
        t += 0.05
    assert g.state is GateState.CHANGING

    # Held stable: first feed past the 200ms debounce emits, later ones don't.
    assert g.feed(typewriter_frame(10), now=t) is None  # t=0.50, 50ms held
    assert g.feed(typewriter_frame(10), now=t + 0.1) is None  # 150ms held
    ev = g.feed(typewriter_frame(10), now=t + 0.25)  # 300ms held -> emit
    assert ev is not None
    assert g.feed(typewriter_frame(10), now=t + 1.0) is None  # still held
    assert g.state is GateState.STABLE

    assert len(events) == 1
    assert events[0] is ev
    assert ev.timestamp >= t + 0.2
    assert ev.image.size == (256 * 2, 64 * 2)  # cropped + 2x upscaled
    assert ev.hash == frame_hash(crop_roi(typewriter_frame(10), ROI))


def test_static_screen_emits_once():
    events: list[FrameReady] = []
    g = gate(events)
    t = 0.0
    for _ in range(20):
        g.feed(typewriter_frame(6), now=t)
        t += 0.05
    assert len(events) == 1
    assert g.state is GateState.STABLE


def test_two_dialogue_lines_emit_twice():
    events: list[FrameReady] = []
    g = gate(events)
    t = 0.0
    for step in range(6):
        g.feed(typewriter_frame(step), now=t)
        t += 0.05
    g.feed(typewriter_frame(5), now=t + 0.3)  # line A held stable -> emit
    assert len(events) == 1

    t += 0.5
    for step in range(7, 12):
        g.feed(typewriter_frame(step), now=t)
        t += 0.05
    g.feed(typewriter_frame(11), now=t + 0.3)  # line B held stable -> emit
    assert len(events) == 2
    assert events[0].hash != events[1].hash
    assert events[1].timestamp > events[0].timestamp


def test_no_reemit_for_unchanged_line():
    events: list[FrameReady] = []
    g = gate(events)
    t = 0.0
    g.feed(typewriter_frame(4), now=t)
    g.feed(typewriter_frame(4), now=t + 0.3)  # emit A
    assert len(events) == 1
    g.feed(typewriter_frame(4), now=t + 1.0)  # same line held -> silent
    assert len(events) == 1

    g.feed(typewriter_frame(9), now=t + 1.5)  # line B
    g.feed(typewriter_frame(9), now=t + 1.8)  # emit B
    assert len(events) == 2
    g.feed(typewriter_frame(4), now=t + 2.3)  # back to A
    g.feed(typewriter_frame(4), now=t + 2.6)  # held -> emit again
    assert len(events) == 3
    assert events[2].hash == events[0].hash


def test_reset_forgets_state():
    events: list[FrameReady] = []
    g = gate(events)
    g.feed(typewriter_frame(4), now=0.0)
    g.feed(typewriter_frame(4), now=0.3)
    assert len(events) == 1

    g.reset()
    assert g.state is GateState.IDLE
    g.feed(typewriter_frame(4), now=1.0)
    g.feed(typewriter_frame(4), now=1.3)
    assert len(events) == 2  # re-armed after ROM change


def test_gate_rejects_bad_upscale():
    with pytest.raises(ValueError):
        StabilityGate(roi=ROI, upscale=0)


def test_normalized_roi_and_auto_upscale_across_resolutions():
    """NormalizedRoi + auto upscale adapt cleanly from 256x224 to 640x480 PSX."""
    norm = Roi(16, 152, 224, 56).to_normalized(256, 224)
    assert norm.to_pixel_roi(256, 224) == Roi(16, 152, 224, 56)

    # Low-res SNES/NES crop (height <= 64) -> 3x
    assert auto_upscale_factor(224, 56) == 3
    # Medium crop (65..128) -> 2x
    assert auto_upscale_factor(320, 96) == 2
    # Hi-res PSX 640x480 crop (height > 128) -> 1x
    psx_roi = norm.to_pixel_roi(640, 480)
    assert psx_roi.w == 560 and psx_roi.h == 120
    assert auto_upscale_factor(560, 140) == 1

    g = StabilityGate(roi=norm, debounce_ms=100)
    f_low = Image.new("RGB", (256, 224), (10, 20, 30))
    f_hi = Image.new("RGB", (640, 480), (40, 50, 60))
    assert g.feed(f_low, now=0.0) is None
    ev1 = g.feed(f_low, now=0.2)
    assert ev1 is not None
    assert ev1.image.size == (224 * 3, 56 * 3)

    # Mid-game switch to 640x480 still crops without error.
    assert g.feed(f_hi, now=0.3) is None
    ev2 = g.feed(f_hi, now=0.5)
    assert ev2 is not None
    assert ev2.image.size == (psx_roi.w * 2, psx_roi.h * 2)

    g.set_roi(Roi(0, 0, 100, 100))
    assert g.state is GateState.IDLE


def test_isolate_text_modes():
    img = Image.new("RGB", (4, 1), (80, 90, 110))
    img.putpixel((0, 0), (255, 255, 255))  # white text
    img.putpixel((1, 0), (250, 190, 30))   # yellow/orange text
    img.putpixel((2, 0), (100, 100, 120))  # muted translucent bg
    img.putpixel((3, 0), (20, 200, 220))   # cyan text

    assert isolate_text(img, "none") is img

    w = isolate_text(img, "white")
    assert w.getpixel((0, 0)) == (0, 0, 0)
    assert w.getpixel((2, 0)) == (255, 255, 255)

    y = isolate_text(img, "yellow")
    assert y.getpixel((1, 0)) == (0, 0, 0)
    assert y.getpixel((0, 0)) == (255, 255, 255)
    assert y.getpixel((2, 0)) == (255, 255, 255)

    c = isolate_text(img, "color", target_rgb=(20, 200, 220), tolerance=20)
    assert c.getpixel((3, 0)) == (0, 0, 0)
    assert c.getpixel((2, 0)) == (255, 255, 255)

    with pytest.raises(ValueError):
        isolate_text(img, "color")
    with pytest.raises(ValueError):
        isolate_text(img, "bogus")


def test_blinking_cursor_does_not_reset_debounce():
    """Small (<0.8%) blinking cursor/billboard pixels still stabilize and emit once."""
    events: list[FrameReady] = []
    g = gate(events, debounce_ms=200)

    def frame_with_blink(on: bool) -> Image.Image:
        im = typewriter_frame(5)
        if on:
            d = ImageDraw.Draw(im)
            # 6x6 blinking arrow inside ROI (36 / 16384 = 0.22% < 0.8%).
            d.rectangle((240, 200, 245, 205), fill=(255, 255, 0))
        return im

    g.feed(frame_with_blink(False), now=0.0)
    g.feed(frame_with_blink(True), now=0.08)
    g.feed(frame_with_blink(False), now=0.16)
    ev = g.feed(frame_with_blink(True), now=0.24)
    assert ev is not None
    # Keeps blinking after emit -> must NOT re-emit.
    assert g.feed(frame_with_blink(False), now=0.50) is None
    assert g.feed(frame_with_blink(True), now=0.70) is None
    assert len(events) == 1


def test_detect_text_roi_tracks_top_and_middle_boxes():
    from app.vision import detect_text_roi

    # Empty dark frame -> None
    empty = Image.new("RGB", (256, 224), (20, 20, 40))
    assert detect_text_roi(empty, "white") is None
    assert detect_text_roi(empty, "none") is None

    # Dialogue box near top of screen (white glyphs on dark box)
    top_img = empty.copy()
    d = ImageDraw.Draw(top_img)
    for row in (24, 38):
        for col in range(20, 200, 14):
            d.rectangle((col, row, col + 9, row + 9), fill=(250, 250, 250))
    top_roi = detect_text_roi(top_img, "white")
    assert top_roi is not None
    assert top_roi.y < 30 and top_roi.y + top_roi.h < 70
    assert top_roi.x < 24 and top_roi.x + top_roi.w > 190

    # Big post-fight box in middle of screen (yellow glyphs)
    mid_img = empty.copy()
    d2 = ImageDraw.Draw(mid_img)
    for row in (88, 104, 120):
        for col in range(40, 220, 14):
            d2.rectangle((col, row, col + 9, row + 9), fill=(255, 220, 40))
    mid_roi = detect_text_roi(mid_img, "yellow")
    assert mid_roi is not None
    assert 75 <= mid_roi.y <= 90 and mid_roi.y + mid_roi.h >= 128
    assert mid_roi.x < 44 and mid_roi.x + mid_roi.w > 215