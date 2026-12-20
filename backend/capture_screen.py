"""Capture the EmuHawk client area + the current ROI crop for inspection."""

import sys
from pathlib import Path

from PIL import ImageGrab

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "backend"))

from app.window_tracker import find_emuhawk_client_rect  # noqa: E402

rect = find_emuhawk_client_rect()
print("client rect:", rect)
if rect is None:
    sys.exit(1)

img = ImageGrab.grab(bbox=(rect.x, rect.y, rect.x + rect.w, rect.y + rect.h))
img.save(REPO / ".tmp_game.png")
print("saved", REPO / ".tmp_game.png", img.size)

# ROI crop matching the e2e client's normalized box.
x, y, w, h = 0.02, 0.62, 0.96, 0.33
px = rect
crop = img.crop(
    (
        int(px.w * x),
        int(px.h * y),
        int(px.w * (x + w)),
        int(px.h * (y + h)),
    )
)
crop = crop.resize((crop.width * 3, crop.height * 3))
crop.save(REPO / ".tmp_roi.png")
print("saved", REPO / ".tmp_roi.png", crop.size)