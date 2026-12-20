"""EmuHawk window tracking for the overlay (Task 1.5).

Polls the BizHawk client-area rectangle at ~10 Hz (per
``docs/04-overlay-and-ux.md``) so the transparent overlay can be
repositioned/resized to match the game window seamlessly. Uses only
``ctypes`` + user32 — no third-party deps.
"""

from __future__ import annotations

import ctypes
from collections.abc import Callable
from ctypes import wintypes
from typing import NamedTuple

EmuHawkTitlePrefix = "EmuHawk"
#: BizHawk titles look like "<ROM> [SYSTEM] - BizHawk".
EmuHawkTitleSuffix = "- BizHawk"

user32 = ctypes.windll.user32  # type: ignore[attr-defined]
try:
    ctypes.windll.shcore.SetProcessDpiAwareness(2)  # per-monitor DPI aware
except Exception:
    try:
        user32.SetProcessDPIAware()
    except Exception:
        pass


class Rect(NamedTuple):
    x: int
    y: int
    w: int
    h: int


_EnumWindowsProc = ctypes.WINFUNCTYPE(
    wintypes.BOOL, wintypes.HWND, wintypes.LPARAM
)


def _client_rect(hwnd: int) -> Rect | None:
    rect = wintypes.RECT()
    if not user32.GetClientRect(hwnd, ctypes.byref(rect)):
        return None
    w = rect.right - rect.left
    h = rect.bottom - rect.top
    pt = wintypes.POINT(rect.left, rect.top)
    if not user32.ClientToScreen(hwnd, ctypes.byref(pt)):
        return None
    return Rect(pt.x, pt.y, w, h)


def find_emuhawk_client_rect(
    title_prefix: str = EmuHawkTitlePrefix,
    title_suffix: str = EmuHawkTitleSuffix,
) -> Rect | None:
    """Client-area rect of the first visible BizHawk window."""
    found: Rect | None = None

    def _cb(hwnd: int, _lparam: int) -> bool:
        nonlocal found
        if not user32.IsWindowVisible(hwnd):
            return True
        length = user32.GetWindowTextLengthW(hwnd)
        if length <= 0:
            return True
        buf = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(hwnd, buf, length + 1)
        if buf.value.startswith(title_prefix) or buf.value.endswith(title_suffix):
            found = _client_rect(hwnd)
            return False  # stop enumerating
        return True

    user32.EnumWindows(_EnumWindowsProc(_cb), 0)
    return found


class WindowTracker:
    """Polls *finder* and reports rect changes as ``(rect, changed)``."""

    def __init__(
        self,
        finder: Callable[[], Rect | None] = find_emuhawk_client_rect,
    ) -> None:
        self._finder = finder
        self._last: Rect | None = None

    def poll(self) -> tuple[Rect | None, bool]:
        """Return ``(rect, changed)``; *changed* is True when it differs."""
        rect = self._finder()
        changed = rect != self._last
        self._last = rect
        return rect, changed