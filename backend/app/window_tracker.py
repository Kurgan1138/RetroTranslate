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


kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
_PROCESS_QUERY_LIMITED_INFORMATION = 0x1000


def _hwnd_process_name(hwnd: int) -> str:
    """Return lower-cased executable filename for *hwnd*, or '' on failure."""
    pid = wintypes.DWORD(0)
    user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
    if not pid.value:
        return ""
    handle = kernel32.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION, False, pid.value)
    if not handle:
        return ""
    try:
        buf = ctypes.create_unicode_buffer(512)
        size = wintypes.DWORD(len(buf))
        if kernel32.QueryFullProcessImageNameW(handle, 0, buf, ctypes.byref(size)):
            return buf.value.rsplit("\\", 1)[-1].lower()
    finally:
        kernel32.CloseHandle(handle)
    return ""


def find_emuhawk_client_rect(
    title_prefix: str = EmuHawkTitlePrefix,
    title_suffix: str = EmuHawkTitleSuffix,
) -> Rect | None:
    """Client-area rect of the largest visible BizHawk/EmuHawk window."""
    best: Rect | None = None
    best_area = 0

    def _cb(hwnd: int, _lparam: int) -> bool:
        nonlocal best, best_area
        if not user32.IsWindowVisible(hwnd):
            return True
        length = user32.GetWindowTextLengthW(hwnd)
        title = ""
        if length > 0:
            buf = ctypes.create_unicode_buffer(length + 1)
            user32.GetWindowTextW(hwnd, buf, length + 1)
            title = buf.value.strip()
        is_match = (
            title.startswith(title_prefix)
            or title.endswith(title_suffix)
            or "bizhawk" in title.lower()
        )
        if not is_match:
            if not title:
                return True
            is_match = _hwnd_process_name(hwnd) == "emuhawk.exe"
        if is_match:
            # Verify process if matched via generic "bizhawk" substring so browser tabs don't hijack.
            if (
                not title.startswith(title_prefix)
                and not title.endswith(title_suffix)
            ):
                pname = _hwnd_process_name(hwnd)
                if pname and pname != "emuhawk.exe":
                    return True
            rect = _client_rect(hwnd)
            if rect is None or rect.w < 100 or rect.h < 100:
                return True
            area = rect.w * rect.h
            if area > best_area:
                best = rect
                best_area = area
        return True

    user32.EnumWindows(_EnumWindowsProc(_cb), 0)
    return best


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