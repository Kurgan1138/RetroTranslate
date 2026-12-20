"""Focus EmuHawk and press Enter (Start) for the live overlay test."""

from __future__ import annotations

import ctypes
import sys
import time

user32 = ctypes.windll.user32
EnumProc = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_ssize_t)


def find_emuhawk() -> int | None:
    hits: list[int] = []

    def cb(hwnd: int, _l: int) -> bool:
        n = user32.GetWindowTextLengthW(hwnd)
        if n:
            buf = ctypes.create_unicode_buffer(n + 1)
            user32.GetWindowTextW(hwnd, buf, n + 1)
            # BizHawk titles look like "<ROM> [SYSTEM] - BizHawk".
            if buf.value.startswith("EmuHawk") or buf.value.endswith("- BizHawk"):
                hits.append(hwnd)
        return True

    user32.EnumWindows(EnumProc(cb), 0)
    return hits[0] if hits else None


def send_enter() -> None:
    KEYDOWN, KEYUP = 0x0001, 0x0002
    VK_RETURN = 0x0D

    class KEYBDINPUT(ctypes.Structure):
        _fields_ = [
            ("wVk", ctypes.c_ushort),
            ("wScan", ctypes.c_ushort),
            ("dwFlags", ctypes.c_ulong),
            ("time", ctypes.c_ulong),
            ("dwExtraInfo", ctypes.c_void_p),
        ]

    class INPUT(ctypes.Structure):
        class _INPUT(ctypes.Union):
            _fields_ = [("ki", KEYBDINPUT)]

        _fields_ = [("type", ctypes.c_uint), ("_pad", ctypes.c_ulong), ("u", _INPUT)]

    for flags in (KEYDOWN, KEYUP):
        inp = INPUT(type=1)
        inp.u.ki = KEYBDINPUT(wVk=VK_RETURN, dwFlags=flags)
        user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(INPUT))


def main() -> int:
    hwnd = find_emuhawk()
    if hwnd is None:
        print("FAIL: no EmuHawk window")
        return 1
    user32.SetForegroundWindow(hwnd)
    time.sleep(0.5)
    send_enter()
    print(f"pressed Enter on hwnd={hwnd}")
    return 0


if __name__ == "__main__":
    sys.exit(main())