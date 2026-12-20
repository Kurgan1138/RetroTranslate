"""List all visible top-level window titles (debug helper)."""

import ctypes

u = ctypes.windll.user32
Proc = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_ssize_t)
titles: list[tuple[int, str]] = []


def cb(hwnd: int, _l: int) -> bool:
    n = u.GetWindowTextLengthW(hwnd)
    if n and u.IsWindowVisible(hwnd):
        buf = ctypes.create_unicode_buffer(n + 1)
        u.GetWindowTextW(hwnd, buf, n + 1)
        titles.append((hwnd, buf.value))
    return True


u.EnumWindows(Proc(cb), 0)
for h, t in titles:
    print(h, repr(t))