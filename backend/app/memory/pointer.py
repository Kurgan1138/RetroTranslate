"""Deterministic script-pointer finder for DOS / PC-98 / VN engines.

Many visual novels and RPGs load an entire scenario script file into RAM and
advance a 2-byte (x86 near offset) or 4-byte read pointer through it as each
dialogue line prints. Given 3 RAM snapshots and the text offsets matched on
each step, :func:`find_script_pointer` locates the pointer variable in <5 ms
using vectorized NumPy diffs — zero LLM calls required.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PointerMatch:
    """A candidate script-pointer address inside a RAM domain."""

    domain: str
    ptr_addr: int
    ptr_size: int  # 2 (uint16 LE) or 4 (uint32 LE)
    base_offset: int  # script segment base: text_addr = base_offset + ptr_val
    encoding: str
    slack: int  # total |delta_ptr - delta_text| across steps (0 = exact)
    values: tuple[int, ...]


def find_script_pointer(
    snapshots: Sequence[bytes],
    text_addrs: Sequence[int],
    *,
    domain: str = "RAM",
    encoding: str = "shift_jis",
    max_slack: int = 16,
    max_matches: int = 5,
) -> list[PointerMatch]:
    """Find uint16/uint32 LE pointers whose deltas track *text_addrs*.

    Requires at least 3 snapshots and 3 strictly increasing *text_addrs*.
    Returns candidates sorted by ``(slack, ptr_size, ptr_addr)``.
    """
    n = min(len(snapshots), len(text_addrs))
    if n < 3:
        return []
    addrs = [int(a) for a in text_addrs[:n]]
    if not all(addrs[i] < addrs[i + 1] for i in range(n - 1)):
        return []
    d_expected = [addrs[i + 1] - addrs[i] for i in range(n - 1)]
    min_len = min(len(s) for s in snapshots[:n])

    matches: list[PointerMatch] = []
    for ptr_size, dtype in ((2, np.dtype("<u2")), (4, np.dtype("<u4"))):
        # Align snapshot length to element size.
        byte_len = min_len - (min_len % ptr_size)
        if byte_len < ptr_size:
            continue
        arrays = [
            np.frombuffer(snapshots[i][:byte_len], dtype=dtype).astype(np.int64)
            for i in range(n)
        ]
        ok = np.ones(arrays[0].shape[0], dtype=bool)
        total_slack = np.zeros(arrays[0].shape[0], dtype=np.int64)
        for i, d_exp in enumerate(d_expected):
            diff = arrays[i + 1] - arrays[i]
            slack = np.abs(diff - d_exp)
            ok &= (diff > 0) & (slack <= max_slack)
            total_slack += slack

        # Require base_offset = text_addr[0] - ptr_val[0] >= 0 and fits in RAM.
        base = addrs[0] - arrays[0]
        ok &= base >= 0
        for i in range(n):
            ok &= (base + arrays[i]) < min_len

        idxs = np.flatnonzero(ok)
        for idx in idxs:
            p_addr = int(idx) * ptr_size
            vals = tuple(int(arrays[i][idx]) for i in range(n))
            matches.append(
                PointerMatch(
                    domain=domain,
                    ptr_addr=p_addr,
                    ptr_size=ptr_size,
                    base_offset=int(base[idx]),
                    encoding=encoding,
                    slack=int(total_slack[idx]),
                    values=vals,
                )
            )

    # Prefer conventional RAM (< 0xA0000) first, then avoid PC-98 BGR VRAM
    # (0xA8000-0xBFFFF, which often has 0x8000-spaced bitmap coincidences),
    # then smallest slack, pointer size, and address.
    def _rank(m: PointerMatch) -> tuple[int, int, int, int]:
        if m.ptr_addr < 0xA0000:
            zone = 0
        elif 0xA8000 <= m.ptr_addr < 0xC0000:
            zone = 2
        else:
            zone = 1
        return (zone, m.slack, m.ptr_size, m.ptr_addr)

    matches.sort(key=_rank)
    return matches[:max_matches]
