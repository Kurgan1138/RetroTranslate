"""Offline unit tests for deterministic script-pointer discovery."""

from __future__ import annotations

import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.memory import MemoryHook, find_script_pointer  # noqa: E402


def test_find_script_pointer_uint16_exact_dos_near():
    """Simulates a PC-98 VN walking a uint16 near offset through DOS RAM."""
    seg_base = 0x60000
    text_addrs = [0x6B313, 0x6B372, 0x6B3B5]
    ptr_addr = 0x1234
    snaps = []
    for addr in text_addrs:
        buf = bytearray(0x80000)
        struct.pack_into("<H", buf, ptr_addr, addr - seg_base)
        snaps.append(bytes(buf))

    hits = find_script_pointer(snaps, text_addrs, domain="RAM", encoding="shift_jis")
    assert hits
    top = hits[0]
    assert top.ptr_addr == ptr_addr
    assert top.ptr_size == 2
    assert top.base_offset == seg_base
    assert top.slack == 0
    assert top.values == (0xB313, 0xB372, 0xB3B5)


def test_find_script_pointer_uint32_with_header_slack():
    """Matches a 32-bit pointer that crosses a 64 KB boundary with small slack."""
    base = 0x10000
    text_addrs = [0x6FFF0, 0x700E4, 0x701D4]
    ptr_vals = [0x5FFF0, 0x600E6, 0x601D2]  # +2 and -2 slack
    ptr_addr = 0x2000
    snaps = []
    for pv in ptr_vals:
        buf = bytearray(0x80000)
        struct.pack_into("<I", buf, ptr_addr, pv)
        snaps.append(bytes(buf))

    hits = find_script_pointer(snaps, text_addrs, domain="RAM", encoding="jis_le")
    assert hits
    assert hits[0].ptr_addr == ptr_addr
    assert hits[0].ptr_size == 4
    assert hits[0].base_offset == base
    assert hits[0].slack == 6


def test_find_script_pointer_rejects_non_advancing():
    buf = bytes(4096)
    assert find_script_pointer([buf, buf, buf], [100, 200, 300]) == []
    assert find_script_pointer([buf, buf, buf], [300, 200, 100]) == []


def test_memory_hook_pointer_profile_roundtrip():
    h = MemoryHook(
        domain="RAM",
        addr=0x1234,
        length=2,
        encoding="jis_le",
        end_bytes=(0,),
        ptr_size=2,
        base_offset=0x60000,
    )
    prof = h.to_profile()
    h2 = MemoryHook.from_profile(prof)
    assert h2.ptr_size == 2
    assert h2.base_offset == 0x60000
    assert h2.encoding == "jis_le"
