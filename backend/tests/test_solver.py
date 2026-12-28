"""Offline unit tests for the deterministic .tbl solver."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.memory import (  # noqa: E402
    Tbl,
    char_pattern,
    diff_chain,
    find_relative_matches,
    solve_bijection,
)


def _put(buf: bytes, off: int, data: bytes) -> bytes:
    return buf[:off] + data + buf[off + len(data) :]


def test_char_pattern_canonical():
    assert char_pattern("ABAC") == (0, 1, 0, 2)
    assert char_pattern("ももの") == (0, 0, 1)


def test_relative_search_final_fantasy_nes_style_ascii():
    """Final Fantasy (NES) famously maps A=0x8A..Z=0xA3, a=0xA4..z=0xBD."""
    delta = ord("A") - 0x8A
    tbl = {cp - delta: chr(cp) for cp in range(ord("A"), ord("Z") + 1)}
    tbl.update({0xFF: "!"})
    text = "WARRIOR"
    encoded = bytes(next(b for b, c in tbl.items() if c == ch) for ch in text)
    ram = _put(bytes(range(256)) * 4, 300, encoded)

    hits = find_relative_matches(ram, text)
    assert hits
    top = hits[0]
    assert top.addr == 300
    assert top.method == "relative"
    # Extrapolated the entire A-Z alphabet!
    assert top.mapping[0x8A] == "A"
    assert top.mapping[0xA3] == "Z"


def test_solve_bijection_scrambled_japanese_table():
    """Works even when byte assignments are completely arbitrary/non-linear."""
    texts = [
        "あいうえおあいう",
        "かきくけこあいう",
        "さしすせそかきく",
    ]
    chars = sorted({c for t in texts for c in t})
    # Arbitrary scrambled byte mapping.
    c2b = {c: (0x37 + idx * 7) % 256 for idx, c in enumerate(chars)}
    base = b"\x00" * 4096
    snaps = [_put(base, 0x420, bytes(c2b[c] for c in t)) for t in texts]
    regions = diff_chain(snaps, gap=2)

    hits = solve_bijection(snaps, texts, regions=regions)
    assert hits
    top = hits[0]
    assert top.addr == 0x420
    assert top.form == "nfc"
    decoded = Tbl(top.mapping).decode(snaps[0][top.addr : top.addr + len(texts[0])])
    assert decoded == texts[0]


def test_solve_bijection_nfd_dakuten_split():
    """NES/GB/SNES games that encode voiced kana as base + dakuten (2 bytes)."""
    import unicodedata

    texts = ["がぎぐげご", "ざじずぜぞ", "ばびぶべぼ"]
    nfd = [unicodedata.normalize("NFD", t) for t in texts]
    chars = sorted({c for s in nfd for c in s})
    c2b = {c: 0x10 + i * 3 for i, c in enumerate(chars)}
    base = b"\x00" * 2048
    snaps = [_put(base, 0x200, bytes(c2b[c] for c in s)) for s in nfd]
    regions = diff_chain(snaps, gap=2)

    hits = solve_bijection(snaps, texts, regions=regions)
    assert hits
    assert hits[0].addr == 0x200
    assert hits[0].form == "nfd"
    assert "\u3099" in hits[0].mapping.values()


def test_solve_bijection_snes_tile16_with_attr_bits():
    """SNES 16x16 BG tilemaps store 4-byte-strided uint16 words (tile ID & 0x03FF)."""
    import struct

    texts = [
        "だいじょうぶかい",
        "みんなはどこへい",
        "しまったんだ！？",
    ]
    chars = sorted({c for t in texts for c in t})
    c2t = {c: 0x080 + i * 2 for i, c in enumerate(chars)}
    attr = 0x2400  # palette 1 + priority 1 bits
    base = bytearray(4096)
    snaps: list[bytes] = []
    for t in texts:
        buf = bytearray(base)
        for idx, ch in enumerate(t):
            tid = c2t[ch]
            off = 0x480 + idx * 4
            struct.pack_into("<H", buf, off, attr | tid)
            struct.pack_into("<H", buf, off + 2, attr | (tid + 1))
        snaps.append(bytes(buf))
    regions = diff_chain(snaps, gap=4)

    hits = solve_bijection(snaps, texts, regions=regions, stride=4, mask=0x03FF)
    assert hits
    top = hits[0]
    assert top.addr == 0x480
    assert top.stride == 4
    assert top.mask == 0x03FF
    assert Tbl(top.mapping).decode_tile16(
        snaps[0][top.addr : top.addr + len(texts[0]) * 4]
    ) == texts[0]

