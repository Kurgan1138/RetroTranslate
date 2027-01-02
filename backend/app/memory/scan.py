"""Byte-pattern scanners for standard text encodings (Task 2.2).

Implements the ``search_encoding`` tool from ``docs/03-ai-pipelines.md`` §2:
scan RAM/VRAM snapshots for a known dialogue string encoded as Shift-JIS,
ASCII, or UTF-8. 32-bit/CD-era games (PS1, Saturn, PC-Engine CD) usually
store dialogue in one of these; 8/16-bit consoles use custom tables, which
:class:`~app.memory.tbl.Tbl` handles.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

#: Encodings tried by :func:`scan_all`, in preference order.
DEFAULT_ENCODINGS: tuple[str, ...] = (
    "shift_jis",
    "cp932",
    "euc_jp",
    "ascii",
    "utf-8",
    "pc98_tvram",
    "jis_le",
    "jis_be",
)


@dataclass(frozen=True)
class TextHit:
    """A match of *text* in a snapshot at *offset*, encoded as *encoding*."""

    encoding: str
    offset: int


def encode_pc98_tvram(text: str) -> bytes:
    """Encode *text* into PC-98 Text VRAM format (``0xA0000-0xA1FFF``).

    - ASCII / half-width ANK characters occupy 2 bytes: ``[byte, 0x00]``.
    - Full-width JIS X 0208 characters occupy 4 bytes (left + right half cells):
      ``[jis_hi - 0x20, jis_lo, jis_hi + 0x60, jis_lo]``.
    """
    out = bytearray()
    for ch in text:
        cp = ord(ch)
        if cp < 0x80:
            out.extend((cp, 0x00))
            continue
        if 0xFF61 <= cp <= 0xFF9F:
            out.extend((ch.encode("cp932")[0], 0x00))
            continue
        enc = ch.encode("euc_jp")
        if len(enc) != 2 or enc[0] < 0xA1 or enc[1] < 0xA1:
            raise UnicodeEncodeError("pc98_tvram", ch, 0, 1, "not representable in JIS X 0208")
        jis_hi = enc[0] & 0x7F
        jis_lo = enc[1] & 0x7F
        if jis_hi < 0x21 or jis_hi > 0x7E:
            raise UnicodeEncodeError("pc98_tvram", ch, 0, 1, "JIS row out of range")
        out.extend((jis_hi - 0x20, jis_lo, jis_hi + 0x60, jis_lo))
    return bytes(out)


def decode_pc98_tvram(data: bytes) -> str:
    """Decode PC-98 Text VRAM cells back into Unicode text."""
    out: list[str] = []
    n = len(data) - (len(data) % 2)
    for i in range(0, n, 2):
        hi = data[i]
        lo = data[i + 1]
        if lo == 0x00:
            if hi == 0x00 or hi == 0x20:
                out.append(" ")
            elif hi >= 0x21:
                out.append(bytes([hi]).decode("cp932", errors="ignore"))
        else:
            # Skip right-half duplicate cell of a full-width kanji.
            if hi >= 0x80:
                continue
            jis_hi = hi + 0x20
            jis_lo = lo
            if 0x21 <= jis_hi <= 0x7E and 0x21 <= jis_lo <= 0x7E:
                out.append(bytes([jis_hi | 0x80, jis_lo | 0x80]).decode("euc_jp", errors="ignore"))
    return "".join(out).strip()


def encode_jis_le(text: str) -> bytes:
    """Encode *text* as little-endian JIS X 0208 (``[lo, hi]`` per glyph)."""
    out = bytearray()
    for ch in text:
        cp = ord(ch)
        if cp < 0x80:
            out.append(cp)
            continue
        enc = ch.encode("euc_jp")
        if len(enc) != 2 or enc[0] < 0xA1 or enc[1] < 0xA1:
            raise UnicodeEncodeError("jis_le", ch, 0, 1, "not representable in JIS X 0208")
        out.extend((enc[1] & 0x7F, enc[0] & 0x7F))
    return bytes(out)


def decode_jis_le(data: bytes) -> str:
    """Decode little-endian JIS X 0208 (``[lo, hi]``) bytes into Unicode text."""
    out: list[str] = []
    i = 0
    n = len(data)
    while i < n:
        b = data[i]
        if b == 0x00:
            if out and out[-1] != "\n":
                out.append("\n")
            i += 1
            continue
        if i + 1 < n:
            lo, hi = b, data[i + 1]
            if 0x21 <= hi <= 0x7E and 0x21 <= lo <= 0x7E:
                out.append(bytes([hi | 0x80, lo | 0x80]).decode("euc_jp", errors="ignore"))
                i += 2
                continue
        if 0x20 <= b <= 0x7E:
            out.append(chr(b))
        i += 1
    return "".join(out).strip()


def encode_jis_be(text: str) -> bytes:
    """Encode *text* as big-endian JIS X 0208 (``[hi, lo]`` per glyph)."""
    out = bytearray()
    for ch in text:
        cp = ord(ch)
        if cp < 0x80:
            out.append(cp)
            continue
        enc = ch.encode("euc_jp")
        if len(enc) != 2 or enc[0] < 0xA1 or enc[1] < 0xA1:
            raise UnicodeEncodeError("jis_be", ch, 0, 1, "not representable in JIS X 0208")
        out.extend((enc[0] & 0x7F, enc[1] & 0x7F))
    return bytes(out)


def decode_jis_be(data: bytes) -> str:
    """Decode big-endian JIS X 0208 (``[hi, lo]``) bytes into Unicode text."""
    out: list[str] = []
    i = 0
    n = len(data)
    while i < n:
        b = data[i]
        if b == 0x00:
            if out and out[-1] != "\n":
                out.append("\n")
            i += 1
            continue
        if i + 1 < n:
            hi, lo = b, data[i + 1]
            if 0x21 <= hi <= 0x7E and 0x21 <= lo <= 0x7E:
                out.append(bytes([hi | 0x80, lo | 0x80]).decode("euc_jp", errors="ignore"))
                i += 2
                continue
        if 0x20 <= b <= 0x7E:
            out.append(chr(b))
        i += 1
    return "".join(out).strip()


#: AliceSoft System 2/3 1-byte JIS X 0201 -> hiragana/punctuation map (0xA1..0xDF).
_ALICESOFT_1BYTE: dict[int, str] = {
    0xA1: "。", 0xA2: "「", 0xA3: "」", 0xA4: "、", 0xA5: "・",
    0xA6: "を", 0xA7: "ぁ", 0xA8: "ぃ", 0xA9: "ぅ", 0xAA: "ぇ",
    0xAB: "ぉ", 0xAC: "ゃ", 0xAD: "ゅ", 0xAE: "ょ", 0xAF: "っ",
    0xB0: "ー",
    0xB1: "あ", 0xB2: "い", 0xB3: "う", 0xB4: "え", 0xB5: "お",
    0xB6: "か", 0xB7: "き", 0xB8: "く", 0xB9: "け", 0xBA: "こ",
    0xBB: "さ", 0xBC: "し", 0xBD: "す", 0xBE: "せ", 0xBF: "そ",
    0xC0: "た", 0xC1: "ち", 0xC2: "つ", 0xC3: "て", 0xC4: "と",
    0xC5: "な", 0xC6: "に", 0xC7: "ぬ", 0xC8: "ね", 0xC9: "の",
    0xCA: "は", 0xCB: "ひ", 0xCC: "ふ", 0xCD: "へ", 0xCE: "ほ",
    0xCF: "ま", 0xD0: "み", 0xD1: "む", 0xD2: "め", 0xD3: "も",
    0xD4: "や", 0xD5: "ゆ", 0xD6: "よ",
    0xD7: "ら", 0xD8: "り", 0xD9: "る", 0xDA: "れ", 0xDB: "ろ",
    0xDC: "わ", 0xDD: "ん",
    0xDE: "゛", 0xDF: "゜",
}


def decode_alicesoft_sjis(raw: bytes) -> str:
    """Decode AliceSoft System 2/3 hybrid Shift-JIS + 1-byte hiragana script bytes."""
    out: list[str] = []
    i = 0
    n = len(raw)
    while i < n:
        b = raw[i]
        if b == 0x00:
            out.append("\n")
            i += 1
        elif b == 0x52:  # 'R' = newline opcode
            out.append("\n")
            i += 1
        elif b == 0x41:  # 'A' = wait-for-click / box end opcode
            out.append("\n")
            i += 1
        elif (0x81 <= b <= 0x9F or 0xE0 <= b <= 0xEF) and i + 1 < n:
            pair = raw[i : i + 2]
            out.append(pair.decode("cp932", errors="ignore"))
            i += 2
        elif b in _ALICESOFT_1BYTE:
            out.append(_ALICESOFT_1BYTE[b])
            i += 1
        elif 0x20 <= b < 0x7F:
            out.append(chr(b))
            i += 1
        else:
            i += 1
    return "".join(out)


def encode_text(text: str, encoding: str) -> bytes:
    """Encode *text* for *encoding*, falling back Shift-JIS -> CP932.

    CP932 is a strict superset of Shift-JIS (it adds NEC/IBM extensions), so
    a character the ``shift_jis`` codec rejects may still encode as CP932.
    """
    if encoding == "pc98_tvram":
        return encode_pc98_tvram(text)
    if encoding == "jis_le":
        return encode_jis_le(text)
    if encoding == "jis_be":
        return encode_jis_be(text)
    try:
        return text.encode(encoding)
    except UnicodeEncodeError:
        if encoding == "shift_jis":
            return text.encode("cp932")
        raise


def scan(data: bytes, needle: bytes) -> list[int]:
    """All (overlapping) offsets where *needle* occurs in *data*."""
    if not needle:
        return []
    hits: list[int] = []
    start = 0
    while True:
        i = data.find(needle, start)
        if i < 0:
            return hits
        hits.append(i)
        start = i + 1


def scan_encoding(data: bytes, text: str, encoding: str) -> list[int]:
    """Offsets of *text* encoded as *encoding*; ``[]`` if unencodable."""
    try:
        needle = encode_text(text, encoding)
    except UnicodeEncodeError:
        return []
    return scan(data, needle)


def scan_all(
    data: bytes,
    text: str,
    encodings: Sequence[str] = DEFAULT_ENCODINGS,
) -> list[TextHit]:
    """Scan *data* for *text* under every encoding in *encodings*.

    Encodings that produce identical bytes (e.g. Shift-JIS vs CP932 for most
    text) are reported once, under the first encoding that matched.
    """
    hits: list[TextHit] = []
    seen_needles: set[bytes] = set()
    for enc in encodings:
        try:
            needle = encode_text(text, enc)
        except UnicodeEncodeError:
            continue
        if not needle or needle in seen_needles:
            continue
        seen_needles.add(needle)
        for off in scan(data, needle):
            hits.append(TextHit(encoding=enc, offset=off))
    return hits