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
DEFAULT_ENCODINGS: tuple[str, ...] = ("shift_jis", "cp932", "euc_jp", "ascii", "utf-8")


@dataclass(frozen=True)
class TextHit:
    """A match of *text* in a snapshot at *offset*, encoded as *encoding*."""

    encoding: str
    offset: int


def encode_text(text: str, encoding: str) -> bytes:
    """Encode *text* for *encoding*, falling back Shift-JIS -> CP932.

    CP932 is a strict superset of Shift-JIS (it adds NEC/IBM extensions), so
    a character the ``shift_jis`` codec rejects may still encode as CP932.
    """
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