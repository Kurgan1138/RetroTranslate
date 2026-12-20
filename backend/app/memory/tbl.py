""".tbl character-table parser/decoder with control-byte handling (Task 2.2).

A ``.tbl`` file maps single bytes to characters, one ``HH=string`` entry per
line::

    # Chrono Trigger (SNES) dialogue table
    C0=あ
    C1=い
    FE=\n        ; control byte -> newline
    FF=          ; end-of-text marker decodes to nothing

Supports ``#`` / ``//`` comments, ``\\n \\r \\t \\\\ \\xNN`` escapes, and
duplicate bytes (last entry wins). :class:`Tbl` decodes raw snapshot bytes
into text, honouring *end bytes* (e.g. ``0x00`` terminators) and an optional
*control map* for bytes that mean something structural (newline, wait-frame,
palette switch, ...).
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

_LINE = re.compile(r"^\s*([0-9A-Fa-f]{2,4})\s*=(.*)$")
_XESC = re.compile(r"[xX]([0-9A-Fa-f]{2})")
_ESCAPES = {"n": "\n", "r": "\r", "t": "\t", "\\": "\\", "0": "\0"}


def parse_escape(s: str) -> str:
    """Expand ``\\n \\r \\t \\\\ \\0 \\xNN`` escapes; unknown escapes pass through."""
    out: list[str] = []
    i = 0
    while i < len(s):
        c = s[i]
        if c == "\\" and i + 1 < len(s):
            e = s[i + 1]
            if e in _ESCAPES:
                out.append(_ESCAPES[e])
                i += 2
                continue
            m = _XESC.match(s, i + 1)
            if m:
                out.append(chr(int(m.group(1), 16)))
                i = m.end()
                continue
        out.append(c)
        i += 1
    return "".join(out)


def parse_tbl(text: str) -> dict[int, str]:
    """Parse ``.tbl`` source into a ``{byte: replacement}`` map."""
    mapping: dict[int, str] = {}
    for lineno, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#") or line.startswith("//"):
            continue
        m = _LINE.match(line)
        if not m:
            raise ValueError(f"tbl line {lineno}: expected 'HH=string', got {raw!r}")
        mapping[int(m.group(1), 16)] = parse_escape(m.group(2))
    return mapping


@dataclass
class Tbl:
    """Decodes/encodes retro text buffers through a byte->char table."""

    mapping: dict[int, str]
    #: Structural bytes (newline, wait, ...) applied after *mapping*.
    control: dict[int, str] = field(default_factory=dict)
    #: Bytes that terminate decoding (e.g. ``{0x00}``).
    end_bytes: frozenset[int] = frozenset()
    #: Replacement for bytes missing from both maps; ``None`` skips them.
    unknown: str | None = None

    _reverse: dict[str, int] = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self) -> None:
        rev: dict[str, int] = {}
        for b, s in self.control.items():
            rev[s] = b
        for b, s in self.mapping.items():
            rev[s] = b
        self._reverse = rev

    # -- construction ---------------------------------------------------------

    @classmethod
    def from_text(
        cls,
        source: str,
        *,
        control: dict[int, str] | None = None,
        end_bytes: Sequence[int] = (),
        unknown: str | None = None,
    ) -> Tbl:
        return cls(
            parse_tbl(source),
            control=dict(control or {}),
            end_bytes=frozenset(end_bytes),
            unknown=unknown,
        )

    @classmethod
    def from_file(
        cls,
        path: str | Path,
        *,
        control: dict[int, str] | None = None,
        end_bytes: Sequence[int] = (),
        unknown: str | None = None,
    ) -> Tbl:
        return cls.from_text(
            Path(path).read_text(encoding="utf-8"),
            control=control,
            end_bytes=end_bytes,
            unknown=unknown,
        )

    # -- decoding -------------------------------------------------------------

    def decode(self, data: bytes, *, max_chars: int | None = None) -> str:
        """Decode *data*; stops at the first end byte or *max_chars* chars."""
        out: list[str] = []
        for b in data:
            if b in self.end_bytes:
                break
            s = self.mapping.get(b)
            if s is None:
                s = self.control.get(b)
            if s is None:
                if self.unknown is not None:
                    s = self.unknown
                else:
                    continue  # skip unmapped bytes
            out.append(s)
            if max_chars is not None and len(out) >= max_chars:
                break
        return "".join(out)

    def decode_tile16(
        self,
        data: bytes,
        *,
        row_stride: int = 64,
        glyph_step: int = 4,
        mask: int = 0x03FF,
        skip_values: frozenset[int] = frozenset({0}),
    ) -> str:
        """Decode a 16x16 SNES BG tilemap buffer (4x 8x8 tiles per glyph).

        Reads the top tile row of each 2-row glyph band (stepping ``row_stride * 2``
        bytes per text line and ``glyph_step`` bytes per 16px character), masking
        each little-endian 16-bit entry with *mask* (default ``0x03FF``).
        """
        import struct

        lines: list[str] = []
        band_stride = row_stride * 2
        for row_off in range(0, len(data), band_stride):
            row_end = min(row_off + row_stride, len(data))
            chars: list[str] = []
            for off in range(row_off, row_end - 1, glyph_step):
                (word,) = struct.unpack_from("<H", data, off)
                tid = word & mask
                if tid in skip_values:
                    continue
                s = self.mapping.get(tid)
                if s is None:
                    s = self.control.get(tid)
                if s is None:
                    if self.unknown is not None:
                        s = self.unknown
                    else:
                        continue
                chars.append(s)
            line = "".join(chars).strip()
            if line:
                lines.append(line)
        return "\n".join(lines)

    def find(self, data: bytes, text: str, *, limit: int = 16) -> list[int]:
        """Offsets where decoding *data* from that point starts with *text*.

        Only offsets whose first byte is mapped are tried (an unmapped start
        would just be skipped by :meth:`decode`), and each decode is capped
        to a small window so scanning a large snapshot stays linear-ish.
        """
        if not text:
            return []
        window = len(text) * 4 + 64
        hits: list[int] = []
        for off in range(len(data)):
            b = data[off]
            if b not in self.mapping and b not in self.control:
                continue
            if self.decode(
                data[off : off + window], max_chars=len(text)
            ).startswith(text):
                hits.append(off)
                if len(hits) >= limit:
                    break
        return hits

    def score(self, data: bytes, text: str) -> float:
        """Fraction of *text* reproduced as the longest prefix of a decode.

        Used by the agent's ``propose_tbl`` tool to rank candidate tables:
        1.0 means decoding *data* starts with *text* exactly.
        """
        if not text:
            return 1.0
        decoded = self.decode(data, max_chars=len(text))
        common = 0
        for a, b in zip(decoded, text):
            if a != b:
                break
            common += 1
        return common / len(text)

    # -- encoding -------------------------------------------------------------

    def encode(self, text: str, *, strict: bool = True) -> bytes:
        """Inverse of :meth:`decode`; raises on unmappable chars if *strict*."""
        out = bytearray()
        for ch in text:
            b = self._reverse.get(ch)
            if b is None:
                if strict:
                    raise KeyError(f"no byte maps to {ch!r}")
                continue
            out.append(b)
        return bytes(out)