"""Deterministic .tbl solver for custom-encoded 8-bit/16-bit retro games.

Replaces LLM guesswork over raw hex dumps with two fast classic ROM-hacking
algorithms:

1. **Relative-offset search** (:func:`find_relative_matches`): detects linear
   alphabets (e.g. ``A=0x8A, B=0x8B, ...`` or sequential kana) from a single
   dialogue line and extrapolates the surrounding block.
2. **Cross-snapshot bijection alignment** (:func:`solve_bijection`): finds a
   buffer offset across 2-3 snapshots whose bytes form a strict 1-to-1 mapping
   with the transcribed characters (works even for completely scrambled custom
   tables). Tries both NFC (``が`` = 1 byte) and NFD (``が`` = ``か`` + ``゛``)
   forms automatically for NES/GB/SNES games that split dakuten bytes.
"""

from __future__ import annotations

import struct
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass

from .diff import ChangedRegion

#: Minimum non-trivial string length before attempting bijection matching.
MIN_PATTERN_LEN = 5


@dataclass(frozen=True)
class SolverMatch:
    """A candidate buffer address and inferred ``.tbl`` mapping."""

    method: str  # "relative" | "bijection"
    addr: int
    length: int
    form: str  # "nfc" | "nfd"
    mapping: dict[int, str]
    score: float  # 1.0 = exact match across all input lines
    stride: int = 1  # 1 = single-byte buffer, 2 = 16-bit tilemap, 4 = tile16
    mask: int = 0xFF  # bitmask applied per symbol (e.g. 0x03FF for SNES tile IDs)

    def to_prompt_dict(self, domain: str) -> dict[str, object]:
        return {
            "domain": domain,
            "method": self.method,
            "addr": self.addr,
            "length": self.length,
            "form": self.form,
            "stride": self.stride,
            "mask": self.mask,
            "score": round(self.score, 3),
            "tbl": [[b, ch] for b, ch in sorted(self.mapping.items())],
        }


def clean_line(text: str, form: str = "nfc") -> str:
    """Strip newlines/whitespace for contiguous buffer alignment."""
    s = "".join(ch for ch in text if ch not in "\r\n\t ")
    if form == "nfd":
        return unicodedata.normalize("NFD", s)
    return unicodedata.normalize("NFC", s)


def char_pattern(text: str) -> tuple[int, ...]:
    """Canonical equivalence pattern: ``(0, 1, 0, 2, ...)``."""
    ids: dict[str, int] = {}
    out: list[int] = []
    for ch in text:
        cid = ids.get(ch)
        if cid is None:
            cid = len(ids)
            ids[ch] = cid
        out.append(cid)
    return tuple(out)


def _extract_symbols(
    data: bytes,
    off: int,
    count: int,
    stride: int,
    mask: int,
) -> list[int] | None:
    """Extract *count* symbol IDs starting at *off* with *stride* and *mask*."""
    if count <= 0:
        return []
    if stride == 1:
        end = off + count
        if end > len(data):
            return None
        if mask == 0xFF:
            return list(data[off:end])
        return [b & mask for b in data[off:end]]
    span = (count - 1) * stride + 2
    if off + span > len(data):
        return None
    return [struct.unpack_from("<H", data, off + i * stride)[0] & mask for i in range(count)]


def _match_bijection(
    symbols: Sequence[int],
    text: str,
    b2c: dict[int, str],
    c2b: dict[str, int],
) -> tuple[dict[int, str], dict[str, int]] | None:
    """Extend ``(b2c, c2b)`` with *symbols* <-> *text* if 1-to-1 consistent."""
    if len(symbols) != len(text):
        return None
    nb = dict(b2c)
    nc = dict(c2b)
    for b, ch in zip(symbols, text):
        eb = nc.get(ch)
        ec = nb.get(b)
        if eb is not None and eb != b:
            return None
        if ec is not None and ec != ch:
            return None
        nb[b] = ch
        nc[ch] = b
    return nb, nc


def _candidate_windows(
    data_len: int,
    text_len: int,
    regions: Sequence[ChangedRegion] | None,
    *,
    stride: int = 1,
) -> list[int]:
    """Start offsets to probe: inside *regions* if given, else full domain."""
    width = 2 if stride >= 2 else 1
    span = (text_len - 1) * stride + width if text_len > 0 else 0
    if text_len <= 0 or span > data_len:
        return []
    step = 2 if stride >= 2 else 1
    if not regions:
        return list(range(0, data_len - span + 1, step))
    seen: set[int] = set()
    offsets: list[int] = []
    pad = 4 * stride
    for r in regions:
        lo = max(0, r.addr - pad)
        hi = min(data_len - span, r.end - span + pad)
        if stride >= 2 and (lo & 1):
            lo = max(0, lo - 1)
        for off in range(lo, hi + 1, step):
            if off not in seen:
                seen.add(off)
                offsets.append(off)
    return offsets


def _extrapolate_linear(
    delta: int, sample_chars: str, *, max_val: int = 255
) -> dict[int, str]:
    """Extrapolate ASCII letters/digits or hiragana/katakana from *delta*."""
    out: dict[int, str] = {}
    ranges: list[tuple[int, int]] = []
    if any("A" <= c <= "Z" for c in sample_chars):
        ranges.append((ord("A"), ord("Z")))
    if any("a" <= c <= "z" for c in sample_chars):
        ranges.append((ord("a"), ord("z")))
    if any("0" <= c <= "9" for c in sample_chars):
        ranges.append((ord("0"), ord("9")))
    if any("\u3041" <= c <= "\u3093" for c in sample_chars):
        ranges.append((0x3041, 0x3093))
    if any("\u30A1" <= c <= "\u30F3" for c in sample_chars):
        ranges.append((0x30A1, 0x30F3))
    for lo, hi in ranges:
        for cp in range(lo, hi + 1):
            b = cp - delta
            if 0 <= b <= max_val:
                out[b] = chr(cp)
    return out


def find_relative_matches(
    data: bytes,
    text: str,
    *,
    regions: Sequence[ChangedRegion] | None = None,
    max_matches: int = 8,
    stride: int = 1,
    mask: int | None = None,
) -> list[SolverMatch]:
    """Classic relative-offset search for sequential ASCII/kana encodings.

    Only checks alphanumerics / kana inside *text* so punctuation slots don't
    break the linear offset. Supports ``stride=1`` (single-byte) as well as
    ``stride=2`` / ``stride=4`` (16-bit / tile16 SNES BG tilemaps).
    """
    eff_mask = mask if mask is not None else (0x03FF if stride >= 2 else 0xFF)
    hits: list[SolverMatch] = []
    for form in ("nfc", "nfd"):
        s = clean_line(text, form)
        if len(s) < 4:
            continue
        # Only anchor on chars whose codepoints are sequential in real fonts.
        anchors = [
            (i, ord(ch))
            for i, ch in enumerate(s)
            if ("A" <= ch <= "Z")
            or ("a" <= ch <= "z")
            or ("0" <= ch <= "9")
            or ("\u3041" <= ch <= "\u3093")
            or ("\u30A1" <= ch <= "\u30F3")
        ]
        if len(anchors) < 4:
            continue
        first_idx, first_cp = anchors[0]
        # Require at least 3 distinct characters so "AAAA" doesn't match everything.
        if len({cp for _, cp in anchors}) < 3:
            continue
        for off in _candidate_windows(len(data), len(s), regions, stride=stride):
            syms = _extract_symbols(data, off, len(s), stride, eff_mask)
            if syms is None:
                continue
            delta = first_cp - syms[first_idx]
            ok = True
            for i, cp in anchors[1:]:
                if cp - syms[i] != delta:
                    ok = False
                    break
            if not ok:
                continue
            mapping = _extrapolate_linear(
                delta, "".join(s[i] for i, _ in anchors), max_val=eff_mask
            )
            # Also add exact mappings for any non-anchor symbols inside the span.
            for i, ch in enumerate(s):
                mapping.setdefault(syms[i], ch)
            hits.append(
                SolverMatch(
                    method="relative",
                    addr=off,
                    length=len(s) * stride,
                    form=form,
                    mapping=mapping,
                    score=1.0,
                    stride=stride,
                    mask=eff_mask,
                )
            )
            if len(hits) >= max_matches:
                return hits
    return hits


def solve_bijection(
    snapshots: Sequence[bytes],
    texts: Sequence[str],
    *,
    regions: Sequence[ChangedRegion] | None = None,
    max_matches: int = 8,
    stride: int = 1,
    mask: int | None = None,
) -> list[SolverMatch]:
    """Find buffer offsets where symbols form a strict 1-to-1 table across lines.

    Requires at least 2 snapshots/texts for cross-line disambiguation. Works for
    single-byte buffers (``stride=1``), 16-bit tilemaps (``stride=2``), and
    SNES 16x16 BG tilemaps (``stride=4, mask=0x03FF``), checking both NFC and
    NFD forms.
    """
    n = min(len(snapshots), len(texts))
    if n < 2:
        return []
    eff_mask = mask if mask is not None else (0x03FF if stride >= 2 else 0xFF)
    matches: list[SolverMatch] = []
    for form in ("nfc", "nfd"):
        cleaned = [clean_line(texts[i], form) for i in range(n)]
        if any(len(s) < MIN_PATTERN_LEN for s in cleaned):
            continue
        # Require enough distinct characters in step 0 to avoid trivial noise.
        if len(set(cleaned[0])) < 4:
            continue
        max_len = max(len(s) for s in cleaned)
        data_len = min(len(s) for s in snapshots[:n])
        for off in _candidate_windows(data_len, max_len, regions, stride=stride):
            b2c: dict[int, str] = {}
            c2b: dict[str, int] = {}
            ok = True
            for i in range(n):
                s = cleaned[i]
                syms = _extract_symbols(snapshots[i], off, len(s), stride, eff_mask)
                if syms is None:
                    ok = False
                    break
                res = _match_bijection(syms, s, b2c, c2b)
                if res is None:
                    ok = False
                    break
                b2c, c2b = res
            if not ok:
                continue
            matches.append(
                SolverMatch(
                    method="bijection",
                    addr=off,
                    length=max_len * stride,
                    form=form,
                    mapping=b2c,
                    score=1.0,
                    stride=stride,
                    mask=eff_mask,
                )
            )
            if len(matches) >= max_matches:
                return matches
    return matches
