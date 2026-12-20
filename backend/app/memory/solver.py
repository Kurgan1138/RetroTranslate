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

import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass

from .diff import ChangedRegion

#: Minimum non-trivial string length before attempting bijection matching.
MIN_PATTERN_LEN = 5


@dataclass(frozen=True)
class SolverMatch:
    """A candidate buffer address and inferred single-byte ``.tbl`` mapping."""

    method: str  # "relative" | "bijection"
    addr: int
    length: int
    form: str  # "nfc" | "nfd"
    mapping: dict[int, str]
    score: float  # 1.0 = exact match across all input lines

    def to_prompt_dict(self, domain: str) -> dict[str, object]:
        return {
            "domain": domain,
            "method": self.method,
            "addr": self.addr,
            "length": self.length,
            "form": self.form,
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


def _match_bijection(
    window: bytes,
    text: str,
    b2c: dict[int, str],
    c2b: dict[str, int],
) -> tuple[dict[int, str], dict[str, int]] | None:
    """Extend ``(b2c, c2b)`` with *window* <-> *text* if 1-to-1 consistent."""
    if len(window) != len(text):
        return None
    nb = dict(b2c)
    nc = dict(c2b)
    for b, ch in zip(window, text):
        eb = nc.get(ch)
        ec = nb.get(b)
        if eb is not None and eb != b:
            return None
        if ec is not None and ec != ch:
            return None
        nb[b] = ch
        nc[ch] = b
    return nb, nc


def _candidate_windows(data_len: int, text_len: int, regions: Sequence[ChangedRegion] | None) -> list[int]:
    """Start offsets to probe: inside *regions* if given, else full domain."""
    if text_len <= 0 or text_len > data_len:
        return []
    if not regions:
        return list(range(data_len - text_len + 1))
    seen: set[int] = set()
    offsets: list[int] = []
    for r in regions:
        lo = max(0, r.addr - 4)
        hi = min(data_len - text_len, r.end - text_len + 4)
        for off in range(lo, hi + 1):
            if off not in seen:
                seen.add(off)
                offsets.append(off)
    return offsets


def _extrapolate_linear(delta: int, sample_chars: str) -> dict[int, str]:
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
            if 0 <= b <= 255:
                out[b] = chr(cp)
    return out


def find_relative_matches(
    data: bytes,
    text: str,
    *,
    regions: Sequence[ChangedRegion] | None = None,
    max_matches: int = 8,
) -> list[SolverMatch]:
    """Classic relative-offset search for sequential ASCII/kana encodings.

    Only checks alphanumerics / kana inside *text* so punctuation slots don't
    break the linear offset.
    """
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
        # Require at least 2 distinct characters so "AAAA" doesn't match everything.
        if len({cp for _, cp in anchors}) < 3:
            continue
        for off in _candidate_windows(len(data), len(s), regions):
            delta = first_cp - data[off + first_idx]
            ok = True
            for i, cp in anchors[1:]:
                if cp - data[off + i] != delta:
                    ok = False
                    break
            if not ok:
                continue
            mapping = _extrapolate_linear(delta, "".join(s[i] for i, _ in anchors))
            # Also add exact mappings for any non-anchor bytes inside the span.
            for i, ch in enumerate(s):
                mapping.setdefault(data[off + i], ch)
            hits.append(
                SolverMatch(
                    method="relative",
                    addr=off,
                    length=len(s),
                    form=form,
                    mapping=mapping,
                    score=1.0,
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
) -> list[SolverMatch]:
    """Find buffer offsets where bytes form a strict 1-to-1 table across lines.

    Requires at least 2 snapshots/texts for cross-line disambiguation. First
    tries matching the *same* base address across snapshots (fixed dialogue
    buffer), checking both NFC and NFD forms.
    """
    n = min(len(snapshots), len(texts))
    if n < 2:
        return []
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
        for off in _candidate_windows(data_len, max_len, regions):
            b2c: dict[int, str] = {}
            c2b: dict[str, int] = {}
            ok = True
            for i in range(n):
                s = cleaned[i]
                res = _match_bijection(snapshots[i][off : off + len(s)], s, b2c, c2b)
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
                    length=max_len,
                    form=form,
                    mapping=b2c,
                    score=1.0,
                )
            )
            if len(matches) >= max_matches:
                return matches
    return matches
