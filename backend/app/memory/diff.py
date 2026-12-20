"""Fast byte-diffing across memory snapshots (Task 2.2).

Implements the ``diff_changed_regions`` tool from ``docs/03-ai-pipelines.md``
§2: given the RAM snapshots taken across the guided dialogue steps, find the
contiguous ranges that actually changed, optionally filtered to regions whose
length roughly matches the expected dialogue text lengths.

Snapshots are raw domain dumps (the files ``snapshot_domain`` writes), so a
pair can be several megabytes. Unchanged stretches are skipped a whole block
at a time, making identical or mostly-identical snapshots nearly free.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

#: Bytes compared per slice when skipping unchanged stretches.
_BLOCK = 4096


@dataclass(frozen=True)
class ChangedRegion:
    """A contiguous changed range: ``[addr, addr + length)``."""

    addr: int
    length: int

    @property
    def end(self) -> int:
        return self.addr + self.length

    def overlaps(self, other: ChangedRegion, *, gap: int = 0) -> bool:
        return self.addr - gap < other.end and other.addr - gap < self.end


def diff_regions(before: bytes, after: bytes) -> list[ChangedRegion]:
    """Contiguous ranges where *before* and *after* differ (same length)."""
    if len(before) != len(after):
        raise ValueError(
            f"snapshots differ in length: {len(before)} vs {len(after)}"
        )
    regions: list[ChangedRegion] = []
    n = len(before)
    i = 0
    while i < n:
        end = min(i + _BLOCK, n)
        if before[i:end] == after[i:end]:
            i = end  # whole block identical — skip it
            continue
        j = i
        while j < end:
            if before[j] != after[j]:
                start = j
                while j < end and before[j] != after[j]:
                    j += 1
                regions.append(ChangedRegion(start, j - start))
            else:
                j += 1
        i = end
    return regions


def _merge(regions: Sequence[ChangedRegion], *, gap: int = 0) -> list[ChangedRegion]:
    """Sort and merge regions that overlap or sit within *gap* bytes."""
    if not regions:
        return []
    ordered = sorted(regions, key=lambda r: (r.addr, r.length))
    out = [ordered[0]]
    for r in ordered[1:]:
        last = out[-1]
        if r.overlaps(last, gap=gap):
            out[-1] = ChangedRegion(last.addr, max(last.end, r.end) - last.addr)
        else:
            out.append(r)
    return out


def diff_chain(
    snapshots: Sequence[bytes], *, gap: int = 0
) -> list[ChangedRegion]:
    """Union of regions changed between consecutive snapshots, merged.

    *gap* merges regions separated by at most that many unchanged bytes —
    useful when a text buffer's control bytes stay put between dialogue
    steps while the text itself moves.
    """
    if len(snapshots) < 2:
        return []
    sizes = {len(s) for s in snapshots}
    if len(sizes) != 1:
        raise ValueError("all snapshots must have the same length")
    regions: list[ChangedRegion] = []
    for a, b in zip(snapshots, snapshots[1:]):
        regions.extend(diff_regions(a, b))
    return _merge(regions, gap=gap)


def match_lengths(
    regions: Sequence[ChangedRegion],
    expected_lengths: Sequence[int],
    *,
    tolerance: int = 8,
) -> list[ChangedRegion]:
    """Keep regions whose length is within *tolerance* of an expected length.

    Per the spec, candidate buffers should "roughly match text lengths"
    (``len(T1)``, ``len(T2)``, ``len(T3)``) of the transcribed dialogue.
    """
    return [
        r
        for r in regions
        if any(abs(r.length - want) <= tolerance for want in expected_lengths)
    ]