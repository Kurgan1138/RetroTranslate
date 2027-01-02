"""Qwen4 Auto-Hook Agent (Task 2.3).

Implements the agentic discovery workflow from ``docs/03-ai-pipelines.md``
§2: a guided 3-step capture (frame + RAM snapshot + VLM transcription per
dialogue step), then a tool-calling loop in which Qwen4 locates the dialogue
buffer using::

    diff_changed_regions / search_encoding / inspect_bytes / propose_tbl /
    register_hook

A verified hook is persisted to ``profiles/<rom_hash>.json`` (schema per
docs/03) and activated in BizHawk via ``set_watches``.
"""

from __future__ import annotations

import inspect
import json
import logging
import re
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PIL import Image

from ..bridge_client import BizHawkBridge
from ..llm import LLMConfig, Translator
from ..vision.preprocess import (
    NormalizedRoi,
    Roi,
    auto_upscale_factor,
    crop_roi,
    load_frame,
    upscale_nearest,
)
from .diff import diff_chain, match_lengths
from .pointer import find_script_pointer
from .scan import DEFAULT_ENCODINGS, scan_all
from .solver import find_relative_matches, solve_bijection
from .tbl import Tbl

logger = logging.getLogger("retrotranslate.memory.agent")

#: Domains larger than this are not snapshotted (spec: "VRAM if small").
MAX_SNAPSHOT_BYTES = 2 * 1024 * 1024
#: Number of guided dialogue steps (spec: T1, T2, T3).
STEPS = 3
#: Hex-dump cap per snapshot for ``inspect_bytes``.
INSPECT_MAX_BYTES = 512

VALID_ENCODINGS = ("ascii", "shift_jis", "utf-8", "custom_tbl", "tile16", "pc98_tvram", "jis_le", "jis_be")


#: Domains that are ROM, registers, or non-RAM pseudo-domains.
_SKIP_DOMAINS = frozenset({
    "PRG ROM", "CARTROM", "ROM", "CHR", "CHR ROM", "CHR VROM", "BiosROM",
    "CPU registers", "Waterbox PageData", "System Bus", "OAM", "PALRAM",
    "CGRAM", "Memcard 1",
})


class AgentError(Exception):
    """Raised when the auto-hook workflow cannot proceed."""


# ---------------------------------------------------------------------------
# Hook + profile persistence
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MemoryHook:
    """A verified memory hook, matching ``memory_hook`` in docs/03 §2."""

    domain: str
    addr: int
    length: int
    encoding: str  # ascii | shift_jis | utf-8 | custom_tbl
    end_bytes: tuple[int, ...] = ()
    control_bytes: dict[int, str] = field(default_factory=dict)
    tbl_path: str | None = None
    #: Indirect script-pointer hook (0 = direct text buffer; 2/4 = uint16/uint32 LE pointer).
    ptr_size: int = 0
    base_offset: int = 0

    def to_profile(self) -> dict[str, Any]:
        return {
            "enabled": True,
            "domain": self.domain,
            "addr": self.addr,
            "length": self.length,
            "encoding": self.encoding,
            "end_bytes": list(self.end_bytes),
            "control_bytes": {str(k): v for k, v in self.control_bytes.items()},
            "tbl_path": self.tbl_path,
            "ptr_size": self.ptr_size,
            "base_offset": self.base_offset,
        }

    @classmethod
    def from_profile(cls, d: dict[str, Any]) -> MemoryHook:
        return cls(
            domain=str(d["domain"]),
            addr=int(d["addr"]),
            length=int(d["length"]),
            encoding=str(d.get("encoding", "ascii")),
            end_bytes=tuple(int(b) for b in d.get("end_bytes", ())),
            control_bytes={int(k): str(v) for k, v in d.get("control_bytes", {}).items()},
            tbl_path=d.get("tbl_path"),
            ptr_size=int(d.get("ptr_size", 0)),
            base_offset=int(d.get("base_offset", 0)),
        )


class ProfileStore:
    """Reads/writes ``profiles/<rom_hash>.json`` (docs/03 §2 schema)."""

    def __init__(self, directory: str | Path) -> None:
        self._dir = Path(directory)

    def path(self, rom_hash: str) -> Path:
        safe = re.sub(r"[^0-9A-Za-z_-]", "_", rom_hash)
        return self._dir / f"{safe}.json"

    def load(self, rom_hash: str) -> dict[str, Any]:
        p = self.path(rom_hash)
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8"))
        return {
            "rom_name": None,
            "rom_hash": rom_hash,
            "vision_roi": None,
            "memory_hook": None,
            "glossary": {},
        }

    def save(self, rom_hash: str, profile: dict[str, Any]) -> None:
        self._dir.mkdir(parents=True, exist_ok=True)
        self.path(rom_hash).write_text(
            json.dumps(profile, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    def set_hook(self, rom_hash: str, hook: MemoryHook) -> dict[str, Any]:
        """Merge *hook* into the profile, preserving roi/glossary/rom_name."""
        profile = self.load(rom_hash)
        profile["rom_hash"] = rom_hash
        profile["memory_hook"] = hook.to_profile()
        self.save(rom_hash, profile)
        return profile


# ---------------------------------------------------------------------------
# Tool schemas (OpenAI function-calling format)
# ---------------------------------------------------------------------------

TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "diff_changed_regions",
            "description": (
                "Contiguous RAM ranges that changed across the 3 dialogue "
                "snapshots, optionally filtered to lengths matching the "
                "transcribed texts."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "domain": {"type": "string"},
                    "gap": {"type": "integer"},
                    "tolerance": {"type": "integer"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_encoding",
            "description": (
                "Find a known dialogue string in the snapshots under "
                "Shift-JIS/CP932/ASCII/UTF-8."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "text": {"type": "string"},
                    "encodings": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "inspect_bytes",
            "description": "Hex dump of a candidate buffer across snapshots.",
            "parameters": {
                "type": "object",
                "properties": {
                    "domain": {"type": "string"},
                    "addr": {"type": "integer"},
                    "length": {"type": "integer"},
                },
                "required": ["domain", "addr", "length"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "propose_tbl",
            "description": (
                "Score a candidate byte->char .tbl against the transcribed "
                "texts; mappings is a list of [byte_int, string] pairs."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "mappings": {
                        "type": "array",
                        "items": {"type": "array", "items": {}},
                    },
                    "end_bytes": {"type": "array", "items": {"type": "integer"}},
                },
                "required": ["mappings"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "register_hook",
            "description": (
                "Persist the verified hook to the ROM profile and activate "
                "set_watches in BizHawk. Call this to finish."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "domain": {"type": "string"},
                    "addr": {"type": "integer"},
                    "length": {"type": "integer"},
                    "encoding": {"type": "string", "enum": list(VALID_ENCODINGS)},
                    "end_bytes": {"type": "array", "items": {"type": "integer"}},
                    "control_bytes": {"type": "object"},
                    "tbl": {"type": "array", "items": {"type": "array", "items": {}}},
                },
                "required": ["domain", "addr", "length", "encoding"],
            },
        },
    },
]

SYSTEM_PROMPT = (
    "You are a retro-game memory hooker. The user advanced through 3 dialogue "
    "boxes; for each step you received a RAM snapshot and the VLM's "
    "transcription of the visible text. A deterministic Python pre-scan across "
    "Shift-JIS/CP932/EUC-JP/ASCII/UTF-8 has already been included in the prompt "
    "if any matches were found. If pre-scan hits exist, go straight to "
    "inspect_bytes and register_hook. Do NOT repeatedly double `gap` in "
    "diff_changed_regions. Prefer standard encodings; only use custom_tbl or "
    "tile16 (for 16x16 SNES "
    "BG tilemaps, 4-byte glyph stride masked with 0x03FF) with a full mappings "
    "list when the bytes are not valid Shift-JIS/EUC-JP/ASCII/UTF-8."
)

_PROBE_SPLIT = re.compile(r"[\s：:―—・…、。「」『』！？!?.,\"'()（）]+")


def extract_probes(text: str, *, min_len: int = 2, max_probes: int = 6) -> list[str]:
    """Split an OCR line into clean punctuation-free substrings for scanning."""
    parts: list[str] = []
    seen: set[str] = set()
    for chunk in _PROBE_SPLIT.split(text):
        c = chunk.strip()
        if len(c) >= min_len and c not in seen:
            seen.add(c)
            parts.append(c)
            # Also add a short slice from the start of long chunks in case OCR
            # clipped or misread the tail.
            if len(c) >= 6:
                sub = c[:4]
                if sub not in seen:
                    seen.add(sub)
                    parts.append(sub)
    parts.sort(key=len, reverse=True)
    return parts[:max_probes]


# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------

EventHandler = Callable[[dict[str, Any]], "None | Any"]


class AutoHookAgent:
    """Guided 3-step capture + Qwen4 tool-calling loop."""

    def __init__(
        self,
        bridge: BizHawkBridge,
        client: Any,
        cfg: LLMConfig,
        profile_dir: str | Path,
        *,
        roi: Roi | NormalizedRoi | None = None,
        max_turns: int = 20,
        watch_interval: int = 6,
        stabilize_frames: int = 3,
    ) -> None:
        self._bridge = bridge
        self._client = client
        self._cfg = cfg
        self._store = ProfileStore(profile_dir)
        self._translator = Translator(client, cfg)
        self._roi = roi
        self._max_turns = max_turns
        self._watch_interval = watch_interval
        self._stabilize = stabilize_frames
        # Per-domain list of snapshot bytes, one entry per dialogue step.
        self._snaps: dict[str, list[bytes]] = {}
        self._texts: list[str] = []
        self._domains: dict[str, int] = {}
        self._hook: MemoryHook | None = None

    # -- capture -------------------------------------------------------------

    async def _capture_frame(self) -> Image.Image:
        resp = await self._bridge.request("capture_frame", timeout=2.0)
        if not resp.get("ok"):
            raise AgentError(f"capture_frame failed: {resp.get('error')}")
        return load_frame(resp["data"]["path"])

    async def _snapshot(self, domain: str) -> bytes:
        resp = await self._bridge.request("snapshot_domain", domain=domain, timeout=10.0)
        if not resp.get("ok"):
            raise AgentError(f"snapshot_domain({domain}) failed: {resp.get('error')}")
        return Path(resp["data"]["path"]).read_bytes()

    async def _capture_step(self, step: int, on_event: EventHandler | None) -> None:
        img = await self._capture_frame()
        if self._roi is not None:
            img = crop_roi(img, self._roi)
            img = upscale_nearest(img, auto_upscale_factor(img.width, img.height))
        text = (await self._translator.ocr(img)).strip()
        if not text:
            raise AgentError(f"step {step}: VLM saw no dialogue text")
        self._texts.append(text)
        captured_any = False
        for domain, size in self._domains.items():
            if 0 < size <= MAX_SNAPSHOT_BYTES and domain not in _SKIP_DOMAINS:
                try:
                    self._snaps.setdefault(domain, []).append(await self._snapshot(domain))
                    captured_any = True
                except AgentError as exc:
                    logger.warning("skipping unreadable domain %s: %s", domain, exc)
        if not captured_any:
            raise AgentError(f"step {step}: no readable RAM/VRAM domain found")
        if on_event is not None:
            res = on_event({"stage": "captured", "step": step, "text": text})
            if inspect.isawaitable(res):
                await res
        logger.info("auto-hook step %d captured: %r", step, text)

    # -- tools ---------------------------------------------------------------

    def tool_diff_changed_regions(
        self,
        domain: str = "WRAM",
        *,
        gap: int = 0,
        tolerance: int | None = None,
    ) -> dict[str, Any]:
        snaps = self._snaps.get(domain, [])
        if len(snaps) < 2:
            return {"error": f"no snapshots for domain {domain!r}"}
        regions = diff_chain(snaps, gap=gap)
        char_lens = [len(t) for t in self._texts if t] or [16]
        # Filter 1-3 byte counter noise when larger candidates exist, and rank
        # by closeness to expected dialogue character/byte lengths.
        candidates = [r for r in regions if r.length >= 4] or regions
        ranked = sorted(
            candidates,
            key=lambda r: min(abs(r.length - n) for n in char_lens),
        )
        out: dict[str, Any] = {
            "domain": domain,
            "total_regions": len(regions),
            "regions": [{"addr": r.addr, "length": r.length} for r in ranked[:25]],
        }
        if tolerance is not None:
            lengths = char_lens + [
                len(t.encode(enc, "ignore"))
                for t in self._texts
                for enc in ("shift_jis", "utf-8", "ascii")
            ]
            out["matched"] = [
                {"addr": r.addr, "length": r.length}
                for r in match_lengths(ranked, lengths, tolerance=tolerance)[:25]
            ]
        return out

    def tool_search_encoding(
        self, text: str, encodings: Sequence[str] | None = None
    ) -> dict[str, Any]:
        encs = tuple(encodings) if encodings else DEFAULT_ENCODINGS
        hits: list[dict[str, Any]] = []
        for domain, snaps in self._snaps.items():
            for i, snap in enumerate(snaps):
                for h in scan_all(snap, text, encs):
                    hits.append(
                        {"domain": domain, "step": i, "encoding": h.encoding,
                         "offset": h.offset}
                    )
        return {"text": text, "hits": hits}

    def tool_inspect_bytes(
        self, domain: str, addr: int, length: int
    ) -> dict[str, Any]:
        snaps = self._snaps.get(domain, [])
        if not snaps:
            return {"error": f"no snapshots for domain {domain!r}"}
        if addr < 0 or length < 1:
            return {"error": "addr must be >= 0 and length >= 1"}
        size = len(snaps[0])
        if addr + length > size:
            return {"error": f"range exceeds {domain} size {size}"}
        length = min(length, INSPECT_MAX_BYTES)
        lines: list[str] = []
        for i, snap in enumerate(snaps):
            chunk = snap[addr : addr + length]
            rows = []
            for off in range(0, len(chunk), 16):
                row = chunk[off : off + 16]
                hx = " ".join(f"{b:02X}" for b in row)
                asc = "".join(chr(b) if 32 <= b < 127 else "." for b in row)
                rows.append(f"{addr + off:08X}: {hx:<47} |{asc}|")
            lines.append(f"--- snapshot {i} ---\n" + "\n".join(rows))
        return {"domain": domain, "addr": addr, "length": length, "dump": lines}

    def tool_propose_tbl(
        self,
        mappings: Sequence[Sequence[Any]],
        *,
        end_bytes: Sequence[int] = (),
    ) -> dict[str, Any]:
        try:
            tbl = Tbl(
                {int(b): str(s) for b, s in mappings},
                end_bytes=frozenset(int(b) for b in end_bytes),
            )
        except (TypeError, ValueError) as exc:
            return {"error": f"bad mappings: {exc}"}
        scores = []
        for i, text in enumerate(self._texts):
            best = 0.0
            best_off = -1
            for snaps in self._snaps.values():
                for snap in snaps[i : i + 1]:
                    offs = tbl.find(snap, text, limit=1)
                    if offs:
                        s = tbl.score(snap[offs[0] :], text)
                        if s > best:
                            best, best_off = s, offs[0]
            scores.append({"step": i, "score": best, "offset": best_off})
        avg = sum(s["score"] for s in scores) / len(scores) if scores else 0.0
        return {"scores": scores, "average": avg}

    async def tool_register_hook(
        self,
        domain: str,
        addr: int,
        length: int,
        encoding: str,
        *,
        end_bytes: Sequence[int] = (),
        control_bytes: dict[str, str] | None = None,
        tbl: Sequence[Sequence[Any]] | None = None,
        ptr_size: int = 0,
        base_offset: int = 0,
        rom_hash: str = "",
        rom_name: str | None = None,
    ) -> dict[str, Any]:
        if encoding not in VALID_ENCODINGS:
            return {"error": f"encoding must be one of {VALID_ENCODINGS}"}
        if addr < 0 or length < 1:
            return {"error": "addr must be >= 0 and length >= 1"}
        size = self._domains.get(domain)
        if size is None:
            return {"error": f"unknown domain {domain!r}"}
        if addr + length > size:
            return {"error": f"range exceeds {domain} size {size}"}

        tbl_path: str | None = None
        if encoding == "custom_tbl":
            if not tbl:
                return {"error": "custom_tbl requires a mappings list"}
            tbl_file = self._store.path(rom_hash).with_suffix(".tbl")
            tbl_file.parent.mkdir(parents=True, exist_ok=True)
            lines = [f"{b:02X}={s}" for b, s in tbl]
            tbl_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
            tbl_path = str(tbl_file)

        hook = MemoryHook(
            domain=domain,
            addr=addr,
            length=length,
            encoding=encoding,
            end_bytes=tuple(int(b) for b in end_bytes),
            control_bytes={int(k): str(v) for k, v in (control_bytes or {}).items()},
            tbl_path=str(tbl_path) if tbl_path else None,
            ptr_size=int(ptr_size),
            base_offset=int(base_offset),
        )
        profile = self._store.set_hook(rom_hash, hook)
        if rom_name:
            profile["rom_name"] = rom_name
            self._store.save(rom_hash, profile)

        try:
            resp = await self._bridge.request(
                "set_watches",
                interval_frames=self._watch_interval,
                stabilize_frames=self._stabilize,
                watches=[
                    {"id": "dialogue", "domain": domain, "addr": addr, "length": length}
                ],
                timeout=15.0,
            )
            if not resp.get("ok"):
                return {"error": f"set_watches failed: {resp.get('error')}"}
        except Exception as exc:  # noqa: BLE001
            logger.warning("profile saved, but set_watches timed out (emulator paused?): %s", exc)
            self._hook = hook
            return {
                "registered": True,
                "hook": hook.to_profile(),
                "warning": "Profile saved, but BizHawk did not respond to set_watches (is it paused? Unpause and reload to activate).",
            }
        self._hook = hook
        logger.info("hook registered: %r -> %s:%d+%d", hook, domain, addr, length)
        return {"registered": True, "hook": hook.to_profile()}

    # -- agent loop ------------------------------------------------------------

    async def _exec_tool(
        self, name: str, args: dict[str, Any], rom_hash: str, rom_name: str | None
    ) -> dict[str, Any]:
        if name == "diff_changed_regions":
            return self.tool_diff_changed_regions(
                args.get("domain", "WRAM"),
                gap=int(args.get("gap", 0)),
                tolerance=args.get("tolerance"),
            )
        if name == "search_encoding":
            return self.tool_search_encoding(
                str(args.get("text", "")), args.get("encodings")
            )
        if name == "inspect_bytes":
            return self.tool_inspect_bytes(
                str(args.get("domain", "")),
                int(args.get("addr", -1)),
                int(args.get("length", -1)),
            )
        if name == "propose_tbl":
            return self.tool_propose_tbl(
                args.get("mappings", []), end_bytes=args.get("end_bytes", [])
            )
        if name == "register_hook":
            return await self.tool_register_hook(
                str(args.get("domain", "")),
                int(args.get("addr", -1)),
                int(args.get("length", -1)),
                str(args.get("encoding", "")),
                end_bytes=args.get("end_bytes", []),
                control_bytes=args.get("control_bytes"),
                tbl=args.get("tbl"),
                rom_hash=rom_hash,
                rom_name=rom_name,
            )
        return {"error": f"unknown tool {name!r}"}

    def prescan(
        self, *, max_hits_per_step: int = 6, max_total_hits: int = 20
    ) -> list[dict[str, Any]]:
        """Deterministic pre-scan across all snapshots and default encodings.

        Uses a per-step quota so frequent short words in step 0 (e.g. a
        character name in a loaded scene script) cannot crowd out steps 1/2.
        """
        hits: list[dict[str, Any]] = []
        for step_idx, text in enumerate(self._texts):
            step_hits = 0
            for probe in extract_probes(text):
                if step_hits >= max_hits_per_step or len(hits) >= max_total_hits:
                    break
                for domain, snaps in self._snaps.items():
                    if step_idx >= len(snaps):
                        continue
                    for h in scan_all(snaps[step_idx], probe, DEFAULT_ENCODINGS):
                        hits.append(
                            {
                                "domain": domain,
                                "step": step_idx,
                                "encoding": h.encoding,
                                "offset": h.offset,
                                "probe": probe,
                            }
                        )
                        step_hits += 1
                        if step_hits >= max_hits_per_step or len(hits) >= max_total_hits:
                            break
                    if step_hits >= max_hits_per_step or len(hits) >= max_total_hits:
                        break
        return hits

    def prescan_tbl(self, *, max_matches: int = 5) -> list[dict[str, Any]]:
        """Deterministic .tbl solver over changed RAM regions (no LLM needed).

        Runs only when standard encodings (Shift-JIS/EUC-JP/ASCII/UTF-8) found
        zero hits. Tries single-byte (``stride=1``), SNES 16x16 BG tilemaps
        (``stride=4, mask=0x03FF``), and 16-bit tilemaps
        (``stride=2, mask=0x03FF``).
        """
        results: list[dict[str, Any]] = []
        layouts = ((1, 0xFF), (4, 0x03FF), (2, 0x03FF))
        for domain, snaps in self._snaps.items():
            if len(snaps) < 2 or not self._texts:
                continue
            regions = diff_chain(snaps, gap=4)
            for stride, mask in layouts:
                for m in solve_bijection(
                    snaps,
                    self._texts,
                    regions=regions,
                    max_matches=3,
                    stride=stride,
                    mask=mask,
                ):
                    results.append(m.to_prompt_dict(domain))
                    if len(results) >= max_matches:
                        return results
                if len(results) < max_matches:
                    for m in find_relative_matches(
                        snaps[0],
                        self._texts[0],
                        regions=regions,
                        max_matches=2,
                        stride=stride,
                        mask=mask,
                    ):
                        results.append(m.to_prompt_dict(domain))
                        if len(results) >= max_matches:
                            return results
        return results

    async def _try_auto_register_prescan(
        self,
        prescan_hits: list[dict[str, Any]],
        rom_hash: str,
        rom_name: str | None,
    ) -> MemoryHook | None:
        """Fast path: register immediately if all steps hit one tight fixed buffer."""
        groups: dict[tuple[str, str], dict[int, list[int]]] = {}
        for h in prescan_hits:
            key = (str(h["domain"]), str(h["encoding"]))
            step = int(h["step"])
            off = int(h["offset"])
            groups.setdefault(key, {}).setdefault(step, []).append(off)
        for (domain, enc), by_step in groups.items():
            if len(by_step) < STEPS:
                continue
            mins = [min(offs) for offs in by_step.values()]
            lo, hi = min(mins), max(mins)
            if hi - lo <= 256:
                size = self._domains.get(domain, 0)
                length = min(512, max(1, size - lo))
                logger.info(
                    "auto-hook fast path: %s:%d+%d (%s) hit all %d steps",
                    domain,
                    lo,
                    length,
                    enc,
                    STEPS,
                )
                res = await self.tool_register_hook(
                    domain,
                    lo,
                    length,
                    enc,
                    end_bytes=[0],
                    rom_hash=rom_hash,
                    rom_name=rom_name,
                )
                if res.get("registered") and self._hook is not None:
                    return self._hook
            else:
                logger.info(
                    "auto-hook note: %s (%s) matched all %d steps at advancing offsets "
                    "%d..%d (looks like a loaded script file, trying script-pointer hook)",
                    domain,
                    enc,
                    STEPS,
                    lo,
                    hi,
                )
                snaps = self._snaps.get(domain, [])
                ordered_addrs: list[int] = []
                for s in sorted(by_step)[:STEPS]:
                    best_start: int | None = None
                    full_text = self._texts[s] if s < len(self._texts) else ""
                    for h in prescan_hits:
                        if h["domain"] != domain or h["encoding"] != enc or h["step"] != s:
                            continue
                        off = int(h["offset"])
                        probe = str(h.get("probe", ""))
                        pos = full_text.find(probe) if probe else -1
                        if pos > 0:
                            prefix = full_text[:pos].replace("\n", "")
                            # Estimate bytes before probe (2B/char for CJK encodings, 1B for ASCII).
                            step_bytes = 2 if enc in ("shift_jis", "cp932", "euc_jp", "jis_le", "jis_be") else (4 if enc == "pc98_tvram" else 1)
                            est = max(0, off - sum(step_bytes if ord(c) >= 0x80 else 1 for c in prefix))
                        else:
                            est = off
                        if best_start is None or est < best_start:
                            best_start = est
                    ordered_addrs.append(best_start if best_start is not None else min(by_step[s]))
                ptrs = find_script_pointer(
                    snaps,
                    ordered_addrs,
                    domain=domain,
                    encoding=enc,
                    max_slack=24,
                )
                logger.info(
                    "auto-hook script-pointer search: addrs=%s -> %d match(es): %s",
                    ordered_addrs,
                    len(ptrs),
                    [(hex(p.ptr_addr), p.ptr_size, hex(p.base_offset), p.slack) for p in ptrs],
                )
                if ptrs:
                    pm = ptrs[0]
                    logger.info(
                        "auto-hook script pointer found: %s:0x%X (size=%d, base=0x%X, slack=%d)",
                        pm.domain,
                        pm.ptr_addr,
                        pm.ptr_size,
                        pm.base_offset,
                        pm.slack,
                    )
                    res = await self.tool_register_hook(
                        pm.domain,
                        pm.ptr_addr,
                        pm.ptr_size,
                        enc,
                        end_bytes=[0],
                        ptr_size=pm.ptr_size,
                        base_offset=pm.base_offset,
                        rom_hash=rom_hash,
                        rom_name=rom_name,
                    )
                    if res.get("registered") and self._hook is not None:
                        return self._hook
        return None

    async def run(
        self,
        *,
        rom_hash: str,
        rom_name: str | None = None,
        on_event: EventHandler | None = None,
        wait_advance: Callable[[int], Awaitable[None]] | None = None,
    ) -> MemoryHook | None:
        """Run the full guided capture + tool loop; returns the hook or None."""
        if not rom_hash:
            raise AgentError("no ROM loaded (rom_hash unknown)")
        info = await self._bridge.request("get_rom_info", timeout=5.0)
        if not info.get("ok"):
            raise AgentError(f"get_rom_info failed: {info.get('error')}")
        self._domains = {
            str(k): int(v) for k, v in info["data"].get("domains", {}).items()
        }
        snap_candidates = [
            d for d, sz in self._domains.items()
            if 0 < sz <= MAX_SNAPSHOT_BYTES and d not in _SKIP_DOMAINS
        ]
        if not snap_candidates:
            raise AgentError(
                f"core exposes no snapshottable RAM/VRAM domain: {sorted(self._domains)}"
            )

        for step in range(1, STEPS + 1):
            if step > 1 and wait_advance is not None:
                if on_event is not None:
                    res = on_event({"stage": "waiting_advance", "step": step})
                    if inspect.isawaitable(res):
                        await res
                await wait_advance(step)
            if on_event is not None:
                res = on_event({"stage": "capturing", "step": step})
                if inspect.isawaitable(res):
                    await res
            await self._capture_step(step, on_event)

        prescan_hits = self.prescan()
        tbl_hits: list[dict[str, Any]] = []
        if prescan_hits:
            logger.info("auto-hook pre-scan found %d hit(s): %s", len(prescan_hits), prescan_hits[:8])
            fast_hook = await self._try_auto_register_prescan(
                prescan_hits, rom_hash, rom_name
            )
            if fast_hook is not None:
                return fast_hook
        else:
            logger.info("auto-hook pre-scan found 0 standard-encoding hits; running .tbl solver")
            tbl_hits = self.prescan_tbl()
            if tbl_hits:
                logger.info("auto-hook .tbl solver found %d candidate(s): %s", len(tbl_hits), tbl_hits[:3])
            else:
                logger.info("auto-hook .tbl solver found 0 candidates")

        user = self._build_user_prompt(rom_name, prescan_hits, tbl_hits)
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user},
        ]
        seen_calls: set[tuple[str, str]] = set()
        for turn in range(self._max_turns):
            try:
                resp = await self._client.chat.completions.create(
                    model=self._cfg.text_model,
                    messages=messages,
                    tools=TOOLS,
                    temperature=0.1,
                    max_tokens=2048,
                    extra_body=self._cfg.extra_body or None,
                )
            except Exception as exc:  # noqa: BLE001
                raise AgentError(f"LLM tool call failed on turn {turn + 1}: {exc}") from exc
            msg = resp.choices[0].message
            tool_calls = getattr(msg, "tool_calls", None)
            if not tool_calls:
                snippet = (msg.content or "").strip().replace("\n", " ")[:300]
                logger.info(
                    "agent finished without register_hook (turn %d): %r",
                    turn,
                    snippet,
                )
                return None
            parsed_calls: list[tuple[Any, dict[str, Any]]] = []
            for tc in tool_calls:
                try:
                    raw_args = json.loads(tc.function.arguments or "{}")
                    args = raw_args if isinstance(raw_args, dict) else {}
                except json.JSONDecodeError:
                    args = {}
                parsed_calls.append((tc, args))
            messages.append(
                {
                    "role": "assistant",
                    "content": msg.content,
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.function.name,
                                # Always re-serialize validated dict so malformed
                                # tool JSON never poisons llama-server on later turns.
                                "arguments": json.dumps(args, ensure_ascii=False),
                            },
                        }
                        for tc, args in parsed_calls
                    ],
                }
            )
            for tc, args in parsed_calls:
                logger.info(
                    "agent turn %d/%d -> %s(%s)",
                    turn + 1,
                    self._max_turns,
                    tc.function.name,
                    args,
                )
                call_key = (tc.function.name, json.dumps(args, sort_keys=True, ensure_ascii=False))
                if call_key in seen_calls:
                    result_json = json.dumps(
                        {
                            "note": (
                                "Already called with these exact arguments — "
                                "result is unchanged above. Try a different address/tool "
                                "or call register_hook / stop."
                            )
                        }
                    )
                else:
                    seen_calls.add(call_key)
                    result = await self._exec_tool(
                        tc.function.name, args, rom_hash, rom_name
                    )
                    result_json = json.dumps(result, ensure_ascii=False)
                    if len(result_json) > 4000:
                        result_json = result_json[:4000] + '..."(truncated)"}'
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": result_json,
                    }
                )
                if self._hook is not None:
                    return self._hook
        logger.warning("auto-hook agent exhausted %d turns", self._max_turns)
        return None

    def _build_user_prompt(
        self,
        rom_name: str | None,
        prescan_hits: Sequence[dict[str, Any]] = (),
        tbl_hits: Sequence[dict[str, Any]] = (),
    ) -> str:
        lines = [f"ROM: {rom_name or '(unknown)'}"]
        lines.append("Domains: " + json.dumps(self._domains))
        for i, t in enumerate(self._texts, 1):
            lines.append(f"T{i}: {t}")
        if prescan_hits:
            lines.append("Pre-scan hits (Shift-JIS/CP932/EUC-JP/ASCII/UTF-8):")
            lines.append(json.dumps(list(prescan_hits[:25]), ensure_ascii=False))
            lines.append(
                "Note: if hits for steps 0, 1, and 2 are at the same offset it "
                "is a fixed dialogue buffer; if they are nearby sequential "
                "offsets in the same domain, the scene script is loaded "
                "statically in RAM (so diff_changed_regions will NOT show those "
                "bytes changing). Inspect the hit offset and call register_hook."
            )
        elif tbl_hits:
            lines.append("Deterministic .tbl solver candidates (custom encoding):")
            lines.append(json.dumps(list(tbl_hits), ensure_ascii=False))
            lines.append(
                "Inspect the candidate offset and call register_hook with "
                "encoding='custom_tbl' and the solved tbl mappings."
            )
        else:
            lines.append(
                "Pre-scan hits: none (text may use a custom .tbl encoding, "
                "compressed script, or be stored in a tilemap)."
            )
        lines.append(
            "Find the dialogue buffer and register_hook. Snapshots are indexed "
            f"0..{len(self._texts) - 1} per domain."
        )
        return "\n".join(lines)