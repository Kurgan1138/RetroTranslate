"""FastAPI WebSocket hub + pipeline orchestration (Task 1.5).

Wires the pieces together per ``docs/01-architecture.md`` and
``docs/04-overlay-and-ux.md``:

* ``BizHawkBridge`` (TCP 8766) feeds frames into the vision
  :class:`~app.vision.stability.StabilityGate`.
* Stable frames go through :class:`~app.llm.translator.Translator`
  (OCR -> cache -> translate) and are broadcast to overlay clients as
  ``{"type": "translation", ...}``.
* ``EmuHawk`` client-area rects are broadcast as ``{"type": "window_rect", ...}``
  so the transparent overlay can track the game window.
* Overlay commands (``set_roi``, ``trigger_ocr``, ``update_glossary``,
  ``toggle_stt``, ``start_auto_hook``) are handled on ``/ws``.

Run with::

    python -m backend.app.main            # or: uvicorn backend.app.main:app
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import logging
import os
import signal
import struct
import time
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fastapi import FastAPI, WebSocket
from PIL import Image

from .audio import (
    AudioCaptureError,
    ProcessAudioCapture,
    SileroVadSegmenter,
    SttPipeline,
    SubtitleLine,
    WhisperTranscriber,
)
from .bridge_client import BizHawkBridge, BridgeError
from .llm import LLMConfig, TranslationCache, Translator, make_client
from .memory import (
    AgentError,
    AutoHookAgent,
    MemoryHook,
    ProfileStore,
    Tbl,
    decode_alicesoft_sjis,
    decode_jis_be,
    decode_jis_le,
    decode_pc98_tvram,
)
from .vision import (
    FrameReady,
    NormalizedRoi,
    Roi,
    StabilityGate,
    auto_upscale_factor,
    crop_roi,
    detect_text_roi,
    isolate_text,
    load_frame,
    to_data_url,
    upscale_nearest,
    load_frame,
    to_data_url,
)
from .window_tracker import WindowTracker

logger = logging.getLogger("retrotranslate.hub")

WS_PATH = "/ws"
FRAME_HZ = 12.0
TRACK_HZ = 10.0
#: Subtitle auto-expire TTL per docs/04 (spec example: 4500 ms).
SUBTITLE_TTL_MS = 4500


@dataclass
class Session:
    """Pipeline state shared by the WS hub and background tasks."""

    bridge: BizHawkBridge
    translator: Translator | None
    tracker: WindowTracker
    cache_path: str = "profiles/translations.db"
    frame_hz: float = FRAME_HZ
    track_hz: float = TRACK_HZ

    gate: StabilityGate | None = None
    roi: Roi | NormalizedRoi | None = None
    menu_roi: Roi | NormalizedRoi | None = None
    glossary: dict[str, str] = field(default_factory=dict)
    history: list[dict[str, Any]] = field(default_factory=list)
    rom_name: str | None = None
    rom_hash: str | None = None
    frame_w: int = 256
    frame_h: int = 224
    stt_enabled: bool = False
    subtitle_ttl_ms: int = SUBTITLE_TTL_MS
    #: Injectable (capture, pipeline) factory for offline tests; None = real WASAPI STT.
    stt_factory: Callable[[], tuple[Any, Any]] | None = None
    ocr_enabled: bool = True
    ocr_filter: str = "none"  # none | white | yellow
    auto_roi: bool = False
    _last_auto_roi: Roi | None = None
    custom_prompt: str = ""
    mode: str = "vision"
    active_hook: MemoryHook | None = None
    _last_mem_text: str | None = None
    _last_ptr_addr: int | None = None
    script_mode: bool = False
    _script_entries: list[tuple[str, str, str | None]] = field(default_factory=list)
    _script_index: int = 0
    mem_buffer_ms: int = 2500
    _mem_buf: list[str] = field(default_factory=list)
    _mem_flush_task: asyncio.Task[None] | None = None
    llm_client: Any = None
    llm_cfg: LLMConfig | None = None
    on_shutdown: Callable[[], None] | None = None
    clients: set[WebSocket] = field(default_factory=set)
    _tasks: list[asyncio.Task[None]] = field(default_factory=list)
    _hook_task: asyncio.Task[None] | None = None
    _hook_advance: asyncio.Event | None = None
    _llm_task: asyncio.Task[Any] | None = None
    _stt_task: asyncio.Task[None] | None = None
    _stt_capture: Any = None
    _last_subtitle_text: str | None = None
    _running: bool = False

    # -- lifecycle -----------------------------------------------------------

    async def start(self) -> None:
        if self._running:
            return
        self._running = True
        await self.bridge.start()
        self.bridge.add_event_handler(self._on_bridge_event)
        self._tasks = [
            asyncio.create_task(self._frame_pump(), name="frame-pump"),
            asyncio.create_task(self._window_track(), name="window-track"),
            asyncio.create_task(self._status_watch(), name="status-watch"),
        ]

    async def stop(self) -> None:
        self._running = False
        for t in self._tasks:
            t.cancel()
        for t in self._tasks:
            try:
                await t
            except (asyncio.CancelledError, Exception) as exc:  # noqa: BLE001
                logger.debug("task %s ended: %s", t.get_name(), exc)
        self._tasks = []
        if self._hook_task is not None and not self._hook_task.done():
            self._hook_task.cancel()
            try:
                await self._hook_task
            except (asyncio.CancelledError, Exception):  # noqa: BLE001
                pass
        self._hook_task = None
        if self._llm_task is not None and not self._llm_task.done():
            self._llm_task.cancel()
            try:
                await self._llm_task
            except (asyncio.CancelledError, Exception):  # noqa: BLE001
                pass
        self._llm_task = None
        await self._stop_stt()
        for ws in list(self.clients):
            try:
                await ws.close()
            except Exception as exc:  # noqa: BLE001
                logger.debug("client close failed: %s", exc)
        self.clients.clear()
        if self._mem_flush_task is not None and not self._mem_flush_task.done():
            self._mem_flush_task.cancel()
        self._mem_flush_task = None
        self._mem_buf = []
        await self.bridge.stop()

    # -- broadcast -------------------------------------------------------------

    async def broadcast(self, msg: dict[str, Any]) -> None:
        dead: list[WebSocket] = []
        for ws in list(self.clients):
            try:
                await ws.send_json(msg)
            except Exception:  # noqa: BLE001
                dead.append(ws)
        for ws in dead:
            self.clients.discard(ws)

    async def send_status(self) -> None:
        await self.broadcast(
            {
                "type": "status",
                "bridge_connected": self.bridge.connected,
                "rom_name": self.rom_name,
                "rom_hash": self.rom_hash,
                "frame_w": self.frame_w,
                "frame_h": self.frame_h,
                "mode": self.mode,
                "stt_enabled": self.stt_enabled,
                "ocr_enabled": self.ocr_enabled,
                "ocr_filter": self.ocr_filter,
                "auto_roi": self.auto_roi,
                "custom_prompt": self.custom_prompt,
                "llm_busy": self._is_llm_busy(),
                "script_mode": self.script_mode,
                "script_index": self._script_index,
                "script_total": len(self._script_entries),
            }
        )

    # -- bridge events -----------------------------------------------------------

    async def _on_bridge_event(self, msg: dict[str, Any]) -> None:
        ev = msg.get("event")
        if ev == "rom_loaded":
            self.rom_name = msg.get("name")
            self.rom_hash = msg.get("hash")
            self.frame_w = int(msg.get("width") or self.frame_w)
            self.frame_h = int(msg.get("height") or self.frame_h)
            self.active_hook = None
            self._last_mem_text = None
            self._last_ptr_addr = None
            self._script_entries = []
            self._script_index = 0
            if self._mem_flush_task is not None and not self._mem_flush_task.done():
                self._mem_flush_task.cancel()
            self._mem_flush_task = None
            self._mem_buf = []
            self.mode = "vision"
            if self.gate is not None:
                self.gate.reset()
            await self.send_status()
            asyncio.create_task(self._load_rom_profile(), name="load-profile")
        elif ev == "memory_changed":
            # Run as a task so bridge_client's read loop stays free for
            # follow-up read_memory requests (e.g. script-pointer hooks).
            asyncio.create_task(self._handle_memory_changed(msg), name="memory-changed")

    async def _load_rom_profile(self) -> None:
        if not self.rom_hash:
            return
        store = ProfileStore(Path("profiles"))
        profile_path = store.path(self.rom_hash)
        if not profile_path.exists() and self.rom_name:
            # Writable disk images (e.g. PC-98 .HDI) change SHA-1 whenever the
            # game saves or updates timestamps. Fall back to matching rom_name
            # so hooks, menu ROIs, glossaries, and cached translations persist.
            target = self.rom_name.strip().lower()
            for cand in sorted(Path("profiles").glob("*.json")):
                try:
                    data = store.load(cand.stem)
                except Exception:  # noqa: BLE001
                    continue
                if str(data.get("rom_name", "")).strip().lower() == target:
                    profile_path = cand
                    stable_hash = str(data.get("rom_hash") or cand.stem)
                    logger.info(
                        "profile hash changed (%s -> %s); matched by rom_name %r",
                        self.rom_hash,
                        stable_hash,
                        self.rom_name,
                    )
                    self.rom_hash = stable_hash
                    break
        if not profile_path.exists():
            return
        profile = store.load(profile_path.stem)
        if isinstance(profile.get("glossary"), dict):
            self.glossary.update(
                {str(k): str(v) for k, v in profile["glossary"].items()}
            )
        roi_data = profile.get("vision_roi")
        if isinstance(roi_data, dict) and all(k in roi_data for k in ("x", "y", "w", "h")):
            self._set_roi(roi_data)
        menu_roi_data = profile.get("menu_roi")
        if isinstance(menu_roi_data, dict) and all(k in menu_roi_data for k in ("x", "y", "w", "h")):
            self._set_menu_roi(menu_roi_data)
        if profile.get("ocr_filter") in ("none", "white", "yellow"):
            self.ocr_filter = str(profile["ocr_filter"])
        if isinstance(profile.get("custom_prompt"), str):
            self.custom_prompt = profile["custom_prompt"]
        hook_data = profile.get("memory_hook")
        if isinstance(hook_data, dict) and hook_data.get("enabled"):
            try:
                hook = MemoryHook.from_profile(hook_data)
            except (KeyError, TypeError, ValueError):
                logger.warning("invalid memory_hook in profile %s", profile_path)
                return
            resp = await self.bridge.request(
                "set_watches",
                interval_frames=6,
                stabilize_frames=3,
                watches=[
                    {
                        "id": "dialogue",
                        "domain": hook.domain,
                        "addr": hook.addr,
                        "length": hook.length,
                    }
                ],
                timeout=5.0,
            )
            if resp.get("ok"):
                self.active_hook = hook
                self.mode = "memory_hook"
                self.ocr_enabled = False
                logger.info(
                    "auto-loaded hook from %s: %s:%d+%d",
                    profile_path.name,
                    hook.domain,
                    hook.addr,
                    hook.length,
                )
                await self.send_status()
            else:
                logger.warning("failed to activate saved hook: %s", resp.get("error"))

    def _decode_hook_bytes(self, raw: bytes) -> str:
        hook = self.active_hook
        if hook is None:
            return ""
        # Trim at first configured end byte if present.
        if hook.end_bytes:
            end_set = set(hook.end_bytes)
            for idx, b in enumerate(raw):
                if b in end_set:
                    raw = raw[:idx]
                    break
        if hook.encoding == "tile16" and hook.tbl_path:
            tbl = Tbl.from_file(
                hook.tbl_path,
                control=hook.control_bytes,
                end_bytes=hook.end_bytes,
            )
            return tbl.decode_tile16(raw).strip()
        if hook.encoding == "custom_tbl" and hook.tbl_path:
            tbl = Tbl.from_file(
                hook.tbl_path,
                control=hook.control_bytes,
                end_bytes=hook.end_bytes,
            )
            return tbl.decode(raw).strip()
        if hook.encoding == "alicesoft_sjis":
            return decode_alicesoft_sjis(raw).strip()
        if hook.encoding == "pc98_tvram":
            return decode_pc98_tvram(raw).strip()
        if hook.encoding == "jis_le":
            return decode_jis_le(raw).strip()
        if hook.encoding == "jis_be":
            return decode_jis_be(raw).strip()
        enc = "cp932" if hook.encoding == "shift_jis" else hook.encoding
        return raw.decode(enc, errors="ignore").strip()

    def _is_llm_busy(self) -> bool:
        llm_active = self._llm_task is not None and not self._llm_task.done()
        hook_active = self._hook_task is not None and not self._hook_task.done()
        return llm_active or hook_active

    async def _run_llm(self, coro: Any) -> tuple[bool, Any]:
        """Run an LLM coroutine as a cancellable task; returns ``(ok, result)``."""
        if self._llm_task is not None and not self._llm_task.done():
            self._llm_task.cancel()
        task: asyncio.Task[Any] = asyncio.create_task(coro, name="llm-call")
        self._llm_task = task
        await self.send_status()
        try:
            return True, await task
        except asyncio.CancelledError:
            logger.info("LLM call cancelled by user")
            return False, None
        finally:
            if self._llm_task is task:
                self._llm_task = None
            await self.send_status()

    async def _cancel_llm(self) -> None:
        cancelled = False
        if self._llm_task is not None and not self._llm_task.done():
            self._llm_task.cancel()
            cancelled = True
        if self._hook_task is not None and not self._hook_task.done():
            self._hook_task.cancel()
            cancelled = True
        if cancelled:
            logger.info("cancel_llm: aborted active AI call")
            await self.broadcast({"type": "ack", "cmd": "cancel_llm", "note": "Cancelled"})
        await self.send_status()

    def _resolve_ptr_addr(self, raw: bytes) -> tuple[int, int] | None:
        """Resolve ``(ptr_val, target_addr)`` from raw pointer watch bytes."""
        hook = self.active_hook
        if hook is None or hook.ptr_size not in (2, 4) or len(raw) < hook.ptr_size:
            return None
        if hook.ptr_size == 4 and hook.base_offset < 0:
            # 16-bit x86 real-mode far pointer: [offset:u16 LE][segment:u16 LE]
            off_val, seg_val = struct.unpack_from("<HH", raw, 0)
            return (seg_val << 16) | off_val, (seg_val << 4) + off_val
        fmt = "<H" if hook.ptr_size == 2 else "<I"
        (ptr_val,) = struct.unpack_from(fmt, raw, 0)
        return ptr_val, hook.base_offset + ptr_val

    async def _broadcast_script_entry(self) -> None:
        if not self._script_entries:
            await self.send_status()
            return
        idx = max(0, min(self._script_index, len(self._script_entries) - 1))
        self._script_index = idx
        src, tr, sp = self._script_entries[idx]
        entry = {
            "type": "translation",
            "source": "script_reader",
            "speaker": sp,
            "original": src,
            "translated": tr,
            "latency_ms": 0,
            "cached": True,
        }
        self.history.append(entry)
        await self.broadcast(entry)
        await self.send_status()

    async def _load_script_scene(self, raw_mem: bytes) -> None:
        if self.translator is None or self.translator._cache is None:
            return
        scene_text = self._decode_hook_bytes(raw_mem)
        if not scene_text:
            return
        rom_hash = self.rom_hash or "unknown"
        entries = await asyncio.to_thread(
            self.translator._cache.find_scene_entries, rom_hash, scene_text
        )
        logger.info(
            "script reader: matched %d cached entries from %d-byte scene",
            len(entries),
            len(raw_mem),
        )
        if not entries:
            await self.send_status()
            return
        if entries == self._script_entries:
            return
        self._script_entries = entries
        self._script_index = 0
        await self._broadcast_script_entry()

    async def _sync_script_from_hook(self) -> None:
        hook = self.active_hook
        if hook is None or not self.bridge.connected:
            await self.send_status()
            return
        if hook.ptr_size in (2, 4):
            ptr_resp = await self.bridge.request(
                "read_memory",
                domain=hook.domain,
                addr=hook.addr,
                length=hook.ptr_size,
                timeout=5.0,
            )
            if not ptr_resp.get("ok"):
                await self.send_status()
                return
            resolved = self._resolve_ptr_addr(base64.b64decode(ptr_resp["data"]["bytes_b64"]))
            if resolved is None:
                await self.send_status()
                return
            _, target_addr = resolved
            self._last_ptr_addr = target_addr
            read_addr = target_addr
            read_len = 4096
        else:
            read_addr = hook.addr
            read_len = max(hook.length, 4096)
        resp = await self.bridge.request(
            "read_memory",
            domain=hook.domain,
            addr=read_addr,
            length=read_len,
            timeout=5.0,
        )
        if not resp.get("ok"):
            await self.send_status()
            return
        await self._load_script_scene(base64.b64decode(resp["data"]["bytes_b64"]))

    async def _handle_memory_changed(self, msg: dict[str, Any]) -> None:
        if self.mode != "memory_hook" or self.active_hook is None or self.translator is None:
            return
        b64 = msg.get("bytes_b64")
        if not isinstance(b64, str) or not b64:
            return
        try:
            raw = base64.b64decode(b64)
            if self.active_hook.ptr_size in (2, 4):
                resolved = self._resolve_ptr_addr(raw)
                if resolved is None:
                    return
                ptr_val, cur_addr = resolved
                prev_addr = self._last_ptr_addr
                self._last_ptr_addr = cur_addr
                if self.script_mode:
                    if prev_addr == cur_addr and self._script_entries:
                        return
                    resp = await self.bridge.request(
                        "read_memory",
                        domain=self.active_hook.domain,
                        addr=cur_addr,
                        length=4096,
                        timeout=5.0,
                    )
                    if not resp.get("ok"):
                        return
                    raw_mem = base64.b64decode(resp["data"]["bytes_b64"])
                    if raw_mem[:8] == b"\x00" * 8:
                        return
                    await self._load_script_scene(raw_mem)
                    return
                if not self.active_hook.end_bytes:
                    # End-of-line / delta-slicing pointer hook (e.g. Dangerous Toys RAM:0x02230C,
                    # Pro Student G AliceSoft S-DPS RAM:0x018B5C).
                    if prev_addr is None:
                        logger.info(
                            "pointer hook: re-seeded ptr=0x%X addr=0x%X (prev=None)",
                            ptr_val,
                            cur_addr,
                        )
                        return
                    is_jump = cur_addr <= prev_addr or cur_addr - prev_addr > 512
                    if is_jump:
                        if self.active_hook.encoding != "alicesoft_sjis":
                            logger.info(
                                "pointer hook: re-seeded ptr=0x%X addr=0x%X (prev=%s)",
                                ptr_val,
                                cur_addr,
                                hex(prev_addr),
                            )
                            return
                        if cur_addr < prev_addr:
                            # Backward jump back to a menu loop: the engine may have
                            # printed one final short line right after prev_addr within
                            # the same watch poll. Peek forward from prev_addr first.
                            tail_resp = await self.bridge.request(
                                "read_memory",
                                domain=self.active_hook.domain,
                                addr=prev_addr,
                                length=96,
                                timeout=5.0,
                            )
                            if tail_resp.get("ok"):
                                tail_raw = base64.b64decode(tail_resp["data"]["bytes_b64"])
                                tail_raw = tail_raw.lstrip(b"\x00\x41\x52")
                                stop_idx = len(tail_raw)
                                for delim in (b"\x00", b"\x41"):
                                    pos = tail_raw.find(delim)
                                    if 0 <= pos < stop_idx:
                                        stop_idx = pos
                                tail_text = self._decode_hook_bytes(tail_raw[:stop_idx])
                                if tail_text and any(
                                    ("\u3040" <= ch <= "\u30ff") or ("\u4e00" <= ch <= "\u9fff")
                                    for ch in tail_text
                                ):
                                    logger.info(
                                        "pointer hook: recovered trailing line at %s: %s",
                                        hex(prev_addr),
                                        tail_text[:80].replace("\n", " / "),
                                    )
                                    text = tail_text
                                    # Bypass normal read_memory path below; proceed to buffer/translate.
                                    raw_mem = tail_raw[:stop_idx]
                                    tail_recovered = True
                                else:
                                    tail_recovered = False
                            else:
                                tail_recovered = False
                        else:
                            tail_recovered = False
                        if not tail_recovered:
                            # On AliceSoft forward menu branch jumps, recover the just-printed line
                            # by scanning backwards from cur_addr to the previous box/line break.
                            back_len = min(160, cur_addr)
                            read_addr = cur_addr - back_len
                            read_len = back_len
                            logger.info(
                                "pointer hook: branch jump ptr=0x%X addr=0x%X (prev=%s); reading %dB back",
                                ptr_val,
                                cur_addr,
                                hex(prev_addr),
                                read_len,
                            )
                    else:
                        tail_recovered = False
                        read_addr = prev_addr
                        read_len = cur_addr - prev_addr
                else:
                    is_jump = False
                    tail_recovered = False
                    read_addr = cur_addr
                    read_len = 512
                if not tail_recovered:
                    resp = await self.bridge.request(
                        "read_memory",
                        domain=self.active_hook.domain,
                        addr=read_addr,
                        length=read_len,
                        timeout=5.0,
                    )
                    if not resp.get("ok"):
                        return
                    raw_mem = base64.b64decode(resp["data"]["bytes_b64"])
                    if not self.active_hook.end_bytes and is_jump:
                        # Trim trailing break bytes, then keep only the text after the prior break.
                        trimmed = raw_mem.rstrip(b"\x00\x41\x52")
                        cut = max(
                            trimmed.rfind(b"\x00"),
                            trimmed.rfind(b"\x41"),
                            trimmed.rfind(b"\x52"),
                        )
                        if cut >= 0:
                            raw_mem = trimmed[cut + 1 :]
                        else:
                            raw_mem = trimmed
                    text = self._decode_hook_bytes(raw_mem)
                    if not self.active_hook.end_bytes and is_jump:
                        # Skip non-dialogue bytecode when returning to a menu loop (e.g. "□{").
                        if not any(
                            ("\u3040" <= ch <= "\u30ff") or ("\u4e00" <= ch <= "\u9fff")
                            for ch in text
                        ):
                            logger.info(
                                "pointer hook: skipped non-JP branch jump ptr=0x%X text=%r",
                                ptr_val,
                                text,
                            )
                            return
                if not text or raw_mem[:8] == b"\x00" * 8:
                    logger.info(
                        "pointer hook: skipped empty/zero read ptr=0x%X addr=0x%X",
                        ptr_val,
                        cur_addr,
                    )
                    return
                logger.info(
                    "pointer hook: ptr=0x%X addr=0x%X prev=%s text=%s",
                    ptr_val,
                    cur_addr,
                    hex(prev_addr) if prev_addr is not None else None,
                    text[:80].replace("\n", " / "),
                )
            else:
                text = self._decode_hook_bytes(raw)
        except Exception:  # noqa: BLE001
            logger.exception("failed to decode memory_changed payload")
            return
        if self.script_mode:
            await self._load_script_scene(raw)
            return
        if not text or text == self._last_mem_text:
            return
        self._last_mem_text = text
        if self.mem_buffer_ms > 0:
            if not self._mem_buf or self._mem_buf[-1] != text:
                self._mem_buf.append(text)
            if self._mem_flush_task is not None and not self._mem_flush_task.done():
                self._mem_flush_task.cancel()
                self._mem_flush_task = None
            # Flush immediately on sentence/box-ending punctuation (unless a 「 quote
            # is still open); otherwise wait so slow/paused lines stay combined.
            combined_so_far = "".join(self._mem_buf)
            open_quote = combined_so_far.count("「") > combined_so_far.count("」")
            ends_sentence = text.rstrip().endswith(
                ("。", "！", "？", "!", "?", "」", "』", "）", ")", "…")
            )
            if ends_sentence and not open_quote:
                await self._flush_mem_buf()
            else:
                delay_ms = 6000 if open_quote else self.mem_buffer_ms
                self._mem_flush_task = asyncio.create_task(
                    self._delayed_flush_mem_buf(delay_ms), name="mem-buf-flush"
                )
            return
        await self._translate_mem_text(text)

    async def _delayed_flush_mem_buf(self, delay_ms: int | None = None) -> None:
        wait_ms = self.mem_buffer_ms if delay_ms is None else delay_ms
        try:
            await asyncio.sleep(wait_ms / 1000.0)
        except asyncio.CancelledError:
            return
        self._mem_flush_task = None
        await self._flush_mem_buf()

    async def _flush_mem_buf(self) -> None:
        if not self._mem_buf:
            return
        combined = "".join(self._mem_buf).strip()
        self._mem_buf = []
        if combined:
            await self._translate_mem_text(combined)

    async def _translate_mem_text(self, text: str) -> None:
        if self.translator is None:
            return
        t0 = time.perf_counter()
        rom_hash = self.rom_hash or "unknown"
        cached = False
        speaker: str | None = None
        if self.translator._cache is not None:
            hit = await asyncio.to_thread(self.translator._cache.get, rom_hash, text)
            if hit is not None:
                translation, speaker = hit
                cached = True
        if not cached:
            try:
                ok, res = await self._run_llm(
                    self.translator.translate(
                        text, glossary=self.glossary, custom_prompt=self.custom_prompt
                    )
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning("memory_hook translation failed: %s", exc)
                await self.broadcast(
                    {
                        "type": "ack",
                        "cmd": "memory_hook",
                        "note": "LLM JSON error (skipped)",
                    }
                )
                return
            if not ok or res is None:
                return
            translation, speaker = res
            if self.translator._cache is not None:
                await asyncio.to_thread(
                    self.translator._cache.put, rom_hash, text, translation, speaker
                )
            self.translator._history.append(translation)
        latency_ms = int((time.perf_counter() - t0) * 1000)
        entry = {
            "type": "translation",
            "source": "memory_hook",
            "speaker": speaker,
            "original": text,
            "translated": translation,
            "latency_ms": latency_ms,
            "cached": cached,
        }
        self.history.append(entry)
        await self.broadcast(entry)

    async def _status_watch(self) -> None:
        last: bool | None = None
        while self._running:
            cur = self.bridge.connected
            if cur != last:
                last = cur
                await self.send_status()
            await asyncio.sleep(0.25)

    # -- frame pump ---------------------------------------------------------------

    async def _capture(self) -> Image.Image | None:
        try:
            resp = await self.bridge.request("capture_frame", timeout=2.0)
        except BridgeError as exc:
            # Expected when BizHawk is paused (Lua loop stops advancing).
            logger.debug("capture_frame skipped: %s", exc)
            return None
        if not resp.get("ok"):
            logger.warning("capture_frame failed: %s", resp.get("error"))
            return None
        return load_frame(resp["data"]["path"])

    async def _frame_pump(self) -> None:
        interval = 1.0 / self.frame_hz
        while self._running:
            hooking = self._hook_task is not None and not self._hook_task.done()
            if self.bridge.connected and self.ocr_enabled and not hooking:
                img = await self._capture()
                if img is not None:
                    if self.auto_roi and self.ocr_filter != "none":
                        detected = detect_text_roi(img, self.ocr_filter)
                        if detected is not None:
                            prev = self._last_auto_roi
                            moved = prev is None or (
                                abs(detected.x - prev.x) >= 16
                                or abs(detected.y - prev.y) >= 16
                                or abs(detected.w - prev.w) >= 24
                                or abs(detected.h - prev.h) >= 16
                            )
                            if moved or self.gate is None:
                                self._last_auto_roi = detected
                                self.roi = detected
                                self.gate = StabilityGate(detected, text_filter=self.ocr_filter)
                                logger.info("auto-ROI updated: %r", detected)
                    if self.gate is not None:
                        ev = self.gate.feed(img)
                        if ev is not None:
                            await self._handle_frame_ready(ev)
            await asyncio.sleep(interval)

    async def _handle_frame_ready(self, ev: FrameReady) -> None:
        if self.translator is None:
            return
        if self.rom_hash is None:
            resp = await self.bridge.request("get_rom_info", timeout=2.0)
            if resp.get("ok"):
                d = resp["data"]
                self.rom_name = d.get("name")
                self.rom_hash = d.get("hash") or "unknown"
                self.frame_w = int(d.get("width") or self.frame_w)
                self.frame_h = int(d.get("height") or self.frame_h)
            else:
                logger.warning("skipping translation: rom_hash unknown")
                return
        t0 = time.perf_counter()
        ocr_img = ev.image
        logger.info(
            "OCR sending frame (filter=%s, %dx%d) to LLM",
            self.ocr_filter,
            ocr_img.width,
            ocr_img.height,
        )
        try:
            ok, tr = await self._run_llm(
                self.translator.process(
                    ocr_img,
                    rom_hash=self.rom_hash,
                    glossary=self.glossary,
                    custom_prompt=self.custom_prompt,
                )
            )
        except Exception:  # keep the pump alive
            logger.exception("translation failed")
            return
        if not ok or tr is None:
            logger.info("OCR returned empty text or was cancelled (skipped)")
            return
        latency_ms = int((time.perf_counter() - t0) * 1000)
        entry = {
            "type": "translation",
            "source": "vision",
            "speaker": tr.speaker,
            "original": tr.source_text,
            "translated": tr.translation,
            "latency_ms": latency_ms,
            "cached": tr.cached,
        }
        self.history.append(entry)
        await self.broadcast(entry)

    # -- window tracking ----------------------------------------------------------

    async def _window_track(self) -> None:
        interval = 1.0 / self.track_hz
        while self._running:
            try:
                rect, changed = self.tracker.poll()
                if changed and rect is not None:
                    logger.info(
                        "window_rect: x=%d y=%d w=%d h=%d",
                        rect.x,
                        rect.y,
                        rect.w,
                        rect.h,
                    )
                    await self.broadcast(
                        {
                            "type": "window_rect",
                            "x": rect.x,
                            "y": rect.y,
                            "w": rect.w,
                            "h": rect.h,
                        }
                    )
            except Exception:  # noqa: BLE001
                logger.exception("window_track poll failed")
            await asyncio.sleep(interval)

    # -- overlay commands -----------------------------------------------------------

    async def handle_command(self, msg: dict[str, Any]) -> None:
        ctype = msg.get("type")
        if ctype == "set_roi":
            self._set_roi(msg)
        elif ctype == "set_menu_roi":
            self._set_menu_roi(msg)
        elif ctype == "translate_menu":
            await self._translate_menu()
        elif ctype == "trigger_ocr":
            await self._trigger_ocr()
        elif ctype == "update_glossary":
            term, tr = msg.get("term"), msg.get("translation")
            if isinstance(term, str) and isinstance(tr, str):
                self.glossary[term] = tr
        elif ctype == "toggle_stt":
            enabled = bool(msg.get("enabled"))
            if enabled != self.stt_enabled:
                self.stt_enabled = enabled
                if enabled:
                    await self._start_stt()
                else:
                    await self._stop_stt()
            await self.send_status()
        elif ctype == "toggle_ocr":
            self.ocr_enabled = bool(msg.get("enabled"))
            if self.ocr_enabled:
                self.mode = "vision"
            elif self.active_hook is not None:
                self.mode = "memory_hook"
            logger.info("toggle_ocr: enabled=%s mode=%s", self.ocr_enabled, self.mode)
            await self.send_status()
        elif ctype == "set_mode":
            m = msg.get("mode")
            if m in ("vision", "memory_hook"):
                self.mode = m
                if m == "vision":
                    self.ocr_enabled = True
                await self.send_status()
        elif ctype == "set_ocr_filter":
            mode = msg.get("mode")
            if mode in ("none", "white", "yellow"):
                self.ocr_filter = mode
                if self.gate is not None:
                    self.gate.set_filter(mode)
                if self.rom_hash:
                    store = ProfileStore(Path("profiles"))
                    prof = store.load(self.rom_hash)
                    prof["ocr_filter"] = mode
                    store.save(self.rom_hash, prof)
                await self.send_status()
        elif ctype == "preview_ocr":
            await self._preview_ocr()
        elif ctype == "set_auto_roi":
            self.auto_roi = bool(msg.get("enabled"))
            self._last_auto_roi = None
            logger.info("set_auto_roi: %s", self.auto_roi)
            await self.send_status()
        elif ctype == "translate_now":
            await self._translate_now()
        elif ctype == "set_custom_prompt":
            prompt = msg.get("prompt")
            if isinstance(prompt, str):
                self.custom_prompt = prompt.strip()
                if self.rom_hash:
                    store = ProfileStore(Path("profiles"))
                    prof = store.load(self.rom_hash)
                    prof["custom_prompt"] = self.custom_prompt
                    store.save(self.rom_hash, prof)
                await self.send_status()
        elif ctype == "start_auto_hook":
            await self._start_auto_hook()
        elif ctype == "hook_next_step":
            if self._hook_advance is not None:
                self._hook_advance.set()
        elif ctype == "script_toggle":
            enabled = bool(msg.get("enabled"))
            self.script_mode = enabled
            if enabled:
                self.ocr_enabled = False
                if self.active_hook is not None:
                    self.mode = "memory_hook"
                logger.info("script_mode enabled (OCR paused)")
                await self._sync_script_from_hook()
            else:
                logger.info("script_mode disabled")
                await self.send_status()
        elif ctype == "script_step":
            delta = msg.get("delta")
            if isinstance(delta, int) and self._script_entries:
                self._script_index = max(
                    0, min(self._script_index + delta, len(self._script_entries) - 1)
                )
                await self._broadcast_script_entry()
        elif ctype == "script_sync":
            await self._sync_script_from_hook()
        elif ctype == "clear_cache":
            scope = None if msg.get("all") else self.rom_hash
            deleted = 0
            if self.translator is not None and self.translator._cache is not None:
                deleted = await asyncio.to_thread(self.translator._cache.clear, scope)
            self._last_mem_text = None
            if self.gate is not None:
                self.gate.reset()
            logger.info("clear_cache: scope=%s deleted=%d", scope or "ALL", deleted)
            await self.broadcast(
                {
                    "type": "ack",
                    "cmd": "clear_cache",
                    "note": f"Cleared {deleted} cached",
                }
            )
        elif ctype == "cancel_llm":
            await self._cancel_llm()
        elif ctype == "shutdown":
            await self.request_shutdown()
        else:
            logger.warning("unknown overlay command: %r", ctype)

    async def request_shutdown(self) -> None:
        """Broadcast shutdown to overlays, stop session, and signal exit."""
        logger.info("shutdown requested")
        await self.broadcast({"type": "shutdown"})
        await self.stop()
        if self.on_shutdown is not None:
            self.on_shutdown()

    def _set_roi(self, msg: dict[str, Any]) -> None:
        vals = [msg.get(k) for k in ("x", "y", "w", "h")]
        if not all(isinstance(v, (int, float)) for v in vals):
            logger.warning("set_roi with bad values: %r", msg)
            return
        x, y, w, h = (float(v) for v in vals)  # type: ignore[misc]
        if max(x, y, w, h) <= 1.0:
            roi: Roi | NormalizedRoi = NormalizedRoi(x=x, y=y, w=w, h=h)
        else:
            roi = Roi(x=int(x), y=int(y), w=int(w), h=int(h))
            try:
                roi.validate(self.frame_w, self.frame_h)
            except ValueError as exc:
                logger.warning("set_roi rejected: %s", exc)
                return
        self.roi = roi
        self.gate = StabilityGate(roi, text_filter=self.ocr_filter)
        logger.info("ROI set: %r (filter=%s)", roi, self.ocr_filter)

    def _set_menu_roi(self, msg: dict[str, Any]) -> None:
        vals = [msg.get(k) for k in ("x", "y", "w", "h")]
        if not all(isinstance(v, (int, float)) for v in vals):
            logger.warning("set_menu_roi with bad values: %r", msg)
            return
        x, y, w, h = (float(v) for v in vals)  # type: ignore[misc]
        if max(x, y, w, h) <= 1.0:
            roi: Roi | NormalizedRoi = NormalizedRoi(x=x, y=y, w=w, h=h)
        else:
            roi = Roi(x=int(x), y=int(y), w=int(w), h=int(h))
            try:
                roi.validate(self.frame_w, self.frame_h)
            except ValueError as exc:
                logger.warning("set_menu_roi rejected: %s", exc)
                return
        self.menu_roi = roi
        if self.rom_hash:
            store = ProfileStore(Path("profiles"))
            prof = store.load(self.rom_hash)
            prof["menu_roi"] = {"x": x, "y": y, "w": w, "h": h}
            store.save(self.rom_hash, prof)
        logger.info("Menu ROI set: %r", roi)

    async def _translate_menu(self) -> None:
        if not self.bridge.connected or self.translator is None:
            return
        roi = self.menu_roi or self.roi
        if roi is None:
            await self.broadcast(
                {"type": "ack", "cmd": "translate_menu", "note": "Draw MenuBox first"}
            )
            return
        img = await self._capture()
        if img is None:
            return
        crop = crop_roi(img, roi)
        if self.ocr_filter != "none":
            crop = isolate_text(crop, self.ocr_filter)
        t0 = time.perf_counter()
        try:
            ok, tr = await self._run_llm(
                self.translator.translate_menu(
                    crop,
                    rom_hash=self.rom_hash or "unknown",
                    glossary=self.glossary,
                    custom_prompt=self.custom_prompt,
                )
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("menu translation failed: %s", exc)
            await self.broadcast(
                {"type": "ack", "cmd": "translate_menu", "note": "Menu OCR failed"}
            )
            return
        if not ok or tr is None:
            return
        latency_ms = int((time.perf_counter() - t0) * 1000)
        await self.broadcast(
            {
                "type": "menu_translation",
                "original": tr.source_text,
                "translated": tr.translation,
                "latency_ms": latency_ms,
                "cached": tr.cached,
            }
        )

    # -- auto-hook (Task 2.3) -------------------------------------------------

    async def _start_auto_hook(self) -> None:
        if self._hook_task is not None and not self._hook_task.done():
            await self.broadcast({"type": "auto_hook", "stage": "already_running"})
            return
        if self.rom_hash is None:
            await self.broadcast(
                {"type": "auto_hook", "stage": "error", "error": "no ROM loaded"}
            )
            return
        self._hook_task = asyncio.create_task(self._run_auto_hook(), name="auto-hook")

    async def _run_auto_hook(self) -> None:
        if self.llm_client is None or self.llm_cfg is None:
            await self.broadcast(
                {"type": "auto_hook", "stage": "error", "error": "LLM not configured"}
            )
            return
        agent = AutoHookAgent(
            self.bridge, self.llm_client, self.llm_cfg, Path("profiles"), roi=self.roi
        )

        async def on_event(ev: dict[str, Any]) -> None:
            await self.broadcast({"type": "auto_hook", **ev})

        async def wait_advance(_step: int) -> None:
            ev = asyncio.Event()
            self._hook_advance = ev
            try:
                await asyncio.wait_for(ev.wait(), timeout=120.0)
            except TimeoutError as exc:
                raise AgentError("timed out waiting for next dialogue step") from exc
            finally:
                self._hook_advance = None

        try:
            try:
                hook = await agent.run(
                    rom_hash=self.rom_hash or "",
                    rom_name=self.rom_name,
                    on_event=on_event,
                    wait_advance=wait_advance,
                )
            except Exception as exc:  # noqa: BLE001
                logger.exception("auto-hook failed")
                await self.broadcast({"type": "auto_hook", "stage": "error", "error": str(exc)})
                return
            if hook is not None:
                self.active_hook = hook
                self._last_mem_text = None
                self.mode = "memory_hook"
                await self.broadcast(
                    {"type": "auto_hook", "stage": "done", "hook": hook.to_profile()}
                )
            else:
                await self.broadcast({"type": "auto_hook", "stage": "no_hook"})
        finally:
            self._hook_task = None
            await self.send_status()

    async def _preview_ocr(self) -> None:
        if not self.bridge.connected or self.roi is None:
            return
        img = await self._capture()
        if img is None:
            return
        crop = crop_roi(img, self.roi)
        filtered = isolate_text(crop, self.ocr_filter)
        await self.broadcast(
            {
                "type": "ocr_preview",
                "filter": self.ocr_filter,
                "data_url": to_data_url(filtered),
            }
        )

    async def _translate_now(self) -> None:
        """Capture one frame and translate immediately (auto-ROI, ROI, or full frame)."""
        if not self.bridge.connected or self.translator is None:
            return
        img = await self._capture()
        if img is None:
            return
        crop: Image.Image
        if self.auto_roi and self.ocr_filter != "none":
            detected = detect_text_roi(img, self.ocr_filter)
            if detected is not None:
                self._last_auto_roi = detected
                self.roi = detected
                crop = crop_roi(img, detected)
            else:
                crop = img
        elif self.roi is not None:
            crop = crop_roi(img, self.roi)
        else:
            crop = img
        crop = isolate_text(crop, self.ocr_filter)
        crop = upscale_nearest(crop, auto_upscale_factor(crop.width, crop.height))
        ev = FrameReady(
            hash="manual",
            image=crop,
            source_path=None,
            timestamp=time.monotonic(),
        )
        await self._handle_frame_ready(ev)

    async def _trigger_ocr(self) -> None:
        if not self.bridge.connected or self.gate is None or not self.ocr_enabled:
            return
        img = await self._capture()
        if img is None:
            return
        ev = self.gate.feed(img)
        if ev is None:
            # Not stable yet: re-feed once past the debounce window.
            await asyncio.sleep(0.25)
            ev = self.gate.feed(img)
        if ev is not None:
            await self._handle_frame_ready(ev)

    # -- STT subtitles (Task 3.3) ------------------------------------------------

    async def _start_stt(self) -> None:
        if self._stt_task is not None and not self._stt_task.done():
            return
        self._stt_task = asyncio.create_task(self._stt_loop(), name="stt")

    async def _stop_stt(self) -> None:
        task, self._stt_task = self._stt_task, None
        if task is not None and not task.done():
            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, Exception) as exc:  # noqa: BLE001
                logger.debug("stt task ended: %s", exc)
        capture, self._stt_capture = self._stt_capture, None
        if capture is not None:
            await asyncio.to_thread(capture.stop)

    def _build_stt(self) -> tuple[Any, Any]:
        """Return (capture, pipeline); injected factory wins for tests."""
        if self.stt_factory is not None:
            return self.stt_factory()
        capture = ProcessAudioCapture(mute_others=False)
        pipeline = SttPipeline(
            SileroVadSegmenter(),
            WhisperTranscriber(download_root=str(Path(".hf_cache"))),
            glossary=self.glossary,
        )
        return capture, pipeline

    async def _stt_loop(self) -> None:
        capture, pipeline = self._build_stt()
        try:
            capture.start()
        except Exception as exc:  # noqa: BLE001
            logger.exception("STT capture failed to start: %s", exc)
            self.stt_enabled = False
            await self.send_status()
            return
        self._stt_capture = capture
        logger.info("STT capture started")
        try:
            async for line in pipeline.run(capture.chunks()):
                logger.info(
                    "STT transcript (%.2fs-%.2fs): %r",
                    line.start_s,
                    line.end_s,
                    line.text,
                )
                await self._handle_subtitle(line)
        except asyncio.CancelledError:
            raise
        except Exception:  # keep the hub alive
            logger.exception("STT pipeline failed")
            self.stt_enabled = False
            await self.send_status()
        finally:
            await asyncio.to_thread(capture.stop)
            if self._stt_capture is capture:
                self._stt_capture = None

    async def _handle_subtitle(self, line: SubtitleLine) -> None:
        if self.translator is None:
            return
        text = line.text.strip()
        if not text or text == self._last_subtitle_text:
            return
        self._last_subtitle_text = text
        t0 = time.perf_counter()
        rom_hash = self.rom_hash or "unknown"
        cached = False
        translation: str | None = None
        speaker: str | None = None
        if self.translator._cache is not None:
            hit = await asyncio.to_thread(self.translator._cache.get, rom_hash, text)
            if hit is not None:
                translation, speaker = hit
                cached = True
        if translation is None:
            try:
                translation, speaker = await self.translator.translate(
                    text, glossary=self.glossary, custom_prompt=self.custom_prompt
                )
            except Exception:  # noqa: BLE001
                logger.exception("subtitle translation failed")
                return
            if self.translator._cache is not None:
                await asyncio.to_thread(
                    self.translator._cache.put, rom_hash, text, translation, speaker
                )
            self.translator._history.append(translation)
        latency_ms = int((time.perf_counter() - t0) * 1000)
        entry = {
            "type": "subtitle",
            "original": text,
            "translated": translation,
            "ttl_ms": self.subtitle_ttl_ms,
        }
        self.history.append(
            {
                "type": "subtitle",
                "source": "stt",
                "original": text,
                "translated": translation,
                "latency_ms": latency_ms,
                "cached": cached,
            }
        )
        await self.broadcast(entry)


def create_app(session: Session) -> FastAPI:
    @contextlib.asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        await session.start()
        try:
            yield
        finally:
            await session.stop()

    app = FastAPI(
        title="Retrotranslate", docs_url=None, redoc_url=None, lifespan=lifespan
    )

    @app.post("/shutdown")
    async def _shutdown() -> dict[str, bool]:
        asyncio.create_task(session.request_shutdown())
        return {"ok": True}

    @app.websocket(WS_PATH)
    async def _ws(ws: WebSocket) -> None:
        await ws.accept()
        session.clients.add(ws)
        await session.send_status()
        rect, _ = session.tracker.poll()
        if rect is not None:
            await ws.send_json(
                {
                    "type": "window_rect",
                    "x": rect.x,
                    "y": rect.y,
                    "w": rect.w,
                    "h": rect.h,
                }
            )
        try:
            while True:
                msg = await ws.receive_json()
                await session.handle_command(msg)
        except Exception as exc:  # noqa: BLE001 - client went away
            logger.debug("ws closed: %s", exc)
        finally:
            session.clients.discard(ws)

    return app


def _signal_exit() -> None:
    """Trigger graceful uvicorn shutdown (falls back on Windows if needed)."""
    try:
        os.kill(os.getpid(), signal.SIGINT)
    except OSError:
        os._exit(0)


def build_session() -> Session:
    cfg = LLMConfig.from_env()
    cache_dir = Path("profiles")
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache = TranslationCache(cache_dir / "translations.db")
    client = make_client(cfg)
    translator = Translator(client, cfg, cache=cache)
    return Session(
        bridge=BizHawkBridge(),
        translator=translator,
        tracker=WindowTracker(),
        llm_client=client,
        llm_cfg=cfg,
        on_shutdown=_signal_exit,
    )


app = create_app(build_session())