"""Offline tests for the WebSocket hub + window tracker (Task 1.5).

The bridge, translator, and window tracker are faked, so the full
capture -> stability -> translate -> broadcast pipeline runs without
BizHawk, an LLM server, or a GUI.
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.audio import AudioCaptureError, SubtitleLine  # noqa: E402
from app.llm import DialogueTranslation  # noqa: E402
from app.main import Session, create_app  # noqa: E402
from app.window_tracker import Rect, WindowTracker  # noqa: E402

PNG = Path(__file__).resolve().parent / "_hub_frame.png"


class FakeBridge:
    def __init__(self) -> None:
        self.connected = True
        self._handlers: list[Any] = []

    async def start(self) -> None:
        self.connected = True

    async def stop(self) -> None:
        self.connected = False

    def add_event_handler(self, fn: Any) -> None:
        self._handlers.append(fn)

    async def request(self, cmd: str, timeout: float = 5.0, **kw: Any) -> Any:
        assert cmd == "capture_frame"
        return {"id": 1, "ok": True, "data": {"path": str(PNG), "frame": 1}}

    async def fire(self, msg: dict[str, Any]) -> None:
        for h in self._handlers:
            await h(msg)


class FakeTranslator:
    def __init__(self) -> None:
        self._cache = None
        self._history: list[str] = []

    async def process(
        self,
        image: Any,
        *,
        rom_hash: str,
        glossary: Any = None,
        custom_prompt: str | None = None,
    ) -> DialogueTranslation:
        return DialogueTranslation(
            source_text="勇者よ", speaker="King", translation="Hero!", cached=False
        )

    async def translate(
        self,
        text: str,
        *,
        context: Any = None,
        glossary: Any = None,
        custom_prompt: str | None = None,
    ) -> tuple[str, str | None]:
        return (f"EN:{text}", None)


class FakeTracker:
    def __init__(self) -> None:
        self.calls = 0

    def poll(self):
        self.calls += 1
        rect = Rect(10, 20, 256, 224)
        return rect, self.calls == 1


class FakeWS:
    def __init__(self) -> None:
        self.msgs: list[dict[str, Any]] = []

    async def send_json(self, msg: dict[str, Any]) -> None:
        self.msgs.append(msg)

    async def close(self) -> None:
        pass


class FakeCapture:
    """Idle STT capture: starts/stops cleanly, yields no chunks."""

    def __init__(self) -> None:
        self.started = False
        self.stopped = False

    def start(self) -> None:
        self.started = True

    def stop(self) -> None:
        self.stopped = True

    async def chunks(self):
        while True:
            await asyncio.sleep(0.05)
            yield np.zeros(1600, np.float32)


class FakeSttPipeline:
    """Yields scripted subtitle lines, then stays idle like the real one."""

    def __init__(self, lines: list[SubtitleLine]) -> None:
        self.lines = lines

    async def run(self, chunks: Any):
        for line in self.lines:
            yield line
        async for _chunk in chunks:
            pass


class FailingCapture(FakeCapture):
    def start(self) -> None:
        raise AudioCaptureError("EmuHawk.exe is not running")


def make_session(stt: tuple[Any, Any] | None = None) -> Session:
    Image.new("RGB", (256, 224), (1, 2, 3)).save(PNG)
    if stt is None:
        stt = (FakeCapture(), FakeSttPipeline([]))
    return Session(
        bridge=FakeBridge(),
        translator=FakeTranslator(),
        tracker=FakeTracker(),
        stt_factory=lambda: stt,
    )


def test_pipeline_capture_stability_translate_broadcast():
    async def run():
        sess = make_session()
        await sess.start()
        ws = FakeWS()
        sess.clients.add(ws)

        await sess._on_bridge_event(
            {"event": "rom_loaded", "name": "Test (J)", "hash": "H1",
             "width": 256, "height": 224}
        )
        await sess.handle_command(
            {"type": "set_roi", "x": 0.0, "y": 0.6, "w": 1.0, "h": 0.3}
        )

        for _ in range(60):
            await asyncio.sleep(0.05)
            if any(m["type"] == "translation" for m in ws.msgs):
                break

        tr = [m for m in ws.msgs if m["type"] == "translation"]
        assert tr, f"no translation broadcast: {ws.msgs}"
        assert tr[0]["translated"] == "Hero!"
        assert tr[0]["original"] == "勇者よ"
        assert tr[0]["source"] == "vision"
        assert tr[0]["latency_ms"] >= 0
        assert any(m["type"] == "window_rect" for m in ws.msgs)
        assert any(
            m["type"] == "status" and m["rom_name"] == "Test (J)" for m in ws.msgs
        )
        await sess.stop()
    asyncio.run(run())


def test_glossary_and_stt_commands():
    async def run():
        sess = make_session()
        await sess.start()
        ws = FakeWS()
        sess.clients.add(ws)
        await sess.handle_command(
            {"type": "update_glossary", "term": "クロノ", "translation": "Crono"}
        )
        assert sess.glossary == {"クロノ": "Crono"}
        await sess.handle_command({"type": "toggle_stt", "enabled": True})
        assert sess.stt_enabled
        assert any(
            m["type"] == "status" and m["stt_enabled"] for m in ws.msgs
        )
        # No ROM loaded yet: the auto-hook agent must report that cleanly.
        await sess.handle_command({"type": "start_auto_hook"})
        assert any(
            m["type"] == "auto_hook" and m["stage"] == "error" for m in ws.msgs
        )
        await sess.stop()
    asyncio.run(run())


def test_pixel_roi_validated_against_frame():
    async def run():
        sess = make_session()
        await sess.start()
        await sess._on_bridge_event(
            {"event": "rom_loaded", "name": "X", "hash": "H", "width": 256,
             "height": 224}
        )
        await sess.handle_command(
            {"type": "set_roi", "x": 250, "y": 220, "w": 30, "h": 40}
        )  # exceeds 256x224 -> logged, gate unchanged
        assert sess.gate is None
        await sess.handle_command(
            {"type": "set_roi", "x": 16, "y": 152, "w": 224, "h": 56}
        )
        assert sess.gate is not None
        await sess.stop()
    asyncio.run(run())


def test_stt_toggle_routes_transcripts_to_subtitle_events():
    async def run():
        cap = FakeCapture()
        pipe = FakeSttPipeline([SubtitleLine("待て、逃がすな！", 0.0, 1.5)])
        sess = make_session(stt=(cap, pipe))
        await sess.start()
        ws = FakeWS()
        sess.clients.add(ws)

        await sess.handle_command({"type": "toggle_stt", "enabled": True})
        assert sess.stt_enabled
        for _ in range(60):
            await asyncio.sleep(0.05)
            if cap.started:
                break
        assert cap.started
        for _ in range(60):
            await asyncio.sleep(0.05)
            if any(m["type"] == "subtitle" for m in ws.msgs):
                break

        subs = [m for m in ws.msgs if m["type"] == "subtitle"]
        assert subs, f"no subtitle broadcast: {ws.msgs}"
        assert subs[0]["original"] == "待て、逃がすな！"
        assert subs[0]["translated"] == "EN:待て、逃がすな！"
        assert subs[0]["ttl_ms"] == 4500
        assert any(
            m["type"] == "status" and m["stt_enabled"] for m in ws.msgs
        )

        await sess.handle_command({"type": "toggle_stt", "enabled": False})
        assert not sess.stt_enabled
        assert cap.stopped
        assert sess._stt_task is None
        await sess.stop()
    asyncio.run(run())


def test_stt_capture_failure_disables_stt():
    async def run():
        sess = make_session(stt=(FailingCapture(), FakeSttPipeline([])))
        await sess.start()
        ws = FakeWS()
        sess.clients.add(ws)
        await sess.handle_command({"type": "toggle_stt", "enabled": True})
        for _ in range(60):
            await asyncio.sleep(0.05)
            if not sess.stt_enabled:
                break
        assert not sess.stt_enabled
        assert any(
            m["type"] == "status" and m["stt_enabled"] is False for m in ws.msgs
        )
        await sess.stop()
    asyncio.run(run())


def test_subtitle_dedup_and_cache_hit():
    async def run():
        cap = FakeCapture()
        line = SubtitleLine("待て、逃がすな！", 0.0, 1.5)
        pipe = FakeSttPipeline([line, line])  # duplicate must be dropped
        sess = make_session(stt=(cap, pipe))

        class FakeCache:
            def __init__(self) -> None:
                self.hits = 0

            def get(self, rom_hash: str, text: str):
                self.hits += 1
                return ("Wait, don't let him escape!", None)

            def put(self, *a: Any) -> None:
                pass

        sess.translator._cache = FakeCache()  # type: ignore[attr-defined]
        await sess.start()
        ws = FakeWS()
        sess.clients.add(ws)
        await sess.handle_command({"type": "toggle_stt", "enabled": True})
        for _ in range(60):
            await asyncio.sleep(0.05)
            if any(m["type"] == "subtitle" for m in ws.msgs):
                break
        await asyncio.sleep(0.3)

        subs = [m for m in ws.msgs if m["type"] == "subtitle"]
        assert len(subs) == 1  # deduped
        assert subs[0]["translated"] == "Wait, don't let him escape!"
        await sess.stop()
    asyncio.run(run())


def test_window_tracker_change_detection():
    rects = [None, Rect(0, 0, 10, 10), Rect(0, 0, 10, 10), Rect(1, 1, 10, 10)]
    it = iter(rects)
    t = WindowTracker(finder=lambda: next(it))
    assert t.poll() == (None, False)  # no window yet: not a change
    assert t.poll() == (Rect(0, 0, 10, 10), True)
    assert t.poll() == (Rect(0, 0, 10, 10), False)
    assert t.poll() == (Rect(1, 1, 10, 10), True)


def test_ws_endpoint_initial_status():
    from fastapi.testclient import TestClient

    sess = make_session()
    app = create_app(sess)
    with TestClient(app) as client:
        with client.websocket_connect("/ws") as ws:
            msg = ws.receive_json()
            assert msg["type"] == "status"
            assert msg["bridge_connected"] is True


def test_shutdown_command_stops_session_and_notifies_overlay():
    async def run():
        fired = False

        def on_exit() -> None:
            nonlocal fired
            fired = True

        sess = make_session()
        sess.on_shutdown = on_exit
        await sess.start()
        ws = FakeWS()
        sess.clients.add(ws)

        await sess.handle_command({"type": "shutdown"})
        assert fired is True
        assert any(m.get("type") == "shutdown" for m in ws.msgs)
        assert not sess._running

    asyncio.run(run())


def test_cancel_llm_aborts_inflight_call():
    async def run():
        sess = make_session()
        ws = FakeWS()
        sess.clients.add(ws)
        started = asyncio.Event()
        cancelled = False

        async def hang():
            nonlocal cancelled
            started.set()
            try:
                await asyncio.sleep(60)
            except asyncio.CancelledError:
                cancelled = True
                raise

        runner = asyncio.create_task(sess._run_llm(hang()))
        await started.wait()
        assert sess._is_llm_busy() is True

        await sess.handle_command({"type": "cancel_llm"})
        ok, res = await runner
        assert ok is False and res is None
        assert cancelled is True
        assert sess._is_llm_busy() is False
        assert any(m.get("type") == "ack" and m.get("cmd") == "cancel_llm" for m in ws.msgs)
        assert any(m.get("type") == "status" and m.get("llm_busy") is True for m in ws.msgs)
        assert ws.msgs[-1]["type"] == "status" and ws.msgs[-1]["llm_busy"] is False

    asyncio.run(run())


def test_memory_hook_buffers_mid_sentence_lines():
    import base64
    from app.memory import MemoryHook

    async def run():
        sess = make_session()
        sess.mem_buffer_ms = 200
        sess.mode = "memory_hook"
        sess.active_hook = MemoryHook(
            domain="MainRAM", addr=0x100, length=64, encoding="shift_jis"
        )
        ws = FakeWS()
        sess.clients.add(ws)

        def b64(s: str) -> str:
            return base64.b64encode(s.encode("cp932")).decode("ascii")

        await sess._handle_memory_changed({"bytes_b64": b64("逆に言えば、もは")})
        await sess._handle_memory_changed({"bytes_b64": b64("や一生の生活")})
        assert not [m for m in ws.msgs if m.get("type") == "translation"]

        await sess._handle_memory_changed({"bytes_b64": b64("を余儀なくされる。")})
        trs = [m for m in ws.msgs if m.get("type") == "translation"]
        assert len(trs) == 1
        assert trs[0]["original"] == "逆に言えば、もはや一生の生活を余儀なくされる。"

    asyncio.run(run())


def test_load_rom_profile_falls_back_to_rom_name(tmp_path: Path, monkeypatch):
    import json

    profiles = tmp_path / "profiles"
    profiles.mkdir()
    saved = {
        "rom_name": "Pro Student G (uncensored)",
        "rom_hash": "OLDHASH123",
        "glossary": {"ルパン": "Lupin"},
        "ocr_filter": "white",
    }
    (profiles / "OLDHASH123.json").write_text(json.dumps(saved), encoding="utf-8")
    monkeypatch.chdir(tmp_path)

    async def run():
        sess = make_session()
        sess.rom_name = "Pro Student G (uncensored)"
        sess.rom_hash = "NEWHASH456"
        await sess._load_rom_profile()
        assert sess.rom_hash == "OLDHASH123"
        assert sess.glossary == {"ルパン": "Lupin"}
        assert sess.ocr_filter == "white"

    asyncio.run(run())