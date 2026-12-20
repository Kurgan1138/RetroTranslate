"""Offline tests for the Qwen4 Auto-Hook Agent (Task 2.3).

The AsyncOpenAI client and the BizHawk bridge are replaced by fakes, so the
guided 3-step capture, the tool-calling loop, and profile persistence all run
without a live server or emulator.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.llm import LLMConfig
from app.memory.agent import extract_probes
from app.memory import (
    AgentError,
    AutoHookAgent,
    MemoryHook,
    ProfileStore,
)

ROM = "A1B2C3D4"
CFG = LLMConfig(vision_model="qwen4-vl-test", text_model="qwen4-test")
DOMAINS = {"WRAM": 65536, "VRAM": 32768}


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------


class FakeBridge:
    """Records requests; serves canned get_rom_info/capture/snapshot/watches."""

    def __init__(self, tmp: Path, snaps: list[bytes]) -> None:
        self.requests: list[tuple[str, dict[str, Any]]] = []
        self._snaps = snaps
        self._snap_i = 0
        frame = tmp / "frame.png"
        Image.new("RGB", (256, 224), (0, 0, 0)).save(frame)
        self._frame = str(frame)
        self._snap_dir = tmp / "snaps"
        self._snap_dir.mkdir(exist_ok=True)

    async def request(self, cmd: str, timeout: float = 5.0, **kw: Any) -> dict:
        self.requests.append((cmd, kw))
        if cmd == "get_rom_info":
            return {"id": 1, "ok": True, "data": {
                "name": "Test ROM", "hash": ROM, "system": "NES",
                "width": 256, "height": 224, "domains": DOMAINS}}
        if cmd == "capture_frame":
            return {"id": 2, "ok": True, "data": {
                "frame": 0, "path": self._frame, "width": 256, "height": 224}}
        if cmd == "snapshot_domain":
            blob = self._snaps[self._snap_i]
            self._snap_i += 1
            p = self._snap_dir / f"snap{self._snap_i}.bin"
            p.write_bytes(blob)
            return {"id": 3, "ok": True, "data": {
                "domain": kw["domain"], "size": len(blob), "path": str(p)}}
        if cmd == "set_watches":
            return {"id": 4, "ok": True, "data": {"watches": 1}}
        return {"id": 9, "ok": False, "error": f"fake: unknown cmd {cmd}"}


def _msg(content: str | None, tool_calls: list | None) -> SimpleNamespace:
    return SimpleNamespace(content=content, tool_calls=tool_calls)


def _tc(name: str, args: dict, tcid: str = "tc1") -> SimpleNamespace:
    return SimpleNamespace(
        id=tcid,
        function=SimpleNamespace(name=name, arguments=json.dumps(args)),
    )


class FakeAgentClient:
    """OCR calls (no tools) pop transcription texts; tool calls pop messages."""

    def __init__(self, ocr_texts: list[str], agent_messages: list) -> None:
        self.calls: list[dict[str, Any]] = []
        self._ocr = list(ocr_texts)
        self._msgs = list(agent_messages)
        outer = self

        class _C:
            async def create(self, **kw: Any) -> Any:
                outer.calls.append(kw)
                if kw.get("tools"):
                    m = outer._msgs.pop(0)
                else:
                    m = _msg(json.dumps({"source_text": outer._ocr.pop(0)}), None)
                return SimpleNamespace(choices=[SimpleNamespace(message=m)])

        self.chat = SimpleNamespace(completions=_C())


def make_agent(tmp: Path, snaps: list[bytes], ocr: list[str], msgs: list) -> tuple:
    bridge = FakeBridge(tmp, snaps)
    client = FakeAgentClient(ocr, msgs)
    agent = AutoHookAgent(bridge, client, CFG, tmp / "profiles")
    return agent, bridge, client


# ---------------------------------------------------------------------------
# ProfileStore / MemoryHook
# ---------------------------------------------------------------------------


def test_profile_store_roundtrip(tmp_path):
    store = ProfileStore(tmp_path / "profiles")
    store.save(ROM, {"rom_name": "X", "rom_hash": ROM, "glossary": {"勇者": "Hero"}})
    prof = store.load(ROM)
    assert prof["rom_name"] == "X"
    assert prof["glossary"] == {"勇者": "Hero"}
    assert store.load("OTHER")["memory_hook"] is None


def test_profile_set_hook_preserves_existing(tmp_path):
    store = ProfileStore(tmp_path / "profiles")
    store.save(ROM, {"rom_name": "X", "rom_hash": ROM,
                     "vision_roi": {"x": 1, "y": 2, "w": 3, "h": 4},
                     "glossary": {"A": "B"}})
    hook = MemoryHook(domain="WRAM", addr=100, length=64, encoding="ascii")
    prof = store.set_hook(ROM, hook)
    assert prof["memory_hook"]["domain"] == "WRAM"
    assert prof["vision_roi"] == {"x": 1, "y": 2, "w": 3, "h": 4}
    assert prof["glossary"] == {"A": "B"}
    assert store.load(ROM)["memory_hook"]["enabled"] is True


def test_memory_hook_profile_roundtrip():
    hook = MemoryHook(
        domain="WRAM", addr=49152, length=256, encoding="custom_tbl",
        end_bytes=(0,), control_bytes={1: "\n"}, tbl_path="profiles/x.tbl",
    )
    d = hook.to_profile()
    assert d["end_bytes"] == [0]
    assert d["control_bytes"] == {"1": "\n"}
    back = MemoryHook.from_profile(d)
    assert back == hook


# ---------------------------------------------------------------------------
# Tools (direct, no LLM)
# ---------------------------------------------------------------------------


def _wram_snaps() -> list[bytes]:
    base = bytearray(65536)
    s1 = bytearray(base)
    s2 = bytearray(base)
    s3 = bytearray(base)
    s1[1000:1010] = b"AAAAAAAAAA"
    s2[1000:1012] = b"BBBBBBBBBBBB"
    s3[1000:1014] = b"CCCCCCCCCCCCCC"
    return [bytes(s) for s in (s1, s2, s3)]


def test_tool_diff_changed_regions(tmp_path):
    agent, _, _ = make_agent(tmp_path, _wram_snaps(), [], [])
    agent._snaps["WRAM"] = _wram_snaps()
    # Region is 14 bytes; only the 14-char text matches within tolerance.
    agent._texts = ["A" * 10, "B" * 12, "C" * 14]
    out = agent.tool_diff_changed_regions("WRAM", tolerance=4)
    assert out["regions"] == [{"addr": 1000, "length": 14}]
    assert out["matched"] == [{"addr": 1000, "length": 14}]


def test_tool_diff_no_snapshots(tmp_path):
    agent, _, _ = make_agent(tmp_path, [], [], [])
    assert "error" in agent.tool_diff_changed_regions("WRAM")


def test_tool_search_encoding(tmp_path):
    snap = bytearray(65536)
    needle = "勇者よ".encode("shift_jis")
    snap[500:500 + len(needle)] = needle
    agent, _, _ = make_agent(tmp_path, [bytes(snap)], [], [])
    agent._snaps["WRAM"] = [bytes(snap)]
    out = agent.tool_search_encoding("勇者よ")
    assert out["hits"] == [{"domain": "WRAM", "step": 0,
                            "encoding": "shift_jis", "offset": 500}]


def test_tool_inspect_bytes(tmp_path):
    snap = bytearray(65536)
    snap[200:204] = bytes([0xDE, 0xAD, 0xBE, 0xEF])
    agent, _, _ = make_agent(tmp_path, [bytes(snap)], [], [])
    agent._snaps["WRAM"] = [bytes(snap)]
    out = agent.tool_inspect_bytes("WRAM", 200, 4)
    assert "DE AD BE EF" in out["dump"][0]
    assert "error" in agent.tool_inspect_bytes("WRAM", 65534, 10)
    assert "error" in agent.tool_inspect_bytes("GHOST", 0, 4)


def test_tool_propose_tbl(tmp_path):
    snap = bytearray(65536)
    snap[300:303] = bytes([0xC0, 0xC1, 0xC2])
    agent, _, _ = make_agent(tmp_path, [bytes(snap)], ["あいう"], [])
    agent._snaps["WRAM"] = [bytes(snap)]
    agent._texts = ["あいう"]
    good = agent.tool_propose_tbl([[0xC0, "あ"], [0xC1, "い"], [0xC2, "う"]])
    assert good["average"] == 1.0
    bad = agent.tool_propose_tbl([[0xC0, "x"], [0xC1, "y"], [0xC2, "z"]])
    assert bad["average"] == 0.0
    assert "error" in agent.tool_propose_tbl([[0xC0]])


# ---------------------------------------------------------------------------
# register_hook
# ---------------------------------------------------------------------------


async def _register(agent, bridge, **over):
    args = dict(domain="WRAM", addr=1000, length=64, encoding="ascii")
    args.update(over)
    return await agent.tool_register_hook(rom_hash=ROM, rom_name="Test ROM", **args)


def test_register_hook_ascii(tmp_path):
    import asyncio

    agent, bridge, _ = make_agent(tmp_path, _wram_snaps(), [], [])
    agent._domains = dict(DOMAINS)
    out = asyncio.run(_register(agent, bridge))
    assert out["registered"] is True
    prof = json.loads((tmp_path / "profiles" / f"{ROM}.json").read_text("utf-8"))
    hook = prof["memory_hook"]
    assert hook["domain"] == "WRAM" and hook["addr"] == 1000
    assert hook["encoding"] == "ascii" and hook["tbl_path"] is None
    assert prof["rom_name"] == "Test ROM"
    watches = [kw for cmd, kw in bridge.requests if cmd == "set_watches"]
    assert watches and watches[0]["watches"][0]["addr"] == 1000


def test_register_hook_custom_tbl(tmp_path):
    import asyncio

    agent, bridge, _ = make_agent(tmp_path, _wram_snaps(), [], [])
    agent._domains = dict(DOMAINS)
    out = asyncio.run(_register(
        agent, bridge, encoding="custom_tbl",
        tbl=[[0xC0, "あ"], [0xC1, "い"]], end_bytes=[0],
        control_bytes={"1": "\n"},
    ))
    assert out["registered"] is True
    hook = out["hook"]
    assert hook["tbl_path"].endswith(f"{ROM}.tbl")
    assert Path(hook["tbl_path"]).read_text("utf-8") == "C0=あ\nC1=い\n"
    assert hook["end_bytes"] == [0]
    assert hook["control_bytes"] == {"1": "\n"}


def test_register_hook_validation(tmp_path):
    import asyncio

    agent, bridge, _ = make_agent(tmp_path, _wram_snaps(), [], [])
    agent._domains = dict(DOMAINS)
    assert "error" in asyncio.run(_register(agent, bridge, encoding="euc-jp"))
    assert "error" in asyncio.run(_register(agent, bridge, addr=65530, length=100))
    assert "error" in asyncio.run(_register(agent, bridge, domain="GHOST"))
    assert "error" in asyncio.run(
        _register(agent, bridge, encoding="custom_tbl")
    )


# ---------------------------------------------------------------------------
# Full run()
# ---------------------------------------------------------------------------


def test_run_registers_hook(tmp_path):
    import asyncio

    snaps = _wram_snaps()
    msgs = [
        _msg(None, [_tc("diff_changed_regions", {"domain": "WRAM"})]),
        _msg(None, [_tc("register_hook", {
            "domain": "WRAM", "addr": 1000, "length": 64, "encoding": "ascii",
        })]),
    ]
    # FakeBridge serves snapshots in list order; the agent snapshots WRAM and
    # VRAM per step, so interleave them: W1,V1,W2,V2,W3,V3.
    vram = b"\x00" * 32768
    interleaved = [b for pair in zip(snaps, [vram] * 3) for b in pair]
    agent, bridge, client = make_agent(
        tmp_path, interleaved, ["T1", "T2", "T3"], msgs
    )
    hook = asyncio.run(agent.run(rom_hash=ROM, rom_name="Test ROM"))
    assert hook is not None
    assert (hook.domain, hook.addr, hook.length) == ("WRAM", 1000, 64)
    # 3 OCR calls + 2 agent turns
    assert len(client.calls) == 5
    prof = json.loads((tmp_path / "profiles" / f"{ROM}.json").read_text("utf-8"))
    assert prof["memory_hook"]["addr"] == 1000


def test_run_without_register_hook(tmp_path):
    import asyncio

    msgs = [
        _msg(None, [_tc("search_encoding", {"text": "T1"})]),
        _msg("I couldn't find the buffer.", None),
    ]
    vram = b"\x00" * 32768
    interleaved = [b for pair in zip(_wram_snaps(), [vram] * 3) for b in pair]
    agent, _, client = make_agent(tmp_path, interleaved, ["T1", "T2", "T3"], msgs)
    assert asyncio.run(agent.run(rom_hash=ROM)) is None


def test_run_empty_transcription_aborts(tmp_path):
    import asyncio

    agent, _, _ = make_agent(tmp_path, _wram_snaps(), ["", "T2", "T3"], [])
    with pytest.raises(AgentError, match="no dialogue text"):
        asyncio.run(agent.run(rom_hash=ROM))


def test_run_requires_rom(tmp_path):
    import asyncio

    agent, _, _ = make_agent(tmp_path, [], [], [])
    with pytest.raises(AgentError, match="no ROM loaded"):
        asyncio.run(agent.run(rom_hash=""))


def test_extract_probes_and_prescan(tmp_path):
    probes = extract_probes("―：ドク、ここで待ってたんだ\n")
    assert "ここで待ってたんだ" in probes
    assert "ドク" in probes

    def put(buf: bytes, off: int, data: bytes) -> bytes:
        return buf[:off] + data + buf[off + len(data) :]

    snaps = [
        put(b"\x00" * 1024, 200, "待ってたんだ".encode("euc_jp")),
        put(b"\x00" * 1024, 200, "近所の目".encode("euc_jp")),
        put(b"\x00" * 1024, 200, "研究".encode("euc_jp")),
    ]
    agent, _, _ = make_agent(
        tmp_path,
        snaps,
        ["―：ドク、ここで待ってたんだ", "うむ、近所の目もあるし", "今度の研究"],
        [],
    )
    agent._snaps = {"Main Memory": snaps}
    agent._texts = ["―：ドク、ここで待ってたんだ", "うむ、近所の目もあるし", "今度の研究"]
    hits = agent.prescan()
    assert any(h["encoding"] == "euc_jp" and h["offset"] == 200 for h in hits)