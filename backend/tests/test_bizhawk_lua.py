"""Unit tests for bridge/bizhawk_bridge.lua (Task 2.1).

The Lua bridge is executed inside an embedded Lua runtime (``lupa``) with a
mocked BizHawk API (memory/emu/client/gameinfo/comm), so the memory commands
(``read_memory``, ``snapshot_domain``, ``set_watches``) and the ``memory_changed``
event can be verified without a live EmuHawk instance.

Requires: ``pip install lupa`` (skipped automatically when missing).
"""

from __future__ import annotations

import base64
import json
from pathlib import Path

import pytest

lupa = pytest.importorskip("lupa")
from lupa import LuaRuntime  # noqa: E402

BRIDGE_LUA = Path(__file__).resolve().parents[2] / "bridge" / "bizhawk_bridge.lua"
SRC = BRIDGE_LUA.read_text(encoding="utf-8")

WRAM_SIZE = 65536
VRAM_SIZE = 32768


def _run_bridge(
    ram: bytes = b"",
    max_frames: int = 40,
    on_frame=None,
    inbox: list[str] | None = None,
    rom_hash: list[str] | None = None,
):
    """Execute the bridge script in an embedded Lua with mocked BizHawk APIs.

    Returns ``(lua, outbox, stores)`` where ``outbox`` holds every payload the
    bridge sent over the comm.socketServer* transport (JSON strings) and
    ``stores`` maps domain names to their mutable backing bytearrays.
    """
    lua = LuaRuntime(unpack_returned_tuples=True)
    g = lua.globals()

    stores = {"WRAM": bytearray(WRAM_SIZE), "VRAM": bytearray(VRAM_SIZE)}
    stores["WRAM"][: len(ram)] = ram
    cur = ["WRAM"]
    frame = [0]
    hash_state = rom_hash or ["TESTHASH"]
    outbox: list[str] = []
    pending_in = list(inbox or [])

    # NOTE: when Lua calls a Python callable, lupa hands the result back as a
    # Python proxy (type() ~= "table"), so mocks that must look like BizHawk's
    # real Lua API return genuine Lua tables.
    domain_list = lua.eval('{"WRAM", "VRAM"}')
    mem = lua.eval("({})")
    mem.getmemorydomainlist = lambda: domain_list
    mem.getmemorydomainsize = lambda d: {"WRAM": WRAM_SIZE, "VRAM": VRAM_SIZE}.get(d, 0)
    mem.getmemorydomain = lambda: cur[0]
    mem.usememorydomain = lambda d: cur.__setitem__(0, d)
    mem.readbyte = lambda a: stores[cur[0]][int(a)]
    g.memory = mem

    emu = lua.eval("({})")
    emu.framecount = lambda: frame[0]
    emu.getsystemid = lambda: "NES"

    def frameadvance():
        frame[0] += 1
        if on_frame is not None:
            on_frame(frame[0], stores)
        if frame[0] >= max_frames:
            g.Retrotranslate.stop = True

    emu.frameadvance = frameadvance
    g.emu = emu

    gi = lua.eval("({})")
    gi.getromname = lambda: "Test ROM"
    gi.getromhash = lambda: hash_state[0]
    g.gameinfo = gi

    cl = lua.eval("({})")
    cl.bufferwidth = lambda: 256
    cl.bufferheight = lambda: 224
    cl.screenshot = lambda path: True
    g.client = cl

    comm = lua.eval("({})")
    comm.socketServerSetTimeout = lambda ms: None
    comm.socketServerIsConnected = lambda: True
    comm.socketServerSend = lambda s: (outbox.append(s), len(s))[1]
    comm.socketServerResponse = lambda: pending_in.pop(0) if pending_in else ""
    g.comm = comm

    lua.execute(SRC)
    return lua, outbox, stores


def _events(outbox: list[str], kind: str) -> list[dict]:
    return [p for p in map(json.loads, outbox) if p.get("event") == kind]


def _lua_table(lua: LuaRuntime, value):
    """Convert a Python dict/list into a genuine Lua table.

    lupa converts Python containers to *proxy* tables whose missing keys raise
    KeyError; the bridge (like JSON.decode) expects real Lua tables where a
    missing field is nil.
    """
    if isinstance(value, dict):
        t = lua.eval("({})")
        for k, v in value.items():
            t[str(k)] = _lua_table(lua, v)
        return t
    if isinstance(value, (list, tuple)):
        t = lua.eval("({})")
        for i, v in enumerate(value):
            t[i + 1] = _lua_table(lua, v)
        return t
    return value


# ---------------------------------------------------------------------------
# Direct handler tests (no frame loop needed)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def bridge():
    lua, _, _ = _run_bridge(ram=b"Retrotranslate", max_frames=2)
    rt = lua.globals().Retrotranslate
    return lua, rt._test.handlers


def test_read_memory_returns_base64_slice(bridge):
    lua, handlers = bridge
    ok, data = handlers.read_memory(_lua_table(lua, {"domain": "WRAM", "addr": 4, "length": 6}))
    assert ok is True
    assert data["domain"] == "WRAM"
    assert data["addr"] == 4
    assert data["bytes_b64"] == base64.b64encode(b"otrans").decode()


def test_read_memory_unknown_domain(bridge):
    lua, handlers = bridge
    ok, err = handlers.read_memory(_lua_table(lua, {"domain": "XYZ", "addr": 0, "length": 8}))
    assert ok is False
    assert "Unknown memory domain: XYZ" in err


def test_read_memory_out_of_range(bridge):
    lua, handlers = bridge
    ok, err = handlers.read_memory(_lua_table(lua, {"domain": "WRAM", "addr": 65530, "length": 100}))
    assert ok is False
    assert "exceeds domain" in err


def test_read_memory_invalid_length(bridge):
    lua, handlers = bridge
    ok, err = handlers.read_memory(_lua_table(lua, {"domain": "WRAM", "addr": 0, "length": 0}))
    assert ok is False
    assert "addr must be >= 0" in err


def test_snapshot_domain_writes_full_domain(tmp_path, bridge):
    lua, handlers = bridge
    ok, data = handlers.snapshot_domain(_lua_table(lua, {"domain": "WRAM"}))
    assert ok is True
    assert data["domain"] == "WRAM"
    assert data["size"] == WRAM_SIZE
    path = Path(data["path"])
    assert path.name == "rt_snap_WRAM.bin"
    blob = path.read_bytes()
    assert len(blob) == WRAM_SIZE
    assert blob.startswith(b"Retrotranslate")
    assert blob == blob[:14] + b"\x00" * (WRAM_SIZE - 14)


def test_snapshot_domain_unknown_domain(bridge):
    lua, handlers = bridge
    ok, err = handlers.snapshot_domain(_lua_table(lua, {"domain": "Nope"}))
    assert ok is False
    assert "Unknown memory domain: Nope" in err


def test_set_watches_accepts_valid_config(bridge):
    lua, handlers = bridge
    ok, data = handlers.set_watches(_lua_table(lua, {
        "interval_frames": 6,
        "stabilize_frames": 3,
        "watches": [{"id": "dialogue_buf", "domain": "WRAM", "addr": 100, "length": 128}],
    }))
    assert ok is True
    assert data["interval_frames"] == 6
    assert data["stabilize_frames"] == 3
    assert data["watches"] == 1


def test_set_watches_rejects_bad_input(bridge):
    lua, handlers = bridge
    ok, err = handlers.set_watches(_lua_table(lua, {"interval_frames": 0, "watches": []}))
    assert ok is False and "interval_frames" in err

    ok, err = handlers.set_watches(_lua_table(lua, {
        "interval_frames": 1,
        "watches": [{"domain": "WRAM", "addr": 0, "length": 8}],
    }))
    assert ok is False and "'id'" in err

    ok, err = handlers.set_watches(_lua_table(lua, {
        "interval_frames": 1,
        "watches": [{"id": "w", "domain": "Ghost", "addr": 0, "length": 8}],
    }))
    assert ok is False and "Unknown memory domain" in err

    ok, err = handlers.set_watches(_lua_table(lua, {
        "interval_frames": 1,
        "watches": [{"id": "w", "domain": "WRAM", "addr": 65530, "length": 100}],
    }))
    assert ok is False and "exceeds domain" in err


def test_base64_encode_vectors():
    lua, _, _ = _run_bridge(max_frames=2)
    enc = lua.globals().Retrotranslate._test.base64_encode
    assert enc("") == ""
    assert enc("f") == "Zg=="
    assert enc("fo") == "Zm8="
    assert enc("foo") == "Zm9v"
    assert enc("foobar") == "Zm9vYmFy"


# ---------------------------------------------------------------------------
# End-to-end through the comm.socketServer* frame loop
# ---------------------------------------------------------------------------

_WATCH_REQ = {
    "id": 1,
    "cmd": "set_watches",
    "interval_frames": 1,
    "stabilize_frames": 2,
    "watches": [{"id": "w1", "domain": "WRAM", "addr": 100, "length": 4}],
}


def test_memory_changed_fires_after_stabilization():
    def on_frame(f, stores):
        if f == 5:
            stores["WRAM"][100:104] = b"ABCD"

    _, outbox, _ = _run_bridge(
        max_frames=30, on_frame=on_frame, inbox=[json.dumps(_WATCH_REQ)]
    )
    events = _events(outbox, "memory_changed")
    assert len(events) == 1
    ev = events[0]
    assert ev["watch_id"] == "w1"
    assert ev["frame"] >= 5
    assert base64.b64decode(ev["bytes_b64"]) == b"ABCD"


def test_memory_changed_suppresses_mid_typewriter():
    # Bytes churn at frames 5 and 6, then stay put: the event must fire only
    # once the bytes are stable for stabilize_frames consecutive checks.
    def on_frame(f, stores):
        if f == 5:
            stores["WRAM"][100] = 0x41
        elif f == 6:
            stores["WRAM"][100] = 0x42

    req = dict(_WATCH_REQ, stabilize_frames=3)
    _, outbox, _ = _run_bridge(
        max_frames=30, on_frame=on_frame, inbox=[json.dumps(req)]
    )
    events = _events(outbox, "memory_changed")
    assert len(events) == 1
    assert base64.b64decode(events[0]["bytes_b64"]) == b"B\x00\x00\x00"


def test_memory_changed_not_fired_without_change():
    _, outbox, _ = _run_bridge(
        max_frames=30, inbox=[json.dumps(_WATCH_REQ)]
    )
    assert _events(outbox, "memory_changed") == []


def test_watches_cleared_on_rom_change():
    hash_state = ["HASH_A"]

    def on_frame(f, stores):
        if f == 5:
            hash_state[0] = "HASH_B"
            stores["WRAM"][100] = 0x7E

    _, outbox, _ = _run_bridge(
        max_frames=30,
        on_frame=on_frame,
        inbox=[json.dumps(_WATCH_REQ)],
        rom_hash=hash_state,
    )
    # The watch was registered under HASH_A; the ROM swap must drop it so the
    # stale address never fires under the new ROM.
    assert _events(outbox, "memory_changed") == []
    rom_events = _events(outbox, "rom_loaded")
    assert [e["hash"] for e in rom_events] == ["HASH_A", "HASH_B"]