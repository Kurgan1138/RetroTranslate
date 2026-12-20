"""Offline unit tests for the async BizHawk bridge server/client (Task 1.2).

A :class:`MockBizHawk` simulates ``bizhawk_bridge.lua``'s
``comm.socketServer*`` turn-taking loop: one outbound message per frame
(poll/event/response) followed by one inbound read from Python.
"""

from __future__ import annotations

import asyncio
import socket
import sys
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.bridge_client import (  # noqa: E402
    BizHawkBridge,
    BridgeError,
    BridgeTimeout,
    encode_frame,
    read_frame,
)

ROM_INFO: dict[str, Any] = {
    "name": "Chrono Trigger (Japan)",
    "hash": "A1B2C3D4",
    "system": "SNES",
    "width": 256,
    "height": 224,
    "domains": {"WRAM": 131072, "VRAM": 65536},
}
FRAME: dict[str, Any] = {"frame": 42, "path": "C:/Temp/rt_frame.png",
                         "width": 256, "height": 224}


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


async def _send(writer: asyncio.StreamWriter, obj: dict[str, Any]) -> None:
    writer.write(encode_frame(obj))
    await writer.drain()


async def _poll_until_requests(
    writer: asyncio.StreamWriter, reader: asyncio.StreamReader, n: int = 1
) -> list[dict[str, Any]]:
    """Poll like BizHawk until *n* requests (messages with an ``id``) arrive.

    Idle polls legitimately receive ``{"cmd": "noop"}`` while the test has
    not yet queued its request, so the mock must keep polling.
    """
    reqs: list[dict[str, Any]] = []
    while len(reqs) < n:
        await _send(writer, {"event": "poll"})
        reply = await read_frame(reader)
        assert reply is not None, "bridge closed connection"
        if "id" in reply:
            reqs.append(reply)
    return reqs


# ---------------------------------------------------------------------------
# Framing
# ---------------------------------------------------------------------------

def test_frame_roundtrip_with_unicode():
    async def run():
        obj = {"id": 7, "ok": True, "data": {"text": "やあ — 100%"}}
        raw = encode_frame(obj)
        header, payload = raw.split(b" ", 1)
        assert int(header) == len(payload)  # byte length counts UTF-8 bytes
        reader = asyncio.StreamReader()
        reader.feed_data(raw)
        reader.feed_eof()
        assert await read_frame(reader) == obj
    asyncio.run(run())


def test_frame_fragmented_across_reads():
    """A frame split across TCP receives decodes intact."""
    async def run():
        obj = {"id": 1, "ok": True, "data": {"x": "あ"}}
        raw = encode_frame(obj)
        reader = asyncio.StreamReader()
        for i in range(0, len(raw), 3):
            reader.feed_data(raw[i:i + 3])
            await asyncio.sleep(0)
        reader.feed_eof()
        assert await read_frame(reader) == obj
    asyncio.run(run())


def test_read_frame_eof_returns_none():
    async def run():
        reader = asyncio.StreamReader()
        reader.feed_eof()
        assert await read_frame(reader) is None
    asyncio.run(run())


def test_read_frame_malformed_header():
    async def run():
        reader = asyncio.StreamReader()
        reader.feed_data(b"not-a-length xyz")
        reader.feed_eof()
        with pytest.raises(BridgeError):
            await read_frame(reader)
    asyncio.run(run())


# ---------------------------------------------------------------------------
# Turn-taking, correlation, events
# ---------------------------------------------------------------------------

def test_request_response_noop_and_events():
    async def run():
        port = _free_port()
        bridge = BizHawkBridge(port=port)
        await bridge.start()
        events: list[dict[str, Any]] = []
        bridge.add_event_handler(events.append)

        async def mock():
            reader, writer = await asyncio.open_connection("127.0.0.1", port)
            await _send(writer, {"event": "rom_loaded", **ROM_INFO})
            reply = await read_frame(reader)
            assert reply == {"cmd": "noop"}, "idle bridge must reply noop"
            [req] = await _poll_until_requests(writer, reader, n=1)
            assert req["cmd"] == "get_rom_info"
            await _send(writer, {"id": req["id"], "ok": True, "data": ROM_INFO})
            await _send(writer, {"event": "poll"})
            reply = await read_frame(reader)
            assert reply == {"cmd": "noop"}
            writer.close()

        mock_task = asyncio.create_task(mock())
        await asyncio.sleep(0.05)
        resp = await bridge.request("get_rom_info", timeout=2.0)
        assert resp == {"id": 1, "ok": True, "data": ROM_INFO}
        await asyncio.wait_for(mock_task, timeout=2)
        assert events and events[0]["event"] == "rom_loaded"
        assert bridge.connected
        await bridge.stop()
        assert not bridge.connected
    asyncio.run(run())


def test_out_of_order_response_correlation():
    """Two concurrent requests resolve correctly even if answers swap."""
    async def run():
        port = _free_port()
        bridge = BizHawkBridge(port=port)
        await bridge.start()

        async def mock():
            reader, writer = await asyncio.open_connection("127.0.0.1", port)
            r1, r2 = await _poll_until_requests(writer, reader, n=2)
            assert r1["id"] != r2["id"]
            # Answer out of order: r2 first.
            await _send(writer, {"id": r2["id"], "ok": True, "data": FRAME})
            await _send(writer, {"id": r1["id"], "ok": True, "data": ROM_INFO})
            writer.close()

        mock_task = asyncio.create_task(mock())
        await asyncio.sleep(0.05)
        t1 = asyncio.create_task(bridge.request("get_rom_info", timeout=2.0))
        t2 = asyncio.create_task(bridge.request("capture_frame", timeout=2.0))
        res1, res2 = await asyncio.gather(t1, t2)
        assert res1["data"] == ROM_INFO
        assert res2["data"] == FRAME
        await asyncio.wait_for(mock_task, timeout=2)
        await bridge.stop()
    asyncio.run(run())


def test_request_timeout():
    async def run():
        bridge = BizHawkBridge(port=_free_port())
        await bridge.start()
        with pytest.raises(BridgeTimeout):
            await bridge.request("get_rom_info", timeout=0.2)
        await bridge.stop()
    asyncio.run(run())


# ---------------------------------------------------------------------------
# Reconnection
# ---------------------------------------------------------------------------

def test_reconnect_resent_inflight_request():
    """A request in flight when BizHawk drops is re-sent after reconnect."""
    async def run():
        port = _free_port()
        bridge = BizHawkBridge(port=port)
        await bridge.start()
        received: list[dict[str, Any]] = []

        async def mock():
            reader, writer = await asyncio.open_connection("127.0.0.1", port)
            [r] = await _poll_until_requests(writer, reader, n=1)
            received.append(r)
            writer.close()  # BizHawk restarts before answering
            await asyncio.sleep(0.1)
            reader, writer = await asyncio.open_connection("127.0.0.1", port)
            [r] = await _poll_until_requests(writer, reader, n=1)
            received.append(r)
            await _send(writer, {"id": r["id"], "ok": True, "data": ROM_INFO})
            writer.close()

        mock_task = asyncio.create_task(mock())
        await asyncio.sleep(0.05)
        resp = await bridge.request("get_rom_info", timeout=3.0)
        assert resp["ok"] is True
        assert len(received) == 2
        assert received[0]["id"] == received[1]["id"], "same request re-sent"
        await asyncio.wait_for(mock_task, timeout=3)
        await bridge.stop()
    asyncio.run(run())


def test_stop_fails_pending_requests():
    async def run():
        bridge = BizHawkBridge(port=_free_port())
        await bridge.start()
        task = asyncio.create_task(bridge.request("get_rom_info", timeout=5.0))
        await asyncio.sleep(0.05)
        await bridge.stop()
        with pytest.raises(BridgeError):
            await task
    asyncio.run(run())


def test_stop_while_connected():
    """stop() must not hang when BizHawk is still polling (regression)."""
    async def run():
        port = _free_port()
        bridge = BizHawkBridge(port=port)
        await bridge.start()

        async def mock():
            reader, writer = await asyncio.open_connection("127.0.0.1", port)
            while True:  # poll forever until the bridge closes us
                await _send(writer, {"event": "poll"})
                if await read_frame(reader) is None:
                    break
            writer.close()

        mock_task = asyncio.create_task(mock())
        await asyncio.sleep(0.05)
        assert bridge.connected
        await asyncio.wait_for(bridge.stop(), timeout=2.0)
        assert not bridge.connected
        await asyncio.wait_for(mock_task, timeout=2)
    asyncio.run(run())


def test_wait_connected_timeout():
    async def run():
        bridge = BizHawkBridge(port=_free_port())
        await bridge.start()
        with pytest.raises(BridgeTimeout):
            await bridge.wait_connected(timeout=0.1)
        await bridge.stop()
    asyncio.run(run())