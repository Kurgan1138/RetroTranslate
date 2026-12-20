"""Offline tests for the BizHawk length-prefixed smoke-test server (Task 1.1)."""

from __future__ import annotations

import socket
import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import smoke_test  # noqa: E402

ROM_INFO = {
    "name": "Chrono Trigger (Japan)",
    "hash": "A1B2C3D4",
    "system": "SNES",
    "width": 256,
    "height": 224,
    "domains": {"WRAM": 131072, "VRAM": 65536},
}
FRAME = {
    "frame": 42,
    "path": "C:/Temp/retrotranslate_frame.png",
    "width": 256,
    "height": 224,
}
ROM_EVENT = {"event": "rom_loaded", **ROM_INFO}


def _fake_bizhawk_client(port: int, *, unknown_cmd_test: bool = False) -> None:
    """Simulate BizHawk's comm.socketServer* client polling loop."""
    with socket.create_connection(("127.0.0.1", port), timeout=5) as sock:
        sock.settimeout(5)
        outbox: list[dict] = [ROM_EVENT]
        if unknown_cmd_test:
            outbox.append({"id": 9, "ok": False, "error": "Unknown command: nope"})

        for _ in range(6):
            msg = outbox.pop(0) if outbox else {"event": "poll"}
            sock.sendall(smoke_test.encode_framed(msg))
            reply = smoke_test.recv_framed(sock)
            if reply is None:
                break
            cmd = reply.get("cmd")
            if cmd == "get_rom_info":
                outbox.append({"id": reply["id"], "ok": True, "data": ROM_INFO})
            elif cmd == "capture_frame":
                outbox.append({"id": reply["id"], "ok": True, "data": FRAME})
            elif cmd == "noop":
                if not outbox:
                    break


def test_serve_once_success():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as srv:
        srv.bind(("127.0.0.1", 0))
        srv.listen(1)
        port = srv.getsockname()[1]

        t = threading.Thread(target=_fake_bizhawk_client, args=(port,), daemon=True)
        t.start()
        results = smoke_test.serve_once(srv, accept_timeout=5.0, event_wait_s=1.0)
        t.join(timeout=2)

    assert smoke_test.check(results) == []
    assert results["rom_info"]["data"]["name"] == ROM_INFO["name"]
    assert results["frame"]["data"]["frame"] == 42
    assert any(e.get("event") == "rom_loaded" for e in results["events"])


def test_fragmented_frame_decoding():
    """A length-prefixed frame split across TCP sends decodes intact."""
    a, b = socket.socketpair()
    try:
        raw = smoke_test.encode_framed({"id": 7, "ok": True, "data": {"x": "あ"}})
        a.sendall(raw[:4])
        a.sendall(raw[4:])
        decoded = smoke_test.recv_framed(b)
        assert decoded == {"id": 7, "ok": True, "data": {"x": "あ"}}
    finally:
        a.close()
        b.close()


def test_check_flags_missing_fields():
    results = {
        "rom_info": {"id": 1, "ok": True, "data": {"name": "x"}},
        "frame": {"id": 2, "ok": True, "data": {"path": "p"}},
        "events": [],
    }
    failures = smoke_test.check(results)
    assert any("hash" in f for f in failures)
    assert failures == smoke_test.check(results)
