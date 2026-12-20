"""Smoke test server for the Retrotranslate BizHawk bridge (Task 1.1).

Starts a local TCP server on ``127.0.0.1:8766`` using BizHawk's built-in
``{byte_length} {json_payload}`` framing, waits for ``bizhawk_bridge.lua`` to
connect, exercises ``get_rom_info`` and ``capture_frame``, and collects any
``rom_loaded`` events.

Usage (launch server first, then BizHawk):
    python bridge/smoke_test.py [--host 127.0.0.1] [--port 8766]
    EmuHawk.exe --socket_ip=127.0.0.1 --socket_port=8766 <rom_path>

Exits 0 on success, 1 on failure. The offline counterpart lives in
``bridge/tests/test_smoke_test.py``.
"""

from __future__ import annotations

import argparse
import json
import socket
import sys
import time
from typing import Any

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8766  # must match PORT in bridge/bizhawk_bridge.lua
ACCEPT_TIMEOUT = 30.0
RECV_TIMEOUT = 5.0


def encode_framed(obj: dict[str, Any]) -> bytes:
    """Encode a dict as BizHawk's ``{byte_length} {utf8_json}`` frame."""
    payload = json.dumps(obj).encode("utf-8")
    return f"{len(payload)} ".encode("ascii") + payload


def recv_framed(sock: socket.socket) -> dict[str, Any] | None:
    """Read one ``{byte_length} {utf8_json}`` frame from *sock*."""
    header = bytearray()
    while True:
        chunk = sock.recv(1)
        if not chunk:
            return None if not header else (_raise_eof())
        if chunk == b" ":
            break
        header.extend(chunk)

    length = int(header.decode("ascii"))
    buf = bytearray()
    while len(buf) < length:
        chunk = sock.recv(length - len(buf))
        if not chunk:
            raise ConnectionError("bridge closed mid-frame")
        buf.extend(chunk)
    return json.loads(buf.decode("utf-8"))


def _raise_eof() -> None:
    raise ConnectionError("bridge closed mid-header")


def serve_once(
    srv: socket.socket,
    accept_timeout: float = ACCEPT_TIMEOUT,
    event_wait_s: float = 1.0,
) -> dict[str, Any]:
    """Accept one BizHawk connection and run get_rom_info + capture_frame."""
    results: dict[str, Any] = {"rom_info": None, "frame": None, "events": []}
    srv.settimeout(accept_timeout)
    conn, addr = srv.accept()
    print(f"BizHawk connected from {addr} — waiting for Lua script...")
    with conn:
        # Allow up to accept_timeout for the user to start the Lua script.
        conn.settimeout(accept_timeout)
        pending = [
            {"id": 1, "cmd": "get_rom_info"},
            {"id": 2, "cmd": "capture_frame"},
        ]
        first_msg = True
        deadline: float | None = None

        while deadline is None or time.monotonic() < deadline:
            msg = recv_framed(conn)
            if msg is None:
                break
            if first_msg:
                first_msg = False
                conn.settimeout(RECV_TIMEOUT)
                deadline = time.monotonic() + max(event_wait_s, 5.0)

            ev = msg.get("event")
            if ev and ev != "poll":
                results["events"].append(msg)
            elif "id" in msg and "event" not in msg:
                if msg.get("id") == 1:
                    results["rom_info"] = msg
                elif msg.get("id") == 2:
                    results["frame"] = msg

            if pending:
                req = pending.pop(0)
                conn.sendall(encode_framed(req))
            else:
                conn.sendall(encode_framed({"cmd": "noop"}))

            if (
                results["rom_info"] is not None
                and results["frame"] is not None
                and len(results["events"]) > 0
            ):
                break

    return results


def run(
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    accept_timeout: float = ACCEPT_TIMEOUT,
) -> dict[str, Any]:
    """Bind *host*:*port* and run one smoke-test session with BizHawk."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as srv:
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind((host, port))
        srv.listen(1)
        print(f"Listening on {host}:{port} — waiting for BizHawk...")
        return serve_once(srv, accept_timeout=accept_timeout)


def check(results: dict[str, Any]) -> list[str]:
    """Return a list of failure messages (empty == pass)."""
    failures: list[str] = []

    rom = results["rom_info"]
    if rom is None:
        failures.append("no response to get_rom_info")
    elif not rom.get("ok"):
        failures.append(f"get_rom_info not ok: {rom.get('error')}")
    else:
        data = rom.get("data") or {}
        for key in ("name", "hash", "system", "width", "height", "domains"):
            if key not in data:
                failures.append(f"get_rom_info data missing '{key}'")

    frame = results["frame"]
    if frame is None:
        failures.append("no response to capture_frame")
    elif not frame.get("ok"):
        failures.append(f"capture_frame not ok: {frame.get('error')}")
    elif "path" not in frame.get("data", {}):
        failures.append("capture_frame data missing 'path'")

    return failures


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument(
        "--accept-timeout",
        type=float,
        default=ACCEPT_TIMEOUT,
        help="seconds to wait for BizHawk to connect",
    )
    args = parser.parse_args()

    try:
        results = run(args.host, args.port, args.accept_timeout)
    except (OSError, ConnectionError) as exc:
        print(f"FAIL: {exc}")
        return 1

    rom = results["rom_info"]
    if rom and rom.get("ok"):
        d = rom.get("data") or {}
        print(
            f"ROM    : {d.get('name')} | hash={d.get('hash')} | "
            f"system={d.get('system')} | {d.get('width')}x{d.get('height')}"
        )
        print(f"domains: {d.get('domains')}")
    frame = results["frame"]
    if frame and frame.get("ok"):
        print(f"FRAME  : {frame['data']}")
    print(f"EVENTS : {results['events'] or '(none in window)'}")

    failures = check(results)
    if failures:
        for f in failures:
            print(f"FAIL: {f}")
        return 1
    print("PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
