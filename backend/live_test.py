"""Live test for the async BizHawk bridge (Task 1.2) against real BizHawk.

Starts :class:`app.bridge_client.BizHawkBridge` on 127.0.0.1:8766, launches
``EmuHawk.exe`` with ``--lua=bridge/bizhawk_bridge.lua`` and the socket
flags, waits for the Lua bridge to connect, then exercises the full
poll/noop turn-taking contract with ``get_rom_info`` and ``capture_frame``.

Usage::

    python backend/live_test.py --rom "E:\\roms\\nes\\Pac-Man.zip"
    python backend/live_test.py --rom <path> --emuhawk bizhawk/EmuHawk.exe

Exits 0 on success, 1 on failure. The offline counterpart lives in
``backend/tests/test_bridge_client.py``.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "backend"))

from app.bridge_client import BizHawkBridge, BridgeError  # noqa: E402

DEFAULT_EMUHAWK = REPO_ROOT / "bizhawk" / "EmuHawk.exe"
DEFAULT_LUA = REPO_ROOT / "bridge" / "bizhawk_bridge.lua"
CONNECT_TIMEOUT = 60.0  # EmuHawk cold start + ROM load
REQUEST_TIMEOUT = 15.0


async def run_live(
    rom: Path,
    emuhawk: Path,
    lua: Path,
    host: str,
    port: int,
) -> dict[str, object]:
    bridge = BizHawkBridge(host=host, port=port)
    events: list[dict] = []
    bridge.add_event_handler(events.append)

    proc = subprocess.Popen(
        [
            str(emuhawk),
            f"--lua={lua}",
            f"--socket_ip={host}",
            f"--socket_port={port}",
            "--chromeless",
            str(rom),
        ],
        cwd=str(emuhawk.parent),
    )
    try:
        await bridge.start()
        print(f"bridge listening on {host}:{port}; EmuHawk pid={proc.pid}")
        await bridge.wait_connected(CONNECT_TIMEOUT)
        print("BizHawk bridge connected — exercising requests...")

        rom_resp = await bridge.request("get_rom_info", timeout=REQUEST_TIMEOUT)
        frame_resp = await bridge.request("capture_frame", timeout=REQUEST_TIMEOUT)

        failures: list[str] = []
        if not rom_resp.get("ok"):
            failures.append(f"get_rom_info not ok: {rom_resp.get('error')}")
        if not frame_resp.get("ok"):
            failures.append(f"capture_frame not ok: {frame_resp.get('error')}")
        else:
            png = Path(str(frame_resp["data"]["path"]))
            if not png.is_file():
                failures.append(f"capture_frame PNG missing: {png}")

        return {
            "rom": rom_resp,
            "frame": frame_resp,
            "events": events,
            "failures": failures,
        }
    finally:
        await bridge.stop()
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rom", required=True, type=Path)
    parser.add_argument("--emuhawk", type=Path, default=DEFAULT_EMUHAWK)
    parser.add_argument("--lua", type=Path, default=DEFAULT_LUA)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--debug", action="store_true", help="verbose bridge logging")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.debug else logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )

    if not args.rom.is_file():
        print(f"FAIL: rom not found: {args.rom}")
        return 1

    try:
        results = asyncio.run(
            run_live(args.rom, args.emuhawk, args.lua, args.host, args.port)
        )
    except (BridgeError, OSError) as exc:
        print(f"FAIL: {exc}")
        return 1

    rom = results["rom"]
    if rom.get("ok"):
        d = rom["data"]
        print(
            f"ROM    : {d.get('name')} | hash={d.get('hash')} | "
            f"system={d.get('system')} | {d.get('width')}x{d.get('height')}"
        )
        print(f"domains: {d.get('domains')}")
    frame = results["frame"]
    if frame.get("ok"):
        print(f"FRAME  : {frame['data']}")
    print(f"EVENTS : {results['events'] or '(none)'}")

    failures = results["failures"]
    if failures:
        for f in failures:
            print(f"FAIL: {f}")
        return 1
    print("PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())