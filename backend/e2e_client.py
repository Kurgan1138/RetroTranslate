"""End-to-end WS client for the live overlay test (Task 1.5).

Connects to the hub, pushes a normalized ROI, then listens for
``translation`` events. Exits 0 if at least one translation arrived.

Usage::

    python backend/e2e_client.py --roi 0.02 0.62 0.96 0.33 --listen 60
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time

import websockets


async def run(port: int, roi: dict[str, float], listen_s: float) -> int:
    async with websockets.connect(f"ws://127.0.0.1:{port}/ws") as ws:
        await ws.send(json.dumps({"type": "set_roi", **roi}))
        print(f"set_roi sent: {roi}")
        deadline = time.monotonic() + listen_s
        translations = 0
        while time.monotonic() < deadline:
            try:
                raw = await asyncio.wait_for(ws.recv(), timeout=5.0)
            except asyncio.TimeoutError:
                continue
            msg = json.loads(raw)
            t = msg.get("type")
            if t == "translation":
                translations += 1
                print(
                    f"TRANSLATION [{msg.get('latency_ms')}ms"
                    f"{', cached' if msg.get('cached') else ''}]: "
                    f"{msg.get('original')!r} -> {msg.get('translated')!r}"
                )
            elif t == "status":
                print(
                    f"STATUS: connected={msg.get('bridge_connected')} "
                    f"rom={msg.get('rom_name')!r} mode={msg.get('mode')}"
                )
        print(f"listened {listen_s}s, {translations} translation(s)")
        return 0 if translations else 1


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--roi", nargs=4, type=float, required=True,
                   metavar=("X", "Y", "W", "H"), help="normalized fractions")
    p.add_argument("--listen", type=float, default=60.0)
    a = p.parse_args()
    roi = {"x": a.roi[0], "y": a.roi[1], "w": a.roi[2], "h": a.roi[3]}
    return asyncio.run(run(a.port, roi, a.listen))


if __name__ == "__main__":
    sys.exit(main())