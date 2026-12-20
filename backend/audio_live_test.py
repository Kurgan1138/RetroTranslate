"""Live smoke test for WASAPI process-loopback capture (Task 3.1).

Exercises the real COM stack: enumerates render endpoints, then — if
``EmuHawk.exe`` is running — captures a few seconds of its audio and
reports level statistics. Without EmuHawk it still validates enumeration
and exits 0 (SKIP for the capture part)::

    python backend/audio_live_test.py [--seconds 3]
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "backend"))

from app.audio import (  # noqa: E402
    AudioCaptureError,
    ProcessAudioCapture,
    WasapiBackend,
    find_emuhawk_pids,
)


async def _capture(seconds: float) -> int:
    cap = ProcessAudioCapture()
    cap.start()
    total = 0
    peak = 0.0
    try:
        async for chunk in cap.chunks():
            total += chunk.size
            if chunk.size:
                peak = max(peak, float(np.abs(chunk).max()))
            if total / cap.sample_rate >= seconds:
                break
    finally:
        cap.stop()
    print(f"captured : {total / cap.sample_rate:.2f}s of 16 kHz mono")
    print(f"peak     : {peak:.4f}")
    if total == 0:
        print("FAIL: no audio chunks received")
        return 1
    print("PASS")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=float, default=3.0)
    args = parser.parse_args()

    backend = WasapiBackend()
    try:
        devices = backend.render_devices()
    except Exception as exc:  # noqa: BLE001
        print(f"FAIL: device enumeration failed: {exc}")
        return 1
    print(f"endpoints: {len(devices)} active render device(s)")
    for name, _dev in devices:
        print(f"  - {name}")

    pids = find_emuhawk_pids()
    if not pids:
        print("SKIP: EmuHawk.exe is not running (enumeration OK)")
        return 0
    print(f"pids    : {pids}")
    try:
        return asyncio.run(_capture(args.seconds))
    except AudioCaptureError as exc:
        print(f"FAIL: {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())