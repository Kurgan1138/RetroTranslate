"""Active .tbl Prober — maps a game's single-byte font table via BizHawk.

Connects to a running BizHawk instance (with ``bizhawk_bridge.lua`` loaded and
a dialogue box visible on screen), writes batches of consecutive byte values
into the target memory/VRAM buffer, captures each rendered frame, asks the
local VLM to read the glyphs left-to-right, restores the original bytes, and
writes ``profiles/<rom_hash>.tbl``.

Usage::

    # Using values from profiles/<rom_hash>.json (if already hooked):
    python backend/probe_tbl.py

    # Or specifying domain/addr/ROI explicitly:
    python backend/probe_tbl.py --domain VRAM --addr 42438 --batch 16 --stride 1 \
        --roi 0.22,0.20,0.56,0.31 --filter none --start 0 --end 255
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "backend"))

from app.bridge_client import BizHawkBridge  # noqa: E402
from app.llm import LLMConfig, extract_json, make_client  # noqa: E402
from app.memory import ProfileStore  # noqa: E402
from app.vision import (  # noqa: E402
    NormalizedRoi,
    auto_upscale_factor,
    crop_roi,
    isolate_text,
    load_frame,
    to_data_url,
    upscale_nearest,
)

PROBE_SYSTEM = (
    "You are a retro-game font-sheet reader. You will be given a cropped image "
    "showing a horizontal row of tile glyphs rendered from consecutive byte "
    "values. Read EVERY glyph position strictly from left to right and return "
    'ONLY a JSON object: {"chars": ["...", "..."]}. Use null for blank or '
    "non-text symbol/garbage tiles. Do not skip blank positions."
)


async def read_glyph_row(
    client: Any,
    cfg: LLMConfig,
    image_url: str,
    expected_count: int,
) -> list[str | None]:
    resp = await client.chat.completions.create(
        model=cfg.vision_model,
        temperature=0.0,
        max_tokens=256,
        messages=[
            {"role": "system", "content": PROBE_SYSTEM},
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            f"Read the {expected_count} consecutive tile positions "
                            "left-to-right. Return exactly "
                            f"{expected_count} entries in 'chars'."
                        ),
                    },
                    {"type": "image_url", "image_url": {"url": image_url}},
                ],
            },
        ],
        extra_body=cfg.extra_body or None,
    )
    obj = extract_json(resp.choices[0].message.content)
    raw = obj.get("chars")
    if not isinstance(raw, list):
        return []
    out: list[str | None] = []
    for item in raw[:expected_count]:
        if isinstance(item, str) and len(item) == 1:
            out.append(item)
        else:
            out.append(None)
    return out


def _load_existing_tbl(tbl_path: Path) -> dict[int, str]:
    """Load existing ``HEX=CHAR`` entries from *tbl_path* if it exists."""
    if not tbl_path.exists():
        return {}
    out: dict[int, str] = {}
    for line in tbl_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        if not v:
            continue
        try:
            out[int(k, 16)] = v
        except ValueError:
            continue
    return out


def _save_tbl(tbl_path: Path, mapping: dict[int, str], *, width: int, merge: bool) -> int:
    """Write *mapping* to *tbl_path*, merging with existing entries when *merge* is True."""
    tbl_path.parent.mkdir(parents=True, exist_ok=True)
    combined = _load_existing_tbl(tbl_path) if merge else {}
    combined.update(mapping)
    lines = [f"{tid:0{width}X}={ch}" for tid, ch in sorted(combined.items())]
    tbl_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return len(combined)


async def run_tile16_probe(
    bridge: BizHawkBridge,
    client: Any,
    cfg: LLMConfig,
    store: ProfileStore,
    rom_hash: str,
    domain: str,
    addr: int,
    roi: NormalizedRoi | None,
    flt: str,
    args: argparse.Namespace,
) -> int:
    """Probe complete 16x16 SNES BG tilemap characters (4x 8x8 tiles each).

    For each slot i (0..batch-1), writes:
      TL = attr | tile_id        at addr + i*4
      TR = attr | (tile_id + 1)  at addr + i*4 + 2
      BL = attr | (tile_id + 16) at addr + i*4 + row_stride
      BR = attr | (tile_id + 17) at addr + i*4 + row_stride + 2
    """
    import struct

    row_stride = args.row_stride  # 64 bytes for 32-tile SNES BG row
    batch = min(args.batch, 8)  # 8 chars = 16 tiles = 128px wide
    row_len = batch * 4
    attr = args.attr

    # Backup top and bottom tilemap rows before writing anything.
    top_resp = await bridge.request(
        "read_memory", domain=domain, addr=addr, length=row_len, timeout=10.0
    )
    bot_resp = await bridge.request(
        "read_memory", domain=domain, addr=addr + row_stride, length=row_len, timeout=10.0
    )
    if not top_resp.get("ok") or not bot_resp.get("ok"):
        print("FAIL: could not back up top/bottom tilemap rows.")
        return 1
    orig_top = base64.b64decode(top_resp["data"]["bytes_b64"])
    orig_bot = base64.b64decode(bot_resp["data"]["bytes_b64"])

    # 16-tile-wide font sheet: 8 glyphs per row, stepping +2 horizontally
    # and +32 (0x20) between glyph rows.
    tile_ids: list[int] = []
    start_row = args.start & ~0x1F
    for row_base in range(start_row, args.end + 1, 0x20):
        for col in range(0, 0x10, 2):
            tid = row_base + col
            if args.start <= tid <= args.end:
                tile_ids.append(tid)

    mapping: dict[int, str] = {}
    try:
        for i in range(0, len(tile_ids), batch):
            vals = tile_ids[i : i + batch]
            top_buf = bytearray(orig_top)
            bot_buf = bytearray(orig_bot)
            for slot, tid in enumerate(vals):
                struct.pack_into("<H", top_buf, slot * 4, attr | (tid & 0x03FF))
                struct.pack_into("<H", top_buf, slot * 4 + 2, attr | ((tid + 1) & 0x03FF))
                struct.pack_into("<H", bot_buf, slot * 4, attr | ((tid + 16) & 0x03FF))
                struct.pack_into("<H", bot_buf, slot * 4 + 2, attr | ((tid + 17) & 0x03FF))

            await bridge.request(
                "write_memory",
                domain=domain,
                addr=addr,
                bytes_b64=base64.b64encode(bytes(top_buf)).decode("ascii"),
                timeout=10.0,
            )
            await bridge.request(
                "write_memory",
                domain=domain,
                addr=addr + row_stride,
                bytes_b64=base64.b64encode(bytes(bot_buf)).decode("ascii"),
                timeout=10.0,
            )
            await asyncio.sleep(args.wait_ms / 1000.0)
            fresp = await bridge.request("capture_frame", timeout=10.0)
            if not fresp.get("ok"):
                print(f"WARN: capture_frame failed at 0x{vals[0]:03X}")
                continue

            img = load_frame(fresp["data"]["path"])
            if roi is not None:
                img = crop_roi(img, roi)
            img = isolate_text(img, flt)
            img = upscale_nearest(img, auto_upscale_factor(img.width, img.height))
            chars = await read_glyph_row(client, cfg, to_data_url(img), len(vals))

            found = []
            for tid, ch in zip(vals, chars):
                if ch:
                    mapping[tid] = ch
                    found.append(f"{tid:03X}={ch}")
            print(
                f"[0x{vals[0]:03X}..0x{vals[-1]:03X}] "
                + (" ".join(found) if found else "(no glyphs)")
            )
    finally:
        await bridge.request(
            "write_memory",
            domain=domain,
            addr=addr,
            bytes_b64=base64.b64encode(orig_top).decode("ascii"),
            timeout=10.0,
        )
        await bridge.request(
            "write_memory",
            domain=domain,
            addr=addr + row_stride,
            bytes_b64=base64.b64encode(orig_bot).decode("ascii"),
            timeout=10.0,
        )
        print(f"Restored original top/bottom rows at {domain}:{addr} (+{row_stride}).")

    tbl_path = store.path(rom_hash).with_suffix(".tbl")
    total = _save_tbl(tbl_path, mapping, width=3, merge=args.merge)
    action = "Merged" if args.merge else "Saved"
    print(f"{action} {len(mapping)} 16x16 entries ({total} total) to {tbl_path}")
    return 0


async def run_probe(args: argparse.Namespace) -> int:
    bridge = BizHawkBridge(host=args.host, port=args.port)
    await bridge.start()
    print(f"Listening on {args.host}:{args.port} — waiting for BizHawk...")
    try:
        await bridge.wait_connected(timeout=args.connect_timeout)
        info_resp = await bridge.request("get_rom_info", timeout=10.0)
        if not info_resp.get("ok"):
            print(f"FAIL: get_rom_info failed: {info_resp.get('error')}")
            return 1
        rom_hash = info_resp["data"]["hash"]
        rom_name = info_resp["data"]["name"]
        print(f"Connected: {rom_name} ({rom_hash})")

        store = ProfileStore(REPO_ROOT / "profiles")
        profile = store.load(rom_hash)
        hook = profile.get("memory_hook") or {}

        domain = args.domain or hook.get("domain")
        addr = args.addr if args.addr is not None else hook.get("addr")
        if not domain or addr is None:
            print("FAIL: --domain and --addr are required (no saved hook found).")
            return 1

        roi: NormalizedRoi | None = None
        if args.roi:
            x, y, w, h = (float(v) for v in args.roi.split(","))
            roi = NormalizedRoi(x=x, y=y, w=w, h=h)
        elif isinstance(profile.get("vision_roi"), dict):
            rd = profile["vision_roi"]
            roi = NormalizedRoi(x=rd["x"], y=rd["y"], w=rd["w"], h=rd["h"])

        flt = args.filter or profile.get("ocr_filter") or "none"
        stride = max(1, args.stride)
        batch = max(1, args.batch)
        write_len = batch * stride

        if args.delay > 0:
            print(f"Waiting {args.delay}s before probing...")
            await asyncio.sleep(args.delay)
        elif not args.no_prompt:
            await asyncio.to_thread(
                input,
                "Load your save state until the dialogue box is visible (unpaused), "
                "then press ENTER to start probing...",
            )

        if args.tile16:
            cfg = LLMConfig.from_env()
            client = make_client(cfg)
            return await run_tile16_probe(
                bridge, client, cfg, store, rom_hash, domain, addr, roi, flt, args
            )

        # Backup original bytes before touching emulator memory.
        orig_resp = await bridge.request(
            "read_memory", domain=domain, addr=addr, length=write_len, timeout=10.0
        )
        if not orig_resp.get("ok"):
            print(f"FAIL: read_memory backup failed: {orig_resp.get('error')}")
            return 1
        orig_bytes = base64.b64decode(orig_resp["data"]["bytes_b64"])

        cfg = LLMConfig.from_env()
        client = make_client(cfg)
        mapping: dict[int, str] = {}

        try:
            for base_val in range(args.start, args.end + 1, batch):
                vals = list(range(base_val, min(base_val + batch, args.end + 1)))
                buf = bytearray(orig_bytes)
                for idx, v in enumerate(vals):
                    buf[idx * stride] = v

                wresp = await bridge.request(
                    "write_memory",
                    domain=domain,
                    addr=addr,
                    bytes_b64=base64.b64encode(bytes(buf)).decode("ascii"),
                    timeout=10.0,
                )
                if not wresp.get("ok"):
                    print(f"FAIL: write_memory failed at 0x{base_val:02X}: {wresp.get('error')}")
                    break

                await asyncio.sleep(args.wait_ms / 1000.0)
                fresp = await bridge.request("capture_frame", timeout=10.0)
                if not fresp.get("ok"):
                    print(f"WARN: capture_frame failed at 0x{base_val:02X}")
                    continue

                img = load_frame(fresp["data"]["path"])
                if roi is not None:
                    img = crop_roi(img, roi)
                img = isolate_text(img, flt)
                img = upscale_nearest(img, auto_upscale_factor(img.width, img.height))
                chars = await read_glyph_row(client, cfg, to_data_url(img), len(vals))

                found_line = []
                for v, ch in zip(vals, chars):
                    if ch:
                        mapping[v] = ch
                        found_line.append(f"{v:02X}={ch}")
                print(
                    f"[0x{vals[0]:02X}..0x{vals[-1]:02X}] "
                    + (" ".join(found_line) if found_line else "(no glyphs)")
                )
        finally:
            # Always restore the original emulator memory!
            await bridge.request(
                "write_memory",
                domain=domain,
                addr=addr,
                bytes_b64=base64.b64encode(orig_bytes).decode("ascii"),
                timeout=10.0,
            )
            print(f"Restored original {write_len} bytes at {domain}:{addr}.")

        tbl_path = store.path(rom_hash).with_suffix(".tbl")
        total = _save_tbl(tbl_path, mapping, width=2, merge=args.merge)
        action = "Merged" if args.merge else "Saved"
        print(f"{action} {len(mapping)} entries ({total} total) to {tbl_path}")
        return 0
    finally:
        await bridge.stop()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--connect-timeout", type=float, default=60.0)
    parser.add_argument("--domain", help="Memory/VRAM domain (defaults to saved hook)")
    parser.add_argument("--addr", type=lambda x: int(x, 0), help="Start address (hex 0x... or decimal; defaults to saved hook)")
    parser.add_argument("--batch", type=int, default=16, help="Glyphs written per screenshot")
    parser.add_argument(
        "--stride",
        type=int,
        default=1,
        help="Byte stride between glyphs (use 2 for 16-bit SNES VRAM tilemaps)",
    )
    parser.add_argument("--start", type=lambda x: int(x, 0), default=0, help="First tile/byte value (hex 0x... or decimal)")
    parser.add_argument("--end", type=lambda x: int(x, 0), default=255, help="Last tile/byte value (hex 0x... or decimal)")
    parser.add_argument("--roi", help="Normalized ROI x,y,w,h (0..1)")
    parser.add_argument("--filter", choices=("none", "white", "yellow"), help="OCR text filter")
    parser.add_argument("--wait-ms", type=int, default=150, help="Wait after write before capture")
    parser.add_argument("--tile16", action="store_true", help="Probe 16x16 SNES 2x2 tile glyphs")
    parser.add_argument("--attr", type=lambda x: int(x, 0), default=0x2400, help="SNES tilemap attribute mask (default 0x2400)")
    parser.add_argument("--row-stride", type=int, default=64, help="Byte distance between tile rows (default 64 for SNES)")
    parser.add_argument("--delay", type=float, default=0.0, help="Seconds to wait before probing (skips ENTER prompt)")
    parser.add_argument("--no-prompt", action="store_true", help="Start probing immediately after connecting")
    parser.add_argument(
        "--merge",
        action="store_true",
        help="Merge probed entries into the existing .tbl file instead of overwriting it",
    )
    args = parser.parse_args()
    return asyncio.run(run_probe(args))


if __name__ == "__main__":
    sys.exit(main())
