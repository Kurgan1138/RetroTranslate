"""Non-destructive VRAM / CHR font-sheet dumper (and optional .tbl reader).

Decodes raw NES 2bpp, Game Boy 2bpp, or SNES 4bpp tile data directly from a
BizHawk domain snapshot OR an offline ``.bin``/``.chr`` dump into a crisp
black-on-white font sheet PNG — zero memory poking, zero bleed-through.

With ``--read-tbl``, each row is also sent to the configured local VLM to
generate or ``--merge`` a ``profiles/<rom_hash>.tbl`` file.

Examples::

    # Dump SNES VRAM 16x16 font sheet live from BizHawk:
    python backend/dump_font.py --domain VRAM --format snes_4bpp --mode 16x16 --out font.png

    # Dump NES CHR ROM offline to PNG:
    python backend/dump_font.py --file game.chr --format nes_2bpp --out nes_font.png

    # Dump + auto-read into profiles/<rom_hash>.tbl (merging with existing entries):
    python backend/dump_font.py --domain VRAM --format snes_4bpp --mode 16x16 \\
        --start 0x080 --end 0x3EE --read-tbl --merge
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "backend"))

from app.bridge_client import BizHawkBridge  # noqa: E402
from app.llm import LLMConfig, make_client  # noqa: E402
from app.memory import ProfileStore, decode_tiles, render_tile_row, render_tile_sheet  # noqa: E402
from app.vision import to_data_url  # noqa: E402
from probe_tbl import _save_tbl, read_glyph_row  # noqa: E402


def _iter_tile_ids(
    total_tiles: int,
    *,
    start: int,
    end: int | None,
    mode: str,
    row_tiles: int,
) -> list[int]:
    last = total_tiles - 1 if end is None else min(end, total_tiles - 1)
    if mode == "16x16":
        ids: list[int] = []
        row_step = row_tiles * 2
        start_row = (start // row_step) * row_step
        for rbase in range(start_row, last + 1, row_step):
            for c in range(0, row_tiles, 2):
                tid = rbase + c
                if start <= tid <= last:
                    ids.append(tid)
        return ids
    return list(range(max(0, start), last + 1))


async def _connect_and_snapshot(
    args: argparse.Namespace,
) -> tuple[BizHawkBridge, bytes, str, str]:
    bridge = BizHawkBridge(host=args.host, port=args.port)
    await bridge.start()
    print(f"Listening on {args.host}:{args.port} — waiting for BizHawk...")
    try:
        await bridge.wait_connected(timeout=args.connect_timeout)
        info_resp = await bridge.request("get_rom_info", timeout=10.0)
        if not info_resp.get("ok"):
            raise RuntimeError(f"get_rom_info failed: {info_resp.get('error')}")
        rom_hash = info_resp["data"]["hash"]
        rom_name = info_resp["data"]["name"]
        print(f"Connected: {rom_name} ({rom_hash})")
        if args.delay > 0:
            print(f"Waiting {args.delay}s before snapshotting...")
            await asyncio.sleep(args.delay)
        elif not args.no_prompt:
            await asyncio.to_thread(
                input,
                "Navigate to a scene/dialogue box where the font is loaded (unpaused), "
                "then press ENTER to snapshot...",
            )
        snap_resp = await bridge.request(
            "snapshot_domain", domain=args.domain, timeout=15.0
        )
        if not snap_resp.get("ok"):
            raise RuntimeError(
                f"snapshot_domain({args.domain}) failed: {snap_resp.get('error')}"
            )
        return bridge, Path(snap_resp["data"]["path"]).read_bytes(), rom_hash, rom_name
    except BaseException:
        await bridge.stop()
        raise


async def run_dump(args: argparse.Namespace) -> int:
    bridge: BizHawkBridge | None = None
    try:
        if args.file:
            raw = Path(args.file).read_bytes()
            rom_hash = args.rom_hash or Path(args.file).stem
            rom_name = Path(args.file).name
        else:
            if not args.domain:
                print("FAIL: pass either --file <path> or --domain <name> (e.g. VRAM or 'CHR ROM').")
                return 1
            bridge, raw, rom_hash, rom_name = await _connect_and_snapshot(args)

        if args.offset > 0:
            raw = raw[args.offset :]
        tiles = decode_tiles(raw, args.format)
        if not tiles:
            print("FAIL: no complete tiles decoded from snapshot.")
            return 1
        print(f"Decoded {len(tiles)} {args.format} tiles from {rom_name}.")

        if args.out:
            sheet = render_tile_sheet(
                tiles,
                start=args.start,
                end=args.end,
                mode=args.mode,
                cols=args.cols,
                row_tiles=args.row_tiles,
                fg_min=args.fg_min,
                grayscale=args.gray,
                scale=args.scale,
            )
            out_path = Path(args.out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            sheet.save(out_path)
            print(f"Saved font sheet ({sheet.width}x{sheet.height}) to {out_path}")

        if args.read_tbl:
            ids = _iter_tile_ids(
                len(tiles),
                start=args.start,
                end=args.end,
                mode=args.mode,
                row_tiles=args.row_tiles,
            )
            batch = args.cols or (8 if args.mode == "16x16" else 16)
            cfg = LLMConfig.from_env()
            client = make_client(cfg)
            mapping: dict[int, str] = {}
            tbl_base = args.tbl_base
            for i in range(0, len(ids), batch):
                vals = ids[i : i + batch]
                row_img = render_tile_row(
                    tiles,
                    vals,
                    mode=args.mode,
                    row_tiles=args.row_tiles,
                    fg_min=args.fg_min,
                    grayscale=args.gray,
                    gap=4,
                    scale=max(3, args.scale),
                    pad=6,
                )
                try:
                    chars = await read_glyph_row(client, cfg, to_data_url(row_img), len(vals))
                except Exception as exc:  # noqa: BLE001
                    print(f"[0x{vals[0]:03X}..0x{vals[-1]:03X}] WARN: VLM error: {exc}")
                    continue
                found = []
                for tid, ch in zip(vals, chars):
                    if ch:
                        key = tid - tbl_base
                        if key >= 0:
                            mapping[key] = ch
                            found.append(f"{key:03X}={ch}")
                print(
                    f"[0x{vals[0]:03X}..0x{vals[-1]:03X}] "
                    + (" ".join(found) if found else "(no glyphs)")
                )
            store = ProfileStore(REPO_ROOT / "profiles")
            tbl_path = store.path(rom_hash).with_suffix(".tbl")
            width = 3 if args.mode == "16x16" else 2
            total = _save_tbl(tbl_path, mapping, width=width, merge=args.merge)
            action = "Merged" if args.merge else "Saved"
            print(f"{action} {len(mapping)} entries ({total} total) to {tbl_path}")

        return 0
    finally:
        if bridge is not None:
            await bridge.stop()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file", help="Offline raw VRAM/CHR binary dump instead of BizHawk")
    parser.add_argument("--rom-hash", help="Override ROM hash used for .tbl path in --file mode")
    parser.add_argument("--domain", help="BizHawk domain to snapshot (e.g. 'VRAM', 'CHR ROM')")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--connect-timeout", type=float, default=60.0)
    parser.add_argument(
        "--format",
        choices=("nes_2bpp", "gb_2bpp", "snes_2bpp", "snes_4bpp"),
        default="snes_4bpp",
        help="Planar tile format (use snes_2bpp for SNES BG3 text layers)",
    )
    parser.add_argument("--mode", choices=("8x8", "16x16"), default="8x8")
    parser.add_argument("--offset", type=lambda x: int(x, 0), default=0, help="Byte offset into snapshot")
    parser.add_argument("--start", type=lambda x: int(x, 0), default=0, help="First tile ID (hex or dec)")
    parser.add_argument("--end", type=lambda x: int(x, 0), default=None, help="Last tile ID (hex or dec)")
    parser.add_argument("--row-tiles", type=int, default=16, help="Tiles per font row in 16x16 mode (default 16)")
    parser.add_argument("--cols", type=int, default=None, help="Glyphs per rendered row")
    parser.add_argument("--fg-min", type=int, default=1, help="Minimum palette index rendered black")
    parser.add_argument("--gray", action="store_true", help="Render sub-threshold indices (e.g. outlines) as light gray instead of dropping them")
    parser.add_argument("--scale", type=int, default=3, help="Nearest-neighbor upscale factor")
    parser.add_argument("--out", help="Output PNG path for the rendered font sheet")
    parser.add_argument("--read-tbl", action="store_true", help="Send rows to local VLM and write .tbl")
    parser.add_argument("--tbl-base", type=lambda x: int(x, 0), default=0, help="Subtract this base tile ID when writing .tbl keys (e.g. 0x600 for SNES BG3)")
    parser.add_argument("--merge", action="store_true", help="Merge into existing .tbl instead of overwriting")
    parser.add_argument("--delay", type=float, default=0.0, help="Seconds to wait before snapshotting (skips ENTER prompt)")
    parser.add_argument("--no-prompt", action="store_true", help="Snapshot immediately after connecting")
    args = parser.parse_args()
    return asyncio.run(run_dump(args))


if __name__ == "__main__":
    sys.exit(main())
