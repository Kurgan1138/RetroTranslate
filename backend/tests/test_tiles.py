"""Offline unit tests for VRAM/CHR planar tile decoders and font sheets."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "backend"))

from app.memory import (  # noqa: E402
    decode_tile_gb_2bpp,
    decode_tile_nes_2bpp,
    decode_tile_snes_4bpp,
    decode_tiles,
    render_tile_row,
    render_tile_sheet,
)
from dump_font import main as dump_main  # noqa: E402


def test_decode_nes_2bpp_planes():
    tile = bytearray(16)
    # Row 0: plane0 = 1010_0000, plane1 = 1100_0000 -> [3, 2, 1, 0, 0, 0, 0, 0]
    tile[0] = 0b10100000
    tile[8] = 0b11000000
    out = decode_tile_nes_2bpp(bytes(tile))
    assert out.shape == (8, 8)
    assert out[0].tolist() == [3, 2, 1, 0, 0, 0, 0, 0]
    assert int(out[1:].sum()) == 0


def test_decode_gb_2bpp_interleaved():
    tile = bytearray(16)
    # Row 1: bytes 2 & 3 -> [3, 1, 2, 0, ...]
    tile[2] = 0b11000000
    tile[3] = 0b10100000
    out = decode_tile_gb_2bpp(bytes(tile))
    assert out[1].tolist() == [3, 1, 2, 0, 0, 0, 0, 0]
    assert int(out[0].sum()) == 0


def test_decode_snes_4bpp_combines_all_four_planes():
    tile = bytearray(32)
    # Row 0: col 0 = 15 (1111), col 1 = 9 (1001), col 2 = 6 (0110), col 3 = 0
    tile[0] = 0b11000000  # plane 0
    tile[1] = 0b10100000  # plane 1
    tile[16] = 0b10100000  # plane 2
    tile[17] = 0b11000000  # plane 3
    out = decode_tile_snes_4bpp(bytes(tile))
    assert out[0].tolist() == [15, 9, 6, 0, 0, 0, 0, 0]


def test_render_tile_row_and_sheet_16x16_fg_min():
    # Build 32 empty SNES 4bpp tiles, fill TL (0) with index 1 and BR (17) with index 2.
    tl = bytearray(32)
    tl[0] = 0xFF  # plane 0 -> index 1 across top row
    br = bytearray(32)
    br[1] = 0xFF  # plane 1 -> index 2 across top row
    raw = bytearray(32 * 32)
    raw[0:32] = tl
    raw[17 * 32 : 18 * 32] = br

    tiles = decode_tiles(bytes(raw), "snes_4bpp")
    assert len(tiles) == 32

    row_all = render_tile_row(tiles, [0], mode="16x16", fg_min=1, scale=1, pad=0)
    assert row_all.size == (16, 16)
    arr_all = np.asarray(row_all.convert("L"))
    assert arr_all[0, 0] == 0  # TL rendered black
    assert arr_all[8, 8] == 0  # BR rendered black
    assert arr_all[7, 7] == 255  # background white

    # With fg_min=2, index 1 (TL) is treated as background, index 2 (BR) stays black.
    row_hi = render_tile_row(tiles, [0], mode="16x16", fg_min=2, scale=1, pad=0)
    arr_hi = np.asarray(row_hi.convert("L"))
    assert arr_hi[0, 0] == 255
    assert arr_hi[8, 8] == 0

    sheet = render_tile_sheet(tiles, start=0, end=17, mode="16x16", scale=2, pad=2, gap=2)
    assert isinstance(sheet, Image.Image)
    assert sheet.width > 0 and sheet.height > 0


def test_dump_font_cli_offline(tmp_path: Path, monkeypatch):
    chr_path = tmp_path / "test.chr"
    out_path = tmp_path / "sheet.png"
    tile = bytearray(16)
    tile[0] = 0b11111111
    chr_path.write_bytes(bytes(tile) * 4)

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "dump_font.py",
            "--file",
            str(chr_path),
            "--format",
            "nes_2bpp",
            "--out",
            str(out_path),
            "--scale",
            "2",
        ],
    )
    assert dump_main() == 0
    assert out_path.exists()
    with Image.open(out_path) as im:
        assert im.width > 0 and im.height > 0
