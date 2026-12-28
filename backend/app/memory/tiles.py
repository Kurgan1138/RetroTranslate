"""Planar tile decoders and font-sheet renderer for NES/GB/SNES VRAM & CHR.

Renders uncompressed tile graphics straight into crisp black-on-white images
without poking emulator memory or fighting translucent dialogue backgrounds.

Supported formats:
- ``nes_2bpp``  — 16 bytes/tile (bytes 0..7 plane 0, bytes 8..15 plane 1)
- ``gb_2bpp``   — 16 bytes/tile (interleaved per row: 2*y plane 0, 2*y+1 plane 1)
- ``snes_2bpp`` — alias for ``gb_2bpp`` (SNES BG3 text layers use 2bpp!)
- ``snes_4bpp`` — 32 bytes/tile (bytes 0..15 planes 0/1, bytes 16..31 planes 2/3)
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from PIL import Image

TILE_BYTES: dict[str, int] = {
    "nes_2bpp": 16,
    "gb_2bpp": 16,
    "snes_2bpp": 16,
    "snes_4bpp": 32,
}


def decode_tile_nes_2bpp(tile: bytes) -> np.ndarray:
    """Decode one 8x8 NES 2bpp tile (16 bytes) to uint8 pixel indices ``0..3``."""
    if len(tile) != 16:
        raise ValueError(f"nes_2bpp tile must be 16 bytes, got {len(tile)}")
    out = np.zeros((8, 8), dtype=np.uint8)
    for y in range(8):
        p0 = tile[y]
        p1 = tile[y + 8]
        for x in range(8):
            bit = 7 - x
            out[y, x] = ((p0 >> bit) & 1) | (((p1 >> bit) & 1) << 1)
    return out


def decode_tile_gb_2bpp(tile: bytes) -> np.ndarray:
    """Decode one 8x8 Game Boy 2bpp tile (16 bytes) to uint8 indices ``0..3``."""
    if len(tile) != 16:
        raise ValueError(f"gb_2bpp tile must be 16 bytes, got {len(tile)}")
    out = np.zeros((8, 8), dtype=np.uint8)
    for y in range(8):
        p0 = tile[y * 2]
        p1 = tile[y * 2 + 1]
        for x in range(8):
            bit = 7 - x
            out[y, x] = ((p0 >> bit) & 1) | (((p1 >> bit) & 1) << 1)
    return out


def decode_tile_snes_4bpp(tile: bytes) -> np.ndarray:
    """Decode one 8x8 SNES 4bpp tile (32 bytes) to uint8 indices ``0..15``."""
    if len(tile) != 32:
        raise ValueError(f"snes_4bpp tile must be 32 bytes, got {len(tile)}")
    out = np.zeros((8, 8), dtype=np.uint8)
    for y in range(8):
        p0 = tile[y * 2]
        p1 = tile[y * 2 + 1]
        p2 = tile[16 + y * 2]
        p3 = tile[16 + y * 2 + 1]
        for x in range(8):
            bit = 7 - x
            out[y, x] = (
                ((p0 >> bit) & 1)
                | (((p1 >> bit) & 1) << 1)
                | (((p2 >> bit) & 1) << 2)
                | (((p3 >> bit) & 1) << 3)
            )
    return out


def decode_tiles(data: bytes, fmt: str) -> list[np.ndarray]:
    """Decode all complete 8x8 tiles in *data* using *fmt*."""
    if fmt not in TILE_BYTES:
        raise ValueError(f"unsupported tile format {fmt!r}; expected {tuple(TILE_BYTES)}")
    size = TILE_BYTES[fmt]
    decoder = {
        "nes_2bpp": decode_tile_nes_2bpp,
        "gb_2bpp": decode_tile_gb_2bpp,
        "snes_2bpp": decode_tile_gb_2bpp,
        "snes_4bpp": decode_tile_snes_4bpp,
    }[fmt]
    count = len(data) // size
    return [decoder(data[i * size : (i + 1) * size]) for i in range(count)]


def _to_mono_rgb(
    pixels: np.ndarray, *, fg_min: int = 1, grayscale: bool = False
) -> np.ndarray:
    """Map palette index array to crisp glyphs on pure white RGB.

    When *grayscale* is True, renders ``0`` as white, ``1`` as light gray
    (preserving thin strokes/shadows without blobbing), and ``>= fg_min`` as
    pure black.
    """
    if grayscale:
        gray = np.full(pixels.shape, 255, dtype=np.uint8)
        gray = np.where((pixels > 0) & (pixels < fg_min), np.uint8(165), gray)
        gray = np.where(pixels >= fg_min, np.uint8(0), gray)
    else:
        mask = pixels >= fg_min
        gray = np.where(mask, np.uint8(0), np.uint8(255))
    return np.repeat(gray[..., None], 3, axis=2)


def render_tile_row(
    tiles: Sequence[np.ndarray],
    tile_ids: Sequence[int],
    *,
    mode: str = "8x8",
    row_tiles: int = 16,
    fg_min: int = 1,
    grayscale: bool = False,
    gap: int = 4,
    scale: int = 3,
    pad: int = 4,
) -> Image.Image:
    """Render a horizontal strip of glyphs (8x8 or 16x16) for VLM reading."""
    if mode not in ("8x8", "16x16"):
        raise ValueError(f"mode must be '8x8' or '16x16', got {mode!r}")
    cell = 16 if mode == "16x16" else 8
    n = len(tile_ids)
    canvas_w = max(1, n * cell + max(0, n - 1) * gap + 2 * pad)
    canvas_h = cell + 2 * pad
    canvas = np.full((canvas_h, canvas_w, 3), 255, dtype=np.uint8)
    empty_8 = np.zeros((8, 8), dtype=np.uint8)

    for i, tid in enumerate(tile_ids):
        x0 = pad + i * (cell + gap)
        y0 = pad
        if mode == "8x8":
            t = tiles[tid] if 0 <= tid < len(tiles) else empty_8
            canvas[y0 : y0 + 8, x0 : x0 + 8] = _to_mono_rgb(
                t, fg_min=fg_min, grayscale=grayscale
            )
        else:
            tl = tiles[tid] if 0 <= tid < len(tiles) else empty_8
            tr = tiles[tid + 1] if 0 <= tid + 1 < len(tiles) else empty_8
            bl = tiles[tid + row_tiles] if 0 <= tid + row_tiles < len(tiles) else empty_8
            br = (
                tiles[tid + row_tiles + 1]
                if 0 <= tid + row_tiles + 1 < len(tiles)
                else empty_8
            )
            block = np.block([[tl, tr], [bl, br]])
            canvas[y0 : y0 + 16, x0 : x0 + 16] = _to_mono_rgb(
                block, fg_min=fg_min, grayscale=grayscale
            )

    img = Image.fromarray(canvas, mode="RGB")
    if scale > 1:
        img = img.resize((img.width * scale, img.height * scale), Image.Resampling.NEAREST)
    return img


def render_tile_sheet(
    tiles: Sequence[np.ndarray],
    *,
    start: int = 0,
    end: int | None = None,
    mode: str = "8x8",
    cols: int | None = None,
    row_tiles: int = 16,
    fg_min: int = 1,
    grayscale: bool = False,
    gap: int = 2,
    scale: int = 3,
    pad: int = 4,
) -> Image.Image:
    """Render a full multi-row contact sheet of 8x8 or 16x16 glyphs."""
    if mode not in ("8x8", "16x16"):
        raise ValueError(f"mode must be '8x8' or '16x16', got {mode!r}")
    if not tiles:
        return Image.new("RGB", (max(1, scale * 16), max(1, scale * 16)), (255, 255, 255))
    last = len(tiles) - 1 if end is None else min(end, len(tiles) - 1)
    cell = 16 if mode == "16x16" else 8
    eff_cols = cols if cols is not None else (8 if mode == "16x16" else 16)

    if mode == "16x16":
        ids: list[int] = []
        row_step = row_tiles * 2
        start_row = (start // row_step) * row_step
        for rbase in range(start_row, last + 1, row_step):
            for c in range(0, row_tiles, 2):
                tid = rbase + c
                if start <= tid <= last:
                    ids.append(tid)
    else:
        ids = list(range(max(0, start), last + 1))

    if not ids:
        return Image.new("RGB", (max(1, scale * 16), max(1, scale * 16)), (255, 255, 255))

    rows = [ids[i : i + eff_cols] for i in range(0, len(ids), eff_cols)]
    row_imgs = [
        render_tile_row(
            tiles,
            row_ids,
            mode=mode,
            row_tiles=row_tiles,
            fg_min=fg_min,
            grayscale=grayscale,
            gap=gap,
            scale=1,
            pad=0,
        )
        for row_ids in rows
    ]
    sheet_w = eff_cols * cell + max(0, eff_cols - 1) * gap + 2 * pad
    sheet_h = len(rows) * cell + max(0, len(rows) - 1) * gap + 2 * pad
    sheet = Image.new("RGB", (sheet_w, sheet_h), (255, 255, 255))
    for r_idx, r_img in enumerate(row_imgs):
        sheet.paste(r_img, (pad, pad + r_idx * (cell + gap)))
    if scale > 1:
        sheet = sheet.resize(
            (sheet.width * scale, sheet.height * scale), Image.Resampling.NEAREST
        )
    return sheet
