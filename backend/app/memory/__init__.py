"""Memory Hooker support modules (Task 2.2).

- :mod:`app.memory.diff` — byte-diffing across RAM snapshots.
- :mod:`app.memory.scan` — Shift-JIS/CP932/ASCII/UTF-8 text scanners.
- :mod:`app.memory.tbl` — ``.tbl`` parser/decoder with control bytes.
"""

from .agent import (
    AgentError,
    AutoHookAgent,
    MemoryHook,
    ProfileStore,
    TOOLS,
)
from .diff import ChangedRegion, diff_chain, diff_regions, match_lengths
from .pointer import PointerMatch, find_script_pointer
from .scan import (
    DEFAULT_ENCODINGS,
    TextHit,
    decode_alicesoft_sjis,
    decode_jis_be,
    decode_jis_le,
    decode_pc98_tvram,
    encode_jis_be,
    encode_jis_le,
    encode_pc98_tvram,
    encode_text,
    scan,
    scan_all,
    scan_encoding,
)
from .solver import (
    SolverMatch,
    char_pattern,
    clean_line,
    find_relative_matches,
    solve_bijection,
)
from .tbl import Tbl, parse_escape, parse_tbl
from .tiles import (
    TILE_BYTES,
    decode_tile_gb_2bpp,
    decode_tile_nes_2bpp,
    decode_tile_snes_4bpp,
    decode_tiles,
    render_tile_row,
    render_tile_sheet,
)

__all__ = [
    "AgentError",
    "AutoHookAgent",
    "ChangedRegion",
    "DEFAULT_ENCODINGS",
    "MemoryHook",
    "PointerMatch",
    "ProfileStore",
    "SolverMatch",
    "TextHit",
    "TOOLS",
    "Tbl",
    "TILE_BYTES",
    "char_pattern",
    "clean_line",
    "decode_alicesoft_sjis",
    "decode_jis_be",
    "decode_jis_le",
    "decode_pc98_tvram",
    "decode_tile_gb_2bpp",
    "decode_tile_nes_2bpp",
    "decode_tile_snes_4bpp",
    "decode_tiles",
    "diff_chain",
    "diff_regions",
    "encode_jis_be",
    "encode_jis_le",
    "encode_pc98_tvram",
    "encode_text",
    "find_relative_matches",
    "find_script_pointer",
    "match_lengths",
    "parse_escape",
    "parse_tbl",
    "render_tile_row",
    "render_tile_sheet",
    "scan",
    "scan_all",
    "scan_encoding",
    "solve_bijection",
]