"""Unit tests for probe_tbl .tbl load/merge helpers."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "backend"))

from probe_tbl import _load_existing_tbl, _save_tbl  # noqa: E402


def test_save_tbl_overwrite(tmp_path: Path) -> None:
    tbl = tmp_path / "game.tbl"
    tbl.write_text("080=あ\n380=無\n", encoding="utf-8")

    total = _save_tbl(tbl, {0x0C2: "つ"}, width=3, merge=False)

    assert total == 1
    assert tbl.read_text(encoding="utf-8") == "0C2=つ\n"


def test_save_tbl_merge_preserves_and_updates(tmp_path: Path) -> None:
    tbl = tmp_path / "game.tbl"
    tbl.write_text("# comment\n080=あ\n0C2=っ\n380=無\n", encoding="utf-8")

    total = _save_tbl(tbl, {0x0C2: "つ", 0x328: "ベ"}, width=3, merge=True)

    assert total == 4
    assert tbl.read_text(encoding="utf-8") == "080=あ\n0C2=つ\n328=ベ\n380=無\n"


def test_load_existing_tbl_missing_and_invalid(tmp_path: Path) -> None:
    missing = tmp_path / "missing.tbl"
    assert _load_existing_tbl(missing) == {}

    tbl = tmp_path / "dirty.tbl"
    tbl.write_text("# header\n\nXYZ=x\n0A0=\n0A2=こ\n", encoding="utf-8")
    assert _load_existing_tbl(tbl) == {0x0A2: "こ"}
