"""Unit tests for backend/app/memory (Task 2.2).

Covers the snapshot byte-differ, the standard-encoding scanners, and the
.tbl parser/decoder (escapes, comments, control bytes, end bytes, scoring).
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.memory.diff import ChangedRegion, diff_chain, diff_regions, match_lengths
from app.memory.scan import TextHit, encode_text, scan, scan_all, scan_encoding
from app.memory.tbl import Tbl, parse_escape, parse_tbl

SJIS_TEXT = "勇者よ、よく来た！"


# ---------------------------------------------------------------------------
# diff.py
# ---------------------------------------------------------------------------

def test_diff_regions_identical():
    data = bytes(range(256)) * 40
    assert diff_regions(data, data) == []


def test_diff_regions_single_byte():
    a = b"\x00" * 100
    b = b"\x00" * 50 + b"\xFF" + b"\x00" * 49
    assert diff_regions(a, b) == [ChangedRegion(50, 1)]


def test_diff_regions_multiple_runs():
    a = b"\x00" * 200
    b = bytearray(a)
    b[10:14] = b"ABCD"
    b[100] = 0x01
    b[199] = 0x7F
    assert diff_regions(a, bytes(b)) == [
        ChangedRegion(10, 4),
        ChangedRegion(100, 1),
        ChangedRegion(199, 1),
    ]


def test_diff_regions_skips_unchanged_blocks():
    # 1 MiB of identical data with a change near the very end: block skipping
    # must still find it.
    a = b"\x00" * (1024 * 1024)
    b = bytearray(a)
    b[-5:] = b"END!!"
    assert diff_regions(a, bytes(b)) == [ChangedRegion(len(a) - 5, 5)]


def test_diff_regions_length_mismatch_raises():
    with pytest.raises(ValueError, match="differ in length"):
        diff_regions(b"\x00" * 10, b"\x00" * 11)


def test_diff_chain_unions_and_merges():
    base = b"\x00" * 64
    s1 = bytearray(base)
    s2 = bytearray(base)
    s3 = bytearray(base)
    s1[8:12] = b"AAAA"          # changes at 8..11
    s2[10:14] = b"BBBB"         # overlaps s1's range
    s3[40:44] = b"CCCC"         # separate range
    regions = diff_chain([bytes(s1), bytes(s2), bytes(s3)])
    assert regions == [ChangedRegion(8, 6), ChangedRegion(40, 4)]


def test_diff_chain_gap_merging():
    base = b"\x00" * 64
    s1 = bytearray(base)
    s2 = bytearray(base)
    s1[10] = 1
    s2[20] = 2  # 9 bytes apart
    assert diff_chain([bytes(s1), bytes(s2)], gap=0) == [
        ChangedRegion(10, 1),
        ChangedRegion(20, 1),
    ]
    assert diff_chain([bytes(s1), bytes(s2)], gap=16) == [ChangedRegion(10, 11)]


def test_diff_chain_single_snapshot():
    assert diff_chain([b"\x00" * 8]) == []


def test_match_lengths_filters():
    regions = [ChangedRegion(0, 12), ChangedRegion(100, 64), ChangedRegion(200, 5)]
    assert match_lengths(regions, [10, 14], tolerance=4) == [ChangedRegion(0, 12)]
    assert match_lengths(regions, [64], tolerance=0) == [ChangedRegion(100, 64)]


# ---------------------------------------------------------------------------
# scan.py
# ---------------------------------------------------------------------------

def test_scan_all_finds_shift_jis():
    needle = SJIS_TEXT.encode("shift_jis")
    data = b"\x00" * 100 + needle + b"\x00" * 50
    hits = scan_all(data, SJIS_TEXT)
    assert TextHit("shift_jis", 100) in hits


def test_scan_all_finds_ascii_and_utf8():
    data = b"HELLO world " + "やあ".encode("utf-8")
    # Pure-ASCII text encodes identically under shift_jis/ascii; the needle
    # dedup reports it under the first encoding tried.
    hits = scan_all(data, "HELLO")
    assert hits and hits[0].offset == 0
    assert scan_encoding(data, "HELLO", "ascii") == [0]
    hits = scan_all(data, "やあ")
    assert any(h.encoding == "utf-8" and h.offset == 12 for h in hits)


def test_scan_all_no_duplicate_encoding_hits():
    # Shift-JIS and CP932 produce identical bytes for common text: report once.
    needle = SJIS_TEXT.encode("shift_jis")
    data = needle + b"\x00"
    hits = scan_all(data, SJIS_TEXT)
    assert [h.encoding for h in hits] == ["shift_jis"]


def test_scan_all_unencodable_text_skipped():
    data = "🎮".encode("utf-8") + b"\x00"
    hits = scan_all(data, "🎮")
    assert [(h.encoding, h.offset) for h in hits] == [("utf-8", 0)]


def test_scan_encoding_not_found():
    assert scan_encoding(b"\x00" * 32, "ABC", "ascii") == []


def test_scan_overlapping_matches():
    assert scan(b"AAAA", b"AA") == [0, 1, 2]


def test_encode_text_cp932_fallback():
    # U+FF02 is encodable by CP932 but not by base Shift-JIS.
    text = "＂"
    assert encode_text(text, "shift_jis") == text.encode("cp932")


# ---------------------------------------------------------------------------
# tbl.py
# ---------------------------------------------------------------------------

TBL_SRC = """\
# game dialogue table
C0=あ
C1=い
C2=う
FE=\\n
FF=
01=\\x0D
44=x
44=y
// comment line
"""


def test_parse_escape():
    assert parse_escape("a\\nb") == "a\nb"
    assert parse_escape("\\t\\\\\\0") == "\t\\\0"
    assert parse_escape("\\x41\\xFF") == "A\u00ff"
    assert parse_escape("\\q") == "\\q"  # unknown escape passes through


def test_parse_tbl_basic():
    m = parse_tbl(TBL_SRC)
    assert m[0xC0] == "あ"
    assert m[0xFE] == "\n"
    assert m[0xFF] == ""
    assert m[0x01] == "\r"
    assert m[0x44] == "y"  # last duplicate wins


def test_parse_tbl_invalid_line_raises():
    with pytest.raises(ValueError, match="expected 'HH=string'"):
        parse_tbl("C0=あ\nnot-a-mapping\n")


def test_tbl_decode_with_control_and_end_bytes():
    tbl = Tbl.from_text(TBL_SRC, end_bytes=[0x00])
    data = bytes([0xC0, 0xC1, 0xFE, 0xC2, 0x00, 0xC0])
    assert tbl.decode(data) == "あい\nう"


def test_tbl_decode_unknown_skip_vs_replace():
    tbl = Tbl.from_text(TBL_SRC)
    assert tbl.decode(bytes([0xC0, 0x99, 0xC1])) == "あい"  # skip by default
    tbl2 = Tbl.from_text(TBL_SRC, unknown="?")
    assert tbl2.decode(bytes([0xC0, 0x99, 0xC1])) == "あ?い"


def test_tbl_decode_max_chars():
    tbl = Tbl.from_text(TBL_SRC)
    data = bytes([0xC0] * 100)
    assert tbl.decode(data, max_chars=3) == "あああ"


def test_tbl_find():
    # end_bytes stops the decode at the NUL padding, so only the real buffer
    # offset matches (unknown bytes are otherwise skipped over).
    tbl = Tbl.from_text(TBL_SRC, end_bytes=[0x00])
    data = b"\x00" * 20 + bytes([0xC0, 0xC1, 0xC2]) + b"\x00" * 20
    assert tbl.find(data, "あい") == [20]


def test_tbl_score():
    tbl = Tbl.from_text(TBL_SRC)
    good = bytes([0xC0, 0xC1, 0xC2])
    bad = bytes([0xC1, 0xC0, 0xC2])
    assert tbl.score(good, "あいう") == 1.0
    assert tbl.score(bad, "あいう") == pytest.approx(0.0)
    assert tbl.score(bad, "いうあ") == pytest.approx(1 / 3)


def test_tbl_encode_roundtrip():
    tbl = Tbl.from_text(TBL_SRC, control={0xFE: "\n"})
    text = "あい\nう"
    assert tbl.decode(tbl.encode(text)) == text


def test_tbl_encode_strict_raises():
    tbl = Tbl.from_text(TBL_SRC)
    with pytest.raises(KeyError):
        tbl.encode("あz")
    assert tbl.encode("あz", strict=False) == bytes([0xC0])


def test_tbl_decode_tile16_snes_action_pachio():
    import struct

    tbl = Tbl.from_text(
        """
        # 16x16 SNES tile IDs (low 10 bits)
        080=あ
        10E=り
        280=が
        """
    )
    # Build a 64-byte top tile row: あ(0x2480), り(0x250E), が(0x2680)
    buf = bytearray(64)
    struct.pack_into("<HH", buf, 0, 0x2480, 0x2481)
    struct.pack_into("<HH", buf, 4, 0x250E, 0x250F)
    struct.pack_into("<HH", buf, 8, 0x2680, 0x2681)
    assert tbl.decode_tile16(bytes(buf)) == "ありが"


def test_tbl_from_file(tmp_path):
    p = tmp_path / "game.tbl"
    p.write_text(TBL_SRC, encoding="utf-8")
    tbl = Tbl.from_file(p, end_bytes=[0x00])
    assert tbl.decode(bytes([0xC0, 0x00])) == "あ"


def test_pc98_tvram_encode_decode_and_scan():
    from app.memory import decode_pc98_tvram, encode_pc98_tvram

    # 'あ' = JIS 0x24 0x22 -> left [0x04, 0x22], right [0x84, 0x22]
    assert encode_pc98_tvram("あ") == bytes([0x04, 0x22, 0x84, 0x22])

    line = "わたし、中居美明日。"
    raw = encode_pc98_tvram(line)
    assert decode_pc98_tvram(raw) == line

    mixed = "PC98テスト!"
    assert decode_pc98_tvram(encode_pc98_tvram(mixed)) == mixed

    buf = b"\x00" * 128 + raw + b"\x00" * 64
    hits = scan_all(buf, "中居美明日")
    assert any(h.encoding == "pc98_tvram" and h.offset == 128 + len(encode_pc98_tvram("わたし、")) for h in hits)


def test_jis_le_and_jis_be_encode_decode_and_scan():
    from app.memory import decode_jis_be, decode_jis_le, encode_jis_be, encode_jis_le

    # Real DT001.S header bytes for '　わたし、中居'
    raw_dt = bytes.fromhex("21216f243f243724222166436f35")
    assert decode_jis_le(raw_dt) == "わたし、中居"
    assert encode_jis_le("　わたし、中居") == raw_dt

    buf_le = b"\x00" * 64 + raw_dt + b"\x00" * 32
    hits_le = scan_all(buf_le, "わたし、中居")
    assert any(h.encoding == "jis_le" and h.offset == 66 for h in hits_le)

    raw_be = encode_jis_be("中居美明日")
    assert decode_jis_be(raw_be) == "中居美明日"
    buf_be = b"\x00" * 40 + raw_be + b"\x00" * 16
    hits_be = scan_all(buf_be, "中居美明日")
    assert any(h.encoding == "jis_be" and h.offset == 40 for h in hits_be)


def test_decode_alicesoft_sjis_hybrid():
    from app.memory import decode_alicesoft_sjis

    # Real Prostudent G (AliceSoft System 2/3) bytes from MainRAM:0x01A1F8
    raw = bytes.fromhex(
        "41BCB6BCA5A5BFDDC5C982AABABAC695FAD88D9ECFDAD98CB488F682C5B1D9CA82B8C5B2"
        "52D6C5A5A5A5A5A5"
    )
    decoded = decode_alicesoft_sjis(raw)
    assert decoded == "\nしかし・・そんなのがここに放り込まれる原因であるはずない\nよな・・・・・"