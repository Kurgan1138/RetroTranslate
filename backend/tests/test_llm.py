"""Offline tests for the LLM/VLM translator + cache (Task 1.4).

The AsyncOpenAI client is replaced by a fake that records calls and returns
canned chat-completion responses, so the whole two-stage pipeline runs with
no live server.
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.llm import (  # noqa: E402
    LLMConfig,
    TranslationCache,
    Translator,
    TranslatorError,
    extract_json,
)

ROM = "A1B2C3D4"
CFG = LLMConfig(vision_model="qwen4-vl-test", text_model="qwen4-test")


def resp(content: str) -> Any:
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
    )


class FakeClient:
    """Records every chat.completions.create call; pops canned responses."""

    def __init__(self, responses: list[str]) -> None:
        self.calls: list[dict[str, Any]] = []
        self._responses = list(responses)

        completions = self

        class _Completions:
            async def create(self, **kwargs: Any) -> Any:
                completions.calls.append(kwargs)
                if not completions._responses:
                    raise AssertionError("fake client ran out of responses")
                return resp(completions._responses.pop(0))

        self.chat = SimpleNamespace(completions=_Completions())


def crop_image() -> Image.Image:
    return Image.new("RGB", (64, 32), (20, 20, 20))


# ---------------------------------------------------------------------------
# JSON parsing
# ---------------------------------------------------------------------------

def test_extract_json_tolerates_fences_and_prose():
    assert extract_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert extract_json('Sure! {"a": "やあ"} trailing') == {"a": "やあ"}


def test_extract_json_invalid():
    with pytest.raises(TranslatorError):
        extract_json("no json here")
    with pytest.raises(TranslatorError):
        extract_json("{broken")


# ---------------------------------------------------------------------------
# Stages
# ---------------------------------------------------------------------------

def _run(coro):
    import asyncio

    return asyncio.run(coro)


def test_ocr_sends_image_and_parses():
    async def run():
        client = FakeClient(['{"source_text": "勇者よ、よく来た！"}'])
        t = Translator(client, CFG)
        src = await t.ocr(crop_image())
        assert src == "勇者よ、よく来た！"
        call = client.calls[0]
        assert call["model"] == "qwen4-vl-test"
        user = call["messages"][1]["content"]
        assert any(p["type"] == "image_url" for p in user)
        assert user[1]["image_url"]["url"].startswith("data:image/png;base64,")
    _run(run())


def test_ocr_missing_source_text():
    async def run():
        client = FakeClient(['{"other": 1}'])
        t = Translator(client, CFG)
        with pytest.raises(TranslatorError):
            await t.ocr(crop_image())
    _run(run())


def test_ocr_empty_text_returns_none():
    async def run():
        client = FakeClient(['{"source_text": "  "}'])
        t = Translator(client, CFG)
        assert await t.process(crop_image(), rom_hash="H1") is None
        assert len(client.calls) == 1  # translate stage skipped
    _run(run())


def test_translate_prompt_has_glossary_and_context():
    async def run():
        client = FakeClient(['{"translation": "Hero, welcome!", "speaker": "King"}'])
        t = Translator(client, CFG)
        tr, sp = await t.translate(
            "勇者よ", context=["Crono: hello"], glossary={"勇者": "Hero"}
        )
        assert (tr, sp) == ("Hero, welcome!", "King")
        call = client.calls[0]
        assert call["model"] == "qwen4-test"
        user = call["messages"][1]["content"]
        assert "勇者 = Hero" in user
        assert "Crono: hello" in user
        assert "勇者よ" in user
    _run(run())


# ---------------------------------------------------------------------------
# Full pipeline + cache
# ---------------------------------------------------------------------------

def test_process_cache_miss_then_hit(tmp_path):
    async def run():
        cache = TranslationCache(tmp_path / "cache.db")
        client = FakeClient(
            [
                '{"source_text": "勇者よ"}',  # ocr #1
                '{"translation": "Hero!", "speaker": "King"}',  # translate #1
                '{"source_text": "勇者よ"}',  # ocr #2 (cache hit, no translate)
            ]
        )
        t = Translator(client, CFG, cache=cache)

        first = await t.process(crop_image(), rom_hash=ROM)
        assert first.cached is False
        assert first.translation == "Hero!"
        assert len(client.calls) == 2

        second = await t.process(crop_image(), rom_hash=ROM)
        assert second.cached is True
        assert second.translation == "Hero!"
        assert len(client.calls) == 3  # only the OCR call, no translate
        cache.close()
    _run(run())


def test_cache_keyed_per_rom(tmp_path):
    async def run():
        cache = TranslationCache(tmp_path / "cache.db")
        cache.put(ROM, "勇者よ", "Hero!", "King")
        assert cache.get(ROM, "勇者よ") == ("Hero!", "King")
        assert cache.get("OTHERROM", "勇者よ") is None
        cache.put(ROM, "勇者よ", "Hero v2")  # overwrite
        assert cache.get(ROM, "勇者よ") == ("Hero v2", None)
        cache.close()
    _run(run())


def test_cache_persists_across_instances(tmp_path):
    path = tmp_path / "cache.db"
    with TranslationCache(path) as c1:
        c1.put(ROM, "line", "tr")
    with TranslationCache(path) as c2:
        assert c2.get(ROM, "line") == ("tr", None)


def test_cache_clear_per_rom_and_all(tmp_path):
    with TranslationCache(tmp_path / "cache.db") as c:
        c.put(ROM, "a", "A")
        c.put(ROM, "b", "B")
        c.put("OTHER", "x", "X")
        assert len(c) == 3

        assert c.clear(ROM) == 2
        assert c.get(ROM, "a") is None
        assert c.get("OTHER", "x") == ("X", None)

        assert c.clear() == 1
        assert len(c) == 0


def test_cache_normalized_fallback_matches_control_codes(tmp_path):
    with TranslationCache(tmp_path / "cache.db") as c:
        c.put(ROM, "v\nわたし、中居美明日。\n#", "I'm Miasu Nakai.")
        # Exact OCR text without script control codes or newlines still hits!
        assert c.get(ROM, "わたし、中居美明日。") == ("I'm Miasu Nakai.", None)
        assert c.get(ROM, "わたし、\n中居美明日。") == ("I'm Miasu Nakai.", None)
        assert c.get("OTHER", "わたし、中居美明日。") is None


def test_cache_fuzzy_fallback_absorbs_minor_ocr_diffs(tmp_path):
    with TranslationCache(tmp_path / "cache.db") as c:
        c.put(
            ROM,
            "わたし、高校二年生になって「じょクラ」になっちゃったの。「じょクラ」っていうのは、女子ばっかりのクラスのコト。",
            "When I became a second-year, I ended up in an all-girls class.",
        )
        # OCR read クラ->くら and コト->こと (exact & normalized miss, fuzzy >= 0.85 hits!)
        hit = c.get(
            ROM,
            "わたし、高校二年生になって「じょくら」になっちゃったの。「じょくら」っていうのは、女子ばっかりのクラスのこと。",
        )
        assert hit == ("When I became a second-year, I ended up in an all-girls class.", None)
        # Completely different line still misses.
        assert c.get(ROM, "まったく関係のない別のセリフです。") is None


def test_context_window_trims_history():
    async def run():
        client = FakeClient(
            [
                '{"source_text": "a"}', '{"translation": "A1"}',
                '{"source_text": "b"}', '{"translation": "B2"}',
                '{"source_text": "c"}', '{"translation": "C3"}',
                '{"source_text": "d"}', '{"translation": "D4"}',
                '{"translation": "tail"}',  # final translate, context only
            ]
        )
        t = Translator(client, CFG, context_window=2)
        for _ in range(4):
            await t.process(crop_image(), rom_hash=ROM)
        await t.translate("tail")
        user = client.calls[-1]["messages"][1]["content"]
        assert "C3" in user and "D4" in user
        assert "A1" not in user and "B2" not in user
    _run(run())


def test_cache_find_scene_entries_orders_and_prefers_longer(tmp_path: Path):
    db = tmp_path / "scene.db"
    with TranslationCache(db) as c:
        c.put(ROM, "おはよう、今日もいい天気だね。", "Good morning, nice weather today.", None)
        # Shorter overlapping line contained inside the first full box.
        c.put(ROM, "今日もいい天気だね。", "Nice weather today.", None)
        c.put(ROM, "さあ、学校に行こうか。", "Come on, let's head to school.", None)
        c.put(ROM, "別のシーンのセリフだよ。", "Line from another scene.", None)

        scene = "v\nおはよう、今日もいい天気だね。\nさあ、学校に行こうか。#"
        hits = c.find_scene_entries(ROM, scene)
        assert [tr for _, tr, _ in hits] == [
            "Good morning, nice weather today.",
            "Come on, let's head to school.",
        ]


def test_translate_menu_uses_command_prompts_and_caches(tmp_path: Path):
    async def run():
        db = tmp_path / "menu.db"
        with TranslationCache(db) as cache:
            client = FakeClient(
                [
                    '{"source_text": "戻る\\nセーブ\\n持ち物\\n補助機能"}',
                    '{"translation": "Back\\nSave\\nItems\\nSupport", "speaker": null}',
                    '{"source_text": "戻る\\nセーブ\\n持ち物\\n補助機能"}',
                ]
            )
            t = Translator(client, CFG, cache=cache)
            first = await t.translate_menu(crop_image(), rom_hash=ROM)
            assert first is not None
            assert first.cached is False
            assert first.translation == "Back\nSave\nItems\nSupport"
            assert "command/menu" in client.calls[0]["messages"][0]["content"]
            assert "NEVER combine lines" in client.calls[1]["messages"][0]["content"]
            # Second identical menu hits cache without calling Stage 2 translation.
            second = await t.translate_menu(crop_image(), rom_hash=ROM)
            assert second is not None
            assert second.cached is True
            assert second.translation == "Back\nSave\nItems\nSupport"
            assert len(client.calls) == 3

    _run(run())