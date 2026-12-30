"""Offline unit tests for backend/batch_translate.py."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "backend"))

from app.llm import LLMConfig, TranslationCache  # noqa: E402
from app.memory import encode_jis_le  # noqa: E402
from batch_translate import (  # noqa: E402
    decode_script_bytes,
    run_batch,
    split_lines,
    translate_batch,
)


class FakeBatchClient:
    def __init__(self, reply: dict[str, Any]) -> None:
        self.calls: list[dict[str, Any]] = []
        self._reply = json.dumps(reply, ensure_ascii=False)
        outer = self

        class _Completions:
            async def create(self, **kwargs: Any) -> Any:
                outer.calls.append(kwargs)
                return SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            message=SimpleNamespace(content=outer._reply)
                        )
                    ]
                )

        self.chat = SimpleNamespace(completions=_Completions())


def test_decode_and_split_jis_le_lines():
    raw = (
        encode_jis_le("v")
        + b"\x00"
        + encode_jis_le("こんにちは#")
        + b"\x00"
        + encode_jis_le("!")
        + b"\x00"
        + encode_jis_le("お元気ですか")
        + b"\x00"
    )
    text = decode_script_bytes(raw, "jis_le")
    lines = split_lines(text)
    assert lines == ["こんにちは", "お元気ですか"]
    assert split_lines(text, group=2) == ["こんにちは\nお元気ですか"]


def test_split_lines_group_wrapped():
    # Wrapped 3-line box followed by a 1-line box, then a 5-line run capped at 4.
    text = "\n".join(
        [
            "あ" * 35,
            "い" * 36,
            "う" * 10 + "。",
            "え" * 12 + "！",
            "お" * 35,
            "か" * 35,
            "き" * 35,
            "く" * 35,
            "け" * 8 + "。",
        ]
    )
    grouped = split_lines(text, group_wrapped=True, wrap_width=34, max_group=4)
    assert len(grouped) == 4
    assert grouped[0] == "\n".join(["あ" * 35, "い" * 36, "う" * 10 + "。"])
    assert grouped[1] == "え" * 12 + "！"
    assert grouped[2] == "\n".join(["お" * 35, "か" * 35, "き" * 35, "く" * 35])
    assert grouped[3] == "け" * 8 + "。"


def test_split_lines_group_wrapped_continues_on_full_width_sentence_end():
    text = "\n".join(["あ" * 34 + "。", "い" * 10 + "。"])
    assert split_lines(text, group_wrapped=True, wrap_width=34, max_group=4) == [
        "あ" * 34 + "。\n" + "い" * 10 + "。"
    ]


def test_translate_batch_returns_aligned_lines():
    async def run():
        client = FakeBatchClient({"translations": {"0": "Hello", "1": "How are you?"}})
        cfg = LLMConfig(text_model="test-model")
        out = await translate_batch(
            client,
            cfg,
            ["こんにちは", "お元気ですか"],
            context=["Previous line"],
            glossary={"勇者": "Hero"},
            custom_prompt="Keep it casual.",
        )
        assert out == ["Hello", "How are you?"]
        prompt = client.calls[0]["messages"][1]["content"]
        assert "Previous line" in prompt
        assert "勇者 = Hero" in prompt
        assert "Keep it casual." in prompt

    asyncio.run(run())


def test_run_batch_dry_run(tmp_path: Path):
    script = tmp_path / "scene.s"
    script.write_bytes(encode_jis_le("テスト一") + b"\x00" + encode_jis_le("テスト二") + b"\x00")
    args = SimpleNamespace(
        files=[str(script)],
        rom_hash="TESTROM",
        encoding="jis_le",
        db=str(tmp_path / "cache.db"),
        batch_size=10,
        group=1,
        min_len=2,
        limit=None,
        prompt=None,
        resume=False,
        dry_run=True,
    )
    assert asyncio.run(run_batch(args)) == 0
    assert not (tmp_path / "cache.db").exists()


def test_cache_integration_roundtrip(tmp_path: Path):
    db = tmp_path / "translations.db"
    with TranslationCache(db) as c:
        c.put("TESTROM", "テスト一", "Test one", None)
        assert c.get("TESTROM", "テスト一") == ("Test one", None)
