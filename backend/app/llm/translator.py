"""Two-stage LLM/VLM dialogue translator with caching (Task 1.4).

Per ``docs/03-ai-pipelines.md`` §1 (Context-Aware Mode):

1. **Stage 1 (VLM):** Qwen4-VL extracts exact ``source_text`` from the
   cropped, upscaled dialogue image.
2. **Cache check:** exact ``(rom_hash, source_text)`` hit = instant response.
3. **Stage 2 (text LLM):** Qwen4 translates with a rolling context window of
   recent lines plus the per-game glossary.

Results are stored in the SQLite :class:`~app.llm.cache.TranslationCache`.
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections import deque
from dataclasses import dataclass
from typing import Any

from PIL import Image

from ..vision.preprocess import to_data_url
from .cache import TranslationCache
from .client import LLMConfig

logger = logging.getLogger("retrotranslate.llm")

#: Rolling context window size (spec: last 5-10 dialogue lines).
DEFAULT_CONTEXT_WINDOW = 8


class TranslatorError(Exception):
    """Raised when the LLM response cannot be parsed or the call fails."""


@dataclass(frozen=True)
class DialogueTranslation:
    source_text: str
    speaker: str | None
    translation: str
    cached: bool


def extract_json(text: str) -> dict[str, Any]:
    """Parse the first JSON object in *text*, tolerating ``` fences/prose/<think>."""
    s = text.strip()
    if "</think>" in s:
        s = s.split("</think>", 1)[1].strip()
    if s.startswith("```"):
        s = s.split("\n", 1)[1] if "\n" in s else s[3:]
        if s.rstrip().endswith("```"):
            s = s.rstrip()[:-3]
    start, end = s.find("{"), s.rfind("}")
    if start == -1 or end <= start:
        preview = text[:160] + ("..." if len(text) > 160 else "")
        raise TranslatorError(f"no JSON object in LLM response: {preview!r}")
    try:
        obj = json.loads(s[start : end + 1])
    except json.JSONDecodeError as exc:
        raise TranslatorError(f"invalid JSON in LLM response: {exc}") from exc
    if not isinstance(obj, dict):
        raise TranslatorError(f"LLM response is not a JSON object: {obj!r}")
    return obj


OCR_SYSTEM = (
    "You are a retro-game OCR engine for Japanese dialogue boxes. "
    "Transcribe the visible text exactly, preserving punctuation and line "
    "breaks. Text may be colored or sit over a semi-transparent box; ignore "
    "background scenery, graphics, borders, and UI chrome. "
    'Respond with ONLY a JSON object: {"source_text": "..."}'
)

MENU_OCR_SYSTEM = (
    "You are a retro-game menu OCR engine for Japanese command/menu boxes. "
    "List EVERY visible menu option or command on its own separate line in "
    "top-to-bottom order. Ignore highlight boxes, cursors, arrows, borders, "
    "and background graphics. Never join two commands onto the same line. "
    'Respond with ONLY a JSON object: {"source_text": "cmd1\\ncmd2\\n..."}'
)

MENU_TRANSLATE_SYSTEM = (
    "You are a retro-game UI translator. Translate each line of the given "
    "Japanese command/menu list independently into a concise English UI label "
    "(1-3 words per line). Keep the EXACT same number of lines and order, "
    "separated by \\n. NEVER combine lines into a sentence. Use the glossary "
    "for terms. "
    'Respond with ONLY a JSON object: {"translation": "Label 1\\nLabel 2\\n...", "speaker": null}'
)

TRANSLATE_SYSTEM = (
    "You are a retro-game translator. Translate the given Japanese dialogue "
    "line into natural English, keeping tone, accuracy, and brevity. Use the "
    "glossary for names and the recent context for continuity. Only set "
    "speaker when a character name or speaker prefix is explicitly present in "
    "the line; otherwise set speaker to null. "
    'Respond with ONLY a JSON object: {"translation": "...", "speaker": "..."}'
)


class Translator:
    """OCR -> cache -> translate pipeline over an OpenAI-compatible server."""

    def __init__(
        self,
        client: Any,
        cfg: LLMConfig,
        *,
        cache: TranslationCache | None = None,
        context_window: int = DEFAULT_CONTEXT_WINDOW,
    ) -> None:
        if context_window < 1:
            raise ValueError(f"context_window must be >= 1, got {context_window}")
        self._client = client
        self._cfg = cfg
        self._cache = cache
        self._window = context_window
        self._history: deque[str] = deque(maxlen=context_window)

    # -- stages -------------------------------------------------------------

    async def ocr(self, image: Image.Image, *, system_prompt: str = OCR_SYSTEM) -> str:
        """Stage 1: VLM extracts exact source text from a cropped image."""
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Transcribe the dialogue in this image."},
                    {"type": "image_url", "image_url": {"url": to_data_url(image)}},
                ],
            },
        ]
        resp = await self._client.chat.completions.create(
            model=self._cfg.vision_model,
            messages=messages,
            temperature=0.1,
            max_tokens=512,
            extra_body=self._cfg.extra_body or None,
        )
        obj = extract_json(resp.choices[0].message.content)
        src = obj.get("source_text")
        if not isinstance(src, str):
            raise TranslatorError(f"OCR response missing source_text: {obj!r}")
        return src.strip()

    async def translate(
        self,
        source_text: str,
        *,
        context: list[str] | None = None,
        glossary: dict[str, str] | None = None,
        custom_prompt: str | None = None,
        system_prompt: str = TRANSLATE_SYSTEM,
    ) -> tuple[str, str | None]:
        """Stage 2: text LLM translation with context + glossary."""
        ctx = context if context is not None else list(self._history)
        lines = "\n".join(f"- {c}" for c in ctx[-self._window :]) or "(none)"
        gl = "\n".join(f"{k} = {v}" for k, v in (glossary or {}).items()) or "(none)"
        extra = f"\n\nAdditional instructions:\n{custom_prompt.strip()}" if custom_prompt and custom_prompt.strip() else ""
        user = (
            f"Recent dialogue context:\n{lines}\n\n"
            f"Glossary:\n{gl}{extra}\n\n"
            f"Line to translate:\n{source_text}"
        )
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user},
        ]
        resp = await self._client.chat.completions.create(
            model=self._cfg.text_model,
            messages=messages,
            temperature=0.1,
            max_tokens=512,
            extra_body=self._cfg.extra_body or None,
        )
        obj = extract_json(resp.choices[0].message.content)
        tr = obj.get("translation")
        if not isinstance(tr, str) or not tr:
            raise TranslatorError(f"translation response missing translation: {obj!r}")
        speaker = obj.get("speaker")
        return tr, (speaker if isinstance(speaker, str) else None)

    # -- full pipeline --------------------------------------------------------

    async def process(
        self,
        image: Image.Image,
        *,
        rom_hash: str,
        glossary: dict[str, str] | None = None,
        custom_prompt: str | None = None,
    ) -> DialogueTranslation | None:
        """OCR -> cache -> translate, returning None if no text is visible."""
        source_text = await self.ocr(image)
        if not source_text:
            return None

        if self._cache is not None:
            hit = await asyncio.to_thread(self._cache.get, rom_hash, source_text)
            if hit is not None:
                logger.debug("cache hit for %r", source_text)
                return DialogueTranslation(
                    source_text=source_text,
                    speaker=hit[1],
                    translation=hit[0],
                    cached=True,
                )

        translation, speaker = await self.translate(
            source_text, glossary=glossary, custom_prompt=custom_prompt
        )
        if self._cache is not None:
            await asyncio.to_thread(
                self._cache.put, rom_hash, source_text, translation, speaker
            )
        self._history.append(translation)
        return DialogueTranslation(
            source_text=source_text,
            speaker=speaker,
            translation=translation,
            cached=False,
        )

    async def translate_menu(
        self,
        image: Image.Image,
        *,
        rom_hash: str,
        glossary: dict[str, str] | None = None,
        custom_prompt: str | None = None,
    ) -> DialogueTranslation | None:
        """One-shot OCR -> cache -> command-list translation (never merges lines)."""
        source_text = await self.ocr(image, system_prompt=MENU_OCR_SYSTEM)
        if not source_text:
            return None

        cache_key = f"menu:{source_text}"
        if self._cache is not None:
            hit = await asyncio.to_thread(self._cache.get, rom_hash, cache_key)
            if hit is not None:
                return DialogueTranslation(
                    source_text=source_text,
                    speaker=None,
                    translation=hit[0],
                    cached=True,
                )

        translation, _ = await self.translate(
            source_text,
            context=[],
            glossary=glossary,
            custom_prompt=custom_prompt,
            system_prompt=MENU_TRANSLATE_SYSTEM,
        )
        if self._cache is not None:
            await asyncio.to_thread(
                self._cache.put, rom_hash, cache_key, translation, None
            )
        return DialogueTranslation(
            source_text=source_text,
            speaker=None,
            translation=translation,
            cached=False,
        )