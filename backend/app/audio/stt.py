"""faster-whisper transcription for the subtitle pipeline (Task 3.2).

Per ``docs/03-ai-pipelines.md`` §3.3: model configurable (default
``large-v3-turbo``), ``language="ja"``, ``vad_filter=False`` (segments
are already gated by Silero VAD), and ``initial_prompt`` seeded with the
game's glossary terms to reduce proper-noun hallucinations.

The underlying ``WhisperModel`` is injectable for offline tests.
"""

from __future__ import annotations

import os
from collections.abc import Iterable

import numpy as np

DEFAULT_MODEL = "kotoba-tech/kotoba-whisper-v2.0-faster"
DEFAULT_LANGUAGE = "ja"


def glossary_prompt(glossary: dict[str, str] | None) -> str | None:
    """Seed string for Whisper's ``initial_prompt`` from glossary keys.

    Uses the source-language terms (character/place names) so Whisper
    biases toward them instead of hallucinating variants.
    """
    if not glossary:
        return None
    terms = [term for term in glossary if term]
    if not terms:
        return None
    return ", ".join(terms)


class WhisperTranscriber:
    """Transcribes 16 kHz mono :class:`~app.audio.vad.SpeechSegment`s."""

    def __init__(
        self,
        model=None,
        model_name: str | None = None,
        device: str = "auto",
        compute_type: str = "int8",
        language: str = DEFAULT_LANGUAGE,
        download_root: str | None = None,
    ) -> None:
        self._model = model
        self.model_name = model_name or os.environ.get("RT_WHISPER_MODEL", DEFAULT_MODEL)
        self.device = device
        self.compute_type = compute_type
        self.language = language
        self.download_root = download_root

    def _get_model(self):
        if self._model is None:
            from faster_whisper import WhisperModel

            self._model = WhisperModel(
                self.model_name,
                device=self.device,
                compute_type=self.compute_type,
                download_root=self.download_root,
            )
        return self._model

    def transcribe(
        self,
        samples: np.ndarray,
        glossary: dict[str, str] | None = None,
    ) -> str:
        """Transcribe one speech segment; returns cleaned text."""
        segments: Iterable = self._get_model().transcribe(
            samples,
            language=self.language,
            vad_filter=False,
            initial_prompt=glossary_prompt(glossary),
        )[0]
        return "".join(seg.text for seg in segments).strip()