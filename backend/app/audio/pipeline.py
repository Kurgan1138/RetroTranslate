"""Capture -> Silero VAD -> faster-whisper pipeline (Task 3.2).

Consumes 16 kHz mono chunks from :class:`~app.audio.capture.ProcessAudioCapture`,
segments speech with :class:`~app.audio.vad.SileroVadSegmenter`, and
transcribes each segment with :class:`~app.audio.stt.WhisperTranscriber`,
emitting :class:`SubtitleLine`s. Task 3.3 will route these through the
translator and out over the WebSocket hub.

Transcription runs in a worker thread (``asyncio.to_thread``) so the
async consumer is never blocked by the model.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator
from dataclasses import dataclass

import numpy as np

from .stt import WhisperTranscriber
from .vad import SpeechSegment, SileroVadSegmenter

logger = logging.getLogger("retrotranslate.audio.pipeline")


@dataclass(frozen=True)
class SubtitleLine:
    """A transcribed speech segment, ready for translation (Task 3.3)."""

    text: str
    start_s: float
    end_s: float


class SttPipeline:
    def __init__(
        self,
        segmenter: SileroVadSegmenter,
        transcriber: WhisperTranscriber,
        glossary: dict[str, str] | None = None,
    ) -> None:
        self.segmenter = segmenter
        self.transcriber = transcriber
        # Live reference: the hub mutates session.glossary in place.
        self.glossary = glossary if glossary is not None else {}

    async def run(
        self, chunks: AsyncIterator[np.ndarray]
    ) -> AsyncIterator[SubtitleLine]:
        """Consume capture chunks; yield transcripts as segments complete."""
        seen = 0
        peak = 0.0
        async for chunk in chunks:
            seen += 1
            cpeak = float(np.abs(chunk).max()) if chunk.size else 0.0
            if cpeak > peak:
                peak = cpeak
            if seen % 30 == 0:  # ~every 3s at 100ms chunks
                logger.info("STT audio level (3s peak=%.4f, chunks=%d)", peak, seen)
                peak = 0.0
            for segment in self.segmenter.feed(chunk):
                logger.info("STT VAD segment: %.2fs", segment.duration_s)
                line = await self._transcribe(segment)
                if line is not None:
                    yield line
        for segment in self.segmenter.flush():
            line = await self._transcribe(segment)
            if line is not None:
                yield line

    async def _transcribe(self, segment: SpeechSegment) -> SubtitleLine | None:
        text = await asyncio.to_thread(
            self.transcriber.transcribe, segment.samples, self.glossary
        )
        if not text:
            return None
        return SubtitleLine(text, segment.start_s, segment.end_s)