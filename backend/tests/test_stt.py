"""Offline tests for the Silero VAD + faster-whisper pipeline (Task 3.2).

Both the VAD model and the Whisper model are injected as fakes, so the
segmentation state machine, glossary prompting, and the async pipeline
are all tested without network or model downloads.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.audio import (  # noqa: E402
    SileroVadSegmenter,
    SttPipeline,
    WhisperTranscriber,
    glossary_prompt,
)

RATE = 16000
WINDOW = 512


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------


class FakeVadModel:
    """Returns a scripted speech probability per 512-sample window."""

    def __init__(self, probs: list[float]) -> None:
        self.probs = probs
        self.i = 0
        self.resets = 0

    def reset_states(self) -> None:
        self.resets += 1

    def __call__(self, chunk, rate):
        p = self.probs[min(self.i, len(self.probs) - 1)]
        self.i += 1
        return torch.tensor(p)


class FakeWhisper:
    def __init__(self, text: str = "勇者よ、よく来た！") -> None:
        self.text = text
        self.calls: list[tuple[int, dict]] = []

    def transcribe(self, audio, **kw):
        self.calls.append((int(np.asarray(audio).size), kw))
        seg = type("Seg", (), {"text": self.text})()
        return [seg], None


def segmenter(probs: list[float], **kw) -> SileroVadSegmenter:
    kw.setdefault("max_speech_s", 8.0)
    return SileroVadSegmenter(model=FakeVadModel(probs), **kw)


def feed(segmenter: SileroVadSegmenter, probs_windows: int) -> list:
    """Feed *probs_windows* windows of silence-free noise as one chunk."""
    chunk = np.full(probs_windows * WINDOW, 0.1, dtype=np.float32)
    return segmenter.feed(chunk)


# ---------------------------------------------------------------------------
# VAD segmenter
# ---------------------------------------------------------------------------


def test_speech_surrounded_by_silence_emits_one_segment() -> None:
    seg = segmenter([0.0] * 5 + [0.9] * 10 + [0.0] * 20)
    out = feed(seg, 35)
    assert len(out) == 1
    s = out[0]
    # Speech started at window 5 -> 5*512/16000 = 0.16 s
    assert abs(s.start_s - 0.16) < 0.05
    # Body is 10 windows = 0.32 s, plus padding on both sides.
    assert s.duration_s > 0.32
    assert s.samples.dtype == np.float32


def test_min_speech_duration_drops_blips() -> None:
    seg = segmenter([0.0] * 3 + [0.9] * 3 + [0.0] * 20)  # 96 ms of speech
    assert feed(seg, 26) == []


def test_max_speech_forces_split() -> None:
    seg = segmenter([0.9] * 400, max_speech_s=1.0)  # 16 windows per segment
    out = feed(seg, 400)
    assert len(out) >= 2
    for s in out:
        assert s.duration_s <= 1.0 + 0.2  # max + padding tolerance


def test_pause_threshold_splits_segments() -> None:
    # 10 speech, 13 silence windows (> 400 ms at 512/16000), 10 more speech.
    seg = segmenter([0.9] * 10 + [0.0] * 13 + [0.9] * 10, pause_ms=400)
    out = feed(seg, 33)
    assert len(out) == 1  # first segment closed by the pause
    out += seg.flush()  # second segment closed at end of stream
    assert len(out) == 2


def test_flush_closes_open_segment() -> None:
    seg = segmenter([0.9] * 10)
    feed(seg, 10)
    out = seg.flush()
    assert len(out) == 1
    assert out[0].duration_s > 0.2


def test_reset_clears_state() -> None:
    model = FakeVadModel([0.9] * 10)
    seg = SileroVadSegmenter(model=model)
    feed(seg, 5)
    seg.reset()
    # __init__ resets once, the explicit reset() resets again.
    assert model.resets == 2
    assert seg.flush() == []


# ---------------------------------------------------------------------------
# Glossary prompt + transcriber
# ---------------------------------------------------------------------------


def test_glossary_prompt_joins_source_terms() -> None:
    p = glossary_prompt({"ロト": "Loto", "勇者": "Hero"})
    assert p is not None
    assert "ロト" in p and "勇者" in p
    assert glossary_prompt({}) is None
    assert glossary_prompt(None) is None


def test_transcriber_passes_spec_kwargs() -> None:
    whisper = FakeWhisper()
    t = WhisperTranscriber(model=whisper)
    text = t.transcribe(np.zeros(1600, np.float32), glossary={"ロト": "Loto"})
    assert text == "勇者よ、よく来た！"
    size, kw = whisper.calls[0]
    assert size == 1600
    assert kw["language"] == "ja"
    assert kw["vad_filter"] is False
    assert "ロト" in kw["initial_prompt"]


# ---------------------------------------------------------------------------
# End-to-end pipeline
# ---------------------------------------------------------------------------


async def _collect(pipeline: SttPipeline, chunks) -> list:
    return [line async for line in pipeline.run(chunks)]


def test_pipeline_emits_subtitle_lines() -> None:
    model = FakeVadModel([0.0] * 5 + [0.9] * 10 + [0.0] * 20)
    seg = SileroVadSegmenter(model=model)
    whisper = FakeWhisper()
    pipe = SttPipeline(seg, WhisperTranscriber(model=whisper),
                       glossary={"勇者": "Hero"})

    silence = np.zeros(5 * WINDOW, np.float32)
    speech = np.full(10 * WINDOW, 0.2, np.float32)
    tail = np.zeros(20 * WINDOW, np.float32)

    async def chunks():
        yield silence
        yield speech
        yield tail

    lines = __import__("asyncio").run(_collect(pipe, chunks()))
    assert len(lines) == 1
    assert lines[0].text == "勇者よ、よく来た！"
    assert lines[0].start_s >= 0.0
    assert whisper.calls[0][1]["initial_prompt"] == "勇者"