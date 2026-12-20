"""Streaming Silero VAD segmentation (Task 3.2).

Per ``docs/03-ai-pipelines.md`` §3.2: filter out pure BGM/silence and
buffer speech segments up to a maximum duration (default 8 s, spec says
6–8 s), splitting on a sustained pause (default 400 ms) so subtitles
appear promptly without cutting mid-sentence.

The segmenter is a streaming state machine over 512-sample windows (the
window size Silero expects at 16 kHz). The model is injectable so the
state machine is unit-testable without the real network.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

WINDOW_SAMPLES = 512  # Silero window @ 16 kHz
DEFAULT_THRESHOLD = 0.5
DEFAULT_MIN_SPEECH_MS = 250
DEFAULT_MAX_SPEECH_S = 8.0
DEFAULT_PAUSE_MS = 400
DEFAULT_PAD_MS = 30


@dataclass(frozen=True)
class SpeechSegment:
    """One contiguous speech region: 16 kHz mono float32 samples."""

    samples: np.ndarray
    start_s: float
    end_s: float

    @property
    def duration_s(self) -> float:
        return self.end_s - self.start_s


class SileroVadSegmenter:
    """Feeds 16 kHz mono chunks and emits completed :class:`SpeechSegment`s.

    State machine per 512-sample window:

    * ``prob >= threshold`` → in speech (accumulate windows).
    * ``prob < threshold``  → silence; after *pause_ms* of continuous
      silence the open segment is closed.
    * A segment reaching *max_speech_s* is force-closed.
    * Segments shorter than *min_speech_ms* are dropped.

    *pad_ms* of surrounding audio is prepended/appended to each segment.
    """

    def __init__(
        self,
        model=None,
        threshold: float = DEFAULT_THRESHOLD,
        min_speech_ms: int = DEFAULT_MIN_SPEECH_MS,
        max_speech_s: float = DEFAULT_MAX_SPEECH_S,
        pause_ms: int = DEFAULT_PAUSE_MS,
        pad_ms: int = DEFAULT_PAD_MS,
        sample_rate: int = 16000,
    ) -> None:
        self._model = model
        self.threshold = threshold
        self.min_speech_ms = min_speech_ms
        self.max_speech_s = max_speech_s
        self.pause_ms = pause_ms
        self.pad_ms = pad_ms
        self.sample_rate = sample_rate
        self.reset()

    # -- model -------------------------------------------------------------

    def _get_model(self):
        if self._model is None:
            from silero_vad import load_silero_vad

            self._model = load_silero_vad()
        return self._model

    # -- state -------------------------------------------------------------

    def reset(self) -> None:
        self._pos = 0  # absolute sample index of next window
        self._hist: list[np.ndarray] = []  # windowed history (for padding)
        self._hist_start = 0  # sample index of _hist[0]
        self._parts: list[np.ndarray] = []  # windows in the open segment
        self._seg_start = 0
        self._silence_windows = 0
        self._in_speech = False
        self._pending = np.zeros(0, dtype=np.float32)
        model = self._model
        if model is not None and hasattr(model, "reset_states"):
            model.reset_states()

    # -- API ---------------------------------------------------------------

    def feed(self, chunk: np.ndarray) -> list[SpeechSegment]:
        """Consume *chunk* (16 kHz mono float32); return closed segments."""
        chunk = np.asarray(chunk, dtype=np.float32)
        if self._pending.size:
            chunk = np.concatenate((self._pending, chunk))
        out: list[SpeechSegment] = []
        offset = 0
        while offset + WINDOW_SAMPLES <= chunk.size:
            window = chunk[offset : offset + WINDOW_SAMPLES]
            offset += WINDOW_SAMPLES
            self._hist.append(window)
            prob = self._prob(window)
            if prob >= self.threshold:
                if not self._in_speech:
                    self._in_speech = True
                    self._seg_start = self._pos
                    self._parts = []
                    self._silence_windows = 0
                self._parts.append(window)
                self._silence_windows = 0
            elif self._in_speech:
                self._silence_windows += 1
                pause_s = self.pause_ms / 1000.0
                if self._silence_windows * WINDOW_SAMPLES / self.sample_rate >= pause_s:
                    seg = self._close()
                    if seg is not None:
                        out.append(seg)
            if self._in_speech and (
                (self._pos + WINDOW_SAMPLES - self._seg_start)
                / self.sample_rate
                >= self.max_speech_s
            ):
                seg = self._close()
                if seg is not None:
                    out.append(seg)
            self._pos += WINDOW_SAMPLES
        self._pending = chunk[offset:].copy()
        self._trim_hist()
        return out

    def flush(self) -> list[SpeechSegment]:
        """Close any open segment (end of stream)."""
        if not self._in_speech:
            return []
        seg = self._close()
        return [seg] if seg is not None else []

    # -- internals ---------------------------------------------------------

    def _prob(self, window: np.ndarray) -> float:
        import torch

        model = self._get_model()
        return float(model(torch.from_numpy(window), self.sample_rate).item())

    def _close(self) -> SpeechSegment | None:
        self._in_speech = False
        parts = self._parts
        self._parts = []
        self._silence_windows = 0
        if not parts:
            return None
        rate = self.sample_rate
        start = self._seg_start
        body = np.concatenate(parts)
        if body.size * 1000 / rate < self.min_speech_ms:
            return None
        end = start + body.size
        pad = int(self.pad_ms / 1000.0 * rate)
        head = self._slice(start - pad, start)
        tail = self._slice(end, end + pad)
        samples = np.concatenate((head, body, tail)).astype(np.float32)
        return SpeechSegment(samples, start / rate, (start + samples.size) / rate)

    def _slice(self, lo: int, hi: int) -> np.ndarray:
        """Samples in [lo, hi) from the retained window history."""
        if hi <= lo:
            return np.zeros(0, dtype=np.float32)
        lo = max(lo, self._hist_start)
        out: list[np.ndarray] = []
        cursor = self._hist_start
        for win in self._hist:
            w_end = cursor + win.size
            if w_end <= lo:
                cursor = w_end
                continue
            if cursor >= hi:
                break
            a = max(0, lo - cursor)
            b = min(win.size, hi - cursor)
            out.append(win[a:b])
            cursor = w_end
        if not out:
            return np.zeros(0, dtype=np.float32)
        return np.concatenate(out)

    def _trim_hist(self) -> None:
        """Drop history older than the open segment's padding window."""
        keep_from = (
            self._seg_start - self.pad_ms / 1000.0 * self.sample_rate
            if self._in_speech
            else self._pos
        )
        while self._hist and self._hist_start + self._hist[0].size <= keep_from:
            self._hist_start += self._hist[0].size
            self._hist.pop(0)