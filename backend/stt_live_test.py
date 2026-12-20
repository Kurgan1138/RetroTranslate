"""Live smoke test for the Silero VAD + faster-whisper pipeline (Task 3.2).

Downloads the real Silero VAD model (and, unless ``RT_WHISPER_MODEL``
says otherwise, a small Whisper model) on first run.

Without ``--wav`` it synthesizes 1 s of silence + a 440 Hz tone and
asserts the VAD emits **no** speech segments (a tone is not speech).
With ``--wav PATH`` it runs the full pipeline over the file and prints
any transcripts::

    python backend/stt_live_test.py [--wav speech.wav]
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
import wave
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "backend"))

from app.audio import (  # noqa: E402
    SileroVadSegmenter,
    SttPipeline,
    WhisperTranscriber,
)


def read_wav(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as w:
        assert w.getnchannels() == 1 and w.getsampwidth() == 2, "need 16-bit mono"
        rate = w.getframerate()
        raw = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    from app.audio import resample

    return resample(raw.astype(np.float32) / 32768.0, rate, 16000)


def synth() -> np.ndarray:
    rate = 16000
    silence = np.zeros(rate, np.float32)
    t = np.arange(rate) / rate
    tone = (0.4 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    return np.concatenate((silence, tone))


async def run(samples: np.ndarray, model_name: str, force: bool) -> int:
    segmenter = SileroVadSegmenter()
    cache = os.environ.get("RT_HF_CACHE", str(REPO_ROOT / ".hf_cache"))
    transcriber = WhisperTranscriber(model_name=model_name, download_root=cache)
    pipe = SttPipeline(segmenter, transcriber, glossary={"勇者": "Hero"})

    if force:
        # Bypass VAD: exercise the whisper path directly.
        text = await asyncio.to_thread(
            transcriber.transcribe, samples, {"勇者": "Hero"}
        )
        print(f"force  : {text!r}")
        return 0

    async def chunks():
        for i in range(0, samples.size, 1600):
            yield samples[i : i + 1600]

    lines = [line async for line in pipe.run(chunks())]
    print(f"segments : {len(lines)}")
    for line in lines:
        print(f"  [{line.start_s:.2f}-{line.end_s:.2f}s] {line.text!r}")
    return len(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wav", type=Path, default=None)
    parser.add_argument(
        "--force", action="store_true",
        help="transcribe directly, bypassing VAD (exercises whisper)",
    )
    args = parser.parse_args()

    samples = read_wav(args.wav) if args.wav else synth()
    model_name = os.environ.get("RT_WHISPER_MODEL", "tiny")
    print(f"audio    : {samples.size / 16000:.2f}s @ 16 kHz (model: {model_name})")
    try:
        rc = asyncio.run(run(samples, model_name, args.force))
    except Exception as exc:  # noqa: BLE001
        print(f"FAIL: {exc}")
        return 1
    if not args.wav and not args.force:
        if rc == 0:
            print("PASS (tone correctly produced no speech segments)")
            return 0
        print("FAIL: tone was segmented as speech")
        return 1
    print("PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())