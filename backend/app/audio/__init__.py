"""Live audio STT pipeline pieces (Phase 3, Task 3.1).

``ProcessAudioCapture`` streams 16 kHz mono float32 chunks captured
strictly from the ``EmuHawk.exe`` process via Windows WASAPI loopback.
"""

from .capture import (
    EMUHAWK_EXE,
    AudioBackend,
    AudioCaptureError,
    LoopbackStream,
    ProcessAudioCapture,
    WasapiBackend,
    find_emuhawk_pids,
)
from .resample import TARGET_RATE, resample, to_mono, to_target
from .vad import SpeechSegment, SileroVadSegmenter
from .stt import WhisperTranscriber, glossary_prompt
from .pipeline import SttPipeline, SubtitleLine

__all__ = [
    "EMUHAWK_EXE",
    "AudioBackend",
    "AudioCaptureError",
    "LoopbackStream",
    "ProcessAudioCapture",
    "WasapiBackend",
    "TARGET_RATE",
    "find_emuhawk_pids",
    "resample",
    "to_mono",
    "to_target",
    "SpeechSegment",
    "SileroVadSegmenter",
    "WhisperTranscriber",
    "glossary_prompt",
    "SttPipeline",
    "SubtitleLine",
]