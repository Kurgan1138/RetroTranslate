"""Offline tests for the WASAPI process-loopback audio capture (Task 3.1).

The COM layer is injected via a fake :class:`~app.audio.capture.AudioBackend`
so everything (PID discovery, device selection, session muting, resampling,
async chunk streaming) is testable without Windows audio hardware.
"""

from __future__ import annotations

import asyncio
import sys
import time
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.audio import (  # noqa: E402
    AudioCaptureError,
    ProcessAudioCapture,
    find_emuhawk_pids,
    resample,
    to_mono,
    to_target,
)

RATE = 48000
FREQ = 440.0


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------


class FakeLoopback:
    """48 kHz stereo sine generator standing in for a WASAPI loopback."""

    def __init__(self, rate: int = RATE, channels: int = 2,
                 freq: float = FREQ, packet_frames: int = 480) -> None:
        self.sample_rate = rate
        self.channels = channels
        self.closed = False
        self._t = 0.0
        self._n = packet_frames
        self._freq = freq

    def read_block(self, timeout: float = 1.0) -> np.ndarray | None:
        if self.closed:
            return None
        time.sleep(0.01)
        t = (self._t + np.arange(self._n)) / self.sample_rate
        self._t += self._n
        sig = (0.5 * np.sin(2 * np.pi * self._freq * t)).astype(np.float32)
        if self.channels == 1:
            return sig
        return np.column_stack([sig, sig]).ravel()

    def close(self) -> None:
        self.closed = True


class FakeBackend:
    def __init__(self, pids_by_device: dict[int, set[int]],
                 default_device: int = 99) -> None:
        self.pids_by_device = pids_by_device
        self.default_device_id = default_device
        self.opened: list[int] = []
        self.muted: list[tuple[int, set[int]]] = []
        self.unmuted: list[list[object]] = []
        self.streams: list[FakeLoopback] = []

    def render_devices(self) -> list[tuple[str, int]]:
        return [(f"dev-{d}", d) for d in sorted(self.pids_by_device)]

    def pids_on_device(self, device: int) -> set[int]:
        return self.pids_by_device[device]

    def default_device(self) -> int:
        return self.default_device_id

    def open_loopback(self, device: int) -> FakeLoopback:
        stream = FakeLoopback()
        self.opened.append(device)
        self.streams.append(stream)
        return stream

    def mute_other_sessions(self, device: int, keep_pids: set[int]) -> list[object]:
        self.muted.append((device, keep_pids))
        return ["vol-a", "vol-b"]

    def unmute_sessions(self, volumes: list[object]) -> None:
        self.unmuted.append(list(volumes))


# ---------------------------------------------------------------------------
# Resampling / mixdown
# ---------------------------------------------------------------------------


def test_to_mono_averages_stereo() -> None:
    stereo = np.array([1.0, 3.0, 2.0, 4.0], dtype=np.float32)
    assert to_mono(stereo, 2).tolist() == [2.0, 3.0]
    assert to_mono(stereo, 1) is stereo


def test_resample_changes_length_proportionally() -> None:
    x = np.zeros(48000, dtype=np.float32)
    assert resample(x, 48000, 16000).size == 16000
    assert resample(x, 16000, 48000).size == 144000


def test_resample_identity() -> None:
    x = np.sin(np.arange(1000)).astype(np.float32)
    assert np.array_equal(resample(x, 16000, 16000), x)


def test_resample_preserves_frequency() -> None:
    t = np.arange(RATE) / RATE
    x = np.sin(2 * np.pi * FREQ * t).astype(np.float32)
    y = resample(x, RATE, 16000)
    spec = np.abs(np.fft.rfft(y))
    peak = np.fft.rfftfreq(y.size, 1 / 16000)[np.argmax(spec)]
    assert abs(peak - FREQ) < 5.0


def test_to_target_mono_16k() -> None:
    t = np.arange(RATE) / RATE
    stereo = np.column_stack(
        [np.sin(2 * np.pi * FREQ * t)] * 2
    ).ravel().astype(np.float32)
    out = to_target(stereo, RATE, 2, 16000)
    assert out.dtype == np.float32
    assert out.size == 16000


# ---------------------------------------------------------------------------
# PID discovery
# ---------------------------------------------------------------------------


class _FakeProc:
    def __init__(self, pid: int, name: str) -> None:
        self.pid = pid
        self.info = {"name": name}


def test_find_emuhawk_pids(monkeypatch: pytest.MonkeyPatch) -> None:
    import psutil

    procs = [
        _FakeProc(11, "EmuHawk.exe"),
        _FakeProc(22, "emuhawk.exe"),  # case-insensitive
        _FakeProc(33, "notepad.exe"),
    ]
    monkeypatch.setattr(psutil, "process_iter", lambda attrs: iter(procs))
    assert find_emuhawk_pids() == [11, 22]


def test_find_emuhawk_pids_skips_denied(monkeypatch: pytest.MonkeyPatch) -> None:
    import psutil

    class Denied:
        pid = 7
        info = {"name": None}

        def __getattr__(self, _name):
            raise psutil.AccessDenied(7)

    def _iter(_attrs):
        yield Denied()

    monkeypatch.setattr(psutil, "process_iter", _iter)
    assert find_emuhawk_pids() == []


# ---------------------------------------------------------------------------
# Device selection + muting
# ---------------------------------------------------------------------------


def test_selects_device_hosting_emuhawk_session() -> None:
    backend = FakeBackend({0: {555}, 1: {777, 888}})
    cap = ProcessAudioCapture(backend=backend, pids=[777])
    cap.start()
    try:
        assert backend.opened == [1]
        assert backend.muted == [(1, {777})]
    finally:
        cap.stop()
    assert backend.unmuted == [["vol-a", "vol-b"]]
    assert backend.streams[0].closed


def test_falls_back_to_default_device() -> None:
    backend = FakeBackend({0: {555}}, default_device=42)
    cap = ProcessAudioCapture(backend=backend, pids=[777])
    cap.start()
    try:
        assert backend.opened == [42]
    finally:
        cap.stop()


def test_raises_without_emuhawk() -> None:
    backend = FakeBackend({0: {555}})
    cap = ProcessAudioCapture(backend=backend, pids=[])
    with pytest.raises(AudioCaptureError):
        cap.start()


# ---------------------------------------------------------------------------
# End-to-end chunk streaming
# ---------------------------------------------------------------------------


async def _collect(cap: ProcessAudioCapture, n: int) -> list[np.ndarray]:
    out: list[np.ndarray] = []
    async for chunk in cap.chunks():
        out.append(chunk)
        if len(out) >= n:
            break
    return out


def test_chunks_are_16k_mono_with_correct_tone() -> None:
    backend = FakeBackend({0: {777}})
    cap = ProcessAudioCapture(
        backend=backend, pids=[777], chunk_ms=100, target_rate=16000
    )
    cap.start()
    try:
        chunks = asyncio.run(_collect(cap, 3))
    finally:
        cap.stop()
    assert len(chunks) == 3
    for chunk in chunks:
        assert chunk.dtype == np.float32
        assert chunk.size == 1600  # 100 ms @ 16 kHz
    signal = np.concatenate(chunks)
    spec = np.abs(np.fft.rfft(signal))
    peak = np.fft.rfftfreq(signal.size, 1 / 16000)[np.argmax(spec)]
    assert abs(peak - FREQ) < 5.0


def test_chunks_stops_when_capture_stops() -> None:
    backend = FakeBackend({0: {777}})
    cap = ProcessAudioCapture(backend=backend, pids=[777], chunk_ms=50)
    cap.start()

    async def _run() -> int:
        n = 0
        async for _chunk in cap.chunks():
            n += 1
            if n == 2:
                cap.stop()
        return n

    assert asyncio.run(_run()) == 2