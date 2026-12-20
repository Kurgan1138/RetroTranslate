"""WASAPI process-loopback capture for ``EmuHawk.exe`` (Task 3.1).

Per ``docs/03-ai-pipelines.md`` §3.1, audio is captured **strictly from the
BizHawk process**:

1. Find the ``EmuHawk.exe`` PID(s) via ``psutil``.
2. Locate the active render endpoint that hosts one of those PIDs' audio
   sessions (``IAudioSessionManager2`` enumeration).
3. Best-effort mute every *other* session on that endpoint so the loopback
   mix contains only the emulator (system notifications, browsers, Discord
   on the same device are excluded).
4. Read the endpoint via ``AUDCLNT_STREAMFLAGS_LOOPBACK``, convert to
   **16 kHz mono float32**, and deliver chunks to async consumers.

WASAPI loopback is per-endpoint rather than per-process; the session
muting in step 3 is what enforces the "EmuHawk only" guarantee on that
endpoint.

The COM backend is injectable (:class:`AudioBackend`) so the whole pipeline
is unit-testable offline with a fake device/loopback.
"""

from __future__ import annotations

import asyncio
import logging
import queue
import threading
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

import numpy as np

from . import wasapi
from .resample import TARGET_RATE, to_target

logger = logging.getLogger("retrotranslate.audio.capture")

EMUHAWK_EXE = "EmuHawk.exe"
DEFAULT_CHUNK_MS = 100
QUEUE_MAXSIZE = 200


class AudioCaptureError(RuntimeError):
    """No EmuHawk process, no usable render endpoint, or capture failed."""


@runtime_checkable
class LoopbackStream(Protocol):
    """One open loopback capture (real or fake)."""

    sample_rate: int
    channels: int
    closed: bool

    def read_block(self, timeout: float = 1.0) -> np.ndarray | None: ...
    def close(self) -> None: ...


@runtime_checkable
class AudioBackend(Protocol):
    """WASAPI surface used by :class:`ProcessAudioCapture`."""

    def render_devices(self) -> list[tuple[str, object]]: ...
    def pids_on_device(self, device: object) -> set[int]: ...
    def default_device(self) -> object: ...
    def open_loopback(self, device: object) -> LoopbackStream: ...
    def mute_other_sessions(self, device: object, keep_pids: set[int]) -> list[object]: ...
    def unmute_sessions(self, volumes: list[object]) -> None: ...


class WasapiBackend:
    """Real COM-backed :class:`AudioBackend`."""

    def render_devices(self) -> list[tuple[str, object]]:
        wasapi.co_init()
        return wasapi.render_devices()

    def pids_on_device(self, device: object) -> set[int]:
        return wasapi.pids_on_device(device)  # type: ignore[arg-type]

    def default_device(self) -> object:
        wasapi.co_init()
        enum = wasapi._create_enumerator()
        try:
            dev = wasapi.ctypes.c_void_p()
            wasapi._com_err(
                wasapi._call(
                    enum, 4, wasapi.HRESULT,
                    [wasapi.wintypes.UINT, wasapi.wintypes.UINT,
                     wasapi.ctypes.POINTER(wasapi.ctypes.c_void_p)],
                    wasapi.EDataFlowRender, 1,  # eRender, eMultimedia
                    wasapi.ctypes.byref(dev),
                ),
                "GetDefaultAudioEndpoint",
            )
            return dev.value
        finally:
            wasapi._release(enum)

    def open_loopback(self, device: object) -> LoopbackStream:
        wasapi.co_init()
        return wasapi.WasapiLoopback(device)  # type: ignore[arg-type]

    def mute_other_sessions(self, device: object, keep_pids: set[int]) -> list[object]:
        wasapi.co_init()
        return wasapi.mute_other_sessions(device, keep_pids)  # type: ignore[arg-type]

    def unmute_sessions(self, volumes: list[object]) -> None:
        wasapi.unmute_sessions(volumes)  # type: ignore[arg-type]


def find_emuhawk_pids(process_name: str = EMUHAWK_EXE) -> list[int]:
    """PIDs of all running *process_name* processes (case-insensitive)."""
    import psutil

    wanted = process_name.lower()
    pids: list[int] = []
    for proc in psutil.process_iter(["name"]):
        try:
            if (proc.info["name"] or "").lower() == wanted:
                pids.append(proc.pid)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return pids


_DONE = object()


@dataclass
class ProcessAudioCapture:
    """Streams 16 kHz mono float32 chunks captured from EmuHawk's audio.

    Usage::

        async with ProcessAudioCapture() as cap:
            async for chunk in cap.chunks():
                ...  # chunk: np.ndarray float32 @ 16 kHz mono
    """

    backend: AudioBackend = field(default_factory=WasapiBackend)
    pids: list[int] | None = None
    process_name: str = EMUHAWK_EXE
    target_rate: int = TARGET_RATE
    chunk_ms: int = DEFAULT_CHUNK_MS
    mute_others: bool = True

    _stream: LoopbackStream | None = field(default=None, init=False, repr=False)
    _queue: "queue.Queue[object]" = field(default=None, init=False, repr=False)
    _thread: threading.Thread | None = field(default=None, init=False, repr=False)
    _stop: threading.Event = field(default=None, init=False, repr=False)
    _muted: list[object] = field(default_factory=list, init=False, repr=False)
    _error: Exception | None = field(default=None, init=False, repr=False)

    @property
    def sample_rate(self) -> int:
        return self.target_rate

    @property
    def channels(self) -> int:
        return 1

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    # -- lifecycle ---------------------------------------------------------

    def start(self) -> None:
        if self._thread is not None:
            raise AudioCaptureError("capture already started")
        pids = self.pids if self.pids is not None else find_emuhawk_pids(self.process_name)
        if not pids:
            raise AudioCaptureError(f"{self.process_name} is not running")
        device = self._select_device(pids)
        stream = self.backend.open_loopback(device)
        self._stream = stream
        self._muted = []
        if self.mute_others:
            try:
                self._muted = self.backend.mute_other_sessions(device, set(pids))
            except Exception:  # noqa: BLE001 - best-effort isolation
                self._muted = []
        self._queue = queue.Queue(maxsize=QUEUE_MAXSIZE)
        self._stop = threading.Event()
        self._thread = threading.Thread(
            target=self._run, name="rt-audio-capture", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        if self._thread is None:
            return
        self._stop.set()
        if self._stream is not None:
            self._stream.close()
        self._thread.join(timeout=2.0)
        if self._muted:
            try:
                self.backend.unmute_sessions(self._muted)
            finally:
                self._muted = []
        self._thread = None
        self._stream = None

    def __enter__(self) -> "ProcessAudioCapture":
        self.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.stop()

    # -- internals ---------------------------------------------------------

    def _select_device(self, pids: list[int]) -> object:
        pid_set = set(pids)
        for name, device in self.backend.render_devices():
            try:
                dev_pids = self.backend.pids_on_device(device)
                if pid_set & dev_pids:
                    logger.info("STT selected device %s for PIDs %s", name, pids)
                    return device
            except Exception:
                continue
        fallback = self.backend.default_device()
        if fallback is None:
            raise AudioCaptureError("no active render endpoint found")
        logger.warning(
            "STT: no device matched EmuHawk PIDs %s; using default render endpoint",
            pids,
        )
        return fallback

    def _run(self) -> None:
        wasapi.co_init()
        assert self._queue is not None and self._stream is not None
        chunk_samples = max(1, self.target_rate * self.chunk_ms // 1000)
        leftover = np.zeros(0, dtype=np.float32)
        try:
            while not self._stop.is_set():
                block = self._stream.read_block(timeout=0.5)
                if block is None:
                    if self._stop.is_set() or (
                        self._stream is not None and self._stream.closed
                    ):
                        break
                    continue
                if block.size == 0:
                    continue
                pcm = to_target(block, self._stream.sample_rate,
                                self._stream.channels, self.target_rate)
                if pcm.size == 0:
                    continue
                buf = np.concatenate((leftover, pcm))
                cut = (buf.size // chunk_samples) * chunk_samples
                for start in range(0, cut, chunk_samples):
                    self._put(buf[start : start + chunk_samples])
                leftover = buf[cut:].astype(np.float32, copy=True)
        except Exception as exc:  # noqa: BLE001 - report to consumers
            self._error = exc
        finally:
            self._queue.put(_DONE)

    def _put(self, chunk: np.ndarray) -> None:
        assert self._queue is not None
        try:
            self._queue.put_nowait(chunk)
        except queue.Full:
            # Drop the oldest chunk to keep latency bounded.
            try:
                self._queue.get_nowait()
            except queue.Empty:
                pass
            self._queue.put_nowait(chunk)

    # -- consumer API ------------------------------------------------------

    async def chunks(self) -> AsyncIterator[np.ndarray]:
        """Yield 16 kHz mono float32 chunks until the capture stops."""
        if self._queue is None:
            raise AudioCaptureError("capture not started")
        loop = asyncio.get_running_loop()
        while True:
            item = await loop.run_in_executor(None, self._queue.get)
            if item is _DONE:
                if self._error is not None:
                    raise self._error
                return
            yield item  # type: ignore[misc]