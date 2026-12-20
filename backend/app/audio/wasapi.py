"""Raw ctypes COM bindings for Windows WASAPI loopback capture (Task 3.1).

Implements the low-level half of ``docs/03-ai-pipelines.md`` §3.1:

* Enumerate active render endpoints (:func:`render_devices`).
* Map a process PID to its render endpoint via ``IAudioSessionManager2``
  (:func:`pids_on_device`).
* Open a loopback ``IAudioClient`` on an endpoint and read interleaved
  float32 packets (:class:`WasapiLoopback`).
* Best-effort mute of every *other* session on the endpoint
  (:func:`mute_other_sessions`) so the loopback mix contains only the
  emulator's audio.

No third-party audio deps — only ``ctypes`` + ``numpy``.
"""

from __future__ import annotations

import ctypes
import uuid
from ctypes import byref, wintypes

import numpy as np

ole32 = ctypes.OleDLL("ole32")
# OleDLL functions default to restype=HRESULT: failures raise OSError.

# ---------------------------------------------------------------------------
# COM plumbing
# ---------------------------------------------------------------------------


class GUID(ctypes.Structure):
    _fields_ = [
        ("Data1", wintypes.DWORD),
        ("Data2", wintypes.WORD),
        ("Data3", wintypes.WORD),
        ("Data4", ctypes.c_ubyte * 8),
    ]

    @classmethod
    def parse(cls, text: str) -> "GUID":
        u = uuid.UUID(text)
        b = u.bytes_le
        return cls(
            int.from_bytes(b[0:4], "little"),
            int.from_bytes(b[4:6], "little"),
            int.from_bytes(b[6:8], "little"),
            (ctypes.c_ubyte * 8)(*b[8:]),
        )


CLSID_MMDeviceEnumerator = GUID.parse("{BCDE0395-E52F-467C-8D3E-CCE6BF128798}")
# Some Windows installs register the enumerator under this variant CLSID.
CLSID_MMDeviceEnumerator_ALT = GUID.parse("{BCDE0395-E52F-467C-8E3D-C4579291692E}")
CLASSNOTREGISTERED = -2147221164  # 0x80040154
IID_IMMDeviceEnumerator = GUID.parse("{A95664D2-9614-4F35-A746-DE8DB63617E6}")
IID_IMMDevice = GUID.parse("{D666063F-1587-4E43-81F1-B948E807363F}")
IID_IMMDeviceCollection = GUID.parse("{0BD7A1BE-7A1A-44DB-8397-CC5392387B5E}")
# IIDs verified against the Windows SDK headers (audioclient.h / audiopolicy.h).
IID_IAudioClient = GUID.parse("{1CB9AD4C-DBFA-4c32-B178-C2F568A703B2}")
IID_IAudioCaptureClient = GUID.parse("{C8ADBD64-E71E-48a0-A4DE-185C395CD317}")
IID_IAudioSessionManager2 = GUID.parse("{77AA99A0-1BD6-484F-8BC7-2C654C9A9B6F}")
IID_IAudioSessionEnumerator = GUID.parse("{E2F5BB11-0570-40CA-ACDD-3AA01277DEE8}")
IID_IAudioSessionControl2 = GUID.parse("{BFB7FF88-7239-4FC9-8FA2-07C950BE9C6D}")
IID_ISimpleAudioVolume = GUID.parse("{87CE5498-68D6-44E5-9215-6DA47EF883D8}")
KSDATAFORMAT_SUBTYPE_PCM = GUID.parse("{00000001-0000-0010-8000-00AA00389B71}")
KSDATAFORMAT_SUBTYPE_IEEE_FLOAT = GUID.parse(
    "{00000003-0000-0010-8000-00AA00389B71}"
)

HRESULT = ctypes.HRESULT
CLSCTX_INPROC_SERVER = 0x1
CLSCTX_ALL = 0x17
EDataFlowRender = 0
DEVICE_STATE_ACTIVE = 1
AUDCLNT_SHAREMODE_SHARED = 0  # per AudioSessionTypes.h: SHARED=0, EXCLUSIVE=1
AUDCLNT_STREAMFLAGS_LOOPBACK = 0x00020000
AUDCLNT_BUFFERFLAGS_SILENT = 0x2
WAVE_FORMAT_EXTENSIBLE = 0xFFFE


def _call(ptr: int, index: int, restype, argtypes: list, *args):
    """Invoke vtable slot *index* on COM object *ptr* (passing *this*).

    *ptr* points at the object; ``*ptr`` is the vtable pointer.
    """
    vtable = ctypes.cast(ptr, ctypes.POINTER(ctypes.c_void_p))[0]
    vt = ctypes.cast(vtable, ctypes.POINTER(ctypes.c_void_p))
    fn = ctypes.WINFUNCTYPE(restype, ctypes.c_void_p, *argtypes)(vt[index])
    return fn(ptr, *args)


def _qi(ptr: int, iid: GUID) -> int:
    out = ctypes.c_void_p()
    hr = _call(
        ptr, 0, HRESULT,
        [ctypes.POINTER(GUID), ctypes.POINTER(ctypes.c_void_p)],
        byref(iid), byref(out),
    )
    if hr < 0:
        raise WasapiError(f"QueryInterface failed (hr=0x{hr & 0xFFFFFFFF:08X})")
    return out.value


def _release(ptr: int) -> None:
    if ptr:
        _call(ptr, 2, None, [])


def _com_err(hr: int, what: str) -> None:
    if hr < 0:
        raise WasapiError(f"{what} failed (hr=0x{hr & 0xFFFFFFFF:08X})")


class WasapiError(RuntimeError):
    """Any WASAPI/COM failure."""


def co_init() -> None:
    """Initialize COM on the calling thread (safe to call repeatedly)."""
    try:
        ole32.CoInitialize(None)
    except OSError:
        pass


# ---------------------------------------------------------------------------
# Wave formats
# ---------------------------------------------------------------------------


class WAVEFORMATEX(ctypes.Structure):
    _fields_ = [
        ("wFormatTag", wintypes.WORD),
        ("nChannels", wintypes.WORD),
        ("nSamplesPerSec", wintypes.DWORD),
        ("nAvgBytesPerSec", wintypes.DWORD),
        ("nBlockAlign", wintypes.WORD),
        ("wBitsPerSample", wintypes.WORD),
        ("cbSize", wintypes.WORD),
    ]


class WAVEFORMATEXTENSIBLE(ctypes.Structure):
    class _Union(ctypes.Union):
        _fields_ = [
            ("wValidBitsPerSample", wintypes.WORD),
            ("dwChannelMask", wintypes.DWORD),
        ]

    _fields_ = [
        ("Format", WAVEFORMATEX),
        ("Union", _Union),
        ("SubFormat", GUID),
    ]


def _pcm_to_float32(raw: np.ndarray, bits: int) -> np.ndarray:
    """Convert one interleaved PCM packet (raw bytes) to float32 in [-1, 1]."""
    if bits == 16:
        return (raw.view(np.int16).astype(np.float32)) / 32768.0
    if bits == 32:
        return (raw.view(np.int32).astype(np.float32)) / 2147483648.0
    if bits == 24:
        b = raw.view(np.uint8)
        n = b.size // 3
        words = (
            b[0 : n * 3 : 3].astype(np.int32)
            | (b[1 : n * 3 : 3].astype(np.int32) << 8)
            | (b[2 : n * 3 : 3].astype(np.int32) << 16)
        )
        words = np.where(words >= 0x800000, words - 0x1000000, words)
        return words.astype(np.float32) / 8388608.0
    raise WasapiError(f"unsupported PCM width: {bits}")


# ---------------------------------------------------------------------------
# Device / session enumeration
# ---------------------------------------------------------------------------


def _cocreate(clsid: GUID, iid: GUID) -> int | None:
    """CoCreateInstance; returns the pointer, or None if not registered.

    ``OleDLL`` functions default to ``restype=HRESULT``, so failures raise
    ``OSError`` rather than returning a negative code.
    """
    ptr = ctypes.c_void_p()
    try:
        ole32.CoCreateInstance(
            byref(clsid), None, CLSCTX_INPROC_SERVER, byref(iid), byref(ptr)
        )
    except OSError as exc:
        if exc.winerror == CLASSNOTREGISTERED:
            return None
        raise WasapiError(f"CoCreateInstance failed: {exc}") from exc
    return ptr.value


def _create_enumerator() -> int:
    ptr = _cocreate(CLSID_MMDeviceEnumerator, IID_IMMDeviceEnumerator)
    if ptr is None:
        # Some Windows installs register the enumerator under a variant CLSID.
        ptr = _cocreate(CLSID_MMDeviceEnumerator_ALT, IID_IMMDeviceEnumerator)
    if ptr is None:
        raise WasapiError("MMDeviceEnumerator is not registered")
    return ptr


def render_devices() -> list[tuple[str, int]]:
    """Active render endpoints as ``(id_string, IMMDevice ptr)``."""
    enum = _create_enumerator()
    try:
        coll = ctypes.c_void_p()
        _com_err(
            _call(
                enum, 3, HRESULT,
                [wintypes.UINT, wintypes.DWORD, ctypes.POINTER(ctypes.c_void_p)],
                EDataFlowRender, DEVICE_STATE_ACTIVE, byref(coll),
            ),
            "EnumAudioEndpoints",
        )
        count = ctypes.c_uint()
        hr = _call(coll, 3, HRESULT, [ctypes.POINTER(ctypes.c_uint)], byref(count))
        _com_err(hr, "IMMDeviceCollection.GetCount")
        out: list[tuple[str, int]] = []
        for i in range(count.value):
            dev = ctypes.c_void_p()
            _com_err(
                _call(
                    coll, 4, HRESULT,
                    [wintypes.UINT, ctypes.POINTER(ctypes.c_void_p)],
                    i, byref(dev),
                ),
                "IMMDeviceCollection.Item",
            )
            name = ctypes.c_wchar_p()
            hr = _call(
                dev.value, 5, HRESULT,
                [ctypes.POINTER(ctypes.c_wchar_p)], byref(name),
            )
            _com_err(hr, "IMMDevice.GetId")
            out.append((name.value or "", dev.value))
            ole32.CoTaskMemFree(name)
        _release(coll.value)
        return out
    finally:
        _release(enum)


def _activate(ptr: int, iid: GUID) -> int:
    out = ctypes.c_void_p()
    hr = _call(
        ptr, 3, HRESULT,
        [ctypes.POINTER(GUID), wintypes.DWORD, ctypes.c_void_p,
         ctypes.POINTER(ctypes.c_void_p)],
        byref(iid), CLSCTX_ALL, None, byref(out),
    )
    _com_err(hr, "IMMDevice/IAudioSessionControl2.Activate")
    return out.value


def _session_controls(device: int) -> list[int]:
    """IAudioSessionControl2 pointers for every session on *device*."""
    sm = _activate(device, IID_IAudioSessionManager2)
    try:
        enum = ctypes.c_void_p()
        _com_err(
            _call(sm, 5, HRESULT, [ctypes.POINTER(ctypes.c_void_p)], byref(enum)),
            "GetSessionEnumerator",
        )
        try:
            count = ctypes.c_int()
            _com_err(
                _call(enum.value, 3, HRESULT, [ctypes.POINTER(ctypes.c_int)], byref(count)),
                "GetCount",
            )
            out: list[int] = []
            for i in range(count.value):
                sess = ctypes.c_void_p()
                _com_err(
                    _call(
                        enum.value, 4, HRESULT,
                        [wintypes.INT, ctypes.POINTER(ctypes.c_void_p)],
                        i, byref(sess),
                    ),
                    "IAudioSessionEnumerator.GetSession",
                )
                out.append(sess.value)
            return out
        finally:
            _release(enum.value)
    finally:
        _release(sm)


def pids_on_device(device: int) -> set[int]:
    """PIDs of every audio session currently attached to *device*."""
    pids: set[int] = set()
    for sess in _session_controls(device):
        try:
            pid = ctypes.c_ulong()
            hr = _call(
                sess, 14, HRESULT, [ctypes.POINTER(ctypes.c_ulong)], byref(pid)
            )
            _com_err(hr, "IAudioSessionControl2.GetProcessId")
            pids.add(pid.value)
        finally:
            _release(sess)
    return pids


def mute_other_sessions(device: int, keep_pids: set[int]) -> list[int]:
    """Mute every session on *device* whose PID is not in *keep_pids*.

    Returns the ``ISimpleAudioVolume`` pointers that were muted so they can
    be restored with :func:`unmute_sessions` (each is AddRef'd by Activate).
    """
    muted: list[int] = []
    for sess in _session_controls(device):
        pid = ctypes.c_ulong()
        hr = _call(sess, 14, HRESULT, [ctypes.POINTER(ctypes.c_ulong)], byref(pid))
        _com_err(hr, "IAudioSessionControl2.GetProcessId")
        if pid.value in keep_pids:
            _release(sess)
            continue
        try:
            vol = _qi(sess, IID_ISimpleAudioVolume)
            hr = _call(
                vol, 5, HRESULT,
                [wintypes.BOOL, ctypes.POINTER(GUID)],
                True, None,
            )
            if hr >= 0:
                muted.append(vol)
            else:
                _release(vol)
        finally:
            _release(sess)
    return muted


def unmute_sessions(volumes: list[int]) -> None:
    for vol in volumes:
        try:
            _call(vol, 5, HRESULT, [wintypes.BOOL, ctypes.POINTER(GUID)], False, None)
        finally:
            _release(vol)


# ---------------------------------------------------------------------------
# Loopback capture
# ---------------------------------------------------------------------------


class WasapiLoopback:
    """Loopback ``IAudioClient`` on one render endpoint.

    ``read_block(timeout)`` blocks until the next capture packet arrives and
    returns it as interleaved float32 (shape ``(frames * channels,)``).
    """

    def __init__(self, device: int) -> None:
        self._device = device
        self._client = _activate(device, IID_IAudioClient)
        self._capture = 0
        fmt_ptr = ctypes.c_void_p()
        _com_err(
            _call(
                self._client, 8, HRESULT,
                [ctypes.POINTER(ctypes.c_void_p)],
                ctypes.byref(fmt_ptr),
            ),
            "IAudioClient.GetMixFormat",
        )
        fmt = ctypes.cast(
            fmt_ptr, ctypes.POINTER(WAVEFORMATEXTENSIBLE)
        ).contents
        self.sample_rate = int(fmt.Format.nSamplesPerSec)
        self.channels = int(fmt.Format.nChannels)
        self._bits = int(fmt.Format.wBitsPerSample)
        sub = fmt.SubFormat
        self._float32 = (
            sub.Data1 == KSDATAFORMAT_SUBTYPE_IEEE_FLOAT.Data1
            and bytes(sub.Data4) == bytes(KSDATAFORMAT_SUBTYPE_IEEE_FLOAT.Data4)
        )
        _com_err(
            _call(
                self._client, 3, HRESULT,
                [wintypes.DWORD, wintypes.DWORD, ctypes.c_longlong,
                 ctypes.c_longlong, ctypes.c_void_p,
                 ctypes.c_void_p],
                AUDCLNT_SHAREMODE_SHARED,
                AUDCLNT_STREAMFLAGS_LOOPBACK,
                1_000_000,  # 100 ms buffer (100ns units)
                0,
                fmt_ptr,
                None,
            ),
            "IAudioClient.Initialize(LOOPBACK)",
        )
        ole32.CoTaskMemFree(fmt_ptr)
        cap = ctypes.c_void_p()
        _com_err(
            _call(
                self._client, 14, HRESULT,
                [ctypes.POINTER(GUID), ctypes.POINTER(ctypes.c_void_p)],
                byref(IID_IAudioCaptureClient), byref(cap),
            ),
            "IAudioClient.GetService",
        )
        self._capture = cap.value
        _com_err(_call(self._client, 10, HRESULT, []), "IAudioClient.Start")
        self._closed = False

    @property
    def closed(self) -> bool:
        return self._closed

    def read_block(self, timeout: float = 1.0) -> np.ndarray | None:
        """Next capture packet as interleaved float32, or None if closed.

        ``timeout`` bounds the wait for a new packet (GetNextPacketSize
        blocks until data is available in shared loopback mode).
        """
        if self._closed:
            return None
        deadline = _monotonic() + timeout
        while True:
            frames = ctypes.c_uint()
            _com_err(
                _call(
                    self._capture, 5, HRESULT,
                    [ctypes.POINTER(ctypes.c_uint)], byref(frames),
                ),
                "IAudioCaptureClient.GetNextPacketSize",
            )
            if frames.value:
                break
            if _monotonic() >= deadline:
                return None
            _sleep(0.005)
        data = ctypes.c_void_p()
        flags = ctypes.c_uint()
        _com_err(
            _call(
                self._capture, 3, HRESULT,
                [ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_uint),
                 ctypes.POINTER(ctypes.c_uint), ctypes.POINTER(ctypes.c_ulonglong),
                 ctypes.POINTER(ctypes.c_ulonglong)],
                byref(data), byref(frames), byref(flags),
                ctypes.byref(ctypes.c_ulonglong()),
                ctypes.byref(ctypes.c_ulonglong()),
            ),
            "IAudioCaptureClient.GetBuffer",
        )
        n = frames.value * self.channels
        sample_bytes = 4 if self._float32 else max(1, self._bits // 8)
        if flags.value & AUDCLNT_BUFFERFLAGS_SILENT:
            out = np.zeros(n, dtype=np.float32)
        else:
            raw = np.frombuffer(
                ctypes.cast(
                    data, ctypes.POINTER(ctypes.c_ubyte * (n * sample_bytes))
                ).contents,
                dtype=np.uint8,
            ).copy()
            if self._float32:
                out = raw.view(np.float32).copy()
            else:
                out = _pcm_to_float32(raw, self._bits)
        _com_err(
            _call(self._capture, 4, HRESULT, [ctypes.c_uint], frames.value),
            "IAudioCaptureClient.ReleaseBuffer",
        )
        return out

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        _com_err(_call(self._client, 11, HRESULT, []), "IAudioClient.Stop")
        _release(self._capture)
        _release(self._client)


def _monotonic() -> float:  # pragma: no cover - trivial
    import time

    return time.monotonic()


def _sleep(seconds: float) -> None:  # pragma: no cover - trivial
    import time

    time.sleep(seconds)

