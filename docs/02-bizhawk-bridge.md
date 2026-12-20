# 02 — BizHawk Lua Bridge & IPC Protocol

## Overview

`bridge/bizhawk_bridge.lua` runs inside BizHawk's Lua Console (`Tools -> Lua Console`). It exposes emulator state, memory domains, and native frame captures to the Python backend over a localhost TCP socket.

> **Transport Mode (BizHawk Built-in `comm.socketServer*`):**
> BizHawk does not bundle LuaSocket by default, and its built-in `comm.socketServerSend` / `comm.socketServerResponse` API acts as a **TCP client** that dials outward to the Python backend (listening on `127.0.0.1:8766`) using `{byte_length} {utf8_json}` framing.
>
> Launch BizHawk with:
> ```text
> EmuHawk.exe --socket_ip=127.0.0.1 --socket_port=8766 <rom_path>
> ```
> (If LuaSocket is installed in BizHawk's `Lua/` directory, `bizhawk_bridge.lua` also supports `socket.bind("127.0.0.1", 8766)` with newline-delimited JSON.)

---

## BizHawk Lua API Caveats to Design Around

1. **Frame-Loop Execution**
   - In BizHawk, `while true do ... emu.frameadvance() end` drives execution.
   - Socket reads must be **non-blocking** (or use a short timeout) inside the frame loop so the game never stutters when the Python backend is busy.
2. **Native vs. Window Screenshots**
   - `client.screenshot(path)` or `gui.addmessage` / `client.bufferwidth()` captures the **native core resolution** (e.g., 256×224 for SNES) without Windows DPI scaling or shader blur—ideal for pixelated Japanese fonts.
   - Writing a PNG to a RAM-disk / temp path (`%TEMP%/retrotranslate_frame.png`) or base64-encoding it is fast enough at 10–15 Hz. If disk I/O becomes a bottleneck, switch to a shared memory-mapped file or C# External Tool later.
3. **Memory Domains**
   - Different cores expose different domain names (`WRAM`, `Main RAM`, `68K RAM`, `VRAM`, `System Bus`).
   - Always query `memory.getmemorydomainlist()` on ROM load and report available domains + sizes to the backend.

---

## IPC Message Format (`{byte_length} {utf8_json}`)

Every message over the TCP socket is framed as:
```text
{byte_length} {utf8_json}
```
where `{byte_length}` is the exact UTF-8 byte length of `{utf8_json}`, followed by a single ASCII space (`0x20`) and the JSON object.

### Connection & Turn-Taking Contract (for `BridgeClient` in Task 1.2)
- **Python listens as the TCP server** on `127.0.0.1:8766` and accepts connections from BizHawk (handling reconnects if EmuHawk restarts).
- **One-for-one frame polling:** On each frame, `bizhawk_bridge.lua` sends one outbound message (`{"event": "poll"}` when idle, a queued async event like `rom_loaded`, or a response `{"id": N, ...}`) and reads one inbound message from Python.
- Python must reply to every inbound message with either the next queued request (`{"id": N, "cmd": "..."}`) or `{"cmd": "noop"}` when idle.
- *(Note: In BizHawk's NLua runtime, C# API functions have `type(fn) == "userdata"`, not `"function"` — never guard BizHawk API calls with `type(fn) == "function"`.)*

### 1. Requests (Python Backend → BizHawk Lua)

All requests include a correlation `id` and `cmd`.

#### `get_rom_info`
```json
{"id": 1, "cmd": "get_rom_info"}
```
**Response:**
```json
{
  "id": 1,
  "ok": true,
  "data": {
    "name": "Chrono Trigger (Japan)",
    "hash": "A1B2C3D4...",
    "system": "SNES",
    "width": 256,
    "height": 224,
    "domains": {"WRAM": 131072, "VRAM": 65536, "CARTROM": 4194304}
  }
}
```

#### `capture_frame`
Captures the current native framebuffer (optionally cropped to ROI in Lua or backend).
```json
{"id": 2, "cmd": "capture_frame"}
```
**Response:**
```json
{
  "id": 2,
  "ok": true,
  "data": {
    "frame": 14520,
    "path": "C:/Users/.../Temp/rt_frame.png",
    "width": 256,
    "height": 224
  }
}
```

#### `read_memory`
Reads a contiguous slice of bytes from a named memory domain.
```json
{"id": 3, "cmd": "read_memory", "domain": "WRAM", "addr": 32768, "length": 256}
```
**Response:**
```json
{
  "id": 3,
  "ok": true,
  "data": {
    "domain": "WRAM",
    "addr": 32768,
    "bytes_b64": "gIGCg4..."
  }
}
```

#### `snapshot_domain`
Dumps an entire RAM domain (e.g., 64KB–2MB) for agentic diffing. For large domains (like PS1 2MB RAM), write raw binary to a temp file and return the path to avoid huge JSON strings.
```json
{"id": 4, "cmd": "snapshot_domain", "domain": "WRAM"}
```
**Response:**
```json
{
  "id": 4,
  "ok": true,
  "data": {
    "domain": "WRAM",
    "size": 131072,
    "path": "C:/Users/.../Temp/rt_snap_WRAM.bin"
  }
}
```

#### `set_watches`
Registers memory ranges for Lua to monitor every `N` frames and push `memory_changed` events only when bytes actually change.
```json
{
  "id": 5,
  "cmd": "set_watches",
  "interval_frames": 6,
  "stabilize_frames": 3,
  "watches": [
    {"id": "dialogue_buf", "domain": "WRAM", "addr": 49152, "length": 128}
  ]
}
```
`stabilize_frames` is optional (defaults to `interval_frames`): the event fires only after the watched bytes have been identical for that many consecutive polls. Watches are cleared automatically on `rom_loaded`.

#### `draw_osd` (Optional Fallback)
Draws simple status or translated text directly onto BizHawk's screen if the external overlay is disabled.
```json
{"id": 6, "cmd": "draw_osd", "text": "Hero: Let's go!", "x": 8, "y": 180, "ttl_frames": 180}
```

---

### 2. Async Events (BizHawk Lua → Python Backend)

Events have `"event"` instead of `"id"`.

- **`rom_loaded`**: Fired when `gameinfo.getromhash()` changes.
- **`memory_changed`**: Fired when a registered watch's bytes change and stabilize for `stabilize_frames` (prevents spamming mid-typewriter).
```json
{
  "event": "memory_changed",
  "watch_id": "dialogue_buf",
  "frame": 15100,
  "bytes_b64": "..."
}
```

---

## Error Handling

If a command fails (e.g., invalid domain or out-of-bounds address):
```json
{"id": 3, "ok": false, "error": "Unknown memory domain: XYZ"}
```
The Python `BridgeClient` should handle automatic reconnection if BizHawk restarts or the Lua script is reloaded.
