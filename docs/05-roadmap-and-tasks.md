# 05 — Phased Roadmap & Agent Task Breakdown

This roadmap is structured into small, self-contained tasks so individual modules can be built and tested independently (e.g., by Qwen4 in Zed) and reviewed against the specs in `docs/01`–`04`.

---

## Phase 1 — Playable MVP (Vision → Translate → Overlay)

Goal: Open any game in BizHawk, draw a box around the dialogue, and get live translated text in a transparent overlay.

- [x] **Task 1.1: BizHawk Lua Bridge (`bridge/bizhawk_bridge.lua`)**
  - Implement TCP bridge using BizHawk's built-in `comm.socketServer*` (with `{byte_length} {utf8_json}` framing) + non-blocking frame loop.
  - Support `get_rom_info`, `capture_frame`, and `rom_loaded` event.
  - **Done when:** A Python test script can connect, fetch ROM info, and receive a native PNG frame path.
- [x] **Task 1.2: Python Core & Bridge Server/Client (`backend/app/bridge_client.py`)**
  - Async `asyncio` TCP server on `127.0.0.1:8766` using `{byte_length} {utf8_json}` framing, handling BizHawk's `poll`/`noop` turn-taking, reconnects, and request/response correlation by `id`.
  - **Done when:** Unit tests pass with a mock BizHawk client + live test against BizHawk.
  - *Delivered 2026-12-17: `backend/app/bridge_client.py` (`BizHawkBridge`), 11 unit tests in `backend/tests/test_bridge_client.py`, live test `backend/live_test.py` (PASS vs. real EmuHawk + Pac-Man NES ROM). Also fixed `bizhawk_bridge.lua` to fall back to `comm.socketServer*` when the LuaSocket bind fails (port taken by the Python server).*
- [x] **Task 1.3: Vision Pipeline (`backend/app/vision/`)**
  - ROI crop, `2×/3×` nearest-neighbor integer upscale, pixel-hash stability gate (`200ms` debounce).
  - **Done when:** Feeding a sequence of simulated typewriter frames emits only 1 `FrameReady` event after text finishes printing.
  - *Delivered 2026-12-17: `backend/app/vision/preprocess.py` (Roi, crop, nearest upscale, base64 data URLs) + `stability.py` (blake2b pixel hash, IDLE→CHANGING→STABLE gate emitting `FrameReady`); 13 unit tests in `backend/tests/test_vision.py`; gate verified against a real BizHawk capture.*
- [x] **Task 1.4: LLM/VLM Translator & Cache (`backend/app/llm/`)**
  - `AsyncOpenAI` wrapper for Qwen4-VL (OCR) + Qwen4 (Glossary/Context translation) + SQLite translation cache.
  - **Done when:** Given a cropped Japanese SNES/PCE dialogue PNG, returns structured JSON translation and caches repeat lines.
  - *Delivered 2026-12-17: `backend/app/llm/` (client.py config/AsyncOpenAI factory, cache.py SQLite `(rom_hash, source_text)` cache, translator.py two-stage OCR→cache→translate with rolling context + glossary); 9 unit tests in `backend/tests/test_llm.py` with a mocked client; optional live harness `backend/llm_live_test.py` (skips unless `RT_LLM_BASE_URL` set).*
- [x] **Task 1.5: FastAPI WebSocket Hub & Transparent Overlay (`overlay/`)**
  - Minimal Tauri/Electron transparent window tracking `EmuHawk.exe`, displaying translated text + ROI selector + status pill.
  - **Done when:** End-to-end live play works on a Japanese game in BizHawk.
  - *Delivered 2026-12-17: `backend/app/main.py` (WS hub on 8765: frame pump → stability gate → translator → broadcast; overlay commands; status events), `backend/app/window_tracker.py` (ctypes client-rect polling), `overlay/` Electron app (transparent/frameless/always-on-top, click-through, Ctrl+Shift+T setup mode, ROI drag, translation box, status pill, history drawer). Live-verified end-to-end on SNES "CB Chara Wars - Ushinawareta Gag (Japan)": Japanese dialogue OCR'd → English translation rendered in overlay. Helper scripts: `backend/run_hub.py`, `backend/e2e_client.py`, `backend/press_enter.py`, `backend/capture_screen.py`, `backend/restart_hub.ps1`.*

---

## Phase 2 — Agentic Memory Hooker

Goal: Graduate games from Vision OCR to instant, 0ms memory reading.

- [x] **Task 2.1: Lua Memory Commands**
  - Add `read_memory`, `snapshot_domain`, `set_watches`, and `memory_changed` events to `bizhawk_bridge.lua`.
  - *Delivered 2026-12-18: `read_memory` (base64 slice with domain/range validation), `snapshot_domain` (full-domain dump to `%TEMP%/rt_snap_<domain>.bin`), `set_watches` (optional `stabilize_frames`, defaults to `interval_frames`; baseline seeded at registration so a fresh watch never fires spuriously), and `poll_watches` in both transport frame loops emitting stabilized `memory_changed` events; watches are dropped on `rom_loaded`. Also fixed a pre-existing syntax error (missing `end` on the LuaSocket `server.settimeout` line) and added `RT._test` hooks; 13 lupa-based unit tests in `backend/tests/test_bizhawk_lua.py` (new test dep: `lupa`).*
- [x] **Task 2.2: Memory Scanner & `.tbl` Engine (`backend/app/memory/`)**
  - Implement fast byte-diffing across snapshots, Shift-JIS/ASCII/UTF-8 scanners, and `.tbl` parser/decoder (with control-byte handling).
  - *Delivered 2026-12-18: `backend/app/memory/` — `diff.py` (block-skipping `diff_regions`, `diff_chain` union/merge with optional gap, `match_lengths` filter for the `diff_changed_regions` tool), `scan.py` (`scan_all`/`scan_encoding` for Shift-JIS/CP932/ASCII/UTF-8 with needle dedup and Shift-JIS→CP932 fallback, backing `search_encoding`), `tbl.py` (`parse_tbl`/`parse_escape` with `#`//`//` comments and `\n \r \t \\ \xNN` escapes, `Tbl` decoder with control map, end bytes, unknown-byte policy, `find`/`score`/`encode` for `propose_tbl`); 27 unit tests in `backend/tests/test_memory.py`.*
- [x] **Task 2.3: Qwen4 Auto-Hook Agent**
  - Implement the 3-step guided snapshot + tool-calling loop (`diff_changed_regions`, `search_encoding`, `inspect_bytes`, `propose_tbl`, `register_hook`).
  - Persist verified hooks in `profiles/<rom_hash>.json`.
  - *Delivered 2026-12-18: `backend/app/memory/agent.py` — `MemoryHook`/`ProfileStore` (docs/03 profile schema, merge-safe hook persistence, `.tbl` sidecar files), `AutoHookAgent` (3-step capture: frame + WRAM/VRAM snapshots + VLM transcription; OpenAI tool-calling loop over the 5 spec tools; `register_hook` validates, persists, and activates `set_watches`); wired into the hub — `start_auto_hook` now runs the agent and broadcasts `auto_hook` progress/result events, switching status mode to `memory_hook` on success (16 tests in `backend/tests/test_agent.py`; `test_hub.py` updated for the new command behavior). Also bounded `Tbl.find` scan cost (mapped-start-only + decode window).*

---

## Phase 3 — Live Audio Subtitles (PC-Engine CD / PS1 / Saturn)

Goal: Translate voiced cutscenes that have no on-screen subtitles.

- [x] **Task 3.1: WASAPI Process Loopback Capture (`backend/app/audio/`)**
  - Capture audio strictly from `EmuHawk.exe` PID, resample to 16 kHz mono.
  - *Delivered 2026-12-18: `backend/app/audio/` — `wasapi.py` (raw ctypes COM bindings: device enumeration, PID→endpoint mapping via `IAudioSessionManager2`, best-effort muting of other sessions via `ISimpleAudioVolume`, loopback `IAudioClient`/`IAudioCaptureClient` reader with float32/PCM16/24/32 conversion; IIDs and vtable slots verified against the Windows SDK headers), `resample.py` (numpy mono mixdown + linear resample to 16 kHz), `capture.py` (`ProcessAudioCapture`: psutil PID discovery, device selection with default-endpoint fallback, reader thread → async chunk iterator); 12 unit tests in `backend/tests/test_audio.py` with a fake WASAPI backend; live harness `backend/audio_live_test.py` (validates enumeration; captures when EmuHawk runs — verified against real loopback with a played tone: 16 kHz mono chunks, correct amplitude).*
- [x] **Task 3.2: Silero VAD + `faster-whisper` Pipeline**
  - Segment speech chunks (max 6–8s), transcribe with `initial_prompt` seeded from the game's glossary.
  - *Delivered 2026-12-19: `backend/app/audio/` — `vad.py` (`SileroVadSegmenter`: streaming 512-window state machine over the real Silero model, 8s max segments, 400ms pause split, 250ms min-speech drop, 30ms padding from retained history), `stt.py` (`WhisperTranscriber`: faster-whisper, `language="ja"`, `vad_filter=False`, `initial_prompt` from glossary source terms, configurable model/cache), `pipeline.py` (`SttPipeline`: capture chunks → VAD → whisper in a worker thread → `SubtitleLine`s); 9 unit tests in `backend/tests/test_stt.py` with fake VAD/whisper models; live harness `backend/stt_live_test.py` (VAD correctly gates a 440Hz tone to zero segments; `--force` verifies the real whisper path, tiny model cached in `.hf_cache/`).*
- [x] **Task 3.3: Subtitle Lane Integration**
  - Route transcripts through Qwen4 translator → emit `subtitle` WebSocket events → render in Overlay subtitle bar with auto-expire TTL.
  - *Delivered 2026-12-19: hub `Session` now runs the STT pipeline on `toggle_stt` (`ProcessAudioCapture` → `SttPipeline` → translator with SQLite cache + rolling context + glossary, duplicate-text dedup) and broadcasts `{"type": "subtitle", "original", "translated", "ttl_ms": 4500}` per docs/04; capture-start failure (e.g. EmuHawk not running) cleanly disables STT and re-broadcasts status; `Session.stop()` tears the STT task/capture down. Injected `stt_factory` keeps tests offline. Overlay gains a compact `#subtitle-bar` above the translation box that auto-clears after `ttl_ms` and logs subtitles into the history drawer. 3 new hub tests (subtitle routing/schema, capture-failure disable, dedup + cache hit); full suite 118 passed.*
