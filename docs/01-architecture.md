# 01 — System Architecture

## High-Level Design

Retrotranslate is split into three decoupled processes communicating over localhost:

```text
┌──────────────────────────────────┐
│            BizHawk               │
│  ┌────────────────────────────┐  │
│  │    bizhawk_bridge.lua      │  │
│  └─────────────┬──────────────┘  │
└────────────────┼─────────────────┘
                 │ TCP (JSON-Lines, localhost)
┌────────────────▼─────────────────┐
│      Python Core Backend         │
│  ┌────────────────────────────┐  │
│  │   Orchestrator / EventBus  │  │
│  └──┬──────────┬───────────┬──┘  │
│     │          │           │     │
│  ┌──▼───┐  ┌───▼────┐  ┌───▼──┐  │
│  │Vision│  │ Memory │  │Audio │  │
│  │Pipe  │  │ Agent  │  │ STT  │  │
│  └──┬───┘  └───┬────┘  └───┬──┘  │
│     └──────────┼───────────┘     │
│                ▼                 │
│     Translation & Glossary       │
│     (OpenAI-compat Qwen4)        │
└────────────────┬─────────────────┘
                 │ WebSocket (ws://127.0.0.1:8765/ws)
┌────────────────▼─────────────────┐
│       Transparent Overlay        │
│    (Tauri / Electron Window)     │
└──────────────────────────────────┘
```

---

## Core Design Principles

1. **Non-Blocking Emulator Loop**
   - BizHawk runs at 60fps. `bizhawk_bridge.lua` must never block waiting on an LLM response.
   - All heavy work (image hashing, VLM inference, Whisper, translation) runs asynchronously in the Python backend.
2. **ROM-Keyed Profiles**
   - Everything learned about a game—dialogue crop coordinates, memory hook addresses, `.tbl` character mappings, character name glossaries, and system prompts—is saved under a profile keyed by BizHawk's ROM hash (`gameinfo.getromhash()`).
3. **Graceful Degradation**
   - **Tier 1 (Best):** Memory Hook active → 0ms text extraction, 100% accurate, only LLM translation latency.
   - **Tier 2 (Universal):** Vision OCR active → works on any game/core with zero reverse-engineering.
   - **Tier 3 (Audio):** Live STT subtitles → runs alongside either Tier 1 or Tier 2 for voiced cutscenes.
4. **Provider-Agnostic AI**
   - All LLM/VLM calls go through a thin OpenAI-compatible client (`base_url`, `api_key`, `model`) so users can swap between Ollama, LM Studio, `llama.cpp`, or cloud fallbacks without changing pipeline code.

---

## Data Flow Summary

### A. Vision Translation Flow
1. User defines (or auto-detects) a dialogue box ROI `(x, y, w, h)` in the overlay.
2. Backend polls `capture_frame` from BizHawk at ~10–15 Hz (or on a frame-interval).
3. Backend crops the ROI and computes a perceptual/pixel hash.
4. **Stability Gate:** When pixels change and then remain identical for `debounce_ms` (default ~200ms), the frame is marked stable.
5. Backend integer-upscales the crop (nearest-neighbor 2×/3×) and sends it to Qwen4-VL (either single-pass OCR+Translate or two-step OCR → Glossary-aware Translate).
6. Translated text is emitted over WebSocket to the Overlay and saved to the session history.

### B. Agentic Memory Discovery Flow
1. User triggers **"Auto-Hook Text"** while dialogue is on screen.
2. Backend asks Qwen4-VL to transcribe the visible dialogue.
3. User advances 2–3 dialogue boxes while the backend takes RAM/VRAM snapshots via `bizhawk_bridge.lua`.
4. Qwen4 (agent loop) invokes memory tools (`diff_snapshots`, `search_text`, `infer_table`) to locate the text buffer or pointer.
5. Once verified, the hook is saved to the ROM profile and switches the active pipeline from Vision to Memory Watching.

### C. Live Audio Subtitle Flow (Phase 3)
1. Backend attaches a Windows WASAPI process-loopback stream to `EmuHawk.exe`.
2. Silero VAD segments speech from silence/BGM.
3. Speech chunks are transcribed by `faster-whisper` (`language="ja"`, etc.).
4. Transcript + game glossary are sent to Qwen4 for fast translation.
5. Subtitles are pushed to a dedicated subtitle lane on the Overlay.
