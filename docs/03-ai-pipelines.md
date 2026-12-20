# 03 — AI Pipelines (Vision, Memory Agent, Audio STT)

All LLM/VLM calls use an OpenAI-compatible client (`AsyncOpenAI`) pointing to a configurable local endpoint (e.g., `http://localhost:11434/v1` for Ollama or `http://localhost:1234/v1` for LM Studio), defaulting to **Qwen4** (with Vision + Tool Calling support).

---

## 1. Vision OCR & Translation Pipeline

### Frame Stability & Preprocessing
1. **ROI Crop:** Crop the raw BizHawk frame to the user-selected dialogue box `(x, y, w, h)`.
2. **Stability Gate (Debounce):**
   - Compute a fast hash (e.g., `xxhash` or downsampled MSE diff) of the cropped region.
   - State machine: `IDLE` → `CHANGING` (typewriter printing) → `STABLE` (unchanged for `200ms`).
   - Only emit a `FrameReady` event when transitioning to `STABLE` and the hash differs from the last translated frame.
3. **Pixel-Font Upscaling:**
   - Retro 8×8 / 16×16 bitmap kanji look terrible when bilinearly blurred, and tiny raw crops can confuse VLMs.
   - Upscale using **nearest-neighbor (`Image.NEAREST`)** by `2×` or `3×` (so each pixel becomes a crisp 2×2 or 3×3 block) before base64 encoding.

### Two-Stage vs. Single-Stage Prompting
- **Fast Mode (Single-Pass):** Ask Qwen4-VL to output strict JSON:
  ```json
  {"source_text": "勇者よ、よく来た！", "speaker": "King", "translation": "Hero, welcome!"}
  ```
- **Context-Aware Mode (Recommended):**
  - Stage 1 (VLM): Extract exact `source_text` only.
  - Check **Exact Translation Cache** (SQLite/dict keyed by `(rom_hash, source_text)`). Cache hit = instant 0ms response!
  - Stage 2 (Text LLM): Translate with:
    - Last 5–10 dialogue lines (rolling context window).
    - Per-game **Glossary** (e.g., `{"ロト": "Loto", "勇者": "Hero"}`).

---

## 2. Agentic Memory Hooker Pipeline

The goal is to replace Vision OCR with direct RAM/VRAM reading whenever possible.

### Why Retro Text Is Tricky
- **32-bit / CD consoles (PS1, Saturn, PC-Engine CD):** Usually Shift-JIS, EUC-JP, or ASCII. Can be found by direct byte-pattern scanning.
- **8-bit / 16-bit consoles (NES, SNES, Genesis, GB):** Almost always use **custom tile encodings** (e.g., `0x80 = あ`, `0x81 = い`) stored in WRAM text buffers or VRAM nametables, with control bytes (`0xFE` = newline, `0xFF` = end).

### Agentic Discovery Workflow
1. User clicks **"Auto-Hook Dialogue"** in the overlay.
2. Backend runs a guided 3-step capture:
   - *Step 1:* Capture frame + snapshot `WRAM` (and `VRAM` if small). Qwen4-VL transcribes visible text `T1`.
   - *Step 2:* User advances to next dialogue box. Capture frame + snapshot `WRAM`. Qwen4-VL transcribes `T2`.
   - *Step 3:* User advances once more. Capture frame + snapshot `WRAM`. Qwen4-VL transcribes `T3`.
3. **Qwen4 Agent Loop** receives `T1, T2, T3` and the following tools:

| Tool | Description |
| :--- | :--- |
| `search_encoding(snapshots, texts, encodings)` | Scans for Shift-JIS / UTF-8 / ASCII matches across snapshots. |
| `diff_changed_regions(snap1, snap2, snap3)` | Finds contiguous RAM ranges that changed across all 3 dialogue steps and roughly match text lengths (`len(T1)`, `len(T2)`, `len(T3)`). |
| `inspect_bytes(domain, addr, length)` | Returns hex dump of candidate buffer across the 3 snapshots. |
| `propose_tbl(mappings)` | Tests a candidate byte→char `.tbl` dictionary against the 3 snapshots and scores how closely it reproduces `T1, T2, T3`. |
| `register_hook(domain, addr, length, encoding_or_tbl, end_bytes)` | Saves the hook to the ROM profile and activates `set_watches` in BizHawk. |

### Profile Persistence (`profiles/<rom_hash>.json`)
```json
{
  "rom_name": "Chrono Trigger (Japan)",
  "rom_hash": "A1B2C3D4",
  "vision_roi": {"x": 16, "y": 152, "w": 224, "h": 56},
  "memory_hook": {
    "enabled": true,
    "domain": "WRAM",
    "addr": 49152,
    "length": 256,
    "encoding": "custom_tbl",
    "end_bytes": [0],
    "control_bytes": {"1": "\n"},
    "tbl_path": "profiles/A1B2C3D4.tbl"
  },
  "glossary": {
    "クロノ": "Crono",
    "マール": "Marle"
  }
}
```

---

## 3. Live Audio STT Pipeline (Phase 3)

Designed for voiced cutscenes without subtitles (e.g., PC-Engine CD, Sega CD, PS1).

1. **Audio Capture (Windows WASAPI Process Loopback)**
   - Target `EmuHawk.exe` PID specifically (using `pyaudiowpatch` or a small Rust/C++ WASAPI helper) so system notifications, browser audio, or Discord are excluded.
   - Resample to **16 kHz mono float32** for VAD/Whisper.
2. **Voice Activity Detection (Silero VAD)**
   - Filters out pure BGM/silence.
   - Buffers speech segments up to max `6–8s` (or splits on `400ms` pause) so subtitles appear promptly without cutting off mid-sentence.
3. **Transcription (`faster-whisper`)**
   - Model: `large-v3-turbo` or `medium` (configurable), `language="ja"`, `vad_filter=False` (already gated by Silero).
   - Pass `initial_prompt` seeded with game glossary terms (character/place names) to dramatically reduce proper-noun hallucinations.
4. **Translation & Subtitle Output**
   - Stream transcript → Qwen4 Text translator (with rolling context) → emit `subtitle` event to Overlay with an auto-expire TTL (e.g., 4–6 seconds).
