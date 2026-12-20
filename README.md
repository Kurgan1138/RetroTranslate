# Note: 
This is a 100% vibecoded by Gemini Hydrogen and Qwen4 run locally. But human tested by me. Feel free to fork it or do whatever with the code. Ultimately I was the ideas guy and tester for this project.
# Retrotranslate

An all-in-one, local-first, real-time retro game translation suite for **BizHawk**, powered by local AI (any OpenAI-compatible VLM/LLM server such as `llama.cpp`, Ollama, or LM Studio) and local **Whisper** (`faster-whisper`) for live audio subtitles.

Retrotranslate replaces the traditional multi-app setup (memory hooker + OCR tool + external translator/overlay) with a single unified pipeline.

---

## Features

1. **Vision OCR + Translation (Universal Fallback)**
   - Captures crisp, unscaled dialogue regions directly from BizHawk.
   - Frame-stability gating waits for typewriter text to finish printing and tolerates blinking cursors / animated backgrounds.
   - Built-in text isolation filters (**Off / White / Yellow**) with a live **Preview** window to clean up colored text over busy or translucent boxes.
   - Translates via a local OpenAI-compatible server with rolling dialogue context, per-game glossary, optional custom translation prompt, and SQLite caching.
2. **Agentic Memory Hooking & `.tbl` Probing**
   - Uses LLM tool-calling + deterministic RAM pre-scanning to locate dialogue buffers in emulator RAM (Shift-JIS, EUC-JP, UTF-8, or custom `.tbl`).
   - Supports 16×16 SNES BG tilemaps (`tile16`) and includes an active prober (`backend/probe_tbl.py`) with `--merge` to map custom font sheets directly from BizHawk.
   - Saves reusable per-ROM profiles under `profiles/<rom_hash>.json` (auto-loaded on boot).
3. **Live Audio Subtitles (No-Subtitle Cutscenes)**
   - Captures BizHawk's process audio via Windows WASAPI loopback (ignoring other apps), runs Silero VAD + `faster-whisper` (defaulting to `kotoba-tech/kotoba-whisper-v2.0-faster`), and renders live translated subtitles for voiced games.
4. **Transparent Electron Overlay**
   - Tracks the BizHawk window automatically and uses hover-based click-through so gameplay isn't blocked.
   - Draggable **translation box** and **preview window** (positions persist via `localStorage`).
   - Optional per-game **Prompt** editor for tuning translation tone/style.
   - Clean one-click shutdown via **Quit**, `Ctrl+Shift+Q`, or `stop_all.ps1`.

---

## Prerequisites

- **Windows 10/11** (required for WASAPI process loopback and Win32 window tracking)
- **Python 3.11+**
- **Node.js & npm** (for the Electron overlay)
- **BizHawk** (extract into `bizhawk/` so `bizhawk\EmuHawk.exe` exists)
- A **local OpenAI-compatible LLM/VLM server** (`llama.cpp`, Ollama, LM Studio, etc.) running a multimodal model that supports vision + tool calling

---

## Setup

1. **Install Python dependencies**
   ```powershell
   pip install -r backend/requirements.txt
   ```
   *(Or install from `pyproject.toml`: `pip install -e ".[stt,dev]"`, dropping `stt` if you don't need audio subtitles.)*

2. **Install overlay dependencies**
   ```powershell
   npm install --prefix overlay
   ```

3. **Place BizHawk** in `bizhawk\` (gitignored).

4. **Configure your local AI server (optional env vars)**

   | Variable | Default | Purpose |
   | :--- | :--- | :--- |
   | `RT_LLM_BASE_URL` | `http://127.0.0.1:9931/v1` | OpenAI-compatible API endpoint |
   | `RT_LLM_API_KEY` | `not-needed` | API key (ignored by most local servers) |
   | `RT_VISION_MODEL` | `qwen4-vl` | Vision model name for OCR / probing |
   | `RT_TEXT_MODEL` | `qwen4` | Text model name for translation / hooking |
   | `RT_WHISPER_MODEL` | `kotoba-tech/kotoba-whisper-v2.0-faster` | `faster-whisper` model ID (cached in `.hf_cache/`) |

---

## Usage

### Launch & Shutdown

```powershell
# Start backend hub, Electron overlay, and BizHawk
.\start_all.ps1

# Or boot directly into a ROM
.\start_all.ps1 -Rom "C:\path\to\game.zip"

# Cleanly shut down backend and overlay (add -IncludeBizHawk to close EmuHawk too)
.\stop_all.ps1
.\stop_all.ps1 -IncludeBizHawk
```

You can also click **Quit** on the overlay or press `Ctrl+Shift+Q`.

### Overlay Controls

| Button | Action |
| :--- | :--- |
| **History** | Toggle the recent translation/subtitle log |
| **Hook** | Start the guided 3-step Auto-Hook agent (`Next (2/3)` / `Next (3/3)`) |
| **OCR** | Toggle continuous Vision OCR (handy for cutscenes that swap RAM layouts) |
| **Filter** | Cycle text isolation filter (`Off` → `White` → `Yellow`) |
| **Preview** | Show the cropped/filtered frame sent to the VLM (drag to move, click to close) |
| **Prompt** | Edit an optional per-game translation prompt (saved to `profiles/<rom_hash>.json`) |
| **Region** | Draw the dialogue-box ROI over BizHawk |
| **STT** | Toggle live WASAPI + Whisper audio subtitles |
| **Quit** | Gracefully shut down Retrotranslate |

Both the **translation box** and **preview window** can be dragged anywhere over the emulator window and remember their position.

### Active `.tbl` Prober (Optional, for custom-encoded 8/16-bit games)

With a dialogue box visible (unpaused) in BizHawk:

```powershell
python backend/probe_tbl.py --domain WRAM --addr 0x4806 --tile16 --attr 0x2000 `
  --start 0x080 --end 0x3EE --batch 8 --filter white --merge
```

- `--merge` updates the existing `profiles/<rom_hash>.tbl` in place instead of overwriting manual fixes.
- Tip: Match `--attr` to the tile palette shown in BizHawk's RAM Search so `--filter white` / `--filter yellow` isolates the probed glyphs cleanly.

---

## Running Tests

```powershell
python -m pytest bridge/tests/ backend/tests/
```

---

## Documentation

- [01 — System Architecture](docs/01-architecture.md)
- [02 — BizHawk Lua Bridge & IPC Protocol](docs/02-bizhawk-bridge.md)
- [03 — AI Pipelines (Vision, Memory Agent, Audio STT)](docs/03-ai-pipelines.md)
- [04 — Overlay & UX Specification](docs/04-overlay-and-ux.md)
- [05 — Phased Roadmap & Agent Task Breakdown](docs/05-roadmap-and-tasks.md)

---

## Repository Layout

```text
Retrotranslate/
├── start_all.ps1           # Launch hub, overlay, and BizHawk
├── stop_all.ps1            # Clean shutdown script
├── docs/                   # Design & architecture specifications
├── bridge/
│   ├── bizhawk_bridge.lua  # Non-blocking BizHawk Lua bridge
│   └── tests/              # Bridge smoke tests
├── backend/
│   ├── run_hub.py          # FastAPI + WebSocket entrypoint
│   ├── probe_tbl.py        # Active .tbl / tile16 font-sheet prober
│   ├── app/
│   │   ├── main.py         # Hub orchestrator & WebSocket API
│   │   ├── bridge_client.py# TCP IPC server for BizHawk
│   │   ├── window_tracker.py # Win32 DPI-aware BizHawk tracker
│   │   ├── vision/         # Crop, upscale, text filter, stability gate
│   │   ├── memory/         # RAM scanner, differ, .tbl, solver, agent
│   │   ├── audio/          # WASAPI loopback, VAD, faster-whisper
│   │   └── llm/            # OpenAI-compatible client, translator, cache
│   └── tests/              # Unit & integration tests
├── overlay/                # Transparent Electron overlay app
├── profiles/               # User ROM profiles, .tbl files, cache (gitignored)
└── bizhawk/                # Local BizHawk install (gitignored)
```
