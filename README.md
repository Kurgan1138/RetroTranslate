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
   - **Auto** ROI mode detects moving dialogue boxes via text-cluster tracking, plus a manual **Translate** button (falls back to full frame if no ROI is set).
   - Translates via a local OpenAI-compatible server with rolling dialogue context, per-game glossary, optional custom translation prompt, `max_tokens` loop protection, and SQLite caching.
2. **Agentic Memory Hooking, `.tbl` Solver & Font Dumper**
   - Uses LLM tool-calling + deterministic RAM pre-scanning to locate dialogue buffers in emulator RAM (Shift-JIS, CP932, EUC-JP, ASCII, UTF-8, **PC-98 Text VRAM `pc98_tvram`**, **little/big-endian JIS X 0208 `jis_le`/`jis_be`**, or custom `.tbl`).
   - Includes a **zero-LLM fast path** for fixed dialogue buffers and a vectorized **script-pointer hook finder** (`backend/app/memory/pointer.py`) for VNs/RPGs that load whole scenario scripts into RAM and advance a 2- or 4-byte cursor.
   - Deterministic `.tbl` solver supports single-byte, 16-bit (`stride=2`), and 16×16 SNES BG tilemaps (`tile16`, `stride=4, mask=0x03FF`).
   - Includes a **non-destructive VRAM/CHR font-sheet dumper** (`backend/dump_font.py` for `nes_2bpp`, `gb_2bpp`, `snes_2bpp`, `snes_4bpp`) with grayscale outline rendering (`--fg-min 2 --gray`) and direct VLM `.tbl` generation.
   - Also includes an active prober (`backend/probe_tbl.py`) with `--merge` for games whose fonts can't be read straight from VRAM.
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
| **Translate** | Capture and translate the current frame immediately (full frame if no ROI) |
| **Cancel** | Appears while an AI call or Auto-Hook is active; aborts it immediately |
| **Filter** | Cycle text isolation filter (`Off` → `White` → `Yellow`) |
| **Preview** | Show the cropped/filtered frame sent to the VLM (drag to move, click to close) |
| **Prompt** | Edit an optional per-game translation prompt or click **Clear Cache** for the current game (saved to `profiles/<rom_hash>.json`) |
| **Auto** | Auto-track moving dialogue boxes using the active text filter |
| **Region** | Draw the dialogue-box ROI over BizHawk |
| **STT** | Toggle live WASAPI + Whisper audio subtitles |
| **Quit** | Gracefully shut down Retrotranslate |

Both the **translation box** and **preview window** can be dragged anywhere over the emulator window and remember their position.

### VRAM / CHR Font-Sheet Dumper (Recommended for Static Fonts)

Read raw uncompressed tile graphics straight from BizHawk (`CHR ROM` or `VRAM`) or an offline `.bin`/`.chr` dump with **zero memory poking** and **zero dialogue bleed-through**:

```powershell
# 1. Dump a crisp grayscale sheet to locate your font's tile range (e.g. SNES BG3 2bpp):
python backend/dump_font.py --domain VRAM --format snes_2bpp --mode 16x16 `
  --fg-min 2 --gray --start 0x680 --end 0x9EE --out font_slice.png

# 2. Auto-read rows into profiles/<rom_hash>.tbl (merging with existing entries):
python backend/dump_font.py --domain VRAM --format snes_2bpp --mode 16x16 `
  --fg-min 2 --gray --start 0x680 --end 0x9EE --tbl-base 0x600 --read-tbl --merge
```

- Supported formats: `nes_2bpp`, `gb_2bpp`, `snes_2bpp` (BG3 text layers), `snes_4bpp`.
- `--gray` renders outline/shadow indices below `--fg-min` as light gray so thin kanji strokes stay legible for VLMs.
- `--tbl-base` subtracts a VRAM charbase offset so `.tbl` keys match WRAM tilemap IDs.
- Keeps BizHawk connected until the script exits cleanly (interactive ENTER prompt, `--delay`, or `--no-prompt`).

### Active `.tbl` Prober (Optional Fallback)

With a dialogue box visible (unpaused) in BizHawk:

```powershell
python backend/probe_tbl.py --domain WRAM --addr 0x4806 --tile16 --attr 0x2000 `
  --start 0x080 --end 0x3EE --batch 8 --filter white --merge
```

- `--merge` updates the existing `profiles/<rom_hash>.tbl` in place instead of overwriting manual fixes.
- Tip: Match `--attr` to the tile palette shown in BizHawk's RAM Search so `--filter white` / `--filter yellow` isolates the probed glyphs cleanly.

---

## Batch Script Translator (Optional, Pre-Populate Cache)

For games where you have extracted script files and know the encoding, pre-translate entire scenes into `profiles/translations.db` with full-scene context for **0ms** cache hits during live play:

```powershell
# Preview line count without calling the LLM:
python backend/batch_translate.py path/to/*.S --encoding jis_le --dry-run

# Translate in ID-keyed batches (resumable, uses profile glossary & prompt):
python backend/batch_translate.py path/to/*.S --rom-hash <ROM_HASH> `
  --encoding jis_le --batch-size 8 --resume
```

- Supports `jis_le`, `jis_be`, `pc98_tvram`, `shift_jis`, `cp932`, `euc_jp`, and `utf-8` (including PowerShell wildcards).
- `TranslationCache.get()` automatically falls back to normalized keys (ignoring whitespace/newlines and common script control markers).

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
│   ├── batch_translate.py  # Local batch script translator into SQLite cache
│   ├── dump_font.py        # Non-destructive VRAM/CHR font-sheet dumper
│   ├── probe_tbl.py        # Active .tbl / tile16 font-sheet prober
│   ├── app/
│   │   ├── main.py         # Hub orchestrator & WebSocket API
│   │   ├── bridge_client.py# TCP IPC server for BizHawk
│   │   ├── window_tracker.py # Win32 DPI-aware BizHawk tracker
│   │   ├── vision/         # Crop, upscale, text filter, stability gate
│   │   ├── memory/         # RAM scanner, differ, .tbl, solver, pointer, agent
│   │   ├── audio/          # WASAPI loopback, VAD, faster-whisper
│   │   └── llm/            # OpenAI-compatible client, translator, cache
│   └── tests/              # Unit & integration tests
├── overlay/                # Transparent Electron overlay app
├── profiles/               # User ROM profiles, .tbl files, cache (gitignored)
├── tools/                  # Optional local utilities (gitignored)
└── bizhawk/                # Local BizHawk install (gitignored)
```
