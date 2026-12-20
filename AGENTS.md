# AGENTS.md — Retrotranslate

You are working on **Retrotranslate**, an all-in-one local retro game translation suite for **BizHawk** powered by local AI (**Qwen4** for Vision/Agentic Memory Hooking/Translation and **Whisper** for live audio subtitles).

## 1. Documentation First (Source of Truth)

Always read the relevant specification in `docs/` before proposing architecture changes or writing code:

- `README.md` — Project overview and directory layout
- `docs/01-architecture.md` — System boundaries, ROM-keyed profiles, and data flows
- `docs/02-bizhawk-bridge.md` — BizHawk Lua ↔ Python TCP JSON-Lines IPC protocol
- `docs/03-ai-pipelines.md` — Vision OCR (stability gate + integer upscaling), Agentic Memory Hooker, and WASAPI + Whisper STT
- `docs/04-overlay-and-ux.md` — Transparent overlay behavior and WebSocket message schemas
- `docs/05-roadmap-and-tasks.md` — Phased task list (`1.1`–`3.3`) and "done when" criteria

Do not invent conflicting IPC commands, WebSocket schemas, or directory layouts. If a spec needs an update, flag it clearly rather than silently diverging.

## 2. Tech Stack & Conventions

- **Emulator Bridge (`bridge/`):** BizHawk Lua (`bizhawk_bridge.lua`). Must be non-blocking inside `emu.frameadvance()` so the game never stutters. Connects to the Python backend (`127.0.0.1:8766`) via BizHawk's built-in `comm.socketServer*` using `{byte_length} {utf8_json}` framing and `poll`/`noop` turn-taking (see `docs/02-bizhawk-bridge.md`). Note: in BizHawk's NLua runtime, C# API functions have `type(fn) == "userdata"`, not `"function"`.
- **Core Backend (`backend/`):** Python 3.11+, `asyncio`, FastAPI + WebSockets, Pydantic v2, `pytest` for tests.
  - Use strict type hints on all functions and classes.
  - Keep functions small, modular, and testable offline (mock BizHawk TCP sockets and LLM responses in `backend/tests/`).
- **Local AI Client (`backend/app/llm/`):** Use `AsyncOpenAI` against a configurable OpenAI-compatible `base_url` (Ollama / LM Studio / `llama.cpp`). Never hardcode cloud-only APIs or secrets.
- **Overlay (`overlay/`):** Transparent, always-on-top web overlay (Tauri or Electron) communicating with the backend over `ws://127.0.0.1:8765/ws`.

## 3. Working Rules

1. **One Task at a Time:** Follow `docs/05-roadmap-and-tasks.md` sequentially unless asked otherwise.
2. **Test Everything You Write:** Add `pytest` unit tests for new Python modules and run them before reporting completion.
3. **No Hallucinated APIs:** Only use BizHawk Lua functions and Python libraries you have verified. If unsure about a BizHawk Lua API detail, state the assumption clearly.
4. **Keep Changes Scoped:** Only edit files needed for the current task.
