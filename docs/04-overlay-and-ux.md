# 04 — Overlay & UX Specification

## Windowing & Behavior

The overlay is a **transparent, frameless, always-on-top** Tauri or Electron window that tracks BizHawk's client area on Windows.

### Operating Modes
1. **Click-Through Play Mode (Default):**
   - `WS_EX_TRANSPARENT` / `setIgnoreMouseEvents(true, { forward: true })` so clicks pass straight through to BizHawk.
   - Only small interactive floating pills (e.g., `[History]`, `[Hook]`, `[Region]`, `[STT]`) opt in to mouse events.
2. **Interactive / Setup Mode (Toggle via Global Hotkey, e.g., `Ctrl+Shift+T`):**
   - Enables dragging/resizing the **Dialogue ROI Box** over the game's text box.
   - Opens the **History & Glossary Drawer** to edit character names or re-translate a line.

### BizHawk Window Tracking
- Backend (or Tauri Rust layer) polls `EmuHawk.exe` window rect (`GetWindowRect` / `GetClientRect`) at ~10 Hz (or via WinEventHook `EVENT_OBJECT_LOCATIONCHANGE`) and repositions/resizes the overlay to match BizHawk seamlessly.

---

## UI Components

1. **Translation Box (Dialogue Mode)**
   - Configurable position (bottom, top, or anchored over the captured dialogue box).
   - High-contrast semi-transparent dark backdrop (`rgba(15, 15, 20, 0.85)`) with clean sans-serif typography, optional speaker badge, and subtle fade-in/out.
2. **Subtitle Lane (Audio STT Mode)**
   - Distinct compact subtitle bar for voiced cutscenes so it doesn't collide with on-screen dialogue boxes.
   - Auto-clears after `ttl_ms`.
3. **Status Pill**
   - Shows active mode: `🟢 MEM HOOK` | `🟡 VISION OCR` | `🎙️ STT ON` | `⏸️ PAUSED`
   - Shows current ROM name and latency (e.g., `140ms`).
4. **History & Glossary Drawer**
   - Scrollable log of `[Source Text] → [Translated Text]` for the current session.
   - Quick "Add to Glossary" button on any term so Qwen4 uses consistent names going forward.
5. **Auto-Hook Wizard Modal**
   - Step-by-step prompt guiding the user through advancing 3 dialogue boxes while the Memory Agent snapshots RAM.

---

## WebSocket Protocol (`ws://127.0.0.1:8765/ws`)

### Backend → Overlay Events

```json
{
  "type": "translation",
  "source": "memory_hook",
  "speaker": "マール",
  "original": "ねえ、クロノ！早く行こうよ！",
  "translated": "Hey, Crono! Let's hurry up and go!",
  "latency_ms": 185,
  "cached": false
}
```

```json
{
  "type": "subtitle",
  "original": "待て、逃がすな！",
  "translated": "Wait, don't let him escape!",
  "ttl_ms": 4500
}
```

```json
{
  "type": "status",
  "bridge_connected": true,
  "rom_name": "Chrono Trigger (Japan)",
  "rom_hash": "A1B2C3D4",
  "mode": "vision",
  "stt_enabled": false
}
```

### Overlay → Backend Commands

```json
{"type": "set_roi", "x": 16, "y": 152, "w": 224, "h": 56}
{"type": "trigger_ocr"}
{"type": "start_auto_hook"}
{"type": "toggle_stt", "enabled": true}
{"type": "update_glossary", "term": "クロノ", "translation": "Crono"}
```
