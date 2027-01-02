// Overlay renderer: WebSocket client + UI per docs/04-overlay-and-ux.md.
const WS_URL = "ws://127.0.0.1:8765/ws";

const $ = (id) => document.getElementById(id);
const roiLayer = $("roi-layer");
const roiBox = $("roi-box");
const statusPill = $("status-pill");
const translationBox = $("translation-box");
const historyDrawer = $("history-drawer");
const historyList = $("history-list");
const promptBox = $("prompt-box");
const promptInput = $("prompt-input");

let setupMode = false;
let dragging = null; // {startX, startY}
let panelDrag = null; // {el, key, offsetX, offsetY, startX, startY, moved, onClick}
let roi = null; // {x, y, w, h} in window pixels
let roiTarget = "dialogue"; // "dialogue" | "menu"
let hookWaitingStep = false;
let frameW = 256;
let frameH = 224;
const FILTER_MODES = ["none", "white", "yellow"];
const FILTER_LABELS = { none: "Filter: Off", white: "Filter: White", yellow: "Filter: Yellow" };
let ocrFilter = "none";
let subtitleTimer = null;

let ws = null;
function connect() {
  const sock = new WebSocket(WS_URL);
  ws = sock;
  sock.onmessage = (ev) => handle(JSON.parse(ev.data));
  sock.onclose = () => {
    if (ws === sock) ws = null;
    setTimeout(connect, 1000);
  };
  sock.onerror = () => sock.close();
}
connect();

function send(msg) {
  if (ws && ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify(msg));
}

function handle(msg) {
  switch (msg.type) {
    case "window_rect":
      window.overlay.setBounds(msg);
      break;
    case "status":
      renderStatus(msg);
      break;
    case "translation":
      renderTranslation(msg);
      break;
    case "menu_translation":
      $("menu-text").textContent = msg.translated;
      $("menu-box").classList.remove("hidden");
      $("status-latency").textContent = ` ${msg.cached ? "0ms" : msg.latency_ms + "ms"}`;
      break;
    case "subtitle":
      renderSubtitle(msg);
      break;
    case "ocr_preview":
      renderPreview(msg);
      break;
    case "ack":
      if (
        msg.cmd === "start_auto_hook" ||
        msg.cmd === "cancel_llm" ||
        msg.cmd === "clear_cache"
      )
        flashStatus(msg.note);
      break;
    case "auto_hook":
      handleAutoHook(msg);
      break;
    case "shutdown":
      window.overlay.quit();
      break;
  }
}

function handleAutoHook(msg) {
  const btn = $("pill-hook");
  if (msg.stage === "waiting_advance") {
    hookWaitingStep = true;
    btn.textContent = `Next (${msg.step}/3)`;
    btn.classList.add("active");
    flashStatus(`Advance dialogue, then click Next (${msg.step}/3)`);
  } else if (msg.stage === "capturing") {
    hookWaitingStep = false;
    btn.textContent = `Step ${msg.step}/3...`;
    flashStatus(`Capturing step ${msg.step}/3...`);
  } else if (msg.stage === "done") {
    hookWaitingStep = false;
    btn.textContent = "Hook";
    btn.classList.remove("active");
    flashStatus("Hooked!");
  } else if (msg.stage === "no_hook" || msg.stage === "error") {
    hookWaitingStep = false;
    btn.textContent = "Hook";
    btn.classList.remove("active");
    flashStatus(msg.error || "Hook not found");
  }
}

function renderStatus(msg) {
  $("status-dot").textContent = msg.bridge_connected ? "🟢" : "⚪";
  const scriptTotal = typeof msg.script_total === "number" ? msg.script_total : 0;
  const scriptIdx = typeof msg.script_index === "number" ? msg.script_index : 0;
  const scriptActive = Boolean(msg.script_mode);
  $("status-mode").textContent = scriptActive
    ? scriptTotal > 0
      ? `SCRIPT ${scriptIdx + 1}/${scriptTotal}`
      : "SCRIPT"
    : msg.mode === "memory_hook"
      ? "MEM HOOK"
      : msg.mode === "vision"
        ? "VISION OCR"
        : "OFF";
  $("pill-script").classList.toggle("active", scriptActive);
  $("pill-prev").classList.toggle("hidden", !scriptActive || scriptTotal <= 0);
  $("pill-next").classList.toggle("hidden", !scriptActive || scriptTotal <= 0);
  $("status-rom").textContent = msg.rom_name ? ` ${msg.rom_name}` : "";
  $("pill-stt").classList.toggle("active", Boolean(msg.stt_enabled));
  if (typeof msg.frame_w === "number" && msg.frame_w > 0) frameW = msg.frame_w;
  if (typeof msg.frame_h === "number" && msg.frame_h > 0) frameH = msg.frame_h;
  if (typeof msg.ocr_enabled === "boolean") {
    $("pill-ocr").classList.toggle("active", msg.ocr_enabled && msg.mode === "vision");
  }
  if (typeof msg.auto_roi === "boolean") {
    $("pill-auto").classList.toggle("active", msg.auto_roi);
  }
  if (typeof msg.ocr_filter === "string" && FILTER_LABELS[msg.ocr_filter]) {
    ocrFilter = msg.ocr_filter;
    $("pill-filter").textContent = FILTER_LABELS[ocrFilter];
    $("pill-filter").classList.toggle("active", ocrFilter !== "none");
  }
  if (typeof msg.llm_busy === "boolean") {
    $("pill-cancel").classList.toggle("hidden", !msg.llm_busy);
  }
  if (typeof msg.custom_prompt === "string") {
    $("pill-prompt").classList.toggle("active", msg.custom_prompt.trim().length > 0);
    if (document.activeElement !== promptInput) {
      promptInput.value = msg.custom_prompt;
    }
  }
}

function renderTranslation(msg) {
  $("translated-text").textContent = msg.translated;
  const badge = $("speaker-badge");
  if (msg.speaker) {
    badge.textContent = msg.speaker;
    badge.classList.remove("hidden");
  } else {
    badge.classList.add("hidden");
  }
  translationBox.classList.remove("hidden");
  clampPanelToViewport(translationBox);
  $("status-latency").textContent = ` ${msg.latency_ms}ms`;
  const row = document.createElement("div");
  row.className = "history-row";
  row.textContent = `${msg.original} → ${msg.translated}`;
  historyList.prepend(row);
}

function renderSubtitle(msg) {
  const bar = $("subtitle-bar");
  $("subtitle-text").textContent = msg.translated;
  bar.classList.remove("hidden");
  const ttl = Number(msg.ttl_ms) > 0 ? Number(msg.ttl_ms) : 4500;
  if (subtitleTimer) clearTimeout(subtitleTimer);
  subtitleTimer = setTimeout(() => {
    bar.classList.add("hidden");
    subtitleTimer = null;
  }, ttl);
  const row = document.createElement("div");
  row.className = "history-row";
  row.textContent = `${msg.original} → ${msg.translated}`;
  historyList.prepend(row);
}

function renderPreview(msg) {
  $("preview-label").textContent = `Preview (${FILTER_LABELS[msg.filter] || msg.filter}) — click to close`;
  $("preview-img").src = msg.data_url;
  $("preview-box").classList.remove("hidden");
}

function flashStatus(text) {
  $("status-latency").textContent = ` ${text}`;
}

// -- setup mode / ROI --------------------------------------------------------
function setSetupMode(enabled, target = "dialogue") {
  setupMode = Boolean(enabled);
  roiTarget = target;
  roiBox.style.borderColor = target === "menu" ? "#ffc107" : "";
  roiLayer.classList.toggle("hidden", !setupMode);
  window.overlay.setIgnoreMouse(!setupMode);
  document.body.classList.toggle("setup", setupMode);
}

window.overlay.onSetupMode(() => setSetupMode(!setupMode));

function quitAll() {
  send({ type: "shutdown" });
  setTimeout(() => window.overlay.quit(), 150);
}

window.overlay.onQuit(quitAll);

$("pills").addEventListener("click", (e) => {
  const btn = e.target && e.target.closest("button");
  if (btn) {
    btn.blur();
    if (!setupMode) window.overlay.blur();
  }
});

$("pill-region").addEventListener("click", () => setSetupMode(!setupMode, "dialogue"));
$("pill-menu").addEventListener("click", () => {
  send({ type: "translate_menu" });
  flashStatus("Menu...");
});
$("pill-menu-region").addEventListener("click", () => setSetupMode(!setupMode, "menu"));
$("menu-box").addEventListener("click", () => {
  $("menu-box").classList.add("hidden");
});
$("pill-auto").addEventListener("click", () => {
  const next = !$("pill-auto").classList.contains("active");
  $("pill-auto").classList.toggle("active", next);
  send({ type: "set_auto_roi", enabled: next });
});
$("pill-now").addEventListener("click", () => {
  send({ type: "translate_now" });
  flashStatus("Translating...");
});
$("pill-history").addEventListener("click", () => {
  historyDrawer.classList.toggle("hidden");
});
$("pill-hook").addEventListener("click", () => {
  if (hookWaitingStep) {
    send({ type: "hook_next_step" });
  } else {
    send({ type: "start_auto_hook" });
  }
});
$("pill-script").addEventListener("click", () => {
  const next = !$("pill-script").classList.contains("active");
  $("pill-script").classList.toggle("active", next);
  send({ type: "script_toggle", enabled: next });
});
$("pill-prev").addEventListener("click", () => {
  send({ type: "script_step", delta: -1 });
});
$("pill-next").addEventListener("click", () => {
  send({ type: "script_step", delta: 1 });
});
$("pill-ocr").addEventListener("click", () => {
  const next = !$("pill-ocr").classList.contains("active");
  $("pill-ocr").classList.toggle("active", next);
  send({ type: "toggle_ocr", enabled: next });
});
$("pill-cancel").addEventListener("click", () => {
  send({ type: "cancel_llm" });
  $("pill-cancel").classList.add("hidden");
  flashStatus("Cancelling...");
});
$("pill-filter").addEventListener("click", () => {
  const next = FILTER_MODES[(FILTER_MODES.indexOf(ocrFilter) + 1) % FILTER_MODES.length];
  ocrFilter = next;
  $("pill-filter").textContent = FILTER_LABELS[next];
  $("pill-filter").classList.toggle("active", next !== "none");
  send({ type: "set_ocr_filter", mode: next });
  send({ type: "preview_ocr" });
});
$("pill-preview").addEventListener("click", () => send({ type: "preview_ocr" }));
$("pill-prompt").addEventListener("click", () => {
  promptBox.classList.toggle("hidden");
  if (!promptBox.classList.contains("hidden")) {
    window.overlay.setIgnoreMouse(false);
    promptInput.focus();
  }
});
$("prompt-save").addEventListener("click", () => {
  const val = promptInput.value.trim();
  send({ type: "set_custom_prompt", prompt: val });
  $("pill-prompt").classList.toggle("active", val.length > 0);
  promptBox.classList.add("hidden");
  window.overlay.blur();
});
$("prompt-clear-cache").addEventListener("click", () => {
  send({ type: "clear_cache" });
  flashStatus("Clearing cache...");
});
$("prompt-clear").addEventListener("click", () => {
  promptInput.value = "";
  send({ type: "set_custom_prompt", prompt: "" });
  $("pill-prompt").classList.remove("active");
});
$("prompt-close").addEventListener("click", () => {
  promptBox.classList.add("hidden");
  window.overlay.blur();
});
// -- draggable panels (translation box & OCR preview) ------------------------
function applySavedPosition(el, key) {
  try {
    const raw = localStorage.getItem(`rt.pos.${key}`);
    if (!raw) return;
    const pos = JSON.parse(raw);
    if (typeof pos.left === "number" && typeof pos.top === "number") {
      el.style.left = `${pos.left}px`;
      el.style.top = `${pos.top}px`;
      el.style.right = "auto";
      el.style.bottom = "auto";
    }
  } catch {}
}

function clampPanelToViewport(el) {
  if (!el || el.classList.contains("hidden")) return;
  if (el.style.left === "" && el.style.top === "") return;
  const W = window.innerWidth || 1;
  const H = window.innerHeight || 1;
  const rect = el.getBoundingClientRect();
  const maxLeft = Math.max(0, W - rect.width);
  const maxTop = Math.max(0, H - rect.height);
  const curLeft = parseFloat(el.style.left);
  const curTop = parseFloat(el.style.top);
  if (Number.isFinite(curLeft)) {
    el.style.left = `${Math.max(0, Math.min(curLeft, maxLeft))}px`;
  }
  if (Number.isFinite(curTop)) {
    el.style.top = `${Math.max(0, Math.min(curTop, maxTop))}px`;
  }
}

function makeDraggable(el, key, { onClick } = {}) {
  applySavedPosition(el, key);
  el.addEventListener("pointerdown", (e) => {
    if (setupMode || e.button !== 0) return;
    e.stopPropagation();
    const rect = el.getBoundingClientRect();
    panelDrag = {
      el,
      key,
      offsetX: e.clientX - rect.left,
      offsetY: e.clientY - rect.top,
      startX: e.clientX,
      startY: e.clientY,
      moved: false,
      onClick,
    };
    window.overlay.setIgnoreMouse(false);
    if (el.setPointerCapture) {
      try { el.setPointerCapture(e.pointerId); } catch {}
    }
  });
}

makeDraggable(translationBox, "translation");
makeDraggable($("preview-box"), "preview", {
  onClick: () => $("preview-box").classList.add("hidden"),
});
window.addEventListener("resize", () => {
  clampPanelToViewport(translationBox);
  clampPanelToViewport($("preview-box"));
});

$("pill-stt").addEventListener("click", () =>
  send({ type: "toggle_stt", enabled: !$("pill-stt").classList.contains("active") })
);
$("pill-quit").addEventListener("click", quitAll);

roiLayer.addEventListener("pointerdown", (e) => {
  dragging = { x: e.clientX, y: e.clientY };
  roi = { x: e.clientX, y: e.clientY, w: 0, h: 0 };
  roiBox.style.left = e.clientX + "px";
  roiBox.style.top = e.clientY + "px";
  roiBox.style.width = "0px";
  roiBox.style.height = "0px";
  roiBox.classList.remove("hidden");
  if (roiLayer.setPointerCapture) {
    try { roiLayer.setPointerCapture(e.pointerId); } catch {}
  }
});
window.addEventListener("pointermove", (e) => {
  if (panelDrag) {
    const dx = Math.abs(e.clientX - panelDrag.startX);
    const dy = Math.abs(e.clientY - panelDrag.startY);
    if (dx >= 4 || dy >= 4) panelDrag.moved = true;
    const W = window.innerWidth || 1;
    const H = window.innerHeight || 1;
    const rect = panelDrag.el.getBoundingClientRect();
    const left = Math.max(0, Math.min(W - rect.width, e.clientX - panelDrag.offsetX));
    const top = Math.max(0, Math.min(H - rect.height, e.clientY - panelDrag.offsetY));
    panelDrag.el.style.left = `${left}px`;
    panelDrag.el.style.top = `${top}px`;
    panelDrag.el.style.right = "auto";
    panelDrag.el.style.bottom = "auto";
    return;
  }
  if (!dragging && !setupMode) {
    let sel = "#status-pill, #pills, .pill, .pillbtn";
    if (!translationBox.classList.contains("hidden")) sel += ", #translation-box";
    if (!historyDrawer.classList.contains("hidden")) sel += ", #history-drawer";
    if (!promptBox.classList.contains("hidden")) sel += ", #prompt-box";
    if (!$("preview-box").classList.contains("hidden")) sel += ", #preview-box";
    const overUi = Boolean(e.target && e.target.closest(sel));
    window.overlay.setIgnoreMouse(!overUi);
  }
  if (!dragging) return;
  const W = window.innerWidth || 1;
  const H = window.innerHeight || 1;
  const cx = Math.max(0, Math.min(W, e.clientX));
  const cy = Math.max(0, Math.min(H, e.clientY));
  const x = Math.min(dragging.x, cx);
  const y = Math.min(dragging.y, cy);
  const w = Math.abs(cx - dragging.x);
  const h = Math.abs(cy - dragging.y);
  roi = { x, y, w, h };
  roiBox.style.left = x + "px";
  roiBox.style.top = y + "px";
  roiBox.style.width = w + "px";
  roiBox.style.height = h + "px";
});
window.addEventListener("pointerup", (e) => {
  if (panelDrag) {
    const pd = panelDrag;
    panelDrag = null;
    if (pd.el.releasePointerCapture) {
      try { pd.el.releasePointerCapture(e.pointerId); } catch {}
    }
    if (pd.moved) {
      const rect = pd.el.getBoundingClientRect();
      try {
        localStorage.setItem(
          `rt.pos.${pd.key}`,
          JSON.stringify({ left: Math.round(rect.left), top: Math.round(rect.top) })
        );
      } catch {}
    } else if (typeof pd.onClick === "function") {
      pd.onClick();
    }
    return;
  }
  if (!dragging) return;
  dragging = null;
  if (roiLayer.releasePointerCapture) {
    try { roiLayer.releasePointerCapture(e.pointerId); } catch {}
  }
  if (!roi || roi.w < 4 || roi.h < 4) {
    roiBox.classList.add("hidden");
    return;
  }
  const W = window.innerWidth || 1;
  const H = window.innerHeight || 1;
  // BizHawk is a WinForms app whose MenuStrip (~24px) sits inside GetClientRect().
  const topInset = 24;
  const contentH = Math.max(1, H - topInset);
  // BizHawk stretches classic 4:3 CRT cores (e.g. SNES 256x224, NES 256x240)
  // to 4:3 inside the window, while client.screenshot() uses raw pixels.
  let dar = frameW / frameH;
  if (
    (frameW === 256 && (frameH === 224 || frameH === 240)) ||
    (frameW === 320 && (frameH === 224 || frameH === 240))
  ) {
    dar = 4 / 3;
  }
  const winAspect = W / contentH;
  const gameW = winAspect > dar ? contentH * dar : W;
  const gameH = winAspect > dar ? contentH : W / dar;
  const padX = (W - gameW) / 2;
  const padY = topInset + (contentH - gameH) / 2;
  const nx = Math.max(0, Math.min(1, (roi.x - padX) / gameW));
  const ny = Math.max(0, Math.min(1, (roi.y - padY) / gameH));
  const nw = Math.max(0.01, Math.min(1 - nx, roi.w / gameW));
  const nh = Math.max(0.01, Math.min(1 - ny, roi.h / gameH));
  send({
    type: roiTarget === "menu" ? "set_menu_roi" : "set_roi",
    x: nx,
    y: ny,
    w: nw,
    h: nh,
  });
  if (roiTarget === "menu") {
    send({ type: "translate_menu" });
  } else if ($("pill-ocr").classList.contains("active")) {
    send({ type: "trigger_ocr" });
  }
  setSetupMode(false, "dialogue");
});