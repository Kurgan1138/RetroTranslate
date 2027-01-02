// Electron main process: transparent, frameless, always-on-top overlay that
// tracks the EmuHawk client rect pushed from the backend over WebSocket.
const { app, BrowserWindow, ipcMain, globalShortcut, screen } = require("electron");
const path = require("path");

let win = null;

function createWindow() {
  win = new BrowserWindow({
    width: 512,
    height: 448,
    transparent: true,
    frame: false,
    alwaysOnTop: true,
    skipTaskbar: true,
    resizable: true,
    maximizable: false,
    minimizable: false,
    hasShadow: false,
    webPreferences: {
      preload: path.join(__dirname, "preload.js"),
      contextIsolation: true,
      nodeIntegration: false,
    },
  });
  win.setAlwaysOnTop(true, "screen-saver");
  // Click-through play mode by default; pills/ROI opt in via IPC.
  win.setIgnoreMouseEvents(true, { forward: true });
  win.loadFile("index.html");

  globalShortcut.register("CommandOrControl+Shift+T", () => {
    if (win) win.webContents.send("setup-mode");
  });
  globalShortcut.register("CommandOrControl+Shift+Q", () => {
    if (win) win.webContents.send("quit-app");
  });
}

ipcMain.on("quit-app", () => {
  globalShortcut.unregisterAll();
  app.quit();
});

ipcMain.on("set-bounds", (_e, b) => {
  if (!win || !b) return;
  const raw = {
    x: Math.round(b.x),
    y: Math.round(b.y),
    width: Math.max(1, Math.round(b.w)),
    height: Math.max(1, Math.round(b.h)),
  };
  if (!Number.isFinite(raw.x) || !Number.isFinite(raw.y) || raw.width < 100 || raw.height < 100) {
    return;
  }
  const dip =
    process.platform === "win32" && screen.screenToDipRect
      ? screen.screenToDipRect(win, raw)
      : raw;
  win.setBounds(dip, false);
});

ipcMain.on("ignore-mouse", (_e, ignore) => {
  if (win) win.setIgnoreMouseEvents(Boolean(ignore), { forward: true });
});

ipcMain.on("blur-win", () => {
  if (win) win.blur();
});

app.whenReady().then(createWindow);
app.on("window-all-closed", () => {
  globalShortcut.unregisterAll();
  app.quit();
});