const { contextBridge, ipcRenderer } = require("electron");

contextBridge.exposeInMainWorld("overlay", {
  onSetupMode: (cb) => ipcRenderer.on("setup-mode", () => cb()),
  onQuit: (cb) => ipcRenderer.on("quit-app", () => cb()),
  setBounds: (rect) => ipcRenderer.send("set-bounds", rect),
  setIgnoreMouse: (ignore) => ipcRenderer.send("ignore-mouse", ignore),
  blur: () => ipcRenderer.send("blur-win"),
  quit: () => ipcRenderer.send("quit-app"),
});