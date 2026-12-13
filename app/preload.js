// The only doors from the page to the machine. Each is a named request that main.js checks; the page never gets Node.
const { contextBridge, ipcRenderer, webUtils } = require('electron');

const ask = (name) => (...args) => ipcRenderer.invoke(name, ...args);
contextBridge.exposeInMainWorld('fsw', {
  state: ask('state'), call: ask('call'), choose: ask('choose'), setup: ask('setup'), fix: ask('fix'), restart: ask('restart'),
  open: ask('open'), update: ask('update'),
  pathOf: (file) => webUtils.getPathForFile(file),  // where a dropped photo is: the engine reads it from there
  onLog: (fn) => ipcRenderer.on('log', (_e, line) => fn(line)),
  onUpdate: (fn) => ipcRenderer.on('update', (_e, s) => fn(s)),
});
