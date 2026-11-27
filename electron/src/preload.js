'use strict';

// 渲染层唯一能碰到主进程能力的白名单。contextIsolation 保持开启，
// 不暴露 require / fs / child_process；页面被注入恶意脚本时也拿不到本机权限。

const { contextBridge, ipcRenderer } = require('electron');

contextBridge.exposeInMainWorld('shell', Object.freeze({
  getInfo: () => ipcRenderer.invoke('shell:getInfo'),
  openPath: (relative) => ipcRenderer.invoke('shell:openPath', relative),
  minimize: () => ipcRenderer.send('window:minimize'),
  maximize: () => ipcRenderer.send('window:maximize'),
  close: () => ipcRenderer.send('window:close'),
}));
