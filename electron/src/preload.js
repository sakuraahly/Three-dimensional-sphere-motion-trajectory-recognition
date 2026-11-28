'use strict';

// 渲染层唯一能碰到主进程能力的白名单。contextIsolation 保持开启，
// 不暴露 require / fs / child_process；页面被注入恶意脚本时也拿不到本机权限。

const { contextBridge, ipcRenderer } = require('electron');

contextBridge.exposeInMainWorld('shell', Object.freeze({
  getInfo: () => ipcRenderer.invoke('shell:getInfo'),
  // 只读查询白名单：sessions / status / tasks / diagnostics。
  // 不接受任意命令或参数，渲染层拿不到 shell 执行能力。
  query: (command) => ipcRenderer.invoke('python:invoke', command),
  openPath: (relative) => ipcRenderer.invoke('shell:openPath', relative),
  minimize: () => ipcRenderer.send('window:minimize'),
  maximize: () => ipcRenderer.send('window:maximize'),
  close: () => ipcRenderer.send('window:close'),
}));
