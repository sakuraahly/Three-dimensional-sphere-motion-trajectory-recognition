'use strict';

// 渲染层唯一能碰到主进程能力的白名单。contextIsolation 保持开启，
// 不暴露 require / fs / child_process；页面被注入恶意脚本时也拿不到本机权限。

const { contextBridge, ipcRenderer } = require('electron');

contextBridge.exposeInMainWorld('shell', Object.freeze({
  getInfo: () => ipcRenderer.invoke('shell:getInfo'),
  // 只读查询白名单：sessions / status / tasks / diagnostics。
  // 不接受任意命令或参数，渲染层拿不到 shell 执行能力。
  query: (command) => ipcRenderer.invoke('python:invoke', command),
  // 动作桥：命令与参数都在主进程再校验一遍；渲染层仍拿不到任意执行能力。
  call: (command, args) => ipcRenderer.invoke('python:call', command, args),
  getProfile: () => ipcRenderer.invoke('ui:getProfile'),
  saveProfile: (profile) => ipcRenderer.invoke('ui:saveProfile', profile),
  openPath: (relative) => ipcRenderer.invoke('shell:openPath', relative),
  minimize: () => ipcRenderer.send('window:minimize'),
  maximize: () => ipcRenderer.send('window:maximize'),
  close: () => ipcRenderer.send('window:close'),
}));
