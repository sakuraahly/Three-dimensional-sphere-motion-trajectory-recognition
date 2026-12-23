'use strict';

// 渲染层唯一能碰到主进程能力的白名单。contextIsolation 保持开启，
// 不暴露 require / fs / child_process；页面被注入恶意脚本时也拿不到本机权限。

const { contextBridge, ipcRenderer } = require('electron');

contextBridge.exposeInMainWorld('shell', Object.freeze({
  getInfo: () => ipcRenderer.invoke('shell:getInfo'),
  getPrivilegeInfo: () => ipcRenderer.invoke('shell:getPrivilegeInfo'),
  // 只读查询白名单：sessions / status / tasks / diagnostics。
  // 不接受任意命令或参数，渲染层拿不到 shell 执行能力。
  query: (command) => ipcRenderer.invoke('python:invoke', command),
  // 动作桥：命令与参数都在主进程再校验一遍；渲染层仍拿不到任意执行能力。
  call: (command, args) => ipcRenderer.invoke('python:call', command, args),
  // daemon_v1 常驻通道：按需拉起本地认证 RPC 守护进程，不阻塞窗口启动。
  daemonCall: (method, params) => ipcRenderer.invoke('daemon:call', method, params),
  daemonInfo: () => ipcRenderer.invoke('daemon:info'),
  // 相机预览：主进程起 preview_host.py 推 JPEG 帧，渲染层只换 <img src>。
  // 仍然没有任意执行能力 —— slot / 分辨率 / 帧率都在主进程夹过范围。
  previewStart: (options) => ipcRenderer.invoke('preview:start', options),
  previewStop: (options) => ipcRenderer.invoke('preview:stop', options),
  previewStopAll: () => ipcRenderer.invoke('preview:stopAll'),
  previewSnapshot: (options) => ipcRenderer.invoke('preview:snapshot', options),
  onPreviewEvent: (callback) => {
    const handler = (_event, payload) => callback(payload);
    ipcRenderer.on('preview:event', handler);
    return () => ipcRenderer.removeListener('preview:event', handler);
  },
  getProfile: () => ipcRenderer.invoke('ui:getProfile'),
  saveProfile: (profile) => ipcRenderer.invoke('ui:saveProfile', profile),
  // S10-A：外壳偏好读写（theme / preset / sidebarCollapsed / enabledModules）。
  // 主进程白名单校验后原子写 userData/shell_prefs.json，渲染层拿不到 fs。
  readShellPrefs: () => ipcRenderer.invoke('shell:readPrefs'),
  writeShellPrefs: (prefs) => ipcRenderer.invoke('shell:writePrefs', prefs),
  // 语言 / 模式写盘：只认 'language' | 'mode' 两个键 + 固定取值白名单，
  // 主进程再校验一遍并存成 config/language.txt、config/run_mode.txt（原子写）。
  saveSetting: (key, value) => ipcRenderer.invoke('ui:saveSetting', key, value),
  openPath: (relative) => ipcRenderer.invoke('shell:openPath', relative),
  openFile: (opts) => ipcRenderer.invoke('dialog:openFile', opts),
  // 提权重启：唯一入口是 run.bat electron（统一关口），渲染层只能"请求"，
  // 拿不到任意进程启动能力。非 Windows 会返回 unsupported platform。
  relaunchAsAdmin: () => ipcRenderer.invoke('shell:relaunchAsAdmin'),
  minimize: () => ipcRenderer.send('window:minimize'),
  maximize: () => ipcRenderer.send('window:maximize'),
  close: () => ipcRenderer.send('window:close'),
}));
