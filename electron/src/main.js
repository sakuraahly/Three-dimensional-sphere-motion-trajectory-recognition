'use strict';

// Electron 实验界面原型的主进程：只做窗口、生命周期与只读配置桥。
// 不启动 Python、不碰相机、不写回配置——实验界面不得污染 Python 主线。

const { app, BrowserWindow, ipcMain, shell } = require('electron');
const fs = require('node:fs');
const path = require('node:path');

const ROOT = path.resolve(__dirname, '..', '..');
const CONFIG_DIR = path.join(ROOT, 'config');
const ALLOWED_LANGS = new Set(['zh-CN', 'en-US']);
const ALLOWED_MODES = new Set(['user', 'developer']);

// --smoke[=<path>] 是给自动化用的：真点 DOM 控件 → 截图 → 带结果退出。
let smokePath = null;
for (const arg of process.argv) {
  if (arg === '--smoke') {
    smokePath = path.join(ROOT, 'outputs', 'electron_smoke.png');
  } else if (arg.startsWith('--smoke=')) {
    smokePath = path.resolve(process.cwd(), arg.slice('--smoke='.length));
  }
}
if (process.argv.includes('--no-sandbox')) {
  app.commandLine.appendSwitch('no-sandbox');
}

const TRACE_FILE = smokePath
  ? path.join(ROOT, 'outputs', 'electron_smoke.log') : null;
function trace(message) {
  if (!TRACE_FILE) return;
  try {
    fs.appendFileSync(TRACE_FILE,
      `${new Date().toISOString()} ${message}\n`);
  } catch {
    // 诊断不该影响产品行为
  }
}
trace(`main.js loaded; argv=${JSON.stringify(process.argv.slice(1))}`);

// 原型不写任何个人信息：把 Electron 的 userData 收进工作区 outputs/。
// 这也让受限环境（禁止写 %APPDATA%）不会因为建用户目录而直接崩掉。
const userData = path.join(ROOT, 'outputs', 'electron_userdata');
fs.mkdirSync(userData, { recursive: true });
app.setPath('userData', userData);
trace(`userData=${userData}`);

function readSetting(fileName, allowed, fallback) {
  try {
    const value = fs.readFileSync(path.join(CONFIG_DIR, fileName), 'utf8').trim();
    return allowed.has(value) ? value : fallback;
  } catch {
    return fallback;                 // 缺文件与坏值都回落安全默认
  }
}

let mainWindow = null;

ipcMain.handle('shell:getInfo', () => ({
  language: readSetting('language.txt', ALLOWED_LANGS, 'en-US'),
  mode: readSetting('run_mode.txt', ALLOWED_MODES, 'user'),
  version: app.getVersion(),
  electronVersion: process.versions.electron,
  root: ROOT,
  prototype: true,
}));

// 只允许打开仓库内的路径；实验界面不获得任意文件系统读权限。
ipcMain.handle('shell:openPath', async (_event, relative) => {
  const target = path.resolve(ROOT, String(relative || ''));
  if (target !== ROOT && !target.startsWith(ROOT + path.sep)) {
    return { ok: false, error: 'outside repository' };
  }
  const error = await shell.openPath(target);
  return { ok: !error, error };
});

ipcMain.on('window:minimize', () => mainWindow && mainWindow.minimize());
ipcMain.on('window:maximize', () => {
  if (!mainWindow) return;
  if (mainWindow.isMaximized()) mainWindow.unmaximize();
  else mainWindow.maximize();
});
ipcMain.on('window:close', () => mainWindow && mainWindow.close());

function createWindow() {
  trace('createWindow: constructing BrowserWindow');
  mainWindow = new BrowserWindow({
    width: 1440,
    height: 900,
    minWidth: 1024,
    minHeight: 680,
    frame: false,                    // 自绘顶栏；三个窗口按钮都由 IPC 提供
    backgroundColor: '#0a0e17',
    show: false,
    webPreferences: {
      preload: path.join(__dirname, 'preload.js'),
      contextIsolation: true,
      nodeIntegration: false,
      spellcheck: false,
    },
  });

  trace('createWindow: loadFile');
  mainWindow.loadFile(path.join(__dirname, 'index.html'),
                      smokePath ? { query: { smoke: '1' } } : undefined);
  mainWindow.once('ready-to-show', () => { trace('ready-to-show'); mainWindow.show(); });
  mainWindow.on('closed', () => { mainWindow = null; });
  if (smokePath) {
    mainWindow.webContents.once('did-finish-load', () => {
      trace('did-finish-load');
      void runSmoke();
    });
  }
}

async function runSmoke() {
  trace('runSmoke: start');
  const deadline = Date.now() + 15000;
  let result = null;
  while (Date.now() < deadline) {
    try {
      result = await mainWindow.webContents.executeJavaScript(
        'window.__SMOKE__ && window.__SMOKE__.done ? window.__SMOKE__ : null');
    } catch {
      // 页面还在构建，继续等
    }
    if (result) break;
    await new Promise((resolve) => setTimeout(resolve, 100));
  }
  if (!result) {
    result = { ok: false, results: [['smoke 判定超时', false]], reason: 'timeout' };
  }
  trace(`runSmoke: result=${JSON.stringify(result)}`);
  // capturePage 拿的是最近一次合成帧；等最终状态真正画出来再截。
  await new Promise((resolve) => setTimeout(resolve, 400));
  try {
    trace('runSmoke: capturePage');
    const captured = await mainWindow.webContents.capturePage();
    const png = typeof captured.toPNG === 'function'
      ? captured.toPNG() : Buffer.from(captured);
    fs.mkdirSync(path.dirname(smokePath), { recursive: true });
    fs.writeFileSync(smokePath, png);
  } catch (error) {
    result.ok = false;
    result.results.push([`截图失败: ${error.message}`, false]);
  }
  console.log('SMOKE_JSON=' + JSON.stringify({ ...result, screenshot: smokePath }));
  app.exit(result.ok ? 0 : 1);
}

// 烟雾测试必须能独立起一个进程；正常模式才做单实例保护。
trace('before single-instance lock');
const gotLock = smokePath || app.requestSingleInstanceLock();
trace(`single-instance lock=${gotLock}`);
if (!gotLock) {
  app.quit();
} else {
  app.on('second-instance', () => {
    if (mainWindow) {
      if (mainWindow.isMinimized()) mainWindow.restore();
      mainWindow.focus();
    }
  });
  trace('before whenReady');
  app.whenReady().then(() => { trace('whenReady resolved'); createWindow(); });
  app.on('window-all-closed', () => {
    if (process.platform !== 'darwin') app.quit();
  });
  app.on('activate', () => {
    if (BrowserWindow.getAllWindows().length === 0) createWindow();
  });
}
