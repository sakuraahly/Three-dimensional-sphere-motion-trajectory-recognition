'use strict';

// Electron 实验界面原型的主进程：窗口、生命周期、只读配置桥与 Python 查询桥。
// 查询是按需短命令（不常驻、不开端口）；不碰相机、不写回配置。

const { app, BrowserWindow, ipcMain, shell } = require('electron');
const { spawn } = require('node:child_process');
const fs = require('node:fs');
const path = require('node:path');

const ROOT = path.resolve(__dirname, '..', '..');
const CONFIG_DIR = path.join(ROOT, 'config');
const ALLOWED_LANGS = new Set(['zh-CN', 'en-US']);
const ALLOWED_MODES = new Set(['user', 'developer']);

// --smoke[=<path>] 是给自动化用的：真点 DOM 控件 → 截图 → 带结果退出。
// --shot=<path> 只截图（用于人工核对启动器等静态界面），不做任何断言。
let smokePath = null;
let shotPath = null;
let shotPage = '';
let shotEnter = false;
for (const arg of process.argv) {
  if (arg === '--smoke') {
    smokePath = path.join(ROOT, 'outputs', 'electron_smoke.png');
  } else if (arg.startsWith('--smoke=')) {
    smokePath = path.resolve(process.cwd(), arg.slice('--smoke='.length));
  } else if (arg.startsWith('--shot=')) {
    shotPath = path.resolve(process.cwd(), arg.slice('--shot='.length));
  } else if (arg.startsWith('--page=')) {
    shotPage = arg.slice('--page='.length);
  } else if (arg === '--enter') {
    // 诊断用：截图前点一次「进入工作台」，验证配置真的落盘。
    shotEnter = true;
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

const PY_COMMANDS = new Set(['sessions', 'status', 'tasks', 'diagnostics']);
const PY_SCRIPT = path.join(ROOT, 'apps', 'tools', 'query_app_state.py');

// ---- 动作桥（2026-11-28）：受控的相机 / 标定 / 录制 / 3D 任务 ----
const APP_SCRIPT = path.join(ROOT, 'apps', 'tools', 'app_command.py');
const APP_COMMANDS = new Set([
  'cameras', 'pin-camera', 'calib-pairs', 'trajectory',
  'preflight', 'start', 'stop', 'tasklog',
]);
// 每个命令只接受这些参数名；值由主进程转成字符串再拼 argv（不经 shell）。
const APP_ARGS = {
  cameras: [],
  'pin-camera': ['role', 'value'],
  'calib-pairs': [],
  trajectory: ['session'],
  preflight: ['action', 'params'],
  start: ['action', 'params'],
  stop: ['key'],
  tasklog: ['key', 'tail'],
};
const APP_TIMEOUT_MS = {
  cameras: 60000, 'pin-camera': 60000, 'start': 30000,
  'calib-pairs': 30000, trajectory: 30000, preflight: 30000,
  stop: 30000, tasklog: 30000,
};

// 界面样式预设与功能模块：启动器选完写 config/electron_ui.json。
const STYLE_PRESETS = {
  industrial: { theme: 'dark', accent: 'indigo', density: 'comfortable' },
  deepsea: { theme: 'dark', accent: 'cyan', density: 'comfortable' },
  paper: { theme: 'light', accent: 'indigo', density: 'comfortable' },
  contrast: { theme: 'dark', accent: 'amber', density: 'compact' },
};
const UI_MODULES = [
  'overview', 'cameras', 'realtime', 'capture',
  'calibration', 'viewer3d', 'data', 'settings',
];
const UI_FILE = path.join(CONFIG_DIR, 'electron_ui.json');
const UI_DEFAULT = {
  preset: 'industrial',
  modules: [...UI_MODULES],
};

function readProfile() {
  let raw = {};
  try {
    raw = JSON.parse(fs.readFileSync(UI_FILE, 'utf8'));
  } catch {
    raw = {};                       // 缺文件 / 坏 JSON 都回落默认，不让界面起不来
  }
  const preset = Object.prototype.hasOwnProperty.call(STYLE_PRESETS, raw.preset)
    ? raw.preset : UI_DEFAULT.preset;
  const modules = Array.isArray(raw.modules)
    ? raw.modules.filter((name) => UI_MODULES.includes(name))
    : [...UI_MODULES];
  return {
    preset,
    style: STYLE_PRESETS[preset],
    modules: modules.length ? modules : [...UI_MODULES],
    available: { presets: Object.keys(STYLE_PRESETS), modules: UI_MODULES },
  };
}

ipcMain.handle('ui:getProfile', () => readProfile());

ipcMain.handle('ui:saveProfile', (_event, profile) => {
  const preset = profile && Object.prototype.hasOwnProperty.call(
    STYLE_PRESETS, profile.preset) ? profile.preset : UI_DEFAULT.preset;
  const modules = Array.isArray(profile && profile.modules)
    ? profile.modules.filter((name) => UI_MODULES.includes(name)) : [...UI_MODULES];
  const clean = { preset, modules: modules.length ? modules : [...UI_MODULES] };
  if (smokePath) {
    // 自动化不写本机偏好：跑一次烟雾就把用户的启动器配置改掉是不可接受的。
    return { ok: true, persisted: false, profile: { ...clean, style: STYLE_PRESETS[preset] } };
  }
  try {
    fs.mkdirSync(CONFIG_DIR, { recursive: true });
    const temp = `${UI_FILE}.tmp`;
    fs.writeFileSync(temp, JSON.stringify(clean, null, 2), 'utf8');
    fs.renameSync(temp, UI_FILE);
    return { ok: true, persisted: true, profile: { ...clean, style: STYLE_PRESETS[preset] } };
  } catch (error) {
    return { ok: false, error: error.message };
  }
});
// diagnostics 会跑完整 check_standards（本机实测 ~84s，内部大量 git 调用）；
// 其余三个查询都在 1 秒内。分别给超时，别让慢检查拖死快查询。
const PY_TIMEOUT_MS = 20000;
const PY_DIAG_TIMEOUT_MS = 120000;

function registeredPython() {
  // 唯一权威是 config/python_env.txt（run.bat / 安装器同一份登记）。
  try {
    const text = fs.readFileSync(path.join(CONFIG_DIR, 'python_env.txt'), 'utf8');
    const match = text.match(/^python=(.+)$/m);
    if (match) {
      const exe = match[1].trim().replace(/^"|"$/g, '');
      if (fs.existsSync(exe)) return exe;
    }
  } catch {
    // 缺登记时给界面一个明确的"未连接"状态，不猜解释器。
  }
  return '';
}

ipcMain.handle('python:invoke', async (_event, command) => {
  if (!PY_COMMANDS.has(command)) {
    return { ok: false, error: `unknown command: ${command}` };
  }
  const exe = registeredPython();
  if (!exe) {
    return { ok: false, error: 'Python not registered (config/python_env.txt)' };
  }
  trace(`python:invoke ${command} via ${exe}`);
  return new Promise((resolve) => {
    const child = spawn(exe, ['-B', PY_SCRIPT, command], {
      cwd: ROOT,
      windowsHide: true,               // Windows 等价 CREATE_NO_WINDOW
      stdio: ['ignore', 'pipe', 'pipe'],
      env: { ...process.env, ELECTRON_RUN_AS_NODE: '', NODE_OPTIONS: '' },
    });
    let out = '';
    let err = '';
    let settled = false;
    const finish = (value) => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      trace(`python:invoke ${command} finished ok=${!!value.ok}`);
      resolve(value);
    };
    const limit = command === 'diagnostics' ? PY_DIAG_TIMEOUT_MS : PY_TIMEOUT_MS;
    const timer = setTimeout(() => {
      child.kill();
      finish({ ok: false, error: `timeout after ${limit / 1000}s` });
    }, limit);
    child.stdout.on('data', (chunk) => { out += chunk.toString('utf8'); });
    child.stderr.on('data', (chunk) => { err += chunk.toString('utf8'); });
    child.on('error', (error) => finish({ ok: false, error: error.message }));
    child.on('close', (code) => {
      try {
        const payload = JSON.parse(out.trim());
        finish({ ...payload, scriptExit: code });
      } catch {
        finish({
          ok: false,
          error: `bad JSON (exit=${code}): ${err.slice(0, 200) || out.slice(0, 200)}`,
        });
      }
    });
  });
});

const APP_ACTIONS = new Set([
  'record-stereo', 'record-mono', 'calibrate-stereo', 'reconstruct',
]);

function buildAppArgv(command, rawArgs) {
  if (!APP_COMMANDS.has(command)) throw new Error(`unknown command: ${command}`);
  const input = rawArgs && typeof rawArgs === 'object' ? rawArgs : {};
  const allowed = APP_ARGS[command];
  for (const key of Object.keys(input)) {
    if (!allowed.includes(key)) throw new Error(`unexpected argument: ${key}`);
  }
  const argv = [command];
  for (const key of allowed) {
    if (input[key] === undefined || input[key] === null || input[key] === '') continue;
    let value = input[key];
    if (key === 'params') {
      if (typeof value !== 'object') throw new Error('params must be an object');
      value = JSON.stringify(value);
    } else if (key === 'action') {
      if (!APP_ACTIONS.has(String(value))) throw new Error(`unknown action: ${value}`);
    } else if (key === 'tail') {
      value = String(Math.max(1, Math.min(400, Number(value) || 200)));
    } else {
      value = String(value);
    }
    if (String(value).length > 4000 || String(value).includes('\u0000')) {
      throw new Error(`argument too long: ${key}`);
    }
    argv.push(`--${key}`, String(value));
  }
  return argv;
}

ipcMain.handle('python:call', async (_event, command, rawArgs) => {
  let argv;
  try {
    argv = buildAppArgv(command, rawArgs);
  } catch (error) {
    return { ok: false, error: error.message };
  }
  const exe = registeredPython();
  if (!exe) {
    return { ok: false, error: 'Python not registered (config/python_env.txt)' };
  }
  trace(`python:call ${argv[0]}`);
  return new Promise((resolve) => {
    const child = spawn(exe, ['-B', APP_SCRIPT, ...argv], {
      cwd: ROOT,
      windowsHide: true,
      stdio: ['ignore', 'pipe', 'pipe'],
      env: { ...process.env, ELECTRON_RUN_AS_NODE: '', NODE_OPTIONS: '' },
    });
    let out = '';
    let err = '';
    let settled = false;
    const limit = APP_TIMEOUT_MS[command] || 30000;
    const finish = (value) => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      trace(`python:call ${argv[0]} finished ok=${!!value.ok}`);
      resolve(value);
    };
    const timer = setTimeout(() => {
      child.kill();
      finish({ ok: false, error: `timeout after ${limit / 1000}s` });
    }, limit);
    child.stdout.on('data', (chunk) => { out += chunk.toString('utf8'); });
    child.stderr.on('data', (chunk) => { err += chunk.toString('utf8'); });
    child.on('error', (error) => finish({ ok: false, error: error.message }));
    child.on('close', (code) => {
      try {
        finish({ ...JSON.parse(out.trim()), scriptExit: code });
      } catch {
        finish({
          ok: false,
          error: `bad JSON (exit=${code}): ${err.slice(0, 240) || out.slice(0, 240)}`,
        });
      }
    });
  });
});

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
  const query = {};
  if (smokePath) query.smoke = '1';
  if (shotPage) query.page = shotPage;
  mainWindow.loadFile(path.join(__dirname, 'index.html'),
                      Object.keys(query).length ? { query } : undefined);
  mainWindow.once('ready-to-show', () => { trace('ready-to-show'); mainWindow.show(); });
  mainWindow.on('closed', () => { mainWindow = null; });
  if (smokePath) {
    mainWindow.webContents.once('did-finish-load', () => {
      trace('did-finish-load');
      void runSmoke();
    });
  } else if (shotPath) {
    mainWindow.webContents.once('did-finish-load', () => {
      setTimeout(async () => {
        if (shotEnter) {
          try {
            await mainWindow.webContents.executeJavaScript(
              "document.querySelector('#launcher-enter')?.click()");
          } catch {
            // 点不到就按原样截图，诊断信息比中断更有用
          }
          await new Promise((resolve) => setTimeout(resolve, 2500));
        }
        void captureShot();
      }, shotEnter ? 900 : 6000);
    });
  }
}

async function captureShot() {
  try {
    const captured = await mainWindow.webContents.capturePage();
    fs.mkdirSync(path.dirname(shotPath), { recursive: true });
    fs.writeFileSync(shotPath, captured.toPNG());
    console.log(`SHOT_SAVED=${shotPath}`);
  } catch (error) {
    console.error(`SHOT_FAILED=${error.message}`);
  }
  app.exit(0);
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
