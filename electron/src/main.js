'use strict';

// Electron 实验界面原型的主进程：窗口、生命周期、只读配置桥与 Python 查询桥。
// 查询是按需短命令（不常驻、不开端口）；不碰相机、不写回配置。

const { app, BrowserWindow, dialog, ipcMain, nativeImage, shell } = require('electron');
const { execFile, spawn } = require('node:child_process');
const execFileAsync = require('node:util').promisify(execFile);
const fs = require('node:fs');
const path = require('node:path');
const { DaemonClient } = require('./daemon_client');
const { PreviewWireDecoder } = require('./preview_wire');

const ROOT = path.resolve(__dirname, '..', '..');
const CONFIG_DIR = path.join(ROOT, 'config');
const ALLOWED_LANGS = new Set(['zh-CN', 'en-US']);
const ALLOWED_MODES = new Set(['user', 'developer']);

// 任务栏 / 任务管理器里的身份：进程名由 exe 文件名决定（run.bat 会把
// electron.exe 复制成 SphereMotion.exe），窗口标题与 AppUserModelID 在这里定。
// 不设的话任务栏显示 "Electron" 原子图标，用户认不出是哪个程序（2026-11-28 报）。
const APP_NAME = 'SphereMotion';
const APP_ID = 'SphereMotion.Main';
const APP_ICON = path.join(ROOT, 'assets', 'icons', 'app.ico');
app.setName(APP_NAME);

// --smoke[=<path>] 是给自动化用的：真点 DOM 控件 → 截图 → 带结果退出。
// --shot=<path> 只截图（用于人工核对启动器等静态界面），不做任何断言。
let smokePath = null;
let shotPath = null;
let shotPage = '';
let shotEnter = false;
let shotPreview = false;
let shotPreviewIndex = '';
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
  } else if (arg === '--preview') {
    // 截图/联调用：目标页若是相机页，就直接开第一台相机的预览。
    shotPreview = true;
  } else if (arg.startsWith('--preview=')) {
    // --preview=2：指定相机编号（同一台机器上可能有黑屏/被遮挡的设备）。
    shotPreview = true;
    shotPreviewIndex = arg.slice('--preview='.length);
  }
}
// 无沙箱运行（2026-11-28 用户报"打不开 Electron 工作台"）：
// 本机实测**不带**这个开关时 Chromium 在创建窗口前就静默退出 —— 进程几秒后
// 全部消失，stdout/stderr 一个字都没有。加上之后主进程 / GPU / renderer 都正常。
// 本界面只 loadFile 本地页面、不加载任何远程内容，关沙箱的收益是"能开"；
// 需要沙箱时可显式传 `--sandbox` 打开。
if (!process.argv.includes('--sandbox')) {
  app.commandLine.appendSwitch('no-sandbox');
}

const TRACE_FILE = smokePath
  ? path.join(ROOT, 'outputs', 'electron_smoke.log')
  // 正常启动也要留痕：静默退出最难查（用户只看到"点了没反应"）。
  : path.join(ROOT, 'outputs', 'electron_main.log');
function trace(message) {
  if (!TRACE_FILE) return;
  try {
    // 只在启动时截断一次：日志是"这次为什么没开"的证据，不是历史库。
    if (!trace.ready) {
      trace.ready = true;
      try {
        if (fs.statSync(TRACE_FILE).size > 512 * 1024) fs.truncateSync(TRACE_FILE, 0);
      } catch {
        // 文件还不存在：append 会创建
      }
    }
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

// ---- S5.5-C：共享偏好（config/gui_state.json）的冒烟安全快照 ----
// mono_view 的 #mono-cal-cols 在冒烟里被改成 9，350ms 防抖后经 daemon 的
// prefs.set 写回 board.cols。不还原就会把用户真实偏好永久从 8 改成 9。
// 进程启动时快照，冒烟结束前原子写回，保证冒烟幂等。
const GUI_STATE_FILE = path.join(CONFIG_DIR, 'gui_state.json');
function readGuiCols() {
  try {
    const data = JSON.parse(fs.readFileSync(GUI_STATE_FILE, 'utf8'));
    return Object.prototype.hasOwnProperty.call(data, 'board.cols')
      ? { present: true, value: data['board.cols'] }
      : { present: false, value: null };
  } catch {
    return { present: false, value: null };
  }
}
const SMOKE_COLS_SNAPSHOT = smokePath ? readGuiCols() : null;
function restoreGuiCols() {
  if (!smokePath || !SMOKE_COLS_SNAPSHOT || !SMOKE_COLS_SNAPSHOT.present) return false;
  try {
    const data = JSON.parse(fs.readFileSync(GUI_STATE_FILE, 'utf8'));
    data['board.cols'] = SMOKE_COLS_SNAPSHOT.value;
    const temp = `${GUI_STATE_FILE}.tmp`;
    fs.writeFileSync(temp, `${JSON.stringify(data, null, 2)}\n`, 'utf8');
    fs.renameSync(temp, GUI_STATE_FILE);
    const after = readGuiCols();
    return after.present
      && JSON.stringify(after.value) === JSON.stringify(SMOKE_COLS_SNAPSHOT.value);
  } catch (error) {
    trace(`restoreGuiCols failed: ${error.message}`);
    return false;
  }
}

const PY_COMMANDS = new Set(['sessions', 'sessions-light', 'status', 'tasks', 'diagnostics']);
const PY_SCRIPT = path.join(ROOT, 'apps', 'tools', 'query_app_state.py');

// ---- 动作桥（2026-11-28）：受控的相机 / 标定 / 录制 / 3D 任务 ----
const APP_SCRIPT = path.join(ROOT, 'apps', 'tools', 'app_command.py');
// ⚠ 这两张表**曾经是手抄的**（2026-12-02 补上导出）。
// 后果与 `AGENTS.md §5.1` 记的一模一样：往 `app_command.ACTIONS` 加一个动作，
// 渲染层能点、主进程这里 `APP_ACTIONS.has()` 直接拒掉，报 "unknown action" ——
// 而同名判据只看 Python 侧，一路绿。
//
// 现在以 Python 的契约为准：启动时问一次 `apps/bridge/describe.py actions()`，
// 拿到真实清单再覆盖这两张表。问不到（Python 坏了/缺依赖）就**退回内置副本**，
// 但会往日志写一行，不让它悄悄退化成两套。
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
// 动作清单同样以 Python 为准（见下方 refreshActionContract）。
const APP_ACTIONS = new Set([
  'record-stereo', 'record-mono', 'calibrate-stereo', 'reconstruct',
  'capture-board', 'check-setup', 'verify-calibration',
]);

const contractAbort = new AbortController();
let actionContractReady;

/** 启动时从 `apps/bridge/describe.py` 拉一次动作清单，覆盖本地副本。
 *
 * 调用方式与 `python:invoke` 同源：`registeredPython()` 是解释器唯一产地，
 * 不在这里另猜。走 `-c` 直接 import 桥，避免再新增一个包装脚本。
 */
async function refreshActionContract() {
  const exe = registeredPython();
  if (!exe) {
    trace('动作清单：Python 未登记，沿用内置副本');
    return;
  }
  const code = [
    'import json,sys',
    'sys.path.insert(0, r' + JSON.stringify(ROOT) + ')',
    'from apps.bridge import describe',
    'print(json.dumps({"actions": describe.actions()}, ensure_ascii=False))',
  ].join('\n');
  try {
    const out = await execFileAsync(exe, ['-B', '-c', code], {
      cwd: ROOT, windowsHide: true, encoding: 'utf8', timeout: 20000, signal: contractAbort.signal,
    });
    if (!out.stdout) {
      trace('动作清单拉取失败，沿用内置副本：' + String(out.stderr || '').slice(0, 200));
      return;
    }
    const payload = JSON.parse(out.stdout);
    const names = Object.keys((payload && payload.actions) || {});
    if (!names.length) {
      trace('动作清单为空，沿用内置副本');
      return;
    }
    APP_ACTIONS.clear();
    for (const name of names) APP_ACTIONS.add(name);
    trace(`动作清单已同步（${names.length} 个）：${names.join(', ')}`);
  } catch (err) {
    trace('动作清单同步异常，沿用内置副本：' + String(err).slice(0, 200));
  }
}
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
  'calibration', 'mono', 'profiles', 'viewer3d', 'data', 'console', 'settings',
];
const UI_FILE = path.join(CONFIG_DIR, 'electron_ui.json');
const UI_DEFAULT = {
  preset: 'industrial',
  modules: [...UI_MODULES],
};

// ---- S10-A：外壳偏好 persistence（userData/shell_prefs.json）----
// 只认 theme / preset / sidebarCollapsed / enabledModules 四个键，写盘落在
// Electron 自己的 userData 下，绝不碰工作区的 config/。
// 冒烟启动时快照原文件、结束前原子还原，保证反复跑烟雾不污染用户偏好。
const SHELL_PREFS_FILE = path.join(userData, 'shell_prefs.json');
const SHELL_PREFS_KEYS = ['theme', 'preset', 'sidebarCollapsed', 'enabledModules'];
const SHELL_PREFS_THEMES = new Set(['dark', 'light']);
const SHELL_PREFS_PRESETS = new Set(Object.keys(STYLE_PRESETS));
let shellPrefsWriteSeq = 0;

function defaultShellPrefs() {
  return {
    theme: STYLE_PRESETS[UI_DEFAULT.preset].theme,
    preset: UI_DEFAULT.preset,
    sidebarCollapsed: false,
    enabledModules: [...UI_MODULES],
  };
}

function sanitizeShellPrefs(raw) {
  const clean = defaultShellPrefs();
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return clean;
  for (const key of SHELL_PREFS_KEYS) {
    if (!Object.prototype.hasOwnProperty.call(raw, key)) continue;
    const value = raw[key];
    if (key === 'theme' && SHELL_PREFS_THEMES.has(value)) clean.theme = value;
    else if (key === 'preset' && SHELL_PREFS_PRESETS.has(value)) clean.preset = value;
    else if (key === 'sidebarCollapsed' && typeof value === 'boolean') clean.sidebarCollapsed = value;
    else if (key === 'enabledModules' && Array.isArray(value)) {
      const modules = value.filter((name) => typeof name === 'string' && UI_MODULES.includes(name));
      if (modules.length) clean.enabledModules = modules;
    }
  }
  return clean;
}

function readShellPrefs() {
  let raw = null;
  try {
    raw = JSON.parse(fs.readFileSync(SHELL_PREFS_FILE, 'utf8'));
  } catch {
    raw = null;                       // 缺文件 / 坏 JSON 都回落安全默认
  }
  return sanitizeShellPrefs(raw);
}

function writeShellPrefs(raw) {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) {
    return { ok: false, error: 'prefs must be an object' };
  }
  // 白名单之外的键整体拒绝，绝不把渲染层塞进来的任意字段写盘。
  const unknown = Object.keys(raw).filter((key) => !SHELL_PREFS_KEYS.includes(key));
  if (unknown.length) {
    return { ok: false, error: `unknown prefs keys: ${unknown.join(', ')}` };
  }
  const clean = sanitizeShellPrefs(raw);
  try {
    fs.mkdirSync(userData, { recursive: true });
    // 同目录临时文件 + rename：要么旧值要么新值；带序号避免并发写互相踩。
    const temp = `${SHELL_PREFS_FILE}.${process.pid}.${++shellPrefsWriteSeq}.tmp`;
    fs.writeFileSync(temp, `${JSON.stringify(clean, null, 2)}\n`, 'utf8');
    fs.renameSync(temp, SHELL_PREFS_FILE);
    trace(`shell:writePrefs ${JSON.stringify(clean)}`);
    return { ok: true, persisted: true, prefs: clean };
  } catch (error) {
    trace(`shell:writePrefs failed: ${error.message}`);
    return { ok: false, error: error.message };
  }
}

// 快照必须在渲染层 init() 之前取到"用户真实状态"。
const SHELL_PREFS_SNAPSHOT = smokePath ? (() => {
  try {
    return fs.readFileSync(SHELL_PREFS_FILE, 'utf8');
  } catch {
    return null;                      // 文件原本不存在
  }
})() : null;

function restoreShellPrefs() {
  if (!smokePath) return false;
  try {
    if (SHELL_PREFS_SNAPSHOT === null) {
      try { fs.unlinkSync(SHELL_PREFS_FILE); } catch { /* 原本就不存在 */ }
    } else {
      const temp = `${SHELL_PREFS_FILE}.${process.pid}.${++shellPrefsWriteSeq}.tmp`;
      fs.writeFileSync(temp, SHELL_PREFS_SNAPSHOT, 'utf8');
      fs.renameSync(temp, SHELL_PREFS_FILE);
    }
    trace('shell_prefs.json restored to pre-smoke snapshot');
    return true;
  } catch (error) {
    trace(`restoreShellPrefs failed: ${error.message}`);
    return false;
  }
}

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

// S10-A：外壳偏好白名单通道。读/写都走主进程校验，渲染层没有 fs 权限。
ipcMain.handle('shell:readPrefs', () => readShellPrefs());
ipcMain.handle('shell:writePrefs', (_event, prefs) => writeShellPrefs(prefs));

// 语言 / 模式的**写盘**通道（2026-11-28）。
// 上一版只有 `readSetting()`，顶栏切了语言、切了模式，界面上是变了，
// 关掉再开又回默认 —— 用户看到的就是"这个按钮没用"。
// 这里只认两个文件、每个文件只允许一份固定取值（白名单），
// 写入走「同目录临时文件 + rename」，不会留下半个文件。
const SETTING_FILES = {
  language: { file: 'language.txt', allowed: ALLOWED_LANGS },
  mode: { file: 'run_mode.txt', allowed: ALLOWED_MODES },
};

function writeSettingAtomically(fileName, text) {
  fs.mkdirSync(CONFIG_DIR, { recursive: true });
  const target = path.join(CONFIG_DIR, fileName);
  // 同目录临时文件：跨卷 rename 会失败，而且这里要保证"要么旧值要么新值"。
  const temp = `${target}.${process.pid}.tmp`;
  try {
    fs.writeFileSync(temp, `${text}\n`, 'utf8');
    fs.renameSync(temp, target);
  } catch (error) {
    try { fs.unlinkSync(temp); } catch { /* 临时文件没建出来 */ }
    throw error;
  }
}

ipcMain.handle('ui:saveSetting', (_event, key, value) => {
  const spec = SETTING_FILES[String(key || '')];
  if (!spec) return { ok: false, error: `unknown setting: ${key}` };
  const text = String(value ?? '').trim();
  if (!spec.allowed.has(text)) {
    return { ok: false, error: `invalid value for ${key}: ${text || '(empty)'}` };
  }
  if (smokePath) {
    // 与 ui:saveProfile 同一条纪律：自动化不改用户的机器偏好。
    return { ok: true, persisted: false, value: text };
  }
  try {
    writeSettingAtomically(spec.file, text);
    trace(`ui:saveSetting ${key}=${text}`);
    return { ok: true, persisted: true, value: text };
  } catch (error) {
    trace(`ui:saveSetting failed ${key}: ${error.message}`);
    return { ok: false, error: error.message };
  }
});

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
    if (command === 'preflight' || command === 'start') await actionContractReady;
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

// ---------------- daemon_v1 守护进程桥（按需拉起） ----------------
// 不阻塞窗口创建与 --smoke；仅在首次收到 daemon:call 时拉起
// `apps/daemon/server.py --watch-stdin`，退出前在 before-quit 收干净。
const daemonClient = new DaemonClient({
  root: ROOT,
  getPython: registeredPython,
  trace,
});

ipcMain.handle('daemon:call', async (_event, method, params) => (
  daemonClient.call(method, params)
));

ipcMain.handle('daemon:info', () => daemonClient.info());

// ---------------- 相机预览（真画面） ----------------
// 之前 Electron 只有"枚举 + 绑定"，看不到画面，用户原话"完全没有可以执行
// 的功能"。预览由 apps/tools/preview_host.py 推 JPEG 帧：一行一个 JSON，
// 主进程原样转给渲染层，渲染层只负责换 <img src>。
// 每个 slot 一个进程（相机页一个、实时页左右各一个）：互相独立，停一个不影响
// 另一个；关窗 / 退出时统一收掉，绝不留下占着相机的孤儿进程。
const PREVIEW_SCRIPT = path.join(ROOT, 'apps', 'tools', 'preview_host.py');
const PREVIEW_DIR = path.join(ROOT, 'outputs', 'previews');
const previews = new Map();

function clampInt(value, low, high, fallback) {
  const n = Number(value);
  if (!Number.isFinite(n)) return fallback;
  return Math.max(low, Math.min(high, Math.round(n)));
}

function slotName(raw) {
  const text = String(raw || 'main');
  // slot 只是内部索引，不落到磁盘、不进命令行；仍然限长防脏数据。
  return /^[a-zA-Z0-9_-]{1,24}$/.test(text) ? text : 'main';
}

function stopPreview(slot) {
  const name = slotName(slot);
  const entry = previews.get(name);
  if (!entry) return false;
  previews.delete(name);
  try {
    entry.child.stdin.end('quit\n');
  } catch {
    // stdin 已关闭：下面照样会 kill
  }
  const timer = setTimeout(() => {
    try { entry.child.kill(); } catch { /* 已退出 */ }
  }, 1200);
  entry.child.once('exit', () => clearTimeout(timer));
  trace(`preview stop slot=${name}`);
  return true;
}

function stopAllPreviews() {
  for (const slot of Array.from(previews.keys())) stopPreview(slot);
}

// 开哪台相机由**身份/角色**决定，不由编号决定。
// 理由（2026-11-12 项目宪法，见 sphere_tracker/camera_registry.py 模块 docstring）：
// 渲染层手里的 `device.order` 是 **PnP 枚举位次**，它和 `cv2.VideoCapture(index)`
// 的编号只在本机 MSMF 顺序恰好一致时相等。上一版把它当 index 传下去，于是
// 相机页点「开始预览」后 100% 报 `无法打开摄像头 2`
// （outputs/electron_main.log:209，:330 里 DSHOW/MSMF 都 can't capture by index）。
// 所以这里只传 `--role`（已绑定角色，最稳）与 `--identity`（设备身份），
// PnP 位次仅以 `--index` 形式带上供报错正文引用（Python 侧叫 pnp_index）——
// Python 侧把它解析成实测过的 `capture_index`，解析不出来就明确报错，绝不回退去猜。
function previewArgv(options, extra = []) {
  const opts = options && typeof options === 'object' ? options : {};
  const argv = [
    '-B', PREVIEW_SCRIPT,
    '--width', String(clampInt(opts.width, 160, 3840, 1920)),
    '--height', String(clampInt(opts.height, 120, 2160, 1080)),
    '--out-width', String(clampInt(opts.outWidth, 320, 1920, 800)),
    '--fps', String(clampInt(opts.fps, 1, 30, 12)),
    '--quality', String(clampInt(opts.quality, 30, 95, 70)),
  ];
  const textArg = (value, max) => {
    const text = typeof value === 'string' ? value.trim() : '';
    return text && text.length <= max && !text.includes('\0') ? text : '';
  };
  const role = textArg(opts.role, 24);
  if (role && /^[a-zA-Z0-9_-]+$/.test(role)) argv.push('--role', role);
  const identity = textArg(opts.identity, 200);
  if (identity) argv.push('--identity', identity);
  // PnP 位次只进报错正文（"你点的这台是 #2"），绝不当采集索引用。
  const pnp = Number(opts.pnpIndex ?? opts.index);
  if (Number.isFinite(pnp)) argv.push('--index', String(Math.round(pnp)));
  return argv.concat(extra);
}

ipcMain.handle('preview:start', async (_event, raw) => {
  const exe = registeredPython();
  if (!exe) return { ok: false, error: 'Python not registered (config/python_env.txt)' };
  const slot = slotName(raw && raw.slot);
  stopPreview(slot);                       // 同一 slot 重开：先收旧的，避免抢相机
  const child = spawn(exe, previewArgv(raw, ['--watch-stdin', '--binary-preview']), {
    cwd: ROOT,
    windowsHide: true,
    stdio: ['pipe', 'pipe', 'pipe'],
    env: { ...process.env, ELECTRON_RUN_AS_NODE: '', NODE_OPTIONS: '' },
  });
  previews.set(slot, { child });
  trace(`preview start slot=${slot} pid=${child.pid}`);

  const decoder = new PreviewWireDecoder();
  const isCurrent = () => previews.get(slot)?.child === child;
  const send = (message) => {
    if (isCurrent() && mainWindow && !mainWindow.isDestroyed()) {
      mainWindow.webContents.send('preview:event', { ...message, slot });
    }
  };
  let invalid = false;
  const protocolError = (error) => {
    if (!isCurrent() || invalid) return;
    invalid = true;
    const detail = `Preview protocol: ${error.message}`;
    trace(`preview error slot=${slot}: ${detail}`);
    send({ type: 'error', stage: 'protocol', error: detail });
    try { child.kill(); } catch { /* already exiting */ }
  };
  child.stdin.on('error', () => { /* child may exit while stdin is closing */ });
  child.stdout.on('data', (chunk) => {
    if (!isCurrent() || invalid) return;
    try {
      decoder.push(chunk, (message) => {
        if (message.type === 'error') trace(`preview error slot=${slot}: ${message.error}`);
        send(message);
      });
    } catch (error) {
      protocolError(error);
    }
  });

  let errTail = '';
  child.stderr.on('data', (chunk) => {
    errTail = (errTail + chunk.toString('utf8')).slice(-6000);
  });
  child.on('error', (error) => {
    if (!isCurrent()) return;
    send({ type: 'exit', code: -1, tail: [error.message] });
    previews.delete(slot);
  });
  child.on('close', (code) => {
    if (!isCurrent()) return;
    if (!invalid) {
      try { decoder.finish(); } catch (error) { protocolError(error); }
    }
    const tail = errTail.split('\n').map((s) => s.trim()).filter(Boolean).slice(-6);
    if (tail.length) trace(`preview stderr slot=${slot}: ${tail.join(' | ').slice(0, 1500)}`);
    send({ type: 'exit', code, tail });
    previews.delete(slot);
    trace(`preview exit slot=${slot} code=${code}`);
  });
  return { ok: true, pid: child.pid };
});

ipcMain.handle('preview:stop', (_event, raw) => ({
  ok: true, stopped: stopPreview(raw && raw.slot),
}));

ipcMain.handle('preview:stopAll', () => {
  stopAllPreviews();
  return { ok: true };
});

// 抓拍：一次性进程抓一帧写盘，进程退出即归还相机（不像预览那样占着）。
ipcMain.handle('preview:snapshot', async (_event, raw) => {
  const exe = registeredPython();
  if (!exe) return { ok: false, error: 'Python not registered (config/python_env.txt)' };
  const stamp = new Date().toISOString().replace(/[:.]/g, '-').slice(0, 19);
  const target = path.join(PREVIEW_DIR, `snap-${stamp}.jpg`);
  fs.mkdirSync(PREVIEW_DIR, { recursive: true });
  return new Promise((resolve) => {
    const child = spawn(exe, previewArgv(raw, ['--snapshot', target]), {
      cwd: ROOT,
      windowsHide: true,
      stdio: ['ignore', 'pipe', 'pipe'],
      env: { ...process.env, ELECTRON_RUN_AS_NODE: '', NODE_OPTIONS: '' },
    });
    let out = '';
    let err = '';
    const timer = setTimeout(() => {
      try { child.kill(); } catch { /* 已退出 */ }
      resolve({ ok: false, error: 'snapshot timeout (90s)' });
    }, 90000);
    child.stdout.on('data', (chunk) => { out += chunk.toString('utf8'); });
    child.stderr.on('data', (chunk) => { err += chunk.toString('utf8'); });
    child.on('error', (error) => {
      clearTimeout(timer);
      resolve({ ok: false, error: error.message });
    });
    child.on('close', (code) => {
      clearTimeout(timer);
      const line = out.split('\n').map((s) => s.trim()).filter(Boolean).pop() || '';
      try {
        const payload = JSON.parse(line);
        resolve({
          ok: payload.type === 'saved',
          path: path.relative(ROOT, target).split(path.sep).join('/'),
          width: payload.w,
          height: payload.h,
          error: payload.error,
          tail: err.split('\n').filter(Boolean).slice(-2),
        });
      } catch {
        resolve({
          ok: false,
          error: `snapshot failed (exit=${code})`,
          tail: err.split('\n').filter(Boolean).slice(-2),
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

// 原生文件/目录选择器：供装置档案选择标定文件 / 单目内参文件，或标定页选择图像目录。
// 支持 opts.directory === true 切换为目录选择模式。
// 仓库内的路径自动转为干净的 POSIX 相对路径（relPath），仓库外仅返回 absPath。
ipcMain.handle('dialog:openFile', async (_event, rawOpts) => {
  const opts = rawOpts && typeof rawOpts === 'object' ? rawOpts : {};
  const isDirectory = Boolean(opts.directory);
  const title = typeof opts.title === 'string' && opts.title.trim()
    ? opts.title.trim().slice(0, 120)
    : (isDirectory ? 'Select folder' : 'Select file');
  let defaultPath = ROOT;
  if (typeof opts.defaultPath === 'string' && opts.defaultPath.trim()) {
    const raw = opts.defaultPath.trim();
    const candidate = path.isAbsolute(raw) ? raw : path.resolve(ROOT, raw);
    try {
      if (fs.existsSync(candidate)) {
        defaultPath = candidate;
      } else if (fs.existsSync(path.dirname(candidate))) {
        defaultPath = path.dirname(candidate);
      }
    } catch {
      defaultPath = ROOT;
    }
  }
  const filters = !isDirectory && Array.isArray(opts.filters)
    ? opts.filters
      .filter((f) => f && typeof f.name === 'string' && Array.isArray(f.extensions))
      .map((f) => ({
        name: String(f.name).slice(0, 64),
        extensions: f.extensions.map((e) => String(e).replace(/^\./, '').slice(0, 16)).filter(Boolean),
      }))
      .filter((f) => f.extensions.length > 0)
    : undefined;
  try {
    const result = await dialog.showOpenDialog(mainWindow || undefined, {
      title,
      defaultPath,
      filters: filters && filters.length ? filters : undefined,
      properties: [isDirectory ? 'openDirectory' : 'openFile'],
    });
    if (result.canceled || !result.filePaths || !result.filePaths.length) {
      return { canceled: true, path: '', relPath: '' };
    }
    const chosen = path.resolve(result.filePaths[0]);
    const posixAbs = chosen.split(path.sep).join('/');
    const rootNorm = process.platform === 'win32' ? ROOT.toLowerCase() : ROOT;
    const chosenNorm = process.platform === 'win32' ? chosen.toLowerCase() : chosen;
    const insideRoot = chosenNorm === rootNorm
      || chosenNorm.startsWith(rootNorm + path.sep);
    const relPath = insideRoot
      ? path.relative(ROOT, chosen).split(path.sep).join('/')
      : '';
    return { canceled: false, path: posixAbs, relPath };
  } catch (error) {
    trace(`dialog:openFile failed: ${error && error.message ? error.message : error}`);
    return { canceled: true, path: '', relPath: '', error: String(error && error.message || error) };
  }
});

function callPrivilegeTool(flag, timeout, extraArgs = []) {
  const exe = registeredPython();
  if (!exe) {
    return Promise.resolve({ ok: false, error: 'Python not registered (config/python_env.txt)' });
  }
  const script = path.join(ROOT, 'apps', 'privilege.py');
  return new Promise((resolve) => {
    execFile(exe, ['-B', script, flag, String(process.pid), ...extraArgs], {
      cwd: ROOT,
      windowsHide: true,
      encoding: 'utf8',
      maxBuffer: 16 * 1024,
      timeout,
      env: { ...process.env, PYTHONIOENCODING: 'utf-8' },
    }, (error, stdout) => {
      let payload;
      try {
        payload = JSON.parse(stdout);
      } catch {
        resolve({
          ok: false,
          error: error?.killed ? 'Windows permission request timed out' : 'Permission helper did not return a result',
        });
        return;
      }
      if (error || payload?.ok !== true) {
        resolve({ ok: false, error: payload?.error || 'Windows permission request failed' });
        return;
      }
      resolve(payload);
    });
  });
}

ipcMain.handle('shell:getPrivilegeInfo', () =>
  callPrivilegeTool('--electron-status', 5000, ['--image-path', process.execPath]));

let restartPending = false;
ipcMain.handle('shell:relaunchAsAdmin', async (event) => {
  if (process.platform !== 'win32') return { ok: false, error: 'Unsupported platform' };
  if (event.sender !== mainWindow?.webContents) return { ok: false, error: 'Invalid window' };
  if (restartPending) return { ok: false, error: 'An administrator restart is already pending' };

  restartPending = true;
  let accepted = false;
  try {
    const result = await callPrivilegeTool('--restart-electron', 120000);
    accepted = result.ok;
    if (accepted) {
      // The elevated launcher confirmed preflight and is waiting for our single-instance lock.
      setTimeout(() => { restartPending = false; }, 22000).unref();
      setImmediate(() => app.quit());
    }
    return result;
  } finally {
    if (!accepted) restartPending = false;
  }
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
  trace(`icon: ${APP_ICON} loaded=${!nativeImage.createFromPath(APP_ICON).isEmpty()}`);
  mainWindow = new BrowserWindow({
    width: 1440,
    height: 900,
    minWidth: 1024,
    minHeight: 680,
    frame: false,                    // 自绘顶栏；三个窗口按钮都由 IPC 提供
    backgroundColor: '#0a0e17',
    show: false,
    title: '球形物体三维运动轨迹识别',
    icon: APP_ICON,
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
  if (shotPreview) query.preview = shotPreviewIndex || '1';
  mainWindow.loadFile(path.join(__dirname, 'index.html'),
                      Object.keys(query).length ? { query } : undefined);
  mainWindow.once('ready-to-show', () => { trace('ready-to-show'); mainWindow.show(); });
  // 页面加载失败 / 渲染进程消失都要留痕：否则表现就是"窗口没出来"，
  // 而进程可能还活着（用户以为卡死）。
  mainWindow.webContents.on('did-fail-load', (_e, code, desc, url) => {
    trace(`did-fail-load ${code} ${desc} ${url}`);
  });
  mainWindow.on('unresponsive', () => trace('window unresponsive'));
  // ready-to-show 5 秒没来：先亮窗，让用户看到"至少开了"，再记录异常。
  setTimeout(() => {
    if (!mainWindow || mainWindow.isDestroyed()) return;
    if (!mainWindow.isVisible()) {
      trace('ready-to-show timeout -> force show');
      mainWindow.show();
    }
  }, 5000);
  mainWindow.on('closed', () => {
    // 预览宿主是独立进程：窗口没了必须收掉，否则它一直占着相机。
    stopAllPreviews();
    mainWindow = null;
  });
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
      }, shotEnter ? 900 : (shotPreview ? 16000 : 6000));
    });
  }
}

async function captureShot() {
  try {
    // 被别的窗口盖住时 Chromium 会**停止合成**，capturePage 只会拿到旧帧
    // （2026-11-28 实测：截图里还是 16 秒前的总览页，而实际已经切到相机页
    // 并开出了预览）。显式抬到最前 + stayAwake，保证拿到当前画面。
    if (mainWindow && !mainWindow.isDestroyed()) {
      mainWindow.show();
      mainWindow.moveTop();
      await new Promise((resolve) => setTimeout(resolve, 700));
    }
    const captured = await mainWindow.webContents.capturePage({ stayHidden: true, stayAwake: true });
    fs.mkdirSync(path.dirname(shotPath), { recursive: true });
    fs.writeFileSync(shotPath, captured.toPNG());
    console.log(`SHOT_SAVED=${shotPath}`);
  } catch (error) {
    console.error(`SHOT_FAILED=${error.message}`);
  }
  app.exit(0);
}

// S5.5-C：app.js 的基础清单跑完后，在渲染层继续补跑新增视图的真实 E2E 检查。
// 检查代码由主进程注入，严格保持"只改 main.js"的文件边界；结果并入 SMOKE_JSON。
async function runExtraSmokeChecks(base) {
  const checks = [];
  const add = (name, ok) => checks.push([name, !!ok]);
  const baseArg = JSON.stringify({
    lang: (base && base.lang) || 'zh-CN',
    theme: (base && base.theme) || 'dark',
  });
  const code = `
(async (base) => {
  const $ = (s, r) => (r || document).querySelector(s);
  const $$ = (s, r) => Array.from((r || document).querySelectorAll(s));
  const out = [];
  const ck = (name, ok) => out.push([name, !!ok]);
  const wait = (fn, ms) => new Promise((resolve) => {
    const t0 = Date.now();
    const tick = () => { if (fn() || Date.now() - t0 >= ms) resolve(); else setTimeout(tick, 40); };
    tick();
  });
  const nav = (name) => {
    const el = $('.nav-item[data-nav="' + name + '"]');
    if (el) el.click();
    return !!el;
  };
  const origLang = base.lang, origTheme = base.theme;

  // (1) FOV 管理面板（profiles_view.js）
  nav('profiles');
  await wait(() => !!$('#fov-panel'), 3000);
  const fov = $('#fov-panel');
  ck('S5.5-C FOV 管理面板在档案页可见',
    !!fov && !!fov.offsetParent && !!fov.querySelector('h2'));
  ck('S5.5-C FOV 状态与标定联动区域渲染',
    !!fov && !!fov.querySelector('.profile-meta')
    && $$('.profile-meta-row', fov).length >= 10);
  const fovToggle = $('#fov-enabled');
  ck('S5.5-C FOV 应用切换开关存在',
    !!fovToggle && fovToggle.type === 'checkbox');
  const fovSync = $('#fov-sync');
  ck('S5.5-C FOV「从标定同步」按钮存在',
    !!fovSync && /从标定同步|Sync from calibration/.test(fovSync.textContent));
  ck('S5.5-C FOV 刷新/保存/清除按钮齐全',
    !!$('#fov-refresh') && !!$('#fov-save') && !!$('#fov-reset'));

  // (2) 3D 查看器快捷功能（viewer3d_view.js）
  nav('viewer3d');
  await wait(() => !!$('#cloud'), 3000);
  const presets = ['xy', 'xz', 'yz'];
  ck('S5.5-C 3D 预设视角按钮齐全（俯视XY/正视XZ/侧视YZ/重置）',
    presets.every((p) => !!$('[data-v3d-preset="' + p + '"]')) && !!$('#v3d-reset'));
  ck('S5.5-C CSV 导出按钮存在', !!$('[data-viewer-action="export-csv"]'));
  for (const p of presets) {
    const btn = $('[data-v3d-preset="' + p + '"]');
    if (btn) btn.click();
    await new Promise((r) => setTimeout(r, 70));
    const canvas = $('#cloud');
    ck('S5.5-C 点击 ' + p.toUpperCase() + ' 预设后视角生效且画布重绘',
      !!btn && btn.classList.contains('active')
      && !!canvas && canvas.width > 100 && canvas.height > 100);
  }
  const reset = $('#v3d-reset');
  if (reset) reset.click();
  await new Promise((r) => setTimeout(r, 70));
  const perspective = $('[data-v3d-preset="perspective"]');
  ck('S5.5-C 重置视角回到 3D 透视',
    !!perspective && perspective.classList.contains('active'));
  // 真点导出按钮，但临时拦掉 anchor.click，避免冒烟往下载目录写文件。
  let downloadName = '';
  const anchorClick = HTMLAnchorElement.prototype.click;
  HTMLAnchorElement.prototype.click = function () { downloadName = this.download || ''; };
  try {
    const exp = $('[data-viewer-action="export-csv"]');
    if (exp) exp.click();
  } finally {
    HTMLAnchorElement.prototype.click = anchorClick;
  }
  await new Promise((r) => setTimeout(r, 90));
  const canvasAfter = $('#cloud');
  ck('S5.5-C CSV 导出按钮点击正常且画布无异常',
    downloadName.toLowerCase().endsWith('.csv') && !!canvasAfter
    && canvasAfter.width > 100 && canvasAfter.height > 100);

  // S13-CAD：Blender/AutoCAD 风格 3D 视口冒烟断言（只读探测 + 幂等恢复）
  // (a) 渲染引擎与后端徽章：WebGL2 或 Canvas2D 回退均视为就绪。
  ck('S13-CAD 3D 渲染引擎与后端徽章就绪',
    !!window.Viewer3DEngine && typeof window.Viewer3DEngine.createRenderer === 'function'
    && !!$('#v3d-renderer-badge')
    && ['WebGL2', 'Canvas2D'].indexOf(($('#v3d-renderer-badge').textContent || '').trim()) >= 0);
  // (b) 右上角 3D 方向球（Gizmo）画布已就位。
  const v3dGizmo = $('#v3d-gizmo');
  ck('S13-CAD 右上角 3D 方向球（Gizmo）已渲染',
    !!v3dGizmo && v3dGizmo.width >= 80 && v3dGizmo.height >= 80);
  // (c) 透视/正交切换：aria-pressed 必须翻转，验后恢复原状。
  const projToggle = $('#v3d-proj-toggle');
  const projBefore = projToggle ? projToggle.getAttribute('aria-pressed') : null;
  if (projToggle) projToggle.click();
  await new Promise((r) => setTimeout(r, 50));
  const projAfter = projToggle ? projToggle.getAttribute('aria-pressed') : null;
  ck('S13-CAD 透视/正交投影切换生效',
    !!projToggle && projBefore !== null && projAfter !== projBefore);
  if (projToggle && projToggle.getAttribute('aria-pressed') !== projBefore) projToggle.click();
  await new Promise((r) => setTimeout(r, 50));
  // (d) 工具架 (T) / N-Panel (N)：折叠标记与 hidden 同步，验后双双展开。
  const cadBody = $('.v3d-cad-body');
  const toolsToggle = $('#v3d-toggle-tools');
  const nPanelToggle = $('#v3d-toggle-npanel');
  if (toolsToggle) toolsToggle.click();
  if (nPanelToggle) nPanelToggle.click();
  await new Promise((r) => setTimeout(r, 50));
  const cadCollapsed = !!cadBody
    && cadBody.classList.contains('tools-collapsed')
    && cadBody.classList.contains('npanel-collapsed')
    && !!$('#v3d-toolshelf') && $('#v3d-toolshelf').hidden
    && !!$('#v3d-npanel') && $('#v3d-npanel').hidden;
  if (toolsToggle) toolsToggle.click();
  if (nPanelToggle) nPanelToggle.click();
  await new Promise((r) => setTimeout(r, 50));
  const cadExpanded = !!cadBody
    && !cadBody.classList.contains('tools-collapsed')
    && !cadBody.classList.contains('npanel-collapsed')
    && !!$('#v3d-toolshelf') && !$('#v3d-toolshelf').hidden
    && !!$('#v3d-npanel') && !$('#v3d-npanel').hidden;
  ck('S13-CAD 工具架 (T) 与 N-Panel (N) 折叠/恢复正常', cadCollapsed && cadExpanded);
  // (e) AutoCAD DIST 测距：DIST 高亮且 HUD 可见，验后回到 orbit。
  const measureTool = $('[data-v3d-tool="measure"]');
  if (measureTool) measureTool.click();
  await new Promise((r) => setTimeout(r, 50));
  const measureToolAfter = $('[data-v3d-tool="measure"]');
  const measureHud = $('.v3d-measure-hud');
  const distOn = !!measureToolAfter && measureToolAfter.classList.contains('active')
    && !!measureHud && !measureHud.hidden;
  const orbitTool = $('[data-v3d-tool="orbit"]');
  if (orbitTool) orbitTool.click();
  await new Promise((r) => setTimeout(r, 50));
  const orbitToolAfter = $('[data-v3d-tool="orbit"]');
  const measureHudAfter = $('.v3d-measure-hud');
  const distRestored = !!orbitToolAfter && orbitToolAfter.classList.contains('active')
    && !!measureHudAfter && measureHudAfter.hidden;
  ck('S13-CAD AutoCAD DIST 测距模式切换正常', distOn && distRestored);
  // (f) 时间线单帧步进：控件齐全，点击无异常，帧徽章保持 # 前缀。
  const stepStart = $('#v3d-step-start');
  const stepPrev = $('#v3d-step-prev');
  const stepNext = $('#v3d-step-next');
  const stepEnd = $('#v3d-step-end');
  const frameBadge = $('#v3d-frame-badge');
  const stepControlsOk = !!stepStart && !!stepPrev && !!stepNext && !!stepEnd && !!frameBadge;
  let stepClickOk = true;
  try { if (stepNext) stepNext.click(); } catch (e) { stepClickOk = false; }
  await new Promise((r) => setTimeout(r, 50));
  const frameText = frameBadge ? (frameBadge.textContent || '').trim() : '';
  ck('S13-CAD 时间线单帧步进控件可用',
    stepControlsOk && stepClickOk && frameText.charAt(0) === '#');
  // (g) 底部时间线无裁切，且 3D stage 内零内联样式（CSP 纯净）。
  const timelineDock = $('.v3d-timeline-dock');
  const dockRect = timelineDock ? timelineDock.getBoundingClientRect() : null;
  ck('S13-CAD 底部时间线无裁切且 3D 视图零 CSP 内联样式',
    !!dockRect && dockRect.height >= 28
    && $$('.stage[data-stage="viewer3d"] [style]').length === 0);

  // (3) 浅色主题 + 英文界面切换闭环，退出前恢复原状（幂等）
  const appEl = $('#app');
  let guard = 0;
  while (appEl && appEl.dataset.theme !== 'light' && guard++ < 2) {
    const t = $('#top-theme'); if (t) t.click();
  }
  await new Promise((r) => setTimeout(r, 70));
  const themeIcon = $('#top-theme use');
  ck('S5.5-C 浅色主题切换生效（DOM 属性与图标同步）',
    !!appEl && appEl.dataset.theme === 'light'
    && !!themeIcon && themeIcon.getAttribute('href') === '#i-moon');
  const enBtn = $('#lang-switch button[data-lang="en-US"]');
  if (enBtn) enBtn.click();
  await new Promise((r) => setTimeout(r, 90));
  const quick = $('[data-i18n="quickStart"]');
  const enActive = $('#lang-switch button[data-lang="en-US"]');
  ck('S5.5-C 英文界面切换生效（译文与按钮状态更新）',
    !!enActive && enActive.classList.contains('active')
    && !!quick && /Quick start/i.test(quick.textContent)
    && Array.from(quick.textContent).every((ch) => ch.charCodeAt(0) < 128));
  const restoreBtn = $('#lang-switch button[data-lang="' + origLang + '"]');
  if (restoreBtn) restoreBtn.click();
  guard = 0;
  while (appEl && appEl.dataset.theme !== origTheme && guard++ < 2) {
    const t = $('#top-theme'); if (t) t.click();
  }
  await new Promise((r) => setTimeout(r, 90));
  const backBtn = $('#lang-switch button[data-lang="' + origLang + '"]');
  ck('S5.5-C 主题与语言恢复冒烟前状态（幂等）',
    !!appEl && appEl.dataset.theme === origTheme
    && !!backBtn && backBtn.classList.contains('active'));

  // (4) S8-A：诊断卡 / 控制台 CSV 导出 / media.preview.status RPC。
  // 只读断言 + 拦截下载，不改任何视图源码、不污染用户配置。
  const dirty = (text) => text.indexOf('[object Object]') >= 0
    || text.indexOf('undefined') >= 0 || text.indexOf('NaN') >= 0;

  nav('mono');
  await wait(() => !!$('#mono-diag-card'), 3000);
  const monoCard = $('#mono-diag-card');
  const monoText = monoCard ? (monoCard.textContent || '') : '';
  const monoFields = monoCard ? $$('.diag-item', monoCard).length : 0;
  ck('S8-A 单目诊断卡存在且渲染标定事实/诊断字段',
    !!monoCard && monoText.trim().length > 0 && !dirty(monoText)
    && (monoFields > 0 || !!monoCard.querySelector('.cam-note')));
  const monoRefresh = $('#mono-diag-refresh');
  ck('S8-A 单目诊断刷新按钮存在',
    !!monoRefresh && /刷新|Refresh/i.test(monoRefresh.textContent || ''));
  let monoClickOk = true;
  try { if (monoRefresh) monoRefresh.click(); } catch (e) { monoClickOk = false; }
  await new Promise((r) => setTimeout(r, 140));
  const monoCardAfter = $('#mono-diag-card');
  ck('S8-A 单目诊断刷新点击无异常且卡片持续渲染',
    monoClickOk && !!monoCardAfter && (monoCardAfter.textContent || '').trim().length > 0);

  nav('stereo');
  await wait(() => !!$('#stereo-diag-card'), 3000);
  const stereoCard = $('#stereo-diag-card');
  const stereoText = stereoCard ? (stereoCard.textContent || '') : '';
  const stereoFields = stereoCard ? $$('.diag-item', stereoCard).length : 0;
  ck('S8-A 双目诊断卡存在且渲染不确定度/质量字段',
    !!stereoCard && stereoText.trim().length > 0 && !dirty(stereoText)
    && (stereoFields > 0 || !!stereoCard.querySelector('.cam-note')));
  const stereoVerify = $('#stereo-diag-verify');
  ck('S8-A 双目诊断复检按钮存在',
    !!stereoVerify && /复检|verify/i.test(stereoVerify.textContent || ''));

  nav('console');
  await wait(() => !!$('#console-search'), 3000);
  // 基础冒烟把筛选留在 failed；点回 all 才能看到含审计轨迹的全部任务。
  const allConsoleFilter = $('[data-console-filter="all"]');
  if (allConsoleFilter) allConsoleFilter.click();
  // 基础冒烟在搜索框留了 __smoke__；清空后才保证有可导出的任务行。
  const consoleSearch = $('#console-search');
  if (consoleSearch) {
    consoleSearch.value = '';
    consoleSearch.dispatchEvent(new Event('input', { bubbles: true }));
  }
  await new Promise((r) => setTimeout(r, 90));
  const exportBtn = $('[data-console-action="export-csv"]');
  ck('S8-A 控制台 CSV 导出按钮存在', !!exportBtn);
  // 拦掉 anchor.click，绝不往下载目录写文件；同时确认真的生成了 CSV Blob。
  const origAnchorClick = HTMLAnchorElement.prototype.click;
  const origCreateUrl = URL.createObjectURL;
  let csvBlobMade = false;
  let csvDownloadName = '';
  let exportThrew = false;
  HTMLAnchorElement.prototype.click = function () { csvDownloadName = this.download || ''; };
  URL.createObjectURL = function (blob) {
    if (blob && /csv/i.test(blob.type || '')) csvBlobMade = true;
    return origCreateUrl.call(URL, blob);
  };
  try {
    if (exportBtn) exportBtn.click();
  } catch (e) {
    exportThrew = true;
  } finally {
    HTMLAnchorElement.prototype.click = origAnchorClick;
    URL.createObjectURL = origCreateUrl;
  }
  ck('S8-A 控制台 CSV 导出点击生成 CSV 且无异常（下载已拦截）',
    !exportThrew && csvBlobMade && csvDownloadName.toLowerCase().slice(-4) === '.csv');

  let previewStatus = null;
  try {
    previewStatus = await window.shell.daemonCall('media.preview.status', {});
  } catch (e) {
    previewStatus = null;
  }
  ck('S8-A media.preview.status RPC 返回 ok 且 active >= 0',
    !!previewStatus && previewStatus.ok === true
    && !!previewStatus.data && typeof previewStatus.data.active === 'number'
    && previewStatus.data.active >= 0);

  // (5) S10-A：外壳偏好白名单通道 roundtrip / 未知键拒绝 / 原值还原。
  let prefsShapeOk = false, prefsRoundtripOk = false;
  let prefsRejectOk = false, prefsRestoreOk = false;
  if (window.shell && window.shell.readShellPrefs && window.shell.writeShellPrefs) {
    const original = await window.shell.readShellPrefs();
    prefsShapeOk = !!original && ['theme', 'preset', 'sidebarCollapsed', 'enabledModules']
      .every((k) => Object.prototype.hasOwnProperty.call(original, k));
    const probe = {
      theme: 'light', preset: 'industrial', sidebarCollapsed: true,
      enabledModules: ['overview', 'cameras', 'data'],
    };
    const written = await window.shell.writeShellPrefs(probe);
    const readBack = await window.shell.readShellPrefs();
    prefsRoundtripOk = !!(written && written.ok && written.persisted
      && readBack && readBack.theme === 'light' && readBack.preset === 'industrial'
      && readBack.sidebarCollapsed === true
      && Array.isArray(readBack.enabledModules)
      && readBack.enabledModules.join(',') === 'overview,cameras,data');
    const rejected = await window.shell.writeShellPrefs({ theme: 'dark', unknownKey: 1 });
    prefsRejectOk = !!(rejected && rejected.ok === false);
    await window.shell.writeShellPrefs(original);
    const restored = await window.shell.readShellPrefs();
    prefsRestoreOk = !!restored && JSON.stringify(restored) === JSON.stringify(original);
  }
  ck('S10-A shell:readPrefs 返回四项白名单偏好', prefsShapeOk);
  ck('S10-A shell:writePrefs/readPrefs roundtrip 生效', prefsRoundtripOk);
  ck('S10-A shell:writePrefs 拒绝未知键', prefsRejectOk);
  ck('S10-A shell:writePrefs 还原冒烟前偏好', prefsRestoreOk);

  // (6) S10-A：总览 4 步快速上手就绪条 + 点击导航。
  nav('overview');
  await wait(() => !!$('#overview-qs-strip'), 2000);
  const qsStrip = $('#overview-qs-strip');
  const qsSteps = $$('.qs-step', qsStrip);
  ck('S10-A 总览渲染 4 步快速上手就绪条',
    !!qsStrip && qsSteps.length === 4
    && qsSteps.every((el) => !!el.querySelector('.qs-step-num')
      && !!el.querySelector('.qs-step-meta')));
  const qsTargets = qsSteps.map((el) => el.dataset.qsView);
  ck('S10-A 四步卡片绑定正确目标视图',
    qsTargets[0] === 'cameras'
    && (qsTargets[1] === 'stereo' || qsTargets[1] === 'mono')
    && qsTargets[2] === 'data' && qsTargets[3] === 'viewer3d');
  let qsNavOk = true;
  for (let i = 0; i < qsSteps.length; i++) {
    qsSteps[i].click();
    await new Promise((r) => setTimeout(r, 60));
    const active = $('.page.active');
    if (!active || active.dataset.page !== qsTargets[i]) qsNavOk = false;
  }
  ck('S10-A 四步卡片点击分别导航到对应视图', qsNavOk);
  ck('S10-A 就绪条无内联样式（CSP style-src self）',
    !!qsStrip && !qsStrip.querySelector('[style]'));

  // (7) S10-A：Ctrl+/ 打开帮助并聚焦 #help-search。
  document.dispatchEvent(new KeyboardEvent('keydown', {
    key: '/', ctrlKey: true, bubbles: true, cancelable: true,
  }));
  await new Promise((r) => setTimeout(r, 90));
  const helpActive = $('.page.active');
  ck('S10-A Ctrl+/ 打开操作指南', !!helpActive && helpActive.dataset.page === 'help');
  ck('S10-A Ctrl+/ 聚焦 #help-search',
    !!document.activeElement && document.activeElement.id === 'help-search');

  return out;
})(${baseArg})
`;
  try {
    const extra = await mainWindow.webContents.executeJavaScript(code, true);
    if (Array.isArray(extra)) {
      for (const entry of extra) add(entry[0], entry[1]);
    } else {
      add('S5.5-C 扩展冒烟返回格式', false);
    }
  } catch (error) {
    add('S5.5-C 扩展冒烟执行', false);
    trace(`runExtraSmokeChecks failed: ${error && error.message ? error.message : error}`);
  }
  return checks;
}

async function runSmoke() {
  trace('runSmoke: start');
  // 60s：烟雾要真点 DOM 并等 Python 桥（相机枚举本机实测 ~3s/次，
  // 还要跑 preflight / trajectory）。原来的 15s 在相机多的机器上必超时，
  // 超时信息只有一句"判定超时"，看着像界面坏了 —— 2026-11-28 实测踩到。
  const deadline = Date.now() + 90000;
  // 渲染层 CSP / 未捕获异常必须为零：只收集 error 级消息，避免把 Python
  // 桥的正常告警当成失败；证据一并写进 SMOKE_JSON 便于定位。
  const consoleErrors = [];
  const onConsoleMessage = (event) => {
    if (event.level === 3) consoleErrors.push(String(event.message));
  };
  mainWindow.webContents.on('console-message', onConsoleMessage);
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
  // S5.5-C：基础清单跑完后再补跑新增视图的 E2E 检查。console-message 监听
  // 要留到扩展检查之后才摘，否则扩展动作里的 CSP / 未捕获错误会被漏掉。
  const extraChecks = await runExtraSmokeChecks(result);
  result.results.push(...extraChecks);
  // mono 的 350ms 防抖 prefs.set 此时早已落盘；把 board.cols 还原成快照。
  const colsRestored = restoreGuiCols();
  result.results.push(['S5.5-C 共享偏好 board.cols 已恢复冒烟前值', colsRestored]);
  // S10-A：外壳偏好在冒烟里被主题/侧栏/模块切换改写过，结束前原子还原快照。
  const prefsRestored = restoreShellPrefs();
  result.results.push(['S10-A 外壳偏好 shell_prefs.json 已恢复冒烟前值', prefsRestored]);
  result.ok = !!result.ok && extraChecks.every((entry) => entry[1])
    && colsRestored && prefsRestored;
  mainWindow.webContents.off('console-message', onConsoleMessage);
  if (consoleErrors.length) {
    result.results.push([`渲染层控制台错误 ${consoleErrors.length} 条`, false]);
    result.consoleErrors = consoleErrors;
    result.ok = false;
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
  // 2026-11-28：原来这里直接 app.quit()，用户点第二次时"什么都没发生"
  // —— 正是"打不开新界面"最容易被误判成崩溃的场景。给一句可执行的说明：
  // 告诉用户已有实例、已尝试切前台、看不到就结束哪个进程。
  const zh = readSetting('language.txt', ALLOWED_LANGS, 'en-US') !== 'en-US';
  try {
    dialog.showMessageBoxSync({
      type: 'info',
      title: zh ? '界面已经在运行' : 'Workspace already running',
      message: zh
        ? '已经有一个工作台在运行。\n已尝试把它的窗口切到前台；如果仍然看不到，'
          + '请在任务管理器结束 SphereMotion.exe 后重试。'
        : 'A workspace is already running.\nTried to bring its window to the '
          + 'front. If you still cannot see it, end SphereMotion.exe in Task '
          + 'Manager and try again.',
      buttons: [zh ? '好' : 'OK'],
      noLink: true,
    });
  } catch {
    // 没有图形会话时别因为弹窗失败再崩一次
  }
  app.quit();
} else {
  app.on('second-instance', () => {
    // 第一个实例可能：(a) 窗口还在但被最小化/被别的窗口盖住；(b) 窗口已经
    // 关了而进程还在。前者提到前台，后者必须**补一个窗口** —— 否则用户点
    // 第二次得到的仍然是"什么都没发生"（2026-11-28 报障）。
    trace('second-instance -> focus or recreate');
    if (mainWindow) {
      if (mainWindow.isMinimized()) mainWindow.restore();
      mainWindow.show();
      mainWindow.focus();
    } else {
      createWindow();
    }
  });
  trace('before whenReady');
  app.whenReady().then(() => {
    app.setAppUserModelId(APP_ID);
    trace('whenReady resolved');
    // 动作清单以 Python 契约为准（见 refreshActionContract）。
    // 窗口可立即创建，只有需要动作名称的请求等待这次查询。
    actionContractReady = refreshActionContract();
    createWindow();
  }).catch((error) => {
    trace(`whenReady failed: ${error && error.stack ? error.stack : error}`);
  });
  app.on('render-process-gone', (_event, _contents, details) => {
    trace(`render-process-gone ${JSON.stringify(details)}`);
  });
  app.on('child-process-gone', (_event, details) => {
    trace(`child-process-gone ${JSON.stringify(details)}`);
  });
  app.on('window-all-closed', () => {
    stopAllPreviews();
    daemonClient.stop();
    if (process.platform !== 'darwin') app.quit();
  });
  app.on('before-quit', () => {
    contractAbort.abort();
    stopAllPreviews();
    daemonClient.stop();
  });
  app.on('activate', () => {
    if (BrowserWindow.getAllWindows().length === 0) createWindow();
  });
}
