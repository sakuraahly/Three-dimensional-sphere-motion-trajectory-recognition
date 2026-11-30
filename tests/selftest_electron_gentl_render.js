// 判据：Electron 相机页必须渲染**工业相机（GenTL）**行。
//
// 为什么需要它（2026-11-29 全流程审计）：
// Electron 的 `renderCameras()` 只读 `data.devices`，而那一份是 Windows PnP 枚举 ——
// GenTL 设备不属于 Camera 设备类、也没有 OpenCV 编号，**永远不在里面**。
// 于是"插上 Hikrobot 相机 → 打开 Electron 相机页 → 一片空白"，
// 用户只能回 Tk 相机管理去找。后端（apps/tools/cameras.py）早就把 gentl 段
// 放在 `--json` 里了，是渲染层没消费。
//
// 本判据用最小 DOM stub 加载**真实的** `electron/src/app.js`，不启动 Electron
// （GUI 在 CI / 无人值守环境起不来，但渲染逻辑可以单独验）。
const fs = require('fs');
const path = require('path');

const ROOT = path.resolve(__dirname, '..');
const src = fs.readFileSync(path.join(ROOT, 'electron/src/app.js'), 'utf8');

let okAll = true;
const results = [];
function ck(label, ok, detail) {
  okAll = okAll && ok;
  results.push([label, ok]);
  console.log(`  [${ok ? '通过' : '不达标'}] ${label}${detail ? `（${detail}）` : ''}`);
}

// ---------------- 最小 DOM stub ----------------
function makeEl(tag) {
  return {
    tagName: tag, innerHTML: '', children: [], style: {}, dataset: {},
    classList: { add() {}, remove() {}, toggle() {}, contains() { return false; } },
    appendChild(c) { this.children.push(c); return c; },
    addEventListener() {}, removeEventListener() {}, setAttribute() {},
    getAttribute() { return null; }, focus() {}, blur() {},
    querySelector() { return null; }, querySelectorAll() { return []; },
  };
}
const stage = makeEl('div');
stage.dataset = { stage: 'cameras' };

global.document = {
  readyState: 'complete',
  querySelector(sel) { return sel === '.stage[data-stage="cameras"]' ? stage : null; },
  querySelectorAll() { return []; },
  createElement: makeEl,
  createElementNS: (_ns, tag) => makeEl(tag),
  addEventListener() {},
  body: makeEl('body'),
  documentElement: makeEl('html'),
};
global.window = {
  shell: {
    query: async () => ({}), call: async () => ({}), getInfo: async () => ({}),
    saveSetting: async () => ({}), previewStart: async () => ({}),
    previewStop: async () => ({}), previewSnapshot: async () => ({}),
    onPreviewEvent() {}, openPath: async () => ({}),
    minimize() {}, maximize() {}, close() {},
  },
  addEventListener() {}, removeEventListener() {},
  localStorage: { getItem() { return null; }, setItem() {} },
  matchMedia: () => ({ matches: false, addEventListener() {} }),
  setTimeout, clearTimeout, requestAnimationFrame: (f) => setTimeout(f, 0),
  location: { hash: '' },
};
global.navigator = { language: 'zh-CN' };
global.localStorage = global.window.localStorage;
global.requestAnimationFrame = global.window.requestAnimationFrame;
global.setInterval = () => 0;
global.clearInterval = () => {};

// ---------------- 加载真实 app.js ----------------
let probe = null;
try {
  // 普通脚本：用 new Function 给它隔离作用域，只导出要验的符号。
  new Function(src + '\n;globalThis.__probe = { renderCameras, state, t, findCameraForPreview };')();
  probe = globalThis.__probe;
} catch (err) {
  console.log(`  [不达标] 加载 electron/src/app.js 失败：` +
              `${err.constructor.name}: ${err.message}`);
  console.log('\n判定结果：有不达标项');
  process.exit(1);
}

// ---------------- 场景 1：没有 GenTL 设备（本机现状）----------------
probe.state.cameras = {
  devices: [{ order: 0, name: 'aoni left', identity: 'USB\\X' }],
  bound: {}, gentl: { available: true, error: '', devices: [] },
};
stage.innerHTML = '';
probe.renderCameras();
ck('无 GenTL 设备时不渲染 GenTL 行', !stage.innerHTML.includes('gentl-row'));
ck('无 GenTL 时设备计数只算 PnP', />1</.test(stage.innerHTML),
   (stage.innerHTML.match(/panel-tag">(\d+)</) || [])[1]);

// ---------------- 场景 2：有 GenTL 设备 ----------------
probe.state.cameras = {
  devices: [{ order: 0, name: 'aoni left', identity: 'USB\\X' }],
  bound: { left: { name: 'MV-CS004-10UC', serial: 'DB0448677' } },
  gentl: {
    available: true, error: '',
    devices: [{ serial: 'DB0448677', model: 'MV-CS004-10UC',
                display_name: 'Hikrobot', tl_type: 'U3V' }],
  },
};
stage.innerHTML = '';
probe.renderCameras();
const html = stage.innerHTML;
ck('渲染出 GenTL 行（插着工业相机时看得见）', html.includes('gentl-row'));
ck('显示型号（用户要能认出是哪台）', html.includes('MV-CS004-10UC'));
ck('显示 serial（绑定靠它）', html.includes('DB0448677'));
ck('身份是 gentl:<serial>，不是伪造的 OpenCV 编号',
   html.includes('data-preview-device="gentl:DB0448677"'));
// 2026-11-29：绑定必须传 `serial:<S>`。之前传的是 `gentl:<serial>`，
// 而 `cameras.py pin` 只认 `serial:` 前缀 → 三个「绑定」按钮**永远失败**，
// 界面还看不出是参数格式错（这是审计抓到的第 1 号假入口）。
ck('绑定传 serial:<S>（cameras.py pin 认的前缀）',
   html.includes('data-bind-value="serial:DB0448677"'));
ck('绑定**不**传 gentl:<serial>（那是预览身份，pin 不认）',
   !html.includes('data-bind-value="gentl:DB0448677"'));
ck('已绑定的角色 pill 亮起（能看出绑没绑）', /role-pill on/.test(html));
ck('设备计数含 GenTL', />2</.test(stage.innerHTML),
   (stage.innerHTML.match(/panel-tag">(\d+)</) || [])[1]);
ck('预览下拉框含工业相机（不然选不到）',
   html.includes('>GenTL MV-CS004-10UC<'));
ck('「开始预览」不被 devices.length 卡住',
   !/id="preview-start" disabled/.test(html));

// ---------------- 场景 3：后端不可用 ----------------
probe.state.cameras = {
  devices: [], bound: {},
  gentl: { available: false, error: '没装 harvesters', devices: [] },
};
stage.innerHTML = '';
probe.renderCameras();
ck('后端不可用时把原因说出来（不是静默空白）',
   stage.innerHTML.includes('没装 harvesters'));

// ---------------- 场景 4：老后端没有 gentl 键（向后兼容）----------------
probe.state.cameras = {
  devices: [{ order: 0, name: 'aoni left', identity: 'USB\\X' }], bound: {},
};
stage.innerHTML = '';
let threw = null;
try {
  probe.renderCameras();
} catch (err) {
  threw = err;
}
ck('老后端缺 gentl 键时不崩（向后兼容）', threw === null,
   threw ? `${threw.constructor.name}: ${threw.message}` : '');

// ---------------- 场景 5：预览下拉选中工业相机时要能找到它 ----------------
// 审计抓到的第 2 号假入口：调用点只搜 state.cameras.devices，
// 选中 GenTL 后 device 为 undefined → 静默 return，点了没反应。
probe.state.cameras = {
  devices: [{ order: 0, name: 'aoni left', identity: 'USB\\X' }],
  bound: {},
  gentl: { available: true, error: '', devices: [{ serial: 'DB0448677', model: 'MV-CS004-10UC' }] },
};
const selectStub = (value) => { global.document.querySelector = (sel) => (sel === '#prev-device' ? { value } : (sel === '.stage[data-stage="cameras"]' ? stage : null)); };
selectStub('gentl:DB0448677');
const got = probe.findCameraForPreview();
ck('预览下拉选工业相机 → 能解析出设备（不再是静默 undefined）',
   got !== null && got !== undefined, got ? JSON.stringify(got.identity) : 'null');
ck('解析出的 identity 是 gentl:<serial>（preview_host 认这个）',
   got && got.identity === 'gentl:DB0448677', got ? got.identity : '');
ck('不伪造 GenTL 的 order（它没有 OpenCV 编号）',
   got && got.order === undefined, got ? String(got.order) : '');

selectStub('USB\\X');
const pnp = probe.findCameraForPreview();
ck('下拉选 PnP 设备仍然能解析（没被改坏）',
   pnp && pnp.identity === 'USB\\X', pnp ? pnp.identity : 'null');

selectStub('does-not-exist');
const miss = probe.findCameraForPreview();
ck('选了个不存在的值 → 返回 null（调用方会 toast，不再静默）', miss === null);

// 还原 querySelector
global.document.querySelector = (sel) => (sel === '.stage[data-stage="cameras"]' ? stage : null);

// ---------------- 场景 6：开发者模式要真的 gate 诊断 ----------------
// 审计发现：`loadDiagnostics()` 在 enterWorkspace() 里**无条件**跑，而那条命令
// 在主进程是 120 秒超时的 check_standards + i18n_guard。用户模式把结果藏起来
// 就等于白跑一次长任务，还占 CPU；而且与 Tk 主线（用户模式不跑自检）不一致。
const appSrcText = src;
ck('诊断只在开发者模式加载（用户模式不跑那 120 秒子进程）',
   /function maybeLoadDiagnostics\(/.test(appSrcText)
   && /state\.mode\s*!==\s*'developer'/.test(appSrcText));
ck('启动时用 maybeLoadDiagnostics 而不是无条件 loadDiagnostics',
   /void loadAll\(true, false\);\s*\n[\s\S]{0,700}?maybeLoadDiagnostics\(\);/.test(appSrcText)
   && !/void loadAll\(true, false\);\s*\n\s*void loadDiagnostics\(\);/.test(appSrcText));
ck('切到开发者模式会补拉诊断（否则面板空白像坏了）',
   /if \(developer && state\.booted\) maybeLoadDiagnostics\(\);/.test(appSrcText));

console.log(`\n共 ${results.length} 项，不达标 ${results.filter(r => !r[1]).length} 项`);
console.log(`判定结果：${okAll ? '全部通过' : '有不达标项'}`);
process.exit(okAll ? 0 : 1);
