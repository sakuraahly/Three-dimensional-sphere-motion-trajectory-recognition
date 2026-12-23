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
    contains(node) { return this === node || this.children.includes(node); },
    insertAdjacentHTML(_where, html) { this.innerHTML += html; },
    addEventListener() {}, removeEventListener() {}, setAttribute() {},
    getAttribute() { return null; }, focus() {}, blur() {},
    querySelector() { return null; }, querySelectorAll() { return []; },
  };
}
const stage = makeEl('div');
stage.dataset = { stage: 'cameras' };

// 查询刷新判据要读状态栏 / 总览里的节点；用一张可查询的最小节点表，
// 未知选择器仍返回 null（和真实 DOM 缺节点时一致，不会掩盖漏节点）。
const domNodes = new Map();
function domNode(selector) {
  if (!domNodes.has(selector)) domNodes.set(selector, makeEl('div'));
  return domNodes.get(selector);
}
domNodes.set('.stage[data-stage="cameras"]', stage);
function defaultQuery(selector) { return domNodes.get(selector) || null; }
['#conn-dot', '#conn-text', '#sessions-value', '#sessions-foot',
  '#python-value', '#python-foot', '#readiness-camera', '#readiness-calib',
  '#task-rows', '#task-count', '#session-items', '#dev-guard',
  '#dev-standards', '#dev-bridge', '#toast',
  '.stage[data-stage="viewer3d"]'].forEach(domNode);

global.document = {
  readyState: 'complete',
  activeElement: null,
  querySelector: defaultQuery,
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
  new Function(src + '\n;globalThis.__probe = { renderCameras, renderViewer, state, t, findCameraForPreview, previewError, applyPreviewEvent, navigate, loadAll, loadSessionPoints, mergeSessionPoints, queryDaemonFirst, queryStatusText, queryFreshness, resetTrajPoints: () => { trajPointsLoaded = false; } };')();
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
global.document.querySelector = defaultQuery;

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

// ---------------- 场景 7：预览包的分界和生命周期 ----------------
const { PreviewWireDecoder } = require(path.join(ROOT, 'electron/src/preview_wire.js'));
const rejects = (tryDecode, match) => {
  try { tryDecode(); } catch (error) { return match.test(error.message); }
  return false;
};
function record(kind, body) {
  const header = Buffer.alloc(5);
  header.writeUInt32LE(body.length);
  header[4] = kind;
  return Buffer.concat([header, body]);
}
const control = (type) => record(1, Buffer.from(JSON.stringify({ type }), 'utf8'));
const payload = Buffer.from([0xff, 0xd8, 0xaa, 0x00, 0xff, 0xd9]);
const media = Buffer.alloc(24);
media.write('SM');
media[2] = 1;
media[4] = 1;
media.writeUInt16LE(64, 6);
media.writeUInt16LE(48, 8);
media.writeUInt32LE(7, 10);
media.writeBigUInt64LE(1234n, 14);
const packet = record(2, Buffer.concat([media, payload]));
const mixed = Buffer.concat([control('ready'), packet, control('end')]);
for (const chunkSize of [1, 11, mixed.length]) {
  const decoder = new PreviewWireDecoder();
  const received = [];
  for (let offset = 0; offset < mixed.length; offset += chunkSize) {
    decoder.push(mixed.subarray(offset, offset + chunkSize), (event) => received.push(event));
  }
  decoder.finish();
  const frame = received[1];
  ck(`分片 ${chunkSize} 字节时保持控制、JPEG、结束顺序`,
     received.map((event) => event.type).join() === 'ready,frame,end' &&
     frame.w === 64 && frame.h === 48 && frame.seq === 7 && frame.timestampUs === 1234 &&
     Buffer.from(frame.jpegBytes).equals(payload));
}
for (const [kind, cap] of [[1, 64 * 1024], [2, 8 * 1024 * 1024], [9, 0]]) {
  const header = Buffer.alloc(5);
  header.writeUInt32LE(cap + 1);
  header[4] = kind;
  ck(`类型 ${kind} 的非法长度仅靠头部就能拒绝`,
     rejects(() => new PreviewWireDecoder().push(header, () => {}), /length or kind/));
}
const badVersion = Buffer.from(packet);
badVersion[7] = 2;
ck('预览拒绝不兼容的媒体版本',
   rejects(() => new PreviewWireDecoder().push(badVersion, () => {}), /Invalid preview JPEG/));
ck('预览拒绝非法 JSON 控制记录',
   rejects(() => new PreviewWireDecoder().push(record(1, Buffer.from('{oops')), () => {}), /JSON|Unexpected|property/));
for (const n of [3, packet.length - 2]) {
  const decoder = new PreviewWireDecoder();
  decoder.push(packet.subarray(0, n), () => {});
  ck(`截断在 ${n} 字节时 EOF 报错`, rejects(() => decoder.finish(), /Truncated/));
}
const previewMain = fs.readFileSync(path.join(ROOT, 'electron/src/main.js'), 'utf8');
probe.state.preview.errors.cameras = '相机读取失败';
probe.state.preview.status.cameras = 'error';
probe.applyPreviewEvent({ type: 'exit', slot: 'cameras', code: 3,
  tail: ['Media Foundation ActivateObject: HRESULT 0x80070005'] });
const denied = probe.previewError('cameras');
ck('相机访问被拒时保留底层错误，并显示相机权限的排查步骤',
   denied.reason.includes('0x80070005') && denied.next === probe.t('prevAccessDenied'));
probe.state.preview.errors.cameras = '无法打开相机\n下一步：确认采集索引';
ck('其他预览错误保留后端给出的原排查步骤',
   probe.previewError('cameras').next === '确认采集索引');
delete probe.state.preview.errors.cameras;
delete probe.state.preview.status.cameras;
ck('实时预览显式开启二进制模式，抓拍保留原入口',
   previewMain.includes("previewArgv(raw, ['--watch-stdin', '--binary-preview'])") &&
   previewMain.includes("previewArgv(raw, ['--snapshot', target])"));
ck('预览槽位由主进程覆盖，旧进程事件通过实例守卫',
   previewMain.includes("const isCurrent = () => previews.get(slot)?.child === child") &&
   previewMain.includes("webContents.send('preview:event', { ...message, slot })"));

const findExisting = document.querySelector;
const navigationNodes = new Map(['.page[data-page="cameras"]', '.page[data-page="realtime"]',
  '#crumb-current', '#content'].map((selector) => [selector, makeEl('div')]));
document.querySelector = (selector) => navigationNodes.get(selector) || findExisting(selector);
const stoppedSlots = [];
const restoreStop = window.shell.previewStop;
window.shell.previewStop = async ({ slot }) => { stoppedSlots.push(slot); };
probe.state.nav = 'realtime';
probe.state.preview.active.main = { running: false };
probe.navigate('cameras');
probe.state.preview.active.cameras = { running: false };
probe.navigate('realtime');
ck('相机页与实时页互切时取消仍在打开的预览', stoppedSlots.join() === 'main,cameras');
document.querySelector = findExisting;
window.shell.previewStop = restoreStop;

// ---------------- 场景 7.5：三维页按 kind 选候选（P2 group/kind） ----------------
// 旧实现用 `group === 'stereo'` 判断三维候选，而 group 现在改成真实分组名
// （平行双目 / 实验1/梨子…）之后就不再等于 'stereo'。新口径是稳定 kind；旧桥
// payload 没有 kind 时回退 group，避免把老 renderer 打回"没有双目会话"。
probe.state.trajSession = 'keep';   // 阻止 renderViewer 自动 loadTrajectory
probe.state.traj = null;
probe.state.data = {
  sessions: {
    total: 4,
    items: [
      { id: 'stereo-new', rel: 'data/stereo/parallel/a', group: '平行双目',
        kind: 'stereo', has_traj3d: false, traj_points: 0 },
      { id: 'legacy-no-kind', rel: 'data/stereo/parallel/c', group: 'stereo',
        has_traj3d: false, traj_points: 0 },
      { id: 'unknown-old', rel: 'data/stereo/parallel/b', group: 'stereo',
        kind: 'unknown', has_traj3d: false, traj_points: 0 },
      { id: 'mono-sess', rel: 'data/mono/d', group: '',
        kind: 'mono', has_traj3d: false, traj_points: 0 },
    ],
  },
  status: null, tasks: null, diagnostics: null,
};
const viewerStage = domNode('.stage[data-stage="viewer3d"]');
viewerStage.innerHTML = '';
probe.renderViewer();
const selectMatch = /<select id="traj-session">([\s\S]*?)<\/select>/.exec(viewerStage.innerHTML);
const trajOptions = selectMatch ? selectMatch[1] : '';
ck('三维下拉收录 kind=stereo 的会话（不再看 group 名字）',
   trajOptions.includes('stereo-new'));
ck('三维下拉收录旧 payload（无 kind、group===stereo）的会话（向后兼容）',
   trajOptions.includes('legacy-no-kind'));
ck('kind=unknown 的会话不进三维下拉（即使 group 曾是 stereo）',
   !trajOptions.includes('unknown-old'));
ck('单目会话（kind=mono）不进三维下拉',
   !trajOptions.includes('mono-sess'));

const viewer3dSrc = fs.readFileSync(
  path.join(ROOT, 'electron/src/views/viewer3d_view.js'), 'utf8');
ck('viewer3d_view 用 kind 过滤双目，并保留旧 group 回退',
   /s\.kind\s*\?\s*s\.kind\s*===\s*'stereo'\s*:\s*s\.group\s*===\s*'stereo'/
     .test(viewer3dSrc));

// ---------------- 场景 8：查询新鲜度 / 取消 / 迟到回复 ----------------
// 这些判据把 10 秒超时、重叠刷新、迟到回复都变成**可控**的：
// 定时器换成手摇时钟，桥换成 deferred，不靠真实等待。
(async function runRefreshChecks() {
  const realShellQuery = window.shell.query;
  const flushTasks = () => new Promise((resolve) => setImmediate(resolve));
  // 首屏 `sessions` 逻辑名实际发出的 wire 命令是 `sessions-light`；账本仍叫 sessions。
  const wire = (command) => (command === 'sessions-light' ? 'sessions' : command);
  function deferred() {
    let resolve;
    const promise = new Promise((res) => { resolve = res; });
    return { promise, resolve };
  }
  function fakeTimers() {
    const realSet = global.setTimeout;
    const realClear = global.clearTimeout;
    const timers = new Map();
    let next = 1;
    global.setTimeout = (fn, ms = 0) => {
      const id = next++;
      timers.set(id, { fn, ms });
      return id;
    };
    global.clearTimeout = (id) => { timers.delete(id); };
    return {
      count: () => timers.size,
      delays: () => [...timers.values()].map((item) => item.ms),
      fire(ms) {
        let fired = 0;
        for (const [id, item] of [...timers]) {
          if (item.ms <= ms) {
            timers.delete(id);
            item.fn();
            fired += 1;
          }
        }
        return fired;
      },
      restore() {
        global.setTimeout = realSet;
        global.clearTimeout = realClear;
      },
    };
  }
  const sample = {
    sessions: { total: 7, items: [] },
    status: {
      python: '3.14.7', platform: 'win32',
      versions: { cv2: '4.10', numpy: '2.0' },
      camera_roles: ['left'], calibration: { stereo: { present: true } },
    },
    tasks: { total: 2, items: [] },
  };
  const okResult = (name) => ({ ok: true, data: sample[name] });
  const failResult = () => ({ ok: false, error: 'offline' });
  function resetRefreshState() {
    probe.state.data = { sessions: null, status: null, tasks: null, diagnostics: null };
    probe.state.connected = false;
    probe.state.loading = false;
    probe.state.nav = 'overview';
    probe.state.lang = 'zh-CN';
    for (const name of Object.keys(probe.queryFreshness)) delete probe.queryFreshness[name];
  }
  const connText = () => document.querySelector('#conn-text').textContent;
  const clock = fakeTimers();

  // ---- 超时：逐项报超时，迟到的回复不许改结论 ----
  resetRefreshState();
  const waits = { sessions: deferred(), status: deferred(), tasks: deferred() };
  window.shell.query = (command) => waits[wire(command)].promise;
  const timedRun = probe.loadAll(true, false);
  await flushTasks();
  ck('每轮刷新只挂一个 10s 超时计时器',
     clock.count() === 1 && clock.delays()[0] === 10000,
     `timers=${clock.count()} delays=${clock.delays().join(',')}`);
  clock.fire(10000);
  await timedRun;
  const timeoutText = connText();
  ck('超时后计时器被清掉（不留在后台占着）', clock.count() === 0, `timers=${clock.count()}`);
  ck('超时按查询逐项本地化，且不把等待说成已连接',
     timeoutText.startsWith('Python 未连接') && timeoutText.includes('0/3 最新')
     && timeoutText.includes('会话 超时') && timeoutText.includes('运行环境 超时')
     && timeoutText.includes('任务 超时'), timeoutText);
  ck('超时的查询不算这一轮成功（不伪造数据）',
     probe.state.data.sessions === null && probe.state.connected === false);
  waits.sessions.resolve(okResult('sessions'));
  waits.status.resolve(okResult('status'));
  waits.tasks.resolve(okResult('tasks'));
  await flushTasks();
  await flushTasks();
  ck('超时后的迟到回复不覆盖超时结论',
     probe.state.data.sessions === null && connText() === timeoutText);
  // ---- 重叠：新一轮取消旧一轮，旧轮计时器与迟到结果都作废 ----
  resetRefreshState();
  const first = { sessions: deferred(), status: deferred(), tasks: deferred() };
  let active = first;
  window.shell.query = (command) => active[wire(command)].promise;
  const firstRun = probe.loadAll(true, false);
  await flushTasks();
  ck('第一轮启动了计时器', clock.count() === 1, `timers=${clock.count()}`);
  const second = { sessions: deferred(), status: deferred(), tasks: deferred() };
  active = second;
  const secondRun = probe.loadAll(true, false);
  await flushTasks();
  ck('新一轮取消旧轮的 10s 计时器（不是两个并排挂）',
     clock.count() === 1 && clock.delays()[0] === 10000,
     `timers=${clock.count()} delays=${clock.delays().join(',')}`);
  first.sessions.resolve(okResult('sessions'));
  first.status.resolve(okResult('status'));
  first.tasks.resolve(okResult('tasks'));
  await flushTasks();
  ck('被取代那一轮的迟到回复不写 state',
     probe.state.data.sessions === null && probe.state.connected === false,
     `sessions=${JSON.stringify(probe.state.data.sessions)}`);
  second.sessions.resolve(okResult('sessions'));
  second.status.resolve(okResult('status'));
  second.tasks.resolve(okResult('tasks'));
  await secondRun;
  await firstRun;
  ck('新一轮结果胜出（迟到的一方不会后写覆盖）',
     probe.state.data.sessions && probe.state.data.sessions.total === 7);
  ck('重叠刷新结束后计时器全部释放', clock.count() === 0, `timers=${clock.count()}`);
  ck('完成状态报告 3/3 最新且已连接',
     connText().startsWith('Python 已连接') && connText().includes('3/3 最新'),
     connText());
  // ---- 连接状态不许拿缓存冒充：逐项“上次成功” ----
  resetRefreshState();
  window.shell.query = (command) => Promise.resolve(okResult(wire(command)));
  await probe.loadAll(true, false);
  ck('全部成功：3/3 最新 + 已连接',
     connText().startsWith('Python 已连接') && connText().includes('3/3 最新'),
     connText());
  ck('成功结果真的进总览',
     document.querySelector('#sessions-value').textContent === '7');
  const successAts = ['sessions', 'status', 'tasks']
    .map((name) => probe.queryFreshness[name].lastSuccessAt);
  ck('每一项各自记录上次成功时间',
     successAts.every((at) => Number.isFinite(at)));

  window.shell.query = (command) => Promise.resolve(wire(command) === 'sessions'
    ? { ok: true, data: { total: 8, items: [] } } : failResult());
  await probe.loadAll(true, false);
  const partialText = connText();
  ck('部分成功仍算已连接，但失败项逐项标出“上次成功”',
     partialText.startsWith('Python 已连接') && partialText.includes('1/3 最新')
     && partialText.includes('运行环境 上次成功')
     && partialText.includes('任务 上次成功'), partialText);
  ck('失败项保留缓存，成功项更新',
     probe.state.data.status && probe.state.data.status.python === '3.14.7'
     && document.querySelector('#sessions-value').textContent === '8');

  window.shell.query = () => Promise.resolve(failResult());
  await probe.loadAll(true, false);
  const allFailText = connText();
  ck('全部失败：明确未连接，缓存标成“上次成功”而不是已连接',
     allFailText.startsWith('Python 未连接') && allFailText.includes('0/3 最新')
     && allFailText.includes('会话 上次成功')
     && !allFailText.includes('Python 已连接'), allFailText);
  ck('全部失败时缓存仍显示（不白屏，但状态说清是旧数据）',
     probe.state.data.sessions
     && document.querySelector('#sessions-value').textContent === '8');

  probe.state.lang = 'en-US';
  await probe.loadAll(true, false);
  const englishText = connText();
  ck('英文模式下逐项新鲜度也本地化',
     englishText.startsWith('Python not connected') && englishText.includes('0/3 fresh')
     && englishText.includes('sessions last success')
     && englishText.includes('runtime last success')
     && englishText.includes('tasks last success'), englishText);
  probe.state.lang = 'zh-CN';
  // ---- 焦点：用户正在数据页表单里输入时不重绘该分区 ----
  resetRefreshState();
  probe.state.nav = 'data';
  const dataStage = domNode('.stage[data-stage="data"]');
  dataStage.innerHTML = 'SENTINEL';
  const focused = { matches: () => true };
  dataStage.contains = (node) => node === focused;
  document.activeElement = focused;
  window.shell.query = (command) => Promise.resolve(okResult(command));
  await probe.loadAll(true, false);
  ck('焦点在数据页表单里时不重绘该分区',
     dataStage.innerHTML === 'SENTINEL', dataStage.innerHTML);
  ck('用户焦点对象保持不变', document.activeElement === focused);
  document.activeElement = null;
  dataStage.contains = () => false;
  await probe.loadAll(true, false);
  ck('焦点离开后恢复重绘（闸门不是永久的）',
     dataStage.innerHTML !== 'SENTINEL'
     && dataStage.innerHTML.includes('stage-filter-data'));

  window.shell.query = realShellQuery;
  clock.restore();
  document.activeElement = null;
  probe.state.nav = 'overview';

  // ---------------- 场景 9：轻量首屏 + 三维页按需点数（P3） ----------------
  // 首屏 sessions 发轻量（daemon 用 session.list{lite:true}，回落 query('sessions-light')）；
  // 进入三维页再异步取完整 sessions，按 rel 合并点数、默认选择最终正确。
  const realDaemon = window.shell.daemonCall;
  const realCall = window.shell.call;
  window.shell.call = async () => ({ ok: false, error: 'no trajectory in test' });
  const statusSample = {
    python: '3.14.7', platform: 'win32',
    versions: { cv2: '4.10', numpy: '2.0' },
    camera_roles: [], calibration: { stereo: { present: false } },
  };
  const lightPayload = () => ({
    total: 3,
    items: [
      { id: 'stereo-a', rel: 'data/stereo/p/a', kind: 'stereo', group: '平行双目', has_traj3d: true, frames: 120 },
      { id: 'stereo-b', rel: 'data/stereo/p/b', kind: 'stereo', group: '平行双目', has_traj3d: true, frames: 300 },
      { id: 'mono-c', rel: 'data/mono/c', kind: 'mono', group: '', has_traj3d: false, frames: 50 },
    ],
  });
  const lightResponder = (command) => {
    if (command === 'sessions-light') return Promise.resolve({ ok: true, data: lightPayload() });
    if (command === 'status') return Promise.resolve({ ok: true, data: statusSample });
    if (command === 'tasks') return Promise.resolve({ ok: true, data: { total: 0, items: [] } });
    return Promise.resolve({ ok: false, error: `unexpected ${command}` });
  };
  function resetSessions() {
    probe.state.data = { sessions: null, status: null, tasks: null, diagnostics: null };
    probe.state.trajSession = '';
    probe.state.traj = null;
    probe.state.nav = 'overview';
  }

  // ---- 9.1 daemon 侧用 session.list({lite:true}) ----
  resetSessions();
  const daemonCalls = [];
  window.shell.daemonCall = async (method, args) => {
    daemonCalls.push({ method, args });
    if (method === 'session.list') return { ok: true, data: lightPayload() };
    if (method === 'system.status') return { ok: true, data: statusSample };
    return { ok: true, data: { total: 0, items: [] } };
  };
  window.shell.query = (command) => Promise.reject(new Error(`daemon 可用时不该发 legacy: ${command}`));
  await probe.loadAll(true, false);
  const listCall = daemonCalls.find((item) => item.method === 'session.list');
  ck('首屏 sessions 走 daemon session.list（账本仍叫 sessions）',
     !!listCall && probe.state.data.sessions.total === 3,
     listCall ? 'called' : 'no session.list');
  ck('daemon session.list 带 {lite:true}（不解析 traj3d.json）',
     !!listCall && listCall.args && listCall.args.lite === true,
     listCall ? JSON.stringify(listCall.args) : '');
  ck('daemon 轻量项不含 traj_points 键',
     probe.state.data.sessions.items.every((item) => !('traj_points' in item)));

  // ---- 9.2 daemon 失败回落 query('sessions-light') ----
  resetSessions();
  window.shell.daemonCall = async () => ({ ok: false, error: 'daemon down' });
  let lightCount = 0;
  window.shell.query = (command) => {
    if (command === 'sessions-light') lightCount += 1;
    return lightResponder(command);
  };
  await probe.loadAll(true, false);
  ck('daemon 不可用时回落到 query(sessions-light)', lightCount === 1, `lightCount=${lightCount}`);
  ck('轻量首屏仍拿到完整会话列表', probe.state.data.sessions.total === 3);

  // ---- 9.3 轻量阶段：不自动选、标签不冒充 0 ----
  probe.state.nav = 'viewer3d';
  probe.state.trajSession = '';
  viewerStage.innerHTML = '';
  probe.renderViewer();
  ck('轻量阶段不自动选默认（点数未知不替用户选）', probe.state.trajSession === '');
  ck('点数未知时标签是「· 3D」而非「· 3D 0」',
     viewerStage.innerHTML.includes('· 3D')
     && !/· 3D 0/.test(viewerStage.innerHTML)
     && !/· 3D (undefined|NaN)/.test(viewerStage.innerHTML),
     (viewerStage.innerHTML.match(/· 3D[^<]*/g) || []).join('|'));

  // ---- 9.4 navigate('viewer3d') 触发完整查询，点数到达后选默认 ----
  domNode('.page[data-page="viewer3d"]');
  domNode('#crumb-current');
  domNode('#content');
  domNode('#status-style');
  resetSessions();
  window.shell.daemonCall = async () => ({ ok: false });
  window.shell.query = lightResponder;
  await probe.loadAll(true, false);
  const fullDef = deferred();
  let fullCount = 0;
  window.shell.query = (command) => {
    if (command === 'sessions') { fullCount += 1; return fullDef.promise; }
    return Promise.resolve({ ok: false });
  };
  probe.navigate('viewer3d');
  await flushTasks();
  ck('进入三维页触发一次完整 sessions 查询', fullCount === 1, `fullCount=${fullCount}`);
  ck('完整点数到达前仍无默认选择', probe.state.trajSession === '');
  fullDef.resolve({
    ok: true,
    data: {
      total: 3,
      items: [
        { rel: 'data/stereo/p/a', kind: 'stereo', has_traj3d: true, traj_points: 120 },
        { rel: 'data/stereo/p/b', kind: 'stereo', has_traj3d: true, traj_points: 340 },
      ],
    },
  });
  await flushTasks(); await flushTasks(); await flushTasks();
  ck('完整点数合并后自动选「点最多」', probe.state.trajSession === 'data/stereo/p/b', probe.state.trajSession);
  ck('合并按 rel 对齐、不重建不重排列表',
     probe.state.data.sessions.items.map((item) => item.rel).join() === 'data/stereo/p/a,data/stereo/p/b,data/mono/c',
     probe.state.data.sessions.items.map((item) => item.rel).join());
  ck('合并后下拉标签显示真实点数',
     viewerStage.innerHTML.includes('· 3D 340'),
     (viewerStage.innerHTML.match(/· 3D[^<]*/g) || []).join('|'));

  // ---- 9.5 用户已选会话永不被自动选择覆盖 ----
  resetSessions();
  window.shell.daemonCall = async () => ({ ok: false });
  window.shell.query = lightResponder;
  await probe.loadAll(true, false);
  probe.state.trajSession = 'data/stereo/p/a';
  window.shell.query = (command) => (command === 'sessions'
    ? Promise.resolve({ ok: true, data: { items: [
        { rel: 'data/stereo/p/a', has_traj3d: true, traj_points: 50 },
        { rel: 'data/stereo/p/b', has_traj3d: true, traj_points: 999 },
      ] } })
    : Promise.resolve({ ok: false }));
  await probe.loadSessionPoints();
  ck('用户已选会话不被自动选择覆盖', probe.state.trajSession === 'data/stereo/p/a', probe.state.trajSession);
  ck('用户已选时点数仍被合并进去',
     probe.state.data.sessions.items.find((item) => item.rel === 'data/stereo/p/b').traj_points === 999);

  // ---- 9.6 刷新后旧的完整响应作废（代次守卫）----
  resetSessions();
  window.shell.daemonCall = async () => ({ ok: false });
  window.shell.query = lightResponder;
  await probe.loadAll(true, false);
  const staleDef = deferred();
  window.shell.query = (command) => (command === 'sessions' ? staleDef.promise : Promise.resolve({ ok: false }));
  const staleRun = probe.loadSessionPoints();   // 发起 gen=G
  window.shell.query = lightResponder;
  await probe.loadAll(true, false);             // 刷新成功 → 代次 G+1，旧响应作废
  staleDef.resolve({ ok: true, data: { items: [
    { rel: 'data/stereo/p/b', has_traj3d: true, traj_points: 999 },
  ] } });
  await staleRun;
  await flushTasks();
  ck('刷新后旧的完整响应作废（不覆盖新状态）',
     probe.state.data.sessions.items.every((item) => typeof item.traj_points !== 'number'),
     JSON.stringify(probe.state.data.sessions.items.map((item) => [item.rel, item.traj_points])));
  ck('旧响应作废时也不改用户选择', probe.state.trajSession === '');

  // ---- 9.7 失败保留列表与选择，且可重试 ----
  resetSessions();
  window.shell.daemonCall = async () => ({ ok: false });
  window.shell.query = lightResponder;
  await probe.loadAll(true, false);
  probe.state.trajSession = 'data/stereo/p/a';
  window.shell.query = (command) => (command === 'sessions'
    ? Promise.resolve({ ok: false, error: 'boom' }) : Promise.resolve({ ok: false }));
  await probe.loadSessionPoints();
  ck('完整查询失败保留轻量列表（不合并点数）',
     probe.state.data.sessions.items.length === 3
     && probe.state.data.sessions.items.every((item) => typeof item.traj_points !== 'number'));
  ck('完整查询失败保留用户选择', probe.state.trajSession === 'data/stereo/p/a');
  window.shell.query = (command) => (command === 'sessions'
    ? Promise.resolve({ ok: true, data: { items: [
        { rel: 'data/stereo/p/b', has_traj3d: true, traj_points: 777 },
      ] } })
    : Promise.resolve({ ok: false }));
  await probe.loadSessionPoints();
  ck('失败后可重试并成功合并点数',
     probe.state.data.sessions.items.find((item) => item.rel === 'data/stereo/p/b').traj_points === 777);
  ck('重试成功也不改用户已选', probe.state.trajSession === 'data/stereo/p/a');

  // ---- 9.9 停在三维页刷新：新轻量列表立即换掉旧点数，并重新取点数 ----
  // 用户当前停在 viewer3d：此时点「刷新」走 loadAll。以前 loadAll 的 update 只重绘
  // 总览/数据页，三维页停在旧下拉与旧点数，直到离开再进入才变。本场景证明：轻量
  // 刷新成功后立即重绘三维下拉（点数回到「· 3D」），并异步再取一轮完整点数；
  // 在途的旧完整响应按代次丢弃，不覆盖新状态。
  resetSessions();
  window.shell.daemonCall = async () => ({ ok: false });
  window.shell.query = lightResponder;
  await probe.loadAll(true, false);                 // 先拿到轻量列表（nav=overview，不触发三维）
  probe.state.nav = 'viewer3d';
  // 模拟"已显示旧点数"：旧列表已合并过点数并重绘。设 trajSession 避免自动
  // loadTrajectory（那会走 canvas/绘制，不属本场景关注点）。
  probe.state.trajSession = 'data/stereo/p/a';
  probe.state.data.sessions.items[0].traj_points = 111;
  probe.state.data.sessions.items[0].has_traj3d = true;
  probe.state.data.sessions.items[1].traj_points = 222;
  probe.state.data.sessions.items[1].has_traj3d = true;
  viewerStage.innerHTML = '';
  probe.renderViewer();
  ck('前置：三维页已显示旧点数（· 3D 111）',
     viewerStage.innerHTML.includes('· 3D 111'),
     (viewerStage.innerHTML.match(/· 3D[^<]*/g) || []).join('|'));

  // 先挂一条"旧的完整点数请求"在途（gen G，先不完成），用来证明它不得覆盖新状态。
  probe.resetTrajPoints();
  const staleFull = deferred();
  const newFull = deferred();
  let oldFullCount = 0;
  let newFullCount = 0;
  window.shell.query = (command) => {
    if (command === 'sessions') { oldFullCount += 1; return staleFull.promise; }
    return Promise.resolve({ ok: false });
  };
  const staleViewerRun = probe.loadSessionPoints();       // gen G
  await flushTasks();
  ck('前置：旧的完整点数请求已在途', oldFullCount === 1, `oldFullCount=${oldFullCount}`);

  // 用户在三维页点刷新：sessions-light 返回一份新会话（点数未知）。
  const refreshedLight = {
    total: 3,
    items: [
      { id: 'stereo-new1', rel: 'data/stereo/p/a', kind: 'stereo', group: '平行双目', has_traj3d: true, frames: 120 },
      { id: 'stereo-new2', rel: 'data/stereo/p/b', kind: 'stereo', group: '平行双目', has_traj3d: true, frames: 300 },
      { id: 'mono-newc', rel: 'data/mono/c', kind: 'mono', group: '', has_traj3d: false, frames: 50 },
    ],
  };
  window.shell.query = (command) => {
    if (command === 'sessions-light') return Promise.resolve({ ok: true, data: refreshedLight });
    if (command === 'status') return Promise.resolve({ ok: true, data: statusSample });
    if (command === 'tasks') return Promise.resolve({ ok: true, data: { total: 0, items: [] } });
    if (command === 'sessions') { newFullCount += 1; return newFull.promise; }
    return Promise.resolve({ ok: false });
  };
  const refreshRun = probe.loadAll(true, false);
  await flushTasks(); await flushTasks();
  ck('刷新成功且停在三维页：DOM 立即换成新列表（旧会话换掉）',
     viewerStage.innerHTML.includes('stereo-new1')
     && !viewerStage.innerHTML.includes('stereo-a'),
     (viewerStage.innerHTML.match(/option value="[^"]*"/g) || []).join('|'));
  ck('新轻量列表点数未知：DOM 立即显示「· 3D」而非旧点数',
     viewerStage.innerHTML.includes('· 3D')
     && !/· 3D 111/.test(viewerStage.innerHTML)
     && !/· 3D 222/.test(viewerStage.innerHTML),
     (viewerStage.innerHTML.match(/· 3D[^<]*/g) || []).join('|'));
  ck('刷新后立刻再发起一轮完整 sessions（不是等离开再进入）',
     newFullCount === 1, `newFullCount=${newFullCount}`);
  await refreshRun;

  // 旧的完整响应此刻才迟到 → 代次不符，必须被丢弃。
  staleFull.resolve({ ok: true, data: { items: [
    { rel: 'data/stereo/p/a', has_traj3d: true, traj_points: 111 },
    { rel: 'data/stereo/p/b', has_traj3d: true, traj_points: 222 },
  ] } });
  await staleViewerRun;
  await flushTasks();
  ck('旧的完整点数响应迟到不覆盖新状态（代次守卫）',
     probe.state.data.sessions.items.every((item) => typeof item.traj_points !== 'number'),
     JSON.stringify(probe.state.data.sessions.items.map((item) => [item.rel, item.traj_points])));

  // 这一轮的新完整响应到达 → 合并新点数。
  newFull.resolve({ ok: true, data: { items: [
    { rel: 'data/stereo/p/a', has_traj3d: true, traj_points: 120 },
    { rel: 'data/stereo/p/b', has_traj3d: true, traj_points: 360 },
  ] } });
  await flushTasks(); await flushTasks(); await flushTasks();
  ck('刷新这一轮的新完整点数被合并',
     probe.state.data.sessions.items.find((item) => item.rel === 'data/stereo/p/b').traj_points === 360,
     JSON.stringify(probe.state.data.sessions.items.map((item) => [item.rel, item.traj_points])));
  ck('合并后 DOM 显示新点数（· 3D 360）',
     viewerStage.innerHTML.includes('· 3D 360'),
     (viewerStage.innerHTML.match(/· 3D[^<]*/g) || []).join('|'));
  ck('本轮只发一次新完整 sessions（无重复请求/死循环）',
     newFullCount === 1, `newFullCount=${newFullCount}`);

  // ---- 9.8 静态契约：两套 viewer 与接线 ----
  ck('app.js 首屏 session 逻辑名映射到 sessions-light',
     /const SESSIONS_LIGHT_COMMAND = 'sessions-light'/.test(src)
     && /command === 'sessions' \? SESSIONS_LIGHT_COMMAND : command/.test(src));
  ck('app.js daemon session.list 带 lite 参数',
     /DAEMON_QUERY_ARGS = \{ sessions: \{ lite: true \} \}/.test(src));
  ck('app.js navigate(viewer3d) 触发 loadSessionPoints',
     /if \(page === 'viewer3d'\)[\s\S]{0,240}?loadSessionPoints\(\)/.test(src));
  ck('app.js 回退 renderViewer 用 typeof traj_points === number 才自动选',
     /const known = stereo\.filter\(\(s\) => typeof s\.traj_points === 'number'\)/.test(src));
  ck('viewer3d_view 用 typeof traj_points === number 才自动选',
     /const known = stereo\.filter\(\(s\) => typeof s\.traj_points === 'number'\)/.test(viewer3dSrc));
  ck('viewer3d_view 点数未知标签写「· 3D」、已知写「· 3D N」',
     /· 3D \$\{s\.traj_points\}/.test(viewer3dSrc) && /: ' · 3D'/.test(viewer3dSrc));

  window.shell.query = realShellQuery;
  window.shell.daemonCall = realDaemon;
  window.shell.call = realCall;
  probe.state.nav = 'overview';
  probe.state.trajSession = '';

  // ---------------- 场景 10：中轴 90° 离线面板 → daemonCall 真实参数 ----------------
  // 契约来源：apps/daemon/server.py::_rpc_calib_device90_start。面板必须发送
  // root / axis / angle_deg / board_cols / board_rows / square_mm / out，
  // 内参二选一（成对 L/R，或合并 intrinsics），Z 可选正数。这里**真实挂载**
  // calibration_d90_view.js（不是 regex 猜源码），用一张手摇桥记录每次调用，
  // 并按用户操作路径触发：input/change 事件 + 点「开始」。
  const d90ViewSrc = fs.readFileSync(
    path.join(ROOT, 'electron/src/views/calibration_d90_view.js'), 'utf8');
  const flushD90 = () => new Promise((resolve) => setImmediate(resolve));

  function makeD90Sandbox(response) {
    const mount = { innerHTML: '' };
    const calls = [];
    const toasts = [];
    const handlers = { input: [], change: [], click: [] };
    const docStub = {
      querySelector(sel) { return sel === '#calib-d90-mount' ? mount : null; },
      addEventListener(type, fn) { (handlers[type] = handlers[type] || []).push(fn); },
    };
    const winStub = {
      Views: {},
      shell: {
        daemonCall: async (method, params) => {
          calls.push({ method, params });
          return response || { ok: true, data: { key: 'task-1', title: 'd90' } };
        },
        openFile: async () => ({ canceled: true }),
      },
    };
    new Function('window', 'document', d90ViewSrc)(winStub, docStub);
    const view = winStub.Views.calibrationD90;
    view.init({ getLang: () => 'zh-CN', toast: (m) => toasts.push(m) });
    const fireInput = (id, value) => {
      for (const fn of handlers.input) fn({ target: { id, value } });
    };
    const fireChange = (id, value) => {
      for (const fn of handlers.change) fn({ target: { id, value } });
    };
    const fireClick = (sel) => {
      for (const fn of handlers.click) {
        fn({ target: { closest: (s) => (s === sel ? { id: sel } : null) } });
      }
    };
    return { view, mount, calls, toasts, fireInput, fireChange, fireClick };
  }

  // 10.1 合法成对左右内参：schema 2 不发送 Z_A/Z_B
  {
    const box = makeD90Sandbox();
    box.fireInput('d90-root', 'data/calib/d90');
    box.fireInput('d90-left-intr', 'config/mono_left.json');
    box.fireInput('d90-right-intr', 'config/mono_right.json');
    box.fireInput('d90-z-a', '1200');
    box.fireInput('d90-z-b', '1180');
    box.fireChange('d90-axis', 'x');
    box.fireInput('d90-angle', '90');
    box.fireInput('d90-cols', '9');
    box.fireInput('d90-rows', '6');
    box.fireInput('d90-square', '20');
    box.fireInput('d90-output', 'config/rig90');
    box.fireClick('#d90-start');
    await flushD90(); await flushD90();
    const call = box.calls[0];
    const p = (call && call.params) || {};
    ck('D90 合法表单只发一次 calib.device90.start',
       box.calls.length === 1 && call.method === 'calib.device90.start',
       `calls=${box.calls.length}`);
    ck('D90 发送 root（不再是 capture_dir）',
       p.root === 'data/calib/d90' && !('capture_dir' in p), JSON.stringify(p));
    ck('D90 发送 axis / angle_deg（不再是 rot_axis / rot_angle）',
       p.axis === 'x' && p.angle_deg === 90 && !('rot_axis' in p) && !('rot_angle' in p));
    ck('D90 发送 board_cols / board_rows（不再是 cols / rows）',
       p.board_cols === 9 && p.board_rows === 6 && !('cols' in p) && !('rows' in p));
    ck('D90 发送 out（不再是 output）', p.out === 'config/rig90' && !('output' in p));
    ck('D90 发送 square_mm', p.square_mm === 20);
    ck('D90 不下发 Z_A/Z_B（schema 2 只用 step_mm）',
       !('z_a_mm' in p) && !('z_b_mm' in p), JSON.stringify(p));
    ck('D90 成对左/右内参下发、不带合并 intrinsics',
       p.left_intrinsics === 'config/mono_left.json'
       && p.right_intrinsics === 'config/mono_right.json' && !('intrinsics' in p));
  }

  // 10.3 只填单侧内参 → 成对要求拦下
  {
    const box = makeD90Sandbox();
    box.fireInput('d90-root', 'data/x');
    box.fireInput('d90-left-intr', 'a.json');
    box.fireClick('#d90-start');
    await flushD90(); await flushD90();
    ck('D90 只填左内参被拒绝（左右必须成对）', box.calls.length === 0,
       `calls=${box.calls.length}`);
    ck('D90 单侧内参给出可见错误', /form-error/.test(box.mount.innerHTML));
  }

  // 10.4 缺 root → 拒绝
  {
    const box = makeD90Sandbox();
    box.fireInput('d90-left-intr', 'a.json');
    box.fireInput('d90-right-intr', 'b.json');
    box.fireClick('#d90-start');
    await flushD90(); await flushD90();
    ck('D90 缺 root 被拒绝', box.calls.length === 0, `calls=${box.calls.length}`);
  }

  // 10.5 合并内参走真实单字段 intrinsics
  {
    const box = makeD90Sandbox();
    box.fireInput('d90-root', 'data/x');
    box.fireInput('d90-merged-intr', 'config/merged.npz');
    box.fireClick('#d90-start');
    await flushD90(); await flushD90();
    const p = (box.calls[0] && box.calls[0].params) || {};
    ck('D90 合并内参走 intrinsics 单字段（不假称支持）',
       box.calls.length === 1 && p.intrinsics === 'config/merged.npz'
       && !('left_intrinsics' in p) && !('right_intrinsics' in p), JSON.stringify(p));
  }

  // 10.6 留空 Z → 不下发（由图像求解）
  {
    const box = makeD90Sandbox();
    box.fireInput('d90-root', 'data/x');
    box.fireInput('d90-left-intr', 'a.json');
    box.fireInput('d90-right-intr', 'b.json');
    box.fireClick('#d90-start');
    await flushD90(); await flushD90();
    const p = (box.calls[0] && box.calls[0].params) || {};
    ck('D90 留空 Z 时不下发 z_a_mm/z_b_mm',
       box.calls.length === 1 && !('z_a_mm' in p) && !('z_b_mm' in p), JSON.stringify(p));
  }

  // 10.7 预期基线为空时渲染常驻提示，填正基线后提示消失
  {
    const box = makeD90Sandbox();
    box.view.render();
    const blankHtml = box.mount.innerHTML;
    ck('D90 空 baseline 时 DOM 有警示提示',
       blankHtml.includes('id="d90-baseline-hint"')
       && blankHtml.includes('无法自动校验相机是否装反'), '');
    box.fireInput('d90-baseline', '707');
    box.view.render();
    const filledHtml = box.mount.innerHTML;
    ck('D90 填正基线后 DOM 无警示提示',
       !filledHtml.includes('id="d90-baseline-hint"')
       && !filledHtml.includes('无法自动校验相机是否装反'), '');
  }

  // 10.8 非整数棋盘 / 角度为 0 在 daemonCall 前拒绝（已有整数与非 0 校验）
  {
    const box = makeD90Sandbox();
    box.fireInput('d90-root', 'data/x');
    box.fireInput('d90-left-intr', 'a.json');
    box.fireInput('d90-right-intr', 'b.json');
    box.fireInput('d90-cols', '8.5');
    box.fireClick('#d90-start');
    await flushD90(); await flushD90();
    ck('D90 非整数棋盘列在 spawn 前被拒绝', box.calls.length === 0, `calls=${box.calls.length}`);
    ck('D90 非整数棋盘给出可见错误', /form-error/.test(box.mount.innerHTML));
  }
  {
    const box = makeD90Sandbox();
    box.fireInput('d90-root', 'data/x');
    box.fireInput('d90-left-intr', 'a.json');
    box.fireInput('d90-right-intr', 'b.json');
    box.fireInput('d90-angle', '0');
    box.fireClick('#d90-start');
    await flushD90(); await flushD90();
    ck('D90 角度为 0 在 spawn 前被拒绝', box.calls.length === 0, `calls=${box.calls.length}`);
    ck('D90 角度为 0 给出可见错误', /form-error/.test(box.mount.innerHTML));
  }

  // 10.9 启动成功后面板显示 log_path（来自 daemon data.log_path）
  {
    const box = makeD90Sandbox({
      ok: true, data: { key: 'task-9', title: 'd90', log_path: 'logs/tasks/x.log' },
    });
    box.fireInput('d90-root', 'data/x');
    box.fireInput('d90-left-intr', 'a.json');
    box.fireInput('d90-right-intr', 'b.json');
    box.fireClick('#d90-start');
    await flushD90(); await flushD90();
    ck('D90 成功后被记录并展示 log_path',
       box.mount.innerHTML.includes('logs/tasks/x.log'), '');
  }

  // 10.10 文案与契约静态对齐
  ck('D90 说明写明「用已有 A/B 图标定、不负责现场拍图」',
     d90ViewSrc.includes('用已有 A/B 图') && d90ViewSrc.includes('不负责现场拍图'));
  ck('D90 视图不再出现旧字段 capture_dir / rot_axis / rot_angle',
     !d90ViewSrc.includes('capture_dir') && !d90ViewSrc.includes('rot_axis')
     && !d90ViewSrc.includes('rot_angle'));
  const dtsSrc = fs.readFileSync(
    path.join(ROOT, 'electron/src/daemon_types.d.ts'), 'utf8');
  const dtsBlock = /interface CalibDevice90StartParams \{([\s\S]*?)\}/.exec(dtsSrc);
  const dtsBody = dtsBlock ? dtsBlock[1] : '';
  ck('daemon_types CalibDevice90StartParams 用 root 且不含 Z_A/Z_B，并含 daemon 字段',
     /\broot\s*:\s*string/.test(dtsBody) && /\baxis\s*\?/.test(dtsBody)
     && /\bangle_deg\s*\?/.test(dtsBody) && /\bboard_cols\s*\?/.test(dtsBody)
     && /\bboard_rows\s*\?/.test(dtsBody) && /\bout\s*\?/.test(dtsBody)
     && !/\bz_a_mm\b/.test(dtsBody) && !/\bz_b_mm\b/.test(dtsBody)
     && !/capture_dir/.test(dtsBody) && !/rot_axis/.test(dtsBody)
     && !/rot_angle/.test(dtsBody),
     (dtsBody.match(/\w+\s*[?:]/g) || []).join(','));

  // ---------------- 场景 11：双目「实时三维」要说真话（§6.8 第 2 卡） ----------------
  // 实时三维开的是**本机独立的 OpenCV 原生窗口**，不是本页 preview_host 预览。
  // 旧实现点完只回一句"任务已启动"，用户以为按钮没作用；预览进程也没被停，
  // 会和实时任务抢相机。这里加载**真实的** stereo_view.js，走真实点击路径。
  {
    const stereoSrc = fs.readFileSync(
      path.join(ROOT, 'electron/src/views/stereo_view.js'), 'utf8');
    const stereoStage = makeEl('div');
    stereoStage.dataset = { stage: 'stereo' };
    const stereoHandlers = {};
    stereoStage.addEventListener = (type, fn) => { stereoHandlers[type] = fn; };
    stereoStage.querySelectorAll = () => [];
    const prevQuerySelector = document.querySelector;
    document.querySelector = (sel) => (
      sel === '.stage[data-stage="stereo"]' ? stereoStage : prevQuerySelector(sel));

    const realDaemonCall = window.shell.daemonCall;
    const realPreviewStopAll = window.shell.previewStopAll;
    const realOpenPath = window.shell.openPath;
    const calls = [];
    let stopAll = 0;
    window.shell.daemonCall = async (method, params) => {
      calls.push({ method, params });
      if (method === 'stereo.sessions.list') return { ok: true, data: { items: [] } };
      if (method === 'system.state') return { ok: true, data: {} };
      if (method === 'prefs.set') return { ok: true, data: {} };
      if (method === 'stereo.realtime.start') {
        return { ok: true, data: { key: 'daemon-rt-1', pid: 7,
          log_path: 'logs/tasks/daemon-rt-1.log', released_previews: 2 } };
      }
      if (method === 'task.list') {
        return { ok: true, data: { items: [{ key: 'daemon-rt-1', state: 'running', exit_code: null }] } };
      }
      return { ok: true, data: {} };
    };
    window.shell.previewStopAll = async () => { stopAll += 1; return { ok: true }; };
    window.shell.openPath = async (target) => { calls.push({ method: 'openPath', params: target }); return { ok: true }; };

    try { new Function(stereoSrc)(); } catch (error) {
      ck('加载 stereo_view.js 失败', false, `${error.constructor.name}: ${error.message}`);
    }
    window.Views.stereo.init({});
    // 走真实点击路径。宽度/高度/帧率留空 = UI 没有值，必须不传。
    stereoHandlers.click({ target: { closest: (sel) => (
      sel === '[data-stereo-action]' ? { dataset: { stereoAction: 'realtime' } } : null) } });
    await flushTasks(); await flushTasks(); await flushTasks(); await flushTasks();

    const rt = calls.find((item) => item.method === 'stereo.realtime.start');
    ck('实时三维点下去真的调 stereo.realtime.start', !!rt,
      rt ? JSON.stringify(rt.params) : 'no call');
    ck('启动前先关闭 Electron 预览进程（避免与实时任务抢相机）', stopAll >= 1, `stopAll=${stopAll}`);
    ck('空着的 width/height/fps 不传 0（Number("")===0 会被后端当成非法值）',
      !!rt && !('width' in rt.params) && !('height' in rt.params) && !('fps' in rt.params),
      rt ? JSON.stringify(rt.params) : '');
    ck('不虚构 UI 没有的 preset/detect_width/display_width',
      !!rt && !('preset' in rt.params) && !('detect_width' in rt.params)
      && !('display_width' in rt.params));
    ck('普通模式只传 method=color', !!rt && rt.params.method === 'color');

    const html = stereoStage.innerHTML;
    ck('界面说明这是本机独立的 OpenCV 原生窗口（不是本页预览）',
      html.includes('OpenCV 原生窗口'), '');
    ck('界面显示真实 task key', html.includes('daemon-rt-1'), '');
    ck('界面显示真实日志路径', html.includes('logs/tasks/daemon-rt-1.log'), '');
    ck('界面显示真实任务状态（task.list → 运行中）', html.includes('运行中'), '');

    // ---- 11.1 「实时三维」的落盘文案必须说真话（默认 --save-session，但不保证每次落盘）----
    ck('按钮不再写「不落盘」（默认会存会话，≥30 点才落，点数不够不留）',
      !html.includes('不落盘') && html.includes('实时三维（原生窗口）'), '');
    ck('说明写明落盘条件（≥30 点存会话、按 b 录原始+检测画面、不保证每次落盘）',
      html.includes('三维点足够（≥30）会存成会话') && html.includes('按 b 还会录原始+检测画面')
      && html.includes('不保证每次运行都落盘'), '');

    // ---- 11.2 stopPreviewsForRealtime 必须检查返回值，不可虚报"已关闭" ----
    const realtimeStartCount = () =>
      calls.filter((item) => item.method === 'stereo.realtime.start').length;
    const triggerRealtime = async () => {
      stereoHandlers.click({ target: { closest: (sel) => (
        sel === '[data-stereo-action]' ? { dataset: { stereoAction: 'realtime' } } : null) } });
      await flushTasks(); await flushTasks(); await flushTasks(); await flushTasks();
    };
    ck('预览停止成功时如实说已关闭（且不误报占用告警）',
      stopAll >= 1
      && stereoStage.innerHTML.includes('实时三维已启动')
      && !stereoStage.innerHTML.includes('badge-warn'), '');

    // {ok:false, error}：必须报出原因与"相机可能被占用"，且不出现"已关闭"的假话。
    const countBeforeFail = realtimeStartCount();
    window.shell.previewStopAll = async () => ({ ok: false, error: '主进程未响应' });
    await triggerRealtime();
    ck('预览停止返回 {ok:false} 时显示失败原因，不虚报已关闭',
      stereoStage.innerHTML.includes('主进程未响应')
      && stereoStage.innerHTML.includes('相机可能仍被占用')
      && stereoStage.innerHTML.includes('badge-warn'), '');
    ck('预览停止失败仍按项目行为继续启动实时任务（并明确说明已启动）',
      realtimeStartCount() === countBeforeFail + 1
      && stereoStage.innerHTML.includes('实时三维已启动'), `starts=${realtimeStartCount()}`);

    // 接口缺失：必须说清没有接口，同样不虚报成功、仍按项目行为继续。
    const countBeforeMissing = realtimeStartCount();
    window.shell.previewStopAll = undefined;
    await triggerRealtime();
    ck('缺少 previewStopAll 接口时明确说明（不静默、不虚报已关闭）',
      stereoStage.innerHTML.includes('没有可用的预览停止接口')
      && stereoStage.innerHTML.includes('相机可能仍被占用')
      && stereoStage.innerHTML.includes('badge-warn'), '');
    ck('缺少接口仍按项目行为继续启动实时任务（并说明相机可能被占用）',
      realtimeStartCount() === countBeforeMissing + 1
      && stereoStage.innerHTML.includes('实时三维已启动')
      && stereoStage.innerHTML.includes('相机可能仍被占用'), `starts=${realtimeStartCount()}`);
    window.shell.previewStopAll = async () => { stopAll += 1; return { ok: true }; };

    stereoHandlers.click({ target: { closest: (sel) => (
      sel === '[data-stereo-realtime-log]' ? {} : null) } });
    await flushTasks();
    ck('「打开日志」按钮真的走 shell.openPath（用户能找到日志）',
      calls.some((item) => item.method === 'openPath'
        && item.params === 'logs/tasks/daemon-rt-1.log'));

    document.querySelector = prevQuerySelector;
    window.shell.daemonCall = realDaemonCall;
    window.shell.previewStopAll = realPreviewStopAll;
    window.shell.openPath = realOpenPath;
  }

  console.log(`\n共 ${results.length} 项，不达标 ${results.filter(r => !r[1]).length} 项`);
  console.log(`判定结果：${okAll ? '全部通过' : '有不达标项'}`);
  process.exit(okAll ? 0 : 1);
})().catch((error) => {
  console.log(`  [不达标] 查询刷新判据抛异常：${error.constructor.name}: ${error.message}`);
  console.log('\n判定结果：有不达标项');
  process.exit(1);
});