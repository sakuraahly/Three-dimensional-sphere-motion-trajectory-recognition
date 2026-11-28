'use strict';

// Electron 实验原型渲染层：路由 / 双语 / 模式 / 侧栏 / 真数据桥 / 真点击烟雾测试。
// 数据全部来自 apps/tools/query_app_state.py 的只读查询；不启动相机或任务。

const DICT = {
  'zh-CN': {
    sideSubtitle: '三维轨迹识别工作台', filterNav: '筛选导航…',
    groupWorkspace: '工作空间', groupPipeline: '采集与重建', groupSystem: '系统',
    liveData: '真实数据 · 只读', navOverview: '总览', navRealtime: '实时检测',
    navCapture: '录制会话', navCalibration: '双目标定', navViewer3d: '3D 轨迹',
    navData: '数据管理', navSettings: '设置', crumbRoot: '工作台',
    searchGlobal: '搜索功能…', switchMode: '切换用户 / 开发者模式', switchModeNow: '切换模式',
    themeToggle: '切换深浅主题', collapseSidebar: '收起侧边栏', expandSidebar: '展开侧边栏',
    minimize: '最小化', maximize: '最大化 / 还原', close: '关闭',
    eyebrowOverview: 'SYSTEM OVERVIEW', overviewTitle: '工作台总览',
    overviewSubtitle: '从采集到三维轨迹重建，一切就绪。', refresh: '刷新',
    btnStartRealtime: '开始实时检测', statReady: 'READY', statRecent: 'RECENT',
    statCameraLink: '相机链路', statSession: '会话总数', statCalib: '标定状态',
    statCameraFoot: '左 / 右 · 身份绑定', runtime: '运行环境',
    quickStart: '快速开始', quickStartSub: '常用流程一键直达',
    quickRealtimeTitle: '实时检测', quickRealtimeDesc: '单目看见球，实时给坐标',
    quickCaptureTitle: '双目录制', quickCaptureDesc: '左右同步，写好会话档案',
    quickCalibTitle: '双目标定', quickCalibDesc: '按装置档案分别标定',
    quick3dTitle: '3D 轨迹', quick3dDesc: '重建、平滑并回放轨迹',
    systemHealth: '系统健康', systemHealthSub: '来自本机的真实状态',
    healthCapture: '相机绑定', healthStereo: '双目标定', healthStorage: '会话数据',
    healthDetect: '检测延迟', readOnlyNote: '只读查询：不启动相机、不跑任务',
    taskQueue: '任务队列', taskQueueSub: '来自 logs/tasks 的真实记录',
    taskName: '任务', taskState: '状态', taskProgress: '用时', taskTime: '来源',
    recentSessions: '最近会话', recentSessionsSub: '按时间倒序',
    eyebrowPipeline: 'CAPTURE PIPELINE', eyebrowSystem: 'SYSTEM',
    pageRealtimeSub: '单目检测与双目定位的实时视图',
    pageCaptureSub: '左右同步录制与会话目录',
    pageCalibSub: '按装置档案管理与复检标定',
    page3dSub: '三维重建与轨迹回放（可视化占位）',
    pageDataSub: '会话分组与导出', pageSettingsSub: '语言、模式与界面偏好',
    settingLanguage: '界面语言', settingLanguageSub: '顶栏可随时切换；原型不写回配置。',
    settingMode: '运行模式', settingModeSub: '点顶栏徽标切换用户 / 开发者模式。',
    statusReady: '就绪', statusPrototype: 'Electron 原型',
    connecting: '连接中…', connected: 'Python 已连接', notConnected: 'Python 未连接',
    toastDemoPrefix: 'DEMO', toastDemoBody: '这个按钮只验证界面交互，真机流程请用 Python 主界面。',
    toastLang: '语言已切换', toastModeDev: '开发者模式（仅内存，未写配置）',
    toastModeUser: '用户模式（仅内存，未写配置）', toastLogs: '打开日志目录',
    toastNoShell: '当前不是 Electron 宿主，桥不可用', toastRefreshed: '已从 Python 读取真实数据',
    toastBridgeFail: 'Python 桥未连接，显示上次缓存',
    stageStatus: '运行状态', stagePreview: '预览区', stageParams: '参数区',
    stageSessions: '会话浏览器', stageControl: '录制控制', stageRig: '装置档案',
    stageChecklist: '标定流程', stageTrajectory: '轨迹可视化', stageSelect: '选择会话',
    stageGroups: '分组统计', stageDetails: '会话详情', stageRuntime: '运行环境',
    stagePrefs: '界面偏好', notStarted: '未启动', noHardware: '原型不启动硬件；真机流程请走 Python 主界面。',
    bound: '已绑定', unbound: '未绑定', present: '已就绪', missing: '缺失',
    sessionsFound: '段会话', frames: '帧', created: '创建时间',
    group: '分组', schema: '类型', stateDone: '完成', stateFailed: '失败',
    stateRunning: '运行中', stateUnknown: '状态未知', fromRegistry: '来自任务注册表',
    sessionTrend: '会话帧数分布', noSessions: '未找到会话目录',
    visualPlaceholder: '可视化占位 · 不是真实重建结果',
    bridge: '查询桥', checkFailed: '检查失败', findings: '项发现',
    readOnly: '只读', retry: '重试', noDetail: '点上方会话查看元数据',
    stereo: '双目', mono: '单目',
  },
  'en-US': {
    sideSubtitle: '3D trajectory workspace', filterNav: 'Filter navigation…',
    groupWorkspace: 'WORKSPACE', groupPipeline: 'CAPTURE & RECONSTRUCTION', groupSystem: 'SYSTEM',
    liveData: 'REAL DATA · READ ONLY', navOverview: 'Overview', navRealtime: 'Real-time detection',
    navCapture: 'Recording sessions', navCalibration: 'Stereo calibration', navViewer3d: '3D trajectory',
    navData: 'Data manager', navSettings: 'Settings', crumbRoot: 'Workspace',
    searchGlobal: 'Search actions…', switchMode: 'Switch user / developer mode', switchModeNow: 'Switch mode',
    themeToggle: 'Toggle light / dark theme', collapseSidebar: 'Collapse sidebar', expandSidebar: 'Expand sidebar',
    minimize: 'Minimize', maximize: 'Maximize / restore', close: 'Close',
    eyebrowOverview: 'SYSTEM OVERVIEW', overviewTitle: 'Workspace overview',
    overviewSubtitle: 'Everything ready, from capture to 3D trajectory reconstruction.', refresh: 'Refresh',
    btnStartRealtime: 'Start real-time detection', statReady: 'READY', statRecent: 'RECENT',
    statCameraLink: 'Camera link', statSession: 'Sessions', statCalib: 'Calibration',
    statCameraFoot: 'left / right · identity binding', runtime: 'Runtime',
    quickStart: 'Quick start', quickStartSub: 'One click to the usual workflows',
    quickRealtimeTitle: 'Real-time detection', quickRealtimeDesc: 'See the ball and read coordinates live',
    quickCaptureTitle: 'Stereo recording', quickCaptureDesc: 'Synced left / right with a session record',
    quickCalibTitle: 'Stereo calibration', quickCalibDesc: 'Separate calibration per rig profile',
    quick3dTitle: '3D trajectory', quick3dDesc: 'Reconstruct, smooth and replay motion',
    systemHealth: 'System health', systemHealthSub: 'Live status read from this machine',
    healthCapture: 'Camera binding', healthStereo: 'Stereo calibration', healthStorage: 'Session data',
    healthDetect: 'Detection latency', readOnlyNote: 'Read-only query; no camera or task is started',
    taskQueue: 'Task queue', taskQueueSub: 'Real records from logs/tasks',
    taskName: 'Task', taskState: 'State', taskProgress: 'Elapsed', taskTime: 'Source',
    recentSessions: 'Recent sessions', recentSessionsSub: 'Newest first',
    eyebrowPipeline: 'CAPTURE PIPELINE', eyebrowSystem: 'SYSTEM',
    pageRealtimeSub: 'Live monocular detection and stereo positioning',
    pageCaptureSub: 'Synchronized recording and session folders',
    pageCalibSub: 'Manage and verify calibration per rig profile',
    page3dSub: '3D reconstruction and trajectory replay (visual placeholder)',
    pageDataSub: 'Session groups and exports', pageSettingsSub: 'Language, mode and shell preferences',
    settingLanguage: 'Interface language', settingLanguageSub: 'Switch any time from the top bar; prototype does not write config.',
    settingMode: 'Run mode', settingModeSub: 'Click the top-bar chip to switch user / developer mode.',
    statusReady: 'Ready', statusPrototype: 'Electron prototype',
    connecting: 'Connecting…', connected: 'Python connected', notConnected: 'Python not connected',
    toastDemoPrefix: 'DEMO', toastDemoBody: 'UI-only action; real workflows stay in the Python GUI.',
    toastLang: 'Language switched', toastModeDev: 'Developer mode (in memory, config untouched)',
    toastModeUser: 'User mode (in memory, config untouched)', toastLogs: 'Open log directory',
    toastNoShell: 'Not running in Electron; shell bridge unavailable', toastRefreshed: 'Live data reloaded from Python',
    toastBridgeFail: 'Python bridge unavailable; showing cached data',
    stageStatus: 'Runtime status', stagePreview: 'Preview', stageParams: 'Parameters',
    stageSessions: 'Session browser', stageControl: 'Recording control', stageRig: 'Rig profiles',
    stageChecklist: 'Calibration workflow', stageTrajectory: 'Trajectory preview', stageSelect: 'Select session',
    stageGroups: 'Groups', stageDetails: 'Session details', stageRuntime: 'Runtime',
    stagePrefs: 'Preferences', notStarted: 'NOT STARTED', noHardware: 'Prototype does not start hardware; use the Python GUI for real runs.',
    bound: 'BOUND', unbound: 'UNBOUND', present: 'READY', missing: 'MISSING',
    sessionsFound: 'sessions', frames: 'frames', created: 'Created',
    group: 'Group', schema: 'Schema', stateDone: 'Done', stateFailed: 'Failed',
    stateRunning: 'Running', stateUnknown: 'Unknown', fromRegistry: 'From task registry',
    sessionTrend: 'Frame count by session', noSessions: 'No session directories found',
    visualPlaceholder: 'VISUAL PLACEHOLDER · not a real reconstruction',
    bridge: 'Bridge', checkFailed: 'check failed', findings: 'finding(s)',
    readOnly: 'READ ONLY', retry: 'Retry', noDetail: 'Select a session above to see metadata',
    stereo: 'stereo', mono: 'mono',
  },
};

const NAV_KEYS = {
  overview: 'navOverview', realtime: 'navRealtime', capture: 'navCapture',
  calibration: 'navCalibration', viewer3d: 'navViewer3d', data: 'navData',
  settings: 'navSettings',
};

const state = {
  lang: 'en-US', mode: 'user', nav: 'overview', info: null,
  data: { sessions: null, status: null, tasks: null, diagnostics: null },
  connected: false, loading: false,
};
const $ = (selector) => document.querySelector(selector);
const $$ = (selector) => Array.from(document.querySelectorAll(selector));
const t = (key) => (DICT[state.lang] && DICT[state.lang][key]) || DICT['en-US'][key] || key;
const esc = (value) => String(value ?? '').replace(/[&<>"']/g,
  (ch) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[ch]));

function applyI18n() {
  document.documentElement.lang = state.lang;
  $$('[data-i18n]').forEach((el) => { el.textContent = t(el.dataset.i18n); });
  $$('[data-i18n-placeholder]').forEach((el) => {
    el.placeholder = t(el.dataset.i18nPlaceholder);
  });
  $$('[data-i18n-title]').forEach((el) => { el.title = t(el.dataset.i18nTitle); });
}

let toastTimer = null;
function toast(message) {
  const el = $('#toast');
  el.textContent = message;
  el.classList.add('show');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.classList.remove('show'), 2600);
}

function navigate(page) {
  if (!NAV_KEYS[page] || !$(`.page[data-page="${page}"]`)) return;
  state.nav = page;
  $$('.page').forEach((p) => p.classList.toggle('active', p.dataset.page === page));
  $$('[data-nav]').forEach((b) => b.classList.toggle('active', b.dataset.nav === page));
  $('#crumb-current').dataset.i18n = NAV_KEYS[page];
  applyI18n();
  $('#content').scrollTop = 0;
}

function setLang(lang, quiet = false) {
  if (!DICT[lang]) return;
  state.lang = lang;
  $$('#lang-switch button, #settings-lang button').forEach((b) => {
    b.classList.toggle('active', b.dataset.lang === lang);
  });
  applyI18n();
  renderStages();
  if (!quiet) toast(`${t('toastLang')} · ${lang}`);
}

function setMode(mode, quiet = false) {
  state.mode = mode === 'developer' ? 'developer' : 'user';
  const developer = state.mode === 'developer';
  $('#mode-chip').classList.toggle('developer', developer);
  $('#mode-label').textContent = developer ? 'DEV' : 'USER';
  $('#dev-panel').hidden = !developer;
  $('#dev-mode').textContent = state.mode;
  $('#status-center').textContent = developer
    ? 'DEVELOPER · read-only bridge' : 'LIVE · read-only bridge';
  if (!quiet) toast(developer ? t('toastModeDev') : t('toastModeUser'));
}

function setTheme(theme) {
  $('#app').dataset.theme = theme;
  const icon = theme === 'dark' ? '#i-sun' : '#i-moon';
  $('#rail-theme use').setAttribute('href', icon);
  $('#top-theme use').setAttribute('href', icon);
}

function setConnection(ok, message = '') {
  state.connected = ok;
  $('#conn-dot').classList.toggle('off', !ok);
  $('#conn-dot').classList.toggle('busy', state.loading);
  $('#conn-text').textContent = message || t(ok ? 'connected' : 'notConnected');
}

// ---------- 真数据桥 ----------
async function query(command) {
  if (!window.shell || !window.shell.query) {
    return { ok: false, error: t('toastNoShell') };
  }
  try {
    const result = await window.shell.query(command);
    return result && typeof result === 'object'
      ? result : { ok: false, error: 'empty bridge response' };
  } catch (error) {
    return { ok: false, error: String(error && error.message || error) };
  }
}

async function loadDiagnostics() {
  // 自检最慢（本机实测 check_standards 内部 git 调用 ~84s），后台跑，不挡首屏。
  $('#dev-guard').textContent = 'checking…';
  $('#dev-standards').textContent = 'checking…';
  const result = await query('diagnostics');
  state.data.diagnostics = result.ok ? result.data : null;
  renderOverview();
}

async function loadAll(quiet = false, withDiagnostics = true) {
  state.loading = true;
  setConnection(false, t('connecting'));
  const names = withDiagnostics
    ? ['sessions', 'status', 'tasks', 'diagnostics']
    : ['sessions', 'status', 'tasks'];
  // 桥卡住时也要让界面活着：8 秒后按"未连接"渲染，不无限等 IPC。
  const guard = new Promise((resolve) => setTimeout(
    () => resolve(names.map(() => ({ status: 'rejected', reason: 'bridge timeout' }))), 8000));
  const replies = await Promise.race([
    Promise.allSettled(names.map(query)), guard,
  ]);
  let okCount = 0;
  replies.forEach((reply, index) => {
    const value = reply.status === 'fulfilled' ? reply.value : null;
    if (value && value.ok) {
      state.data[names[index]] = value.data;
      okCount += 1;
    } else {
      state.data[names[index]] = null;
    }
  });
  state.loading = false;
  setConnection(okCount > 0,
    okCount === names.length ? t('connected')
      : okCount > 0 ? `${t('connected')} · ${okCount}/${names.length}`
        : t('notConnected'));
  renderAll();
  if (!quiet) toast(okCount > 0 ? t('toastRefreshed') : t('toastBridgeFail'));
}

// ---------- 渲染 ----------
function sparkline(items) {
  const values = items.slice(0, 14).map((s) => Number(s.frames) || 0).reverse();
  if (!values.length) return `<div class="empty-line">${esc(t('noSessions'))}</div>`;
  const max = Math.max(...values, 1);
  const pts = values.map((v, i) =>
    `${(i / Math.max(values.length - 1, 1)) * 420},${58 - (v / max) * 48}`).join(' ');
  return `<svg class="sparkline" viewBox="0 0 420 64" preserveAspectRatio="none">
    <polyline points="${pts}" fill="none" stroke="var(--accent)" stroke-width="2"/>
    ${values.map((v, i) => `<circle cx="${(i / Math.max(values.length - 1, 1)) * 420}" cy="${58 - (v / max) * 48}" r="2.5" fill="var(--accent-2)"/>`).join('')}
  </svg><div class="spark-caption">${esc(t('sessionTrend'))} · max ${max} ${esc(t('frames'))}</div>`;
}

function renderOverview() {
  const sessions = state.data.sessions;
  const status = state.data.status;
  const tasks = state.data.tasks;
  const diag = state.data.diagnostics;
  const sessionItems = sessions && Array.isArray(sessions.items) ? sessions.items : [];
  const taskItems = tasks && Array.isArray(tasks.items) ? tasks.items : [];

  $('#sessions-value').textContent = sessions ? String(sessions.total) : '—';
  $('#sessions-foot').textContent = sessions
    ? `${t('sessionsFound')} · ${t('liveData')}` : t('notConnected');

  const bound = status && status.camera_bound;
  $('#camera-value').textContent = status ? `${status.camera_roles.length} / 2` : '—';
  $('#camera-trend').textContent = status ? t(bound ? 'bound' : 'unbound') : '—';
  $('#camera-trend').classList.toggle('good', !!bound);
  $('#camera-foot').textContent = status
    ? (status.camera_roles.length ? status.camera_roles.join(' · ') : t('unbound'))
    : t('notConnected');

  const stereo = status && status.calibration && status.calibration.stereo;
  const calibOk = !!(stereo && stereo.present);
  $('#calib-value').textContent = status ? (calibOk ? 'VALID' : 'MISSING') : '—';
  $('#calib-trend').textContent = status ? t(calibOk ? 'present' : 'missing') : '—';
  $('#calib-trend').classList.toggle('good', calibOk);
  $('#calib-foot').textContent = status
    ? `${t('stereo')} · ${t('mono')}: ${status.calibration.mono.present ? t('present') : t('missing')}`
    : t('notConnected');

  $('#python-value').textContent = status ? status.python : '—';
  $('#python-foot').textContent = status
    ? `${status.versions.cv2} · ${status.versions.numpy}` : t('notConnected');

  const setBar = (bar, label, pct) => {
    const el = $(bar); if (el) el.style.width = `${Math.max(0, Math.min(100, pct))}%`;
    const text = $(label); if (text) text.textContent = `${pct}%`;
  };
  setBar('#bar-camera', '#health-camera', bound ? 100 : 0);
  setBar('#bar-calib', '#health-calib', calibOk ? 100 : 0);
  setBar('#bar-sessions', '#health-sessions', sessions ? Math.min(100, sessions.total * 4) : 0);

  const rows = $('#task-rows');
  rows.innerHTML = `<div class="task-row head"><span>${esc(t('taskName'))}</span><span>${esc(t('taskState'))}</span><span>${esc(t('taskProgress'))}</span><span>${esc(t('taskTime'))}</span></div>`;
  $('#task-count').textContent = tasks ? String(tasks.total) : '0';
  if (!taskItems.length) rows.insertAdjacentHTML('beforeend', `<div class="empty-line">0 · ${esc(t('fromRegistry'))}</div>`);
  taskItems.slice(0, 4).forEach((item) => {
    const stateKey = { done: 'stateDone', failed: 'stateFailed', running: 'stateRunning', unknown: 'stateUnknown' }[item.state] || 'stateUnknown';
    rows.insertAdjacentHTML('beforeend',
      `<div class="task-row"><span><i class="dot ${esc(item.state)}"></i>${esc(item.title)}</span>` +
      `<span class="pill ${esc(item.state)}">${esc(t(stateKey))}</span>` +
      `<span class="mono">${item.elapsed_s == null ? '—' : `${item.elapsed_s}s`}</span>` +
      `<span class="mono">${esc(item.owner || '—')}</span></div>`);
  });

  const list = $('#session-items');
  list.innerHTML = '';
  if (!sessionItems.length) list.innerHTML = `<div class="empty-line">${esc(t('noSessions'))}</div>`;
  sessionItems.slice(0, 3).forEach((item) => {
    list.insertAdjacentHTML('beforeend',
      `<div class="session-item"><span class="session-icon"><svg><use href="#i-folder"/></svg></span>` +
      `<div><strong class="mono">${esc(item.id)}</strong><small>${esc(item.group)} · ${item.frames} ${esc(t('frames'))}</small></div>` +
      `<span class="session-state">${esc(item.created || '—')}</span></div>`);
  });

  if (diag) {
    $('#dev-guard').textContent = diag.i18n
      ? (diag.i18n.ok ? `0 ${t('findings')}` : `${diag.i18n.findings || '?'} ${t('findings')}`) : '—';
    $('#dev-standards').textContent = diag.standards
      ? (diag.standards.ok ? 'PASS' : 'FAIL') : '—';
    $('#dev-bridge').textContent = state.connected ? 'OK' : t('checkFailed');
    $('#dev-guard').className = diag.i18n && diag.i18n.ok ? 'ok' : '';
    $('#dev-standards').className = diag.standards && diag.standards.ok ? 'ok' : '';
  }
}

function statusRows() {
  const s = state.data.status;
  if (!s) return `<div class="empty-line">${esc(t('notConnected'))}</div>`;
  const rows = [
    [t('runtime'), `${s.python} · ${s.platform}`],
    ['cv2 / numpy', `${s.versions.cv2} / ${s.versions.numpy}`],
    [t('healthCapture'), s.camera_roles.length ? s.camera_roles.join(', ') : t('unbound')],
    [t('healthStereo'), s.calibration.stereo.present ? t('present') : t('missing')],
  ];
  return rows.map(([k, v]) => `<div class="kv-row"><span>${esc(k)}</span><b class="mono">${esc(v)}</b></div>`).join('');
}

function sessionTable(filter = '') {
  const data = state.data.sessions;
  const items = data && Array.isArray(data.items) ? data.items : [];
  const q = filter.trim().toLowerCase();
  const hits = q ? items.filter((s) =>
    `${s.id} ${s.group} ${s.schema}`.toLowerCase().includes(q)) : items;
  if (!hits.length) return `<div class="empty-line">${esc(t('noSessions'))}</div>`;
  return `<div class="data-table"><div class="data-row head"><span>ID</span><span>${esc(t('group'))}</span><span>${esc(t('frames'))}</span><span>${esc(t('created'))}</span></div>` +
    hits.slice(0, 40).map((s) =>
      `<div class="data-row"><span class="mono">${esc(s.id)}</span><span>${esc(s.group)}</span><span>${s.frames || '—'}</span><span>${esc(s.created || '—')}</span></div>`).join('') +
    `</div>`;
}

function groupCards() {
  const data = state.data.sessions;
  const items = data && Array.isArray(data.items) ? data.items : [];
  const groups = new Map();
  items.forEach((s) => groups.set(s.group, (groups.get(s.group) || 0) + 1));
  if (!groups.size) return `<div class="empty-line">${esc(t('noSessions'))}</div>`;
  return `<div class="quick-grid">` + Array.from(groups.entries()).map(([name, count]) =>
    `<div class="quick-card static"><span class="quick-icon blue"><svg><use href="#i-folder"/></svg></span><strong>${esc(name)}</strong><span>${count} ${esc(t('sessionsFound'))}</span></div>`).join('') + `</div>`;
}

function trajectorySvg() {
  return `<svg class="trajectory" viewBox="0 0 620 320">
    <path d="M110 250 L110 55 M110 250 L540 250 M110 250 L270 150" stroke="var(--border)" stroke-width="2" fill="none"/>
    <text x="98" y="44" fill="var(--muted)" font-size="12">Z</text>
    <text x="548" y="254" fill="var(--muted)" font-size="12">X</text>
    <text x="278" y="142" fill="var(--muted)" font-size="12">Y</text>
    <path d="M145 238 C210 200 240 120 300 145 S430 205 510 95" stroke="var(--accent)" stroke-width="2.5" fill="none"/>
    <circle cx="145" cy="238" r="4" fill="var(--good)"/><circle cx="510" cy="95" r="4" fill="var(--warn)"/>
  </svg><div class="vis-note">${esc(t('visualPlaceholder'))}</div>`;
}

function renderStages() {
  $$('.stage').forEach((stage) => {
    const name = stage.dataset.stage;
    let html = '';
    if (name === 'realtime') {
      html = `<div class="panel"><div class="panel-head"><div><h2>${esc(t('stageStatus'))}</h2><p>${esc(t('readOnlyNote'))}</p></div></div><div class="kv-list">${statusRows()}</div></div>
        <div class="panel"><div class="panel-head"><div><h2>${esc(t('stagePreview'))}</h2><p>${esc(t('noHardware'))}</p></div><span class="panel-tag">${esc(t('notStarted'))}</span></div>
          <div class="preview-grid"><div><svg><use href="#i-camera"/></svg><span>LEFT</span></div><div><svg><use href="#i-camera"/></svg><span>RIGHT</span></div><div><svg><use href="#i-record"/></svg><span>MONO</span></div></div></div>`;
    } else if (name === 'capture' || name === 'data') {
      html = `<div class="panel"><div class="panel-head"><div><h2>${esc(t('stageSessions'))}</h2><p>${esc(t('recentSessionsSub'))}</p></div><span class="panel-tag">${state.data.sessions ? state.data.sessions.total : 0}</span></div>
        <label class="side-search stage-search"><svg><use href="#i-search"/></svg><input id="stage-filter-${name}" type="search" placeholder="${esc(t('filterNav'))}"></label>${sessionTable()}</div>
        <div class="panel"><div class="panel-head"><div><h2>${esc(t('stageControl'))}</h2><p>${esc(t('readOnlyNote'))}</p></div></div>${groupCards()}</div>`;
    } else if (name === 'calibration') {
      html = `<div class="panel"><div class="panel-head"><div><h2>${esc(t('stageRig'))}</h2><p>${esc(t('readOnlyNote'))}</p></div></div><div class="kv-list">${statusRows()}</div></div>
        <div class="panel"><div class="panel-head"><div><h2>${esc(t('stageChecklist'))}</h2><p>${esc(t('noHardware'))}</p></div></div>
          <ol class="checklist"><li>${esc(t('quickCaptureTitle'))}</li><li>${esc(t('healthStereo'))}</li><li>${esc(t('navViewer3d'))}</li></ol></div>`;
    } else if (name === 'viewer3d') {
      html = `<div class="panel"><div class="panel-head"><div><h2>${esc(t('stageTrajectory'))}</h2><p>${esc(t('visualPlaceholder'))}</p></div><span class="vis-badge">3D</span></div>${trajectorySvg()}</div>
        <div class="panel"><div class="panel-head"><div><h2>${esc(t('stageSelect'))}</h2><p>${esc(t('recentSessionsSub'))}</p></div></div>${sessionTable()}</div>`;
    } else if (name === 'settings') {
      html = `<div class="panel"><div class="panel-head"><div><h2>${esc(t('stageRuntime'))}</h2><p>${esc(t('bridge'))}: ${esc(state.connected ? t('connected') : t('notConnected'))}</p></div></div><div class="kv-list">${statusRows()}</div></div>
        <div class="panel"><div class="panel-head"><div><h2>${esc(t('stagePrefs'))}</h2><p>${esc(t('settingLanguageSub'))}</p></div></div>
          <div class="segmented large" id="settings-lang"><button data-lang="zh-CN" class="${state.lang === 'zh-CN' ? 'active' : ''}">中文</button><button data-lang="en-US" class="${state.lang === 'en-US' ? 'active' : ''}">English</button></div>
          <button class="btn" id="settings-mode" style="margin-top:14px">${esc(t('switchModeNow'))}</button>
          <div class="chart-box"><h3>${esc(t('sessionTrend'))}</h3>${sparkline((state.data.sessions && state.data.sessions.items) || [])}</div></div>`;
    }
    stage.innerHTML = html;
  });

  $$('.stage-search input').forEach((input) => {
    input.addEventListener('input', () => {
      const panel = input.closest('.panel');
      const old = panel.querySelector('.data-table, .empty-line');
      const replacement = document.createElement('div');
      replacement.innerHTML = sessionTable(input.value);
      if (old && old.firstElementChild) old.replaceWith(replacement.firstElementChild);
    });
  });
  const lang = $('#settings-lang');
  if (lang) {
    lang.addEventListener('click', (event) => {
      const button = event.target.closest('button[data-lang]');
      if (button) setLang(button.dataset.lang);
    });
  }
  const mode = $('#settings-mode');
  if (mode) {
    mode.addEventListener('click', () => {
      setMode(state.mode === 'developer' ? 'user' : 'developer');
    });
  }
}

function renderAll() {
  renderOverview();
  renderStages();
}

function bind() {
  $$('[data-nav]').forEach((button) => {
    button.addEventListener('click', () => navigate(button.dataset.nav));
  });
  $('#lang-switch').addEventListener('click', (event) => {
    const button = event.target.closest('button[data-lang]');
    if (button) setLang(button.dataset.lang);
  });
  $('#mode-chip').addEventListener('click', () => {
    setMode(state.mode === 'developer' ? 'user' : 'developer');
  });
  ['#top-theme', '#rail-theme'].forEach((selector) => {
    $(selector).addEventListener('click', () => {
      setTheme($('#app').dataset.theme === 'dark' ? 'light' : 'dark');
    });
  });
  $('#collapse-sidebar').addEventListener('click', () => {
    $('#app').classList.add('sidebar-collapsed');
  });
  $('#expand-sidebar').addEventListener('click', () => {
    $('#app').classList.remove('sidebar-collapsed');
  });
  $('#nav-filter').addEventListener('input', (event) => {
    const q = event.target.value.trim().toLowerCase();
    $$('.nav-item').forEach((item) => {
      const label = item.querySelector('[data-i18n]');
      const text = (label ? label.textContent : '').toLowerCase();
      item.hidden = !!q && !text.includes(q) && !item.dataset.nav.includes(q);
    });
  });
  $('#global-search').addEventListener('keydown', (event) => {
    if (event.key !== 'Enter') return;
    const q = event.target.value.trim().toLowerCase();
    const hit = $$('.nav-item').find((item) => {
      const label = item.querySelector('[data-i18n]');
      return label && label.textContent.toLowerCase().includes(q);
    });
    if (hit) { navigate(hit.dataset.nav); event.target.value = ''; }
  });
  document.addEventListener('keydown', (event) => {
    if (event.ctrlKey && event.key.toLowerCase() === 'k') {
      event.preventDefault();
      $('#global-search').focus();
    }
  });
  $$('[data-demo-action]').forEach((button) => {
    button.addEventListener('click', () => {
      toast(`${t('toastDemoPrefix')} · ${button.dataset.demoAction} · ${t('toastDemoBody')}`);
    });
  });
  $$('[data-refresh], #refresh-overview').forEach((button) => {
    button.addEventListener('click', () => { void loadAll(); });
  });
  $('#open-logs').addEventListener('click', async () => {
    if (!window.shell) { toast(t('toastNoShell')); return; }
    const result = await window.shell.openPath('logs');
    toast(`${t('toastLogs')}: ${result.ok ? 'OK' : result.error}`);
  });
  $('#win-min').addEventListener('click', () => window.shell && window.shell.minimize());
  $('#win-max').addEventListener('click', () => window.shell && window.shell.maximize());
  $('#win-close').addEventListener('click', () => window.shell && window.shell.close());
}

function startClock() {
  const paint = () => {
    $('#clock').textContent = new Date().toLocaleTimeString('en-GB', { hour12: false });
  };
  paint();
  setInterval(paint, 1000);
}

// 真点击 DOM 控件，断言用户看得见的结果；结果交给主进程截图并退出。
function runSmoke() {
  const results = [];
  const check = (name, condition) => results.push([name, !!condition]);
  const click = (selector) => {
    const element = $(selector);
    if (element) element.click();
    return !!element;
  };

  check('Python 桥返回真实会话',
        !!state.data.sessions && state.data.sessions.total > 0
        && $('#session-items').children.length > 0);
  check('真实状态卡显示 Python 版本',
        !!state.data.status && $('#python-value').textContent === state.data.status.python);
  check('DEV 面板显示自检进行中或结论',
        $('#dev-guard').textContent.trim() !== '—'
        && $('#dev-standards').textContent.trim() !== '—');

  click('.nav-item[data-nav="capture"]');
  check('侧栏导航切到录制会话',
        $('.page[data-page="capture"]').classList.contains('active')
        && $('#crumb-current').textContent === t('navCapture'));
  check('会话页渲染真实会话表',
        !!$('.page[data-page="capture"] .data-table')
        && $$('.page[data-page="capture"] .data-row').length > 1);

  click('#lang-switch button[data-lang="zh-CN"]');
  check('语言按钮切到中文',
        state.lang === 'zh-CN' && $('[data-i18n="quickStart"]').textContent === '快速开始');
  if (state.mode !== 'developer') click('#mode-chip');
  check('DEV 模式显示诊断面板',
        state.mode === 'developer' && $('#dev-panel').hidden === false);
  click('#collapse-sidebar');
  check('侧栏可折叠', $('#app').classList.contains('sidebar-collapsed'));
  click('#expand-sidebar');
  check('侧栏可展开', !$('#app').classList.contains('sidebar-collapsed'));
  click('.quick-card[data-demo-action="realtime"]');
  check('演示动作给出提示', $('#toast').classList.contains('show'));
  const themeBefore = $('#app').dataset.theme;
  click('#top-theme');
  check('顶栏切换主题生效', $('#app').dataset.theme !== themeBefore);
  click('#top-theme');
  click('.nav-item[data-nav="overview"]');
  check('可回到总览页', $('.page[data-page="overview"]').classList.contains('active'));
  $('#toast').classList.remove('show');

  window.__SMOKE__ = {
    done: true,
    ok: results.every((entry) => entry[1]),
    results,
    lang: state.lang,
    mode: state.mode,
    theme: $('#app').dataset.theme,
    sessions: state.data.sessions ? state.data.sessions.total : -1,
  };
}

async function init() {
  if (window.shell) {
    try {
      state.info = await window.shell.getInfo();
      setLang(state.info.language, true);
      setMode(state.info.mode, true);
      $('#version').textContent = `v${state.info.version}`;
    } catch {
      // 桥失败时保留安全默认，界面仍可用
    }
  }
  setTheme('dark');
  bind();
  applyI18n();
  navigate('overview');
  startClock();
  // 首屏只等三个快查询（<1s）；自检单独后台跑，完成才刷新 DEV 面板。
  await loadAll(true, false);
  void loadDiagnostics();
  if (new URLSearchParams(location.search).has('smoke')) {
    setTimeout(runSmoke, 150);           // 不等后台慢自检
  }
}

init();
