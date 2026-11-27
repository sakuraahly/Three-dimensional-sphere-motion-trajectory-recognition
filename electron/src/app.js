'use strict';

// Electron 实验原型渲染层：路由 / 双语 / 模式 / 侧栏 / 真点击烟雾测试。
// 所有演示数据都由 HTML 标注 DEMO；这里不启动任何 Python 后端。

const DICT = {
  'zh-CN': {
    sideSubtitle: '三维轨迹识别工作台',
    filterNav: '筛选导航…',
    groupWorkspace: '工作空间',
    groupPipeline: '采集与重建',
    groupSystem: '系统',
    demoData: '演示数据',
    navOverview: '总览',
    navRealtime: '实时检测',
    navCapture: '录制会话',
    navCalibration: '双目标定',
    navViewer3d: '3D 轨迹',
    navData: '数据管理',
    navSettings: '设置',
    crumbRoot: '工作台',
    searchGlobal: '搜索功能…',
    switchMode: '切换用户 / 开发者模式',
    switchModeNow: '切换模式',
    themeToggle: '切换深浅主题',
    collapseSidebar: '收起侧边栏',
    expandSidebar: '展开侧边栏',
    minimize: '最小化',
    maximize: '最大化 / 还原',
    close: '关闭',
    eyebrowOverview: 'SYSTEM OVERVIEW',
    overviewTitle: '工作台总览',
    overviewSubtitle: '从采集到三维轨迹重建，一切就绪。',
    btnStartRealtime: '开始实时检测',
    btnNewSession: '新建录制',
    statReady: 'READY',
    statStable: 'STABLE',
    statValid: 'VALID',
    statRecent: 'RECENT',
    statCameraLink: '相机链路',
    statFps: '采集帧率',
    statCalib: '标定状态',
    statSession: '最近会话',
    statCameraFoot: '左 / 右 · MSMF',
    statFpsFoot: '双路同步 · 偏移 12 ms',
    statCalibFoot: '基线 199.67 mm',
    statSessionFoot: 'parallel · 142 帧',
    quickStart: '快速开始',
    quickStartSub: '常用流程一键直达',
    quickRealtimeTitle: '实时检测',
    quickRealtimeDesc: '单目看见球，实时给坐标',
    quickCaptureTitle: '双目录制',
    quickCaptureDesc: '左右同步，写好会话档案',
    quickCalibTitle: '双目标定',
    quickCalibDesc: '按装置档案分别标定',
    quick3dTitle: '3D 轨迹',
    quick3dDesc: '重建、平滑并回放轨迹',
    systemHealth: '系统健康',
    systemHealthSub: '本次会话运行指标',
    healthCapture: '采集链路',
    healthDetect: '检测延迟',
    healthStereo: '双目配对',
    healthStorage: '存储空间',
    healthNote: '演示数据，未连接真实设备',
    taskQueue: '任务队列',
    taskQueueSub: '最近三条后台任务',
    taskTag: 'DEMO',
    taskName: '任务',
    taskState: '状态',
    taskProgress: '进度',
    taskTime: '用时',
    taskDone: '完成',
    taskRunning: '运行中',
    taskQueued: '排队',
    recentSessions: '最近会话',
    recentSessionsSub: '按时间倒序',
    sessionParallel: 'parallel · 142 帧',
    sessionAngled: 'angled · 96 帧',
    sessionDraft: '草稿 · 未同步',
    sessionReady: '可用',
    sessionDraftState: '草稿',
    eyebrowPipeline: 'CAPTURE PIPELINE',
    eyebrowSystem: 'SYSTEM',
    placeholderTitle: '界面样板 · 未接后端',
    placeholderSub: '这一页用于验证侧栏导航与布局，不启动相机。真实能力仍在 Python 主界面。',
    pageRealtimeSub: '单目检测与双目定位的实时视图',
    pageCaptureSub: '左右同步录制与会话目录',
    pageCalibSub: '按装置档案管理与复检标定',
    page3dSub: '三维重建与轨迹回放',
    pageDataSub: '会话分组与导出',
    pageSettingsSub: '语言、模式与界面偏好',
    settingLanguage: '界面语言',
    settingLanguageSub: '顶栏可随时切换；本原型不写回配置。',
    settingMode: '运行模式',
    settingModeSub: '点顶栏徽标切换用户 / 开发者模式。',
    statusReady: '就绪',
    statusPrototype: 'Electron 原型',
    toastDemoPrefix: 'DEMO',
    toastDemoBody: '这个按钮仅验证界面交互，后端尚未接入。',
    toastLang: '语言已切换',
    toastModeDev: '开发者模式（仅内存，未写配置）',
    toastModeUser: '用户模式（仅内存，未写配置）',
    toastLogs: '打开日志目录',
    toastNoShell: '当前不是 Electron 宿主，桥不可用',
  },
  'en-US': {
    sideSubtitle: '3D trajectory workspace',
    filterNav: 'Filter navigation…',
    groupWorkspace: 'WORKSPACE',
    groupPipeline: 'CAPTURE & RECONSTRUCTION',
    groupSystem: 'SYSTEM',
    demoData: 'DEMO DATA',
    navOverview: 'Overview',
    navRealtime: 'Real-time detection',
    navCapture: 'Recording sessions',
    navCalibration: 'Stereo calibration',
    navViewer3d: '3D trajectory',
    navData: 'Data manager',
    navSettings: 'Settings',
    crumbRoot: 'Workspace',
    searchGlobal: 'Search actions…',
    switchMode: 'Switch user / developer mode',
    switchModeNow: 'Switch mode',
    themeToggle: 'Toggle light / dark theme',
    collapseSidebar: 'Collapse sidebar',
    expandSidebar: 'Expand sidebar',
    minimize: 'Minimize',
    maximize: 'Maximize / restore',
    close: 'Close',
    eyebrowOverview: 'SYSTEM OVERVIEW',
    overviewTitle: 'Workspace overview',
    overviewSubtitle: 'Everything ready, from capture to 3D trajectory reconstruction.',
    btnStartRealtime: 'Start real-time detection',
    btnNewSession: 'New recording',
    statReady: 'READY',
    statStable: 'STABLE',
    statValid: 'VALID',
    statRecent: 'RECENT',
    statCameraLink: 'Camera link',
    statFps: 'Capture rate',
    statCalib: 'Calibration',
    statSession: 'Latest session',
    statCameraFoot: 'left / right · MSMF',
    statFpsFoot: 'stereo sync · 12 ms offset',
    statCalibFoot: 'baseline 199.67 mm',
    statSessionFoot: 'parallel · 142 frames',
    quickStart: 'Quick start',
    quickStartSub: 'One click to the usual workflows',
    quickRealtimeTitle: 'Real-time detection',
    quickRealtimeDesc: 'See the ball and read coordinates live',
    quickCaptureTitle: 'Stereo recording',
    quickCaptureDesc: 'Synced left / right with a session record',
    quickCalibTitle: 'Stereo calibration',
    quickCalibDesc: 'Separate calibration per rig profile',
    quick3dTitle: '3D trajectory',
    quick3dDesc: 'Reconstruct, smooth and replay motion',
    systemHealth: 'System health',
    systemHealthSub: 'Metrics for this session',
    healthCapture: 'Capture link',
    healthDetect: 'Detection latency',
    healthStereo: 'Stereo matching',
    healthStorage: 'Storage',
    healthNote: 'Demo values; no real device connected',
    taskQueue: 'Task queue',
    taskQueueSub: 'Three most recent background tasks',
    taskTag: 'DEMO',
    taskName: 'Task',
    taskState: 'State',
    taskProgress: 'Progress',
    taskTime: 'Elapsed',
    taskDone: 'Done',
    taskRunning: 'Running',
    taskQueued: 'Queued',
    recentSessions: 'Recent sessions',
    recentSessionsSub: 'Newest first',
    sessionParallel: 'parallel · 142 frames',
    sessionAngled: 'angled · 96 frames',
    sessionDraft: 'draft · not synced',
    sessionReady: 'Ready',
    sessionDraftState: 'Draft',
    eyebrowPipeline: 'CAPTURE PIPELINE',
    eyebrowSystem: 'SYSTEM',
    placeholderTitle: 'Shell prototype · no backend',
    placeholderSub: 'This page exists to verify navigation and layout. It does not start a camera; real features remain in the Python GUI.',
    pageRealtimeSub: 'Live monocular detection and stereo positioning',
    pageCaptureSub: 'Synchronized recording and session folders',
    pageCalibSub: 'Manage and verify calibration per rig profile',
    page3dSub: '3D reconstruction and trajectory replay',
    pageDataSub: 'Session groups and exports',
    pageSettingsSub: 'Language, mode and shell preferences',
    settingLanguage: 'Interface language',
    settingLanguageSub: 'Switch any time from the top bar; this prototype does not write config.',
    settingMode: 'Run mode',
    settingModeSub: 'Click the top-bar chip to switch user / developer mode.',
    statusReady: 'Ready',
    statusPrototype: 'Electron prototype',
    toastDemoPrefix: 'DEMO',
    toastDemoBody: 'This button only verifies UI interaction; no backend is connected.',
    toastLang: 'Language switched',
    toastModeDev: 'Developer mode (in memory, config untouched)',
    toastModeUser: 'User mode (in memory, config untouched)',
    toastLogs: 'Open log directory',
    toastNoShell: 'Not running in Electron; shell bridge unavailable',
  },
};

const NAV_KEYS = {
  overview: 'navOverview', realtime: 'navRealtime', capture: 'navCapture',
  calibration: 'navCalibration', viewer3d: 'navViewer3d', data: 'navData',
  settings: 'navSettings',
};

const state = { lang: 'en-US', mode: 'user', nav: 'overview', info: null };
const $ = (selector) => document.querySelector(selector);
const $$ = (selector) => Array.from(document.querySelectorAll(selector));
const t = (key) => (DICT[state.lang] && DICT[state.lang][key]) || DICT['en-US'][key] || key;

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
    ? 'DEVELOPER · prototype' : 'DEMO · no backend';
  if (!quiet) toast(developer ? t('toastModeDev') : t('toastModeUser'));
}

function setTheme(theme) {
  $('#app').dataset.theme = theme;
  const icon = theme === 'dark' ? '#i-sun' : '#i-moon';
  $('#rail-theme use').setAttribute('href', icon);
  $('#top-theme use').setAttribute('href', icon);
}

function bind() {
  $$('[data-nav]').forEach((button) => {
    button.addEventListener('click', () => navigate(button.dataset.nav));
  });

  $('#lang-switch').addEventListener('click', (event) => {
    const button = event.target.closest('button[data-lang]');
    if (button) setLang(button.dataset.lang);
  });
  $('#settings-lang').addEventListener('click', (event) => {
    const button = event.target.closest('button[data-lang]');
    if (button) setLang(button.dataset.lang);
  });
  $('#mode-chip').addEventListener('click', () => {
    setMode(state.mode === 'developer' ? 'user' : 'developer');
  });
  $('#settings-mode').addEventListener('click', () => {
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
    const query = event.target.value.trim().toLowerCase();
    $$('.nav-item').forEach((item) => {
      const label = item.querySelector('[data-i18n]');
      const text = (label ? label.textContent : '').toLowerCase();
      item.hidden = !!query && !text.includes(query) && !item.dataset.nav.includes(query);
    });
  });
  $('#global-search').addEventListener('keydown', (event) => {
    if (event.key !== 'Enter') return;
    const query = event.target.value.trim().toLowerCase();
    const hit = $$('.nav-item').find((item) => {
      const label = item.querySelector('[data-i18n]');
      return label && label.textContent.toLowerCase().includes(query);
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

  click('.nav-item[data-nav="capture"]');
  check('侧栏导航切到录制会话',
        $('.page[data-page="capture"]').classList.contains('active')
        && $('#crumb-current').textContent === t('navCapture'));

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

  // 最终截图要展示主界面本身，不留下测试用的临时提示。
  $('#toast').classList.remove('show');

  window.__SMOKE__ = {
    done: true,
    ok: results.every((entry) => entry[1]),
    results,
    lang: state.lang,
    mode: state.mode,
    theme: $('#app').dataset.theme,
  };
}

async function init() {
  if (window.shell) {
    try {
      state.info = await window.shell.getInfo();
      setLang(state.info.language, true);
      setMode(state.info.mode, true);
      $('#version').textContent = `v${state.info.version}`;
      $('#dev-node').textContent = `electron ${state.info.electronVersion}`;
    } catch {
      // 桥失败时保留安全默认，界面仍可用
    }
  }
  setTheme('dark');
  bind();
  applyI18n();
  navigate('overview');
  startClock();
  if (new URLSearchParams(location.search).has('smoke')) {
    setTimeout(runSmoke, 200);
  }
}

init();
