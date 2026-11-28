'use strict';

// Electron 工作台渲染层：路由 / 双语 / 模式 / 侧栏 / 启动器 /
// 真实查询 + 受控动作（相机 / 标定 / 录制 / 3D 重建）/ 真点击烟雾测试。

const DICT = {
  'zh-CN': {
    sideSubtitle: '三维轨迹识别工作台', filterNav: '筛选导航…',
    groupWorkspace: '工作空间', groupPipeline: '采集与重建', groupSystem: '系统',
    liveData: '真实数据 · 可执行任务', navOverview: '总览', navCameras: '相机',
    navRealtime: '实时检测', navCapture: '录制会话', navCalibration: '双目标定',
    navViewer3d: '3D 轨迹', navData: '数据管理', navSettings: '设置', crumbRoot: '工作台',
    searchGlobal: '搜索功能…', switchMode: '切换用户 / 开发者模式', switchModeNow: '切换模式',
    themeToggle: '切换深浅主题', collapseSidebar: '收起侧边栏', expandSidebar: '展开侧边栏',
    minimize: '最小化', maximize: '最大化 / 还原', close: '关闭', openLauncher: '打开启动器',
    eyebrowOverview: 'SYSTEM OVERVIEW', eyebrowWorkspace: 'WORKSPACE',
    eyebrowPipeline: 'CAPTURE PIPELINE', eyebrowSystem: 'SYSTEM',
    overviewTitle: '工作台总览', overviewSubtitle: '从采集到三维轨迹重建，一切就绪。',
    refresh: '刷新', statReady: 'READY', statRecent: 'RECENT', statCameraLink: '相机链路',
    statSession: '会话总数', statCalib: '标定状态', statCameraFoot: '左 / 右 · 角色绑定', runtime: '运行环境',
    quickStart: '快速开始', quickStartSub: '常用流程一键直达',
    quickCameraTitle: '连接相机', quickCameraDesc: '认出左右两路，绑定到角色',
    quickCaptureTitle: '双目录制', quickCaptureDesc: '左右同步，写好会话档案',
    quickCalibTitle: '双目标定', quickCalibDesc: '按装置档案分别标定',
    quick3dTitle: '3D 轨迹', quick3dDesc: '重建、平滑并回放轨迹',
    systemHealth: '系统健康', systemHealthSub: '来自本机的真实状态',
    healthCapture: '相机绑定', healthStereo: '双目标定', healthStorage: '会话数据',
    healthDetect: '检测延迟', readOnlyNote: '相机 / 标定 / 录制 / 三维都是真实任务，会占用相机与磁盘。',
    taskQueue: '任务队列', taskQueueSub: '来自 logs/tasks 的真实记录',
    taskName: '任务', taskState: '状态', taskProgress: '用时', taskTime: '来源',
    recentSessions: '最近会话', recentSessionsSub: '按时间倒序',
    pageCamerasSub: '枚举设备、确认左右、写入角色绑定',
    pageRealtimeSub: '实时取帧仍在 Python 主界面（需要连续预览窗口）',
    pageCaptureSub: '左右同步录制与会话目录', pageCalibSub: '用已拍图像对做真标定',
    page3dSub: '读取真实 traj3d.json，或从会话重建', pageDataSub: '会话分组与导出',
    pageSettingsSub: '语言、模式与界面偏好', statusPrototype: 'Electron 工作台',
    connecting: '连接中…', connected: 'Python 已连接', notConnected: 'Python 未连接',
    toastLang: '语言已切换', toastModeDev: '开发者模式（仅内存，未写配置）',
    toastModeUser: '用户模式（仅内存，未写配置）', toastLogs: '打开日志目录',
    toastNoShell: '当前不是 Electron 宿主，桥不可用', toastRefreshed: '已从 Python 读取真实数据',
    toastBridgeFail: 'Python 桥未连接，显示上次缓存',
    stageStatus: '运行状态', stagePreview: '预览区', stageSessions: '会话浏览器',
    stageControl: '录制控制', stageRig: '装置档案', stageChecklist: '标定流程',
    stageTrajectory: '轨迹可视化', stageSelect: '选择会话', stageGroups: '分组统计',
    stageDetails: '会话详情', stageRuntime: '运行环境', stagePrefs: '界面偏好',
    notStarted: '未启动', noHardware: '实时预览不在这一层：它需要连续取帧与 Python 预览窗。',
    bound: '已绑定', unbound: '未绑定', present: '已就绪', missing: '缺失',
    sessionsFound: '段会话', frames: '帧', created: '创建时间', group: '分组', schema: '类型',
    stateDone: '完成', stateFailed: '失败', stateRunning: '运行中', stateUnknown: '状态未知',
    fromRegistry: '来自任务注册表', sessionTrend: '会话帧数分布', noSessions: '未找到会话目录',
    bridge: '查询桥', checkFailed: '检查失败', findings: '项发现', readOnly: '只读',
    retry: '重试', noDetail: '点上方会话查看元数据', stereo: '双目', mono: '单目',
    launcherEyebrow: 'LAUNCHER', launcherTitle: '配置这次的工作台',
    launcherSub: '选一种界面样式，再决定显示哪些功能。随时可从顶栏重新打开。',
    launcherStyles: '界面样式', launcherStylesSub: '主题、强调色与密度一起换',
    launcherModules: '功能组合', launcherModulesSub: '只显示这次要用的模块',
    launcherReset: '恢复默认', launcherEnter: '进入工作台', launcherSummary: '当前组合',
    styleIndustrial: '工业深色', styleIndustrialDesc: '石墨底 + 靛蓝强调，接近 Vivado 的密度',
    styleDeepsea: '深海', styleDeepseaDesc: '深海军蓝 + 青色，长时间看波形更安静',
    stylePaper: '纸白', stylePaperDesc: '浅色专业界面，适合投影与截图',
    styleContrast: '高对比', styleContrastDesc: '琥珀强调 + 紧凑密度，强光下更清楚',
    modulePresetFull: '全部', modulePresetCapture: '采集优先', modulePresetAnalysis: '分析优先',
    moduleOverview: '总览', moduleCameras: '相机', moduleRealtime: '实时检测',
    moduleCapture: '录制', moduleCalibration: '标定', moduleViewer3d: '3D',
    moduleData: '数据', moduleSettings: '设置',
    camDevice: '设备', camOrder: '序号', camName: '名称', camIdentity: '身份',
    camRole: '角色', camBindLeft: '绑为左', camBindRight: '绑为右', camBindMain: '绑为主',
    camNone: '没有枚举到相机设备', camHint: '绑定写的是 config/cameras.json，与 Python 主线共用一份；换机后要重绑。',
    camBound: '当前绑定', camBindOk: '已写入绑定', camBindFail: '绑定失败', camIdentityHint: '用设备身份绑定，换 USB 口也不会串',
    recLabel: '标签', recDuration: '时长（秒）', recFps: '帧率', recWidth: '宽（空=自适应）',
    recHeight: '高（空=自适应）', recOptional: '留空表示交给后端', recStart: '开始录制',
    recStop: '停止任务', recPreflight: '前置检查', recParams: '录制参数', recLog: '任务日志',
    recNoLog: '任务开始后，这里会实时显示 Python 的原始输出。', recBlocked: '前置检查未通过，先处理下面的问题',
    recStarted: '任务已启动', recFinished: '任务结束', recFailed: '任务失败', recWaiting: '等待日志…',
    recHeadless: 'Electron 不弹 Python 预览窗；录制仍由 record_stereo.py 真跑。',
    calPairs: '标定图像对', calPairCount: '对', calCols: '列（内角点）', calRows: '行（内角点）',
    calSquare: '方格边长（mm）', calForce: '质量不过也强制保存', calStart: '开始标定',
    calQualityHint: '少于 20 对时只能验证通路，不建议出正式数据。', calSelectPair: '选择一组图像',
    calNoPairs: 'data/calib_pairs 下没有图像对', calOffline: '离线标定只读图片，不需要相机在线。',
    calOverwrite: '标定成功后写入 config/stereo_calibration.*：当前标定会被替换。',
    tdSelect: '选择双目会话', tdLoad: '加载轨迹', tdRebuild: '重建', tdPoints: '点',
    tdMatched: '匹配帧', tdBaseline: '基线', tdNoTraj: '这段会话还没有 derived/traj3d.json，点「重建」跑一次。',
    tdLoading: '读取轨迹…', tdSession: '会话', tdCloudHint: '拖拽旋转 · 滚轮缩放', tdRebuildStarted: '重建任务已启动',
    tdNoStereo: '没有可用的双目会话', tdCloudSize: '采样点',
    taskExit: '退出码', taskStopped: '任务已停止', taskStopFail: '停止失败', devOnly: '仅开发者可见',
    recordTitle: '录制 · 双目', calibrateTitle: '标定 · 双目', rebuildTitle: '三维重建',
    checkOk: '通过', checkBad: '未通过', openLauncherHint: '重新选择样式与功能组合',
    styleCustom: '自定义', settingsStyle: '当前样式', settingsModules: '已启用模块',
    bindStereo: '到「相机」页把两台设备分别绑定为 left / right',
    bindMain: '到「相机」页绑定 main；或在参数里直接给相机索引（换机会漂）',
    stopRecording: '先停掉正在跑的录制，两台相机不能被两条命令同时打开',
    pairMin: '至少 4 对才能解；正式标定建议 ≥20 对',
    pairQuality: '少于 20 对时姿态覆盖不足，结果只能验证通路，不建议出正式数据',
    calibBusy: '标定会写同一份结果文件，不能并发',
    pickPair: '先在标定页选择一组左右图像',
    calibOffline: '图是从哪套装置拍的，自己确认一下；换装置后旧图不能复用',
    pickSession: '在 3D 页选择一个双目会话',
    sessionVideo: '重建需要一段双目录制会话；单目会话没有三维',
    rebuildBusy: '重建会写同一个 derived/，不能并发',
    positiveNumber: '这一项必须是正数；留空表示交给后端默认',
    boardSpec: '板规格必须是合法数字：列/行 2–40，方格边长 >0 mm',
    distinctCameras: '左、右不能绑同一台设备；两路必须是物理上不同的相机',
  },
  'en-US': {
    sideSubtitle: '3D trajectory workspace', filterNav: 'Filter navigation…',
    groupWorkspace: 'WORKSPACE', groupPipeline: 'CAPTURE & RECONSTRUCTION', groupSystem: 'SYSTEM',
    liveData: 'REAL DATA · ACTION BRIDGE', navOverview: 'Overview', navCameras: 'Cameras',
    navRealtime: 'Real-time', navCapture: 'Recording', navCalibration: 'Stereo calibration',
    navViewer3d: '3D trajectory', navData: 'Data manager', navSettings: 'Settings', crumbRoot: 'Workspace',
    searchGlobal: 'Search actions…', switchMode: 'Switch user / developer mode', switchModeNow: 'Switch mode',
    themeToggle: 'Toggle light / dark theme', collapseSidebar: 'Collapse sidebar', expandSidebar: 'Expand sidebar',
    minimize: 'Minimize', maximize: 'Maximize / restore', close: 'Close', openLauncher: 'Open launcher',
    eyebrowOverview: 'SYSTEM OVERVIEW', eyebrowWorkspace: 'WORKSPACE',
    eyebrowPipeline: 'CAPTURE PIPELINE', eyebrowSystem: 'SYSTEM',
    overviewTitle: 'Workspace overview', overviewSubtitle: 'Everything ready, from capture to 3D reconstruction.',
    refresh: 'Refresh', statReady: 'READY', statRecent: 'RECENT', statCameraLink: 'Camera link',
    statSession: 'Sessions', statCalib: 'Calibration', statCameraFoot: 'left / right · role binding', runtime: 'Runtime',
    quickStart: 'Quick start', quickStartSub: 'One click to the usual workflows',
    quickCameraTitle: 'Connect cameras', quickCameraDesc: 'Identify both lenses and bind roles',
    quickCaptureTitle: 'Stereo recording', quickCaptureDesc: 'Synced left / right with a session record',
    quickCalibTitle: 'Stereo calibration', quickCalibDesc: 'Calibrate from captured pairs',
    quick3dTitle: '3D trajectory', quick3dDesc: 'Reconstruct, smooth and replay motion',
    systemHealth: 'System health', systemHealthSub: 'Live status read from this machine',
    healthCapture: 'Camera binding', healthStereo: 'Stereo calibration', healthStorage: 'Session data',
    healthDetect: 'Detection latency', readOnlyNote: 'Camera, calibration, recording and 3D are real tasks; they use hardware and disk.',
    taskQueue: 'Task queue', taskQueueSub: 'Real records from logs/tasks',
    taskName: 'Task', taskState: 'State', taskProgress: 'Elapsed', taskTime: 'Source',
    recentSessions: 'Recent sessions', recentSessionsSub: 'Newest first',
    pageCamerasSub: 'Enumerate devices, identify left / right, write role binding',
    pageRealtimeSub: 'Live capture stays in the Python GUI (needs a continuous preview window)',
    pageCaptureSub: 'Synchronized recording and session folders', pageCalibSub: 'Calibrate from captured image pairs',
    page3dSub: 'Read a real traj3d.json, or reconstruct from a session', pageDataSub: 'Session groups and exports',
    pageSettingsSub: 'Language, mode and shell preferences', statusPrototype: 'Electron workspace',
    connecting: 'Connecting…', connected: 'Python connected', notConnected: 'Python not connected',
    toastLang: 'Language switched', toastModeDev: 'Developer mode (in memory, config untouched)',
    toastModeUser: 'User mode (in memory, config untouched)', toastLogs: 'Open log directory',
    toastNoShell: 'Not running in Electron; shell bridge unavailable', toastRefreshed: 'Live data reloaded from Python',
    toastBridgeFail: 'Python bridge unavailable; showing cached data',
    stageStatus: 'Runtime status', stagePreview: 'Preview', stageSessions: 'Session browser',
    stageControl: 'Recording control', stageRig: 'Rig profiles', stageChecklist: 'Calibration workflow',
    stageTrajectory: 'Trajectory view', stageSelect: 'Select session', stageGroups: 'Groups',
    stageDetails: 'Session details', stageRuntime: 'Runtime', stagePrefs: 'Preferences',
    notStarted: 'NOT STARTED', noHardware: 'Live preview is not in this layer: it needs continuous frames and the Python preview window.',
    bound: 'BOUND', unbound: 'UNBOUND', present: 'READY', missing: 'MISSING',
    sessionsFound: 'sessions', frames: 'frames', created: 'Created', group: 'Group', schema: 'Schema',
    stateDone: 'Done', stateFailed: 'Failed', stateRunning: 'Running', stateUnknown: 'Unknown',
    fromRegistry: 'From task registry', sessionTrend: 'Frame count by session', noSessions: 'No session directories found',
    bridge: 'Bridge', checkFailed: 'check failed', findings: 'finding(s)', readOnly: 'READ ONLY',
    retry: 'Retry', noDetail: 'Select a session above to see metadata', stereo: 'stereo', mono: 'mono',
    launcherEyebrow: 'LAUNCHER', launcherTitle: 'Configure this workspace',
    launcherSub: 'Pick a style, then choose which modules to show. Reopen it any time from the top bar.',
    launcherStyles: 'Interface style', launcherStylesSub: 'Theme, accent and density move together',
    launcherModules: 'Feature set', launcherModulesSub: 'Only show the modules you need',
    launcherReset: 'Reset', launcherEnter: 'Enter workspace', launcherSummary: 'Current set',
    styleIndustrial: 'Industrial dark', styleIndustrialDesc: 'Graphite + indigo, close to Vivado density',
    styleDeepsea: 'Deep sea', styleDeepseaDesc: 'Navy + cyan, calmer for long sessions',
    stylePaper: 'Paper', stylePaperDesc: 'Light professional UI for projection and screenshots',
    styleContrast: 'High contrast', styleContrastDesc: 'Amber accent + compact density, readable in bright rooms',
    modulePresetFull: 'All', modulePresetCapture: 'Capture first', modulePresetAnalysis: 'Analysis first',
    moduleOverview: 'Overview', moduleCameras: 'Cameras', moduleRealtime: 'Real-time',
    moduleCapture: 'Recording', moduleCalibration: 'Calibration', moduleViewer3d: '3D',
    moduleData: 'Data', moduleSettings: 'Settings',
    camDevice: 'Device', camOrder: '#', camName: 'Name', camIdentity: 'Identity',
    camRole: 'Role', camBindLeft: 'Bind left', camBindRight: 'Bind right', camBindMain: 'Bind main',
    camNone: 'No camera devices found', camHint: 'Binding writes config/cameras.json, shared with the Python GUI; rebind after moving hardware.',
    camBound: 'Bound roles', camBindOk: 'Binding written', camBindFail: 'Binding failed', camIdentityHint: 'Bind by identity so USB ports do not matter',
    recLabel: 'Label', recDuration: 'Duration (s)', recFps: 'FPS', recWidth: 'Width (empty = auto)',
    recHeight: 'Height (empty = auto)', recOptional: 'Empty means the backend decides', recStart: 'Start recording',
    recStop: 'Stop task', recPreflight: 'Preflight', recParams: 'Recording parameters', recLog: 'Task log',
    recNoLog: 'Once a task starts, the raw Python output streams here.', recBlocked: 'Preflight failed; fix the items below first',
    recStarted: 'Task started', recFinished: 'Task finished', recFailed: 'Task failed', recWaiting: 'Waiting for output…',
    recHeadless: 'Electron does not open a Python preview window; record_stereo.py still does the real work.',
    calPairs: 'Calibration pairs', calPairCount: 'pairs', calCols: 'Cols (inner corners)', calRows: 'Rows (inner corners)',
    calSquare: 'Square size (mm)', calForce: 'Force save even if quality fails', calStart: 'Start calibration',
    calQualityHint: 'Below 20 pairs only proves the path works; not for production data.', calSelectPair: 'Select a pair',
    calNoPairs: 'No image pairs under data/calib_pairs', calOffline: 'Offline calibration reads images; cameras do not need to be online.',
    calOverwrite: 'On success it overwrites config/stereo_calibration.*: the current calibration is replaced.',
    tdSelect: 'Select stereo session', tdLoad: 'Load trajectory', tdRebuild: 'Reconstruct', tdPoints: 'points',
    tdMatched: 'Matched frames', tdBaseline: 'Baseline', tdNoTraj: 'This session has no derived/traj3d.json yet. Run “Reconstruct”.',
    tdLoading: 'Reading trajectory…', tdSession: 'Session', tdCloudHint: 'Drag to rotate · wheel to zoom', tdRebuildStarted: 'Reconstruction started',
    tdNoStereo: 'No stereo sessions available', tdCloudSize: 'Sampled points',
    taskExit: 'exit code', taskStopped: 'Task stopped', taskStopFail: 'Stop failed', devOnly: 'developer only',
    recordTitle: 'Recording · stereo', calibrateTitle: 'Calibration · stereo', rebuildTitle: '3D reconstruction',
    checkOk: 'pass', checkBad: 'fail', openLauncherHint: 'Choose style and feature set again',
    styleCustom: 'Custom', settingsStyle: 'Current style', settingsModules: 'Enabled modules',
    bindStereo: 'Bind two devices as left / right on the Cameras page',
    bindMain: 'Bind the main role on the Cameras page, or pass an explicit camera index',
    stopRecording: 'Stop the running recording first; two commands cannot open the same cameras',
    pairMin: 'At least 4 pairs are needed; 20+ for a real calibration',
    pairQuality: 'Below 20 pairs the pose coverage is too thin for production data',
    calibBusy: 'Calibration writes one result file; it cannot run concurrently',
    pickPair: 'Select a left/right image pair first',
    calibOffline: 'Confirm which rig produced these images; old pairs cannot be reused after moving hardware',
    pickSession: 'Pick a stereo session on the 3D page',
    sessionVideo: 'Reconstruction needs a stereo recording; mono sessions have no 3D',
    rebuildBusy: 'Reconstruction writes the same derived/ folder; it cannot run concurrently',
    positiveNumber: 'This must be a positive number; leave it empty to use the backend default',
    boardSpec: 'Board spec must be numeric: cols/rows 2–40, square > 0 mm',
    distinctCameras: 'Left and right cannot be the same device; they must be physically different cameras',
  },
};

const NAV_KEYS = {
  overview: 'navOverview', cameras: 'navCameras', realtime: 'navRealtime',
  capture: 'navCapture', calibration: 'navCalibration', viewer3d: 'navViewer3d',
  data: 'navData', settings: 'navSettings',
};
const MODULES = ['overview', 'cameras', 'realtime', 'capture', 'calibration', 'viewer3d', 'data', 'settings'];
const MODULE_KEYS = {
  overview: 'moduleOverview', cameras: 'moduleCameras', realtime: 'moduleRealtime',
  capture: 'moduleCapture', calibration: 'moduleCalibration', viewer3d: 'moduleViewer3d',
  data: 'moduleData', settings: 'moduleSettings',
};
const MODULE_ICONS = {
  overview: '#i-grid', cameras: '#i-camera', realtime: '#i-activity', capture: '#i-record',
  calibration: '#i-target', viewer3d: '#i-cube', data: '#i-database', settings: '#i-sliders',
};
const STYLES = {
  industrial: { theme: 'dark', accent: 'indigo', density: 'comfortable' },
  deepsea: { theme: 'dark', accent: 'cyan', density: 'comfortable' },
  paper: { theme: 'light', accent: 'indigo', density: 'comfortable' },
  contrast: { theme: 'dark', accent: 'amber', density: 'compact' },
};
const STYLE_CARDS = ['industrial', 'deepsea', 'paper', 'contrast'];

const state = {
  lang: 'en-US', mode: 'user', nav: 'overview', info: null,
  data: { sessions: null, status: null, tasks: null, diagnostics: null },
  connected: false, loading: false,
  profile: { preset: 'industrial', modules: [...MODULES] },
  launch: { preset: 'industrial', modules: new Set(MODULES) },
  booted: false, launcherMandatory: true,
  cameras: null, pairs: null,
  preflight: {},
  record: { label: '', duration: '10', fps: '', width: '', height: '' },
  calib: { pair: '', cols: '8', rows: '5', square: '25', force: false },
  task: null,
  traj: null, trajSession: '', view: { yaw: 0.7, pitch: -0.35, zoom: 1 },
  lib: null,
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
  toastTimer = setTimeout(() => el.classList.remove('show'), 2800);
}

function navigate(page) {
  if (!NAV_KEYS[page] || !$(`.page[data-page="${page}"]`)) return;
  state.nav = page;
  $$('.page').forEach((p) => p.classList.toggle('active', p.dataset.page === page));
  $$('[data-nav]').forEach((b) => b.classList.toggle('active', b.dataset.nav === page));
  $('#crumb-current').dataset.i18n = NAV_KEYS[page];
  applyI18n();
  paintStatusStyle();
  $('#content').scrollTop = 0;
  if (page === 'viewer3d') requestAnimationFrame(drawCloud);
  // 首次进入就给出前置检查结论，而不是让用户先点一次「重试」。
  if (page === 'capture' && !state.preflight['record-stereo']
      && state.booted) void refreshChecks('record-stereo', recordParams());
  if (page === 'calibration' && !state.preflight['calibrate-stereo']
      && state.booted) void refreshChecks('calibrate-stereo', calibParams());
}

function paintStatusStyle() {
  const el = $('#status-style');
  if (!el) return;
  const preset = state.profile.preset;
  const styleName = t(`style${preset.charAt(0).toUpperCase()}${preset.slice(1)}`);
  el.textContent = `${t('statusPrototype')} · ${styleName}`;
}

function setLang(lang, quiet = false) {
  if (!DICT[lang]) return;
  state.lang = lang;
  $$('#lang-switch button, #settings-lang button').forEach((b) => {
    b.classList.toggle('active', b.dataset.lang === lang);
  });
  applyI18n();
  paintStatusStyle();
  renderAll();
  renderLauncher();
  if (!quiet) toast(`${t('toastLang')} · ${lang}`);
}

function setMode(mode, quiet = false) {
  state.mode = mode === 'developer' ? 'developer' : 'user';
  const developer = state.mode === 'developer';
  $('#mode-chip').classList.toggle('developer', developer);
  $('#mode-label').textContent = developer ? 'DEV' : 'USER';
  $('#dev-panel').hidden = !developer;
  $('#dev-mode').textContent = state.mode;
  $('#status-center').textContent = developer ? 'DEVELOPER · action bridge' : 'LIVE · action bridge';
  renderAll();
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

// ---------- 启动器与界面组合 ----------
function applyStyle(style) {
  $('#app').dataset.theme = style.theme;
  $('#app').dataset.accent = style.accent;
  $('#app').dataset.density = style.density;
  setTheme(style.theme);
}

function applyProfile(profile, { persist = false } = {}) {
  const preset = STYLES[profile.preset] ? profile.preset : 'industrial';
  const modules = Array.isArray(profile.modules)
    ? profile.modules.filter((name) => MODULES.includes(name)) : [...MODULES];
  state.profile = { preset, modules: modules.length ? modules : [...MODULES] };
  applyStyle(STYLES[preset]);
  document.body.dataset.preset = preset;
  $$('[data-nav]').forEach((el) => {
    el.hidden = !state.profile.modules.includes(el.dataset.nav);
  });
  paintStatusStyle();
  if (!state.profile.modules.includes(state.nav)) navigate('overview');
  if (state.booted) renderAll();
  if (persist) void saveProfile();
}

async function saveProfile() {
  const payload = { preset: state.profile.preset, modules: state.profile.modules };
  if (!window.shell || !window.shell.saveProfile) return;
  try {
    await window.shell.saveProfile(payload);
  } catch {
    // 写不进去也不阻断使用：本次会话仍然按选择生效。
  }
}

function renderLauncher() {
  const grid = $('#style-grid');
  if (grid) {
    grid.innerHTML = STYLE_CARDS.map((id) => {
      const key = `style${id.charAt(0).toUpperCase()}${id.slice(1)}`;
      const desc = `${key}Desc`;
      return `<button class="style-card ${state.launch.preset === id ? 'active' : ''}"
        data-style="${id}">
        <span class="style-swatch ${id}"></span>
        <strong>${esc(t(key))}</strong>
        <small>${esc(t(desc))}</small>
        <i class="style-check"><svg><use href="#i-check"/></svg></i>
      </button>`;
    }).join('');
  }
  const modules = $('#module-grid');
  if (modules) {
    modules.innerHTML = MODULES.map((name) => `<button class="module-chip
      ${state.launch.modules.has(name) ? 'active' : ''}" data-module="${name}">
      <svg><use href="${MODULE_ICONS[name]}"/></svg>
      <span>${esc(t(MODULE_KEYS[name]))}</span>
      <i class="module-check"><svg><use href="#i-check"/></svg></i>
    </button>`).join('');
  }
  const summary = $('#launcher-summary');
  if (summary) {
    const styleName = t(`style${state.launch.preset.charAt(0).toUpperCase()}${state.launch.preset.slice(1)}`);
    summary.textContent = `${t('launcherSummary')} · ${styleName} · ${state.launch.modules.size}/${MODULES.length}`;
  }
  $('#launcher-close').hidden = state.launcherMandatory;
}

function openLauncher() {
  state.launch.preset = state.profile.preset;
  state.launch.modules = new Set(state.profile.modules);
  state.launcherMandatory = !state.booted;
  renderLauncher();
  applyStyle(STYLES[state.launch.preset]);
  $('#launcher').hidden = false;
}

function closeLauncher() {
  $('#launcher').hidden = true;
  applyProfile(state.profile);
}

async function enterWorkspace() {
  const modules = MODULES.filter((name) => state.launch.modules.has(name));
  state.profile = { preset: state.launch.preset, modules: modules.length ? modules : [...MODULES] };
  await saveProfile();
  $('#launcher').hidden = true;
  applyProfile(state.profile);
  if (!state.booted) {
    state.booted = true;
    state.launcherMandatory = false;
    void loadAll(true, false);
    void loadDiagnostics();
    void loadCameras();
    void loadPairs();
  }
}

// ---------- 桥 ----------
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

async function call(command, args = {}) {
  if (!window.shell || !window.shell.call) {
    return { ok: false, error: t('toastNoShell') };
  }
  try {
    const result = await window.shell.call(command, args);
    return result && typeof result === 'object'
      ? result : { ok: false, error: 'empty bridge response' };
  } catch (error) {
    return { ok: false, error: String(error && error.message || error) };
  }
}

async function loadDiagnostics() {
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

async function loadCameras(quiet = true) {
  const result = await call('cameras');
  state.cameras = result.ok ? result.data : null;
  if (!quiet && !result.ok) toast(result.error);
  renderCameras();
}

async function loadPairs() {
  const result = await call('calib-pairs');
  state.pairs = result.ok ? result.data : null;
  const items = state.pairs && state.pairs.items ? state.pairs.items : [];
  if (items.length && !items.some((item) => item.rel === state.calib.pair)) {
    state.calib.pair = items[0].rel;
  }
  renderCalibration();
  // 首屏导航可能早于图像对枚举（相机/图片扫描 ~3s）；默认 pair 定了就重跑
  // 一次预检，否则会停在「session is required」这种假红上。
  if (state.booted && state.calib.pair) {
    void refreshChecks('calibrate-stereo', calibParams());
  }
}

async function loadTrajectory(session) {
  if (!session) return null;
  state.trajSession = session;
  const result = await call('trajectory', { session });
  state.traj = result.ok ? result.data : null;
  renderViewer();
  requestAnimationFrame(drawCloud);
  return state.traj;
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
  if (!rows) return;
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
  if (!list) return;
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
      `<div class="data-row" data-session="${esc(s.rel)}"><span class="mono">${esc(s.id)}${s.has_traj3d ? ' · 3D' : ''}</span><span>${esc(s.group)}</span><span>${s.frames || '—'}</span><span>${esc(s.created || '—')}</span></div>`).join('') +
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

function checkList(action) {
  const report = state.preflight[action];
  if (!report) return `<div class="empty-line">${esc(t('recPreflight'))}…</div>`;
  return report.checks.map((check) => `<div class="check-row ${check.ok ? 'ok' : 'bad'}">
    <svg><use href="#${check.ok ? 'i-check' : 'i-warn'}"/></svg>
    <div><strong>${esc(check.id)}</strong><span>${esc(check.detail)}</span>
    ${check.ok || !check.hint ? '' : `<small>${esc(t(check.hint))}</small>`}</div>
    </div>`).join('');
}

function renderCameras() {
  const stage = $('.stage[data-stage="cameras"]');
  if (!stage) return;
  const data = state.cameras;
  const devices = data && Array.isArray(data.devices) ? data.devices : [];
  const bound = data && data.bound ? data.bound : {};
  const boundRows = Object.entries(bound).map(([role, info]) =>
    `<div class="kv-row"><span>${esc(role)}</span><b class="mono">${esc(info.name || info.identity)}</b></div>`).join('')
    || `<div class="empty-line">${esc(t('unbound'))}</div>`;
  const rows = devices.length ? devices.map((device) => {
    const role = Object.entries(bound).find(([, info]) => info.identity === device.identity);
    return `<div class="device-row">
      <span class="mono">${device.order}</span>
      <div><strong>${esc(device.name || '—')}</strong><small class="mono">${esc(device.identity || '')}</small></div>
      <span class="role-pill ${role ? 'on' : ''}">${role ? esc(role[0]) : '—'}</span>
      <div class="device-actions">
        <button class="btn small" data-bind-role="left" data-bind-value="id:${esc(device.identity)}">${esc(t('camBindLeft'))}</button>
        <button class="btn small" data-bind-role="right" data-bind-value="id:${esc(device.identity)}">${esc(t('camBindRight'))}</button>
        <button class="btn small" data-bind-role="main" data-bind-value="id:${esc(device.identity)}">${esc(t('camBindMain'))}</button>
      </div>
    </div>`;
  }).join('') : `<div class="empty-line">${esc(t('camNone'))}</div>`;

  stage.innerHTML = `<div class="panel wide">
      <div class="panel-head"><div><h2>${esc(t('camDevice'))}</h2><p>${esc(t('camHint'))}</p></div><span class="panel-tag">${devices.length}</span></div>
      <div class="device-head"><span>#</span><span>${esc(t('camName'))} / ${esc(t('camIdentity'))}</span><span>${esc(t('camRole'))}</span><span></span></div>
      <div class="device-list">${rows}</div>
    </div>
    <div class="panel">
      <div class="panel-head"><div><h2>${esc(t('camBound'))}</h2><p>${esc(t('camIdentityHint'))}</p></div></div>
      <div class="kv-list">${boundRows}</div>
    </div>`;
}

function renderCapture() {
  const stage = $('.stage[data-stage="capture"]');
  if (!stage) return;
  const task = state.task && state.task.page === 'capture' ? state.task : null;
  const report = state.preflight['record-stereo'];
  const blocked = !!report && report.ok === false;
  stage.innerHTML = `<div class="panel">
      <div class="panel-head"><div><h2>${esc(t('recParams'))}</h2><p>${esc(t('recHeadless'))}</p></div></div>
      <div class="form-grid">
        <label>${esc(t('recLabel'))}<input id="rec-label" value="${esc(state.record.label)}" placeholder="ball-a"></label>
        <label>${esc(t('recDuration'))}<input id="rec-duration" value="${esc(state.record.duration)}"></label>
        <label>${esc(t('recFps'))}<input id="rec-fps" value="${esc(state.record.fps)}" placeholder="${esc(t('recOptional'))}"></label>
        <label>${esc(t('recWidth'))}<input id="rec-width" value="${esc(state.record.width)}"></label>
        <label>${esc(t('recHeight'))}<input id="rec-height" value="${esc(state.record.height)}"></label>
      </div>
      <div class="check-head"><h3>${esc(t('recPreflight'))}</h3><button class="btn small" id="record-check">${esc(t('retry'))}</button></div>
      <div class="checks" id="checks-record-stereo">${checkList('record-stereo')}</div>
      <div class="task-bar">
        <button class="btn primary" id="record-start" ${task && task.running || blocked ? 'disabled' : ''}><svg><use href="#i-play"/></svg><span>${esc(t('recStart'))}</span></button>
        <button class="btn danger" id="record-stop" ${task && task.running ? '' : 'disabled'}><svg><use href="#i-stop"/></svg><span>${esc(t('recStop'))}</span></button>
        <span class="task-state" id="record-state">${task ? esc(taskLine(task)) : esc(t('notStarted'))}</span>
      </div>
      <div class="log-head"><h3>${esc(t('recLog'))}</h3><span class="mono" id="record-log-path">${task ? esc(task.log || '') : ''}</span></div>
      <pre class="log-box" id="record-log">${task && task.lines.length ? esc(task.lines.join('\n')) : esc(t('recNoLog'))}</pre>
    </div>
    <div class="panel">
      <div class="panel-head"><div><h2>${esc(t('stageSessions'))}</h2><p>${esc(t('recentSessionsSub'))}</p></div><span class="panel-tag">${state.data.sessions ? state.data.sessions.total : 0}</span></div>
      <label class="side-search stage-search"><svg><use href="#i-search"/></svg><input id="stage-filter-capture" type="search" placeholder="${esc(t('filterNav'))}"></label>
      ${sessionTable()}
    </div>`;
}

function renderCalibration() {
  const stage = $('.stage[data-stage="calibration"]');
  if (!stage) return;
  const task = state.task && state.task.page === 'calibration' ? state.task : null;
  const report = state.preflight['calibrate-stereo'];
  const blocked = !!report && report.ok === false;
  const pairs = state.pairs && Array.isArray(state.pairs.items) ? state.pairs.items : [];
  const pairRows = pairs.length ? pairs.map((item) => `<button class="pair-row ${state.calib.pair === item.rel ? 'active' : ''}" data-pair="${esc(item.rel)}">
      <span class="mono">${esc(item.id)}</span><span>${item.pairs} ${esc(t('calPairCount'))}</span>
    </button>`).join('') : `<div class="empty-line">${esc(t('calNoPairs'))}</div>`;
  stage.innerHTML = `<div class="panel">
      <div class="panel-head"><div><h2>${esc(t('calPairs'))}</h2><p>${esc(t('calOffline'))}</p></div><span class="panel-tag">${pairs.length}</span></div>
      <div class="pair-list">${pairRows}</div>
      <div class="form-grid tight">
        <label>${esc(t('calCols'))}<input id="cal-cols" value="${esc(state.calib.cols)}"></label>
        <label>${esc(t('calRows'))}<input id="cal-rows" value="${esc(state.calib.rows)}"></label>
        <label>${esc(t('calSquare'))}<input id="cal-square" value="${esc(state.calib.square)}"></label>
      </div>
      <label class="switch-row"><input type="checkbox" id="cal-force" ${state.calib.force ? 'checked' : ''}><span>${esc(t('calForce'))}</span></label>
      <div class="check-head"><h3>${esc(t('recPreflight'))}</h3><button class="btn small" id="cal-check">${esc(t('retry'))}</button></div>
      <div class="checks" id="checks-calibrate-stereo">${checkList('calibrate-stereo')}</div>
      <div class="task-bar">
        <button class="btn primary" id="cal-start" ${task && task.running || blocked ? 'disabled' : ''}><svg><use href="#i-play"/></svg><span>${esc(t('calStart'))}</span></button>
        <button class="btn danger" id="cal-stop" ${task && task.running ? '' : 'disabled'}><svg><use href="#i-stop"/></svg><span>${esc(t('recStop'))}</span></button>
        <span class="task-state">${task ? esc(taskLine(task)) : esc(t('notStarted'))}</span>
      </div>
      <div class="log-head"><h3>${esc(t('recLog'))}</h3><span class="mono">${task ? esc(task.log || '') : ''}</span></div>
      <pre class="log-box" id="cal-log">${task && task.lines.length ? esc(task.lines.join('\n')) : esc(t('recNoLog'))}</pre>
    </div>
    <div class="panel">
      <div class="panel-head"><div><h2>${esc(t('stageRig'))}</h2><p>${esc(t('calQualityHint'))}</p></div></div>
      <div class="kv-list">${statusRows()}</div>
      <div class="health-note"><svg><use href="#i-warn"/></svg><span>${esc(t('calOverwrite'))}</span></div>
      <ol class="checklist"><li>${esc(t('calSelectPair'))}</li><li>${esc(t('calCols'))} / ${esc(t('calRows'))} / ${esc(t('calSquare'))}</li><li>${esc(t('calStart'))}</li></ol>
    </div>`;
}

function renderRealtime() {
  const stage = $('.stage[data-stage="realtime"]');
  if (!stage) return;
  stage.innerHTML = `<div class="panel wide">
      <div class="panel-head"><div><h2>${esc(t('stageStatus'))}</h2><p>${esc(t('pageRealtimeSub'))}</p></div><span class="panel-tag">${esc(t('readOnly'))}</span></div>
      <div class="kv-list">${statusRows()}</div>
      <div class="health-note"><svg><use href="#i-warn"/></svg><span>${esc(t('noHardware'))}</span></div>
    </div>
    <div class="panel">
      <div class="panel-head"><div><h2>${esc(t('stagePreview'))}</h2><p>${esc(t('noHardware'))}</p></div><span class="panel-tag">${esc(t('notStarted'))}</span></div>
      <div class="preview-grid"><div><svg><use href="#i-camera"/></svg><span>LEFT</span></div><div><svg><use href="#i-camera"/></svg><span>RIGHT</span></div><div><svg><use href="#i-record"/></svg><span>MONO</span></div></div>
    </div>`;
}

function renderViewer() {
  const stage = $('.stage[data-stage="viewer3d"]');
  if (!stage) return;
  const sessions = state.data.sessions && Array.isArray(state.data.sessions.items)
    ? state.data.sessions.items : [];
  const stereo = sessions.filter((s) => s.group === 'stereo');
  if (!state.trajSession && stereo.length) {
    // 有轨迹的优先，且点多的优先：历史里有只含 1 个有效点的空壳 traj3d。
    const withTraj = [...stereo].sort((a, b) =>
      (Number(b.traj_points) || 0) - (Number(a.traj_points) || 0))[0];
    state.trajSession = withTraj.rel;
    void loadTrajectory(withTraj.rel);
  }
  const options = stereo.map((s) => `<option value="${esc(s.rel)}" ${state.trajSession === s.rel ? 'selected' : ''}>${esc(s.id)}${s.has_traj3d ? ` · 3D ${s.traj_points || 0}` : ''}</option>`).join('');
  const traj = state.traj;
  const meta = traj && traj.meta ? traj.meta : {};
  const baseline = meta.calibration && meta.calibration.baseline_mm != null
    ? `${Number(meta.calibration.baseline_mm).toFixed(1)} mm` : '—';
  stage.innerHTML = `<div class="panel wide">
      <div class="panel-head"><div><h2>${esc(t('stageTrajectory'))}</h2><p>${esc(t('tdCloudHint'))}</p></div><span class="panel-tag">3D</span></div>
      <div class="viewer-bar">
        <label>${esc(t('tdSelect'))}<select id="traj-session">${options || `<option value="">${esc(t('tdNoStereo'))}</option>`}</select></label>
        <button class="btn small" id="traj-load">${esc(t('tdLoad'))}</button>
        <button class="btn small primary" id="traj-rebuild" ${state.trajSession ? '' : 'disabled'}><svg><use href="#i-cube"/></svg><span>${esc(t('tdRebuild'))}</span></button>
        <span class="task-state" id="traj-state">${esc(traj && traj.present ? `${traj.total_points} ${t('tdPoints')} · ${meta.n_matched ?? '—'} ${t('tdMatched')}` : t('tdNoTraj'))}</span>
      </div>
      <div class="cloud-wrap"><canvas id="cloud" width="900" height="420"></canvas>
        ${traj && traj.present ? '' : `<div class="cloud-empty">${esc(t('tdNoTraj'))}</div>`}
      </div>
      <div class="cloud-stats">
        <div><span>${esc(t('tdCloudSize'))}</span><b class="mono">${traj ? traj.points.length : 0}</b></div>
        <div><span>${esc(t('tdPoints'))}</span><b class="mono">${traj ? traj.total_points : 0}</b></div>
        <div><span>${esc(t('tdMatched'))}</span><b class="mono">${meta.n_matched ?? '—'}</b></div>
        <div><span>${esc(t('tdBaseline'))}</span><b class="mono">${baseline}</b></div>
        <div><span>${esc(t('tdSession'))}</span><b class="mono">${esc(traj ? traj.session : '—')}</b></div>
      </div>
      <div class="log-head"><h3>${esc(t('recLog'))}</h3><span class="mono">${state.task && state.task.page === 'viewer3d' ? esc(state.task.log || '') : ''}</span></div>
      <pre class="log-box short" id="traj-log">${state.task && state.task.page === 'viewer3d' && state.task.lines.length ? esc(state.task.lines.join('\n')) : esc(t('recNoLog'))}</pre>
    </div>
    <div class="panel">
      <div class="panel-head"><div><h2>${esc(t('stageSelect'))}</h2><p>${esc(t('recentSessionsSub'))}</p></div></div>
      <div class="kv-list">${meta.created ? `<div class="kv-row"><span>${esc(t('created'))}</span><b class="mono">${esc(meta.created)}</b></div>` : ''}
        ${meta.unit ? `<div class="kv-row"><span>unit</span><b class="mono">${esc(meta.unit)}</b></div>` : ''}
        ${meta.coordinate_system ? `<div class="kv-row"><span>frame</span><b class="mono">${esc(meta.coordinate_system)}</b></div>` : ''}
        ${meta.sync ? `<div class="kv-row"><span>sync</span><b class="mono">${esc(meta.sync.method || '—')} ${meta.sync.confidence != null ? Number(meta.sync.confidence).toFixed(3) : ''}</b></div>` : ''}
      </div>
      ${sessionTable()}
    </div>`;
}

function renderStages() {
  renderCameras();
  renderCapture();
  renderCalibration();
  renderRealtime();
  renderViewer();
  renderData();
  renderSettings();
}

function renderData() {
  const stage = $('.stage[data-stage="data"]');
  if (!stage) return;
  stage.innerHTML = `<div class="panel wide">
      <div class="panel-head"><div><h2>${esc(t('stageSessions'))}</h2><p>${esc(t('recentSessionsSub'))}</p></div><span class="panel-tag">${state.data.sessions ? state.data.sessions.total : 0}</span></div>
      <label class="side-search stage-search"><svg><use href="#i-search"/></svg><input id="stage-filter-data" type="search" placeholder="${esc(t('filterNav'))}"></label>
      ${sessionTable()}
    </div>
    <div class="panel">
      <div class="panel-head"><div><h2>${esc(t('stageGroups'))}</h2><p>${esc(t('pageDataSub'))}</p></div></div>
      ${groupCards()}
    </div>`;
}

function renderSettings() {
  const stage = $('.stage[data-stage="settings"]');
  if (!stage) return;
  const styleKey = `style${state.profile.preset.charAt(0).toUpperCase()}${state.profile.preset.slice(1)}`;
  stage.innerHTML = `<div class="panel">
      <div class="panel-head"><div><h2>${esc(t('stageRuntime'))}</h2><p>${esc(t('bridge'))}: ${esc(state.connected ? t('connected') : t('notConnected'))}</p></div></div>
      <div class="kv-list">${statusRows()}</div>
    </div>
    <div class="panel">
      <div class="panel-head"><div><h2>${esc(t('stagePrefs'))}</h2><p>${esc(t('openLauncherHint'))}</p></div></div>
      <div class="segmented large" id="settings-lang"><button data-lang="zh-CN" class="${state.lang === 'zh-CN' ? 'active' : ''}">中文</button><button data-lang="en-US" class="${state.lang === 'en-US' ? 'active' : ''}">English</button></div>
      <div class="kv-list pref-list">
        <div class="kv-row"><span>${esc(t('settingsStyle'))}</span><b>${esc(t(styleKey))}</b></div>
        <div class="kv-row"><span>${esc(t('settingsModules'))}</span><b>${state.profile.modules.length} / ${MODULES.length}</b></div>
      </div>
      <div class="settings-actions">
        <button class="btn" id="settings-launcher"><svg><use href="#i-grid"/></svg><span>${esc(t('openLauncher'))}</span></button>
        <button class="btn" id="settings-mode">${esc(t('switchModeNow'))}</button>
      </div>
      <div class="chart-box"><h3>${esc(t('sessionTrend'))}</h3>${sparkline((state.data.sessions && state.data.sessions.items) || [])}</div>
    </div>`;
}

function renderAll() {
  renderOverview();
  renderStages();
}

// ---------- 3D 点云 ----------
function cloudTransform(point, width, height, scale, center) {
  const { yaw, pitch, zoom } = state.view;
  let x = point[0] - center[0];
  let y = point[1] - center[1];
  let z = point[2] - center[2];
  const cy = Math.cos(yaw); const sy = Math.sin(yaw);
  const x1 = x * cy + z * sy;
  const z1 = -x * sy + z * cy;
  const cp = Math.cos(pitch); const sp = Math.sin(pitch);
  const y1 = y * cp - z1 * sp;
  const z2 = y * sp + z1 * cp;
  const size = Math.min(width, height) * 0.72 * zoom;
  return {
    x: width / 2 + (x1 / scale) * size,
    y: height / 2 - (y1 / scale) * size,
    depth: z2,
  };
}

function drawCloud() {
  const canvas = $('#cloud');
  const traj = state.traj;
  if (!canvas || !traj || !traj.points || !traj.points.length) return;
  const dpr = window.devicePixelRatio || 1;
  const width = canvas.clientWidth || 900;
  const height = canvas.clientHeight || 420;
  if (!width || !height) return;
  if (canvas.width !== Math.round(width * dpr)) canvas.width = Math.round(width * dpr);
  if (canvas.height !== Math.round(height * dpr)) canvas.height = Math.round(height * dpr);
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, width, height);

  const points = traj.points;
  const bounds = traj.bounds || {};
  const lo = bounds.min || [0, 0, 0];
  const hi = bounds.max || [1, 1, 1];
  const center = [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, (lo[2] + hi[2]) / 2];
  const span = Math.max(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2], 1e-6);
  const scale = span / 2;

  // 网格地面（以 y 最小值作参考平面），给旋转一个空间参照。
  ctx.strokeStyle = 'rgba(120,140,180,.13)';
  ctx.lineWidth = 1;
  for (let i = -1; i <= 1; i += 1) {
    const a = cloudTransform([center[0] + i * scale, lo[1], center[2] - scale], width, height, scale, center);
    const b = cloudTransform([center[0] + i * scale, lo[1], center[2] + scale], width, height, scale, center);
    const c = cloudTransform([center[0] - scale, lo[1], center[2] + i * scale], width, height, scale, center);
    const d = cloudTransform([center[0] + scale, lo[1], center[2] + i * scale], width, height, scale, center);
    ctx.beginPath(); ctx.moveTo(a.x, a.y); ctx.lineTo(b.x, b.y); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(c.x, c.y); ctx.lineTo(d.x, d.y); ctx.stroke();
  }

  // 坐标轴
  const origin = cloudTransform(center, width, height, scale, center);
  const axes = [
    [[center[0] + span, center[1], center[2]], 'X', '#f87171'],
    [[center[0], center[1] + span, center[2]], 'Y', '#34d399'],
    [[center[0], center[1], center[2] + span], 'Z', '#7c8cff'],
  ];
  axes.forEach(([point, label, color]) => {
    const end = cloudTransform(point, width, height, scale, center);
    ctx.strokeStyle = color; ctx.fillStyle = color; ctx.lineWidth = 1.4;
    ctx.beginPath(); ctx.moveTo(origin.x, origin.y); ctx.lineTo(end.x, end.y); ctx.stroke();
    ctx.font = '11px "Cascadia Mono", Consolas, monospace';
    ctx.fillText(label, end.x + 4, end.y + 4);
  });

  // 轨迹线（按帧序；未匹配点断开）
  ctx.strokeStyle = getComputedStyle($('#app'))
    .getPropertyValue('--accent').trim() || '#7c8cff';
  ctx.lineWidth = 1.6;
  ctx.beginPath();
  let drawing = false;
  points.forEach((p) => {
    const q = cloudTransform(p, width, height, scale, center);
    if (!p[3]) { drawing = false; return; }
    if (!drawing) { ctx.moveTo(q.x, q.y); drawing = true; } else { ctx.lineTo(q.x, q.y); }
  });
  ctx.stroke();

  // 点云
  points.forEach((p) => {
    const q = cloudTransform(p, width, height, scale, center);
    ctx.fillStyle = p[3] ? '#22d3ee' : 'rgba(139,152,177,.55)';
    ctx.beginPath();
    ctx.arc(q.x, q.y, p[3] ? 1.9 : 1.3, 0, Math.PI * 2);
    ctx.fill();
  });

  // 首尾标记
  const first = points.find((p) => p[3]);
  const last = [...points].reverse().find((p) => p[3]);
  [[first, '#34d399'], [last, '#fbbf24']].forEach(([point, color]) => {
    if (!point) return;
    const q = cloudTransform(point, width, height, scale, center);
    ctx.fillStyle = color;
    ctx.beginPath(); ctx.arc(q.x, q.y, 3.6, 0, Math.PI * 2); ctx.fill();
  });
}

// ---------- 任务控制 ----------
function taskLine(task) {
  if (!task) return t('notStarted');
  if (task.running) return `${task.title} · ${t('stateRunning')}`;
  if (task.exitCode == null) return `${task.title} · ${t('stateDone')}`;
  return `${task.title} · ${t('taskExit')} ${task.exitCode}`;
}

function paintTaskLog() {
  const task = state.task;
  if (!task) return;
  const map = {
    capture: { log: '#record-log', state: '#record-state' },
    calibration: { log: '#cal-log', state: null },
    viewer3d: { log: '#traj-log', state: '#traj-state' },
  };
  const slot = map[task.page];
  if (!slot) return;
  const box = $(slot.log);
  if (box) {
    box.textContent = task.lines.length ? task.lines.join('\n') : t('recWaiting');
    box.scrollTop = box.scrollHeight;
  }
  if (slot.state && $(slot.state)) $(slot.state).textContent = taskLine(task);
}

async function startTask(action, params, page, title) {
  const pre = await call('preflight', { action, params });
  state.preflight[action] = pre.ok ? pre.data : {
    ok: false,
    checks: [{ id: 'bridge', ok: false, detail: pre.error || 'bridge failed', hint: '' }],
  };
  renderStages();
  if (!pre.ok || !pre.data || !pre.data.ok) {
    toast(t('recBlocked'));
    return null;
  }
  const result = await call('start', { action, params });
  if (!result.ok) {
    toast(`${t('recFailed')}: ${result.error}`);
    return null;
  }
  state.task = {
    key: result.data.key, title: result.data.title || title,
    lines: [], running: true, exitCode: null, page,
    log: result.data.log, argv: result.data.argv, action,
  };
  renderStages();
  toast(t('recStarted'));
  void pollTask(result.data.key);
  return result.data;
}

async function pollTask(key) {
  if (!state.task || state.task.key !== key) return;
  const result = await call('tasklog', { key, tail: 240 });
  if (!state.task || state.task.key !== key) return;
  if (result.ok) {
    state.task.lines = result.data.lines || [];
    state.task.running = !!result.data.running;
    state.task.exitCode = result.data.exit_code;
    state.task.log = result.data.log || state.task.log;
    paintTaskLog();
    if (!state.task.running) {
      // 进程刚退出时 end 行可能还没落盘；再等一轮拿真实退出码，不把
      // 「还没写」显示成「完成」。
      if (state.task.exitCode == null && !state.task.rechecked) {
        state.task.rechecked = true;
        setTimeout(() => { void pollTask(key); }, 500);
        return;
      }
      const code = state.task.exitCode;
      toast(code === 0 ? t('recFinished') : `${t('recFailed')} · ${t('taskExit')} ${code}`);
      const finished = state.task;
      state.task = { ...finished, running: false };
      await loadAll(true, false);
      if (finished.action) {
        const params = finished.action === 'calibrate-stereo' ? calibParams()
          : finished.action === 'record-stereo' ? recordParams() : {};
        void call('preflight', { action: finished.action, params }).then((res) => {
          state.preflight[finished.action] = res.ok ? res.data : null;
          renderStages();
        });
      }
      if (finished.action === 'reconstruct' && state.trajSession) {
        await loadTrajectory(state.trajSession);
      }
      renderStages();
      return;
    }
  }
  setTimeout(() => { void pollTask(key); }, 1200);
}

async function stopTask() {
  if (!state.task || !state.task.running) return;
  const result = await call('stop', { key: state.task.key });
  if (result.ok && result.data.stopped) {
    toast(t('taskStopped'));
  } else {
    toast(`${t('taskStopFail')}: ${(result.data && result.data.error) || result.error || ''}`);
  }
}

function recordParams() {
  return {
    label: state.record.label, duration: state.record.duration,
    fps: state.record.fps, width: state.record.width, height: state.record.height,
  };
}

function calibParams() {
  return {
    pair: state.calib.pair, cols: state.calib.cols, rows: state.calib.rows,
    square: state.calib.square, force: state.calib.force ? '1' : '',
  };
}

let preflightTimer = null;
function schedulePreflight(action, paramsFn) {
  clearTimeout(preflightTimer);
  preflightTimer = setTimeout(() => { void refreshChecks(action, paramsFn()); }, 450);
}

async function refreshChecks(action, params) {
  const result = await call('preflight', { action, params });
  state.preflight[action] = result.ok ? result.data : {
    ok: false,
    checks: [{ id: 'bridge', ok: false, detail: result.error || 'bridge failed', hint: '' }],
  };
  const box = $(`#checks-${action}`);
  if (box) box.innerHTML = checkList(action);
  // 只重画检查区，不动输入框（否则用户正在改参数就会被抢焦点）。
  const running = !!(state.task && state.task.running);
  const record = $('#record-start');
  const cal = $('#cal-start');
  if (record) record.disabled = running
    || state.preflight['record-stereo']?.ok === false;
  if (cal) cal.disabled = running
    || state.preflight['calibrate-stereo']?.ok === false;
}

async function bindCamera(role, identity) {
  const result = await call('pin-camera', { role, value: identity });
  if (!result.ok) {
    toast(`${t('camBindFail')}: ${result.error}`);
    return;
  }
  state.cameras = result.data.cameras;
  toast(`${t('camBindOk')} · ${role}`);
  renderCameras();
  const status = await query('status');
  if (status.ok) {
    state.data.status = status.data;
    renderAll();
    if (state.preflight['record-stereo']) void refreshChecks('record-stereo', recordParams());
  }
}

// ---------- 事件 ----------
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
      if (item.hidden) return false;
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
  $$('[data-refresh], #refresh-overview').forEach((button) => {
    button.addEventListener('click', () => { void loadAll(); });
  });
  $('#refresh-cameras').addEventListener('click', () => { void loadCameras(false); });
  $('#overview-capture').addEventListener('click', () => navigate('capture'));
  $('#open-logs').addEventListener('click', async () => {
    if (!window.shell) { toast(t('toastNoShell')); return; }
    const result = await window.shell.openPath('logs');
    toast(`${t('toastLogs')}: ${result.ok ? 'OK' : result.error}`);
  });
  $('#win-min').addEventListener('click', () => window.shell && window.shell.minimize());
  $('#win-max').addEventListener('click', () => window.shell && window.shell.maximize());
  $('#win-close').addEventListener('click', () => window.shell && window.shell.close());
  ['#top-launcher', '#rail-launcher'].forEach((selector) => {
    $(selector).addEventListener('click', openLauncher);
  });
  $('#launcher-close').addEventListener('click', closeLauncher);
  $('#launcher-enter').addEventListener('click', () => { void enterWorkspace(); });
  $('#launcher-reset').addEventListener('click', () => {
    state.launch.preset = 'industrial';
    state.launch.modules = new Set(MODULES);
    renderLauncher();
    applyStyle(STYLES.industrial);
  });
  document.addEventListener('click', (event) => {
    const style = event.target.closest('[data-style]');
    if (style) {
      state.launch.preset = style.dataset.style;
      applyStyle(STYLES[state.launch.preset]);
      renderLauncher();
      return;
    }
    const module = event.target.closest('[data-module]');
    if (module) {
      const name = module.dataset.module;
      if (state.launch.modules.has(name)) state.launch.modules.delete(name);
      else state.launch.modules.add(name);
      renderLauncher();
      return;
    }
    const preset = event.target.closest('[data-module-preset]');
    if (preset) {
      const kind = preset.dataset.modulePreset;
      const sets = {
        full: MODULES,
        capture: ['overview', 'cameras', 'capture', 'data', 'settings'],
        analysis: ['overview', 'calibration', 'viewer3d', 'data', 'settings'],
      };
      state.launch.modules = new Set(sets[kind] || MODULES);
      renderLauncher();
      return;
    }
    const goto = event.target.closest('[data-goto]');
    if (goto) { navigate(goto.dataset.goto); return; }
    const pair = event.target.closest('[data-pair]');
    if (pair) {
      state.calib.pair = pair.dataset.pair;
      renderCalibration();
      void refreshChecks('calibrate-stereo', calibParams());
      return;
    }
    const bindRole = event.target.closest('[data-bind-role]');
    if (bindRole) {
      void bindCamera(bindRole.dataset.bindRole, bindRole.dataset.bindValue);
      return;
    }
    if (event.target.closest('#record-check')) { void refreshChecks('record-stereo', recordParams()); return; }
    if (event.target.closest('#record-start')) {
      void startTask('record-stereo', recordParams(), 'capture', t('recordTitle')); return;
    }
    if (event.target.closest('#record-stop') || event.target.closest('#cal-stop')) { void stopTask(); return; }
    if (event.target.closest('#cal-check')) { void refreshChecks('calibrate-stereo', calibParams()); return; }
    if (event.target.closest('#cal-start')) {
      void startTask('calibrate-stereo', calibParams(), 'calibration', t('calibrateTitle')); return;
    }
    if (event.target.closest('#traj-load')) {
      const select = $('#traj-session');
      if (select && select.value) {
        state.trajSession = select.value;
        void loadTrajectory(select.value);
      }
      return;
    }
    if (event.target.closest('#traj-rebuild')) {
      if (!state.trajSession) return;
      void startTask('reconstruct', { session: state.trajSession }, 'viewer3d', t('rebuildTitle'))
        .then((data) => { if (data) toast(t('tdRebuildStarted')); });
      return;
    }
    if (event.target.closest('#settings-launcher')) { openLauncher(); return; }
    if (event.target.closest('#settings-mode')) {
      setMode(state.mode === 'developer' ? 'user' : 'developer'); return;
    }
  });
  document.addEventListener('input', (event) => {
    const map = {
      'rec-label': ['record', 'label'], 'rec-duration': ['record', 'duration'],
      'rec-fps': ['record', 'fps'], 'rec-width': ['record', 'width'],
      'rec-height': ['record', 'height'], 'cal-cols': ['calib', 'cols'],
      'cal-rows': ['calib', 'rows'], 'cal-square': ['calib', 'square'],
    };
    const hit = map[event.target.id];
    if (hit) {
      state[hit[0]][hit[1]] = event.target.value;
      if (hit[0] === 'record' && hit[1] !== 'label') {
        schedulePreflight('record-stereo', recordParams);
      } else if (hit[0] === 'calib') {
        schedulePreflight('calibrate-stereo', calibParams);
      }
      return;
    }
    if (event.target.id === 'stage-filter-capture' || event.target.id === 'stage-filter-data') {
      const panel = event.target.closest('.panel');
      const old = panel && panel.querySelector('.data-table, .empty-line');
      if (!old) return;
      const wrapper = document.createElement('div');
      wrapper.innerHTML = sessionTable(event.target.value);
      if (wrapper.firstElementChild) old.replaceWith(wrapper.firstElementChild);
    }
  });
  document.addEventListener('change', (event) => {
    if (event.target.id === 'cal-force') {
      state.calib.force = event.target.checked;
      void refreshChecks('calibrate-stereo', calibParams());
    }
    if (event.target.id === 'traj-session') {
      state.trajSession = event.target.value;
      void loadTrajectory(event.target.value);
    }
  });
  const canvas = () => $('#cloud');
  let drag = null;
  document.addEventListener('mousedown', (event) => {
    if (event.target.id !== 'cloud') return;
    drag = { x: event.clientX, y: event.clientY };
  });
  document.addEventListener('mousemove', (event) => {
    if (!drag) return;
    state.view.yaw += (event.clientX - drag.x) * 0.01;
    state.view.pitch = Math.max(-1.4, Math.min(1.4,
      state.view.pitch - (event.clientY - drag.y) * 0.008));
    drag = { x: event.clientX, y: event.clientY };
    drawCloud();
  });
  document.addEventListener('mouseup', () => { drag = null; });
  document.addEventListener('wheel', (event) => {
    if (event.target.id !== 'cloud') return;
    event.preventDefault();
    state.view.zoom = Math.max(0.35, Math.min(3.2, state.view.zoom * (event.deltaY > 0 ? 0.92 : 1.08)));
    drawCloud();
  }, { passive: false });
  window.addEventListener('resize', () => drawCloud());
  if (canvas()) new ResizeObserver(() => drawCloud()).observe(canvas());
}

function startClock() {
  const paint = () => {
    $('#clock').textContent = new Date().toLocaleTimeString('en-GB', { hour12: false });
  };
  paint();
  setInterval(paint, 1000);
}

// ---------- 烟雾测试 ----------
function smokeWait(ms) { return new Promise((resolve) => setTimeout(resolve, ms)); }

async function waitUntil(predicate, timeout = 5000) {
  const deadline = Date.now() + timeout;
  while (Date.now() < deadline) {
    if (predicate()) return true;
    await smokeWait(60);
  }
  return false;
}

async function runSmoke() {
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

  // 启动器：样式预设 + 功能组合真的能改界面
  openLauncher();
  check('启动器列出 4 种样式', $$('#style-grid .style-card').length === 4);
  check('启动器列出 8 个功能模块', $$('#module-grid .module-chip').length === 8);
  click('[data-style="contrast"]');
  check('切换样式预设即时生效',
    $('#app').dataset.accent === 'amber' && $('#app').dataset.density === 'compact');
  click('[data-module="data"]');
  click('#launcher-enter');
  await waitUntil(() => $('#launcher').hidden === true);
  check('关闭功能模块后导航隐藏',
    $('.nav-item[data-nav="data"]').hidden === true
    && !$('.page[data-page="data"]').classList.contains('active'));
  openLauncher();
  click('[data-module="data"]');
  click('#launcher-enter');
  await waitUntil(() => $('#launcher').hidden === true);
  check('重新启用模块后导航恢复',
    $('.nav-item[data-nav="data"]').hidden === false);
  click('[data-style="industrial"]');

  // 相机：真实枚举 + 绑定入口
  await loadCameras();
  check('相机页显示真实设备',
    !!state.cameras && Array.isArray(state.cameras.devices)
    && $$('.device-row').length === state.cameras.devices.length);
  check('每台设备都有绑定按钮',
    $$('.device-row [data-bind-role="left"]').length === state.cameras.devices.length);
  click('.nav-item[data-nav="cameras"]');
  check('侧栏导航切到相机页',
    $('.page[data-page="cameras"]').classList.contains('active'));

  // 标定图像对
  await loadPairs();
  check('标定页读到真实图像对',
    !!state.pairs && state.pairs.total > 0 && $$('.pair-row').length > 0);

  // 录制预检：没有绑定相机时必须明确挡住，而不是假装能录
  const pre = await call('preflight', { action: 'record-stereo', params: recordParams() });
  check('录制预检返回结构化结论',
    pre.ok && pre.data && Array.isArray(pre.data.checks) && pre.data.checks.length >= 2);
  const boundCount = state.data.status ? state.data.status.camera_roles.length : 0;
  check('录制预检与相机绑定状态一致',
    pre.ok && pre.data && pre.data.checks.some((item) =>
      item.id === 'cameras-bound' && item.ok === (boundCount >= 2)));

  // 3D：真实 traj3d.json → 真实点云画布
  navigate('viewer3d');
  const sessions = state.data.sessions && state.data.sessions.items ? state.data.sessions.items : [];
  const withTraj = sessions.filter((item) => item.has_traj3d)
    .sort((a, b) => (Number(b.traj_points) || 0) - (Number(a.traj_points) || 0))[0];
  if (withTraj) await loadTrajectory(withTraj.rel);
  check('3D 页加载真实 traj3d.json',
    !!state.traj && state.traj.present === true
    && Array.isArray(state.traj.points) && state.traj.points.length > 100);
  const canvas = $('#cloud');
  check('3D 画布有尺寸并完成绘制',
    !!canvas && canvas.width > 100 && canvas.height > 100);
  check('3D 统计显示真实匹配帧',
    !!state.traj && state.traj.meta && Number(state.traj.meta.n_matched) > 0);

  // 其它既有交互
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
  const themeBefore = $('#app').dataset.theme;
  click('#top-theme');
  check('顶栏切换主题生效', $('#app').dataset.theme !== themeBefore);
  click('#top-theme');
  click('.nav-item[data-nav="overview"]');
  check('可回到总览页', $('.page[data-page="overview"]').classList.contains('active'));
  navigate('viewer3d');
  drawCloud();
  $('#toast').classList.remove('show');

  window.__SMOKE__ = {
    done: true,
    ok: results.every((entry) => entry[1]),
    results,
    lang: state.lang,
    mode: state.mode,
    theme: $('#app').dataset.theme,
    preset: state.profile.preset,
    modules: state.profile.modules.length,
    sessions: state.data.sessions ? state.data.sessions.total : -1,
    cameras: state.cameras ? state.cameras.devices.length : -1,
    pairs: state.pairs ? state.pairs.total : -1,
    points: state.traj ? state.traj.points.length : -1,
    trajSession: state.trajSession,
    trajTotal: state.traj ? state.traj.total_points : -1,
    trajKeys: state.traj ? Object.keys(state.traj) : [],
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
    try {
      const profile = await window.shell.getProfile();
      if (profile) {
        const preset = STYLES[profile.preset] ? profile.preset : 'industrial';
        state.profile = { preset, modules: profile.modules || [...MODULES] };
      }
    } catch {
      // 读不到偏好就用默认组合
    }
  }
  applyProfile(state.profile);
  bind();
  applyI18n();
  navigate('overview');
  startClock();

  const params = new URLSearchParams(location.search);
  const smoke = params.has('smoke');
  const startPage = params.get('page');
  if (smoke || (startPage && NAV_KEYS[startPage])) {
    // 自动化 / 单页截图：跳过启动器，直接把数据与目标页准备好。
    state.booted = true;
    state.launcherMandatory = false;
    $('#launcher').hidden = true;
    await loadAll(true, false);
    // 先切页再拉相机 / 标定对：相机枚举本机实测 ~3s，不该让页面停在总览等它。
    navigate(startPage && NAV_KEYS[startPage] ? startPage : 'overview');
    void loadDiagnostics();
    await Promise.all([loadCameras(), loadPairs()]);
    if (smoke) setTimeout(() => { void runSmoke(); }, 150);
    return;
  }
  openLauncher();
}

init().catch((error) => {
  // 初始化失败时至少留一条可查的记录；界面本身保持当前布局，不白屏。
  console.error('workspace init failed', error);
});
