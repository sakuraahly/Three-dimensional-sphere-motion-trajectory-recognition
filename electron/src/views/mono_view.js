'use strict';

// 模块化视图：单目工作台（Mono Workbench）
// - 误差预算（mono.error_budget + 本地解析兜底）
// - 内参标定 / 加载 / 会话（calib.mono.start、mono.capture.start、mono.calib.load、mono.sessions.list）
// - 录制（mono.record.start，含 CLI 预检兜底）
// - 工具（mono.focal_estimate.start、mono.color_calib.start、mono.video.analyze、mono.realtime.start）
//
// CSP：index.html 的 style-src 'self' 禁止内联样式。本文件只靠 styles.css 的
// class 与 [hidden] / .is-hidden 控制外观，不写任何内联样式或逐元素样式赋值。
// 挂载到 window.Views.mono，由 app.js 路由与语言切换驱动。

(function () {
  window.Views = window.Views || {};

  const I18N = {
    'zh-CN': {
      ebTitle: '单目测距误差预算计算器',
      ebSub: '基于 Z = f·D/(2r) 误差传播，实时评估球径、焦距与像素半径噪声对深度精度的影响',
      fieldDiameter: '球体直径 D (mm)', fieldFx: '焦距 fx (px)', fieldDist: '测量距离 Z (m)',
      fieldNoise: '半径噪声 σ_r (px)', btnCalc: '重新计算',
      kpiTotalErr: '总深度误差 (RSS)', kpiRelErr: '相对误差', kpiRadiusPx: '成像半径 r',
      breakdownTitle: '误差分量拆解', compRadius: '半径提取噪声 (σ_r)',
      compFocal: '焦距标定误差 (Δf/f)', compDiameter: '球径测量误差 (ΔD)', compBias: '半径系统偏差',
      sourceDaemon: 'DAEMON · 实时计算', sourceLocal: 'LOCAL · 解析估算',
      ebInvalid: '请输入合法正数（球径、焦距、距离需 > 0，噪声 ≥ 0）',
      calTitle: '单目内参标定',
      calSub: '多姿态棋盘图 → 带质量判定的内参 JSON；也可直接采集、加载已有内参或查看历史会话',
      fieldImgDir: '棋盘图像目录', phImgDir: '选择包含多姿态棋盘图的文件夹…',
      fieldRole: '相机角色', fieldCols: '棋盘列数（内角点）', fieldRows: '棋盘行数（内角点）',
      fieldSquare: '方格边长 (mm)', fieldOutput: '输出路径', phOutput: 'config/mono_calibration.json',
      btnBrowseDir: '浏览目录…', btnBrowseFile: '浏览…', btnStartCal: '开始内参解算',
      btnCapture: '拍标定图', btnLoadCal: '加载单目内参 JSON…', btnRefresh: '刷新',
      btnStarting: '正在启动…', btnOpenConsole: '查看任务日志',
      pickImgDirTitle: '选择单目棋盘图像目录', pickOutTitle: '选择单目内参输出路径',
      pickCalTitle: '选择单目内参 JSON',
      errDirRequired: '请先选择棋盘图像目录', errBoardInvalid: '棋盘列数、行数和方格边长必须是合法正数',
      taskStarted: '任务已启动', taskFailed: '启动失败', taskKeyLabel: '任务标识',
      calStatus: '内参状态', calOk: '内参已加载', calWarn: '未加载内参（焦距按视场估算）',
      calErr: '内参读取失败', calFx: 'fx', calRms: 'RMS',
      fieldTarget: '目标张数', wideAngle: '广角镜头（8 参数畸变）', fixPP: '固定主点（图像中心）',
      forceSave: '强制采用标定结果', advCal: '高级：棋盘 / 镜头模型', sessionsTitle: '单目标定会话',
      noSessions: '（暂无会话）',
      recTitle: '单目录制', recSub: '一台相机录原图；录制参数与实时/离线分析共用同一份球径与检测设置',
      fieldCamera: '相机设备', fieldViewRole: '相机角色', fieldDuration: '录制时长 (s)',
      fieldContainer: '视频容器', fieldWidth: '宽', fieldHeight: '高', fieldFps: '帧率',
      fieldExposure: '曝光 (µs)', highSpeed: '高速档（须按该档重标）',
      btnRecStart: '开始录制', btnRecStop: '停止录制', btnPreflight: '录制预检',
      preflightOk: '预检通过', preflightFail: '预检未通过', preflightHint: '查看任务控制台了解详情',
      toolTitle: '分析与工具', toolSub: '单点焦距估计 / 颜色标定 / 离线视频分析 / 实时单目跟踪',
      fieldToolDiameter: '球直径 (mm)', fieldDistanceMm: '已知距离 (mm)', fieldMethod: '检测方法',
      fieldAnalyzeSession: '会话或视频路径', btnFocal: '单点焦距估计', btnColor: '球体颜色标定',
      btnAnalyze: '离线视频分析', btnRealtime: '实时单目跟踪',
      taskBanner: '最近任务', noTask: '还没有启动任务',
      diagTitle: '标定质量与不确定度诊断',
      diagSub: '读取当前单目内参事实、畸变模型与设备绑定状态（system.state / mono.calib.load）',
      btnDiagRefresh: '刷新诊断',
      diagFx: 'fx', diagFy: 'fy', diagRmsPx: 'RMS (px)', diagImageSize: '图像尺寸',
      diagDistortion: '畸变模型', diagGrade: '质量档位', diagDeviceBind: '设备绑定',
      diagDist5: '5 参数（k1,k2,p1,p2,k3）',
      diagDist8: '8 参数（有理模型 k1,k2,p1,p2,k3,k4,k5,k6）',
      diagBound: '已绑定', diagUnbound: '无设备标识',
      diagUnverifiable: '无法核对（当前相机未读）', diagMismatch: '与当前设备不一致',
      diagUserAdopted: '用户强制采用（已保留原始告警）',
      diagOriginalVerdict: '原始判定', diagWarnings: '原始告警（已保留）',
      diagNoData: '尚未读取到内参数据，点「刷新诊断」重试', diagLoading: '正在读取诊断…',
    },
    'en-US': {
      ebTitle: 'Mono Depth Error Budget Calculator',
      ebSub: 'Analytical error propagation for Z = f·D/(2r) across sphere diameter, focal length and radius noise',
      fieldDiameter: 'Sphere diameter D (mm)', fieldFx: 'Focal length fx (px)', fieldDist: 'Target distance Z (m)',
      fieldNoise: 'Radius noise σ_r (px)', btnCalc: 'Recalculate',
      kpiTotalErr: 'Total Z Error (RSS)', kpiRelErr: 'Relative Error', kpiRadiusPx: 'Image Radius r',
      breakdownTitle: 'Error Component Breakdown', compRadius: 'Radius noise (σ_r)',
      compFocal: 'Focal calibration (Δf/f)', compDiameter: 'Diameter uncertainty (ΔD)', compBias: 'Systematic radius bias',
      sourceDaemon: 'DAEMON · LIVE', sourceLocal: 'LOCAL · ANALYTICAL',
      ebInvalid: 'Enter valid positive numbers (D, fx, Z > 0, noise ≥ 0)',
      calTitle: 'Mono Intrinsics Calibration',
      calSub: 'Multi-pose chessboard images → intrinsics JSON with a quality verdict; capture, load or browse sessions',
      fieldImgDir: 'Chessboard image folder', phImgDir: 'Select folder with multi-pose chessboard images…',
      fieldRole: 'Camera role', fieldCols: 'Board cols (inner corners)', fieldRows: 'Board rows (inner corners)',
      fieldSquare: 'Square size (mm)', fieldOutput: 'Output path', phOutput: 'config/mono_calibration.json',
      btnBrowseDir: 'Browse Folder…', btnBrowseFile: 'Browse…', btnStartCal: 'Solve intrinsics',
      btnCapture: 'Capture board', btnLoadCal: 'Load mono intrinsics JSON…', btnRefresh: 'Refresh',
      btnStarting: 'Starting…', btnOpenConsole: 'Open Task Console',
      pickImgDirTitle: 'Select Mono Calibration Image Folder', pickOutTitle: 'Select Mono Intrinsics Output Path',
      pickCalTitle: 'Select mono intrinsics JSON',
      errDirRequired: 'Image folder is required', errBoardInvalid: 'Board cols, rows and square size must be valid positive numbers',
      taskStarted: 'Task started', taskFailed: 'Failed to start', taskKeyLabel: 'Task key',
      calStatus: 'Intrinsics', calOk: 'Intrinsics loaded', calWarn: 'No intrinsics (FOV estimate only)',
      calErr: 'Intrinsics read failed', calFx: 'fx', calRms: 'RMS',
      fieldTarget: 'Target frames', wideAngle: 'Wide lens (8-parameter distortion)', fixPP: 'Fix principal point (image centre)',
      forceSave: 'Force-accept calibration', advCal: 'Advanced: board / lens model', sessionsTitle: 'Mono calibration sessions',
      noSessions: '(none)',
      recTitle: 'Mono recording', recSub: 'One camera records raw frames; one sphere diameter shared by analysis tools',
      fieldCamera: 'Camera device', fieldViewRole: 'Camera role', fieldDuration: 'Duration (s)',
      fieldContainer: 'Container', fieldWidth: 'Width', fieldHeight: 'Height', fieldFps: 'FPS',
      fieldExposure: 'Exposure (µs)', highSpeed: 'High-speed preset (recalibrate at this preset)',
      btnRecStart: 'Start recording', btnRecStop: 'Stop recording', btnPreflight: 'Preflight',
      preflightOk: 'Preflight passed', preflightFail: 'Preflight failed', preflightHint: 'See task console for details',
      toolTitle: 'Analysis & tools', toolSub: 'Single-point focal / colour calibration / offline analysis / realtime tracking',
      fieldToolDiameter: 'Sphere diameter (mm)', fieldDistanceMm: 'Known distance (mm)', fieldMethod: 'Detector',
      fieldAnalyzeSession: 'Session or video path', btnFocal: 'Single-point focal estimate', btnColor: 'Colour calibration',
      btnAnalyze: 'Analyse offline video', btnRealtime: 'Realtime mono tracking',
      taskBanner: 'Latest task', noTask: 'No task started yet',
      diagTitle: 'Calibration quality & uncertainty',
      diagSub: 'Live mono intrinsics facts, distortion model and device binding (system.state / mono.calib.load)',
      btnDiagRefresh: 'Refresh diagnostics',
      diagFx: 'fx', diagFy: 'fy', diagRmsPx: 'RMS (px)', diagImageSize: 'Image size',
      diagDistortion: 'Distortion model', diagGrade: 'Grade', diagDeviceBind: 'Device binding',
      diagDist5: '5 coefficients (k1,k2,p1,p2,k3)',
      diagDist8: '8 coefficients (rational k1..k6)',
      diagBound: 'Bound', diagUnbound: 'No device identity',
      diagUnverifiable: 'Unverifiable (camera not read)', diagMismatch: 'Differs from current camera',
      diagUserAdopted: 'User-adopted (original warnings preserved)',
      diagOriginalVerdict: 'Original verdict', diagWarnings: 'Original warnings (preserved)',
      diagNoData: 'No intrinsics yet — press "Refresh diagnostics"', diagLoading: 'Loading diagnostics…',
    },
  };

  let hostCtx = null;
  let boundRoot = null;
  let calcTimer = null;
  // 单目页所有读型 RPC（system.state / prefs.get / mono.calib.load /
  // camera.list / mono.sessions.list）共用代次：切页后旧响应不得回写状态。
  let loadGeneration = 0;
  const CAMERA_CACHE = { devices: [], roles: ['main', 'left', 'right'] };

  const viewState = {
    budget: { diameter_mm: '40', fx_px: '1200', distance_m: '0.6', radius_noise_px: '0.5' },
    budgetResult: null,
    budgetSource: 'local',
    budgetError: '',
    budgetLoading: false,
    calib: {
      image_dir: '', role: 'main', cols: '8', rows: '5', square_mm: '25',
      output: 'config/mono_calibration.json', target: '15',
      wide_angle: false, fix_principal_point: false, force_save: false,
    },
    calibStatus: { kind: 'idle', text: '' },
    calibError: '',
    calibTask: null,
    sessions: [],
    sessionsError: '',
    capture: {
      camera: 'main', role: 'main', duration: '10', container: 'auto',
      width: '', height: '', fps: '', exposure_us: '', high_speed: false,
    },
    preflight: null,
    tools: {
      diameter_mm: '', distance_mm: '1000', method: 'color', preset: '',
      session: '', video: '',
    },
    busy: '',
    actionError: '',
    task: null,
    stopping: false,
    diag: { loading: false, state: null, load: null },
  };

  function lang() {
    return (hostCtx && hostCtx.getLang && hostCtx.getLang()) || 'zh-CN';
  }

  function tr(key) {
    const l = lang();
    return (I18N[l] && I18N[l][key]) || I18N['en-US'][key] || key;
  }

  function esc(value) {
    return String(value ?? '').replace(/[&<>"']/g, (ch) => (
      { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[ch]
    ));
  }

  function toast(msg) {
    if (hostCtx && hostCtx.toast) hostCtx.toast(msg);
  }

  function extractError(res, fallback) {
    if (!res) return fallback || 'Unknown error';
    const err = res.error;
    let msg = '';
    if (typeof err === 'string') msg = err;
    else if (err && typeof err === 'object') msg = err.message || err.code || '';
    const hint = res.hint ? ` (${res.hint})` : '';
    return (msg || fallback || 'Request failed') + hint;
  }

  function isMethodMissing(res) {
    const code = res && (res.code || (res.error && res.error.code));
    return code === 'METHOD_NOT_FOUND' || /method not found/i.test(String(res && res.error || ''));
  }

  async function daemonCall(method, params) {
    if (!window.shell || !window.shell.daemonCall) {
      return { ok: false, code: 'DAEMON_UNAVAILABLE', error: 'daemon_v1 bridge unavailable' };
    }
    try {
      const res = await window.shell.daemonCall(method, params || {});
      if (hostCtx && hostCtx.onDaemonActivity) hostCtx.onDaemonActivity(!!(res && res.ok));
      return res;
    } catch (error) {
      return { ok: false, code: 'DAEMON_UNAVAILABLE', error: String(error && error.message || error) };
    }
  }

  // 只读命令桥（与 app.js 的 preflight 同一条路）。daemon 不可用时用它兜底。
  async function shellCall(command, args) {
    if (!window.shell || !window.shell.call) {
      return { ok: false, error: 'shell bridge unavailable' };
    }
    try {
      const res = await window.shell.call(command, args || {});
      return res && typeof res === 'object' ? res : { ok: false, error: 'empty bridge response' };
    } catch (error) {
      return { ok: false, error: String(error && error.message || error) };
    }
  }

  function setField(path, value) {
    const parts = String(path).split('.');
    let obj = viewState;
    for (let i = 0; i < parts.length - 1; i += 1) {
      if (!obj[parts[i]]) obj[parts[i]] = {};
      obj = obj[parts[i]];
    }
    obj[parts[parts.length - 1]] = value;
  }

  // ---- S5.5-A：与 Tk 共用 config/gui_state.json 的 UI 偏好 ----
  // 键名照抄 Tk MonoWindow：棋盘用共享 board.*，其余用 mono.*。
  // 这里只做脏值防抖写回；daemon / 桥不可用一律软回落，离线界面照常渲染。
  const MONO_PREF_KEYS = {
    'calib.cols': 'board.cols',
    'calib.rows': 'board.rows',
    'calib.square_mm': 'board.square_mm',
    'calib.target': 'mono.target',
    'calib.wide_angle': 'mono.wide_angle',
    'calib.fix_principal_point': 'mono.fix_principal_point',
    'capture.container': 'mono.container',
  };
  const CONTAINERS = ['auto', 'mp4', 'mkv', 'avi'];
  let prefsLoaded = false;
  let prefsTimer = null;
  const prefsPending = {};

  function prefBool(value, fallback) {
    if (typeof value === 'boolean') return value;
    if (typeof value === 'number') return value !== 0;
    if (typeof value === 'string') {
      const s = value.trim().toLowerCase();
      if (s === '1' || s === 'true' || s === 'yes') return true;
      if (s === '0' || s === 'false' || s === 'no') return false;
    }
    return fallback;
  }

  function prefNumber(value) {
    if (value === undefined || value === null || value === '') return null;
    const n = Number(value);
    return Number.isFinite(n) ? n : null;
  }

  function schedulePrefsFlush() {
    clearTimeout(prefsTimer);
    prefsTimer = setTimeout(() => { void flushPrefs(); }, 350);
  }

  async function flushPrefs() {
    const keys = Object.keys(prefsPending);
    if (!keys.length) return;
    const values = { ...prefsPending };
    for (const key of keys) delete prefsPending[key];
    // 软写回：daemon 不在时静默放弃持久化，不打断用户正在做的事。
    await daemonCall('prefs.set', { values });
  }

  function queuePref(field, value) {
    const key = MONO_PREF_KEYS[field];
    if (!key) return;
    prefsPending[key] = value;
    if (prefsLoaded) schedulePrefsFlush();   // 否则等 loadPrefs 成功后再写
  }

  async function loadPrefs() {
    if (prefsLoaded) return;
    const gen = loadGeneration;
    const res = await daemonCall('prefs.get', {});
    if (gen !== loadGeneration) return;
    if (!res || !res.ok || !res.data || typeof res.data.values !== 'object') return;
    const v = res.data.values || {};
    const c = viewState.calib;
    const cap = viewState.capture;
    const cols = prefNumber(v['board.cols']);
    const rows = prefNumber(v['board.rows']);
    const square = prefNumber(v['board.square_mm']);
    const target = prefNumber(v['mono.target']);
    if (cols !== null && Number.isInteger(cols) && cols >= 2 && cols <= 40) c.cols = String(cols);
    if (rows !== null && Number.isInteger(rows) && rows >= 2 && rows <= 40) c.rows = String(rows);
    if (square !== null && square > 0) c.square_mm = String(square);
    if (target !== null && target >= 1) c.target = String(Math.floor(target));
    c.wide_angle = prefBool(v['mono.wide_angle'], c.wide_angle);
    c.fix_principal_point = prefBool(v['mono.fix_principal_point'], c.fix_principal_point);
    if (typeof v['mono.container'] === 'string'
      && CONTAINERS.includes(v['mono.container'])) cap.container = v['mono.container'];
    prefsLoaded = true;
    if (Object.keys(prefsPending).length) schedulePrefsFlush();
    render();
  }

  function localErrorBudget(diameterMm, fxPx, distanceM, radiusNoisePx) {
    const zMm = distanceM * 1000.0;
    const radiusPx = (fxPx * diameterMm) / (2.0 * zMm);
    const radiusNoiseMm = radiusPx > 0 ? zMm * (radiusNoisePx / radiusPx) : 0;
    const focalMm = zMm * 0.01;      // 1% typical mono fx calibration uncertainty
    const diameterErrMm = zMm * (0.2 / diameterMm); // 0.2 mm caliper tolerance
    const totalErrMm = Math.hypot(radiusNoiseMm, focalMm, diameterErrMm);
    const relErrPct = zMm > 0 ? (totalErrMm / zMm) * 100.0 : 0;
    return {
      distance_m: distanceM, z_mm: zMm, radius_px: radiusPx,
      total_err_mm: totalErrMm, rel_err_pct: relErrPct,
      breakdown: { radius_noise_mm: radiusNoiseMm, focal_mm: focalMm, diameter_mm: diameterErrMm },
    };
  }

  function normalizeBudgetData(raw, fallbackParams) {
    const zMm = Number(raw.z_mm ?? (fallbackParams.distance_m * 1000));
    const radiusPx = Number(
      raw.radius_px ?? raw.r_px ?? ((fallbackParams.fx_px * fallbackParams.diameter_mm) / (2 * zMm))
    );
    const totalErrMm = Number(
      raw.total_err_mm ?? raw.sigma_z_total_mm ?? raw.total_z_err_mm ?? raw.z_err_mm ?? raw.rss_mm ?? 0
    );
    const relErrPct = Number(
      raw.rel_err_pct ?? raw.rel_error_pct ?? raw.relative_pct ?? (zMm > 0 ? (totalErrMm / zMm) * 100 : 0)
    );
    const bd = raw.breakdown && typeof raw.breakdown === 'object' ? raw.breakdown : {};
    return {
      distance_m: Number(raw.distance_m ?? fallbackParams.distance_m),
      z_mm: zMm, radius_px: radiusPx, total_err_mm: totalErrMm, rel_err_pct: relErrPct,
      breakdown: {
        radius_noise_mm: Number(bd.radius_noise_mm ?? raw.sigma_z_radius_mm ?? raw.radius_err_mm ?? raw.dr_mm ?? 0),
        focal_mm: Number(bd.focal_mm ?? raw.sigma_z_focal_mm ?? raw.focal_err_mm ?? raw.df_mm ?? 0),
        diameter_mm: Number(bd.diameter_mm ?? raw.sigma_z_diam_mm ?? raw.diameter_err_mm ?? raw.dD_mm ?? 0),
        bias_mm: Number(bd.bias_mm ?? raw.bias_err_mm ?? 0),
      },
    };
  }

  async function computeErrorBudget() {
    const gen = loadGeneration;
    const diameterMm = Number(viewState.budget.diameter_mm);
    const fxPx = Number(viewState.budget.fx_px);
    const distanceM = Number(viewState.budget.distance_m);
    const radiusNoisePx = Number(viewState.budget.radius_noise_px);

    if (!Number.isFinite(diameterMm) || diameterMm <= 0
      || !Number.isFinite(fxPx) || fxPx <= 0
      || !Number.isFinite(distanceM) || distanceM <= 0
      || !Number.isFinite(radiusNoisePx) || radiusNoisePx < 0) {
      viewState.budgetError = tr('ebInvalid');
      viewState.budgetResult = null;
      paintBudgetOutput();
      return;
    }

    viewState.budgetError = '';
    viewState.budgetLoading = true;
    const params = {
      diameter_mm: diameterMm, fx_px: fxPx, distance_m: distanceM, radius_noise_px: radiusNoisePx,
    };
    const res = await daemonCall('mono.error_budget', params);
    if (gen !== loadGeneration) return;
    viewState.budgetLoading = false;
    if (res && res.ok && res.data) {
      viewState.budgetResult = normalizeBudgetData(res.data, params);
      viewState.budgetSource = 'daemon';
    } else {
      viewState.budgetResult = localErrorBudget(diameterMm, fxPx, distanceM, radiusNoisePx);
      viewState.budgetSource = 'local';
    }
    paintBudgetOutput();
  }

  function scheduleCalc() {
    clearTimeout(calcTimer);
    calcTimer = setTimeout(() => { void computeErrorBudget(); }, 180);
  }

  function renderBudgetOutputHtml() {
    if (viewState.budgetError) {
      return `<div class="form-error"><svg><use href="#i-warn"/></svg><span>${esc(viewState.budgetError)}</span></div>`;
    }
    const r = viewState.budgetResult;
    if (!r) return `<div class="empty-line">…</div>`;
    const bd = r.breakdown || {};
    const items = [
      { key: 'compRadius', val: bd.radius_noise_mm || 0 },
      { key: 'compFocal', val: bd.focal_mm || 0 },
      { key: 'compDiameter', val: bd.diameter_mm || 0 },
    ];
    if ((bd.bias_mm || 0) > 0) items.push({ key: 'compBias', val: bd.bias_mm });
    const maxVal = Math.max(...items.map((it) => it.val), r.total_err_mm, 1e-6);
    const sumSq = items.reduce((acc, it) => acc + it.val * it.val, 0) || 1;

    // <progress> 原生元素按 max/value 显示比例 —— 不写任何内联样式。
    const barsHtml = items.map((it) => {
      const widthPct = Math.max(2, Math.min(100, (it.val / maxVal) * 100));
      const sharePct = ((it.val * it.val) / sumSq) * 100;
      return `<div class="eb-bar-row">
        <div class="eb-bar-head">
          <span>${esc(tr(it.key))}</span>
          <span class="mono">${it.val.toFixed(2)} mm <small>(${sharePct.toFixed(0)}%)</small></span>
        </div>
        <div class="eb-bar-track"><progress class="eb-bar-fill" max="100" value="${widthPct.toFixed(1)}" aria-label="${esc(tr(it.key))}"></progress></div>
      </div>`;
    }).join('');

    const relClass = r.rel_err_pct > 5 ? 'bad' : r.rel_err_pct > 2 ? 'warn' : 'good';

    return `<div class="mono-eb-kpis">
      <div class="eb-kpi"><span>${esc(tr('kpiTotalErr'))}</span>
        <strong class="mono ${relClass}">±${r.total_err_mm.toFixed(2)} mm</strong></div>
      <div class="eb-kpi"><span>${esc(tr('kpiRelErr'))}</span>
        <strong class="mono ${relClass}">${r.rel_err_pct.toFixed(2)}%</strong></div>
      <div class="eb-kpi"><span>${esc(tr('kpiRadiusPx'))}</span>
        <strong class="mono">${r.radius_px.toFixed(1)} px</strong></div>
    </div>
    <div class="mono-eb-bars">
      <div class="eb-bars-title">
        <span>${esc(tr('breakdownTitle'))}</span>
        <span class="panel-tag">${esc(viewState.budgetSource === 'daemon' ? tr('sourceDaemon') : tr('sourceLocal'))}</span>
      </div>
      ${barsHtml}
    </div>`;
  }

  function paintBudgetOutput() {
    const host = document.querySelector('#mono-eb-output');
    if (host) host.innerHTML = renderBudgetOutputHtml();
  }

  function statusBadge() {
    const s = viewState.calibStatus;
    if (s.kind === 'ok') return `<span class="badge-ok">${esc(s.text || tr('calOk'))}</span>`;
    if (s.kind === 'err') return `<span class="badge-err">${esc(s.text || tr('calErr'))}</span>`;
    if (s.kind === 'warn') return `<span class="badge-warn">${esc(s.text || tr('calWarn'))}</span>`;
    return `<span class="badge-warn">${esc(s.text || tr('calWarn'))}</span>`;
  }

  function taskBannerHtml() {
    const t = viewState.task;
    if (!t) return `<div class="cam-note" role="status">${esc(tr('noTask'))}</div>`;
    return `<div class="d90-status-banner">
      <div class="d90-status-info">
        <span class="pill running">${esc(t.label || tr('taskBanner'))}</span>
        <strong class="mono">${esc(tr('taskKeyLabel'))}: ${esc(t.key)}</strong>
        <small class="mono">${esc(t.startedAt)}${t.log ? ` · ${esc(t.log)}` : ''}</small>
      </div>
      <button class="btn small" id="mono-cal-console" type="button">
        <svg><use href="#i-terminal"/></svg><span>${esc(tr('btnOpenConsole'))}</span>
      </button>
    </div>`;
  }

  async function browsePath(options, field) {
    if (!window.shell || !window.shell.openFile) {
      toast('Dialog bridge unavailable');
      return;
    }
    const res = await window.shell.openFile(options);
    if (!res || res.canceled) return;
    setField(field, res.relPath || res.path || '');
    render();
  }

  function browseCalibDir() {
    return browsePath({
      title: tr('pickImgDirTitle'), defaultPath: viewState.calib.image_dir || 'data', directory: true,
    }, 'calib.image_dir');
  }

  function browseCalibOutput() {
    return browsePath({
      title: tr('pickOutTitle'), defaultPath: viewState.calib.output || 'config',
      filters: [{ name: 'JSON (*.json)', extensions: ['json'] }],
    }, 'calib.output');
  }

  async function refreshCalibStatus(pathOverride) {
    const gen = loadGeneration;
    const path = String(pathOverride || viewState.calib.output || '').trim()
      || 'config/mono_calibration.json';
    let res = await daemonCall('mono.calib.load', { path });
    if (gen !== loadGeneration) return;
    if (isMethodMissing(res)) {
      // 兜底：守护进程旧版没有该 RPC 时，用 system.state 只读展示标定概况。
      res = await daemonCall('system.state', {});
      if (gen !== loadGeneration) return;
      const mono = res && res.ok && res.data ? (res.data.mono || {}) : {};
      const info = mono.calibration || mono.intrinsics || {};
      if (mono.calibrated || info.fx) {
        viewState.calibStatus = {
          kind: 'ok', text: `${tr('calOk')}${info.fx ? ` · fx=${Number(info.fx).toFixed(1)}` : ''}`,
        };
      } else {
        viewState.calibStatus = { kind: 'warn', text: tr('calWarn') };
      }
      paintCalibStatus();
      return;
    }
    if (res && res.ok && res.data) {
      const d = res.data;
      const bits = [];
      if (d.fx) bits.push(`fx=${Number(d.fx).toFixed(1)}`);
      if (d.rms_px) bits.push(`RMS=${Number(d.rms_px).toFixed(2)}`);
      viewState.calibStatus = { kind: 'ok', text: `${tr('calOk')}${bits.length ? ` · ${bits.join(' · ')}` : ''}` };
    } else {
      viewState.calibStatus = { kind: 'warn', text: tr('calWarn') };
    }
    paintCalibStatus();
  }

  function paintCalibStatus() {
    const host = document.querySelector('#mono-cal-status');
    if (host) host.innerHTML = statusBadge();
  }

  // ---- S7-B：标定质量与不确定度诊断 ----
  // 只读 system.state / mono.calib.load。字段可能来自顶层、quality 子对象或
  // status.calibration.mono，三处都看一遍；缺字段一律显示「—」，不猜数值。
  function pickValue(obj, keys) {
    if (!obj || typeof obj !== 'object') return undefined;
    const quality = obj.quality && typeof obj.quality === 'object' ? obj.quality : {};
    for (const key of keys) {
      for (const src of [obj, quality]) {
        const value = src && src[key];
        if (value !== undefined && value !== null && value !== '') return value;
      }
    }
    return undefined;
  }

  function pickNumber(obj, keys) {
    const raw = pickValue(obj, keys);
    if (raw === undefined) return null;
    const num = Number(raw);
    return Number.isFinite(num) ? num : null;
  }

  function mergeDefined(base, extra) {
    const out = base && typeof base === 'object' ? { ...base } : {};
    if (extra && typeof extra === 'object') {
      Object.keys(extra).forEach((key) => {
        if (extra[key] !== undefined && extra[key] !== null) out[key] = extra[key];
      });
    }
    return out;
  }

  function monoFacts() {
    const state = viewState.diag.state && typeof viewState.diag.state === 'object'
      ? viewState.diag.state : {};
    const nested = state.status && state.status.calibration && state.status.calibration.mono;
    const direct = state.mono && typeof state.mono === 'object' ? state.mono : {};
    const loaded = viewState.diag.load && typeof viewState.diag.load === 'object'
      ? viewState.diag.load : {};
    return mergeDefined(mergeDefined(nested || {}, direct), loaded);
  }

  function monoDistortionText(facts) {
    const coeffs = pickValue(facts, ['dist', 'D', 'distortion', 'dist_coeffs']);
    if (Array.isArray(coeffs) && coeffs.length >= 8) return tr('diagDist8');
    if (Array.isArray(coeffs) && coeffs.length >= 5) return tr('diagDist5');
    const model = String(pickValue(facts, ['distortion_model', 'dist_model']) ?? '');
    if (/rational|8|k6/i.test(model)) return tr('diagDist8');
    const count = pickNumber(facts, ['n_dist', 'distortion_count']);
    if (count === 8) return tr('diagDist8');
    if (count === 5) return tr('diagDist5');
    return '—';
  }

  function deviceBinding(facts, state) {
    const identity = String(pickValue(facts, ['device_identity', 'camera_identity', 'device_serial']) ?? '').trim();
    if (!identity) return { cls: 'badge-warn', text: tr('diagUnbound') };
    const roles = state && state.camera_roles && typeof state.camera_roles === 'object'
      ? state.camera_roles : {};
    const current = [];
    ['main', 'left', 'right'].forEach((role) => {
      const info = roles[role];
      if (!info || typeof info !== 'object') return;
      ['identity', 'serial', 'serial_number', 'device_id', 'name', 'device'].forEach((key) => {
        if (info[key]) current.push(String(info[key]));
      });
    });
    if (!current.length) return { cls: 'badge-warn', text: tr('diagUnverifiable') };
    return current.join(' ').toLowerCase().includes(identity.toLowerCase())
      ? { cls: 'badge-ok', text: tr('diagBound') }
      : { cls: 'badge-warn', text: tr('diagMismatch') };
  }

  function preservedWarningsHtml(verdict, warnings) {
    const items = Array.isArray(warnings) ? warnings.filter(Boolean).map((w) => String(w)) : [];
    if (!verdict && !items.length) return '';
    return `<div class="diag-warn-box">
      <strong>${esc(tr('diagWarnings'))}</strong>
      ${verdict ? `<p class="mono">${esc(tr('diagOriginalVerdict'))}: ${esc(verdict)}</p>` : ''}
      ${items.length ? `<ul class="diag-warn-list">${items.map((w) => `<li>${esc(w)}</li>`).join('')}</ul>` : ''}
    </div>`;
  }

  function renderMonoDiagHtml() {
    if (viewState.diag.loading) {
      return `<div class="diag-grid"><span class="cam-note">${esc(tr('diagLoading'))}</span></div>`;
    }
    const state = viewState.diag.state && typeof viewState.diag.state === 'object'
      ? viewState.diag.state : {};
    const facts = monoFacts();
    const fx = pickNumber(facts, ['fx']);
    const fy = pickNumber(facts, ['fy']);
    const rms = pickNumber(facts, ['rms_px', 'rms']);
    const size = pickValue(facts, ['image_size']);
    const hasSize = Array.isArray(size) && size.length >= 2;
    if (fx === null && fy === null && rms === null && !hasSize) {
      return `<div class="diag-grid"><span class="cam-note">${esc(tr('diagNoData'))}</span></div>`;
    }
    const rows = [
      [tr('diagFx'), fx === null ? '—' : fx.toFixed(1)],
      [tr('diagFy'), fy === null ? '—' : fy.toFixed(1)],
      [tr('diagRmsPx'), rms === null ? '—' : rms.toFixed(3)],
      [tr('diagImageSize'), hasSize ? `${size[0]}×${size[1]}` : '—'],
      [tr('diagDistortion'), monoDistortionText(facts)],
      [tr('diagGrade'), String(pickValue(facts, ['grade']) ?? '—')],
    ];
    const grid = rows.map(([label, value]) =>
      `<div class="diag-item"><span class="diag-label">${esc(label)}</span><strong class="mono">${esc(value)}</strong></div>`
    ).join('');
    const binding = deviceBinding(facts, state);
    const adopted = !!pickValue(facts, ['user_adopted']);
    const verdict = String(pickValue(facts, ['original_verdict']) ?? '');
    const warnings = pickValue(facts, ['warnings', 'quality_warnings']);
    return `<div class="diag-grid">${grid}</div>
      <div class="diag-item"><span class="diag-label">${esc(tr('diagDeviceBind'))}</span><span class="${binding.cls}">${esc(binding.text)}</span></div>
      ${adopted ? `<div class="diag-item"><span class="badge-warn">${esc(tr('diagUserAdopted'))}</span></div>${preservedWarningsHtml(verdict, warnings)}` : ''}`;
  }

  function paintMonoDiag() {
    const host = document.querySelector('#mono-diag-card');
    if (host) host.innerHTML = renderMonoDiagHtml();
  }

  async function refreshMonoDiag() {
    if (viewState.diag.loading) return;
    const gen = loadGeneration;
    viewState.diag.loading = true;
    paintMonoDiag();
    const stateRes = await daemonCall('system.state', {});
    if (gen !== loadGeneration) return;
    viewState.diag.state = stateRes && stateRes.ok && stateRes.data ? stateRes.data : null;
    const path = String(viewState.calib.output || '').trim() || 'config/mono_calibration.json';
    const loadRes = await daemonCall('mono.calib.load', { path });
    if (gen !== loadGeneration) return;
    viewState.diag.load = loadRes && loadRes.ok && loadRes.data ? loadRes.data : null;
    viewState.diag.loading = false;
    paintMonoDiag();
  }

  async function loadCalibFile() {
    const res = await window.shell.openFile({
      title: tr('pickCalTitle'),
      defaultPath: viewState.calib.output || 'config',
      filters: [{ name: 'JSON (*.json)', extensions: ['json'] }],
    }).catch(() => null);
    if (!res || res.canceled) return;
    const path = res.relPath || res.path || '';
    viewState.calib.output = path;
    await refreshCalibStatus(path);
    render();
  }

  async function refreshSessions() {
    const gen = loadGeneration;
    let res = await daemonCall('mono.sessions.list', {});
    if (gen !== loadGeneration) return;
    if (isMethodMissing(res)) {
      res = await daemonCall('session.list', { limit: 200 });
      if (gen !== loadGeneration) return;
    }
    const items = res && res.ok && res.data && Array.isArray(res.data.items) ? res.data.items : [];
    viewState.sessions = items;
    viewState.sessionsError = res && !res.ok ? extractError(res, '') : '';
    paintSessions();
  }

  function sessionLabel(item) {
    if (!item || typeof item !== 'object') return String(item || '');
    return String(item.path || item.name || item.rel || item.session || '').split(/[\\/]/).pop() || String(item.path || '');
  }

  function paintSessions() {
    const sel = document.querySelector('#mono-sessions');
    if (!sel) return;
    sel.innerHTML = [`<option value="">${esc(tr('noSessions'))}</option>`]
      .concat(viewState.sessions.map((item, idx) => {
        const value = String(item.path || item.name || item.rel || idx);
        return `<option value="${esc(value)}" ${viewState.tools.session === value ? 'selected' : ''}>${esc(sessionLabel(item))}</option>`;
      })).join('');
  }

  async function startTask(method, params, label, fallback) {
    if (viewState.busy) return;
    viewState.busy = label;
    viewState.actionError = '';
    render();
    let res = await daemonCall(method, params);
    if ((!res || !res.ok) && isMethodMissing(res) && fallback) {
      res = await daemonCall(fallback.method, fallback.params);
    }
    viewState.busy = '';
    if (res && res.ok) {
      const d = res.data || {};
      viewState.task = {
        key: d.key || String(label), log: d.log || d.log_path || '',
        startedAt: new Date().toLocaleTimeString('en-GB', { hour12: false }), label,
      };
      toast(`${tr('taskStarted')} · ${viewState.task.key}`);
      if (hostCtx && hostCtx.onChanged) hostCtx.onChanged();
    } else {
      viewState.actionError = extractError(res, `${label} · ${tr('taskFailed')}`);
      toast(viewState.actionError);
    }
    render();
  }

  function monoCamera() {
    const c = viewState.capture;
    return String(c.camera || c.role || 'main').trim() || 'main';
  }

  async function startCapture() {
    const c = viewState.calib;
    const cols = Number(c.cols), rows = Number(c.rows), square = Number(c.square_mm);
    if (!Number.isFinite(cols) || cols < 2 || !Number.isFinite(rows) || rows < 2
      || !Number.isFinite(square) || square <= 0) {
      viewState.calibError = tr('errBoardInvalid');
      render();
      return;
    }
    const extra = {
      camera: monoCamera(), cols: Math.round(cols), rows: Math.round(rows), square,
      target: Number(c.target) || 15,
    };
    const cap = viewState.capture;
    for (const key of ['width', 'height', 'fps', 'exposure_us']) {
      const v = String(cap[key] || '').trim();
      if (v) extra[key] = Number(v);
    }
    if (cap.high_speed) extra.high_speed = true;
    if (c.wide_angle) extra.wide_angle = true;
    if (c.fix_principal_point) extra.fix_principal_point = true;
    await startTask('mono.capture.start', extra, tr('btnCapture'));
  }

  async function startMonoCalib() {
    const c = viewState.calib;
    const imageDir = String(c.image_dir || '').trim();
    const cols = Number(c.cols), rows = Number(c.rows), squareMm = Number(c.square_mm);
    if (!imageDir) {
      viewState.calibError = tr('errDirRequired');
      render();
      return;
    }
    if (!Number.isFinite(cols) || cols < 2 || !Number.isFinite(rows) || rows < 2
      || !Number.isFinite(squareMm) || squareMm <= 0) {
      viewState.calibError = tr('errBoardInvalid');
      render();
      return;
    }
    const params = {
      image_dir: imageDir, role: c.role || 'main',
      cols: Math.round(cols), rows: Math.round(rows), square_mm: squareMm,
    };
    const out = String(c.output || '').trim();
    if (out) params.output = out;
    if (c.force_save) params.force_save = true;
    if (c.wide_angle) params.wide_angle = true;
    if (c.fix_principal_point) params.fix_principal_point = true;
    await startTask('calib.mono.start', params, tr('btnStartCal'));
  }

  async function runPreflight() {
    const gen = loadGeneration;
    const params = {
      camera: monoCamera(), duration: Number(viewState.capture.duration) || 10,
      container: viewState.capture.container,
    };
    let res = await shellCall('preflight', { action: 'record-mono', params });
    if (gen !== loadGeneration) return;
    if (!res || !res.ok) {
      // 兜底：只读状态里看相机角色是否绑定（报告结构不一致也不假装通过）。
      const st = await daemonCall('system.state', {});
      if (gen !== loadGeneration) return;
      const roles = st && st.ok && st.data ? (st.data.camera_roles || {}) : {};
      const bound = !!(roles.main || roles.left || roles.right);
      res = {
        ok: true,
        data: {
          checks: [{ id: 'cameras-bound', ok: bound }],
          ok: bound,
        },
      };
    }
    const data = res.data || {};
    const checks = Array.isArray(data.checks) ? data.checks : [];
    const ok = !!data.ok && checks.length > 0 && checks.every((c) => !!c.ok);
    viewState.preflight = { ok, checks, hint: data.hint || '' };
    toast(ok ? tr('preflightOk') : tr('preflightFail'));
    paintPreflight();
  }

  function preflightHtml() {
    const p = viewState.preflight;
    if (!p) return `<span class="cam-note">${esc(tr('preflightHint'))}</span>`;
    const badge = p.ok ? 'badge-ok' : 'badge-warn';
    const text = p.ok ? tr('preflightOk') : tr('preflightFail');
    const detail = p.checks.map((c) => `${esc(c.id || 'check')}: ${c.ok ? 'OK' : '—'}`).join(' · ');
    return `<span class="${badge}">${esc(text)}</span><span class="cam-note">${detail}</span>`;
  }

  function paintPreflight() {
    const host = document.querySelector('#mono-preflight-result');
    if (host) host.innerHTML = preflightHtml();
  }

  function startRecord() {
    const cap = viewState.capture;
    const params = {
      camera: monoCamera(), duration: Number(cap.duration) || 10, container: cap.container,
    };
    for (const key of ['width', 'height', 'fps', 'exposure_us']) {
      const v = String(cap[key] || '').trim();
      if (v) params[key] = Number(v);
    }
    if (cap.high_speed) params.high_speed = true;
    void startTask('mono.record.start', params, tr('btnRecStart'));
  }

  function stopTask() {
    const key = viewState.task && viewState.task.key;
    if (!key) {
      toast(tr('noTask'));
      return;
    }
    viewState.stopping = true;
    render();
    void daemonCall('task.stop', { key }).then((res) => {
      viewState.stopping = false;
      toast(res && res.ok ? tr('btnRecStop') : extractError(res, tr('taskFailed')));
      render();
    });
  }

  function startFocalEstimate() {
    const t = viewState.tools;
    const diameter = Number(t.diameter_mm), distance = Number(t.distance_mm);
    if (!Number.isFinite(diameter) || diameter <= 0 || !Number.isFinite(distance) || distance <= 0) {
      viewState.actionError = tr('errBoardInvalid');
      render();
      return;
    }
    void startTask('mono.focal_estimate.start', {
      camera: monoCamera(), diameter_mm: diameter, distance_mm: distance,
    }, tr('btnFocal'));
  }

  function startColorCalib() {
    void startTask('mono.color_calib.start', { camera: monoCamera() }, tr('btnColor'));
  }

  function startVideoAnalyze() {
    const t = viewState.tools;
    const source = String(t.session || t.video || '').trim();
    const diameter = Number(t.diameter_mm);
    if (!source || !Number.isFinite(diameter) || diameter <= 0) {
      viewState.actionError = tr('errBoardInvalid');
      render();
      return;
    }
    const params = {
      diameter_mm: diameter, method: t.method || 'color',
      ...(source.includes('.') ? { video: source } : { session: source }),
    };
    void startTask('mono.video.analyze', params, tr('btnAnalyze'));
  }

  function startRealtime() {
    const t = viewState.tools;
    const diameter = Number(t.diameter_mm);
    if (!Number.isFinite(diameter) || diameter <= 0) {
      viewState.actionError = tr('errBoardInvalid');
      render();
      return;
    }
    const cap = viewState.capture;
    const params = { camera: monoCamera(), diameter_mm: diameter, method: t.method || 'color' };
    if (t.preset) params.preset = t.preset;
    for (const key of ['width', 'height', 'fps']) {
      const v = String(cap[key] || '').trim();
      if (v) params[key] = Number(v);
    }
    void startTask('mono.realtime.start', params, tr('btnRealtime'));
  }

  function cameraOptions() {
    const devices = Array.isArray(CAMERA_CACHE.devices) ? CAMERA_CACHE.devices : [];
    const values = ['main', 'left', 'right'].concat(devices.map((d) => {
      if (typeof d === 'string') return d;
      return String(d.id ?? d.index ?? d.value ?? d.name ?? '');
    }).filter(Boolean));
    const uniq = [...new Set(values)];
    return uniq.map((v) => `<option value="${esc(v)}" ${monoCamera() === v ? 'selected' : ''}>${esc(v)}</option>`).join('');
  }

  function render() {
    const stage = document.querySelector('.stage[data-stage="mono"]');
    if (!stage) return;
    const b = viewState.budget;
    const c = viewState.calib;
    const cap = viewState.capture;
    const t = viewState.tools;
    const busy = !!viewState.busy;

    stage.innerHTML = `<div class="panel">
      <div class="panel-head">
        <div><h2>${esc(tr('ebTitle'))}</h2><p>${esc(tr('ebSub'))}</p></div>
        <button class="btn small" id="mono-eb-calc" type="button">
          <svg><use href="#i-refresh"/></svg><span>${esc(tr('btnCalc'))}</span></button>
      </div>
      <div class="form-grid-2">
        <label>${esc(tr('fieldDiameter'))}
          <input id="mono-eb-diameter" data-mono-field="budget.diameter_mm" type="number" min="1" step="0.5" value="${esc(b.diameter_mm)}"></label>
        <label>${esc(tr('fieldFx'))}
          <input id="mono-eb-fx" data-mono-field="budget.fx_px" type="number" min="50" step="10" value="${esc(b.fx_px)}"></label>
        <label>${esc(tr('fieldDist'))}
          <input id="mono-eb-dist" data-mono-field="budget.distance_m" type="number" min="0.05" step="0.05" value="${esc(b.distance_m)}"></label>
        <label>${esc(tr('fieldNoise'))}
          <input id="mono-eb-noise" data-mono-field="budget.radius_noise_px" type="number" min="0" step="0.1" value="${esc(b.radius_noise_px)}"></label>
      </div>
      <div id="mono-eb-output">${renderBudgetOutputHtml()}</div>
    </div>

    <div class="panel">
      <div class="panel-head">
        <div><h2>${esc(tr('calTitle'))}</h2><p>${esc(tr('calSub'))}</p></div>
        <span id="mono-cal-status" class="panel-tag">${statusBadge()}</span>
      </div>
      ${viewState.calibError ? `<div class="form-error"><svg><use href="#i-warn"/></svg><span>${esc(viewState.calibError)}</span></div>` : ''}
      <div class="form-grid-2">
        <label class="span-2-field">${esc(tr('fieldImgDir'))}
          <div class="input-browse-row">
            <input id="mono-cal-dir" data-mono-field="calib.image_dir" class="mono" value="${esc(c.image_dir)}" placeholder="${esc(tr('phImgDir'))}">
            <button class="btn small" type="button" id="mono-cal-browse-dir">${esc(tr('btnBrowseDir'))}</button>
          </div>
        </label>
        <label>${esc(tr('fieldRole'))}
          <select id="mono-cal-role" data-mono-field="calib.role">
            <option value="main" ${c.role === 'main' ? 'selected' : ''}>main</option>
            <option value="left" ${c.role === 'left' ? 'selected' : ''}>left</option>
            <option value="right" ${c.role === 'right' ? 'selected' : ''}>right</option>
          </select>
        </label>
        <label>${esc(tr('fieldSquare'))}
          <input id="mono-cal-square" data-mono-field="calib.square_mm" type="number" min="0.1" step="0.5" value="${esc(c.square_mm)}"></label>
        <label>${esc(tr('fieldCols'))}
          <input id="mono-cal-cols" data-mono-field="calib.cols" type="number" min="2" max="40" step="1" value="${esc(c.cols)}"></label>
        <label>${esc(tr('fieldRows'))}
          <input id="mono-cal-rows" data-mono-field="calib.rows" type="number" min="2" max="40" step="1" value="${esc(c.rows)}"></label>
        <label class="span-2-field">${esc(tr('fieldOutput'))}
          <div class="input-browse-row">
            <input id="mono-cal-output" data-mono-field="calib.output" class="mono" value="${esc(c.output)}" placeholder="${esc(tr('phOutput'))}">
            <button class="btn small" type="button" id="mono-cal-browse-out">${esc(tr('btnBrowseFile'))}</button>
          </div>
        </label>
      </div>
      <details class="adv-details"><summary>${esc(tr('advCal'))}</summary><div class="adv-body">
        <div class="form-grid-3">
          <label>${esc(tr('fieldTarget'))}
            <input id="mono-cal-target" data-mono-field="calib.target" type="number" min="1" step="1" value="${esc(c.target)}"></label>
          <label>${esc(tr('fieldCols'))}
            <input data-mono-field="calib.cols" type="number" min="2" max="40" step="1" value="${esc(c.cols)}"></label>
          <label>${esc(tr('fieldRows'))}
            <input data-mono-field="calib.rows" type="number" min="2" max="40" step="1" value="${esc(c.rows)}"></label>
        </div>
        <label class="switch-row"><input id="mono-cal-wide" data-mono-field="calib.wide_angle" type="checkbox" ${c.wide_angle ? 'checked' : ''}>${esc(tr('wideAngle'))}</label>
        <label class="switch-row"><input id="mono-cal-fixpp" data-mono-field="calib.fix_principal_point" type="checkbox" ${c.fix_principal_point ? 'checked' : ''}>${esc(tr('fixPP'))}</label>
        <label class="switch-row"><input id="mono-cal-force" data-mono-field="calib.force_save" type="checkbox" ${c.force_save ? 'checked' : ''}>${esc(tr('forceSave'))}</label>
      </div></details>
      <div class="task-bar">
        <button class="btn" id="mono-cap-start" type="button" ${busy ? 'disabled' : ''}>
          <svg><use href="#i-camera"/></svg><span>${esc(busy === tr('btnCapture') ? tr('btnStarting') : tr('btnCapture'))}</span></button>
        <button class="btn primary" id="mono-cal-start" type="button" ${busy ? 'disabled' : ''}>
          <svg><use href="#i-play"/></svg><span>${esc(busy === tr('btnStartCal') ? tr('btnStarting') : tr('btnStartCal'))}</span></button>
        <button class="btn" id="mono-cal-load" type="button"><svg><use href="#i-folder"/></svg><span>${esc(tr('btnLoadCal'))}</span></button>
      </div>
      <div class="section-divider"></div>
      <div class="panel-head"><div><h3>${esc(tr('sessionsTitle'))}</h3></div>
        <button class="btn small" id="mono-sessions-refresh" type="button">${esc(tr('btnRefresh'))}</button></div>
      <div class="form-grid-2">
        <label>${esc(tr('sessionsTitle'))}
          <select id="mono-sessions" data-mono-field="tools.session">
            <option value="">${esc(tr('noSessions'))}</option>
            ${viewState.sessions.map((item, idx) => {
              const value = String(item.path || item.name || item.rel || idx);
              return `<option value="${esc(value)}" ${t.session === value ? 'selected' : ''}>${esc(sessionLabel(item))}</option>`;
            }).join('')}
          </select>
        </label>
      </div>
      ${viewState.sessionsError ? `<div class="form-error"><svg><use href="#i-warn"/></svg><span>${esc(viewState.sessionsError)}</span></div>` : ''}
      ${taskBannerHtml()}
    </div>

    <div class="panel">
      <div class="panel-head">
        <div><h2>${esc(tr('diagTitle'))}</h2><p>${esc(tr('diagSub'))}</p></div>
        <button class="btn small" id="mono-diag-refresh" type="button" ${viewState.diag.loading ? 'disabled' : ''}>
          <svg><use href="#i-refresh"/></svg><span>${esc(tr('btnDiagRefresh'))}</span>
        </button>
      </div>
      <div id="mono-diag-card" class="diag-card">${renderMonoDiagHtml()}</div>
    </div>

    <div class="panel">
      <div class="panel-head"><div><h2>${esc(tr('recTitle'))}</h2><p>${esc(tr('recSub'))}</p></div>
        <span class="panel-tag">MONO · DAEMON</span></div>
      ${viewState.actionError ? `<div class="form-error"><svg><use href="#i-warn"/></svg><span>${esc(viewState.actionError)}</span></div>` : ''}
      <div class="form-grid-3">
        <label>${esc(tr('fieldCamera'))}
          <select id="mono-camera" data-mono-field="capture.camera">${cameraOptions()}</select></label>
        <label>${esc(tr('fieldViewRole'))}
          <select id="mono-view-role" data-mono-field="capture.role">
            ${['main', 'left', 'right'].map((v) => `<option value="${v}" ${cap.role === v ? 'selected' : ''}>${v}</option>`).join('')}
          </select></label>
        <label>${esc(tr('fieldDuration'))}
          <input id="mono-duration" data-mono-field="capture.duration" type="number" min="0" step="1" value="${esc(cap.duration)}"></label>
      </div>
      <div class="form-grid-3">
        <label>${esc(tr('fieldContainer'))}
          <select id="mono-container" data-mono-field="capture.container">
            ${['auto', 'mp4', 'mkv', 'avi'].map((v) => `<option value="${v}" ${cap.container === v ? 'selected' : ''}>${v}</option>`).join('')}
          </select></label>
        <label>${esc(tr('fieldWidth'))}
          <input id="mono-width" data-mono-field="capture.width" type="number" min="0" step="1" value="${esc(cap.width)}"></label>
        <label>${esc(tr('fieldHeight'))}
          <input id="mono-height" data-mono-field="capture.height" type="number" min="0" step="1" value="${esc(cap.height)}"></label>
        <label>${esc(tr('fieldFps'))}
          <input id="mono-fps" data-mono-field="capture.fps" type="number" min="0" step="1" value="${esc(cap.fps)}"></label>
        <label>${esc(tr('fieldExposure'))}
          <input id="mono-exposure" data-mono-field="capture.exposure_us" type="number" min="0" step="1" value="${esc(cap.exposure_us)}"></label>
      </div>
      <label class="switch-row"><input id="mono-highspeed" data-mono-field="capture.high_speed" type="checkbox" ${cap.high_speed ? 'checked' : ''}>${esc(tr('highSpeed'))}</label>
      <div class="task-bar">
        <button class="btn" id="mono-preflight" type="button"><svg><use href="#i-check"/></svg><span>${esc(tr('btnPreflight'))}</span></button>
        <button class="btn primary" id="mono-rec-start" type="button" ${busy ? 'disabled' : ''}>
          <svg><use href="#i-record"/></svg><span>${esc(busy === tr('btnRecStart') ? tr('btnStarting') : tr('btnRecStart'))}</span></button>
        <button class="btn danger" id="mono-rec-stop" type="button" ${viewState.stopping ? 'disabled' : ''}>
          <svg><use href="#i-stop"/></svg><span>${esc(tr('btnRecStop'))}</span></button>
      </div>
      <div id="mono-preflight-result">${preflightHtml()}</div>
    </div>

    <div class="panel">
      <div class="panel-head"><div><h2>${esc(tr('toolTitle'))}</h2><p>${esc(tr('toolSub'))}</p></div></div>
      <div class="form-grid-3">
        <label>${esc(tr('fieldToolDiameter'))}
          <input id="mono-tool-diameter" data-mono-field="tools.diameter_mm" type="number" min="0.1" step="0.1" value="${esc(t.diameter_mm)}"></label>
        <label>${esc(tr('fieldDistanceMm'))}
          <input id="mono-focal-distance" data-mono-field="tools.distance_mm" type="number" min="1" step="10" value="${esc(t.distance_mm)}"></label>
        <label>${esc(tr('fieldMethod'))}
          <select id="mono-tool-method" data-mono-field="tools.method">
            ${['color', 'hough', 'motion'].map((v) => `<option value="${v}" ${t.method === v ? 'selected' : ''}>${v}</option>`).join('')}
          </select></label>
        <label class="span-2-field">${esc(tr('fieldAnalyzeSession'))}
          <input id="mono-analyze-session" data-mono-field="tools.session" value="${esc(t.session)}" placeholder="data/mono/..."></label>
      </div>
      <div class="task-bar">
        <button class="btn" id="mono-focal-start" type="button" ${busy ? 'disabled' : ''}>${esc(tr('btnFocal'))}</button>
        <button class="btn" id="mono-color-start" type="button" ${busy ? 'disabled' : ''}>${esc(tr('btnColor'))}</button>
        <button class="btn" id="mono-analyze-start" type="button" ${busy ? 'disabled' : ''}>${esc(tr('btnAnalyze'))}</button>
        <button class="btn primary" id="mono-realtime-start" type="button" ${busy ? 'disabled' : ''}>${esc(tr('btnRealtime'))}</button>
      </div>
    </div>`;
  }

  function bindEvents() {
    const stage = document.querySelector('.stage[data-stage="mono"]');
    if (!stage || boundRoot === stage) return;
    boundRoot = stage;

    stage.addEventListener('input', (event) => {
      const field = event.target && event.target.dataset && event.target.dataset.monoField;
      if (!field) return;
      setField(field, event.target.value);
      queuePref(field, event.target.value);
      if (String(field).startsWith('budget.')) scheduleCalc();
    });

    stage.addEventListener('change', (event) => {
      const field = event.target && event.target.dataset && event.target.dataset.monoField;
      if (!field) return;
      const value = event.target.type === 'checkbox' ? event.target.checked : event.target.value;
      setField(field, value);
      queuePref(field, value);
      if (field === 'capture.role') setField('capture.camera', value);
      if (field === 'tools.session' && event.target.value) setField('tools.video', '');
    });

    stage.addEventListener('click', (event) => {
      const target = event.target;
      if (target.closest('#mono-eb-calc')) { void computeErrorBudget(); return; }
      if (target.closest('#mono-cal-browse-dir')) { void browseCalibDir(); return; }
      if (target.closest('#mono-cal-browse-out')) { void browseCalibOutput(); return; }
      if (target.closest('#mono-cal-load')) { void loadCalibFile(); return; }
      if (target.closest('#mono-diag-refresh')) { void refreshMonoDiag(); return; }
      if (target.closest('#mono-sessions-refresh')) { void refreshSessions(); return; }
      if (target.closest('#mono-cap-start')) { void startCapture(); return; }
      if (target.closest('#mono-cal-start')) { void startMonoCalib(); return; }
      if (target.closest('#mono-preflight')) { void runPreflight(); return; }
      if (target.closest('#mono-rec-start')) { startRecord(); return; }
      if (target.closest('#mono-rec-stop')) { stopTask(); return; }
      if (target.closest('#mono-focal-start')) { startFocalEstimate(); return; }
      if (target.closest('#mono-color-start')) { startColorCalib(); return; }
      if (target.closest('#mono-analyze-start')) { startVideoAnalyze(); return; }
      if (target.closest('#mono-realtime-start')) { startRealtime(); return; }
      if (target.closest('#mono-cal-console')) {
        if (hostCtx && hostCtx.navigate) hostCtx.navigate('console');
      }
    });
  }

  async function loadCameras() {
    const gen = loadGeneration;
    const res = await daemonCall('camera.list', {});
    if (gen !== loadGeneration) return;
    if (res && res.ok && res.data && Array.isArray(res.data.devices)) {
      CAMERA_CACHE.devices = res.data.devices;
      const root = document.querySelector('.stage[data-stage="mono"] #mono-camera');
      if (root) {
        const keep = monoCamera();
        root.innerHTML = cameraOptions();
        root.value = keep;
      }
    }
  }

  window.Views.mono = {
    init(ctx) {
      hostCtx = ctx || {};
      bindEvents();
      viewState.budgetResult = localErrorBudget(40, 1200, 0.6, 0.5);
    },
    render() {
      bindEvents();
      render();
    },
    activate() {
      loadGeneration += 1;
      viewState.diag.loading = false;
      viewState.budgetLoading = false;
      bindEvents();
      render();
      void loadPrefs();
      void computeErrorBudget();
      void refreshCalibStatus();
      void refreshMonoDiag();
      void refreshSessions();
      void loadCameras();
    },
    deactivate() {
      loadGeneration += 1;
      viewState.diag.loading = false;
      viewState.budgetLoading = false;
    },
  };
})();
