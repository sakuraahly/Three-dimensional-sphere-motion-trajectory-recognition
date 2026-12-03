'use strict';

// 模块化视图：单目工作台（Mono Workbench）——
// 1. 单目测距误差预算计算器（mono.error_budget）
// 2. 单目内参标定启动器（calib.mono.start）
// 挂载到 window.Views.mono，由 app.js 路由与语言切换驱动。

(function () {
  window.Views = window.Views || {};

  const I18N = {
    'zh-CN': {
      ebTitle: '单目测距误差预算计算器',
      ebSub: '基于 Z = f·D/(2r) 误差传播，实时评估球径、焦距与像素半径噪声对深度精度的影响',
      fieldDiameter: '球体直径 D (mm)',
      fieldFx: '焦距 fx (px)',
      fieldDist: '测量距离 Z (m)',
      fieldNoise: '半径噪声 σ_r (px)',
      btnCalc: '重新计算',
      kpiTotalErr: '总深度误差 (RSS)',
      kpiRelErr: '相对误差',
      kpiRadiusPx: '成像半径 r',
      breakdownTitle: '误差分量拆解',
      compRadius: '半径提取噪声 (σ_r)',
      compFocal: '焦距标定误差 (Δf/f)',
      compDiameter: '球径测量误差 (ΔD)',
      compBias: '半径系统偏差',
      sourceDaemon: 'DAEMON · 实时计算',
      sourceLocal: 'LOCAL · 解析估算',
      ebInvalid: '请输入合法正数（球径、焦距、距离需 > 0，噪声 ≥ 0）',
      calTitle: '单目内参标定',
      calSub: '输入多姿态棋盘格图像目录，输出带质量判定的单目内参 JSON（含留一法 fx 极差检验）',
      fieldImgDir: '棋盘图像目录',
      phImgDir: '选择包含多姿态棋盘图的文件夹…',
      fieldRole: '相机角色',
      fieldCols: '棋盘列数（内角点）',
      fieldRows: '棋盘行数（内角点）',
      fieldSquare: '方格边长 (mm)',
      fieldOutput: '输出路径',
      phOutput: 'config/mono_calibration.json',
      btnBrowseDir: '浏览目录…',
      btnBrowseFile: '浏览…',
      btnStartCal: '开始单目内参标定',
      btnStarting: '正在启动…',
      btnOpenConsole: '查看任务日志',
      pickImgDirTitle: '选择单目棋盘图像目录',
      pickOutTitle: '选择单目内参输出路径',
      errDirRequired: '请先选择棋盘图像目录',
      errBoardInvalid: '棋盘列数、行数和方格边长必须是合法正数',
      taskStarted: '单目内参标定任务已启动',
      taskFailed: '启动单目标定失败',
      taskKeyLabel: '任务标识',
    },
    'en-US': {
      ebTitle: 'Mono Depth Error Budget Calculator',
      ebSub: 'Analytical error propagation for Z = f·D/(2r) across sphere diameter, focal length and radius noise',
      fieldDiameter: 'Sphere diameter D (mm)',
      fieldFx: 'Focal length fx (px)',
      fieldDist: 'Target distance Z (m)',
      fieldNoise: 'Radius noise σ_r (px)',
      btnCalc: 'Recalculate',
      kpiTotalErr: 'Total Z Error (RSS)',
      kpiRelErr: 'Relative Error',
      kpiRadiusPx: 'Image Radius r',
      breakdownTitle: 'Error Component Breakdown',
      compRadius: 'Radius noise (σ_r)',
      compFocal: 'Focal calibration (Δf/f)',
      compDiameter: 'Diameter uncertainty (ΔD)',
      compBias: 'Systematic radius bias',
      sourceDaemon: 'DAEMON · LIVE',
      sourceLocal: 'LOCAL · ANALYTICAL',
      ebInvalid: 'Enter valid positive numbers (D, fx, Z > 0, noise ≥ 0)',
      calTitle: 'Mono Intrinsics Calibration',
      calSub: 'Calibrate K/D from multi-pose chessboard images with leave-one-out fx stability verdict',
      fieldImgDir: 'Chessboard image folder',
      phImgDir: 'Select folder with multi-pose chessboard images…',
      fieldRole: 'Camera role',
      fieldCols: 'Board cols (inner corners)',
      fieldRows: 'Board rows (inner corners)',
      fieldSquare: 'Square size (mm)',
      fieldOutput: 'Output path',
      phOutput: 'config/mono_calibration.json',
      btnBrowseDir: 'Browse Folder…',
      btnBrowseFile: 'Browse…',
      btnStartCal: 'Start Mono Calibration',
      btnStarting: 'Starting…',
      btnOpenConsole: 'Open Task Console',
      pickImgDirTitle: 'Select Mono Calibration Image Folder',
      pickOutTitle: 'Select Mono Intrinsics Output Path',
      errDirRequired: 'Image folder is required',
      errBoardInvalid: 'Board cols, rows and square size must be valid positive numbers',
      taskStarted: 'Mono calibration task started',
      taskFailed: 'Failed to start mono calibration',
      taskKeyLabel: 'Task key',
    },
  };

  let hostCtx = null;
  let boundRoot = null;
  let calcTimer = null;

  const viewState = {
    budget: {
      diameter_mm: '40',
      fx_px: '1200',
      distance_m: '0.6',
      radius_noise_px: '0.5',
    },
    budgetResult: null,
    budgetSource: 'local',
    budgetError: '',
    budgetLoading: false,
    calib: {
      image_dir: '',
      role: 'main',
      cols: '8',
      rows: '5',
      square_mm: '25',
      output: 'config/mono_calibration.json',
    },
    calibStarting: false,
    calibError: '',
    calibTask: null,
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

  function localErrorBudget(diameterMm, fxPx, distanceM, radiusNoisePx) {
    const zMm = distanceM * 1000.0;
    const radiusPx = (fxPx * diameterMm) / (2.0 * zMm);
    const radiusNoiseMm = radiusPx > 0 ? zMm * (radiusNoisePx / radiusPx) : 0;
    const focalMm = zMm * 0.01;      // 1% typical mono fx calibration uncertainty
    const diameterErrMm = zMm * (0.2 / diameterMm); // 0.2 mm caliper tolerance
    const totalErrMm = Math.hypot(radiusNoiseMm, focalMm, diameterErrMm);
    const relErrPct = zMm > 0 ? (totalErrMm / zMm) * 100.0 : 0;
    return {
      distance_m: distanceM,
      z_mm: zMm,
      radius_px: radiusPx,
      total_err_mm: totalErrMm,
      rel_err_pct: relErrPct,
      breakdown: {
        radius_noise_mm: radiusNoiseMm,
        focal_mm: focalMm,
        diameter_mm: diameterErrMm,
      },
    };
  }

  function normalizeBudgetData(raw, fallbackParams) {
    const zMm = Number(raw.z_mm ?? (fallbackParams.distance_m * 1000));
    const radiusPx = Number(
      raw.radius_px ?? ((fallbackParams.fx_px * fallbackParams.diameter_mm) / (2 * zMm))
    );
    const totalErrMm = Number(raw.total_err_mm ?? raw.total_z_err_mm ?? raw.z_err_mm ?? raw.rss_mm ?? 0);
    const relErrPct = Number(
      raw.rel_err_pct ?? raw.relative_pct ?? (zMm > 0 ? (totalErrMm / zMm) * 100 : 0)
    );
    const bd = raw.breakdown && typeof raw.breakdown === 'object' ? raw.breakdown : {};
    return {
      distance_m: Number(raw.distance_m ?? fallbackParams.distance_m),
      z_mm: zMm,
      radius_px: radiusPx,
      total_err_mm: totalErrMm,
      rel_err_pct: relErrPct,
      breakdown: {
        radius_noise_mm: Number(bd.radius_noise_mm ?? raw.radius_err_mm ?? raw.dr_mm ?? 0),
        focal_mm: Number(bd.focal_mm ?? raw.focal_err_mm ?? raw.df_mm ?? 0),
        diameter_mm: Number(bd.diameter_mm ?? raw.diameter_err_mm ?? raw.dD_mm ?? 0),
        bias_mm: Number(bd.bias_mm ?? raw.bias_err_mm ?? 0),
      },
    };
  }

  async function computeErrorBudget() {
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
      diameter_mm: diameterMm,
      fx_px: fxPx,
      distance_m: distanceM,
      radius_noise_px: radiusNoisePx,
    };

    const res = await daemonCall('mono.error_budget', params);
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
    if (!r) {
      return `<div class="empty-line">…</div>`;
    }
    const bd = r.breakdown || {};
    const items = [
      { key: 'compRadius', val: bd.radius_noise_mm || 0, cls: 'cyan' },
      { key: 'compFocal', val: bd.focal_mm || 0, cls: 'indigo' },
      { key: 'compDiameter', val: bd.diameter_mm || 0, cls: 'amber' },
    ];
    if ((bd.bias_mm || 0) > 0) {
      items.push({ key: 'compBias', val: bd.bias_mm, cls: 'danger' });
    }
    const maxVal = Math.max(...items.map((it) => it.val), r.total_err_mm, 1e-6);
    const sumSq = items.reduce((acc, it) => acc + it.val * it.val, 0) || 1;

    const barsHtml = items.map((it) => {
      const widthPct = Math.max(2, Math.min(100, (it.val / maxVal) * 100));
      const sharePct = ((it.val * it.val) / sumSq) * 100;
      return `<div class="eb-bar-row">
        <div class="eb-bar-head">
          <span>${esc(tr(it.key))}</span>
          <span class="mono">${it.val.toFixed(2)} mm <small>(${sharePct.toFixed(0)}%)</small></span>
        </div>
        <div class="eb-bar-track"><i class="eb-bar-fill ${it.cls}" style="width:${widthPct.toFixed(1)}%"></i></div>
      </div>`;
    }).join('');

    const relClass = r.rel_err_pct > 5 ? 'bad' : r.rel_err_pct > 2 ? 'warn' : 'good';

    return `<div class="mono-eb-kpis">
      <div class="eb-kpi">
        <span>${esc(tr('kpiTotalErr'))}</span>
        <strong class="mono ${relClass}">±${r.total_err_mm.toFixed(2)} mm</strong>
      </div>
      <div class="eb-kpi">
        <span>${esc(tr('kpiRelErr'))}</span>
        <strong class="mono ${relClass}">${r.rel_err_pct.toFixed(2)}%</strong>
      </div>
      <div class="eb-kpi">
        <span>${esc(tr('kpiRadiusPx'))}</span>
        <strong class="mono">${r.radius_px.toFixed(1)} px</strong>
      </div>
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

  async function browseCalibDir() {
    if (!window.shell || !window.shell.openFile) {
      toast('Dialog bridge unavailable');
      return;
    }
    const res = await window.shell.openFile({
      title: tr('pickImgDirTitle'),
      defaultPath: viewState.calib.image_dir || 'data',
      directory: true,
    });
    if (!res || res.canceled) return;
    viewState.calib.image_dir = res.relPath || res.path || '';
    render();
  }

  async function browseCalibOutput() {
    if (!window.shell || !window.shell.openFile) {
      toast('Dialog bridge unavailable');
      return;
    }
    const res = await window.shell.openFile({
      title: tr('pickOutTitle'),
      defaultPath: viewState.calib.output || 'config',
      filters: [{ name: 'JSON (*.json)', extensions: ['json'] }],
    });
    if (!res || res.canceled) return;
    viewState.calib.output = res.relPath || res.path || '';
    render();
  }

  async function startMonoCalib() {
    viewState.calibError = '';
    const c = viewState.calib;
    const imageDir = String(c.image_dir || '').trim();
    const cols = Number(c.cols);
    const rows = Number(c.rows);
    const squareMm = Number(c.square_mm);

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
      image_dir: imageDir,
      role: c.role || 'main',
      cols: Math.round(cols),
      rows: Math.round(rows),
      square_mm: squareMm,
    };
    const out = String(c.output || '').trim();
    if (out) params.output = out;

    viewState.calibStarting = true;
    render();
    const res = await daemonCall('calib.mono.start', params);
    viewState.calibStarting = false;

    if (!res || !res.ok) {
      viewState.calibError = extractError(res, tr('taskFailed'));
      toast(`${tr('taskFailed')}: ${viewState.calibError}`);
      render();
      return;
    }

    const data = res.data || {};
    viewState.calibTask = {
      key: data.key || 'mono-calib',
      log: data.log || '',
      startedAt: new Date().toLocaleTimeString('en-GB', { hour12: false }),
    };
    toast(`${tr('taskStarted')} · ${viewState.calibTask.key}`);
    if (hostCtx && hostCtx.onChanged) hostCtx.onChanged();
    render();
  }

  function render() {
    const stage = document.querySelector('.stage[data-stage="mono"]');
    if (!stage) return;
    const b = viewState.budget;
    const c = viewState.calib;

    const taskBanner = viewState.calibTask
      ? `<div class="d90-status-banner">
          <div class="d90-status-info">
            <span class="pill running">${esc(tr('taskStarted'))}</span>
            <strong class="mono">${esc(tr('taskKeyLabel'))}: ${esc(viewState.calibTask.key)}</strong>
            <small class="mono">${esc(viewState.calibTask.startedAt)}${viewState.calibTask.log ? ` · ${esc(viewState.calibTask.log)}` : ''}</small>
          </div>
          <button class="btn small" id="mono-cal-console"><svg><use href="#i-terminal"/></svg><span>${esc(tr('btnOpenConsole'))}</span></button>
        </div>`
      : '';

    stage.innerHTML = `<div class="panel">
      <div class="panel-head">
        <div>
          <h2>${esc(tr('ebTitle'))}</h2>
          <p>${esc(tr('ebSub'))}</p>
        </div>
        <button class="btn small" id="mono-eb-calc"><svg><use href="#i-refresh"/></svg><span>${esc(tr('btnCalc'))}</span></button>
      </div>
      <div class="form-grid">
        <label>${esc(tr('fieldDiameter'))}
          <input id="mono-eb-diameter" type="number" min="1" step="0.5" value="${esc(b.diameter_mm)}">
        </label>
        <label>${esc(tr('fieldFx'))}
          <input id="mono-eb-fx" type="number" min="50" step="10" value="${esc(b.fx_px)}">
        </label>
        <label>${esc(tr('fieldDist'))}
          <input id="mono-eb-dist" type="number" min="0.05" step="0.05" value="${esc(b.distance_m)}">
        </label>
        <label>${esc(tr('fieldNoise'))}
          <input id="mono-eb-noise" type="number" min="0" step="0.1" value="${esc(b.radius_noise_px)}">
        </label>
      </div>
      <div id="mono-eb-output">${renderBudgetOutputHtml()}</div>
    </div>

    <div class="panel">
      <div class="panel-head">
        <div>
          <h2>${esc(tr('calTitle'))}</h2>
          <p>${esc(tr('calSub'))}</p>
        </div>
        <span class="panel-tag">MONO · DAEMON</span>
      </div>
      ${viewState.calibError ? `<div class="form-error"><svg><use href="#i-warn"/></svg><span>${esc(viewState.calibError)}</span></div>` : ''}
      <div class="form-grid d90-form-grid">
        <label class="span-2-field">${esc(tr('fieldImgDir'))}
          <div class="input-browse-row">
            <input id="mono-cal-dir" class="mono" value="${esc(c.image_dir)}" placeholder="${esc(tr('phImgDir'))}">
            <button class="btn small" type="button" id="mono-cal-browse-dir">${esc(tr('btnBrowseDir'))}</button>
          </div>
        </label>
        <label>${esc(tr('fieldRole'))}
          <select id="mono-cal-role">
            <option value="main" ${c.role === 'main' ? 'selected' : ''}>main</option>
            <option value="left" ${c.role === 'left' ? 'selected' : ''}>left</option>
            <option value="right" ${c.role === 'right' ? 'selected' : ''}>right</option>
          </select>
        </label>
        <label>${esc(tr('fieldSquare'))}
          <input id="mono-cal-square" type="number" min="0.1" step="0.5" value="${esc(c.square_mm)}">
        </label>
        <label>${esc(tr('fieldCols'))}
          <input id="mono-cal-cols" type="number" min="2" max="40" step="1" value="${esc(c.cols)}">
        </label>
        <label>${esc(tr('fieldRows'))}
          <input id="mono-cal-rows" type="number" min="2" max="40" step="1" value="${esc(c.rows)}">
        </label>
        <label class="span-2-field">${esc(tr('fieldOutput'))}
          <div class="input-browse-row">
            <input id="mono-cal-output" class="mono" value="${esc(c.output)}" placeholder="${esc(tr('phOutput'))}">
            <button class="btn small" type="button" id="mono-cal-browse-out">${esc(tr('btnBrowseFile'))}</button>
          </div>
        </label>
      </div>
      <div class="task-bar">
        <button class="btn primary" id="mono-cal-start" ${viewState.calibStarting ? 'disabled' : ''}>
          <svg><use href="#i-play"/></svg><span>${esc(viewState.calibStarting ? tr('btnStarting') : tr('btnStartCal'))}</span>
        </button>
      </div>
      ${taskBanner}
    </div>`;
  }

  function bindEvents() {
    const stage = document.querySelector('.stage[data-stage="mono"]');
    if (!stage || boundRoot === stage) return;
    boundRoot = stage;

    const BUDGET_MAP = {
      'mono-eb-diameter': 'diameter_mm',
      'mono-eb-fx': 'fx_px',
      'mono-eb-dist': 'distance_m',
      'mono-eb-noise': 'radius_noise_px',
    };
    const CALIB_MAP = {
      'mono-cal-dir': 'image_dir',
      'mono-cal-role': 'role',
      'mono-cal-cols': 'cols',
      'mono-cal-rows': 'rows',
      'mono-cal-square': 'square_mm',
      'mono-cal-output': 'output',
    };

    stage.addEventListener('input', (event) => {
      const id = event.target && event.target.id;
      if (BUDGET_MAP[id]) {
        viewState.budget[BUDGET_MAP[id]] = event.target.value;
        scheduleCalc();
        return;
      }
      if (CALIB_MAP[id]) {
        viewState.calib[CALIB_MAP[id]] = event.target.value;
      }
    });

    stage.addEventListener('change', (event) => {
      const id = event.target && event.target.id;
      if (CALIB_MAP[id]) {
        viewState.calib[CALIB_MAP[id]] = event.target.value;
      }
    });

    stage.addEventListener('click', (event) => {
      if (event.target.closest('#mono-eb-calc')) {
        void computeErrorBudget();
        return;
      }
      if (event.target.closest('#mono-cal-browse-dir')) {
        void browseCalibDir();
        return;
      }
      if (event.target.closest('#mono-cal-browse-out')) {
        void browseCalibOutput();
        return;
      }
      if (event.target.closest('#mono-cal-start')) {
        void startMonoCalib();
        return;
      }
      if (event.target.closest('#mono-cal-console')) {
        if (hostCtx && hostCtx.navigate) hostCtx.navigate('console');
      }
    });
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
      bindEvents();
      render();
      void computeErrorBudget();
    },
  };
})();
