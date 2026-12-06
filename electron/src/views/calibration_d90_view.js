'use strict';

// 模块化视图：中轴 90° 双路独立内参标定面板（Axial 90° Dual Intrinsics Calibration），
// 挂载到 window.Views.calibrationD90，由标定页的 #calib-d90-mount 容器托管。
//
// 本面板只做**离线标定**：读取已有 A/B 两段图像 + 外部内参，不在现场拍图。
// 发送字段必须与 apps/daemon/server.py::_rpc_calib_device90_start 逐项一致
// （root / axis / angle_deg / board_cols / board_rows / square_mm / out /
//   left_intrinsics+right_intrinsics 或 intrinsics / z_a_mm / z_b_mm / expected_baseline_mm）。
// 参数在 daemonCall 之前校验；不合格直接拦下，不发子进程。

(function () {
  window.Views = window.Views || {};

  const I18N = {
    'zh-CN': {
      title: '中轴 90° 离线标定（用已有 A/B 图）',
      sub: '用已有 A/B 图标定，不负责现场拍图：板绕中轴转 90° 分别正对左右相机，可提供成对左右内参或合并 .npz。',
      btnLoadProfile: '从当前装置档案载入',
      loadingProfile: '正在读取当前装置档案…',
      activeProfileLabel: '当前档案',
      noActiveProfile: '未设置当前装置档案',
      profileLoaded: '已从装置档案载入内参路径',
      profileNoIntr: '当前档案尚未配置左右单目内参路径',
      fieldLeftIntr: '左相机内参 (.json / .npz)',
      fieldRightIntr: '右相机内参 (.json / .npz)',
      fieldMergedIntr: '合并内参 (.npz，可选；与左右内参二选一)',
      fieldRoot: '采集根目录（含 a_board / b_board 或 left / right）',
      fieldAxis: '旋转中轴',
      fieldAngle: '旋转角度 (°)',
      fieldZA: 'Z_A：左相机光心到板中心深度 (mm，可留空)',
      fieldZB: 'Z_B：右相机光心到板中心深度 (mm，可留空)',
      fieldBaseline: '预期基线 (mm，可选)',
      fieldCols: '棋盘列数（内角点）',
      fieldRows: '棋盘行数（内角点）',
      fieldSquare: '方格边长 (mm)',
      fieldOutput: '输出路径基名',
      hintZ: '留空将由图像求解；填写时须为正数（mm），不是板的移动量。',
      phIntr: '例如 config/mono_left.json 或 config/intrinsics.npz',
      phMerged: '例如 config/intrinsics.npz',
      phDir: '选择采集图像根目录…',
      phZA: '留空由图像求解，例如 1200',
      phZB: '留空由图像求解，例如 1180',
      phBaseline: '卷尺实测镜头中心距，例如 707',
      phOutput: '默认跟随当前档案标定路径',
      btnBrowseFile: '浏览…',
      btnBrowseDir: '浏览目录…',
      btnStart: '开始中轴 90° 标定',
      btnStarting: '正在启动…',
      btnViewConsole: '前往任务台查看日志',
      pickIntrTitle: '选择相机内参文件 (.json / .npz)',
      pickDirTitle: '选择中轴 90° 采集根目录',
      errDirRequired: '请先选择采集根目录',
      errIntrPairRequired: '左右内参必须成对填写；或只填合并内参 (.npz)',
      errIntrConflict: '请只用一种内参方式：成对左右内参，或合并 .npz',
      errBoardInvalid: '棋盘列数、行数必须是大于等于 2 的整数；方格边长必须是正数',
      errAngleInvalid: '旋转角度必须是有限数值且不能为 0（中轴 90° 模型）',
      errZInvalid: 'Z_A / Z_B 必须是正数（留空表示由图像求解）',
      errBaselineInvalid: '预期基线必须是正数（留空表示不提供）',
      hintBaselineBlank: '未填预期基线：面板无法自动校验相机是否装反（左右对调），需另做人工确认。',
      statusStarted: '任务已提交',
      statusFailed: '启动失败',
      taskKeyLabel: '任务标识',
    },
    'en-US': {
      title: 'Axial 90° Offline Calibration (existing A/B images)',
      sub: 'Calibrate from existing A/B images — no on-site capture. The board rotates 90° to face each camera; supply paired L/R intrinsics or a merged .npz.',
      btnLoadProfile: 'Load from Active Profile',
      loadingProfile: 'Loading active rig profile…',
      activeProfileLabel: 'Active profile',
      noActiveProfile: 'No active rig profile set',
      profileLoaded: 'Intrinsics paths loaded from active profile',
      profileNoIntr: 'Active profile has no left/right intrinsics configured yet',
      fieldLeftIntr: 'Left camera intrinsics (.json / .npz)',
      fieldRightIntr: 'Right camera intrinsics (.json / .npz)',
      fieldMergedIntr: 'Merged intrinsics (.npz, optional; use instead of L/R)',
      fieldRoot: 'Capture root directory',
      fieldAxis: 'Rotation axis',
      fieldAngle: 'Rotation angle (°)',
      fieldZA: 'Z_A: left camera to board center depth (mm, optional)',
      fieldZB: 'Z_B: right camera to board center depth (mm, optional)',
      fieldBaseline: 'Expected baseline (mm, optional)',
      fieldCols: 'Board cols (inner corners)',
      fieldRows: 'Board rows (inner corners)',
      fieldSquare: 'Square size (mm)',
      fieldOutput: 'Output stem',
      hintZ: 'Leave blank to solve from images; if filled it must be a positive number (mm), not board displacement.',
      phIntr: 'e.g. config/mono_left.json or config/intrinsics.npz',
      phMerged: 'e.g. config/intrinsics.npz',
      phDir: 'Select capture root folder…',
      phZA: 'Blank = solve from images, e.g. 1200',
      phZB: 'Blank = solve from images, e.g. 1180',
      phBaseline: 'Tape-measured lens spacing, e.g. 707',
      phOutput: 'Defaults to active profile calibration_path',
      btnBrowseFile: 'Browse…',
      btnBrowseDir: 'Browse Folder…',
      btnStart: 'Start Axial 90° Calibration',
      btnStarting: 'Starting…',
      btnViewConsole: 'Open Task Console',
      pickIntrTitle: 'Select Camera Intrinsics (.json / .npz)',
      pickDirTitle: 'Select Axial 90° Capture Root Folder',
      errDirRequired: 'Capture root directory is required',
      errIntrPairRequired: 'Left and right intrinsics must be provided together; or specify only merged .npz',
      errIntrConflict: 'Use one intrinsics mode only: paired L/R, or merged .npz',
      errBoardInvalid: 'Board cols and rows must be integers >= 2; square size must be a positive number',
      errAngleInvalid: 'Rotation angle must be a finite number and must not be 0 (axial 90° model)',
      errZInvalid: 'Z_A / Z_B must be positive numbers (blank means solve from images)',
      errBaselineInvalid: 'Expected baseline must be a positive number (blank means not provided)',
      hintBaselineBlank: 'No expected baseline given: the panel cannot auto-verify whether the cameras are swapped (L/R reversed); confirm manually.',
      statusStarted: 'Task submitted',
      statusFailed: 'Start failed',
      taskKeyLabel: 'Task key',
    },
  };

  let hostCtx = null;
  let boundDoc = false;

  const viewState = {
    activeProfileName: '',
    loadingProfile: false,
    starting: false,
    error: '',
    lastTask: null,
    form: {
      left_intrinsics: '',
      right_intrinsics: '',
      merged_intrinsics: '',
      root: '',
      axis: 'y',
      angle_deg: '90',
      expected_baseline_mm: '',
      z_a_mm: '',
      z_b_mm: '',
      board_cols: '8',
      board_rows: '5',
      square_mm: '25',
      out: 'config/stereo_calibration',
    },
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

  function trim(value) {
    return String(value ?? '').trim();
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
      return { ok: false, error: 'daemon_v1 bridge unavailable' };
    }
    try {
      const res = await window.shell.daemonCall(method, params || {});
      if (hostCtx && hostCtx.onDaemonActivity) hostCtx.onDaemonActivity(!!(res && res.ok));
      return res;
    } catch (error) {
      return { ok: false, error: String(error && error.message || error) };
    }
  }

  async function loadActiveProfile(quiet = false) {
    viewState.loadingProfile = true;
    viewState.error = '';
    render();
    const res = await daemonCall('profile.get_active', {});
    viewState.loadingProfile = false;
    if (!res || !res.ok) {
      if (!quiet) toast(extractError(res, tr('noActiveProfile')));
      render();
      return;
    }
    const prof = res.data;
    if (!prof || !prof.name) {
      viewState.activeProfileName = '';
      if (!quiet) toast(tr('noActiveProfile'));
      render();
      return;
    }
    viewState.activeProfileName = prof.name;
    let filled = 0;
    if (prof.left_intrinsics_path) {
      viewState.form.left_intrinsics = prof.left_intrinsics_path;
      filled += 1;
    }
    if (prof.right_intrinsics_path) {
      viewState.form.right_intrinsics = prof.right_intrinsics_path;
      filled += 1;
    }
    // 载入成对左右内参后清除先前填过的合并 .npz，避免载入后无端触发「二选一冲突」。
    if (filled > 0) viewState.form.merged_intrinsics = '';
    if (prof.calibration_path) {
      viewState.form.out = prof.calibration_path;
    }
    if (!quiet) {
      toast(filled > 0
        ? `${tr('profileLoaded')} · ${prof.name}`
        : `${tr('profileNoIntr')} (${prof.name})`);
    }
    render();
  }

  async function browseFile(fieldKey) {
    if (!window.shell || !window.shell.openFile) {
      toast('Dialog bridge unavailable');
      return;
    }
    const res = await window.shell.openFile({
      title: tr('pickIntrTitle'),
      defaultPath: viewState.form[fieldKey] || 'config',
      filters: [
        { name: 'Intrinsics (*.json, *.npz)', extensions: ['json', 'npz'] },
        { name: 'All files', extensions: ['*'] },
      ],
    });
    if (!res || res.canceled) return;
    viewState.form[fieldKey] = res.relPath || res.path || '';
    render();
  }

  async function browseDir() {
    if (!window.shell || !window.shell.openFile) {
      toast('Dialog bridge unavailable');
      return;
    }
    const res = await window.shell.openFile({
      title: tr('pickDirTitle'),
      defaultPath: viewState.form.root || 'data',
      directory: true,
    });
    if (!res || res.canceled) return;
    viewState.form.root = res.relPath || res.path || '';
    render();
  }

  // 深度：留空 = 由图像求解（不下发）；非空必须是正数且有限。
  function parsePositive(raw) {
    const text = trim(raw);
    if (!text) return { state: 'empty' };
    const num = Number(text);
    if (!Number.isFinite(num) || num <= 0) return { state: 'invalid' };
    return { state: 'ok', value: num };
  }

  // 棋盘内角点：必须是整数（8.5 不许被 Math.round 悄悄当 9）。
  function parseBoardInt(raw) {
    const text = trim(raw);
    if (!text) return { state: 'invalid' };
    const num = Number(text);
    if (!Number.isFinite(num) || !Number.isInteger(num) || num < 2) return { state: 'invalid' };
    return { state: 'ok', value: num };
  }

  function startCalibration() {
    viewState.error = '';
    const f = viewState.form;
    const root = trim(f.root);
    const leftIntr = trim(f.left_intrinsics);
    const rightIntr = trim(f.right_intrinsics);
    const mergedIntr = trim(f.merged_intrinsics);
    const cols = parseBoardInt(f.board_cols);
    const rows = parseBoardInt(f.board_rows);
    const squareMm = Number(f.square_mm);
    const angle = Number(f.angle_deg);

    if (!root) {
      viewState.error = tr('errDirRequired');
      render();
      return;
    }

    // 内参二选一：成对左右，或合并单字段。半对 / 两种都给都拦下。
    const hasLeft = !!leftIntr;
    const hasRight = !!rightIntr;
    if (mergedIntr) {
      if (hasLeft || hasRight) {
        viewState.error = tr('errIntrConflict');
        render();
        return;
      }
    } else if (!hasLeft || !hasRight) {
      viewState.error = tr('errIntrPairRequired');
      render();
      return;
    }

    if (cols.state === 'invalid' || rows.state === 'invalid'
      || !Number.isFinite(squareMm) || squareMm <= 0) {
      viewState.error = tr('errBoardInvalid');
      render();
      return;
    }
    if (!Number.isFinite(angle) || angle === 0) {
      viewState.error = tr('errAngleInvalid');
      render();
      return;
    }

    const za = parsePositive(f.z_a_mm);
    const zb = parsePositive(f.z_b_mm);
    if (za.state === 'invalid' || zb.state === 'invalid') {
      viewState.error = tr('errZInvalid');
      render();
      return;
    }
    const baseline = parsePositive(f.expected_baseline_mm);
    if (baseline.state === 'invalid') {
      viewState.error = tr('errBaselineInvalid');
      render();
      return;
    }

    const params = {
      root,
      axis: f.axis === 'x' ? 'x' : 'y',
      angle_deg: angle,
      board_cols: cols.value,
      board_rows: rows.value,
      square_mm: squareMm,
    };
    if (mergedIntr) params.intrinsics = mergedIntr;
    else {
      params.left_intrinsics = leftIntr;
      params.right_intrinsics = rightIntr;
    }
    if (za.state === 'ok') params.z_a_mm = za.value;
    if (zb.state === 'ok') params.z_b_mm = zb.value;
    if (baseline.state === 'ok') params.expected_baseline_mm = baseline.value;
    const out = trim(f.out);
    if (out) params.out = out;

    viewState.starting = true;
    render();
    return daemonCall('calib.device90.start', params).then((res) => {
      viewState.starting = false;
      if (!res || !res.ok) {
        viewState.error = extractError(res, tr('statusFailed'));
        toast(`${tr('statusFailed')}: ${viewState.error}`);
        render();
        return;
      }
      const data = res.data || {};
      viewState.lastTask = {
        key: data.key || 'device90',
        title: data.title || tr('title'),
        log: data.log_path || data.log || '',
        startedAt: new Date().toLocaleTimeString('en-GB', { hour12: false }),
      };
      toast(`${tr('statusStarted')} · ${viewState.lastTask.key}`);
      if (hostCtx && hostCtx.onChanged) hostCtx.onChanged();
      render();
    });
  }

  function render() {
    const mount = document.querySelector('#calib-d90-mount');
    if (!mount) return;
    const f = viewState.form;
    const profPill = viewState.activeProfileName
      ? `<span class="active-badge">${esc(tr('activeProfileLabel'))}: ${esc(viewState.activeProfileName)}</span>`
      : '';

    const taskBanner = viewState.lastTask
      ? `<div class="d90-status-banner">
          <div class="d90-status-info">
            <span class="pill running">${esc(tr('statusStarted'))}</span>
            <strong class="mono">${esc(tr('taskKeyLabel'))}: ${esc(viewState.lastTask.key)}</strong>
            <small class="mono">${esc(viewState.lastTask.startedAt)}${viewState.lastTask.log ? ` · ${esc(viewState.lastTask.log)}` : ''}</small>
          </div>
          <button class="btn small" id="d90-open-console"><svg><use href="#i-terminal"/></svg><span>${esc(tr('btnViewConsole'))}</span></button>
        </div>`
      : '';

    mount.innerHTML = `<div class="panel d90-panel">
      <div class="panel-head">
        <div>
          <div class="d90-title-row">
            <h2>${esc(tr('title'))}</h2>
            ${profPill}
          </div>
          <p>${esc(tr('sub'))}</p>
        </div>
        <div class="panel-head-actions">
          <button class="btn small" id="d90-load-profile" ${viewState.loadingProfile ? 'disabled' : ''}>
            <svg><use href="#i-layers"/></svg><span>${esc(viewState.loadingProfile ? tr('loadingProfile') : tr('btnLoadProfile'))}</span>
          </button>
          <span class="panel-tag">D90 · DAEMON</span>
        </div>
      </div>

      ${viewState.error ? `<div class="form-error"><svg><use href="#i-warn"/></svg><span>${esc(viewState.error)}</span></div>` : ''}

      <div class="form-grid d90-form-grid">
        <label class="span-2-field">${esc(tr('fieldLeftIntr'))}
          <div class="input-browse-row">
            <input id="d90-left-intr" class="mono" value="${esc(f.left_intrinsics)}" placeholder="${esc(tr('phIntr'))}">
            <button class="btn small" type="button" id="d90-browse-left">${esc(tr('btnBrowseFile'))}</button>
          </div>
        </label>

        <label class="span-2-field">${esc(tr('fieldRightIntr'))}
          <div class="input-browse-row">
            <input id="d90-right-intr" class="mono" value="${esc(f.right_intrinsics)}" placeholder="${esc(tr('phIntr'))}">
            <button class="btn small" type="button" id="d90-browse-right">${esc(tr('btnBrowseFile'))}</button>
          </div>
        </label>

        <label class="span-2-field">${esc(tr('fieldMergedIntr'))}
          <div class="input-browse-row">
            <input id="d90-merged-intr" class="mono" value="${esc(f.merged_intrinsics)}" placeholder="${esc(tr('phMerged'))}">
            <button class="btn small" type="button" id="d90-browse-merged">${esc(tr('btnBrowseFile'))}</button>
          </div>
        </label>

        <label class="span-2-field">${esc(tr('fieldRoot'))}
          <div class="input-browse-row">
            <input id="d90-root" class="mono" value="${esc(f.root)}" placeholder="${esc(tr('phDir'))}">
            <button class="btn small" type="button" id="d90-browse-dir">${esc(tr('btnBrowseDir'))}</button>
          </div>
        </label>

        <label>${esc(tr('fieldAxis'))}
          <select id="d90-axis">
            <option value="y" ${f.axis === 'y' ? 'selected' : ''}>Y (vertical axis)</option>
            <option value="x" ${f.axis === 'x' ? 'selected' : ''}>X (horizontal axis)</option>
          </select>
        </label>

        <label>${esc(tr('fieldAngle'))}
          <input id="d90-angle" type="number" step="1" value="${esc(f.angle_deg)}">
        </label>

        <label>${esc(tr('fieldZA'))}
          <input id="d90-z-a" type="number" min="0" step="1" value="${esc(f.z_a_mm)}" placeholder="${esc(tr('phZA'))}">
        </label>

        <label>${esc(tr('fieldZB'))}
          <input id="d90-z-b" type="number" min="0" step="1" value="${esc(f.z_b_mm)}" placeholder="${esc(tr('phZB'))}">
        </label>

        <label>${esc(tr('fieldBaseline'))}
          <input id="d90-baseline" type="number" min="0" step="0.1" value="${esc(f.expected_baseline_mm)}" placeholder="${esc(tr('phBaseline'))}">
          ${trim(f.expected_baseline_mm) ? '' : `<small class="form-hint" id="d90-baseline-hint">${esc(tr('hintBaselineBlank'))}</small>`}
        </label>

        <label>${esc(tr('fieldOutput'))}
          <input id="d90-output" class="mono" value="${esc(f.out)}" placeholder="${esc(tr('phOutput'))}">
        </label>

        <label>${esc(tr('fieldCols'))}
          <input id="d90-cols" type="number" min="2" max="60" step="1" value="${esc(f.board_cols)}">
        </label>

        <label>${esc(tr('fieldRows'))}
          <input id="d90-rows" type="number" min="2" max="60" step="1" value="${esc(f.board_rows)}">
        </label>

        <label>${esc(tr('fieldSquare'))}
          <input id="d90-square" type="number" min="0.1" step="0.5" value="${esc(f.square_mm)}">
        </label>
      </div>

      <p class="form-hint">${esc(tr('hintZ'))}</p>

      <div class="task-bar">
        <button class="btn primary" id="d90-start" ${viewState.starting ? 'disabled' : ''}>
          <svg><use href="#i-play"/></svg><span>${esc(viewState.starting ? tr('btnStarting') : tr('btnStart'))}</span>
        </button>
      </div>

      ${taskBanner}
    </div>`;
  }

  function bindEvents() {
    if (boundDoc) return;
    boundDoc = true;

    const INPUT_MAP = {
      'd90-left-intr': 'left_intrinsics',
      'd90-right-intr': 'right_intrinsics',
      'd90-merged-intr': 'merged_intrinsics',
      'd90-root': 'root',
      'd90-axis': 'axis',
      'd90-angle': 'angle_deg',
      'd90-z-a': 'z_a_mm',
      'd90-z-b': 'z_b_mm',
      'd90-baseline': 'expected_baseline_mm',
      'd90-cols': 'board_cols',
      'd90-rows': 'board_rows',
      'd90-square': 'square_mm',
      'd90-output': 'out',
    };

    document.addEventListener('input', (event) => {
      const key = INPUT_MAP[event.target && event.target.id];
      if (key) viewState.form[key] = event.target.value;
    });

    document.addEventListener('change', (event) => {
      const key = INPUT_MAP[event.target && event.target.id];
      if (key) viewState.form[key] = event.target.value;
    });

    document.addEventListener('click', (event) => {
      if (event.target.closest('#d90-load-profile')) {
        void loadActiveProfile(false);
        return;
      }
      if (event.target.closest('#d90-browse-left')) {
        void browseFile('left_intrinsics');
        return;
      }
      if (event.target.closest('#d90-browse-right')) {
        void browseFile('right_intrinsics');
        return;
      }
      if (event.target.closest('#d90-browse-merged')) {
        void browseFile('merged_intrinsics');
        return;
      }
      if (event.target.closest('#d90-browse-dir')) {
        void browseDir();
        return;
      }
      if (event.target.closest('#d90-start')) {
        void startCalibration();
        return;
      }
      if (event.target.closest('#d90-open-console')) {
        if (hostCtx && hostCtx.navigate) hostCtx.navigate('console');
      }
    });
  }

  window.Views.calibrationD90 = {
    init(ctx) {
      hostCtx = ctx || {};
      bindEvents();
    },
    render,
    loadActiveProfile,
  };
})();
