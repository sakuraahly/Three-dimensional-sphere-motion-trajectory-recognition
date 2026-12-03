'use strict';

// 模块化视图：中轴 90° 双路独立内参标定面板（Axial 90° Dual Intrinsics Calibration），
// 挂载到 window.Views.calibrationD90，由标定页的 #calib-d90-mount 容器托管。

(function () {
  window.Views = window.Views || {};

  const I18N = {
    'zh-CN': {
      title: '中轴 90° 双路独立内参标定',
      sub: '板绕中轴转 90° 分别正对左右相机，无需共视；支持左右独立单目内参或合并 .npz',
      btnLoadProfile: '从当前装置档案载入',
      loadingProfile: '正在读取当前装置档案…',
      activeProfileLabel: '当前档案',
      noActiveProfile: '未设置当前装置档案',
      profileLoaded: '已从装置档案载入内参路径',
      profileNoIntr: '当前档案尚未配置左右单目内参路径',
      fieldLeftIntr: '左相机内参 (.json / .npz)',
      fieldRightIntr: '右相机内参 (.json / .npz)',
      fieldCaptureDir: '采集根目录（含 a_board / b_board 或 left / right）',
      fieldAxis: '旋转中轴',
      fieldAngle: '旋转角度 (°)',
      fieldBaseline: '预期基线 (mm，可选)',
      fieldCols: '棋盘列数（内角点）',
      fieldRows: '棋盘行数（内角点）',
      fieldSquare: '方格边长 (mm)',
      fieldOutput: '输出路径基名',
      phIntr: '例如 config/mono_left.json 或 config/intrinsics.npz',
      phDir: '选择采集图像根目录…',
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
      errIntrRequired: '请至少指定左/右相机内参文件',
      errBoardInvalid: '棋盘列数、行数和方格边长必须是合法正数',
      statusStarted: '任务已提交',
      statusFailed: '启动失败',
      taskKeyLabel: '任务标识',
    },
    'en-US': {
      title: 'Axial 90° Dual Intrinsics Calibration',
      sub: 'Board rotates 90° around its central axis facing each camera — no shared FOV needed; accepts independent L/R intrinsics or merged .npz',
      btnLoadProfile: 'Load from Active Profile',
      loadingProfile: 'Loading active rig profile…',
      activeProfileLabel: 'Active profile',
      noActiveProfile: 'No active rig profile set',
      profileLoaded: 'Intrinsics paths loaded from active profile',
      profileNoIntr: 'Active profile has no left/right intrinsics configured yet',
      fieldLeftIntr: 'Left camera intrinsics (.json / .npz)',
      fieldRightIntr: 'Right camera intrinsics (.json / .npz)',
      fieldCaptureDir: 'Capture root directory',
      fieldAxis: 'Rotation axis',
      fieldAngle: 'Rotation angle (°)',
      fieldBaseline: 'Expected baseline (mm, optional)',
      fieldCols: 'Board cols (inner corners)',
      fieldRows: 'Board rows (inner corners)',
      fieldSquare: 'Square size (mm)',
      fieldOutput: 'Output stem',
      phIntr: 'e.g. config/mono_left.json or config/intrinsics.npz',
      phDir: 'Select capture root folder…',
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
      errIntrRequired: 'Please specify left and/or right intrinsics path',
      errBoardInvalid: 'Board cols, rows and square size must be valid positive numbers',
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
      capture_dir: '',
      rot_axis: 'y',
      rot_angle: '90',
      expected_baseline_mm: '',
      cols: '8',
      rows: '5',
      square_mm: '25',
      output: 'config/stereo_calibration',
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
    if (prof.calibration_path) {
      viewState.form.output = prof.calibration_path;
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
      defaultPath: viewState.form.capture_dir || 'data',
      directory: true,
    });
    if (!res || res.canceled) return;
    viewState.form.capture_dir = res.relPath || res.path || '';
    render();
  }

  async function startCalibration() {
    viewState.error = '';
    const f = viewState.form;
    const captureDir = String(f.capture_dir || '').trim();
    const leftIntr = String(f.left_intrinsics || '').trim();
    const rightIntr = String(f.right_intrinsics || '').trim();
    const cols = Number(f.cols);
    const rows = Number(f.rows);
    const squareMm = Number(f.square_mm);
    const rotAngle = Number(f.rot_angle);

    if (!captureDir) {
      viewState.error = tr('errDirRequired');
      render();
      return;
    }
    if (!leftIntr && !rightIntr) {
      viewState.error = tr('errIntrRequired');
      render();
      return;
    }
    if (!Number.isFinite(cols) || cols < 2 || !Number.isFinite(rows) || rows < 2
      || !Number.isFinite(squareMm) || squareMm <= 0) {
      viewState.error = tr('errBoardInvalid');
      render();
      return;
    }

    const params = {
      capture_dir: captureDir,
      rot_axis: f.rot_axis === 'x' ? 'x' : 'y',
      rot_angle: Number.isFinite(rotAngle) ? rotAngle : 90,
      cols: Math.round(cols),
      rows: Math.round(rows),
      square_mm: squareMm,
    };
    if (leftIntr) params.left_intrinsics = leftIntr;
    if (rightIntr) params.right_intrinsics = rightIntr;
    const baselineRaw = String(f.expected_baseline_mm || '').trim();
    if (baselineRaw) {
      const b = Number(baselineRaw);
      if (Number.isFinite(b) && b > 0) params.expected_baseline_mm = b;
    }
    const output = String(f.output || '').trim();
    if (output) params.output = output;

    viewState.starting = true;
    render();
    const res = await daemonCall('calib.device90.start', params);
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
      log: data.log || '',
      startedAt: new Date().toLocaleTimeString('en-GB', { hour12: false }),
    };
    toast(`${tr('statusStarted')} · ${viewState.lastTask.key}`);
    if (hostCtx && hostCtx.onChanged) hostCtx.onChanged();
    render();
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

        <label class="span-2-field">${esc(tr('fieldCaptureDir'))}
          <div class="input-browse-row">
            <input id="d90-capture-dir" class="mono" value="${esc(f.capture_dir)}" placeholder="${esc(tr('phDir'))}">
            <button class="btn small" type="button" id="d90-browse-dir">${esc(tr('btnBrowseDir'))}</button>
          </div>
        </label>

        <label>${esc(tr('fieldAxis'))}
          <select id="d90-axis">
            <option value="y" ${f.rot_axis === 'y' ? 'selected' : ''}>Y (vertical axis)</option>
            <option value="x" ${f.rot_axis === 'x' ? 'selected' : ''}>X (horizontal axis)</option>
          </select>
        </label>

        <label>${esc(tr('fieldAngle'))}
          <input id="d90-angle" type="number" step="1" value="${esc(f.rot_angle)}">
        </label>

        <label>${esc(tr('fieldBaseline'))}
          <input id="d90-baseline" type="number" min="0" step="0.1" value="${esc(f.expected_baseline_mm)}" placeholder="${esc(tr('phBaseline'))}">
        </label>

        <label>${esc(tr('fieldOutput'))}
          <input id="d90-output" class="mono" value="${esc(f.output)}" placeholder="${esc(tr('phOutput'))}">
        </label>

        <label>${esc(tr('fieldCols'))}
          <input id="d90-cols" type="number" min="2" max="40" step="1" value="${esc(f.cols)}">
        </label>

        <label>${esc(tr('fieldRows'))}
          <input id="d90-rows" type="number" min="2" max="40" step="1" value="${esc(f.rows)}">
        </label>

        <label>${esc(tr('fieldSquare'))}
          <input id="d90-square" type="number" min="0.1" step="0.5" value="${esc(f.square_mm)}">
        </label>
      </div>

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
      'd90-capture-dir': 'capture_dir',
      'd90-axis': 'rot_axis',
      'd90-angle': 'rot_angle',
      'd90-baseline': 'expected_baseline_mm',
      'd90-cols': 'cols',
      'd90-rows': 'rows',
      'd90-square': 'square_mm',
      'd90-output': 'output',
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
