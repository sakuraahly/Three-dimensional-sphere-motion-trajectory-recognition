'use strict';

// 模块化视图：中轴 90° 双路独立内参标定面板（Axial 90° Dual Intrinsics Calibration），
// 挂载到 window.Views.calibrationD90，由标定页的 #calib-d90-mount 容器托管。
//
// 固定步距逐张采集与离线标定共用 schema 2 会话。
// 发送字段与 apps/daemon/server.py::_rpc_calib_device90_start 的 schema 2 分支一致；
// 不发送 Z_A/Z_B；已采集序列由 session.json 提供 step_mm 与逐站帧。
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
      fieldBaseline: '预期基线 (mm，可选)',
      fieldCols: '棋盘列数（内角点）',
      fieldRows: '棋盘行数（内角点）',
      fieldSquare: '方格边长 (mm)',
      fieldOutput: '输出路径基名',
      phIntr: '例如 config/mono_left.json 或 config/intrinsics.npz',
      phMerged: '例如 config/intrinsics.npz',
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
      errIntrPairRequired: '左右内参必须成对填写；或只填合并内参 (.npz)',
      errIntrConflict: '请只用一种内参方式：成对左右内参，或合并 .npz',
      errBoardInvalid: '棋盘列数、行数必须是大于等于 2 的整数；方格边长必须是正数',
      errAngleInvalid: '旋转角度必须是有限数值且不能为 0（中轴 90° 模型）',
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
      fieldBaseline: 'Expected baseline (mm, optional)',
      fieldCols: 'Board cols (inner corners)',
      fieldRows: 'Board rows (inner corners)',
      fieldSquare: 'Square size (mm)',
      fieldOutput: 'Output stem',
      phIntr: 'e.g. config/mono_left.json or config/intrinsics.npz',
      phMerged: 'e.g. config/intrinsics.npz',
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
      errIntrPairRequired: 'Left and right intrinsics must be provided together; or specify only merged .npz',
      errIntrConflict: 'Use one intrinsics mode only: paired L/R, or merged .npz',
      errBoardInvalid: 'Board cols and rows must be integers >= 2; square size must be a positive number',
      errAngleInvalid: 'Rotation angle must be a finite number and must not be 0 (axial 90° model)',
      errBaselineInvalid: 'Expected baseline must be a positive number (blank means not provided)',
      hintBaselineBlank: 'No expected baseline given: the panel cannot auto-verify whether the cameras are swapped (L/R reversed); confirm manually.',
      statusStarted: 'Task submitted',
      statusFailed: 'Start failed',
      taskKeyLabel: 'Task key',
    },
  };

  let hostCtx = null;
  let boundDoc = false;
  let previewObserver = null;
  let previewUnsubscribe = null;
  let previewUrl = '';
  // 离开标定页后迟到的 profile/session 响应不得回写表单。
  let loadGeneration = 0;
  const PREVIEW_SLOT = 'device90';

  const viewState = {
    activeProfileName: '',
    loadingProfile: false,
    starting: false,
    error: '',
    lastTask: null,
    session: null,
    busy: false,
    previewError: '',
    forceSave: false,
    form: {
      step_mm: '',
      left_cam: 'left',
      right_cam: 'right',
      left_intrinsics: '',
      right_intrinsics: '',
      merged_intrinsics: '',
      root: '',
      axis: 'y',
      angle_deg: '90',
      expected_baseline_mm: '',
      board_cols: '8',
      board_rows: '5',
      square_mm: '15',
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
    const gen = loadGeneration;
    viewState.loadingProfile = true;
    viewState.error = '';
    render();
    const res = await daemonCall('profile.get_active', {});
    if (gen !== loadGeneration) return;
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
    await sessionAction('load');
    render();
  }

  async function sessionAction(action) {
    const gen = loadGeneration;
    const f = viewState.form;
    const root = trim(f.root);
    if (!root) { viewState.error = tr('errDirRequired'); render(); return; }
    const params = { root };
    if (action === 'create') {
      // 新建只锁定板格；Δd 允许留空（null），先拍 k=0（offset=0），首拍后再填实测 Δd。
      const step = parsePositive(f.step_mm);
      const square = parsePositive(f.square_mm);
      const cols = parseBoardInt(f.board_cols);
      const rows = parseBoardInt(f.board_rows);
      if (step.state === 'invalid' || square.state !== 'ok'
        || cols.state !== 'ok' || rows.state !== 'ok') {
        viewState.error = '步距（可留空）必须为正数，棋盘规格必须为正数'; render(); return;
      }
      Object.assign(params, { square: square.value, cols: cols.value, rows: rows.value,
        left_cam: trim(f.left_cam), right_cam: trim(f.right_cam) });
      if (step.state === 'ok') params.step_mm = step.value;
    }
    if (action === 'advance') {
      // advance 原子锁定步距并确认实际后移：用界面填入的实测 Δd（已锁定时须与之一致）。
      const step = parsePositive(f.step_mm);
      if (step.state !== 'ok') {
        viewState.error = '请先填写实测后移距离 Δd (mm) 再确认后移'; render(); return;
      }
      params.delta_d_mm = step.value;
    }
    if (action === 'switch_b') {
      if (!window.confirm('已复位到固定机械起点 k=0，并绕板中心中轴旋转 90°？')) return;
      params.confirmed_reset_and_rotate = true;
    }
    viewState.busy = true;
    viewState.error = '';
    render();
    if ((action === 'capture' || action === 'retake') && window.shell && window.shell.previewStop) {
      await window.shell.previewStop({ slot: PREVIEW_SLOT });
    }
    const res = await daemonCall(`device90.session.${action}`, params);
    if (gen !== loadGeneration) return;
    viewState.busy = false;
    if (res && res.ok) viewState.session = res.data;
    else if (action !== 'load') viewState.error = extractError(res, '采集操作失败');
    render();
    if (action === 'create' || action === 'switch_b' || action === 'capture' || action === 'retake') void startPreview();
  }

  async function startPreview() {
    // 重连/重试一开始就把旧错误清掉：等待 previewStart 期间不该继续挂着上一次的失败。
    viewState.previewError = '';
    viewState.error = '';
    render();
    const session = viewState.session;
    if (!session || !window.shell || !window.shell.previewStart) return;
    await window.shell.previewStop({ slot: PREVIEW_SLOT });
    const role = session.cameras[session.active_segment];
    const res = await window.shell.previewStart({ slot: PREVIEW_SLOT, role });
    // 只有明确失败才写错误；成功后保持上面清空的状态，等 ready/frame 事件到来。
    if (res && res.ok === false) viewState.previewError = String(res.error);
    render();
  }

  function drawPreview() {
    const canvas = document.querySelector('#d90-preview-canvas');
    if (!canvas || !previewUrl) return;
    const img = new Image();
    img.onload = () => {
      if (!canvas.isConnected) return;
      const rect = canvas.getBoundingClientRect();
      const ratio = window.devicePixelRatio || 1;
      canvas.width = Math.max(1, Math.round(rect.width * ratio));
      canvas.height = Math.max(1, Math.round(rect.height * ratio));
      const ctx = canvas.getContext('2d');
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      const scale = Math.min(canvas.width / img.width, canvas.height / img.height);
      ctx.drawImage(img, (canvas.width - img.width * scale) / 2,
        (canvas.height - img.height * scale) / 2, img.width * scale, img.height * scale);
    };
    img.src = previewUrl;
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
    // schema 2 sessions do not expose absolute Z_A/Z_B; step_mm is read from session.json.
    const baseline = parsePositive(f.expected_baseline_mm);
    if (baseline.state === 'invalid') {
      viewState.error = tr('errBaselineInvalid');
      render();
      return;
    }
    if (baseline.state === 'ok') params.expected_baseline_mm = baseline.value;
    const out = trim(f.out);
    if (out) params.out = out;
    params.force_save = !!viewState.forceSave;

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
    const s = viewState.session;
    if (previewObserver) { previewObserver.disconnect(); previewObserver = null; }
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

      <div class="d90-wizard">
        <div class="d90-preview-stage"><canvas id="d90-preview-canvas"></canvas>
          <div id="d90-preview-status">${esc(viewState.previewError || '实时预览')}</div>
          <button class="btn small" id="d90-preview-reconnect">重连相机</button></div>
        <div class="d90-operator">
          <svg class="d90-schematic" viewBox="0 0 320 120" role="img" aria-label="固定起点、后移步距和中轴旋转 90 度"><defs><marker id="d90-arrow" markerWidth="8" markerHeight="8" refX="6" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8Z" fill="currentColor"/></marker></defs><rect x="25" y="36" width="52" height="52" fill="none" stroke="currentColor" stroke-width="2"/><text x="15" y="19">k=0 固定起点</text><path d="M86 62 H210" stroke="currentColor" stroke-width="2" marker-end="url(#d90-arrow)"/><text x="122" y="51">+Δd</text><path d="M243 36 A32 32 0 1 1 243 88" fill="none" stroke="currentColor" stroke-width="2" marker-end="url(#d90-arrow)"/><text x="256" y="110">90°</text></svg>
          <label>每次后移距离 Δd (mm)<input id="d90-step" type="number" min="0.001" step="any" value="${esc(f.step_mm)}" ${s && s.step_mm != null ? 'disabled' : ''}></label>
          <label>左相机<input id="d90-left-cam" value="${esc(f.left_cam)}" ${s ? 'disabled' : ''}></label>
          <label>右相机<input id="d90-right-cam" value="${esc(f.right_cam)}" ${s ? 'disabled' : ''}></label>
          <div class="pill">${s ? `${esc(s.active_segment)} 段，${s.active_segment === 'A' ? '左' : '右'}相机，k=${s.k}，累计 ${s.delta_d_mm} mm · ${esc(s.status)}` : '待新建采集序列'}</div>
          <div class="d90-actions"><button class="btn primary" id="d90-capture" ${!s || viewState.busy ? 'disabled' : ''}>拍摄这一张</button><button class="btn" id="d90-advance" ${!s || !s.awaiting_move || viewState.busy ? 'disabled' : ''}>已后移，继续</button><button class="btn" id="d90-retake" ${!s || viewState.busy ? 'disabled' : ''}>重拍这一张</button><button class="btn" id="d90-finish" ${!s || viewState.busy ? 'disabled' : ''}>结束本段</button><button class="btn" id="d90-switch" ${!s || s.active_segment !== 'A' || s.status !== '本段已结束' || viewState.busy ? 'disabled' : ''}>开始 B 段（右相机）</button><button class="btn" id="d90-create" ${viewState.busy ? 'disabled' : ''}>新建采集序列</button></div>
          <table class="d90-stations"><thead><tr><th>段</th><th>k</th><th>位移 mm</th><th>质检</th><th>角点</th><th>清晰度</th></tr></thead><tbody>${(s && s.stations || []).map((r) => `<tr><td>${esc(r.segment)}</td><td>${r.k}</td><td>${r.delta_d_mm}</td><td>${esc(r.qc_status)}</td><td>${r.detected_corners}</td><td>${r.sharpness == null ? '—' : Number(r.sharpness).toFixed(1)}</td></tr>`).join('')}</tbody></table>
        </div>
      </div>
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

      <div class="task-bar">
        <label><input id="d90-force" type="checkbox" ${viewState.forceSave ? 'checked' : ''}> 强制采用</label>
        <button class="btn primary" id="d90-start" ${viewState.starting ? 'disabled' : ''}>
          <svg><use href="#i-play"/></svg><span>${esc(viewState.starting ? tr('btnStarting') : '执行中轴 90° 标定')}</span>
        </button>
      </div>

      ${taskBanner}
    </div>`;
    if (typeof ResizeObserver !== 'undefined') {
      previewObserver = new ResizeObserver(drawPreview);
      previewObserver.observe(mount.querySelector('#d90-preview-canvas'));
    }
    drawPreview();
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
      'd90-baseline': 'expected_baseline_mm',
      'd90-cols': 'board_cols',
      'd90-rows': 'board_rows',
      'd90-square': 'square_mm',
      'd90-output': 'out',
      'd90-step': 'step_mm',
      'd90-left-cam': 'left_cam',
      'd90-right-cam': 'right_cam',
    };

    document.addEventListener('input', (event) => {
      const key = INPUT_MAP[event.target && event.target.id];
      if (key) viewState.form[key] = event.target.value;
    });

    document.addEventListener('change', (event) => {
      if (event.target && event.target.id === 'd90-force') viewState.forceSave = event.target.checked;
      const key = INPUT_MAP[event.target && event.target.id];
      if (key) viewState.form[key] = event.target.value;
    });

    document.addEventListener('click', (event) => {
      const sessionButtons = { 'd90-create': 'create', 'd90-capture': 'capture',
        'd90-retake': 'retake', 'd90-advance': 'advance', 'd90-finish': 'finish_segment',
        'd90-switch': 'switch_b' };
      for (const [id, action] of Object.entries(sessionButtons)) {
        if (event.target.closest(`#${id}`)) { void sessionAction(action); return; }
      }
      if (event.target.closest('#d90-preview-reconnect')) { void startPreview(); return; }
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

  function handlePreviewEvent(message) {
    if (!message || message.slot !== PREVIEW_SLOT) return;
    // 不调用 render()：它重建 canvas，会打断正在重绘的预览。只同步状态文字。
    const statusNode = document.querySelector('#d90-preview-status');
    const clearPreviewError = () => {
      if (!viewState.previewError) return;
      viewState.previewError = '';
      if (statusNode) statusNode.textContent = '实时预览';
    };
    if (message.type === 'frame' && ArrayBuffer.isView(message.jpegBytes)) {
      clearPreviewError();
      if (previewUrl) URL.revokeObjectURL(previewUrl);
      previewUrl = URL.createObjectURL(new Blob([message.jpegBytes], { type: 'image/jpeg' }));
      drawPreview();
    } else if (message.type === 'ready') {
      clearPreviewError();
    } else if (message.type === 'error') {
      viewState.previewError = String(message.error || '相机预览失败');
      if (statusNode) statusNode.textContent = viewState.previewError;
    }
  }

  function subscribePreview() {
    if (previewUnsubscribe || !window.shell || !window.shell.onPreviewEvent) return;
    previewUnsubscribe = window.shell.onPreviewEvent(handlePreviewEvent);
  }

  function releasePreview() {
    if (previewUnsubscribe) {
      previewUnsubscribe();
      previewUnsubscribe = null;
    }
    if (previewObserver) {
      previewObserver.disconnect();
      previewObserver = null;
    }
    if (previewUrl) {
      URL.revokeObjectURL(previewUrl);
      previewUrl = '';
    }
    viewState.previewError = '';
  }

  window.Views.calibrationD90 = {
    init(ctx) {
      hostCtx = ctx || {};
      bindEvents();
      subscribePreview();
    },
    activate() {
      loadGeneration += 1;
      bindEvents();
      subscribePreview();
    },
    deactivate() {
      loadGeneration += 1;
      viewState.loadingProfile = false;
      viewState.busy = false;
      releasePreview();
      if (window.shell && window.shell.previewStop) {
        void window.shell.previewStop({ slot: PREVIEW_SLOT });
      }
    },
    render,
    loadActiveProfile,
  };
})();
