'use strict';

// 模块化视图：双目工作台（Stereo Workbench）—— Tk StereoWindow 四步对齐
// ① 装置检查 / ② 标定（方法感知）/ ③ 录制 / ④ 离线三维分析
//
// CSP：index.html 的 style-src 'self' 禁止内联样式。本文件只靠 styles.css 的
// class 与 [hidden] / .is-hidden 控制外观，不写任何内联样式或逐元素样式赋值
// （device90 用 [hidden] 隐藏「分化线」行）。

(function () {
  window.Views = window.Views || {};

  const METHODS = [
    ['joint', '联合标定（平行）'],
    ['chain', '单板链式（大角度）'],
    ['chain_dual', '双板链式（零共视）'],
    ['device90', '中轴 90°'],
  ];
  const CONTAINERS = ['auto', 'mp4', 'mkv', 'avi'];
  const AXES = ['x', 'y', 'z', '-x', '-y', '-z'];

  const form = {
    mode: 'parallel', method: 'joint', root: '', stage: 'left',
    cols: '8', rows: '5', square: '25', target: '20',
    container: 'auto', duration: '10', width: '', height: '', fps: '', exposure_us: '',
    session: '', detector: 'color', high_speed: false, force_save: false,
    stationary_px: '3', min_sharpness: '800', relaxed: false, apply_fov: false,
    wide_angle: false, fix_principal_point: false,
    axis: 'y', rot_angle_deg: '90', expected_baseline_mm: '',
    left_intrinsics: '', right_intrinsics: '', merged_intrinsics: '',
    co_frame_camera: 'left', pair_capture: false,
  };

  let ctx = {};
  let message = '';
  let messageKind = 'info';
  let busy = false;
  let advOpen = false;
  let boundRoot = null;
  // system.state / stereo.sessions.list 在途请求代次：切页后旧响应不得回写。
  let loadGeneration = 0;
  let sessions = [];
  let sessionsError = '';
  // 「实时三维」任务：真的 task key / 状态 / 日志路径。它开的是**本机独立的
  // OpenCV 原生窗口**，不是本页 preview_host 的预览 —— 必须说清楚，否则用户
  // 会以为按钮没作用（§6.8 第 2 卡）。
  let realtimeTask = null;
  // S7-B：标定质量与不确定度诊断（system.state + 可选 stereo.verify_calib 详情）
  let diag = { loading: false, state: null, detail: null, error: '' };

  const esc = (v) => String(v ?? '').replace(/[&<>"']/g,
    (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[c]);

  const input = (key, label, type = 'text', attrs = '') =>
    `<label>${label}<input data-stereo-field="${key}" type="${type}" value="${esc(form[key])}" ${attrs}></label>`;
  const select = (key, label, values) => `<label>${label}<select data-stereo-field="${key}">${
    values.map(([v, t]) => `<option value="${v}" ${form[key] === v ? 'selected' : ''}>${t}</option>`).join('')
  }</select></label>`;
  const checkbox = (key, label) =>
    `<label class="switch-row"><input data-stereo-field="${key}" type="checkbox" ${form[key] ? 'checked' : ''}>${label}</label>`;

  // ---- S5.5-A：与 Tk 共用 config/gui_state.json 的 UI 偏好 ----
  // 棋盘尺寸仍用 Tk 两个窗口共用的 board.*，其余用 stereo.*。
  // method / force_save / apply_fov 是动作与安全确认，不持久化。
  const PREF_KEYS = {
    cols: 'board.cols', rows: 'board.rows', square: 'board.square_mm',
    target: 'stereo.target', container: 'stereo.container',
    stationary_px: 'stereo.stationary_px', min_sharpness: 'stereo.min_sharpness',
    relaxed: 'stereo.relaxed', expected_baseline_mm: 'stereo.expected_baseline_mm',
    axis: 'stereo.axis', rot_angle_deg: 'stereo.rot_angle_deg',
    wide_angle: 'stereo.wide_angle', fix_principal_point: 'stereo.fix_principal_point',
  };
  let prefsLoaded = false;
  let prefsTimer = null;
  const prefsPending = {};

  async function softCall(method, params) {
    if (!window.shell || !window.shell.daemonCall) return null;
    try {
      const res = await window.shell.daemonCall(method, params || {});
      if (ctx.onDaemonActivity) ctx.onDaemonActivity(!!(res && res.ok));
      return res;
    } catch (error) {
      return null;
    }
  }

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
    // 软写回：daemon 不在时静默放弃持久化，离线界面照常可用。
    await softCall('prefs.set', { values });
  }

  function queuePref(field, value) {
    const key = PREF_KEYS[field];
    if (!key) return;
    prefsPending[key] = value;
    if (prefsLoaded) schedulePrefsFlush();   // 否则等 loadPrefs 成功后再写
  }

  async function loadPrefs() {
    if (prefsLoaded) return;
    const res = await softCall('prefs.get', {});
    if (!res || !res.ok || !res.data || typeof res.data.values !== 'object') return;
    const v = res.data.values || {};
    const cols = prefNumber(v['board.cols']);
    const rows = prefNumber(v['board.rows']);
    const square = prefNumber(v['board.square_mm']);
    const target = prefNumber(v['stereo.target']);
    const stationary = prefNumber(v['stereo.stationary_px']);
    const sharpness = prefNumber(v['stereo.min_sharpness']);
    const baseline = prefNumber(v['stereo.expected_baseline_mm']);
    const angle = prefNumber(v['stereo.rot_angle_deg']);
    if (cols !== null && Number.isInteger(cols) && cols >= 2) form.cols = String(cols);
    if (rows !== null && Number.isInteger(rows) && rows >= 2) form.rows = String(rows);
    if (square !== null && square > 0) form.square = String(square);
    if (target !== null && target >= 1) form.target = String(Math.floor(target));
    if (typeof v['stereo.container'] === 'string'
      && CONTAINERS.includes(v['stereo.container'])) form.container = v['stereo.container'];
    if (stationary !== null && stationary >= 0) form.stationary_px = String(stationary);
    if (sharpness !== null && sharpness >= 0) form.min_sharpness = String(sharpness);
    form.relaxed = prefBool(v['stereo.relaxed'], form.relaxed);
    if (baseline !== null && baseline >= 0) form.expected_baseline_mm = String(baseline);
    if (typeof v['stereo.axis'] === 'string' && AXES.includes(v['stereo.axis'])) form.axis = v['stereo.axis'];
    if (angle !== null && angle > 0 && angle <= 360) form.rot_angle_deg = String(angle);
    form.wide_angle = prefBool(v['stereo.wide_angle'], form.wide_angle);
    form.fix_principal_point = prefBool(v['stereo.fix_principal_point'], form.fix_principal_point);
    prefsLoaded = true;
    if (Object.keys(prefsPending).length) schedulePrefsFlush();
    render();
  }

  function isD90() { return form.method === 'device90'; }

  function methodHint() {
    if (isD90()) return '装置中轴固定的 90° 标定：填两相机内参与卷尺基线，采集 A/B 两段后解算。';
    if (form.method === 'joint') return '平行光轴联合标定：收够目标对数即停，板摆稳、清晰即可。';
    if (form.method === 'chain') return '单板链式：分化线拍够后覆盖标准放宽到 4/5，需左右与参考图。';
    return '双板链式：零共视，需 A 板、B 板、同框对与参考对。';
  }

  function stageChoices() {
    return isD90()
      ? [['left', 'A 板'], ['dual_b', 'B 板']]
      : [['left', '左'], ['right', '右'], ['ref', '参考'], ['dual_b', 'B 板'], ['ref_pair', '参考对']];
  }

  function noteHtml() {
    const badge = messageKind === 'ok' ? 'badge-ok' : messageKind === 'warn' ? 'badge-warn' : 'badge-err';
    return `<p class="cam-note" role="status"><span class="${badge}">${esc(message)}</span></p>`;
  }

  // 「实时三维」的诚实说明 + 真实任务信息。原生窗口与页内预览是两条链路：
  // 前者由 run_realtime_stereo.py 自己 cv2.imshow，后者是 preview_host.py。
  // 落盘条件必须说真话：默认 --save-session，但只在退出时三维点 ≥ MIN_SESSION_POINTS(30)
  // 才存会话；点数不够不留条目。按 b 还会另录原始+检测视频。所以「不落盘」是错的，
  // 也不能承诺"每次都落盘"。
  function realtimePanelHtml() {
    const where = '「实时三维」会在本机弹出独立的 OpenCV 原生窗口显示左右画面与三维轨迹；'
      + '本页相机预览不是它的处理帧，点下按钮后请查看那个窗口。退出时三维点足够（≥30）会存成会话，'
      + '按 b 还会录原始+检测画面；点数不够则不留条目，不保证每次运行都落盘。'
      + '启动前会先关闭本页预览进程；关不掉会明确提示，相机此时可能仍被占用。';
    if (!realtimeTask) {
      return `<p class="cam-note">${esc(where)}</p>`;
    }
    const key = realtimeTask.key || '（后端未返回 key）';
    const state = realtimeTask.state || '已提交';
    const log = realtimeTask.log || '';
    const warning = realtimeTask.warning
      ? `<p class="cam-note"><span class="badge-warn">${esc(realtimeTask.warning)}</span></p>`
      : '';
    return `<p class="cam-note">${esc(where)}</p>${warning}
      <p class="cam-note"><strong>任务 key：</strong><span class="mono">${esc(key)}</span>
        <strong>状态：</strong>${esc(state)}</p>
      <p class="cam-note"><strong>日志：</strong><span class="mono">${esc(log || '（后端未返回日志路径）')}</span>
        <button class="btn small" data-stereo-realtime-log type="button" ${log ? '' : 'disabled'}>打开日志</button>
        <button class="btn small" data-stereo-realtime-refresh type="button">刷新状态</button></p>`;
  }

  function realtimeStateText(state, exitCode) {
    if (state === 'running') return '运行中';
    if (state === 'done') return exitCode === null ? '已结束' : `已结束（退出码 ${exitCode}）`;
    if (state === 'failed') return `异常结束（退出码 ${exitCode}）`;
    if (state === 'unknown') return '状态未知（启动超过 1 小时仍未回填结束时间）';
    return state || '（未知）';
  }

  // 启动前关掉 Electron 主进程里的 preview_host 子进程（相机唯一占用者）。
  // 关不掉不阻断启动（与 app.js 的 stopAllPreviews 同口径：失败也继续），
  // 但**必须检查返回值**：previewStopAll() 可能回 {ok:false, error}，不能一律
  // 声称"已关闭"。返回 {ok, message} 交给调用方决定如何如实展示。
  async function stopPreviewsForRealtime() {
    if (!window.shell || typeof window.shell.previewStopAll !== 'function') {
      return { ok: false, message: '没有可用的预览停止接口（旧壳）；相机可能仍被占用，请确认没有别的程序占着相机' };
    }
    try {
      const res = await window.shell.previewStopAll();
      if (res && res.ok === false) {
        return {
          ok: false,
          message: `关闭本页预览失败：${res.error || '未知错误'}；相机可能仍被占用，实时任务可能抢不到相机`,
        };
      }
      return { ok: true, message: '已关闭本页相机预览进程，避免与实时任务争用相机' };
    } catch (error) {
      return {
        ok: false,
        message: `关闭本页预览失败：${error && error.message || error}；相机可能仍被占用，实时任务可能抢不到相机`,
      };
    }
  }

  async function openRealtimeLog() {
    const log = realtimeTask && realtimeTask.log;
    if (!log) { setStatus('后端没有返回日志路径', 'warn'); return; }
    if (!window.shell || typeof window.shell.openPath !== 'function') {
      setStatus(`日志路径：${log}`, 'info');
      return;
    }
    const res = await window.shell.openPath(log);
    if (res && res.ok === false) setStatus(`打开日志失败：${res.error || '未知错误'}（${log}）`, 'warn');
  }

  async function refreshRealtimeStatus() {
    if (!realtimeTask || !realtimeTask.key) return;
    if (!window.shell || !window.shell.daemonCall) {
      realtimeTask.state = '无法读取状态：daemon 不可用';
      render();
      return;
    }
    try {
      const res = await window.shell.daemonCall('task.list', {});
      const items = res && res.ok && res.data && Array.isArray(res.data.items) ? res.data.items : [];
      const hit = items.find((it) => it && it.key === realtimeTask.key);
      realtimeTask.state = hit
        ? realtimeStateText(hit.state, hit.exit_code)
        : '账本中暂未找到（可能仍在启动）';
    } catch (error) {
      realtimeTask.state = `状态读取失败：${error && error.message || error}`;
    }
    render();
  }

  // ---- S7-B：标定质量与不确定度诊断（只读展示，不在此处改写任何标定） ----
  // 事实可能来自顶层、quality 子对象或 status.calibration.stereo，三处都看一遍；
  // 缺失一律显示「—」，不猜数值、不把"没算过"当"很好"。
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

  function stereoFacts() {
    const state = diag.state && typeof diag.state === 'object' ? diag.state : {};
    const nested = state.status && state.status.calibration && state.status.calibration.stereo;
    const direct = state.stereo && typeof state.stereo === 'object' ? state.stereo : {};
    const detail = diag.detail && typeof diag.detail === 'object' ? diag.detail : {};
    return mergeDefined(mergeDefined(nested || {}, direct), detail);
  }

  function rectificationText(facts, state) {
    const mode = String(pickValue(facts, ['rectification', 'stereo_rectification'])
      ?? (state && state.stereo_mode) ?? '');
    if (mode === 'stereo_rectify') return 'stereo_rectify（已校正）';
    if (mode === 'none_raw') return 'none_raw（原始未校正）';
    return mode || '—';
  }

  function preservedWarningsHtml(verdict, warnings) {
    const items = Array.isArray(warnings) ? warnings.filter(Boolean).map((w) => String(w)) : [];
    if (!verdict && !items.length) return '';
    return `<div class="diag-warn-box">
      <strong>原始告警（已保留）</strong>
      ${verdict ? `<p class="mono">原始判定: ${esc(verdict)}</p>` : ''}
      ${items.length ? `<ul class="diag-warn-list">${items.map((w) => `<li>${esc(w)}</li>`).join('')}</ul>` : ''}
    </div>`;
  }

  function renderDiagHtml() {
    if (diag.loading) {
      return `<div class="diag-grid"><span class="cam-note">正在读取诊断…</span></div>`;
    }
    if (diag.error) {
      return `<div class="diag-grid"><span class="badge-err">${esc(diag.error)}</span></div>`;
    }
    const state = diag.state && typeof diag.state === 'object' ? diag.state : {};
    const facts = stereoFacts();
    const rms = pickNumber(facts, ['rms', 'rms_px', 'reprojection_rms']);
    const epi = pickNumber(facts, ['epipolar_rms', 'epipolar_rms_px', 'epipolar']);
    const baseline = pickNumber(facts, ['baseline_mm', 'baseline']);
    const sigma = pickNumber(facts, ['depth_sigma_mm_at_0_6m', 'depth_sigma_mm_0_6m']);
    const grade = String(pickValue(facts, ['grade']) ?? '');
    if (rms === null && epi === null && baseline === null && sigma === null && !grade) {
      return `<div class="diag-grid"><span class="cam-note">尚未读取到双目标定事实（可点「复检并更新诊断」）</span></div>`;
    }
    const rows = [
      ['校正模式 rectification', rectificationText(facts, state)],
      ['重投影 RMS (px)', rms === null ? '—' : rms.toFixed(3)],
      ['极线 RMS (px)', epi === null ? '—' : epi.toFixed(3)],
      ['基线 (mm)', baseline === null ? '—' : baseline.toFixed(2)],
      ['0.6 m 深度 σ (mm)', sigma === null ? '—' : sigma.toFixed(2)],
      ['质量档位', grade || '—'],
    ];
    const grid = rows.map(([label, value]) =>
      `<div class="diag-item"><span class="diag-label">${esc(label)}</span><strong class="mono">${esc(value)}</strong></div>`
    ).join('');
    const adopted = !!pickValue(facts, ['user_adopted']);
    const forced = !!pickValue(facts, ['forced_unusable']);
    const verdict = String(pickValue(facts, ['original_verdict']) ?? '');
    const warnings = pickValue(facts, ['warnings', 'quality_warnings']);
    return `<div class="diag-grid">${grid}</div>
      ${forced ? '<div class="diag-item"><span class="badge-err">标记不可用（强制保存）</span></div>' : ''}
      ${adopted ? `<div class="diag-item"><span class="badge-warn">用户强制采用（已保留原始告警）</span></div>${preservedWarningsHtml(verdict, warnings)}` : ''}`;
  }

  function paintDiag() {
    const host = document.querySelector('#stereo-diag-card');
    if (host) host.innerHTML = renderDiagHtml();
  }

  async function refreshDiag() {
    if (diag.loading) return;
    const gen = loadGeneration;
    diag.loading = true;
    diag.error = '';
    paintDiag();
    const res = await softCall('system.state', {});
    if (gen !== loadGeneration) return;
    diag.state = res && res.ok && res.data ? res.data : null;
    diag.loading = false;
    paintDiag();
  }

  async function verifyAndRefreshDiag() {
    if (diag.loading || busy) return;
    const gen = loadGeneration;
    diag.loading = true;
    diag.error = '';
    paintDiag();
    try {
      const params = form.merged_intrinsics ? { npz: form.merged_intrinsics } : {};
      const data = await call('stereo.verify_calib', params);
      if (gen !== loadGeneration) return;
      diag.detail = data && typeof data === 'object' ? data : {};
      if (ctx.toast) ctx.toast(`复检任务已启动${diag.detail.key ? `：${diag.detail.key}` : ''}`);
      const res = await softCall('system.state', {});
      if (gen !== loadGeneration) return;
      diag.state = res && res.ok && res.data ? res.data : null;
    } catch (error) {
      diag.error = String(error && error.message || error);
      if (ctx.toast) ctx.toast(diag.error);
    } finally {
      diag.loading = false;
      paintDiag();
    }
  }

  function params() {
    const p = {
      mode: form.mode, method: form.method, root: form.root, stage: form.stage,
      cols: Number(form.cols), rows: Number(form.rows),
      square: Number(form.square), target: Number(form.target),
      container: form.container,
      duration: Number(form.duration),
      width: Number(form.width), height: Number(form.height), fps: Number(form.fps),
      exposure_us: Number(form.exposure_us),
      high_speed: !!form.high_speed,
      stationary_px: Number(form.stationary_px),
      min_sharpness: Number(form.min_sharpness),
      relaxed: !!form.relaxed, apply_fov: !!form.apply_fov,
      wide_angle: !!form.wide_angle, fix_principal_point: !!form.fix_principal_point,
      detector: form.detector,
    };
    if (isD90()) {
      p.axis = form.axis;
      p.rot_angle_deg = Number(form.rot_angle_deg);
      if (form.expected_baseline_mm) p.expected_baseline_mm = Number(form.expected_baseline_mm);
      if (form.left_intrinsics) p.left_intrinsics = form.left_intrinsics;
      if (form.right_intrinsics) p.right_intrinsics = form.right_intrinsics;
      if (form.merged_intrinsics) p.merged_intrinsics = form.merged_intrinsics;
    }
    if (!isD90()) p.co_frame_camera = form.co_frame_camera;
    return p;
  }

  function render() {
    const stage = document.querySelector('.stage[data-stage="stereo"]');
    if (!stage) return;
    const open = stage.querySelector('details.adv-details');
    if (open && open.open) advOpen = true;
    const d90 = isD90();

    stage.innerHTML = `<div class="panel wide">
      <div class="panel-head"><div><h2>① 装置检查</h2><p>先确认左右相机与装置几何，再做标定与录制。</p></div>
        <span class="panel-tag">STEREO · DAEMON</span></div>
      <div class="task-bar">
        <button class="btn primary" data-stereo-action="check-setup">装置自检</button>
        <button class="btn" data-stereo-action="verify">复检标定</button>
        <button class="btn" data-stereo-check>检查标定目录</button>
      </div>
    </div>

    <div class="panel wide">
      <div class="panel-head">
        <div><h2>标定质量与不确定度诊断</h2><p>实时展示双目装置质量事实；复检会触发 stereo.verify_calib 并刷新本卡片。</p></div>
        <button class="btn small" id="stereo-diag-verify" type="button" ${diag.loading || busy ? 'disabled' : ''}>复检并更新诊断</button>
      </div>
      <div id="stereo-diag-card" class="diag-card">${renderDiagHtml()}</div>
    </div>

    <div class="panel wide">
      <div class="panel-head"><div><h2>② 标定</h2><p>${esc(methodHint())}</p></div>
        <span class="panel-tag">${d90 ? 'DEVICE90' : esc(form.method.toUpperCase())}</span></div>
      <div class="form-grid-2">
        ${select('mode', '装置模式', [['parallel', '平行'], ['angled', '大角度']])}
        ${select('method', '标定方法', METHODS)}
      </div>
      <div class="form-grid-3">
        <label ${d90 ? 'hidden' : ''}>分化线 张
          <input data-stereo-field="target" type="number" min="1" step="1" value="${esc(form.target)}"></label>
        <label>棋盘列数
          <input data-stereo-field="cols" type="number" min="2" step="1" value="${esc(form.cols)}"></label>
        <label>棋盘行数
          <input data-stereo-field="rows" type="number" min="2" step="1" value="${esc(form.rows)}"></label>
        <label>方格边长 mm
          <input data-stereo-field="square" type="number" min="0.1" step="0.5" value="${esc(form.square)}"></label>
        <label>标定图目录
          <input data-stereo-field="root" value="${esc(form.root)}" placeholder="outputs/chain_frames"></label>
        ${select('stage', '采集阶段', stageChoices())}
      </div>
      ${d90 ? `<div class="form-grid-2">
        ${select('axis', '旋转轴', AXES.map((v) => [v, v.toUpperCase()]))}
        ${input('rot_angle_deg', '旋转角度 °', 'number')}
        ${input('expected_baseline_mm', '预期基线 mm', 'number')}
        ${input('left_intrinsics', 'A 相机内参 JSON')}
        ${input('right_intrinsics', 'B 相机内参 JSON')}
        ${input('merged_intrinsics', '合并内参 / 目录')}
      </div>` : ''}
      <details class="adv-details" ${advOpen ? 'open' : ''}><summary>高级：采集门限 / 镜头模型 / 强制采用</summary><div class="adv-body">
        <div class="form-grid-3">
          ${input('stationary_px', '停稳上限 px', 'number')}
          ${input('min_sharpness', '清晰度下限', 'number')}
        </div>
        ${checkbox('relaxed', '放宽模式（手持拍摄：只放松面积/边距/亮度四项）')}
        ${checkbox('apply_fov', '把 FOV 应用到当前装置的左右相机')}
        ${checkbox('wide_angle', '广角镜头（8 参数畸变）')}
        ${checkbox('fix_principal_point', '固定主点（图像中心）')}
        <div class="form-grid-2" ${d90 ? 'hidden' : ''}>
          ${select('co_frame_camera', '④同框相机', [['left', '左'], ['right', '右']])}
        </div>
        <label class="switch-row"><input data-stereo-field="force_save" type="checkbox" ${form.force_save ? 'checked' : ''}>强制采用标定结果（需确认）</label>
      </div></details>
      <div class="task-bar">
        <button class="btn" data-stereo-action="capture">采集标定板图</button>
        <button class="btn" data-stereo-action="pair-capture">采集同框图</button>
        <button class="btn" data-stereo-action="check-chain">链式输入自检</button>
        <button class="btn primary" data-stereo-action="calibrate">开始标定</button>
        <button class="btn danger" data-stereo-action="force-calibrate">强制采用标定结果…</button>
      </div>
    </div>

    <div class="panel wide">
      <div class="panel-head"><div><h2>③ 录制</h2><p>两路同步录制；宽/高/fps 留空表示用标定档，曝光留空表示不改曝光。</p></div></div>
      <div class="form-grid-3">
        ${select('container', '视频容器', CONTAINERS.map((v) => [v, v]))}
        ${input('duration', '时长 s', 'number')}
        ${input('width', '宽', 'number')}
        ${input('height', '高', 'number')}
        ${input('fps', '帧率', 'number')}
        ${input('exposure_us', '曝光 µs', 'number')}
      </div>
      ${checkbox('high_speed', '高速档（须按该档重标）')}
      <div class="task-bar">
        <button class="btn primary" data-stereo-action="record">开始录制</button>
        <button class="btn" data-stereo-action="realtime">实时三维（原生窗口）</button>
      </div>
      ${realtimePanelHtml()}
    </div>

    <div class="panel wide">
      <div class="panel-head"><div><h2>④ 离线三维分析</h2><p>对一段已录好的会话跑三维，结果可直接进入 3D 查看器。</p></div></div>
      <div class="form-grid-2">
        <label>双目会话列表
          <select id="stereo-sessions">
            <option value="">（选择会话，或手动填写目录）</option>
            ${sessions.map((item) => {
              const value = String(item.path || item.name || item.rel || '');
              return `<option value="${esc(value)}" ${form.session === value ? 'selected' : ''}>${esc(value.split(/[\\/]/).pop() || value)}</option>`;
            }).join('')}
          </select>
        </label>
        ${input('session', '会话目录')}
      </div>
      ${sessionsError ? `<div class="form-error"><svg><use href="#i-warn"/></svg><span>${esc(sessionsError)}</span></div>` : ''}
      <div class="task-bar">
        <button class="btn primary" data-stereo-action="analyze">离线三维分析</button>
        <button class="btn" data-stereo-viewer>跳到 3D 查看器</button>
        <button class="btn" data-stereo-sessions-refresh>刷新会话</button>
      </div>
      ${noteHtml()}
    </div>`;
    stage.querySelectorAll('button').forEach((b) => { b.disabled = busy; });
  }

  async function call(method, params) {
    if (!window.shell || !window.shell.daemonCall) throw new Error('Python daemon unavailable');
    const result = await window.shell.daemonCall(method, params || {});
    if (ctx.onDaemonActivity) ctx.onDaemonActivity(!!(result && result.ok));
    if (!result || !result.ok) {
      const err = result && result.error;
      const text = typeof err === 'string' ? err
        : (err && (err.message || err.code)) || '操作失败';
      throw new Error(String(text) + (result && result.hint ? ` (${result.hint})` : ''));
    }
    return result.data || {};
  }

  function setStatus(text, kind = 'info') {
    message = String(text || '');
    messageKind = kind;
    render();
  }

  async function loadSessions() {
    const gen = loadGeneration;
    try {
      let data;
      try {
        data = await call('stereo.sessions.list', {});
      } catch (error) {
        // 旧守护进程没有专用 RPC 时回落到通用会话列表（只读）。
        data = await call('session.list', { limit: 200 });
      }
      if (gen !== loadGeneration) return;
      sessions = Array.isArray(data.items) ? data.items : [];
      sessionsError = '';
    } catch (error) {
      sessionsError = `会话列表读取失败：${error.message || error}`;
    }
    render();
  }

  async function action(name) {
    if (busy) return;
    if (name === 'force-calibrate'
      && !window.confirm('强制采用未通过质量门槛的标定结果？请确认已检查误差和基线。')) return;
    if (name === 'calibrate' && form.force_save
      && !window.confirm('已勾选「强制采用标定结果」；确认写入正式标定路径？')) return;

    busy = true;
    setStatus('正在提交…');
    try {
      const p = params();
      let method = 'stereo.start';
      let rpcParams;
      // 预览停止的**真实结论**（{ok, message}）。缺省视为成功，只有 realtime 分支会覆盖。
      let previewStatus = { ok: true, message: '' };
      switch (name) {
        case 'capture':
          rpcParams = { ...p, action: 'capture', pair_capture: false };
          break;
        case 'pair-capture':
          rpcParams = { ...p, action: 'capture', pair_capture: true, stage: 'pair' };
          break;
        case 'check-chain':
          rpcParams = { ...p, action: 'check-chain' };
          break;
        case 'calibrate':
        case 'force-calibrate':
          rpcParams = { ...p, action: 'calibrate', force_save: name === 'force-calibrate' || !!form.force_save };
          break;
        case 'record':
          rpcParams = { ...p, action: 'record' };
          break;
        case 'analyze':
          rpcParams = { ...p, action: 'analyze', session: form.session || undefined };
          break;
        case 'check-setup':
          method = 'stereo.check_setup';
          rpcParams = { mode: form.mode, cols: p.cols, rows: p.rows, square: p.square,
            width: p.width, height: p.height, fps: p.fps };
          break;
        case 'verify':
          method = 'stereo.verify_calib';
          rpcParams = form.merged_intrinsics ? { npz: form.merged_intrinsics } : {};
          break;
        case 'realtime': {
          // 后端 realtime 只认 color / motion，与标定方法不是同一枚举。
          // 先关 Electron 的 preview_host（相机唯一占用者），**检查返回值**：
          // 关不掉也按项目行为继续启动（与 app.js 同口径），但要把失败说出来。
          previewStatus = await stopPreviewsForRealtime();
          method = 'stereo.realtime.start';
          // **只传 UI 真正有值的字段**：Number('') === 0 会被后端当成显式 0
          // （width/height/fps 的 0 非法）—— 空控件等于"沿用后端默认"。
          rpcParams = { method: form.detector || 'color', high_speed: !!form.high_speed };
          for (const key of ['width', 'height', 'fps', 'exposure_us']) {
            const text = String(form[key] ?? '').trim();
            if (text) rpcParams[key] = Number(text);
          }
          realtimeTask = { key: '', state: previewStatus.message, log: '', startedAt: '' };
          break;
        }
        default:
          throw new Error(`未知操作：${name}`);
      }
      const data = await call(method, rpcParams);
      const key = data.key || data.pid || '';
      if (name === 'realtime') {
        const released = Number(data.released_previews || 0);
        const previewWarn = previewStatus.ok === false;
        realtimeTask = {
          key: data.key || '',
          log: data.log_path || data.log || '',
          state: '已启动（点「刷新状态」查看运行状态）',
          warning: previewWarn ? previewStatus.message : '',
          startedAt: new Date().toLocaleTimeString('en-GB', { hour12: false }),
        };
        const extra = released > 0 ? `；已释放守护进程预览源 ${released} 个` : '';
        // 按项目行为继续启动了，但预览关不掉时**不能虚报成功**：明确说相机可能被占用。
        const previewLine = previewWarn ? `；⚠ ${previewStatus.message}` : '';
        setStatus(`实时三维已启动${key ? `（任务 ${key}）` : ''}：请到本机弹出的 OpenCV 原生窗口查看画面${extra}${previewLine}`,
          previewWarn ? 'warn' : 'ok');
        if (ctx.toast) ctx.toast(message);
        if (ctx.onChanged) ctx.onChanged();
        await refreshRealtimeStatus();
        return;
      }
      setStatus(`任务已启动${key ? `：${key}` : ''}`, 'ok');
      if (ctx.toast) ctx.toast(message);
      if (ctx.onChanged) ctx.onChanged();
      if (name === 'analyze' && ctx.navigate) ctx.navigate('viewer3d');
    } catch (error) {
      if (name === 'realtime' && realtimeTask) {
        realtimeTask.state = `启动失败：${error.message || error}`;
      }
      setStatus(`失败：${error.message || error}`, 'warn');
      if (ctx.toast) ctx.toast(message);
    } finally {
      busy = false;
      render();
    }
  }

  async function validate() {
    if (busy) return;
    busy = true;
    setStatus('正在检查…');
    try {
      const result = await call('stereo.validate', params());
      const missing = Array.isArray(result.missing) ? result.missing : [];
      setStatus(result.ok ? '标定目录齐备' : `缺少：${missing.join('、') || '未知项'}`,
        result.ok ? 'ok' : 'warn');
    } catch (error) {
      setStatus(`检查失败：${error.message || error}`, 'warn');
    } finally {
      busy = false;
      render();
    }
  }

  function bindEvents() {
    const stage = document.querySelector('.stage[data-stage="stereo"]');
    if (!stage || boundRoot === stage) return;
    boundRoot = stage;

    const readField = (target) => (target.type === 'checkbox' ? target.checked : target.value);

    stage.addEventListener('input', (event) => {
      const key = event.target && event.target.dataset && event.target.dataset.stereoField;
      if (!key) return;
      form[key] = readField(event.target);
      queuePref(key, form[key]);
    });

    stage.addEventListener('change', (event) => {
      const key = event.target && event.target.dataset && event.target.dataset.stereoField;
      if (!key) return;
      form[key] = readField(event.target);
      queuePref(key, form[key]);
      if (key === 'method') {
        // 方法切换：回到 A 板 / 左路，device90 自动隐藏「分化线」与「④同框相机」。
        const details = stage.querySelector('details.adv-details');
        advOpen = !!(details && details.open);
        form.stage = 'left';
        form.pair_capture = false;
        render();
      }
    });

    stage.addEventListener('click', (event) => {
      const target = event.target;
      const actionEl = target.closest('[data-stereo-action]');
      if (actionEl) { void action(actionEl.dataset.stereoAction); return; }
      if (target.closest('[data-stereo-viewer]')) {
        if (ctx.navigate) ctx.navigate('viewer3d');
        return;
      }
      if (target.closest('#stereo-diag-verify')) { void verifyAndRefreshDiag(); return; }
      if (target.closest('[data-stereo-check]')) { void validate(); return; }
      if (target.closest('[data-stereo-sessions-refresh]')) { void loadSessions(); return; }
      if (target.closest('[data-stereo-realtime-refresh]')) { void refreshRealtimeStatus(); return; }
      if (target.closest('[data-stereo-realtime-log]')) { void openRealtimeLog(); return; }
    });

    stage.addEventListener('change', (event) => {
      if (event.target && event.target.id === 'stereo-sessions') {
        form.session = event.target.value;
        render();
      }
    });
  }

  window.Views.stereo = {
    init(context) {
      ctx = context || {};
      bindEvents();
      render();
      void loadSessions();
    },
    render() {
      bindEvents();
      render();
    },
    activate() {
      loadGeneration += 1;
      diag.loading = false;
      bindEvents();
      render();
      void loadPrefs();
      void refreshDiag();
    },
    deactivate() {
      loadGeneration += 1;
      diag.loading = false;
    },
  };
})();
