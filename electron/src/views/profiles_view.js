'use strict';

// 模块化视图：装置档案管理（Rig Profiles Manager），由 daemon_v1 驱动。
// 挂载到 window.Views.profiles，由 app.js 路由与语言切换驱动。

(function () {
  window.Views = window.Views || {};

  const I18N = {
    'zh-CN': {
      listTitle: '装置档案列表',
      listSub: '管理多套双目装置的采集档、标定路径、相机绑定与单目内参',
      newBtn: '新建档案',
      refreshBtn: '刷新',
      activeBadge: '当前使用',
      modeParallel: '平行',
      modeAngled: '大角度',
      captureAuto: '自适应分辨率 / 帧率',
      calibCalibrated: '已标定',
      calibUncalibrated: '未标定',
      calibPathMismatch: '路径缺失',
      calibModeConflict: '模式冲突',
      specBaseline: '基线',
      specAngle: '夹角',
      specEpipolar: '极线',
      camerasLabel: '绑定相机',
      camLeft: '左',
      camRight: '右',
      camDefault: '全局默认',
      intrinsicsLabel: '单目内参',
      intrLeft: '左内参',
      intrRight: '右内参',
      calibPathLabel: '标定路径',
      btnSetActive: '设为当前',
      btnEdit: '编辑',
      btnDelete: '删除',
      emptyList: '还没有装置档案。点击右上角「新建档案」创建第一套装置配置。',
      loading: '正在从 daemon_v1 读取装置档案…',
      daemonErr: '无法读取装置档案',
      formCreateTitle: '新建装置档案',
      formEditTitle: '编辑装置档案',
      formSub: '参数将由 daemon_v1 校验并写入 config/profiles.json',
      fieldName: '档案名称',
      fieldNamePlaceholder: '例如：parallel-desk 或 angled-90',
      fieldMode: '双目模式',
      fieldWidth: '采集宽度 (px)',
      fieldHeight: '采集高度 (px)',
      fieldFps: '帧率 (fps)',
      fieldOptional: '留空=默认',
      fieldCalibPath: '标定路径（仓库相对路径）',
      fieldCalibPlaceholder: 'config/stereo_calibration',
      fieldLeftCam: '左相机（角色或名称）',
      fieldRightCam: '右相机（角色或名称）',
      fieldCamPlaceholder: '留空沿用全局 left / right',
      fieldLeftIntr: '左单目内参路径',
      fieldRightIntr: '右单目内参路径',
      fieldIntrPlaceholder: '留空=不指定',
      fieldNotes: '备注',
      fieldNotesPlaceholder: '镜头型号、支架位置或其他说明…',
      btnBrowse: '浏览…',
      btnClear: '清空',
      btnSave: '保存档案',
      btnSaving: '保存中…',
      btnCancel: '取消',
      confirmDelete: '确定要删除装置档案「{name}」吗？此操作不会删除标定数据文件。',
      toastActivated: '已切换当前装置档案',
      toastSaved: '装置档案已保存',
      toastDeleted: '装置档案已删除',
      errNameRequired: '请输入档案名称',
      errWidthHeightPair: '采集宽度和高度必须同时填写，或同时留空',
      errPositiveInt: '宽、高、帧率必须是正整数',
      errCalibOutsideRepo: '标定路径必须在项目仓库内（已忽略仓库外文件）',
      pickCalibTitle: '选择双目标定文件',
      pickIntrTitle: '选择单目内参文件',
      noSelectionHint: '点击左侧任意档案的「编辑」，或点「新建档案」在此配置参数。',
      fovTitle: 'FOV 管理与标定同步',
      fovSub: '查看当前装置档案的两路视场差记录、裁剪参数与标定联动状态',
      fovProfile: '装置档案',
      fovEnabled: '把这份 FOV 应用到当前装置的左右相机（标定与录制都服从）',
      fovScale: '尺度 left→right',
      fovCrop: '裁剪框 (x,y,w,h)',
      fovTarget: '共同输出尺寸 (w,h)',
      fovMargin: '裁剪余量 (左/上/右/下)',
      fovDeg: '视场角标注 (°)',
      fovSource: '来源',
      fovCalibState: '标定状态',
      fovCalibPath: '标定路径',
      fovCalibSpecs: '标定摘要',
      fovCalibRecord: '标定自带 FOV',
      fovCalibMatch: '标定与档案一致',
      fovStatusApplied: '已应用',
      fovStatusStored: '已记录未应用',
      fovStatusEmpty: '无记录',
      fovStatusNoActive: '未选择装置',
      fovYes: '是',
      fovNo: '否',
      fovUnknown: '—',
      btnFovRefresh: '刷新联动',
      btnFovSave: '保存 FOV',
      btnFovSync: '从标定同步',
      btnFovReset: '清除记录',
      toastFovSaved: 'FOV 已保存',
      toastFovSynced: '标定 FOV 已同步到装置档案',
      toastFovReset: 'FOV 记录已清除，应用开关已关闭',
      fovDaemonErr: '无法读取 FOV 状态',
      errFovFields: '裁剪框需 4 个整数 (x,y,w,h)，输出尺寸需 2 个正整数，尺度需为正数',
      confirmFovReset: '确定清除当前装置档案的 FOV 记录并关闭应用开关吗？',
    },
    'en-US': {
      listTitle: 'Rig Profiles',
      listSub: 'Manage capture settings, calibration paths, camera bindings and intrinsics',
      newBtn: 'New Profile',
      refreshBtn: 'Refresh',
      activeBadge: 'ACTIVE',
      modeParallel: 'Parallel',
      modeAngled: 'Angled',
      captureAuto: 'Auto resolution / FPS',
      calibCalibrated: 'Calibrated',
      calibUncalibrated: 'Uncalibrated',
      calibPathMismatch: 'Path missing',
      calibModeConflict: 'Mode conflict',
      specBaseline: 'Baseline',
      specAngle: 'Angle',
      specEpipolar: 'Epipolar',
      camerasLabel: 'Bound cameras',
      camLeft: 'L',
      camRight: 'R',
      camDefault: 'global default',
      intrinsicsLabel: 'Mono intrinsics',
      intrLeft: 'L intrinsics',
      intrRight: 'R intrinsics',
      calibPathLabel: 'Calibration path',
      btnSetActive: 'Set Active',
      btnEdit: 'Edit',
      btnDelete: 'Delete',
      emptyList: 'No rig profiles yet. Click "New Profile" to create your first rig.',
      loading: 'Loading rig profiles via daemon_v1…',
      daemonErr: 'Failed to load rig profiles',
      formCreateTitle: 'New Rig Profile',
      formEditTitle: 'Edit Rig Profile',
      formSub: 'Validated and saved to config/profiles.json via daemon_v1',
      fieldName: 'Profile name',
      fieldNamePlaceholder: 'e.g. parallel-desk or angled-90',
      fieldMode: 'Stereo mode',
      fieldWidth: 'Width (px)',
      fieldHeight: 'Height (px)',
      fieldFps: 'FPS',
      fieldOptional: 'empty = auto',
      fieldCalibPath: 'Calibration path (repo-relative)',
      fieldCalibPlaceholder: 'config/stereo_calibration',
      fieldLeftCam: 'Left camera (role or name)',
      fieldRightCam: 'Right camera (role or name)',
      fieldCamPlaceholder: 'empty = global left / right',
      fieldLeftIntr: 'Left mono intrinsics path',
      fieldRightIntr: 'Right mono intrinsics path',
      fieldIntrPlaceholder: 'empty = none',
      fieldNotes: 'Notes',
      fieldNotesPlaceholder: 'Lens, mounting setup or remarks…',
      btnBrowse: 'Browse…',
      btnClear: 'Clear',
      btnSave: 'Save Profile',
      btnSaving: 'Saving…',
      btnCancel: 'Cancel',
      confirmDelete: 'Delete rig profile "{name}"? Calibration files on disk will not be removed.',
      toastActivated: 'Active rig profile updated',
      toastSaved: 'Rig profile saved',
      toastDeleted: 'Rig profile deleted',
      errNameRequired: 'Profile name is required',
      errWidthHeightPair: 'Width and height must both be set, or both left empty',
      errPositiveInt: 'Width, height and FPS must be positive integers',
      errCalibOutsideRepo: 'Calibration path must be inside the repository',
      pickCalibTitle: 'Select Stereo Calibration File',
      pickIntrTitle: 'Select Mono Intrinsics File',
      noSelectionHint: 'Click "Edit" on any profile or "New Profile" to configure here.',
      fovTitle: 'FOV Manager & Calibration Sync',
      fovSub: 'Inspect the active rig\'s FOV record, crop parameters and calibration linkage',
      fovProfile: 'Rig profile',
      fovEnabled: 'Apply this FOV to both cameras of the active rig (calibration and recording follow it)',
      fovScale: 'Scale left→right',
      fovCrop: 'Crop rect (x,y,w,h)',
      fovTarget: 'Shared output size (w,h)',
      fovMargin: 'Crop margins (L/T/R/B)',
      fovDeg: 'FOV angle annotation (°)',
      fovSource: 'Source',
      fovCalibState: 'Calibration state',
      fovCalibPath: 'Calibration path',
      fovCalibSpecs: 'Calibration specs',
      fovCalibRecord: 'Calibration has FOV',
      fovCalibMatch: 'Calibration matches profile',
      fovStatusApplied: 'Applied',
      fovStatusStored: 'Stored (not applied)',
      fovStatusEmpty: 'No record',
      fovStatusNoActive: 'No active rig',
      fovYes: 'Yes',
      fovNo: 'No',
      fovUnknown: '—',
      btnFovRefresh: 'Refresh linkage',
      btnFovSave: 'Save FOV',
      btnFovSync: 'Sync from calibration',
      btnFovReset: 'Clear record',
      toastFovSaved: 'FOV saved',
      toastFovSynced: 'Calibration FOV synced to the rig profile',
      toastFovReset: 'FOV record cleared and apply flag disabled',
      fovDaemonErr: 'Failed to read FOV state',
      errFovFields: 'Crop rect needs 4 integers (x,y,w,h), output size 2 positive integers, scale a positive number',
      confirmFovReset: 'Clear the FOV record of this rig profile and disable its apply flag?',
    },
  };

  let hostCtx = null;
  let boundRoot = null;
  // 离开页面后迟到的 profile.list / fov.get 不得覆盖新页面的状态。
  let loadGeneration = 0;

  const viewState = {
    loading: false,
    saving: false,
    error: '',
    active: null,
    items: [],
    drawerOpen: false,
    editingName: null, // null = creating new, string = editing existing
    formError: '',
    form: emptyForm(),
    fov: null,
    fovLoading: false,
    fovSaving: false,
    fovError: '',
    fovForm: emptyFovForm(),
  };

  function emptyFovForm() {
    return {
      profile: '',
      enabled: false,
      crop_rect: '',
      target_size: '',
      scale: '',
      fov_deg: '',
      source: '',
    };
  }

  function emptyForm() {
    return {
      name: '',
      stereo_mode: 'parallel',
      width: '',
      height: '',
      fps: '',
      calibration_path: '',
      left_camera: '',
      right_camera: '',
      left_intrinsics_path: '',
      right_intrinsics_path: '',
      notes: '',
    };
  }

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

  function normalizeCalibStatus(item) {
    const raw = item.calibration_status ?? item.calib_status;
    let code = 'uncalibrated';
    let detail = '';
    if (typeof raw === 'string' && raw) {
      code = raw;
    } else if (raw && typeof raw === 'object') {
      code = raw.code || raw.status || 'uncalibrated';
      detail = raw.detail || raw.message || '';
    }
    const map = {
      calibrated: { cls: 'calibrated', label: tr('calibCalibrated') },
      uncalibrated: { cls: 'uncalibrated', label: tr('calibUncalibrated') },
      path_mismatch: { cls: 'path-mismatch', label: tr('calibPathMismatch') },
      mode_conflict: { cls: 'mode-conflict', label: tr('calibModeConflict') },
    };
    const info = map[code] || map.uncalibrated;
    return { code, cls: info.cls, label: info.label, detail };
  }

  function extractSpecs(item) {
    const specs = item.calibration_specs || item.specs || item.calibration || {};
    const baseline = specs.baseline_mm ?? item.baseline_mm;
    const angle = specs.angle_deg ?? item.angle_deg;
    const epipolar = specs.epipolar_px ?? specs.epipolar_mean_px ?? specs.epipolar_err_px ?? item.epipolar_px;
    const parts = [];
    if (baseline != null && Number.isFinite(Number(baseline))) {
      parts.push(`${tr('specBaseline')} ${Number(baseline).toFixed(1)} mm`);
    }
    if (angle != null && Number.isFinite(Number(angle))) {
      parts.push(`${tr('specAngle')} ${Number(angle).toFixed(1)}°`);
    }
    if (epipolar != null && Number.isFinite(Number(epipolar))) {
      parts.push(`${tr('specEpipolar')} ${Number(epipolar).toFixed(2)} px`);
    }
    return parts;
  }

  function intrinsicsExists(item, side) {
    const direct = item[`${side}_intrinsics_exists`];
    if (typeof direct === 'boolean') return direct;
    if (item.intrinsics_exists && typeof item.intrinsics_exists[side] === 'boolean') {
      return item.intrinsics_exists[side];
    }
    if (item.intrinsics && item.intrinsics[side] && typeof item.intrinsics[side].exists === 'boolean') {
      return item.intrinsics[side].exists;
    }
    return null;
  }

  function formatCapture(item) {
    const hasSize = item.width && item.height;
    const size = hasSize ? `${item.width}×${item.height}` : '';
    const fps = item.fps ? `${item.fps} fps` : '';
    if (size && fps) return `${size} @ ${fps}`;
    if (size) return size;
    if (fps) return `@ ${fps}`;
    return tr('captureAuto');
  }

  function renderProfileCard(item) {
    const isActive = viewState.active && item.name === viewState.active;
    const isEditing = viewState.drawerOpen && viewState.editingName === item.name;
    const modeLabel = item.stereo_mode === 'angled' ? tr('modeAngled') : tr('modeParallel');
    const calib = normalizeCalibStatus(item);
    const specs = extractSpecs(item);
    const leftCam = item.left_camera || tr('camDefault');
    const rightCam = item.right_camera || tr('camDefault');
    const leftIntr = item.left_intrinsics_path || '';
    const rightIntr = item.right_intrinsics_path || '';
    const leftOk = intrinsicsExists(item, 'left');
    const rightOk = intrinsicsExists(item, 'right');

    const intrBadge = (exists) => {
      if (exists === true) return '<span class="path-ok" title="Exists">✓</span>';
      if (exists === false) return '<span class="path-miss" title="Missing">✗</span>';
      return '';
    };

    const intrHtml = (leftIntr || rightIntr)
      ? `<div class="profile-meta-row">
          <span class="meta-k">${esc(tr('intrinsicsLabel'))}</span>
          <div class="intrinsics-list mono">
            ${leftIntr ? `<span class="intrinsics-item">${esc(tr('intrLeft'))}: ${esc(leftIntr)} ${intrBadge(leftOk)}</span>` : ''}
            ${rightIntr ? `<span class="intrinsics-item">${esc(tr('intrRight'))}: ${esc(rightIntr)} ${intrBadge(rightOk)}</span>` : ''}
          </div>
        </div>`
      : '';

    const calibPathHtml = item.calibration_path
      ? `<div class="profile-meta-row">
          <span class="meta-k">${esc(tr('calibPathLabel'))}</span>
          <span class="mono meta-v">${esc(item.calibration_path)}</span>
        </div>`
      : '';

    const specsHtml = specs.length
      ? `<div class="profile-specs mono">${specs.map((s) => `<span>${esc(s)}</span>`).join('')}</div>`
      : '';

    return `<article class="profile-card ${isActive ? 'active' : ''} ${isEditing ? 'editing' : ''}" data-profile-name="${esc(item.name)}">
      <div class="profile-card-head">
        <div class="profile-title-wrap">
          <strong class="profile-name">${esc(item.name)}</strong>
          ${isActive ? `<span class="active-badge">${esc(tr('activeBadge'))}</span>` : ''}
          <span class="mode-badge ${item.stereo_mode === 'angled' ? 'angled' : 'parallel'}">${esc(modeLabel)}</span>
        </div>
        <span class="calib-pill ${esc(calib.cls)}" ${calib.detail ? `title="${esc(calib.detail)}"` : ''}>${esc(calib.label)}</span>
      </div>

      <div class="profile-meta">
        <div class="profile-meta-row">
          <span class="meta-k">Capture</span>
          <span class="mono meta-v">${esc(formatCapture(item))}</span>
        </div>
        <div class="profile-meta-row">
          <span class="meta-k">${esc(tr('camerasLabel'))}</span>
          <span class="mono meta-v">${esc(tr('camLeft'))}: ${esc(leftCam)} · ${esc(tr('camRight'))}: ${esc(rightCam)}</span>
        </div>
        ${calibPathHtml}
        ${intrHtml}
      </div>

      ${specsHtml}
      ${item.notes ? `<div class="profile-notes">${esc(item.notes)}</div>` : ''}

      <div class="profile-actions">
        <button class="btn small ${isActive ? '' : 'primary'}" data-prof-activate="${esc(item.name)}" ${isActive ? 'disabled' : ''}>
          <svg><use href="#i-check"/></svg><span>${esc(tr('btnSetActive'))}</span>
        </button>
        <button class="btn small" data-prof-edit="${esc(item.name)}">
          <svg><use href="#i-sliders"/></svg><span>${esc(tr('btnEdit'))}</span>
        </button>
        <button class="btn small danger" data-prof-delete="${esc(item.name)}">
          <svg><use href="#i-close"/></svg><span>${esc(tr('btnDelete'))}</span>
        </button>
      </div>
    </article>`;
  }

  function renderDrawer() {
    if (!viewState.drawerOpen) {
      return `<div class="panel profile-drawer idle">
        <div class="panel-head">
          <div><h2>${esc(tr('formCreateTitle'))}</h2><p>${esc(tr('formSub'))}</p></div>
        </div>
        <div class="empty-line">${esc(tr('noSelectionHint'))}</div>
        <div class="drawer-idle-action">
          <button class="btn primary" id="prof-new-inline"><svg><use href="#i-spark"/></svg><span>${esc(tr('newBtn'))}</span></button>
        </div>
      </div>`;
    }
    const f = viewState.form;
    const isEdit = viewState.editingName !== null;
    const title = isEdit ? `${tr('formEditTitle')}: ${viewState.editingName}` : tr('formCreateTitle');

    return `<div class="panel profile-drawer open">
      <div class="panel-head">
        <div><h2>${esc(title)}</h2><p>${esc(tr('formSub'))}</p></div>
        <button class="icon-btn ghost" id="prof-form-close" title="${esc(tr('btnCancel'))}"><svg><use href="#i-close"/></svg></button>
      </div>
      ${viewState.formError ? `<div class="form-error"><svg><use href="#i-warn"/></svg><span>${esc(viewState.formError)}</span></div>` : ''}
      <div class="form-grid">
        <label class="span-2-field">${esc(tr('fieldName'))}
          <input id="pf-name" value="${esc(f.name)}" placeholder="${esc(tr('fieldNamePlaceholder'))}" ${isEdit ? 'readonly' : ''}>
        </label>
        <label>${esc(tr('fieldMode'))}
          <select id="pf-mode">
            <option value="parallel" ${f.stereo_mode === 'parallel' ? 'selected' : ''}>${esc(tr('modeParallel'))} (parallel)</option>
            <option value="angled" ${f.stereo_mode === 'angled' ? 'selected' : ''}>${esc(tr('modeAngled'))} (angled)</option>
          </select>
        </label>
        <label>${esc(tr('fieldFps'))}
          <input id="pf-fps" type="number" min="1" step="1" value="${esc(f.fps)}" placeholder="${esc(tr('fieldOptional'))}">
        </label>
        <label>${esc(tr('fieldWidth'))}
          <input id="pf-width" type="number" min="1" step="1" value="${esc(f.width)}" placeholder="${esc(tr('fieldOptional'))}">
        </label>
        <label>${esc(tr('fieldHeight'))}
          <input id="pf-height" type="number" min="1" step="1" value="${esc(f.height)}" placeholder="${esc(tr('fieldOptional'))}">
        </label>
        <label class="span-2-field">${esc(tr('fieldCalibPath'))}
          <div class="input-browse-row">
            <input id="pf-calib" class="mono" value="${esc(f.calibration_path)}" placeholder="${esc(tr('fieldCalibPlaceholder'))}">
            <button type="button" class="btn small" data-prof-browse="calibration_path">${esc(tr('btnBrowse'))}</button>
            <button type="button" class="btn small" data-prof-clear="calibration_path">${esc(tr('btnClear'))}</button>
          </div>
        </label>
        <label>${esc(tr('fieldLeftCam'))}
          <input id="pf-left-cam" value="${esc(f.left_camera)}" placeholder="${esc(tr('fieldCamPlaceholder'))}">
        </label>
        <label>${esc(tr('fieldRightCam'))}
          <input id="pf-right-cam" value="${esc(f.right_camera)}" placeholder="${esc(tr('fieldCamPlaceholder'))}">
        </label>
        <label class="span-2-field">${esc(tr('fieldLeftIntr'))}
          <div class="input-browse-row">
            <input id="pf-left-intr" class="mono" value="${esc(f.left_intrinsics_path)}" placeholder="${esc(tr('fieldIntrPlaceholder'))}">
            <button type="button" class="btn small" data-prof-browse="left_intrinsics_path">${esc(tr('btnBrowse'))}</button>
            <button type="button" class="btn small" data-prof-clear="left_intrinsics_path">${esc(tr('btnClear'))}</button>
          </div>
        </label>
        <label class="span-2-field">${esc(tr('fieldRightIntr'))}
          <div class="input-browse-row">
            <input id="pf-right-intr" class="mono" value="${esc(f.right_intrinsics_path)}" placeholder="${esc(tr('fieldIntrPlaceholder'))}">
            <button type="button" class="btn small" data-prof-browse="right_intrinsics_path">${esc(tr('btnBrowse'))}</button>
            <button type="button" class="btn small" data-prof-clear="right_intrinsics_path">${esc(tr('btnClear'))}</button>
          </div>
        </label>
        <label class="span-2-field">${esc(tr('fieldNotes'))}
          <textarea id="pf-notes" rows="2" placeholder="${esc(tr('fieldNotesPlaceholder'))}">${esc(f.notes)}</textarea>
        </label>
      </div>
      <div class="drawer-actions">
        <button class="btn primary" id="prof-form-save" ${viewState.saving ? 'disabled' : ''}>
          <svg><use href="#i-check"/></svg><span>${esc(viewState.saving ? tr('btnSaving') : tr('btnSave'))}</span>
        </button>
        <button class="btn" id="prof-form-cancel" ${viewState.saving ? 'disabled' : ''}>${esc(tr('btnCancel'))}</button>
      </div>
    </div>`;
  }

  function fovStatusLabel(status) {
    const map = {
      applied: 'fovStatusApplied',
      stored: 'fovStatusStored',
      empty: 'fovStatusEmpty',
      no_active_profile: 'fovStatusNoActive',
    };
    return tr(map[status] || 'fovStatusEmpty');
  }

  function fovBadgeClass(status) {
    if (status === 'applied') return 'badge-ok';
    if (status === 'stored') return 'badge-warn';
    if (status === 'empty' || status === 'no_active_profile') return 'badge-err';
    return '';
  }

  function fovMetaRow(label, value, isMono) {
    return `<div class="profile-meta-row">
      <span class="meta-k">${esc(label)}</span>
      <span class="meta-v ${isMono ? 'mono' : ''}">${esc(value)}</span>
    </div>`;
  }

  function renderFovPanel() {
    const s = viewState.fov;
    const f = viewState.fovForm;
    const calib = s && s.calibration;
    const status = s ? s.status : 'no_active_profile';
    const margin = s && s.margin;
    const marginText = margin
      ? `${margin.left}/${margin.top}/${margin.right}/${margin.bottom}` : tr('fovUnknown');
    const rectText = Array.isArray(s && s.crop_rect)
      ? s.crop_rect.join(', ') : tr('fovUnknown');
    const targetText = Array.isArray(s && s.target_size)
      ? s.target_size.join(' × ') : tr('fovUnknown');
    const scaleText = (s && s.scale != null && Number.isFinite(Number(s.scale)))
      ? Number(s.scale).toFixed(4) : tr('fovUnknown');
    const calibLabel = calib ? (calib.label || calib.state) : tr('fovUnknown');
    const calibPath = calib && calib.path ? calib.path : tr('fovUnknown');
    const specs = calib && calib.specs_inline ? calib.specs_inline : tr('fovUnknown');
    const calibFov = calib ? (calib.has_fov_record ? tr('fovYes') : tr('fovNo')) : tr('fovUnknown');
    const calibMatch = calib && calib.fov_matches === true ? tr('fovYes')
      : calib && calib.fov_matches === false ? tr('fovNo') : tr('fovUnknown');

    return `<div class="panel fov-panel" id="fov-panel">
      <div class="panel-head">
        <div>
          <h2>${esc(tr('fovTitle'))}</h2>
          <p>${esc(tr('fovSub'))}</p>
        </div>
        <div class="panel-head-actions">
          <span class="panel-tag ${fovBadgeClass(status)}">${esc(fovStatusLabel(status))}</span>
          <button class="btn small" id="fov-refresh" ${viewState.fovLoading || viewState.fovSaving ? 'disabled' : ''}>
            <svg><use href="#i-refresh"/></svg><span>${esc(tr('btnFovRefresh'))}</span>
          </button>
        </div>
      </div>
      ${viewState.fovError ? `<div class="form-error"><svg><use href="#i-warn"/></svg><span>${esc(viewState.fovError)}</span></div>` : ''}

      <div class="profile-meta">
        ${fovMetaRow(tr('fovProfile'), (s && s.profile) || tr('fovUnknown'))}
        ${fovMetaRow(tr('fovScale'), scaleText, true)}
        ${fovMetaRow(tr('fovCrop'), rectText, true)}
        ${fovMetaRow(tr('fovTarget'), targetText, true)}
        ${fovMetaRow(tr('fovMargin'), marginText, true)}
        ${fovMetaRow(tr('fovSource'), (s && s.source) || tr('fovUnknown'))}
        ${fovMetaRow(tr('fovCalibState'), calibLabel)}
        ${fovMetaRow(tr('fovCalibPath'), calibPath, true)}
        ${fovMetaRow(tr('fovCalibSpecs'), specs, true)}
        ${fovMetaRow(tr('fovCalibRecord'), calibFov)}
        ${fovMetaRow(tr('fovCalibMatch'), calibMatch)}
      </div>

      <div class="form-grid">
        <label class="switch-row span-2-field">
          <input type="checkbox" id="fov-enabled" ${f.enabled ? 'checked' : ''} ${!s || !s.has_record ? 'disabled' : ''}>
          ${esc(tr('fovEnabled'))}
        </label>
        <label>${esc(tr('fovCrop'))}
          <input id="fov-crop-rect" class="mono" value="${esc(f.crop_rect)}" placeholder="0, 0, 1684, 978">
        </label>
        <label>${esc(tr('fovTarget'))}
          <input id="fov-target-size" class="mono" value="${esc(f.target_size)}" placeholder="1684, 978">
        </label>
        <label>${esc(tr('fovScale'))}
          <input id="fov-scale" type="number" step="0.0001" value="${esc(f.scale)}" placeholder="0.667">
        </label>
        <label>${esc(tr('fovDeg'))}
          <input id="fov-deg" type="number" step="0.1" value="${esc(f.fov_deg)}" placeholder="60">
        </label>
        <label class="span-2-field">${esc(tr('fovSource'))}
          <input id="fov-source" class="mono" value="${esc(f.source)}" placeholder="manual">
        </label>
      </div>

      <div class="drawer-actions">
        <button class="btn primary" id="fov-save" ${viewState.fovSaving ? 'disabled' : ''}>
          <svg><use href="#i-check"/></svg><span>${esc(tr('btnFovSave'))}</span>
        </button>
        <button class="btn" id="fov-sync" ${!calib || !calib.fov_record || viewState.fovSaving ? 'disabled' : ''}>
          <svg><use href="#i-refresh"/></svg><span>${esc(tr('btnFovSync'))}</span>
        </button>
        <button class="btn danger" id="fov-reset" ${!s || !s.has_record || viewState.fovSaving ? 'disabled' : ''}>
          <svg><use href="#i-close"/></svg><span>${esc(tr('btnFovReset'))}</span>
        </button>
      </div>
    </div>`;
  }

  function render() {
    const stage = document.querySelector('.stage[data-stage="profiles"]');
    if (!stage) return;

    let bodyHtml = '';
    if (viewState.loading && !viewState.items.length) {
      bodyHtml = `<div class="empty-line">${esc(tr('loading'))}</div>`;
    } else if (viewState.error && !viewState.items.length) {
      bodyHtml = `<div class="form-error"><svg><use href="#i-warn"/></svg><span>${esc(tr('daemonErr'))}: ${esc(viewState.error)}</span></div>`;
    } else if (!viewState.items.length) {
      bodyHtml = `<div class="empty-line">${esc(tr('emptyList'))}</div>`;
    } else {
      bodyHtml = `<div class="profiles-grid">${viewState.items.map(renderProfileCard).join('')}</div>`;
    }

    stage.innerHTML = `<div class="panel">
      <div class="panel-head">
        <div>
          <h2>${esc(tr('listTitle'))}</h2>
          <p>${esc(tr('listSub'))}</p>
        </div>
        <div class="panel-head-actions">
          <span class="panel-tag">${viewState.items.length}</span>
          <button class="btn small" id="prof-refresh"><svg><use href="#i-refresh"/></svg><span>${esc(tr('refreshBtn'))}</span></button>
          <button class="btn small primary" id="prof-new"><svg><use href="#i-spark"/></svg><span>${esc(tr('newBtn'))}</span></button>
        </div>
      </div>
      ${viewState.error && viewState.items.length ? `<div class="form-error"><svg><use href="#i-warn"/></svg><span>${esc(viewState.error)}</span></div>` : ''}
      ${bodyHtml}
    </div>
    ${renderFovPanel()}
    ${renderDrawer()}`;
  }

  async function load(quiet = true) {
    const gen = loadGeneration;
    viewState.loading = true;
    viewState.error = '';
    render();
    const res = await daemonCall('profile.list', {});
    if (gen !== loadGeneration) return;
    viewState.loading = false;
    if (res && res.ok && res.data) {
      viewState.active = res.data.active || null;
      viewState.items = Array.isArray(res.data.items) ? res.data.items : [];
      viewState.error = '';
    } else {
      viewState.error = extractError(res, tr('daemonErr'));
      if (!quiet) toast(`${tr('daemonErr')}: ${viewState.error}`);
    }
    render();
    await loadFov(quiet);
  }

  function openNew() {
    viewState.editingName = null;
    viewState.form = emptyForm();
    viewState.formError = '';
    viewState.drawerOpen = true;
    render();
    const input = document.querySelector('#pf-name');
    if (input) input.focus();
  }

  function openEdit(name) {
    const item = viewState.items.find((p) => p.name === name);
    if (!item) return;
    viewState.editingName = item.name;
    viewState.form = {
      name: item.name || '',
      stereo_mode: item.stereo_mode === 'angled' ? 'angled' : 'parallel',
      width: item.width != null ? String(item.width) : '',
      height: item.height != null ? String(item.height) : '',
      fps: item.fps != null ? String(item.fps) : '',
      calibration_path: item.calibration_path || '',
      left_camera: item.left_camera || '',
      right_camera: item.right_camera || '',
      left_intrinsics_path: item.left_intrinsics_path || '',
      right_intrinsics_path: item.right_intrinsics_path || '',
      notes: item.notes || '',
    };
    viewState.formError = '';
    viewState.drawerOpen = true;
    render();
  }

  function closeDrawer() {
    viewState.drawerOpen = false;
    viewState.formError = '';
    render();
  }

  function syncFormFromDom() {
    const val = (id) => {
      const el = document.querySelector(id);
      return el ? el.value : '';
    };
    viewState.form.name = val('#pf-name');
    viewState.form.stereo_mode = val('#pf-mode') === 'angled' ? 'angled' : 'parallel';
    viewState.form.width = val('#pf-width');
    viewState.form.height = val('#pf-height');
    viewState.form.fps = val('#pf-fps');
    viewState.form.calibration_path = val('#pf-calib');
    viewState.form.left_camera = val('#pf-left-cam');
    viewState.form.right_camera = val('#pf-right-cam');
    viewState.form.left_intrinsics_path = val('#pf-left-intr');
    viewState.form.right_intrinsics_path = val('#pf-right-intr');
    viewState.form.notes = val('#pf-notes');
  }

  function parseOptPosInt(raw) {
    const text = String(raw ?? '').trim();
    if (!text) return { ok: true, value: null };
    const n = Number(text);
    if (!Number.isInteger(n) || n <= 0) return { ok: false, value: null };
    return { ok: true, value: n };
  }

  async function saveForm() {
    syncFormFromDom();
    const f = viewState.form;
    const name = f.name.trim();
    if (!name) {
      viewState.formError = tr('errNameRequired');
      render();
      return;
    }
    const w = parseOptPosInt(f.width);
    const h = parseOptPosInt(f.height);
    const fps = parseOptPosInt(f.fps);
    if (!w.ok || !h.ok || !fps.ok) {
      viewState.formError = tr('errPositiveInt');
      render();
      return;
    }
    if ((w.value === null) !== (h.value === null)) {
      viewState.formError = tr('errWidthHeightPair');
      render();
      return;
    }

    viewState.saving = true;
    viewState.formError = '';
    render();

    const payload = {
      name,
      stereo_mode: f.stereo_mode,
      width: w.value,
      height: h.value,
      fps: fps.value,
      calibration_path: f.calibration_path.trim() || null,
      left_camera: f.left_camera.trim(),
      right_camera: f.right_camera.trim(),
      left_intrinsics_path: f.left_intrinsics_path.trim() || null,
      right_intrinsics_path: f.right_intrinsics_path.trim() || null,
      notes: f.notes.trim(),
      replace: viewState.editingName !== null,
    };

    const res = await daemonCall('profile.upsert', payload);
    viewState.saving = false;
    if (!res || !res.ok) {
      viewState.formError = extractError(res, 'Save failed');
      render();
      return;
    }
    toast(`${tr('toastSaved')} · ${name}`);
    viewState.drawerOpen = false;
    await load(true);
    if (hostCtx && hostCtx.onChanged) hostCtx.onChanged();
  }

  async function setActive(name) {
    const res = await daemonCall('profile.set_active', { name });
    if (!res || !res.ok) {
      toast(extractError(res, 'Failed to set active profile'));
      return;
    }
    toast(`${tr('toastActivated')} · ${name}`);
    await load(true);
    if (hostCtx && hostCtx.onChanged) hostCtx.onChanged();
  }

  async function deleteProfile(name) {
    const prompt = tr('confirmDelete').replace('{name}', name);
    if (!window.confirm(prompt)) return;
    const res = await daemonCall('profile.delete', { name });
    if (!res || !res.ok) {
      toast(extractError(res, 'Failed to delete profile'));
      return;
    }
    if (viewState.editingName === name) viewState.drawerOpen = false;
    toast(`${tr('toastDeleted')} · ${name}`);
    await load(true);
    if (hostCtx && hostCtx.onChanged) hostCtx.onChanged();
  }

  async function browseField(field) {
    if (!window.shell || !window.shell.openFile) {
      toast('File picker unavailable');
      return;
    }
    syncFormFromDom();
    const isCalib = field === 'calibration_path';
    const picked = await window.shell.openFile({
      title: isCalib ? tr('pickCalibTitle') : tr('pickIntrTitle'),
      defaultPath: 'config',
      filters: [
        { name: 'Calibration Files', extensions: ['json', 'npz', 'yaml', 'yml'] },
        { name: 'All Files', extensions: ['*'] },
      ],
    });
    if (!picked || picked.canceled) return;
    if (isCalib) {
      if (!picked.relPath) {
        viewState.formError = tr('errCalibOutsideRepo');
        render();
        return;
      }
      // 标定路径一般存不带后缀的基名或相对路径，去掉 .json/.npz 便于匹配双文件
      viewState.form.calibration_path = picked.relPath.replace(/\.(json|npz)$/i, '');
    } else {
      viewState.form[field] = picked.relPath || picked.path || '';
    }
    viewState.formError = '';
    render();
  }

  // ---- FOV 管理与标定同步 ------------------------------------------------
  function applyFovState(state) {
    viewState.fov = state || null;
    const s = viewState.fov || {};
    viewState.fovForm = {
      profile: s.profile || '',
      enabled: !!s.enabled,
      crop_rect: Array.isArray(s.crop_rect) ? s.crop_rect.join(',') : '',
      target_size: Array.isArray(s.target_size) ? s.target_size.join(',') : '',
      scale: s.scale != null ? String(s.scale) : '',
      fov_deg: '',
      source: s.source || '',
    };
  }

  function syncFovFormFromDom() {
    const val = (id) => {
      const el = document.querySelector(id);
      return el ? el.value : '';
    };
    const chk = document.querySelector('#fov-enabled');
    viewState.fovForm.enabled = !!(chk && chk.checked);
    viewState.fovForm.crop_rect = val('#fov-crop-rect');
    viewState.fovForm.target_size = val('#fov-target-size');
    viewState.fovForm.scale = val('#fov-scale');
    viewState.fovForm.fov_deg = val('#fov-deg');
    viewState.fovForm.source = val('#fov-source');
  }

  function parseFovInts(raw, count, min) {
    const parts = String(raw ?? '').trim().split(/[\s,，x×]+/).filter(Boolean);
    if (parts.length !== count) return null;
    const nums = parts.map(Number);
    if (nums.some((n) => !Number.isInteger(n) || n < min)) return null;
    return nums;
  }

  async function loadFov(quiet = true) {
    const gen = loadGeneration;
    viewState.fovLoading = true;
    render();
    const res = await daemonCall('fov.get', {});
    if (gen !== loadGeneration) return;
    viewState.fovLoading = false;
    if (res && res.ok && res.data) {
      viewState.fovError = '';
      applyFovState(res.data);
    } else {
      viewState.fovError = extractError(res, tr('fovDaemonErr'));
      if (!quiet) toast(`${tr('fovDaemonErr')}: ${viewState.fovError}`);
    }
    render();
  }

  async function doFovSet(payload, successMsg) {
    viewState.fovSaving = true;
    viewState.fovError = '';
    render();
    const res = await daemonCall('fov.set', payload);
    viewState.fovSaving = false;
    if (!res || !res.ok) {
      viewState.fovError = extractError(res, 'FOV save failed');
      render();
      return false;
    }
    toast(successMsg);
    applyFovState(res.data);
    render();
    if (hostCtx && hostCtx.onChanged) hostCtx.onChanged();
    return true;
  }

  async function saveFov() {
    syncFovFormFromDom();
    const f = viewState.fovForm;
    const crop = parseFovInts(f.crop_rect, 4, 0);
    const target = parseFovInts(f.target_size, 2, 1);
    const scale = Number(f.scale);
    if (!crop || crop[2] <= 0 || crop[3] <= 0 || !target
        || !Number.isFinite(scale) || scale <= 0) {
      viewState.fovError = tr('errFovFields');
      render();
      return;
    }
    const payload = {
      crop_rect: crop,
      target_size: target,
      scale,
      source: f.source.trim(),
      enabled: f.enabled,
    };
    const deg = String(f.fov_deg || '').trim();
    if (deg) {
      const d = Number(deg);
      if (Number.isFinite(d) && d > 0) payload.fov_deg = d;
    }
    if (!viewState.fov || !viewState.fov.has_record) {
      // 新记录：补齐 FovAlignment 的必需字段；daemon 仍做权威校验与备份。
      payload.reference_side = 'left';
      payload.crop_side = 'right';
      payload.method = 'manual';
      payload.inliers = 0;
      payload.quality = 0.0;
    }
    await doFovSet(payload, `${tr('toastFovSaved')} · ${viewState.fovForm.profile || ''}`);
  }

  async function syncFromCalibration() {
    const calib = viewState.fov && viewState.fov.calibration;
    if (!calib || !calib.fov_record) return;
    const ok = await doFovSet({
      fov: calib.fov_record,
      enabled: !!(viewState.fov && viewState.fov.enabled),
    }, tr('toastFovSynced'));
    if (ok) await loadFov(true);
  }

  async function resetFov() {
    if (!window.confirm(tr('confirmFovReset'))) return;
    viewState.fovSaving = true;
    viewState.fovError = '';
    render();
    const res = await daemonCall('fov.reset', {});
    viewState.fovSaving = false;
    if (!res || !res.ok) {
      viewState.fovError = extractError(res, 'FOV reset failed');
      render();
      return;
    }
    toast(tr('toastFovReset'));
    applyFovState(res.data);
    render();
    if (hostCtx && hostCtx.onChanged) hostCtx.onChanged();
  }

  function bindEvents() {
    const stage = document.querySelector('.stage[data-stage="profiles"]');
    if (!stage || boundRoot === stage) return;
    boundRoot = stage;

    stage.addEventListener('click', (event) => {
      if (event.target.closest('#prof-refresh')) { void load(false); return; }
      if (event.target.closest('#fov-refresh')) { void loadFov(false); return; }
      if (event.target.closest('#fov-save')) { void saveFov(); return; }
      if (event.target.closest('#fov-sync')) { void syncFromCalibration(); return; }
      if (event.target.closest('#fov-reset')) { void resetFov(); return; }
      if (event.target.closest('#prof-new') || event.target.closest('#prof-new-inline')) {
        openNew(); return;
      }
      if (event.target.closest('#prof-form-close') || event.target.closest('#prof-form-cancel')) {
        closeDrawer(); return;
      }
      if (event.target.closest('#prof-form-save')) { void saveForm(); return; }

      const act = event.target.closest('[data-prof-activate]');
      if (act) { void setActive(act.dataset.profActivate); return; }

      const edit = event.target.closest('[data-prof-edit]');
      if (edit) { openEdit(edit.dataset.profEdit); return; }

      const del = event.target.closest('[data-prof-delete]');
      if (del) { void deleteProfile(del.dataset.profDelete); return; }

      const browse = event.target.closest('[data-prof-browse]');
      if (browse) { void browseField(browse.dataset.profBrowse); return; }

      const clear = event.target.closest('[data-prof-clear]');
      if (clear) {
        syncFormFromDom();
        viewState.form[clear.dataset.profClear] = '';
        render();
      }
    });
  }

  function init(ctx) {
    hostCtx = ctx || {};
    bindEvents();
    render();
  }

  window.Views.profiles = {
    init,
    load,
    render,
    openNew,
    loadFov,
    deactivate() {
      loadGeneration += 1;
      viewState.loading = false;
      viewState.fovLoading = false;
    },
  };
})();
