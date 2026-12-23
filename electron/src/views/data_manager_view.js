'use strict';

// 数据管理视图（S3-A）：完全由 daemon_v1 的 data.* RPC 驱动，不依赖 Tk 桥。
// 挂载到 window.Views.data，公开契约：{ init, load, render, activate, deactivate }。
//
// CSP：index.html 的 style-src 'self' 禁止内联样式。本文件只写 class 与
// [hidden]，绝不拼内联样式属性，不写元素样式属性，不用 setAttribute 设置样式。

(function () {
  window.Views = window.Views || {};

  const I18N = {
    'zh-CN': {
      title: '数据管理',
      sub: '会话检查、改名/标签、导出、软删除与回收站、标定档案激活',
      tabAll: '全部',
      tabStereo: '双目录制',
      tabMono: '单目标定',
      tabCalib: '双目标定',
      tabArchives: '校准档案库',
      tabTrash: '回收站',
      btnRefresh: '刷新',
      searchPlaceholder: '搜索会话 / 标签 / 路径 / 标定',
      colSession: '会话',
      colKind: '类别',
      colProgress: '进度 / 大小',
      colOps: '状态 / 操作',
      inspector: '会话详情',
      inspectorEmpty: '点击左侧任意一行查看详情。',
      fieldLabel: '名称',
      fieldNotes: '标签 / 备注',
      fieldDest: '导出目标（.zip = zip 包，其它 = 目录包）',
      btnSave: '保存名称/标签',
      btnExport: '导出',
      btnTrash: '移入回收站',
      btnRestore: '恢复',
      btnActivate: '激活此标定',
      btnInspect: '重新检查',
      loading: '正在加载数据…',
      noMatch: '没有符合筛选条件的数据',
      confirmTrash: '把这条会话移入回收站？数据不会永久删除，可在「回收站」恢复。',
      confirmRestore: '把这条会话恢复到原目录？',
      confirmActivate: '把这份标定设为当前激活标定？当前激活标定会先备份到 config/calib/backup/。',
      doneList: '数据已刷新',
      doneRename: '名称/标签已保存',
      doneExport: '导出完成',
      doneTrash: '已移入回收站',
      doneRestore: '已恢复',
      doneActivate: '标定已激活',
      failPrefix: '操作失败',
      missingDest: '请先填写导出目标路径',
      kindStereo: '双目',
      kindMono: '单目',
      kindCalib: '标定会话',
      trashed: '已删除',
      usable: '可用',
      unusable: '不可用',
      has3d: '有三维',
      no3d: '无三维',
    },
    'en-US': {
      title: 'Data Manager',
      sub: 'Inspect, rename/tag, export, soft-delete and restore sessions; activate calibration archives',
      tabAll: 'All',
      tabStereo: 'Stereo',
      tabMono: 'Mono',
      tabCalib: 'Calib',
      tabArchives: 'Archives',
      tabTrash: 'Trash',
      btnRefresh: 'Refresh',
      searchPlaceholder: 'Search session / label / path / calibration',
      colSession: 'Session',
      colKind: 'Kind',
      colProgress: 'Progress / size',
      colOps: 'State / Actions',
      inspector: 'Session detail',
      inspectorEmpty: 'Select a row on the left to inspect it.',
      fieldLabel: 'Label',
      fieldNotes: 'Tag / notes',
      fieldDest: 'Export target (.zip = zip bundle, otherwise folder)',
      btnSave: 'Save label/tag',
      btnExport: 'Export',
      btnTrash: 'Move to trash',
      btnRestore: 'Restore',
      btnActivate: 'Activate calibration',
      btnInspect: 'Re-inspect',
      loading: 'Loading data…',
      noMatch: 'No data matches the current filter',
      confirmTrash: 'Move this session to the trash bin? It can be restored later.',
      confirmRestore: 'Restore this session to its original folder?',
      confirmActivate: 'Activate this calibration? The current active calibration will be backed up first.',
      doneList: 'Data refreshed',
      doneRename: 'Label/tag saved',
      doneExport: 'Export complete',
      doneTrash: 'Moved to trash',
      doneRestore: 'Restored',
      doneActivate: 'Calibration activated',
      failPrefix: 'Operation failed',
      missingDest: 'Fill in the export target path first',
      kindStereo: 'Stereo',
      kindMono: 'Mono',
      kindCalib: 'Calibration',
      trashed: 'Trashed',
      usable: 'Usable',
      unusable: 'Unusable',
      has3d: 'Has 3D',
      no3d: 'No 3D',
    },
  };

  const TABS = [
    { id: 'all', key: 'tabAll' },
    { id: 'stereo', key: 'tabStereo' },
    { id: 'mono', key: 'tabMono' },
    { id: 'calib', key: 'tabCalib' },
    { id: 'archives', key: 'tabArchives' },
    { id: 'trash', key: 'tabTrash' },
  ];

  let hostCtx = null;
  let boundRoot = null;
  // data.* 请求代次：切页后迟到的列表/详情不得覆盖已关闭视图的状态。
  let loadGeneration = 0;
  const viewState = {
    active: false,
    loading: false,
    sessions: [],
    calibs: [],
    tab: 'all',
    keyword: '',
    selectedRel: '',
    selectedCalib: '',
    detail: null,
    banner: { tone: '', text: '' },
    error: '',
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
    if (typeof err === 'string' && err) return err;
    if (err && typeof err === 'object') return err.message || err.code || fallback || 'Error';
    return fallback || 'Request failed';
  }

  async function call(method, params) {
    if (!window.shell || !window.shell.daemonCall) {
      return { ok: false, error: 'Daemon bridge unavailable' };
    }
    try {
      const res = await window.shell.daemonCall(method, params || {});
      if (res && res.ok && hostCtx && hostCtx.onDaemonActivity) {
        hostCtx.onDaemonActivity(true);
      }
      return res;
    } catch (exc) {
      return { ok: false, error: String(exc && exc.message ? exc.message : exc) };
    }
  }

  function banner(tone, text) {
    viewState.banner = { tone, text };
  }

  function formatBytes(n) {
    const value = Number(n) || 0;
    if (value >= 1024 ** 3) return `${(value / 1024 ** 3).toFixed(2)} GiB`;
    if (value >= 1024 ** 2) return `${(value / 1024 ** 2).toFixed(1)} MiB`;
    if (value >= 1024) return `${(value / 1024).toFixed(1)} KiB`;
    return `${value} B`;
  }

  function kindText(kind) {
    return kind === 'mono' ? tr('kindMono')
      : kind === 'calib' ? tr('kindCalib') : tr('kindStereo');
  }

  function visibleSessions() {
    const q = viewState.keyword.trim().toLowerCase();
    return viewState.sessions.filter((it) => {
      if (viewState.tab === 'trash') {
        if (!it.is_trashed) return false;
      } else if (it.is_trashed) {
        return false;
      } else if (viewState.tab === 'stereo' && it.kind !== 'stereo') {
        return false;
      } else if (viewState.tab === 'mono' && it.kind !== 'mono') {
        return false;
      } else if (viewState.tab === 'calib' && it.kind !== 'calib') {
        return false;
      }
      if (!q) return true;
      return `${it.id || ''} ${it.label || ''} ${it.rel_path || ''}`
        .toLowerCase().includes(q);
    });
  }

  function visibleCalibs() {
    const q = viewState.keyword.trim().toLowerCase();
    return viewState.calibs.filter((it) => {
      if (!q) return true;
      return `${it.name || ''} ${it.path || ''} ${it.verdict || ''}`
        .toLowerCase().includes(q);
    });
  }

  function tabCounts() {
    const active = viewState.sessions.filter((it) => !it.is_trashed);
    const c = {
      all: active.length,
      stereo: active.filter((it) => it.kind === 'stereo').length,
      mono: active.filter((it) => it.kind === 'mono').length,
      calib: active.filter((it) => it.kind === 'calib').length,
      archives: viewState.calibs.length,
      trash: viewState.sessions.filter((it) => it.is_trashed).length,
    };
    return c;
  }

  function renderTabs(c) {
    return `<div class="tab-strip">${TABS.map((tab) => {
      const on = viewState.tab === tab.id;
      return `<button type="button" class="tab-btn${on ? ' active' : ''}" data-data-tab="${tab.id}">${esc(tr(tab.key))} <span class="panel-tag">${c[tab.id]}</span></button>`;
    }).join('')}</div>`;
  }

  function queueBadge(it) {
    if (it.is_trashed) return '<span class="badge-warn">' + esc(tr('trashed')) + '</span>';
    if (it.usable) return '<span class="badge-ok">' + esc(tr('usable')) + '</span>';
    return '<span class="badge-err">' + esc(tr('unusable')) + '</span>';
  }

  function renderSessionRow(it) {
    const selected = viewState.selectedRel && viewState.selectedRel === it.rel_path;
    return `<div class="data-row${selected ? ' selected' : ''}" data-data-rel="${esc(it.rel_path)}">
      <div><strong>${esc(it.label || it.id)}</strong><div class="mono">${esc(it.rel_path)}</div></div>
      <span class="panel-tag">${esc(kindText(it.kind))}</span>
      <span class="mono">${it.has_traj3d ? esc(tr('has3d')) : esc(tr('no3d'))} · ${it.frame_count} · ${esc(formatBytes(it.size_bytes))}</span>
      <div class="panel-head-actions">${queueBadge(it)}</div>
    </div>`;
  }

  function renderCalibRow(it) {
    const selected = viewState.selectedCalib && viewState.selectedCalib === it.path;
    const quality = it.usable ? 'badge-ok' : 'badge-err';
    const adopted = it.user_adopted ? '<span class="badge-ok">' + esc(tr('usable')) + '</span>' : '';
    return `<div class="data-row${selected ? ' selected' : ''}" data-data-calib="${esc(it.path)}">
      <div><strong>${esc(it.name)}</strong><div class="mono">${esc(it.path)}</div></div>
      <span class="panel-tag">${esc(it.kind === 'mono' ? tr('kindMono') : tr('kindStereo'))}</span>
      <span class="mono">${it.active ? esc(tr('usable')) : esc(it.modified)}</span>
      <div class="panel-head-actions"><span class="${quality}">${esc(it.verdict || tr('usable'))}</span>${adopted}</div>
    </div>`;
  }

  function renderBanner() {
    const b = viewState.banner;
    if (!b.text) return '';
    const cls = b.tone === 'err' ? 'badge-err' : b.tone === 'warn' ? 'badge-warn' : 'badge-ok';
    return `<div class="d90-status-banner"><div class="d90-status-info"><span class="${cls}">${esc(b.text)}</span></div></div>`;
  }

  function renderInspector() {
    const d = viewState.detail;
    if (!d) {
      return `<div class="card"><div class="panel-head"><h2>${esc(tr('inspector'))}</h2></div><div class="empty-line">${esc(tr('inspectorEmpty'))}</div></div>`;
    }
    const meta = d.metadata || {};
    const traj = d.trajectory || {};
    const cal = d.calibration || {};
    const sidecars = (d.sidecars || []).map((s) => esc(s.name)).join(', ') || '—';
    const problems = (traj.problems || []).map((p) => `<li>${esc(p)}</li>`).join('');
    const isTrash = !!d.is_trashed;
    const dest = `outputs/exports/data-manager/${esc(d.id || 'session')}-${Date.now()}.zip`;
    return `<div class="card">
      <div class="panel-head"><div><h2>${esc(tr('inspector'))}</h2><p class="mono">${esc(d.rel_path)}</p></div><span class="panel-tag">${esc(kindText(d.kind))}</span></div>
      ${renderBanner()}
      <label class="switch-row" for="data-label">${esc(tr('fieldLabel'))}</label>
      <input id="data-label" type="text" value="${esc(d.label || '')}">
      <label class="switch-row" for="data-notes">${esc(tr('fieldNotes'))}</label>
      <input id="data-notes" type="text" value="${esc(meta.notes || '')}">
      <label class="switch-row" for="data-dest">${esc(tr('fieldDest'))}</label>
      <input id="data-dest" type="text" value="${esc(dest)}">
      <div class="panel-head-actions">
        <button type="button" class="btn small" id="data-inspect">${esc(tr('btnInspect'))}</button>
        <button type="button" class="btn small" id="data-save"${isTrash ? ' disabled' : ''}>${esc(tr('btnSave'))}</button>
        <button type="button" class="btn small" id="data-export"${isTrash ? ' disabled' : ''}>${esc(tr('btnExport'))}</button>
        ${isTrash
          ? `<button type="button" class="btn small" id="data-restore">${esc(tr('btnRestore'))}</button>`
          : `<button type="button" class="btn small danger" id="data-trash">${esc(tr('btnTrash'))}</button>`}
      </div>
      <div class="d90-status-info">
        <span class="panel-tag">${esc(tr('usable'))}: ${d.usable ? '✓' : '✗'}</span>
        <span class="panel-tag">${esc(tr('has3d'))}: ${d.has_traj3d ? '✓' : '✗'}</span>
        <span class="panel-tag">${esc(String(traj.status || '—'))}</span>
        <span class="panel-tag">${esc(formatBytes(d.size_bytes))}</span>
      </div>
      <p class="mono">sidecars: ${sidecars}</p>
      <p class="mono">traj: ${esc(String(traj.n_matched || 0))}/${esc(String(traj.n_samples || 0))} · z ${esc(String(traj.z_min ?? '—'))}…${esc(String(traj.z_max ?? '—'))} · residual ${esc(String(traj.residual_median ?? '—'))}</p>
      <p class="mono">calib: ${esc(cal.path || '—')} · ${esc(cal.verdict || '—')} · ${cal.user_adopted ? 'adopted' : '-'}</p>
      ${problems.length ? `<ul>${problems}</ul>` : ''}
      ${(cal.warnings || []).map((w) => `<p class="mono">${esc(w)}</p>`).join('')}
    </div>`;
  }

  function render() {
    const stage = document.querySelector('.stage[data-stage="data"]');
    if (!stage) return;

    const activeEl = document.activeElement;
    const wasSearch = !!(activeEl && activeEl.id === 'data-search');
    const caret = wasSearch ? [activeEl.selectionStart, activeEl.selectionEnd] : null;

    const c = tabCounts();
    const archives = viewState.tab === 'archives';
    const rows = archives
      ? visibleCalibs().map(renderCalibRow).join('')
      : visibleSessions().map(renderSessionRow).join('');
    const empty = rows || `<div class="empty-line">${esc(viewState.loading ? tr('loading') : tr('noMatch'))}</div>`;

    stage.innerHTML = `<div class="panel wide">
      <div class="panel-head"><div><h2>${esc(tr('title'))}</h2><p>${esc(tr('sub'))}</p></div>
        <div class="panel-head-actions"><button type="button" class="btn small" id="data-refresh">${esc(tr('btnRefresh'))}</button></div>
      </div>
      ${renderTabs(c)}
      <label class="side-search stage-search" for="data-search"><svg><use href="#i-search"/></svg><input id="data-search" type="search" placeholder="${esc(tr('searchPlaceholder'))}" value="${esc(viewState.keyword)}"></label>
      <div class="data-table" id="data-table">${empty}</div>
    </div>
    ${archives ? renderArchivesPanel() : renderInspector()}`;

    if (wasSearch) {
      const input = stage.querySelector('#data-search');
      if (input) {
        input.focus();
        try {
          input.setSelectionRange(caret[0], caret[1]);
        } catch (_) {
          // 部分输入类型不支持选区，忽略
        }
      }
    }
  }

  function renderArchivesPanel() {
    const it = viewState.calibs.find((row) => row.path === viewState.selectedCalib);
    if (!it) {
      return `<div class="card"><div class="panel-head"><h2>${esc(tr('inspector'))}</h2></div><div class="empty-line">${esc(tr('inspectorEmpty'))}</div></div>`;
    }
    const quality = it.usable ? 'badge-ok' : 'badge-err';
    return `<div class="card">
      <div class="panel-head"><div><h2>${esc(it.name)}</h2><p class="mono">${esc(it.path)}</p></div><span class="panel-tag">${esc(it.kind)}</span></div>
      ${renderBanner()}
      <div class="d90-status-info">
        <span class="${quality}">${esc(it.verdict || tr('usable'))}</span>
        <span class="panel-tag">${esc(tr('kindMono'))}: ${esc(String(it.user_adopted))}</span>
        <span class="panel-tag">${esc(String(it.baseline_mm ?? '—'))} mm</span>
        <span class="panel-tag">${esc(formatBytes(it.size_bytes))}</span>
      </div>
      <p class="mono">rms ${esc(String(it.rms_px ?? '—'))} · epipolar ${esc(String(it.epipolar_rms ?? '—'))} · image ${esc((it.image_size || []).join('x') || '—')}</p>
      ${(it.warnings || []).map((w) => `<p class="mono">${esc(w)}</p>`).join('')}
      <div class="panel-head-actions"><button type="button" class="btn small" data-data-activate="${esc(it.path)}" data-data-kind="${esc(it.kind)}">${esc(tr('btnActivate'))}</button></div>
    </div>`;
  }

  async function load(quiet = true) {
    const gen = loadGeneration;
    viewState.loading = true;
    render();
    const [sessionRes, calibRes] = await Promise.all([
      call('data.sessions.list', { include_trash: true }),
      call('data.calibs.list', {}),
    ]);
    if (gen !== loadGeneration) return;
    viewState.loading = false;
    if (sessionRes && sessionRes.ok && sessionRes.data) {
      viewState.sessions = Array.isArray(sessionRes.data.items) ? sessionRes.data.items : [];
      viewState.error = '';
      if (!quiet) banner('ok', tr('doneList'));
    } else {
      viewState.error = extractError(sessionRes, tr('failPrefix'));
      if (!quiet) banner('err', viewState.error);
    }
    if (calibRes && calibRes.ok && calibRes.data) {
      viewState.calibs = Array.isArray(calibRes.data.items) ? calibRes.data.items : [];
    }
    render();
    if (viewState.selectedRel) await inspect(viewState.selectedRel, true);
  }

  async function inspect(rel, quiet = true) {
    const gen = loadGeneration;
    const res = await call('data.session.inspect', { rel_path: rel });
    if (gen !== loadGeneration) return;
    if (res && res.ok && res.data) {
      viewState.detail = res.data;
      viewState.selectedRel = rel;
      if (!quiet) banner('ok', tr('doneList'));
    } else if (!quiet) {
      banner('err', extractError(res, tr('failPrefix')));
    }
    render();
  }

  async function saveMeta() {
    const stage = document.querySelector('.stage[data-stage="data"]');
    if (!stage || !viewState.detail) return;
    const label = stage.querySelector('#data-label');
    const notes = stage.querySelector('#data-notes');
    const res = await call('data.session.rename', {
      rel_path: viewState.detail.rel_path,
      label: label ? label.value : '',
      notes: notes ? notes.value : '',
    });
    if (res && res.ok) {
      banner('ok', tr('doneRename'));
      await inspect(viewState.detail.rel_path, true);
      await load(true);
    } else {
      banner('err', extractError(res, tr('failPrefix')));
      render();
    }
  }

  async function exportSession() {
    const stage = document.querySelector('.stage[data-stage="data"]');
    if (!stage || !viewState.detail) return;
    const destEl = stage.querySelector('#data-dest');
    const dest = destEl ? destEl.value.trim() : '';
    if (!dest) {
      banner('warn', tr('missingDest'));
      render();
      return;
    }
    const isZip = dest.toLowerCase().endsWith('.zip');
    const res = await call('data.session.export', {
      rel_path: viewState.detail.rel_path,
      [isZip ? 'dest_zip' : 'dest_dir']: dest,
    });
    if (res && res.ok) {
      banner('ok', `${tr('doneExport')}: ${res.data.output || ''}`);
    } else {
      banner('err', extractError(res, tr('failPrefix')));
    }
    render();
  }

  async function trashSession() {
    if (!viewState.detail) return;
    if (!window.confirm(tr('confirmTrash'))) return;
    const rel = viewState.detail.rel_path;
    const res = await call('data.session.trash', { rel_path: rel });
    if (res && res.ok) {
      banner('ok', tr('doneTrash'));
      viewState.detail = null;
      viewState.selectedRel = '';
      await load(true);
    } else {
      banner('err', extractError(res, tr('failPrefix')));
      render();
    }
  }

  async function restoreSession() {
    if (!viewState.detail) return;
    if (!window.confirm(tr('confirmRestore'))) return;
    const rel = viewState.detail.rel_path;
    const res = await call('data.session.restore', { trash_rel_path: rel });
    if (res && res.ok) {
      banner('ok', tr('doneRestore'));
      viewState.detail = null;
      viewState.selectedRel = '';
      await load(true);
    } else {
      banner('err', extractError(res, tr('failPrefix')));
      render();
    }
  }

  async function activateCalib(calibPath, kind) {
    if (!window.confirm(tr('confirmActivate'))) return;
    const res = await call('data.calib.activate', { calib_path: calibPath, kind });
    if (res && res.ok) {
      const n = (res.data.backups || []).length;
      banner('ok', `${tr('doneActivate')} · ${res.data.active || ''} (${n} backup)`);
      await load(true);
    } else {
      banner('err', extractError(res, tr('failPrefix')));
      render();
    }
  }

  function bindEvents() {
    const stage = document.querySelector('.stage[data-stage="data"]');
    if (!stage || boundRoot === stage) return;
    boundRoot = stage;

    stage.addEventListener('click', (event) => {
      const tab = event.target.closest('[data-data-tab]');
      if (tab) {
        viewState.tab = tab.dataset.dataTab;
        viewState.banner = { tone: '', text: '' };
        render();
        return;
      }
      if (event.target.closest('#data-refresh')) {
        void load(false);
        return;
      }
      const activate = event.target.closest('[data-data-activate]');
      if (activate) {
        void activateCalib(activate.dataset.dataActivate, activate.dataset.dataKind);
        return;
      }
      const calib = event.target.closest('[data-data-calib]');
      if (calib) {
        viewState.selectedCalib = calib.dataset.dataCalib;
        viewState.banner = { tone: '', text: '' };
        render();
        return;
      }
      if (event.target.closest('#data-inspect') && viewState.detail) {
        void inspect(viewState.detail.rel_path, false);
        return;
      }
      if (event.target.closest('#data-save')) {
        void saveMeta();
        return;
      }
      if (event.target.closest('#data-export')) {
        void exportSession();
        return;
      }
      if (event.target.closest('#data-trash')) {
        void trashSession();
        return;
      }
      if (event.target.closest('#data-restore')) {
        void restoreSession();
        return;
      }
      const row = event.target.closest('[data-data-rel]');
      if (row) {
        void inspect(row.dataset.dataRel);
      }
    });

    stage.addEventListener('input', (event) => {
      if (event.target.id === 'data-search') {
        viewState.keyword = event.target.value;
        render();
      }
    });
  }

  function init(ctx) {
    hostCtx = ctx || {};
    bindEvents();
    render();
  }

  function activate() {
    viewState.active = true;
    loadGeneration += 1;
    void load(true);
  }

  function deactivate() {
    viewState.active = false;
    loadGeneration += 1;
    viewState.loading = false;
  }

  window.Views.data = {
    init,
    load,
    render,
    activate,
    deactivate,
  };
})();
