'use strict';

// 模块化视图：统一任务控制台（Task Console），由 daemon_v1 的
// task.list / task.log / task.stop 驱动，守护进程不可用时优雅回落到
// legacy query/call 桥。同时覆盖子进程任务与进程内动作任务。
// 挂载到 window.Views.console。
//
// 公开契约（app.js / --smoke 依赖，勿改）：
//   { init, load, render, activate, deactivate }
//
// CSP：index.html 的 style-src 'self' 禁止内联样式。本文件只建 DOM 节点、
// 切 class 与 [hidden]，不写 style 属性、不碰 element.style。

(function () {
  window.Views = window.Views || {};

  const I18N = {
    'zh-CN': {
      consoleTitle: '任务控制台',
      consoleSub: '统一查看子进程与进程内任务，支持中断与日志跟踪',
      logTitle: '任务日志',
      logEmpty: '点击左侧任意任务行查看实时日志尾部。',
      logWaiting: '暂无日志输出…',
      btnRefresh: '刷新',
      btnStop: '停止',
      btnLog: '日志',
      btnCopy: '复制',
      btnRefreshLog: '刷新日志',
      tabAll: '全部',
      tabRunning: '运行中',
      tabDone: '已完成',
      tabFailed: '失败',
      srcInProc: '进程内',
      srcSubproc: '子进程',
      stateRunning: '运行中',
      stateDone: '已完成',
      stateFailed: '失败',
      stateUnknown: '未知',
      colTask: '任务',
      colSourcePid: '来源 / PID',
      colElapsed: '耗时',
      colStateOps: '状态 / 操作',
      searchPlaceholder: '搜索任务名 / 键 / PID / 来源',
      exitCode: '退出码',
      toastStopped: '已发送停止指令',
      toastStopFail: '停止任务失败',
      toastCopied: '日志已复制到剪贴板',
      toastCopyFail: '复制失败',
      loading: '正在加载任务列表…',
      noMatch: '没有符合筛选条件的任务',
      autoPoll: '自动刷新',
      auditBadge: '审计追踪（进程内动作合成日志）',
      btnExportCsv: '导出任务账本 CSV',
      exportEmpty: '当前没有可导出的任务，无法生成 CSV',
      exportDone: '已导出任务账本 CSV',
      exportFail: '导出 CSV 失败',
    },
    'en-US': {
      consoleTitle: 'Task Console',
      consoleSub: 'Subprocess and in-process jobs with stop and log tracking',
      logTitle: 'Task Log',
      logEmpty: 'Click any task row on the left to inspect its live log tail.',
      logWaiting: 'No log output yet…',
      btnRefresh: 'Refresh',
      btnStop: 'Stop',
      btnLog: 'Log',
      btnCopy: 'Copy',
      btnRefreshLog: 'Refresh Log',
      tabAll: 'All',
      tabRunning: 'Running',
      tabDone: 'Done',
      tabFailed: 'Failed',
      srcInProc: 'In-process',
      srcSubproc: 'Subprocess',
      stateRunning: 'Running',
      stateDone: 'Done',
      stateFailed: 'Failed',
      stateUnknown: 'Unknown',
      colTask: 'Task',
      colSourcePid: 'Source / PID',
      colElapsed: 'Elapsed',
      colStateOps: 'State / Actions',
      searchPlaceholder: 'Search title / key / PID / source',
      exitCode: 'Exit',
      toastStopped: 'Stop signal sent',
      toastStopFail: 'Failed to stop task',
      toastCopied: 'Log copied to clipboard',
      toastCopyFail: 'Copy failed',
      loading: 'Loading tasks…',
      noMatch: 'No tasks match the current filter',
      autoPoll: 'Auto-poll',
      auditBadge: 'Audit Trail (synthesized in-process action log)',
      btnExportCsv: 'Export Task Ledger CSV',
      exportEmpty: 'No tasks available to export',
      exportDone: 'Task ledger CSV exported',
      exportFail: 'Failed to export CSV',
    },
  };

  const TABS = [
    { id: 'all', key: 'tabAll' },
    { id: 'running', key: 'tabRunning' },
    { id: 'done', key: 'tabDone' },
    { id: 'failed', key: 'tabFailed' },
  ];

  const POLL_MS = 2500;          // 仅 daemon 不可用时的传统兜底轮询
  const EVENT_POLL_MS = 2000;    // task.events stamp 查询间隔
  const LOG_MAX_BYTES = 64 * 1024;
  const LOG_TAIL = 250;

  let hostCtx = null;
  let boundRoot = null;
  let pollTimer = null;
  let eventUnsub = null;
  // task.list / task.log 在途请求代次：切页后旧响应不得回写日志与列表。
  let loadGeneration = 0;

  const viewState = {
    active: false,
    loading: false,
    items: [],
    selectedKey: '',
    logData: null,
    logLoading: false,
    error: '',
    filter: 'all',
    keyword: '',
    autoRefresh: true,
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

  // 任务 key 契约（apps/_task_registry.py）：
  //   子进程任务 = "<pid>-<tid>"；进程内动作 = "<pid>-A<seq>"。
  // 列表接口不直接给 PID / 来源，从 key 解析，避免猜字段。
  function parseKey(key) {
    const m = String(key || '').match(/^(\d+)-(.+)$/);
    if (!m) return { pid: '', tid: '', action: false };
    return { pid: m[1], tid: m[2], action: /^A\d+$/.test(m[2]) };
  }

  function dotClass(state) {
    return {
      running: 'blue',
      done: 'green',
      failed: 'failed',
      unknown: 'gray',
    }[state] || 'gray';
  }

  function badgeClass(state) {
    return {
      running: 'badge-warn',
      done: 'badge-ok',
      failed: 'badge-err',
      unknown: 'badge-warn',
    }[state] || 'badge-warn';
  }

  function stateLabel(st) {
    return {
      running: tr('stateRunning'),
      done: tr('stateDone'),
      failed: tr('stateFailed'),
      unknown: tr('stateUnknown'),
    }[st] || tr('stateUnknown');
  }

  function counts() {
    const c = { all: viewState.items.length, running: 0, done: 0, failed: 0 };
    for (const it of viewState.items) {
      if (it.state === 'running') c.running += 1;
      else if (it.state === 'done') c.done += 1;
      else if (it.state === 'failed') c.failed += 1;
    }
    return c;
  }

  function visibleItems() {
    const q = viewState.keyword.trim().toLowerCase();
    return viewState.items.filter((it) => {
      if (viewState.filter !== 'all' && it.state !== viewState.filter) return false;
      if (!q) return true;
      const meta = parseKey(it.key);
      return `${it.title || ''} ${it.key || ''} ${it.owner || ''} ${meta.pid}`
        .toLowerCase().includes(q);
    });
  }

  function formatElapsed(it) {
    return it.elapsed_s == null ? '—' : `${it.elapsed_s}s`;
  }

  async function daemonOrFallback(method, params, fallbackFn) {
    if (window.shell && window.shell.daemonCall) {
      try {
        const res = await window.shell.daemonCall(method, params || {});
        if (res && res.ok) {
          if (hostCtx && hostCtx.onDaemonActivity) hostCtx.onDaemonActivity(true);
          return res;
        }
        const code = (res && (res.code || (res.error && res.error.code))) || '';
        const shouldFallback = !res
          || code === 'DAEMON_UNAVAILABLE'
          || code === 'METHOD_NOT_FOUND'
          || code === 'NOT_FOUND';
        if (!shouldFallback) return res;
      } catch {
        // fall through to legacy bridge
      }
    }
    if (fallbackFn) return fallbackFn();
    return { ok: false, error: 'Bridge unavailable' };
  }

  // 渲染进程无法 require('node:child_process')，daemon_client.js 的
  // DaemonClient.subscribeTaskEvents 跑在主进程；这里用 window.shell 的
  // daemonCall 做同一套 stamp 去重订阅，契约与之一致（changed=false 不回调）。
  function subscribeTaskEvents(call, callback, intervalMs) {
    const interval = Number(intervalMs) > 0 ? Number(intervalMs) : EVENT_POLL_MS;
    let active = true;
    let timer = null;
    let inFlight = false;
    let lastStamp = '';
    let unavailableNotified = false;

    const schedule = () => {
      if (!active) return;
      timer = setTimeout(tick, interval);
    };

    const tick = async () => {
      if (!active || inFlight) return;
      inFlight = true;
      try {
        const res = await call(lastStamp ? { since_stamp: lastStamp } : {});
        if (!active) return;
        if (!res || !res.ok || !res.data) {
          if (!unavailableNotified) {
            unavailableNotified = true;
            callback(null); // 交给调用方启用传统兜底轮询
          }
          return;
        }
        unavailableNotified = false;
        const data = res.data;
        if (typeof data.stamp === 'string' && data.stamp) lastStamp = data.stamp;
        if (data.changed !== false) callback(data);
      } catch {
        if (active && !unavailableNotified) {
          unavailableNotified = true;
          callback(null);
        }
      } finally {
        inFlight = false;
        if (active) schedule();
      }
    };

    void tick();
    return function unsubscribe() {
      active = false;
      if (timer) clearTimeout(timer);
      timer = null;
    };
  }

  async function copyText(text) {
    try {
      if (navigator.clipboard && navigator.clipboard.writeText) {
        await navigator.clipboard.writeText(text);
        return true;
      }
    } catch {
      // 退回 execCommand
    }
    try {
      const ta = document.createElement('textarea');
      ta.value = text;
      ta.setAttribute('readonly', '');
      document.body.appendChild(ta);
      ta.select();
      document.execCommand('copy');
      document.body.removeChild(ta);
      return true;
    } catch {
      return false;
    }
  }

  // RFC 4180：含逗号 / 引号 / 换行的单元格用双引号包裹，内部引号翻倍。
  function csvCell(value) {
    const s = value == null ? '' : String(value);
    return /[",\r\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
  }

  // 导出当前筛选（状态 tab + 关键词）后的任务账本。
  // UTF-8 BOM + CRLF，经 <a download> 触发浏览器下载，不依赖任何主进程通道。
  function exportLedgerCsv() {
    const rows = visibleItems();
    if (!rows.length) {
      toast(tr('exportEmpty'));
      return;
    }
    const header = ['key', 'title', 'kind', 'source', 'status',
      'exit_code', 'pid', 'started_at', 'duration_s'];
    const out = [header.map(csvCell).join(',')];
    for (const it of rows) {
      const meta = parseKey(it.key);
      // 列表契约只暴露 owner、不含 registry 的 source 字段，
      // 这里以 owner 作为来源列；kind 由 key 结构可靠推导。
      out.push([
        it.key,
        it.title,
        meta.action ? 'action' : 'subprocess',
        it.owner || '',
        it.state,
        it.exit_code == null ? '' : it.exit_code,
        meta.pid,
        it.started_at,
        it.elapsed_s == null ? '' : it.elapsed_s,
      ].map(csvCell).join(','));
    }
    // BOM 让 Excel 正确识别 UTF-8 中文；行尾统一 CRLF。
    const csv = String.fromCharCode(0xFEFF) + out.join('\r\n') + '\r\n';
    let url = '';
    try {
      const blob = new Blob([csv], { type: 'text/csv;charset=utf-8' });
      url = URL.createObjectURL(blob);
      const anchor = document.createElement('a');
      anchor.setAttribute('href', url);
      anchor.setAttribute('download', 'tasks_ledger.csv');
      document.body.appendChild(anchor);
      anchor.click();
      document.body.removeChild(anchor);
      toast(tr('exportDone'));
    } catch (err) {
      toast(`${tr('exportFail')}: ${(err && err.message) || err}`);
    } finally {
      if (url) URL.revokeObjectURL(url);
    }
  }

  function renderTabs(c) {
    return `<div class="tab-strip">${TABS.map((tab) => {
      const active = viewState.filter === tab.id;
      return `<button type="button" class="tab-btn${active ? ' active' : ''}" data-console-filter="${tab.id}">
        ${esc(tr(tab.key))} <span class="panel-tag">${c[tab.id]}</span>
      </button>`;
    }).join('')}</div>`;
  }

  function renderHead() {
    // data-row 与 console-task-row 同为 4 列网格；后者规则在样式表中更靠后，
    // 表头与正文统一取它的列宽，保证上下对齐，同时保留 head 的排版样式。
    return `<div class="data-row head console-task-row">
      <span>${esc(tr('colTask'))}</span>
      <span>${esc(tr('colSourcePid'))}</span>
      <span>${esc(tr('colElapsed'))}</span>
      <span>${esc(tr('colStateOps'))}</span>
    </div>`;
  }

  function renderRow(it) {
    const selected = viewState.selectedKey === it.key;
    const meta = parseKey(it.key);
    const rowCls = [
      'data-row', 'console-task-row',
      selected ? 'selected' : '',
    ].join(' ');
    const stopBtn = it.state === 'running'
      ? `<button type="button" class="btn small danger" data-console-stop="${esc(it.key)}"><svg><use href="#i-stop"/></svg><span>${esc(tr('btnStop'))}</span></button>`
      : '';
    const failedCode = it.state === 'failed' && it.exit_code != null
      ? ` · ${esc(it.exit_code)}` : '';
    return `<div class="${rowCls}" data-console-key="${esc(it.key)}">
      <div class="console-task-main">
        <i class="dot ${dotClass(it.state)}"></i>
        <div class="console-task-info">
          <strong>${esc(it.title || it.key)}</strong>
          <small class="mono">${esc(it.key)} · ${esc(it.started_at || '—')}</small>
        </div>
      </div>
      <div class="console-task-info">
        <span class="panel-tag">${esc(meta.action ? tr('srcInProc') : tr('srcSubproc'))}</span>
        <span class="mono">${esc(meta.pid || '—')}</span>
      </div>
      <span class="mono">${esc(formatElapsed(it))}</span>
      <div class="panel-head-actions console-row-act">
        <span class="${badgeClass(it.state)}">${esc(stateLabel(it.state))}${failedCode}</span>
        ${stopBtn}
        <button type="button" class="btn small" data-console-log="${esc(it.key)}"><svg><use href="#i-terminal"/></svg><span>${esc(tr('btnLog'))}</span></button>
      </div>
    </div>`;
  }

  // 进程内动作任务（<pid>-A<seq>）的 task.log 返回 synthetic=true：
  // lines 是「标签: 值」的结构化审计回溯。解析成诊断卡，
  // 顶部带审计徽章，停止原因单独进警告盒，而不是只丢一个原始 pre。
  function renderAuditCard(log) {
    if (!log || log.synthetic !== true) return '';
    const metrics = [];
    const warnings = [];
    for (const line of Array.isArray(log.lines) ? log.lines : []) {
      const text = String(line);
      const idx = text.indexOf(':');
      const label = idx >= 0 ? text.slice(0, idx).trim() : '';
      const value = idx >= 0 ? text.slice(idx + 1).trim() : text;
      if (label === '停止原因') warnings.push(value);
      else metrics.push({ label, value });
    }
    const metricHtml = metrics.map((m) => `
      <div class="diag-metric">
        <span class="audit-k">${esc(m.label)}</span>
        <span class="audit-v mono">${esc(m.value)}</span>
      </div>`).join('');
    const warnHtml = warnings.length
      ? `<div class="diag-warn-box">${warnings
        .map((w) => `<span>${esc(w)}</span>`).join('')}</div>`
      : '';
    return `<div class="diag-card">
      <span class="audit-badge">${esc(tr('auditBadge'))}</span>
      <div class="diag-grid">${metricHtml}</div>
      ${warnHtml}
    </div>`;
  }

  function render() {
    const stage = document.querySelector('.stage[data-stage="console"]');
    if (!stage) return;

    // 轮询重绘会替换搜索框：重绘前记下焦点与光标，重绘后恢复，保证打字不中断。
    const activeEl = document.activeElement;
    const wasSearch = !!(activeEl && activeEl.id === 'console-search');
    const caret = wasSearch ? [activeEl.selectionStart, activeEl.selectionEnd] : null;

    const c = counts();
    const visible = visibleItems();
    const selectedItem = viewState.items.find((it) => it.key === viewState.selectedKey) || null;
    const log = viewState.logData;
    const isSelectedRunning = !!(
      (log && log.running) || (selectedItem && selectedItem.state === 'running')
    );

    const tableInner = renderHead() + (visible.length
      ? visible.map(renderRow).join('')
      : `<div class="empty-line">${esc(viewState.loading ? tr('loading') : tr('noMatch'))}</div>`);

    const lines = log && Array.isArray(log.lines) ? log.lines : [];
    const isSynthetic = !!(log && log.synthetic === true);
    const auditCard = renderAuditCard(log);
    const logBody = `<pre class="log-box console-log" id="console-log-pre"${isSynthetic ? ' hidden' : ''}>${esc(
      viewState.selectedKey
        ? (lines.length
          ? lines.join('\n')
          : (viewState.logLoading ? tr('loading') : tr('logWaiting')))
        : tr('logEmpty')
    )}</pre>`;

    const logMeta = viewState.selectedKey
      ? `<div class="console-log-meta">
          <span class="mono">${esc((log && log.title) || (selectedItem && selectedItem.title) || viewState.selectedKey)}</span>
          ${log && log.exit_code != null
            ? `<span class="panel-tag">${esc(tr('exitCode'))} ${esc(log.exit_code)}</span>` : ''}
          ${log && log.stop_reason
            ? `<span class="panel-tag">${esc(log.stop_reason)}</span>` : ''}
          ${log && log.log
            ? `<span class="mono console-log-path">${esc(log.log)}</span>` : ''}
        </div>`
      : '';

    stage.innerHTML = `<div class="panel console-list-panel">
      <div class="panel-head">
        <div>
          <h2>${esc(tr('consoleTitle'))}</h2>
          <p>${esc(tr('consoleSub'))}</p>
        </div>
        <div class="panel-head-actions">
          <label class="switch-row" for="console-auto">
            <input type="checkbox" id="console-auto" ${viewState.autoRefresh ? 'checked' : ''}>
            <span>${esc(tr('autoPoll'))}</span>
          </label>
          <button type="button" class="btn small console-export-btn" data-console-action="export-csv"><svg><use href="#i-database"/></svg><span>${esc(tr('btnExportCsv'))}</span></button>
          <button type="button" class="btn small" id="console-refresh"><svg><use href="#i-refresh"/></svg><span>${esc(tr('btnRefresh'))}</span></button>
        </div>
      </div>

      ${renderTabs(c)}

      <label class="help-search-field" for="console-search">
        <svg><use href="#i-search"/></svg>
        <input type="search" id="console-search" placeholder="${esc(tr('searchPlaceholder'))}" value="${esc(viewState.keyword)}">
      </label>

      <div class="data-table" id="console-table">${tableInner}</div>
    </div>

    <div class="panel console-log-panel">
      <div class="panel-head">
        <div>
          <h2>${esc(tr('logTitle'))}</h2>
          <p class="mono">${esc(viewState.selectedKey || '—')}</p>
        </div>
        <div class="panel-head-actions">
          ${isSelectedRunning
            ? `<button type="button" class="btn small danger" data-console-stop="${esc(viewState.selectedKey)}"><svg><use href="#i-stop"/></svg><span>${esc(tr('btnStop'))}</span></button>`
            : ''}
          <button type="button" class="btn small" id="console-copy-log" ${viewState.selectedKey ? '' : 'disabled'}>${esc(tr('btnCopy'))}</button>
          <button type="button" class="btn small" id="console-refresh-log" ${viewState.selectedKey ? '' : 'disabled'}><svg><use href="#i-refresh"/></svg><span>${esc(tr('btnRefreshLog'))}</span></button>
        </div>
      </div>
      ${logMeta}
      ${auditCard}
      ${logBody}
    </div>`;

    if (wasSearch) {
      const input = stage.querySelector('#console-search');
      if (input) {
        input.focus();
        try {
          input.setSelectionRange(caret[0], caret[1]);
        } catch {
          // 部分输入类型不支持选区，忽略
        }
      }
    }

    const pre = stage.querySelector('#console-log-pre');
    if (pre) pre.scrollTop = pre.scrollHeight;
  }

  async function loadLog(key, quiet = true) {
    if (!key) return;
    const gen = loadGeneration;
    viewState.logLoading = true;
    const res = await daemonOrFallback(
      'task.log',
      { key, tail: LOG_TAIL, tail_lines: LOG_TAIL },
      () => (window.shell && window.shell.call
        ? window.shell.call('tasklog', { key, tail: LOG_TAIL }) : null),
    );
    if (gen !== loadGeneration) return;
    viewState.logLoading = false;
    if (viewState.selectedKey !== key) return;
    if (res && res.ok && res.data) {
      viewState.logData = res.data;
    } else if (!quiet) {
      toast(extractError(res, 'Failed to read task log'));
    }
    render();
  }

  // 用 task.events 的增量只改脏行，不再每 2.5s 无脑重绘整张 DOM。
  function applyTaskEvent(data) {
    const changedKeys = new Set((data.tasks || []).map((it) => it.key));
    const dropped = new Set(data.dropped || []);
    const byKey = new Map(viewState.items.map((it) => [it.key, it]));
    for (const it of data.tasks || []) byKey.set(it.key, it);
    for (const key of dropped) byKey.delete(key);
    viewState.items = [...byKey.values()].sort((a, b) => (
      String(b.started_at || '').localeCompare(String(a.started_at || ''))
      || String(a.key).localeCompare(String(b.key))
    ));
    viewState.loading = false;
    viewState.error = '';

    if (viewState.selectedKey && dropped.has(viewState.selectedKey)) {
      viewState.selectedKey = '';
      viewState.logData = null;
    }
    if (!viewState.selectedKey && viewState.items.length) {
      viewState.selectedKey = viewState.items[0].key;
    }
    render();
    if (viewState.selectedKey && changedKeys.has(viewState.selectedKey)) {
      void loadLogIncremental(viewState.selectedKey);
    }
  }

  // 选中任务有变化时只读新增字节；没新内容就不触发 render。
  async function loadLogIncremental(key) {
    const gen = loadGeneration;
    const prev = viewState.logData;
    const offset = prev && Number.isFinite(prev.next_offset) ? prev.next_offset : 0;
    const canMerge = !!prev && prev.key === key && offset > 0;
    viewState.logLoading = true;
    const res = await daemonOrFallback(
      'task.log',
      { key, tail: LOG_TAIL, tail_lines: LOG_TAIL, offset, max_bytes: LOG_MAX_BYTES },
      () => (window.shell && window.shell.call
        ? window.shell.call('tasklog', { key, tail: LOG_TAIL }) : null),
    );
    if (gen !== loadGeneration) return;
    viewState.logLoading = false;
    if (viewState.selectedKey !== key) return;
    if (!res || !res.ok || !res.data) return;
    const next = res.data;
    const fresh = !canMerge || next.offset === 0 || next.next_offset <= offset;
    viewState.logData = fresh
      ? next
      : { ...prev, ...next, lines: [...(prev.lines || []), ...(next.lines || [])].slice(-LOG_TAIL) };
    render();
  }

  async function load(quiet = true) {
    const gen = loadGeneration;
    viewState.loading = true;
    const res = await daemonOrFallback(
      'task.list',
      {},
      () => (window.shell && window.shell.query ? window.shell.query('tasks') : null),
    );
    if (gen !== loadGeneration) return;
    viewState.loading = false;
    if (res && res.ok && res.data) {
      viewState.items = Array.isArray(res.data.items) ? res.data.items : [];
      viewState.error = '';
      if (!viewState.selectedKey && viewState.items.length) {
        viewState.selectedKey = viewState.items[0].key;
      }
    } else {
      viewState.error = extractError(res, 'Failed to load tasks');
      if (!quiet) toast(viewState.error);
    }
    render();
    if (viewState.selectedKey) {
      await loadLog(viewState.selectedKey, true);
    }
    startTaskEvents();
  }

  async function stopTask(key) {
    if (!key) return;
    const res = await daemonOrFallback(
      'task.stop',
      { key },
      () => (window.shell && window.shell.call ? window.shell.call('stop', { key }) : null),
    );
    if (res && res.ok && res.data && res.data.stopped !== false) {
      toast(`${tr('toastStopped')} · ${key}`);
    } else {
      toast(`${tr('toastStopFail')}: ${extractError(res, '')}`);
    }
    await load(true);
    if (hostCtx && hostCtx.onChanged) hostCtx.onChanged();
  }

  async function copyLog() {
    if (!linesAvailable()) {
      toast(tr('logWaiting'));
      return;
    }
    const ok = await copyText(viewState.logData.lines.join('\n'));
    toast(ok ? tr('toastCopied') : tr('toastCopyFail'));
  }

  function linesAvailable() {
    return !!(viewState.logData
      && Array.isArray(viewState.logData.lines)
      && viewState.logData.lines.length);
  }

  function selectRow(key) {
    if (!key || viewState.selectedKey === key) return;
    viewState.selectedKey = key;
    viewState.logData = null;
    render();
  }

  function clearPoll() {
    if (pollTimer) {
      clearTimeout(pollTimer);
      pollTimer = null;
    }
  }

  // 传统兜底：只有 daemon 不可用（没有 task.events）时才逐段重绘。
  function schedulePoll() {
    clearPoll();
    if (!viewState.active || !viewState.autoRefresh) return;
    pollTimer = setTimeout(() => {
      if (viewState.active && viewState.autoRefresh) void load(true);
    }, POLL_MS);
  }

  function stopTaskEvents() {
    if (eventUnsub) {
      eventUnsub();
      eventUnsub = null;
    }
    clearPoll();
  }

  function startTaskEvents() {
    if (!viewState.active || !viewState.autoRefresh) {
      stopTaskEvents();
      return;
    }
    if (eventUnsub) return; // 已订阅，幂等
    clearPoll();
    if (!window.shell || !window.shell.daemonCall) {
      schedulePoll();
      return;
    }
    eventUnsub = subscribeTaskEvents(
      (params) => window.shell.daemonCall('task.events', params || {}),
      (data) => {
        if (!data) {
          // daemon 不可用/重连失败：退回传统轮询，load() 会再次尝试订阅。
          stopTaskEvents();
          schedulePoll();
          return;
        }
        applyTaskEvent(data);
      },
      EVENT_POLL_MS,
    );
  }

  function activate() {
    viewState.active = true;
    loadGeneration += 1;
    void load(true);
    startTaskEvents();
  }

  function deactivate() {
    viewState.active = false;
    loadGeneration += 1;
    viewState.loading = false;
    viewState.logLoading = false;
    stopTaskEvents();
  }

  function bindEvents() {
    const stage = document.querySelector('.stage[data-stage="console"]');
    if (!stage || boundRoot === stage) return;
    boundRoot = stage;

    stage.addEventListener('click', (event) => {
      const stopBtn = event.target.closest('[data-console-stop]');
      if (stopBtn) {
        event.stopPropagation();
        void stopTask(stopBtn.dataset.consoleStop);
        return;
      }
      const exportBtn = event.target.closest('[data-console-action="export-csv"]');
      if (exportBtn) {
        event.stopPropagation();
        exportLedgerCsv();
        return;
      }
      const logBtn = event.target.closest('[data-console-log]');
      if (logBtn) {
        event.stopPropagation();
        const key = logBtn.dataset.consoleLog;
        selectRow(key);
        void loadLog(key, true);
        return;
      }
      const filterBtn = event.target.closest('[data-console-filter]');
      if (filterBtn) {
        viewState.filter = filterBtn.dataset.consoleFilter;
        render();
        return;
      }
      if (event.target.closest('#console-refresh')) {
        void load(false);
        return;
      }
      if (event.target.closest('#console-refresh-log')) {
        if (viewState.selectedKey) void loadLog(viewState.selectedKey, false);
        return;
      }
      if (event.target.closest('#console-copy-log')) {
        void copyLog();
        return;
      }
      const row = event.target.closest('[data-console-key]');
      if (row) {
        const key = row.dataset.consoleKey;
        selectRow(key);
        void loadLog(key, true);
      }
    });

    stage.addEventListener('input', (event) => {
      if (event.target.id === 'console-search') {
        viewState.keyword = event.target.value;
        render();
      }
    });

    stage.addEventListener('change', (event) => {
      if (event.target.id === 'console-auto') {
        viewState.autoRefresh = event.target.checked;
        if (viewState.autoRefresh) startTaskEvents();
        else stopTaskEvents();
      }
    });
  }

  function init(ctx) {
    hostCtx = ctx || {};
    bindEvents();
    render();
  }

  window.Views.console = {
    init,
    load,
    render,
    activate,
    deactivate,
  };
})();
