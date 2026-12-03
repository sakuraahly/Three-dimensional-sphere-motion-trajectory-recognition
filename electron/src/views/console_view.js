'use strict';

// 模块化视图：任务控制台（Task Console），由 daemon_v1 的 task.list / task.log / task.stop 驱动，
// 守护进程不可用时优雅回落到 legacy query/call 桥。
// 挂载到 window.Views.console。

(function () {
  window.Views = window.Views || {};

  const I18N = {
    'zh-CN': {
      runningTitle: '运行中任务',
      runningSub: '实时跟踪活跃的录制、标定与重建进程',
      historyTitle: '任务历史',
      historySub: '来自 logs/tasks/_registry.jsonl 的最近记录',
      logTitle: '任务日志输出',
      logEmpty: '点击左侧任意任务行查看实时日志尾部。',
      logWaiting: '暂无日志输出…',
      btnRefresh: '刷新',
      btnStop: '停止',
      btnRefreshLog: '刷新日志',
      noRunning: '当前没有正在运行的任务',
      noHistory: '暂无历史任务记录',
      stateRunning: '运行中',
      stateDone: '完成',
      stateFailed: '失败',
      stateUnknown: '未知',
      colTask: '任务',
      colState: '状态',
      colElapsed: '用时',
      colStarted: '开始时间',
      exitCode: '退出码',
      toastStopped: '已发送停止指令',
      toastStopFail: '停止任务失败',
      loading: '正在加载任务列表…',
      autoPoll: '自动刷新',
    },
    'en-US': {
      runningTitle: 'Running Tasks',
      runningSub: 'Live background recording, calibration and reconstruction jobs',
      historyTitle: 'Task History',
      historySub: 'Recent records from logs/tasks/_registry.jsonl',
      logTitle: 'Live Log Tail',
      logEmpty: 'Click any task row on the left to inspect its live log tail.',
      logWaiting: 'No log output yet…',
      btnRefresh: 'Refresh',
      btnStop: 'Stop',
      btnRefreshLog: 'Refresh Log',
      noRunning: 'No running tasks right now',
      noHistory: 'No task history records',
      stateRunning: 'Running',
      stateDone: 'Done',
      stateFailed: 'Failed',
      stateUnknown: 'Unknown',
      colTask: 'Task',
      colState: 'State',
      colElapsed: 'Elapsed',
      colStarted: 'Started',
      exitCode: 'Exit',
      toastStopped: 'Stop signal sent',
      toastStopFail: 'Failed to stop task',
      loading: 'Loading tasks…',
      autoPoll: 'Auto-poll',
    },
  };

  let hostCtx = null;
  let boundRoot = null;
  let pollTimer = null;

  const viewState = {
    active: false,
    loading: false,
    items: [],
    selectedKey: '',
    logData: null,
    logLoading: false,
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

  function stateLabel(st) {
    return {
      running: tr('stateRunning'),
      done: tr('stateDone'),
      failed: tr('stateFailed'),
      unknown: tr('stateUnknown'),
    }[st] || tr('stateUnknown');
  }

  function renderTaskRow(item, showStop) {
    const selected = viewState.selectedKey === item.key;
    const elapsed = item.elapsed_s == null ? '—' : `${item.elapsed_s}s`;
    return `<div class="console-task-row ${selected ? 'selected' : ''}" data-console-key="${esc(item.key)}">
      <div class="console-task-main">
        <i class="dot ${esc(item.state || 'unknown')}"></i>
        <div class="console-task-info">
          <strong class="mono">${esc(item.title || item.key)}</strong>
          <small class="mono">${esc(item.key)} · ${esc(item.started_at || '—')}</small>
        </div>
      </div>
      <span class="pill ${esc(item.state || 'unknown')}">${esc(stateLabel(item.state))}</span>
      <span class="mono console-elapsed">${esc(elapsed)}</span>
      <div class="console-row-act">
        ${showStop ? `<button class="btn small danger" data-console-stop="${esc(item.key)}"><svg><use href="#i-stop"/></svg><span>${esc(tr('btnStop'))}</span></button>` : `<span class="mono console-owner">${esc(item.owner || '—')}</span>`}
      </div>
    </div>`;
  }

  function render() {
    const stage = document.querySelector('.stage[data-stage="console"]');
    if (!stage) return;

    const running = viewState.items.filter((it) => it.state === 'running');
    const history = viewState.items.filter((it) => it.state !== 'running');
    const selectedItem = viewState.items.find((it) => it.key === viewState.selectedKey) || null;
    const log = viewState.logData;
    const isSelectedRunning = !!(
      (log && log.running) || (selectedItem && selectedItem.state === 'running')
    );

    const runningHtml = running.length
      ? running.map((it) => renderTaskRow(it, true)).join('')
      : `<div class="empty-line">${esc(tr('noRunning'))}</div>`;

    const historyHtml = history.length
      ? history.map((it) => renderTaskRow(it, false)).join('')
      : `<div class="empty-line">${esc(viewState.loading ? tr('loading') : tr('noHistory'))}</div>`;

    let logBody = `<div class="empty-line">${esc(tr('logEmpty'))}</div>`;
    if (viewState.selectedKey) {
      const lines = log && Array.isArray(log.lines) ? log.lines : [];
      logBody = `<pre class="log-box console-log" id="console-log-pre">${esc(
        lines.length ? lines.join('\n') : (viewState.logLoading ? tr('loading') : tr('logWaiting'))
      )}</pre>`;
    }

    const logMeta = selectedItem || log
      ? `<div class="console-log-meta">
          <span class="mono">${esc((log && log.title) || (selectedItem && selectedItem.title) || viewState.selectedKey)}</span>
          ${log && log.exit_code != null ? `<span class="panel-tag">${esc(tr('exitCode'))} ${esc(log.exit_code)}</span>` : ''}
          ${log && log.log ? `<span class="mono console-log-path">${esc(log.log)}</span>` : ''}
        </div>`
      : '';

    stage.innerHTML = `<div class="panel console-list-panel">
      <div class="panel-head">
        <div>
          <h2>${esc(tr('runningTitle'))}</h2>
          <p>${esc(tr('runningSub'))}</p>
        </div>
        <div class="panel-head-actions">
          <span class="panel-tag">${running.length}</span>
          <button class="btn small" id="console-refresh"><svg><use href="#i-refresh"/></svg><span>${esc(tr('btnRefresh'))}</span></button>
        </div>
      </div>
      <div class="console-task-list">${runningHtml}</div>

      <div class="section-divider"></div>

      <div class="panel-head">
        <div>
          <h2>${esc(tr('historyTitle'))}</h2>
          <p>${esc(tr('historySub'))}</p>
        </div>
        <span class="panel-tag">${history.length}</span>
      </div>
      <div class="console-task-list history">${historyHtml}</div>
    </div>

    <div class="panel console-log-panel">
      <div class="panel-head">
        <div>
          <h2>${esc(tr('logTitle'))}</h2>
          <p class="mono">${esc(viewState.selectedKey || '—')}</p>
        </div>
        <div class="panel-head-actions">
          ${isSelectedRunning ? `<button class="btn small danger" data-console-stop="${esc(viewState.selectedKey)}"><svg><use href="#i-stop"/></svg><span>${esc(tr('btnStop'))}</span></button>` : ''}
          <button class="btn small" id="console-refresh-log" ${viewState.selectedKey ? '' : 'disabled'}><svg><use href="#i-refresh"/></svg><span>${esc(tr('btnRefreshLog'))}</span></button>
        </div>
      </div>
      ${logMeta}
      ${logBody}
    </div>`;

    const pre = document.querySelector('#console-log-pre');
    if (pre) pre.scrollTop = pre.scrollHeight;
  }

  async function loadLog(key, quiet = true) {
    if (!key) return;
    viewState.logLoading = true;
    const res = await daemonOrFallback(
      'task.log',
      { key, tail: 250 },
      () => (window.shell && window.shell.call ? window.shell.call('tasklog', { key, tail: 250 }) : null),
    );
    viewState.logLoading = false;
    if (viewState.selectedKey !== key) return;
    if (res && res.ok && res.data) {
      viewState.logData = res.data;
    } else if (!quiet) {
      toast(extractError(res, 'Failed to read task log'));
    }
    render();
  }

  async function load(quiet = true) {
    viewState.loading = true;
    const res = await daemonOrFallback(
      'task.list',
      {},
      () => (window.shell && window.shell.query ? window.shell.query('tasks') : null),
    );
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
    schedulePoll();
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

  function clearPoll() {
    if (pollTimer) {
      clearTimeout(pollTimer);
      pollTimer = null;
    }
  }

  function schedulePoll() {
    clearPoll();
    if (!viewState.active) return;
    const hasRunning = viewState.items.some((it) => it.state === 'running')
      || !!(viewState.logData && viewState.logData.running);
    if (!hasRunning) return;
    pollTimer = setTimeout(() => {
      if (viewState.active) void load(true);
    }, 2500);
  }

  function activate() {
    viewState.active = true;
    void load(true);
  }

  function deactivate() {
    viewState.active = false;
    clearPoll();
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
      if (event.target.closest('#console-refresh')) {
        void load(false);
        return;
      }
      if (event.target.closest('#console-refresh-log')) {
        if (viewState.selectedKey) void loadLog(viewState.selectedKey, false);
        return;
      }
      const row = event.target.closest('[data-console-key]');
      if (row) {
        const key = row.dataset.consoleKey;
        viewState.selectedKey = key;
        viewState.logData = null;
        render();
        void loadLog(key, true);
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
