'use strict';

// 模块化视图：相机管理（Camera Manager），由 daemon_v1 的
// camera.list / camera.pin / camera.probe 驱动；守护进程不可用时优雅回落到
// app_command.py 的 cameras / pin-camera 动作桥。挂载到 window.Views.cameras。
//
// S4-A：本模块现在是**可见**相机页的唯一渲染者（挂载点就是
// `.stage[data-stage="cameras"]`）。index.html 不再保留隐藏的
// `#view-cameras-mount` 副本；app.js 的 legacy renderCameras() 只做委托。
//
// 公开契约（app.js / --smoke 依赖，勿改）：
//   { init, load, render, activate, deactivate, runProbe }
// 其中 runProbe 供 app.js 的 #camera-probe 点击委托，避免一次点击跑两次体检。
//
// 兼容契约（app.js 预览逻辑 / --smoke 依赖，勿改）：
//   .device-row（每台 PnP 相机一行）+ [data-bind-role="left|right|main"]
//   #preview-start / #prev-device / img[data-preview-slot="cameras"]
//   #camera-probe、.cm-role-chip（left/right/main）、GenTL 序列号徽标
//   [data-preview-error="cameras"] / .cam-error pre / .cam-error small /
//   [data-preview-dismiss="cameras"] / [data-preview-empty="cameras"]
//   体检抽屉 [data-probe-console] 快速跳转任务控制台
//
// CSP：index.html 的 style-src 'self' 禁止内联样式。本文件只建 DOM 节点、
// 切 class 与 [hidden]，不写 style 属性、不碰 element.style。

(function () {
  window.Views = window.Views || {};

  const I18N = {
    'zh-CN': {
      btnRefresh: '刷新设备列表',
      btnProbe: '硬件体检',
      devices: '设备',
      countUnit: '台',
      roleLeft: '左目',
      roleRight: '右目',
      roleMain: '主摄',
      unbound: '未绑定',
      colBackend: '后端',
      colIdentity: '硬件标识',
      colSerial: '序列号',
      colNative: '原生分辨率 / 帧率',
      bindLeft: '绑定左目',
      bindRight: '绑定右目',
      bindMain: '绑定主摄',
      previewStart: '实时预览',
      previewStop: '停止预览',
      previewTitle: '实时预览槽',
      previewSub: '每路一个独立预览进程，离开页面自动释放相机',
      previewIdle: '点击卡片上的「实时预览」开启画面',
      previewOpening: '正在打开相机（首次需 3–20 秒）…',
      previewExited: '预览进程已退出',
      probeTitle: '硬件体检',
      probeSub: 'camera.probe 启动 doctor 任务，诊断结果写入任务日志',
      probeStarted: '体检任务已启动',
      probeFail: '体检启动失败',
      probeKey: '任务 ID',
      probePid: '进程',
      probeLog: '日志路径',
      probeArgv: '命令行',
      probeEmpty: '还没有运行过体检，点击工具条「硬件体检」开始。',
      viewConsole: '在任务控制台查看',
      collapse: '收起',
      expand: '展开',
      loadFail: '设备列表读取失败',
      pinOk: '绑定成功',
      pinFail: '绑定失败',
      gentlAuto: '自动（GenTL 直选最高档）',
      gentlHint: 'GenTL 工业相机按序列号绑定，无 OpenCV 采集编号',
      gentlUnavailable: 'GenTL 后端不可用',
      noDevices: '没有枚举到相机设备',
      consoleUnavailable: '任务控制台当前不可用',
      busy: '处理中…',
    },
    'en-US': {
      btnRefresh: 'Refresh device list',
      btnProbe: 'Hardware probe',
      devices: 'Devices',
      countUnit: '',
      roleLeft: 'Left',
      roleRight: 'Right',
      roleMain: 'Main',
      unbound: 'Unbound',
      colBackend: 'Backend',
      colIdentity: 'Hardware ID',
      colSerial: 'Serial',
      colNative: 'Native resolution / fps',
      bindLeft: 'Bind left',
      bindRight: 'Bind right',
      bindMain: 'Bind main',
      previewStart: 'Live preview',
      previewStop: 'Stop preview',
      previewTitle: 'Preview slots',
      previewSub: 'One independent preview process per feed; cameras release on leave',
      previewIdle: 'Press "Live preview" on a card to start',
      previewOpening: 'Opening camera (first time takes 3–20 s)…',
      previewExited: 'Preview process exited',
      probeTitle: 'Hardware probe',
      probeSub: 'camera.probe launches the doctor task; diagnostics land in the task log',
      probeStarted: 'Probe task started',
      probeFail: 'Failed to start probe',
      probeKey: 'Task ID',
      probePid: 'PID',
      probeLog: 'Log path',
      probeArgv: 'Command line',
      probeEmpty: 'No probe run yet. Use "Hardware probe" in the toolbar.',
      viewConsole: 'View in Task Console',
      collapse: 'Collapse',
      expand: 'Expand',
      loadFail: 'Failed to load device list',
      pinOk: 'Binding updated',
      pinFail: 'Binding failed',
      gentlAuto: 'Auto (GenTL picks its highest tier)',
      gentlHint: 'GenTL industrial cameras bind by serial; no OpenCV capture index',
      gentlUnavailable: 'GenTL backend unavailable',
      noDevices: 'No camera devices found',
      consoleUnavailable: 'Task console is currently unavailable',
      busy: 'Working…',
    },
  };

  const ROLES = ['left', 'right', 'main'];
  const SLOT_PREFIX = 'cmgr-';

  let hostCtx = null;
  let mountRoot = null;
  let eventsBound = false;
  let subscribed = false;
  let unsubscribePreview = null;
  // 代次守卫：离开页面会让在途的 camera.list / 帧解码全部作废，
  // 迟到的响应不能把已经关闭的视图重新写活。
  let loadGeneration = 0;

  const viewState = {
    active: false,
    loading: false,
    data: null,
    error: '',
    busy: '',
    probes: [],
    probeCollapsed: false,
    // slot -> 逻辑状态（独立预览模式下重渲染后据此恢复；宿主模式下由 app.js 管）
    previews: new Map(),
  };

  // ---------------- 基础工具 ----------------

  function lang() {
    return (hostCtx && hostCtx.getLang && hostCtx.getLang()) || 'zh-CN';
  }

  function tr(key) {
    const l = lang();
    return (I18N[l] && I18N[l][key]) || I18N['en-US'][key] || key;
  }

  // 宿主（app.js）模式复用它的 i18n，保证与原相机页文案逐字一致。
  function ht(key, fallbackKey) {
    if (hostCtx && typeof hostCtx.t === 'function') {
      try {
        const value = hostCtx.t(key);
        if (value) return value;
      } catch (_) { /* 宿主没这个词条就用模块副本 */ }
    }
    return tr(fallbackKey || key);
  }

  function hosted() {
    return !!(hostCtx && typeof hostCtx.getPreviewState === 'function');
  }

  // 宿主模式直接读 app.js 的 state.preview（错误条 / 空状态必须与原逻辑同源）；
  // 独立模式从模块自己的预览槽推导。
  function previewState(slot) {
    if (hosted()) {
      const value = hostCtx.getPreviewState(slot) || {};
      return {
        status: value.status || '',
        error: value.error || '',
        frame: value.frame || '',
        active: !!value.active,
      };
    }
    const entry = viewState.previews.get(slot);
    if (!entry) return { status: '', error: '', frame: '', active: false };
    return {
      status: entry.status,
      error: entry.error || '',
      frame: '',
      active: entry.status === 'live' || entry.status === 'opening',
    };
  }

  function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text != null) node.textContent = text;
    return node;
  }

  function clearChildren(node) {
    while (node.firstChild) node.removeChild(node.firstChild);
  }

  function toast(message) {
    if (hostCtx && hostCtx.toast) hostCtx.toast(message);
  }

  function extractError(res, fallback) {
    if (!res) return fallback || 'Unknown error';
    const err = res.error;
    if (typeof err === 'string' && err) return err;
    if (err && typeof err === 'object') return err.message || err.code || fallback || 'Error';
    return fallback || 'Request failed';
  }

  // 与 console_view 同一策略：daemon 通道优先，明确不可用/不支持时回落动作桥。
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
      } catch (_) {
        // fall through to action bridge
      }
    }
    if (fallbackFn) return fallbackFn();
    return { ok: false, error: 'Bridge unavailable' };
  }

  function firstNumber(obj, keys) {
    for (const key of keys) {
      const value = Number(obj && obj[key]);
      if (Number.isFinite(value) && value > 0) return value;
    }
    return 0;
  }

  // ---------------- 数据归一化 ----------------

  // 把 camera.list 的 PnP 段与 GenTL 段并成同形设备表，
  // 绑定值前缀规则与 cameras.py pin 一致（id: / serial:）。
  function normalizeDevices(data) {
    const pnp = data && Array.isArray(data.devices) ? data.devices : [];
    const gentl = data && data.gentl ? data.gentl : {};
    const gentlDevices = Array.isArray(gentl.devices) ? gentl.devices : [];
    const bound = data && data.bound ? data.bound : {};

    const devices = pnp.map((device) => {
      const match = Object.entries(bound).find(([, info]) =>
        info.identity && info.identity === device.identity);
      const width = firstNumber(device, ['max_width', 'native_width', 'width_max', 'maxWidth']);
      const height = firstNumber(device, ['max_height', 'native_height', 'height_max', 'maxHeight']);
      const fps = firstNumber(device, ['max_fps', 'native_fps', 'fps_max', 'maxFps']);
      const nativeText = width && height
        ? `${width}×${height}${fps ? ' · ' + fps + ' fps' : ''}` : '';
      return {
        kind: 'pnp',
        slot: `${SLOT_PREFIX}${device.order}`,
        order: device.order,
        indexLabel: `#${device.order}`,
        name: device.name || '—',
        identity: device.identity || '',
        bindValue: `id:${device.identity || ''}`,
        serial: '',
        backendRaw: device.backend || device.api || '',
        nativeText,
        role: match ? match[0] : '',
      };
    });

    const gentlNormalized = gentlDevices.map((device, index) => {
      const match = Object.entries(bound).find(([, info]) =>
        info.serial && info.serial === device.serial);
      return {
        kind: 'gentl',
        slot: `${SLOT_PREFIX}g${index}`,
        order: '',
        indexLabel: 'GenTL',
        name: device.model || device.display_name || device.serial || 'GenTL',
        identity: `gentl:${device.serial || ''}`,
        bindValue: `serial:${device.serial || ''}`,
        serial: device.serial || '',
        backendRaw: 'gentl',
        nativeText: tr('gentlAuto'),
        role: match ? match[0] : '',
      };
    });

    return { devices: devices.concat(gentlNormalized), gentl, bound };
  }

  function backendLabel(device) {
    const raw = String(device.backendRaw || '').toLowerCase();
    if (device.kind === 'gentl' || raw === 'gentl') return 'GenTL';
    if (raw.includes('msmf') || raw === 'mf') return 'MF';
    if (raw.includes('dshow')) return 'DSHOW';
    if (raw.includes('opencv') || raw === 'cv') return 'CV';
    return device.kind === 'gentl' ? 'GenTL' : '—';
  }

  function roleLabel(role) {
    if (role === 'left') return tr('roleLeft');
    if (role === 'right') return tr('roleRight');
    if (role === 'main') return tr('roleMain');
    return role;
  }

  // ---------------- 独立预览（无宿主时保留） ----------------

  function closeBitmap(entry) {
    // 失效所有仍在 await createImageBitmap 的旧帧：它们醒来后必须自行 close，
    // 否则会把已关闭/已换页的 slot 重新挂上一张无人释放的 ImageBitmap。
    entry.frameSeq = (entry.frameSeq || 0) + 1;
    if (entry.bitmap) {
      try { entry.bitmap.close(); } catch (_) { /* already closed */ }
      entry.bitmap = null;
    }
  }

  function resetCanvas(entry) {
    if (!entry.canvas) return;
    const context = entry.canvas.getContext('2d');
    entry.canvas.width = entry.canvas.width;
    context.clearRect(0, 0, entry.canvas.width, entry.canvas.height);
  }

  function applySlotUi(entry) {
    if (!entry.wrapper) return;
    const wrapper = entry.wrapper;
    wrapper.classList.toggle('is-live', entry.status === 'live');
    wrapper.classList.toggle('is-opening', entry.status === 'opening');
    wrapper.classList.toggle('is-error', entry.status === 'error');
    if (entry.placeholder) entry.placeholder.hidden = entry.status !== 'idle';
    if (entry.opening) entry.opening.hidden = entry.status !== 'opening';
    if (entry.errorNode) entry.errorNode.hidden = entry.status !== 'error';
    if (entry.stopBtn) entry.stopBtn.disabled = entry.status === 'idle';
    if (entry.toggleBtn) {
      const live = entry.status === 'live' || entry.status === 'opening';
      entry.toggleBtn.textContent = live ? tr('previewStop') : tr('previewStart');
      entry.toggleBtn.classList.toggle('danger', live);
    }
  }

  async function paintFrame(entry, jpegBytes) {
    if (!ArrayBuffer.isView(jpegBytes) || !jpegBytes.byteLength) return;
    const seq = entry.frameSeq || 0;
    try {
      const bitmap = await createImageBitmap(
        new Blob([jpegBytes], { type: 'image/jpeg' }));
      // 解码完成前可能已经停预览/离开页面，或有更新的帧先到：丢弃并立即释放。
      if (seq !== entry.frameSeq) {
        bitmap.close();
        return;
      }
      closeBitmap(entry);
      entry.bitmap = bitmap;
      const canvas = entry.canvas;
      if (!canvas) return;
      if (canvas.width !== bitmap.width || canvas.height !== bitmap.height) {
        canvas.width = bitmap.width;
        canvas.height = bitmap.height;
      }
      const context = canvas.getContext('2d');
      context.drawImage(bitmap, 0, 0);
      canvas.classList.add('on');
      if (entry.status !== 'live') {
        entry.status = 'live';
        entry.error = '';
        applySlotUi(entry);
      }
    } catch (_) {
      // 单帧解码失败保留上一帧，不清空
    }
  }

  function handlePreviewEvent(message) {
    if (!message || !message.slot || !String(message.slot).startsWith(SLOT_PREFIX)) return;
    const entry = viewState.previews.get(message.slot);
    if (!entry) return;

    if (message.type === 'ready') {
      entry.status = 'live';
      entry.error = '';
      applySlotUi(entry);
    } else if (message.type === 'frame') {
      void paintFrame(entry, message.jpegBytes);
    } else if (message.type === 'error') {
      entry.status = 'error';
      entry.error = String(message.error || 'error');
      applySlotUi(entry);
    } else if (message.type === 'exit') {
      const wasLive = entry.status === 'live' || entry.status === 'opening';
      closeBitmap(entry);
      resetCanvas(entry);
      if (entry.canvas) entry.canvas.classList.remove('on');
      if (wasLive) {
        entry.status = 'error';
        entry.error = [tr('previewExited')].concat(message.tail || []).join(' ');
      } else if (entry.status !== 'error') {
        entry.status = 'error';
      }
      applySlotUi(entry);
    }
  }

  async function startStandalonePreview(device) {
    if (!window.shell || !window.shell.previewStart) {
      toast(tr('consoleUnavailable'));
      return;
    }
    let entry = viewState.previews.get(device.slot);
    if (!entry) {
      entry = {
        slot: device.slot, status: 'idle', error: '',
        canvas: null, wrapper: null, bitmap: null, frameSeq: 0,
      };
      viewState.previews.set(device.slot, entry);
    }
    if (entry.status === 'opening' || entry.status === 'live') return;
    entry.status = 'opening';
    entry.error = '';
    applySlotUi(entry);

    const result = await window.shell.previewStart({
      slot: device.slot,
      identity: device.identity,
      pnpIndex: device.kind === 'pnp' ? device.order : undefined,
      outWidth: 800, fps: 12, quality: 70,
    });
    if (!result || !result.ok) {
      entry.status = 'error';
      entry.error = extractError(result, tr('previewExited'));
      applySlotUi(entry);
    }
  }

  async function stopStandalonePreview(slot) {
    const entry = viewState.previews.get(slot);
    if (window.shell && window.shell.previewStop) {
      await window.shell.previewStop({ slot });
    }
    if (!entry) return;
    entry.status = 'idle';
    entry.error = '';
    closeBitmap(entry);
    resetCanvas(entry);
    if (entry.canvas) entry.canvas.classList.remove('on');
    applySlotUi(entry);
  }

  // ---------------- 绑定 / 体检 ----------------

  async function pinCamera(role, value) {
    const busyKey = `${role}:${value}`;
    if (viewState.busy === busyKey) return;
    viewState.busy = busyKey;
    render();
    const res = await daemonOrFallback(
      'camera.pin',
      { role, value },
      () => (window.shell && window.shell.call
        ? window.shell.call('pin-camera', { role, value }) : null),
    );
    viewState.busy = '';
    if (res && res.ok) {
      if (res.data && res.data.cameras) viewState.data = res.data.cameras;
      toast(`${tr('pinOk')} · ${roleLabel(role)}`);
      await load(true);
    } else {
      toast(`${tr('pinFail')}: ${extractError(res, '')}`);
      render();
    }
  }

  async function runProbe() {
    if (!window.shell || !window.shell.daemonCall) {
      toast(tr('consoleUnavailable'));
      return;
    }
    const res = await window.shell.daemonCall('camera.probe', {});
    if (res && res.ok) {
      const data = res.data;
      viewState.probes.unshift({
        key: data.key || '',
        pid: data.pid ?? '',
        log: data.log_path || data.log || '',
        argv: Array.isArray(data.argv) ? data.argv : [],
        at: new Date().toLocaleTimeString(),
      });
      viewState.probeCollapsed = false;
      toast(`${tr('probeStarted')} · ${data.key || ''}`);
      render();
    } else {
      toast(`${tr('probeFail')}: ${extractError(res, '')}`);
    }
  }

  function openTaskConsole(key) {
    if (hostCtx && typeof hostCtx.openTaskConsole === 'function') {
      hostCtx.openTaskConsole(key);
      return;
    }
    if (hostCtx && typeof hostCtx.navigate === 'function') {
      hostCtx.navigate('console', { taskKey: key });
      return;
    }
    toast(tr('consoleUnavailable'));
  }

  // ---------------- 渲染 ----------------

  function buildToolbar(refs) {
    const toolbar = el('div', 'cm-toolbar');
    toolbar.classList.toggle('is-loading', viewState.loading);

    const refresh = el('button', 'btn small cm-tool-btn', viewState.loading ? tr('busy') : tr('btnRefresh'));
    refresh.type = 'button';
    refresh.dataset.cmRefresh = '1';
    refresh.disabled = viewState.loading;
    toolbar.appendChild(refresh);
    refs.refresh = refresh;

    // 宿主模式下由 app.js 的 #camera-probe 委托调用 runProbe()；
    // data-cm-probe 只在独立模式接管，保证一次点击只跑一次体检。
    const probe = el('button', 'btn small primary cm-tool-btn', tr('btnProbe'));
    probe.id = 'camera-probe';
    probe.type = 'button';
    probe.dataset.cmProbe = '1';
    toolbar.appendChild(probe);
    refs.probe = probe;

    const spacer = el('span', 'cm-toolbar-spacer');
    toolbar.appendChild(spacer);

    const count = el('span', 'cm-count-badge');
    const total = viewState.data
      ? normalizeDevices(viewState.data).devices.length : 0;
    count.textContent = `${total} ${tr('countUnit')}`.trim();
    toolbar.appendChild(count);
    refs.count = count;

    const bound = (viewState.data && viewState.data.bound) || {};
    ROLES.forEach((role) => {
      const info = bound[role];
      const chip = el('span', `cm-role-chip${info ? ' on' : ''}`);
      const name = el('span', 'cm-role-name', roleLabel(role));
      const value = el('b', 'cm-role-value',
        info ? (info.serial || info.name || info.identity || tr('unbound')) : tr('unbound'));
      chip.appendChild(name);
      chip.appendChild(value);
      toolbar.appendChild(chip);
      refs[`role-${role}`] = chip;
    });
    return toolbar;
  }

  function buildPinButtons(device) {
    const group = el('div', 'cm-role-buttons');
    ROLES.forEach((role) => {
      const button = el('button', `btn small cm-pin-btn${device.role === role ? ' active' : ''}`,
        role === 'left' ? ht('camBindLeft', 'bindLeft')
          : role === 'right' ? ht('camBindRight', 'bindRight')
            : ht('camBindMain', 'bindMain'));
      button.type = 'button';
      // app.js 的 [data-bind-role] 委托负责写入角色 + 刷新全站状态。
      button.dataset.bindRole = role;
      button.dataset.bindValue = device.bindValue;
      group.appendChild(button);
    });
    return group;
  }

  function buildDeviceRow(device) {
    const row = el('div', 'device-row');
    row.dataset.deviceSlot = device.slot;
    row.appendChild(el('span', 'mono', device.indexLabel));

    const id = el('div');
    id.appendChild(el('strong', null, device.name));
    id.appendChild(el('small', 'mono', device.identity));
    row.appendChild(id);

    row.appendChild(el('span', `role-pill${device.role ? ' on' : ''}`, device.role || '—'));

    const actions = el('div', 'device-actions');
    const preview = el('button', 'btn small cm-preview-btn', ht('prevStart', 'previewStart'));
    preview.type = 'button';
    preview.dataset.previewDevice = device.identity;
    preview.dataset.previewIndex = String(device.order);
    actions.appendChild(preview);
    actions.appendChild(buildPinButtons(device));
    row.appendChild(actions);
    return row;
  }

  function buildGentlRow(device) {
    const row = el('div', 'device-row gentl-row cm-gentl-row');
    row.dataset.deviceSlot = device.slot;
    row.appendChild(el('span', 'mono', 'GenTL'));

    const id = el('div');
    id.appendChild(el('strong', null, device.name));
    const badge = el('span', 'cm-serial-badge mono', device.serial || '—');
    badge.title = tr('colSerial');
    id.appendChild(badge);
    row.appendChild(id);

    row.appendChild(el('span', `role-pill${device.role ? ' on' : ''}`, device.role || '—'));

    const actions = el('div', 'device-actions');
    const preview = el('button', 'btn small cm-preview-btn', ht('prevStart', 'previewStart'));
    preview.type = 'button';
    preview.dataset.previewDevice = device.identity;
    actions.appendChild(preview);
    actions.appendChild(buildPinButtons(device));
    row.appendChild(actions);
    return row;
  }

  function buildDevicePanel() {
    const panel = el('section', 'panel wide cm-device-panel');
    const head = el('div', 'panel-head');
    const title = el('div');
    title.appendChild(el('h2', null, ht('camDevice', 'devices')));
    title.appendChild(el('p', null, ht('camHint', 'colIdentity')));
    head.appendChild(title);
    const tag = el('span', 'panel-tag');
    tag.textContent = String(viewState.data
      ? normalizeDevices(viewState.data).devices.length : 0);
    head.appendChild(tag);
    panel.appendChild(head);

    const list = el('div', 'device-list');
    const columnHead = el('div', 'device-head');
    ['#', `${ht('camName', 'devices')} / ${ht('camIdentity', 'colIdentity')}`,
      ht('camRole', 'roleMain'), ''].forEach((text) => columnHead.appendChild(el('span', null, text)));
    list.appendChild(columnHead);

    const normalized = viewState.data ? normalizeDevices(viewState.data) : null;
    const devices = normalized ? normalized.devices : [];
    const pnp = devices.filter((device) => device.kind === 'pnp');
    const gentl = devices.filter((device) => device.kind === 'gentl');
    if (pnp.length) {
      pnp.forEach((device) => list.appendChild(buildDeviceRow(device)));
    } else if (!viewState.loading) {
      list.appendChild(el('div', 'empty-line', viewState.error || tr('noDevices')));
    }
    gentl.forEach((device) => list.appendChild(buildGentlRow(device)));
    if (normalized && normalized.gentl) {
      if (normalized.gentl.available === false) {
        list.appendChild(el('div', 'empty-line cm-gentl-note',
          `${tr('gentlUnavailable')}: ${normalized.gentl.error || ''}`));
      } else if (gentl.length) {
        list.appendChild(el('div', 'empty-line cm-gentl-note', tr('gentlHint')));
      }
    }
    panel.appendChild(list);
    return panel;
  }

  function parsePreviewError(text) {
    const lines = String(text || '').split('\n').map((line) => line.trim()).filter(Boolean);
    const reason = lines.filter((line) => !/^下一步[:：]/.test(line)).join('\n');
    const next = lines.find((line) => /^下一步[:：]/.test(line)) || '';
    return {
      reason: reason || String(text || ''),
      next: next.replace(/^下一步[:：]\s*/, ''),
    };
  }

  function buildPreviewError(slot, errorText) {
    const parsed = parsePreviewError(errorText);
    const box = el('div', 'cam-error');
    box.dataset.previewError = slot;
    box.setAttribute('role', 'alert');
    const body = el('div');
    body.appendChild(el('strong', null, ht('prevErrTitle', 'loadFail')));
    body.appendChild(el('pre', null, parsed.reason));
    if (parsed.next) {
      body.appendChild(el('small', null, `${ht('prevErrHint', 'probeSub')}：${parsed.next}`));
    }
    box.appendChild(body);
    const dismiss = el('button', 'btn small', ht('prevErrDismiss', 'collapse'));
    dismiss.type = 'button';
    dismiss.dataset.previewDismiss = slot;
    box.appendChild(dismiss);
    return box;
  }

  function buildPreviewPanel() {
    const panel = el('section', 'panel cm-preview-panel');
    const head = el('div', 'panel-head');
    const title = el('div');
    title.appendChild(el('h2', null, ht('prevTitle', 'previewTitle')));
    title.appendChild(el('p', null, ht('prevSub', 'previewSub')));
    head.appendChild(title);
    const state = previewState('cameras');
    const tag = el('span', `panel-tag${state.error ? ' bad' : ''}`);
    tag.textContent = state.error ? ht('prevErrTitle', 'loadFail')
      : state.active ? ht('prevLive', 'previewStart') : '—';
    head.appendChild(tag);
    panel.appendChild(head);

    const bar = el('div', 'viewer-bar cam-bar');
    const label = el('label', null, ht('prevDevice', 'colIdentity'));
    const select = el('select');
    select.id = 'prev-device';
    const normalized = viewState.data ? normalizeDevices(viewState.data) : null;
    const devices = normalized ? normalized.devices : [];
    devices.forEach((device) => {
      const option = el('option', null,
        device.kind === 'gentl' ? `GenTL ${device.name}` : `${device.indexLabel} ${device.name}`);
      option.value = device.identity;
      if (device === devices[0]) option.selected = true;
      select.appendChild(option);
    });
    if (!devices.length) {
      const option = el('option', null, ht('camNone', 'noDevices'));
      option.value = '';
      select.appendChild(option);
    }
    label.appendChild(select);
    bar.appendChild(label);

    const start = el('button', 'btn primary', ht('prevStart', 'previewStart'));
    start.id = 'preview-start';
    start.type = 'button';
    if (!devices.length) start.disabled = true;
    bar.appendChild(start);

    const stop = el('button', 'btn danger', ht('prevStop', 'previewStop'));
    stop.id = 'preview-stop';
    stop.type = 'button';
    if (!state.active) stop.disabled = true;
    bar.appendChild(stop);

    const snap = el('button', 'btn', ht('prevSnap', 'previewStart'));
    snap.id = 'preview-snap';
    snap.type = 'button';
    if (!devices.length) snap.disabled = true;
    bar.appendChild(snap);
    panel.appendChild(bar);

    if (state.error) panel.appendChild(buildPreviewError('cameras', state.error));

    const frame = el('div', 'cam-frame');
    const img = el('img', state.frame ? 'on' : '');
    img.dataset.previewSlot = 'cameras';
    img.alt = '';
    if (state.frame) img.setAttribute('src', state.frame);
    frame.appendChild(img);

    const emptyText = state.status === 'opening' ? ht('prevOpening', 'previewOpening')
      : state.error ? ht('prevErrTitle', 'loadFail') : ht('prevNone', 'previewIdle');
    const empty = el('div', `cam-empty${state.frame || state.error ? ' hide' : ''}`, emptyText);
    empty.dataset.previewEmpty = 'cameras';
    frame.appendChild(empty);
    panel.appendChild(frame);
    panel.appendChild(el('div', 'cam-note', ht('prevNote', 'previewSub')));
    return panel;
  }

  function buildBoundPanel() {
    const panel = el('section', 'panel cm-bound-panel');
    const head = el('div', 'panel-head');
    const title = el('div');
    title.appendChild(el('h2', null, ht('camBound', 'roleMain')));
    title.appendChild(el('p', null, ht('camIdentityHint', 'colIdentity')));
    head.appendChild(title);
    panel.appendChild(head);

    const list = el('div', 'kv-list');
    const bound = (viewState.data && viewState.data.bound) || {};
    const rows = Object.entries(bound);
    if (!rows.length) {
      list.appendChild(el('div', 'empty-line', tr('unbound')));
    } else {
      rows.forEach(([role, info]) => {
        const row = el('div', 'kv-row');
        row.appendChild(el('span', null, role));
        row.appendChild(el('b', 'mono', info.serial || info.name || info.identity || ''));
        list.appendChild(row);
      });
    }
    panel.appendChild(list);
    return panel;
  }

  function buildProbePanel(refs) {
    const panel = el('section', 'panel cm-probe-panel');
    const head = el('div', 'panel-head');
    const title = el('div');
    title.appendChild(el('h2', null, tr('probeTitle')));
    title.appendChild(el('p', null, tr('probeSub')));
    head.appendChild(title);
    const toggle = el('button', 'btn small cm-probe-toggle',
      viewState.probeCollapsed ? tr('expand') : tr('collapse'));
    toggle.type = 'button';
    head.appendChild(toggle);
    panel.appendChild(head);

    const body = el('div', 'cm-probe-body');
    body.hidden = viewState.probeCollapsed;
    if (viewState.probes.length) {
      viewState.probes.forEach((record) => body.appendChild(buildProbeEntry(record)));
    } else {
      body.appendChild(el('div', 'empty-line', tr('probeEmpty')));
    }
    panel.appendChild(body);
    refs.toggle = toggle;
    return panel;
  }

  function buildProbeEntry(record) {
    const entryNode = el('div', 'cm-probe-entry');
    const head = el('div', 'cm-probe-entry-head');
    head.appendChild(el('span', 'cm-probe-time mono', record.at));
    const consoleBtn = el('button', 'btn small cm-probe-console', tr('viewConsole'));
    consoleBtn.type = 'button';
    consoleBtn.dataset.probeConsole = record.key;
    head.appendChild(consoleBtn);
    entryNode.appendChild(head);

    const rows = [
      [tr('probeKey'), record.key],
      [tr('probePid'), String(record.pid)],
      [tr('probeLog'), record.log],
    ];
    rows.forEach(([label, value]) => {
      const row = el('div', 'cm-probe-row');
      row.appendChild(el('span', 'cm-probe-label', label));
      row.appendChild(el('b', 'cm-probe-value mono', value || '—'));
      entryNode.appendChild(row);
    });
    if (record.argv.length) {
      const row = el('div', 'cm-probe-row');
      row.appendChild(el('span', 'cm-probe-label', tr('probeArgv')));
      row.appendChild(el('code', 'cm-probe-argv mono', record.argv.join(' ')));
      entryNode.appendChild(row);
    }
    return entryNode;
  }

  function render(dataOverride) {
    if (!mountRoot) return;
    // app.js 的 camera.list / python:call cameras 是权威数据快照；宿主每次
    // renderCameras() 都把它推过来，确保选择器与 state.cameras 严格同步。
    if (dataOverride && dataOverride !== viewState.data) {
      viewState.data = dataOverride;
      viewState.error = '';
    }
    clearChildren(mountRoot);
    const refs = {};

    const shell = el('div', 'cm-shell');
    shell.appendChild(buildToolbar(refs));
    if (viewState.error) {
      const banner = el('div', 'form-error cm-error-banner');
      banner.setAttribute('role', 'alert');
      banner.appendChild(el('span', null, viewState.error));
      shell.appendChild(banner);
    }
    shell.appendChild(buildDevicePanel());
    shell.appendChild(buildPreviewPanel());
    shell.appendChild(buildBoundPanel());
    shell.appendChild(buildProbePanel(refs));

    mountRoot.appendChild(shell);
    render.refs = refs;
  }

  // ---------------- 数据加载 ----------------

  async function load(quiet = true) {
    const gen = loadGeneration;
    viewState.loading = true;
    viewState.error = '';
    render();
    const res = await daemonOrFallback(
      'camera.list',
      {},
      () => (window.shell && window.shell.call
        ? window.shell.call('cameras', {}) : null),
    );
    if (gen !== loadGeneration) return;
    viewState.loading = false;
    if (res && res.ok) {
      viewState.data = res.data;
      viewState.error = '';
    } else {
      viewState.error = extractError(res, tr('loadFail'));
      if (!quiet) toast(viewState.error);
    }
    render();
    if (hostCtx && hostCtx.onChanged) hostCtx.onChanged();
  }

  // ---------------- 挂载 / 事件 ----------------

  function resolveMount(container) {
    if (container && container.nodeType) return container;
    if (hostCtx && hostCtx.mount && hostCtx.mount.nodeType) return hostCtx.mount;
    // 可见挂载点就是相机 stage；隐藏副本仅为老版本兼容，已不再生成。
    return document.querySelector('#view-cameras-mount')
      || document.querySelector('.stage[data-stage="cameras"]');
  }

  function subscribePreview() {
    if (subscribed || !window.shell || !window.shell.onPreviewEvent) return;
    unsubscribePreview = window.shell.onPreviewEvent(handlePreviewEvent);
    subscribed = true;
  }

  function bindEvents() {
    if (!mountRoot || eventsBound) return;
    eventsBound = true;

    mountRoot.addEventListener('click', (event) => {
      const probeConsole = event.target.closest('[data-probe-console]');
      if (probeConsole) {
        event.stopPropagation();
        openTaskConsole(probeConsole.dataset.probeConsole);
        return;
      }
      if (event.target.closest('.cm-probe-toggle')) {
        viewState.probeCollapsed = !viewState.probeCollapsed;
        render();
        return;
      }
      if (event.target.closest('[data-cm-refresh]')) {
        event.stopPropagation();
        void load(false);
        return;
      }
      // 下面两个只在独立模式（无 app.js 宿主）接管；宿主模式下分别由
      // app.js 的 #camera-probe / [data-bind-role] 委托处理，避免双触发。
      if (!hosted() && event.target.closest('[data-cm-probe]')) {
        event.stopPropagation();
        void runProbe();
        return;
      }
      const pinBtn = event.target.closest('[data-pin-role]');
      if (!hosted() && pinBtn) {
        event.stopPropagation();
        void pinCamera(pinBtn.dataset.pinRole, pinBtn.dataset.pinValue);
      }
    });
  }

  function init(ctx, container) {
    hostCtx = ctx || hostCtx || {};
    mountRoot = resolveMount(container);
    if (!mountRoot) return;
    subscribePreview();
    bindEvents();
    render();
    void load(true);
  }

  function activate() {
    viewState.active = true;
    loadGeneration += 1;
    if (!mountRoot) mountRoot = resolveMount(null);
    if (!mountRoot) return;
    subscribePreview();
    bindEvents();
    render();
    if (!viewState.data) void load(true);
  }

  function deactivate() {
    viewState.active = false;
    loadGeneration += 1;
    // 先同步废掉在途帧的代次并释放已有 bitmap，再异步停相机进程；
    // 等 await 再释放会让迟到的解码帧挂到已离开的视图上。
    viewState.previews.forEach((entry) => closeBitmap(entry));
    // 释放本模块占用的全部相机，避免留下孤儿预览进程。
    Array.from(viewState.previews.keys()).forEach((slot) => { void stopStandalonePreview(slot); });
  }

  window.Views.cameras = {
    init,
    load,
    render,
    activate,
    deactivate,
    runProbe,
  };
})();
