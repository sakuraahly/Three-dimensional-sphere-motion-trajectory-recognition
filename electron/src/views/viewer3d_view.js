'use strict';

// 模块化视图：交互式 60fps 3D 轨迹查看器（Interactive 3D Trajectory Viewer）
// 由 daemon_v1 `viewer.trajectory` 驱动（守护进程不可用时优雅回落 legacy `trajectory` 桥）。
// 挂载到 window.Views.viewer3d。

(function () {
  window.Views = window.Views || {};

  const I18N = {
    'zh-CN': {
      title: '交互式 3D 轨迹查看器',
      hint: '左键拖拽旋转 · 右键/Shift拖拽平移 · 滚轮缩放',
      selectSession: '双目会话',
      noStereo: '没有可用的双目会话',
      btnLoad: '加载',
      btnRebuild: '重建 3D',
      smoothLabel: 'Savitzky-Golay 平滑',
      preset3d: '3D 透视',
      presetXY: '俯视 XY',
      presetXZ: '侧视 XZ',
      presetYZ: '正视 YZ',
      btnReset: '重置视角',
      btnPlay: '播放',
      btnPause: '暂停',
      speedLabel: '倍速',
      noTraj: '这段会话还没有 derived/traj3d.json，点击「重建 3D」生成。',
      loading: '正在加载轨迹…',
      statPoints: '轨迹点数',
      statMatched: '匹配帧',
      statBaseline: '基线',
      statMaxSpeed: '峰值速度',
      statSession: '会话',
      sparkTitle: '速度 (v) & 深度 (Z) 曲线',
      speedSlow: '慢',
      speedFast: '快',
      metaTitle: '会话元数据',
      logTitle: '重建任务日志',
      noLog: '任务开始后，这里会实时显示 Python 的原始输出。',
    },
    'en-US': {
      title: 'Interactive 3D Trajectory Viewer',
      hint: 'Drag to orbit · Right/Shift-drag to pan · Wheel to zoom',
      selectSession: 'Stereo session',
      noStereo: 'No stereo sessions available',
      btnLoad: 'Load',
      btnRebuild: 'Reconstruct',
      smoothLabel: 'Savitzky-Golay smooth',
      preset3d: '3D Persp',
      presetXY: 'Top XY',
      presetXZ: 'Side XZ',
      presetYZ: 'Front YZ',
      btnReset: 'Reset Camera',
      btnPlay: 'Play',
      btnPause: 'Pause',
      speedLabel: 'Speed',
      noTraj: 'This session has no derived/traj3d.json yet. Click "Reconstruct".',
      loading: 'Loading trajectory…',
      statPoints: 'Points',
      statMatched: 'Matched',
      statBaseline: 'Baseline',
      statMaxSpeed: 'Peak Speed',
      statSession: 'Session',
      sparkTitle: 'Speed (v) & Depth (Z) Timeline',
      speedSlow: 'Slow',
      speedFast: 'Fast',
      metaTitle: 'Session Metadata',
      logTitle: 'Reconstruction Log',
      noLog: 'Raw Python output streams here once reconstruction starts.',
    },
  };

  const VIEW_PRESETS = {
    perspective: { yaw: 0.72, pitch: -0.38, zoom: 1.0, panX: 0, panY: 0 },
    xy: { yaw: 0.0, pitch: -Math.PI / 2 + 0.001, zoom: 1.05, panX: 0, panY: 0 },
    xz: { yaw: 0.0, pitch: 0.0, zoom: 1.05, panX: 0, panY: 0 },
    yz: { yaw: Math.PI / 2, pitch: 0.0, zoom: 1.05, panX: 0, panY: 0 },
  };

  let hostCtx = null;
  let boundRoot = null;
  let rafId = 0;
  let lastTickMs = 0;
  let dragMode = null; // 'orbit' | 'pan' | 'spark'
  let dragStart = null;

  const viewState = {
    active: false,
    sessionRel: '',
    smooth: false,
    loading: false,
    rawTraj: null,
    points: [],      // normalized: [{ frame, t, x, y, z, v, confident }]
    bounds: null,    // { min: [x,y,z], max: [x,y,z] }
    maxSpeed: 1,
    minZ: 0,
    maxZ: 1,
    preset: 'perspective',
    camera: { ...VIEW_PRESETS.perspective },
    playing: false,
    speed: 1,
    cursor: 0,       // float index during playback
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

  function getStereoSessions() {
    const items = (hostCtx && hostCtx.getSessions && hostCtx.getSessions()) || [];
    // 稳定类别优先（kind）；旧桥 payload 没有 kind 时回退到旧的 group 判据。
    return items.filter((s) => (s.kind ? s.kind === 'stereo' : s.group === 'stereo'));
  }

  function normalizePoints(rawPoints) {
    if (!Array.isArray(rawPoints) || !rawPoints.length) return [];
    const out = [];
    for (let i = 0; i < rawPoints.length; i += 1) {
      const p = rawPoints[i];
      if (Array.isArray(p) && p.length >= 3) {
        out.push({
          frame: i,
          t: i / 30.0,
          x: Number(p[0]) || 0,
          y: Number(p[1]) || 0,
          z: Number(p[2]) || 0,
          v: null,
          confident: p.length > 3 ? Boolean(p[3]) : true,
        });
      } else if (p && typeof p === 'object') {
        const xyz = Array.isArray(p.xyz) ? p.xyz : null;
        const x = Number(p.x ?? (xyz ? xyz[0] : 0)) || 0;
        const y = Number(p.y ?? (xyz ? xyz[1] : 0)) || 0;
        const z = Number(p.z ?? (xyz ? xyz[2] : 0)) || 0;
        const t = p.t != null && Number.isFinite(Number(p.t))
          ? Number(p.t)
          : (p.timestamp_s != null && Number.isFinite(Number(p.timestamp_s))
            ? Number(p.timestamp_s) : i / 30.0);
        let v = null;
        if (p.v != null && Number.isFinite(Number(p.v))) {
          v = Number(p.v);
        } else if (p.speed != null && Number.isFinite(Number(p.speed))) {
          v = Number(p.speed);
        } else if (p.vx != null && p.vy != null && p.vz != null) {
          v = Math.hypot(Number(p.vx) || 0, Number(p.vy) || 0, Number(p.vz) || 0);
        }
        out.push({
          frame: p.frame != null ? Number(p.frame) : i,
          t,
          x,
          y,
          z,
          v,
          confident: p.confident === undefined ? true : Boolean(p.confident),
        });
      }
    }
    // Fill missing velocities via finite differences
    for (let i = 0; i < out.length; i += 1) {
      if (out[i].v != null) continue;
      if (i === 0) {
        out[i].v = 0;
      } else {
        const a = out[i - 1];
        const b = out[i];
        const dt = Math.max(b.t - a.t, 1e-4);
        out[i].v = Math.hypot(b.x - a.x, b.y - a.y, b.z - a.z) / dt;
      }
    }
    return out;
  }

  function computeStats(points, rawBounds) {
    if (!points.length) {
      viewState.bounds = null;
      viewState.maxSpeed = 1;
      viewState.minZ = 0;
      viewState.maxZ = 1;
      return;
    }
    let minX = Infinity, minY = Infinity, minZ = Infinity;
    let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
    let maxV = 0;
    for (let i = 0; i < points.length; i += 1) {
      const p = points[i];
      if (p.x < minX) minX = p.x;
      if (p.y < minY) minY = p.y;
      if (p.z < minZ) minZ = p.z;
      if (p.x > maxX) maxX = p.x;
      if (p.y > maxY) maxY = p.y;
      if (p.z > maxZ) maxZ = p.z;
      if (p.v > maxV) maxV = p.v;
    }
    if (rawBounds && Array.isArray(rawBounds.min) && Array.isArray(rawBounds.max)) {
      viewState.bounds = {
        min: rawBounds.min.map(Number),
        max: rawBounds.max.map(Number),
      };
    } else {
      viewState.bounds = { min: [minX, minY, minZ], max: [maxX, maxY, maxZ] };
    }
    viewState.maxSpeed = Math.max(maxV, 1e-3);
    viewState.minZ = minZ;
    viewState.maxZ = Math.max(maxZ, minZ + 1e-3);
  }

  function speedColor(v) {
    const ratio = Math.max(0, Math.min(1, v / viewState.maxSpeed));
    // Cool cyan (195°) -> green (140°) -> amber (42°) -> coral red (4°)
    const hue = 198 - ratio * 194;
    return `hsl(${hue.toFixed(0)}, 88%, 58%)`;
  }

  function projectPoint(pt, width, height, scale, center) {
    const { yaw, pitch, zoom, panX, panY } = viewState.camera;
    const x = pt[0] - center[0];
    const y = pt[1] - center[1];
    const z = pt[2] - center[2];

    const cy = Math.cos(yaw);
    const sy = Math.sin(yaw);
    const x1 = x * cy + z * sy;
    const z1 = -x * sy + z * cy;

    const cp = Math.cos(pitch);
    const sp = Math.sin(pitch);
    const y1 = y * cp - z1 * sp;
    const z2 = y * sp + z1 * cp;

    // Perspective projection with safe camera distance
    const camDist = scale * 3.4;
    const persp = camDist / Math.max(camDist - z2, scale * 0.45);
    const baseSize = Math.min(width, height) * 0.64 * zoom;
    const factor = (baseSize / scale) * persp;
    return {
      x: width * 0.5 + panX + x1 * factor,
      y: height * 0.5 + panY - y1 * factor,
      depth: z2,
      persp,
    };
  }

  function drawScene() {
    const canvas = document.querySelector('#cloud');
    if (!canvas) return;
    const dpr = window.devicePixelRatio || 1;
    const width = canvas.clientWidth || 900;
    const height = canvas.clientHeight || 420;
    if (!width || !height) return;
    if (canvas.width !== Math.round(width * dpr)) canvas.width = Math.round(width * dpr);
    if (canvas.height !== Math.round(height * dpr)) canvas.height = Math.round(height * dpr);

    const ctx = canvas.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, width, height);

    const points = viewState.points;
    if (!points.length || !viewState.bounds) return;

    const lo = viewState.bounds.min;
    const hi = viewState.bounds.max;
    const center = [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, (lo[2] + hi[2]) / 2];
    const span = Math.max(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2], 1e-4);
    const scale = span * 0.55;

    // Ground grid (at y = lo[1])
    ctx.strokeStyle = 'rgba(130, 152, 196, 0.14)';
    ctx.lineWidth = 1;
    const steps = 4;
    for (let i = -steps; i <= steps; i += 1) {
      const f = i / steps;
      const a = projectPoint([center[0] + f * scale, lo[1], center[2] - scale], width, height, scale, center);
      const b = projectPoint([center[0] + f * scale, lo[1], center[2] + scale], width, height, scale, center);
      const c = projectPoint([center[0] - scale, lo[1], center[2] + f * scale], width, height, scale, center);
      const d = projectPoint([center[0] + scale, lo[1], center[2] + f * scale], width, height, scale, center);
      ctx.beginPath(); ctx.moveTo(a.x, a.y); ctx.lineTo(b.x, b.y); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(c.x, c.y); ctx.lineTo(d.x, d.y); ctx.stroke();
    }

    // RGB XYZ Axes from box corner
    const axisOrigin = [lo[0], lo[1], lo[2]];
    const o2 = projectPoint(axisOrigin, width, height, scale, center);
    const axisLen = span * 0.45;
    const axes = [
      [[axisOrigin[0] + axisLen, axisOrigin[1], axisOrigin[2]], 'X', '#f87171'],
      [[axisOrigin[0], axisOrigin[1] + axisLen, axisOrigin[2]], 'Y', '#34d399'],
      [[axisOrigin[0], axisOrigin[1], axisOrigin[2] + axisLen], 'Z', '#60a5fa'],
    ];
    ctx.font = '600 11px "Cascadia Mono", Consolas, monospace';
    for (let i = 0; i < axes.length; i += 1) {
      const [tip, label, color] = axes[i];
      const e2 = projectPoint(tip, width, height, scale, center);
      ctx.strokeStyle = color;
      ctx.fillStyle = color;
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      ctx.moveTo(o2.x, o2.y);
      ctx.lineTo(e2.x, e2.y);
      ctx.stroke();
      ctx.fillText(label, e2.x + 5, e2.y + 4);
    }

    // Project all points
    const proj = new Array(points.length);
    for (let i = 0; i < points.length; i += 1) {
      const p = points[i];
      proj[i] = projectPoint([p.x, p.y, p.z], width, height, scale, center);
    }

    // Velocity-colored trajectory segments
    ctx.lineCap = 'round';
    for (let i = 1; i < points.length; i += 1) {
      const prev = points[i - 1];
      const curr = points[i];
      if (!prev.confident || !curr.confident) continue;
      const a = proj[i - 1];
      const b = proj[i];
      ctx.strokeStyle = speedColor(curr.v);
      ctx.lineWidth = i <= viewState.cursor ? 2.4 : 1.4;
      ctx.globalAlpha = i <= viewState.cursor ? 0.96 : 0.42;
      ctx.beginPath();
      ctx.moveTo(a.x, a.y);
      ctx.lineTo(b.x, b.y);
      ctx.stroke();
    }
    ctx.globalAlpha = 1;

    // Sample dots (decimate slightly if huge for crisp 60fps)
    const dotStep = Math.max(1, Math.floor(points.length / 400));
    for (let i = 0; i < points.length; i += dotStep) {
      const p = points[i];
      const q = proj[i];
      ctx.fillStyle = p.confident ? speedColor(p.v) : 'rgba(148,163,184,0.35)';
      ctx.beginPath();
      ctx.arc(q.x, q.y, p.confident ? 2.1 : 1.3, 0, Math.PI * 2);
      ctx.fill();
    }

    // Start & end markers
    const firstIdx = points.findIndex((p) => p.confident);
    let lastIdx = -1;
    for (let i = points.length - 1; i >= 0; i -= 1) {
      if (points[i].confident) { lastIdx = i; break; }
    }
    if (firstIdx >= 0) {
      const q = proj[firstIdx];
      ctx.fillStyle = '#34d399';
      ctx.beginPath(); ctx.arc(q.x, q.y, 4, 0, Math.PI * 2); ctx.fill();
    }
    if (lastIdx >= 0) {
      const q = proj[lastIdx];
      ctx.fillStyle = '#fbbf24';
      ctx.beginPath(); ctx.arc(q.x, q.y, 4, 0, Math.PI * 2); ctx.fill();
    }

    // Highlighted current-frame sphere marker + drop line to ground
    const idx = Math.max(0, Math.min(points.length - 1, Math.round(viewState.cursor)));
    const curPt = points[idx];
    const curProj = proj[idx];
    const groundProj = projectPoint([curPt.x, lo[1], curPt.z], width, height, scale, center);

    ctx.strokeStyle = 'rgba(255, 255, 255, 0.35)';
    ctx.setLineDash([4, 3]);
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(curProj.x, curProj.y);
    ctx.lineTo(groundProj.x, groundProj.y);
    ctx.stroke();
    ctx.setLineDash([]);

    ctx.fillStyle = 'rgba(255, 255, 255, 0.3)';
    ctx.beginPath();
    ctx.arc(groundProj.x, groundProj.y, 3, 0, Math.PI * 2);
    ctx.fill();

    const r = Math.max(5.5, Math.min(11, 7.2 * curProj.persp));
    const grad = ctx.createRadialGradient(
      curProj.x - r * 0.3, curProj.y - r * 0.3, r * 0.15,
      curProj.x, curProj.y, r * 1.4
    );
    grad.addColorStop(0, '#ffffff');
    grad.addColorStop(0.45, speedColor(curPt.v));
    grad.addColorStop(1, 'rgba(99, 102, 241, 0)');
    ctx.fillStyle = grad;
    ctx.beginPath();
    ctx.arc(curProj.x, curProj.y, r * 1.4, 0, Math.PI * 2);
    ctx.fill();

    ctx.strokeStyle = '#ffffff';
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    ctx.arc(curProj.x, curProj.y, r * 0.72, 0, Math.PI * 2);
    ctx.stroke();
  }

  function drawSparkline() {
    const canvas = document.querySelector('#v3d-spark');
    if (!canvas) return;
    const dpr = window.devicePixelRatio || 1;
    const width = canvas.clientWidth || 640;
    const height = canvas.clientHeight || 88;
    if (!width || !height) return;
    if (canvas.width !== Math.round(width * dpr)) canvas.width = Math.round(width * dpr);
    if (canvas.height !== Math.round(height * dpr)) canvas.height = Math.round(height * dpr);

    const ctx = canvas.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, width, height);

    const pts = viewState.points;
    if (!pts.length) return;

    const padX = 8;
    const padY = 10;
    const plotW = Math.max(1, width - padX * 2);
    const plotH = Math.max(1, height - padY * 2);
    const n = Math.max(1, pts.length - 1);
    const zSpan = Math.max(viewState.maxZ - viewState.minZ, 1e-4);

    // Subtle horizontal guide lines
    ctx.strokeStyle = 'rgba(130, 152, 196, 0.12)';
    ctx.lineWidth = 1;
    for (let g = 0; g <= 2; g += 1) {
      const y = padY + (plotH * g) / 2;
      ctx.beginPath(); ctx.moveTo(padX, y); ctx.lineTo(width - padX, y); ctx.stroke();
    }

    // Depth Z curve (indigo)
    ctx.strokeStyle = '#7c8cff';
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    for (let i = 0; i < pts.length; i += 1) {
      const x = padX + (i / n) * plotW;
      const y = padY + plotH - ((pts[i].z - viewState.minZ) / zSpan) * plotH;
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    }
    ctx.stroke();

    // Speed v curve (cyan/amber)
    ctx.strokeStyle = '#22d3ee';
    ctx.lineWidth = 1.7;
    ctx.beginPath();
    for (let i = 0; i < pts.length; i += 1) {
      const x = padX + (i / n) * plotW;
      const y = padY + plotH - Math.min(1, pts[i].v / viewState.maxSpeed) * plotH;
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    }
    ctx.stroke();

    // Synchronized timeline cursor
    const idx = Math.max(0, Math.min(pts.length - 1, Math.round(viewState.cursor)));
    const cx = padX + (idx / n) * plotW;
    ctx.strokeStyle = '#fbbf24';
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    ctx.moveTo(cx, 2);
    ctx.lineTo(cx, height - 2);
    ctx.stroke();

    const cur = pts[idx];
    const vy = padY + plotH - Math.min(1, cur.v / viewState.maxSpeed) * plotH;
    const zy = padY + plotH - ((cur.z - viewState.minZ) / zSpan) * plotH;
    ctx.fillStyle = '#22d3ee';
    ctx.beginPath(); ctx.arc(cx, vy, 3.2, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = '#7c8cff';
    ctx.beginPath(); ctx.arc(cx, zy, 3.2, 0, Math.PI * 2); ctx.fill();
  }

  function updateReadout() {
    const pts = viewState.points;
    const scrubber = document.querySelector('#v3d-scrub');
    const readout = document.querySelector('#v3d-readout');
    if (!pts.length) return;
    const idx = Math.max(0, Math.min(pts.length - 1, Math.round(viewState.cursor)));
    if (scrubber) scrubber.value = String(idx);
    if (readout) {
      const p = pts[idx];
      readout.innerHTML = `<span>#${idx + 1}/${pts.length}</span>`
        + `<span>t=${p.t.toFixed(3)}s</span>`
        + `<span>X=${p.x.toFixed(3)}</span>`
        + `<span>Y=${p.y.toFixed(3)}</span>`
        + `<span>Z=${p.z.toFixed(3)}</span>`
        + `<span class="v-val">v=${p.v.toFixed(2)} m/s</span>`;
    }
  }

  function drawAll() {
    drawScene();
    drawSparkline();
    updateReadout();
  }

  function stopLoop() {
    if (rafId) {
      cancelAnimationFrame(rafId);
      rafId = 0;
    }
  }

  function tick(now) {
    rafId = 0;
    if (!viewState.active || !viewState.playing || !viewState.points.length) return;
    if (!lastTickMs) lastTickMs = now;
    const dt = Math.min(0.1, (now - lastTickMs) / 1000);
    lastTickMs = now;

    // Advance at 30fps base rate scaled by playback speed
    viewState.cursor += dt * 30 * viewState.speed;
    if (viewState.cursor >= viewState.points.length - 1) {
      viewState.cursor = 0;
    }
    drawAll();
    rafId = requestAnimationFrame(tick);
  }

  function setPlaying(flag) {
    viewState.playing = Boolean(flag) && viewState.points.length > 1;
    const btn = document.querySelector('#v3d-play');
    if (btn) {
      btn.innerHTML = `<svg><use href="#${viewState.playing ? 'i-stop' : 'i-play'}"/></svg><span>${esc(viewState.playing ? tr('btnPause') : tr('btnPlay'))}</span>`;
    }
    if (viewState.playing) {
      lastTickMs = 0;
      stopLoop();
      rafId = requestAnimationFrame(tick);
    } else {
      stopLoop();
    }
  }

  async function loadSession(sessionRel) {
    if (!sessionRel) return null;
    viewState.sessionRel = sessionRel;
    viewState.loading = true;
    setPlaying(false);
    render();

    let data = null;
    if (window.shell && window.shell.daemonCall) {
      try {
        const res = await window.shell.daemonCall('viewer.trajectory', {
          session_dir: sessionRel,
          smooth: viewState.smooth,
        });
        if (res && res.ok && res.data) {
          if (hostCtx && hostCtx.onDaemonActivity) hostCtx.onDaemonActivity(true);
          data = res.data;
        }
      } catch {
        // fallback below
      }
    }
    if (!data && window.shell && window.shell.call) {
      try {
        const legacy = await window.shell.call('trajectory', { session: sessionRel });
        if (legacy && legacy.ok && legacy.data) data = legacy.data;
      } catch {
        // ignore
      }
    }

    viewState.loading = false;
    viewState.rawTraj = data;
    viewState.points = data && data.present ? normalizePoints(data.points) : [];
    computeStats(viewState.points, data && data.bounds);
    viewState.cursor = 0;

    if (hostCtx && hostCtx.onTrajectoryLoaded) {
      hostCtx.onTrajectoryLoaded(sessionRel, data);
    }
    render();
    requestAnimationFrame(drawAll);
    return data;
  }

  function applyPreset(name) {
    const p = VIEW_PRESETS[name] || VIEW_PRESETS.perspective;
    viewState.preset = name;
    viewState.camera = { ...p };
    document.querySelectorAll('[data-v3d-preset]').forEach((btn) => {
      btn.classList.toggle('active', btn.dataset.v3dPreset === name);
    });
    drawScene();
  }

  function render() {
    const stage = document.querySelector('.stage[data-stage="viewer3d"]');
    if (!stage) return;

    const stereo = getStereoSessions();
    // 首屏走轻量查询（无 traj_points）：此时不自动选，只展示完整列表；等三维页
    // 异步补齐点数后再按点数选默认。用户已选（sessionRel 已设）永不被覆盖。
    const known = stereo.filter((s) => typeof s.traj_points === 'number');
    if (!viewState.sessionRel && known.length) {
      const best = [...known].sort((a, b) => b.traj_points - a.traj_points)[0];
      viewState.sessionRel = best.rel;
      if (viewState.active && !viewState.loading && !viewState.rawTraj) {
        void loadSession(best.rel);
      }
    }

    // 标签：点数未知显示「· 3D」，已知显示「· 3D N」，绝不用 0 冒充未知。
    const options = stereo.map((s) => {
      const suffix = s.has_traj3d
        ? (typeof s.traj_points === 'number' ? ` · 3D ${s.traj_points}` : ' · 3D')
        : '';
      return `<option value="${esc(s.rel)}" ${viewState.sessionRel === s.rel ? 'selected' : ''}>${esc(s.id)}${suffix}</option>`;
    }).join('');

    const traj = viewState.rawTraj;
    const meta = (traj && traj.meta) || {};
    const baseline = meta.calibration && meta.calibration.baseline_mm != null
      ? `${Number(meta.calibration.baseline_mm).toFixed(1)} mm` : '—';
    const hasPts = viewState.points.length > 0;
    const task = hostCtx && hostCtx.getTask ? hostCtx.getTask() : null;
    const vTask = task && task.page === 'viewer3d' ? task : null;

    stage.innerHTML = `<div class="panel wide">
      <div class="panel-head">
        <div>
          <h2>${esc(tr('title'))}</h2>
          <p>${esc(tr('hint'))}</p>
        </div>
        <div class="panel-head-actions">
          <span class="panel-tag">60FPS · 3D</span>
        </div>
      </div>

      <div class="v3d-toolbar">
        <label class="v3d-select-wrap">
          <span>${esc(tr('selectSession'))}</span>
          <select id="v3d-session">${options || `<option value="">${esc(tr('noStereo'))}</option>`}</select>
        </label>
        <button class="btn small" id="v3d-load" ${viewState.sessionRel ? '' : 'disabled'}>${esc(tr('btnLoad'))}</button>
        <button class="btn small primary" id="v3d-rebuild" ${viewState.sessionRel ? '' : 'disabled'}>
          <svg><use href="#i-cube"/></svg><span>${esc(tr('btnRebuild'))}</span>
        </button>
        <label class="switch-row v3d-smooth-toggle">
          <input type="checkbox" id="v3d-smooth" ${viewState.smooth ? 'checked' : ''}>
          <span>${esc(tr('smoothLabel'))}</span>
        </label>
        <div class="v3d-presets">
          <button class="chip ${viewState.preset === 'perspective' ? 'active' : ''}" data-v3d-preset="perspective">${esc(tr('preset3d'))}</button>
          <button class="chip ${viewState.preset === 'xy' ? 'active' : ''}" data-v3d-preset="xy">${esc(tr('presetXY'))}</button>
          <button class="chip ${viewState.preset === 'xz' ? 'active' : ''}" data-v3d-preset="xz">${esc(tr('presetXZ'))}</button>
          <button class="chip ${viewState.preset === 'yz' ? 'active' : ''}" data-v3d-preset="yz">${esc(tr('presetYZ'))}</button>
          <button class="btn small" id="v3d-reset">${esc(tr('btnReset'))}</button>
        </div>
      </div>

      <div class="cloud-wrap v3d-viewport">
        <canvas id="cloud" width="900" height="440"></canvas>
        ${hasPts ? `<div class="v3d-legend mono"><span>${esc(tr('speedSlow'))}</span><i class="v3d-grad"></i><span>${esc(tr('speedFast'))} (${viewState.maxSpeed.toFixed(1)} m/s)</span></div>` : ''}
        ${hasPts ? '' : `<div class="cloud-empty">${esc(viewState.loading ? tr('loading') : tr('noTraj'))}</div>`}
      </div>

      <div class="v3d-timeline">
        <button class="btn small primary" id="v3d-play" ${hasPts ? '' : 'disabled'}>
          <svg><use href="#${viewState.playing ? 'i-stop' : 'i-play'}"/></svg>
          <span>${esc(viewState.playing ? tr('btnPause') : tr('btnPlay'))}</span>
        </button>
        <input id="v3d-scrub" class="v3d-scrubber" type="range" min="0" max="${Math.max(0, viewState.points.length - 1)}" value="${Math.round(viewState.cursor)}" ${hasPts ? '' : 'disabled'}>
        <select id="v3d-speed" class="v3d-speed-select" aria-label="${esc(tr('speedLabel'))}">
          ${[0.25, 0.5, 1, 2].map((sp) => `<option value="${sp}" ${viewState.speed === sp ? 'selected' : ''}>${sp}x</option>`).join('')}
        </select>
      </div>

      <div class="v3d-readout mono" id="v3d-readout">
        <span>#0/0</span><span>t=0.000s</span><span>X=—</span><span>Y=—</span><span>Z=—</span><span>v=—</span>
      </div>

      <div class="v3d-spark-wrap">
        <div class="v3d-spark-head">
          <span>${esc(tr('sparkTitle'))}</span>
          <span class="v3d-spark-keys mono"><i class="k-v"></i>v (m/s) <i class="k-z"></i>Z (m)</span>
        </div>
        <canvas id="v3d-spark" height="88"></canvas>
      </div>

      <div class="cloud-stats">
        <div><span>${esc(tr('statPoints'))}</span><b class="mono">${traj ? (traj.total_points ?? viewState.points.length) : 0}</b></div>
        <div><span>${esc(tr('statMatched'))}</span><b class="mono">${meta.n_matched ?? '—'}</b></div>
        <div><span>${esc(tr('statBaseline'))}</span><b class="mono">${esc(baseline)}</b></div>
        <div><span>${esc(tr('statMaxSpeed'))}</span><b class="mono">${hasPts ? `${viewState.maxSpeed.toFixed(2)} m/s` : '—'}</b></div>
        <div><span>${esc(tr('statSession'))}</span><b class="mono">${esc((traj && traj.session) || '—')}</b></div>
      </div>
    </div>

    <div class="panel">
      <div class="panel-head"><div><h2>${esc(tr('metaTitle'))}</h2><p class="mono">${esc(viewState.sessionRel || '—')}</p></div></div>
      <div class="kv-list">
        ${meta.created ? `<div class="kv-row"><span>created</span><b class="mono">${esc(meta.created)}</b></div>` : ''}
        ${meta.unit ? `<div class="kv-row"><span>unit</span><b class="mono">${esc(meta.unit)}</b></div>` : ''}
        ${meta.coordinate_system ? `<div class="kv-row"><span>frame</span><b class="mono">${esc(meta.coordinate_system)}</b></div>` : ''}
        ${meta.sync ? `<div class="kv-row"><span>sync</span><b class="mono">${esc(meta.sync.method || '—')} ${meta.sync.confidence != null ? Number(meta.sync.confidence).toFixed(3) : ''}</b></div>` : ''}
      </div>
      <div class="section-divider"></div>
      <div class="log-head"><h3>${esc(tr('logTitle'))}</h3><span class="mono">${vTask ? esc(vTask.log || '') : ''}</span></div>
      <pre class="log-box short" id="traj-log">${vTask && vTask.lines.length ? esc(vTask.lines.join('\n')) : esc(tr('noLog'))}</pre>
    </div>`;

    requestAnimationFrame(drawAll);
  }

  function scrubFromSparkEvent(event, canvas) {
    if (!viewState.points.length) return;
    const rect = canvas.getBoundingClientRect();
    const ratio = Math.max(0, Math.min(1, (event.clientX - rect.left - 8) / Math.max(1, rect.width - 16)));
    viewState.cursor = Math.round(ratio * (viewState.points.length - 1));
    drawAll();
  }

  function bindEvents() {
    const stage = document.querySelector('.stage[data-stage="viewer3d"]');
    if (!stage || boundRoot === stage) return;
    boundRoot = stage;

    stage.addEventListener('click', (event) => {
      if (event.target.closest('#v3d-load')) {
        const sel = stage.querySelector('#v3d-session');
        if (sel && sel.value) void loadSession(sel.value);
        return;
      }
      if (event.target.closest('#v3d-rebuild')) {
        if (viewState.sessionRel && hostCtx && hostCtx.reconstruct) {
          hostCtx.reconstruct(viewState.sessionRel);
        }
        return;
      }
      const presetBtn = event.target.closest('[data-v3d-preset]');
      if (presetBtn) {
        applyPreset(presetBtn.dataset.v3dPreset);
        return;
      }
      if (event.target.closest('#v3d-reset')) {
        applyPreset('perspective');
        return;
      }
      if (event.target.closest('#v3d-play')) {
        setPlaying(!viewState.playing);
      }
    });

    stage.addEventListener('change', (event) => {
      if (event.target.id === 'v3d-session') {
        if (event.target.value) void loadSession(event.target.value);
        return;
      }
      if (event.target.id === 'v3d-smooth') {
        viewState.smooth = Boolean(event.target.checked);
        if (viewState.sessionRel) void loadSession(viewState.sessionRel);
        return;
      }
      if (event.target.id === 'v3d-speed') {
        const sp = Number(event.target.value);
        if (Number.isFinite(sp) && sp > 0) viewState.speed = sp;
      }
    });

    stage.addEventListener('input', (event) => {
      if (event.target.id === 'v3d-scrub') {
        viewState.cursor = Number(event.target.value) || 0;
        drawAll();
      }
    });

    stage.addEventListener('contextmenu', (event) => {
      if (event.target && event.target.id === 'cloud') event.preventDefault();
    });

    stage.addEventListener('mousedown', (event) => {
      if (event.target && event.target.id === 'cloud') {
        dragMode = (event.button === 2 || event.shiftKey) ? 'pan' : 'orbit';
        dragStart = { x: event.clientX, y: event.clientY };
        event.preventDefault();
        return;
      }
      if (event.target && event.target.id === 'v3d-spark') {
        dragMode = 'spark';
        scrubFromSparkEvent(event, event.target);
      }
    });

    window.addEventListener('mousemove', (event) => {
      if (!dragMode) return;
      if (dragMode === 'spark') {
        const spark = document.querySelector('#v3d-spark');
        if (spark) scrubFromSparkEvent(event, spark);
        return;
      }
      const dx = event.clientX - dragStart.x;
      const dy = event.clientY - dragStart.y;
      dragStart = { x: event.clientX, y: event.clientY };
      if (dragMode === 'pan') {
        viewState.camera.panX += dx;
        viewState.camera.panY += dy;
      } else {
        viewState.camera.yaw += dx * 0.009;
        viewState.camera.pitch = Math.max(-1.55, Math.min(1.55, viewState.camera.pitch - dy * 0.008));
      }
      drawScene();
    });

    window.addEventListener('mouseup', () => {
      dragMode = null;
      dragStart = null;
    });

    stage.addEventListener('wheel', (event) => {
      if (!event.target || event.target.id !== 'cloud') return;
      event.preventDefault();
      const factor = event.deltaY > 0 ? 0.91 : 1.10;
      viewState.camera.zoom = Math.max(0.25, Math.min(5.0, viewState.camera.zoom * factor));
      drawScene();
    }, { passive: false });

    window.addEventListener('resize', () => {
      if (viewState.active) drawAll();
    });
  }

  window.Views.viewer3d = {
    init(ctx) {
      hostCtx = ctx || {};
      bindEvents();
    },
    render() {
      bindEvents();
      render();
    },
    activate() {
      viewState.active = true;
      bindEvents();
      render();
      if (viewState.sessionRel && !viewState.rawTraj && !viewState.loading) {
        void loadSession(viewState.sessionRel);
      } else {
        requestAnimationFrame(drawAll);
      }
    },
    deactivate() {
      viewState.active = false;
      setPlaying(false);
    },
    loadSession,
    redraw: drawAll,
  };
})();
