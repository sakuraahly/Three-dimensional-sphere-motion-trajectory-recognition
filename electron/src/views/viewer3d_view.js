'use strict';

(function () {
  window.Views = window.Views || {};
  const PRESETS = {
    perspective: { yaw: .72, pitch: -.38, zoom: 1, panX: 0, panY: 0, mode: 'perspective' },
    xy: { yaw: 0, pitch: -Math.PI / 2 + .001, zoom: 1.05, panX: 0, panY: 0, mode: 'orthographic' },
    xz: { yaw: 0, pitch: 0, zoom: 1.05, panX: 0, panY: 0, mode: 'orthographic' },
    yz: { yaw: -Math.PI / 2, pitch: 0, zoom: 1.05, panX: 0, panY: 0, mode: 'orthographic' },
  };
  const state = {
    active: false, sessionRel: '', smooth: false, loading: false, rawTraj: null, points: [],
    bounds: null, maxSpeed: 1, preset: 'perspective', camera: { ...PRESETS.perspective },
    playing: false, speed: 1, cursor: 0, tool: 'orbit', showTools: true, showNPanel: true,
    layers: { tube: true, points: true, grid: true, axes: true, drops: true, velocity: true, bbox: true },
    options: { tubeRadius: 1, pointSize: 1, gridScale: 1 }, colorMode: 'speed',
    measure: { a: null, b: null }, hover: null, abA: null, abB: null,
  };
  let host = null, bound = null, renderer = null, renderCanvas = null, playRaf = 0, cameraRaf = 0;
  let cameraAnimEnd = null;
  let lastTick = 0, loadGeneration = 0, drag = null;
  const esc = (v) => String(v ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const clamp = (x, a, b) => Math.max(a, Math.min(b, x));
  const byId = (id) => document.getElementById(id);
  const tr = (zh, en) => host?.getLang?.() === 'en-US' ? en : zh;
  const toast = (msg) => host?.toast?.(msg);
  const sessions = () => (host?.getSessions?.() || []).filter((s) => s.kind ? s.kind === 'stereo' : s.group === 'stereo');
  function normalizePoints(raw) {
    if (!Array.isArray(raw)) return [];
    const out = raw.map((p, i) => {
      const q = Array.isArray(p) ? { x: p[0], y: p[1], z: p[2], confident: p.length > 3 ? p[3] : true } : p || {};
      const xyz = Array.isArray(q.xyz) ? q.xyz : [];
      const num = (v, d = 0) => Number.isFinite(Number(v)) ? Number(v) : d;
      return { frame: num(q.frame, i), t: num(q.t ?? q.timestamp_s, i / 30),
        x: num(q.x ?? xyz[0]), y: num(q.y ?? xyz[1]), z: num(q.z ?? xyz[2]),
        vx: num(q.vx, NaN), vy: num(q.vy, NaN), vz: num(q.vz, NaN),
        v: num(q.v ?? q.speed, NaN), a: 0, confident: q.confident === undefined ? true : Boolean(q.confident) };
    });
    out.forEach((p, i) => {
      const a = out[Math.max(0, i - 1)], b = out[Math.min(out.length - 1, i + 1)];
      const dt = Math.max(1e-4, b.t - a.t);
      for (const key of ['x', 'y', 'z']) if (!Number.isFinite(p['v' + key])) p['v' + key] = (b[key] - a[key]) / dt;
      if (!Number.isFinite(p.v)) p.v = Math.hypot(p.vx, p.vy, p.vz);
      if (i) p.a = (p.v - out[i - 1].v) / Math.max(1e-4, p.t - out[i - 1].t);
    });
    return out;
  }
  function stats(points, rawBounds) {
    if (!points.length) { state.bounds = null; state.maxSpeed = 1; return; }
    const min = [Infinity, Infinity, Infinity], max = [-Infinity, -Infinity, -Infinity];
    points.forEach((p) => [p.x, p.y, p.z].forEach((v, i) => { min[i] = Math.min(min[i], v); max[i] = Math.max(max[i], v); }));
    state.bounds = rawBounds?.min?.length === 3 && rawBounds?.max?.length === 3
      ? { min: rawBounds.min.map(Number), max: rawBounds.max.map(Number) } : { min, max };
    state.maxSpeed = Math.max(.001, ...points.map((p) => p.v));
  }
  function scene() {
    const canvas = byId('cloud'); if (!canvas) return null;
    const r = canvas.getBoundingClientRect();
    return { width: r.width || 900, height: r.height || 520, dpr: window.devicePixelRatio || 1,
      points: state.points, bounds: state.bounds, camera: state.camera, layers: state.layers,
      options: state.options, colorMode: state.colorMode, maxSpeed: state.maxSpeed, cursor: state.cursor,
      measure: state.measure, theme: document.documentElement.dataset.theme === 'light' ? 'light' : 'dark' };
  }
  function ensureRenderer() {
    const canvas = byId('cloud'); if (!canvas) return;
    if (canvas !== renderCanvas) {
      renderer?.dispose(); renderCanvas = canvas;
      renderer = window.Viewer3DEngine?.createRenderer(canvas) || null;
    }
  }
  function overlay() {
    const canvas = byId('v3d-overlay'); if (!canvas || !renderer) return;
    const r = canvas.getBoundingClientRect(), dpr = window.devicePixelRatio || 1, w = r.width || 900, h = r.height || 520;
    if (canvas.width !== Math.round(w * dpr)) canvas.width = Math.round(w * dpr);
    if (canvas.height !== Math.round(h * dpr)) canvas.height = Math.round(h * dpr);
    const c = canvas.getContext('2d'); c.setTransform(dpr, 0, 0, dpr, 0, 0); c.clearRect(0, 0, w, h);
    if (!state.bounds) return;
    const lo = state.bounds.min, span = Math.max(...state.bounds.max.map((v, i) => v - lo[i]), .0001);
    c.font = '700 12px Consolas, monospace'; c.textAlign = 'left';
    [['X', [lo[0] + span * .5, lo[1], lo[2]], '#f87171'], ['Y', [lo[0], lo[1] + span * .5, lo[2]], '#34d399'], ['Z', [lo[0], lo[1], lo[2] + span * .5], '#60a5fa']].forEach(([label, p, color]) => {
      if (state.layers.axes === false) return; const q = renderer.projectToScreen(p); if (!q) return;
      c.fillStyle = color; c.fillText(label, q.x + 5, q.y + 4);
    });
    if (state.hover) {
      const q = renderer.projectToScreen(state.hover.point); if (q) {
        c.strokeStyle = '#f8fafc'; c.lineWidth = 1; c.beginPath();
        c.moveTo(q.x - 11, q.y); c.lineTo(q.x + 11, q.y); c.moveTo(q.x, q.y - 11); c.lineTo(q.x, q.y + 11); c.stroke();
      }
    }
    for (const [label, p, color] of [['A', state.measure.a, '#22d3ee'], ['B', state.measure.b, '#fbbf24']]) {
      if (!p) continue; const q = renderer.projectToScreen(p); if (!q) continue; c.fillStyle = color; c.fillText(label, q.x + 10, q.y - 10);
    }
    if (state.measure.a && state.measure.b) {
      const a = state.measure.a, b = state.measure.b, mid = [(a.x + b.x) / 2, (a.y + b.y) / 2, (a.z + b.z) / 2], q = renderer.projectToScreen(mid);
      if (q) { c.fillStyle = '#a5f3fc'; c.fillText('DIST = ' + Math.hypot(b.x - a.x, b.y - a.y, b.z - a.z).toFixed(3) + ' m', q.x + 8, q.y - 8); }
    }
  }
  function measureText() {
    const a = state.measure.a, b = state.measure.b;
    if (!a) return tr('选取轨迹点 A，再选取 B', 'Pick point A, then point B');
    if (!b) return `A #${a.frame} · ${tr('选取 B', 'Pick B')}`;
    const dx = b.x - a.x, dy = b.y - a.y, dz = b.z - a.z, dt = b.t - a.t;
    return `A #${a.frame} → B #${b.frame} · |ΔP|=${Math.hypot(dx, dy, dz).toFixed(3)} m · ΔX=${dx.toFixed(3)} · ΔY=${dy.toFixed(3)} · ΔZ=${dz.toFixed(3)} · Δt=${dt.toFixed(3)} s · v_avg=${(Math.hypot(dx,dy,dz)/Math.max(Math.abs(dt),1e-4)).toFixed(3)} m/s`;
  }
  function updateHud() {
    const pts = state.points, i = clamp(Math.round(state.cursor), 0, Math.max(0, pts.length - 1)), p = pts[i];
    const read = byId('v3d-readout'), badge = byId('v3d-frame-badge'), scrub = byId('v3d-scrub');
    if (scrub) { scrub.max = String(Math.max(0, pts.length - 1)); scrub.value = String(i); }
    if (read) read.innerHTML = readoutHtml(p, i, pts.length);
    if (badge) badge.textContent = p ? `#${i + 1} / ${pts.length} · t=${p.t.toFixed(3)}s · v=${p.v.toFixed(2)} m/s` : '#0 / 0';
    const mt = measureText(); if (byId('v3d-measure-panel')) byId('v3d-measure-panel').textContent = mt;
    const hud = document.querySelector('.v3d-measure-hud'); if (hud) { hud.hidden = state.tool !== 'measure' && !state.measure.a; const info = hud.querySelector('.v3d-measure-values'); if (info) info.textContent = mt; }
    const hover = document.querySelector('.v3d-hover-hud'); if (hover) hover.textContent = state.hover ? `#${state.hover.index + 1}  X ${state.hover.point.x.toFixed(3)}  Y ${state.hover.point.y.toFixed(3)}  Z ${state.hover.point.z.toFixed(3)}` : 'Orbit · Pan · Wheel · [T] [N] [M] [5]';
    const meta = document.querySelector('.v3d-viewport-meta'); if (meta) {
      const name = state.preset === 'xy' ? 'Top' : state.preset === 'xz' ? 'Front' : state.preset === 'yz' ? 'Right' : 'User';
      const view = meta.querySelector('.v3d-view-label'); if (view) view.textContent = `${name} ${state.camera.mode === 'orthographic' ? 'Orthographic' : 'Perspective'}`;
      const tool = meta.querySelector('.v3d-tool-label'); if (tool) tool.textContent = state.tool.toUpperCase();
    }
    const proj = byId('v3d-proj-toggle'); if (proj) { const ortho=state.camera.mode==='orthographic'; proj.setAttribute('aria-pressed', String(ortho)); proj.classList.toggle('active',ortho); proj.textContent = ortho ? 'ORTHO' : 'PERSP'; }
    const ab = byId('v3d-ab-badge'); if (ab) ab.textContent = state.abA == null ? 'A–B —' : `A ${state.abA + 1} · B ${state.abB == null ? '—' : state.abB + 1}`;
  }
  function readoutHtml(p, i, total) {
    const rows = [['Frame', p ? `#${i + 1}/${total}` : '#0/0'], ['t', p ? `${p.t.toFixed(3)} s` : '—'],
      ...['x','y','z','vx','vy','vz'].map((k) => [k.length===1?k.toUpperCase():k, p ? p[k].toFixed(3) : '—']),
      ['|v|', p ? `${p.v.toFixed(2)} m/s` : '—'], ['a', p ? `${p.a.toFixed(2)} m/s²` : '—']];
    return rows.map(([key,value]) => `<div class="v3d-kv"><span class="v3d-k">${key}</span><b class="v3d-v">${value}</b></div>`).join('');
  }
  function drawSpark() {
    const canvas = byId('v3d-spark'); if (!canvas) return; const r = canvas.getBoundingClientRect(), dpr = window.devicePixelRatio || 1, w = r.width || 260, h = r.height || 88;
    if (canvas.width !== Math.round(w*dpr)) canvas.width = Math.round(w*dpr); if (canvas.height !== Math.round(h*dpr)) canvas.height = Math.round(h*dpr);
    const c = canvas.getContext('2d'); c.setTransform(dpr,0,0,dpr,0,0); c.clearRect(0,0,w,h);
    const pts = state.points; if (pts.length < 2) return;
    const lo = state.bounds.min[2], hi = state.bounds.max[2], step = Math.max(1, Math.ceil(pts.length / w));
    for (const [fn,max,color] of [[p=>p.v,state.maxSpeed,'#22d3ee'],[p=>p.z-lo,hi-lo||1,'#fbbf24']]) {
      c.strokeStyle=color;c.lineWidth=1.5;c.beginPath();for(let i=0;i<pts.length;i+=step){const x=8+i/(pts.length-1)*(w-16),y=h-8-clamp(fn(pts[i])/max,0,1)*(h-16);if(i===0)c.moveTo(x,y);else c.lineTo(x,y);}c.stroke();
    }
    c.strokeStyle='#e2e8f0';const x=8+state.cursor/(pts.length-1)*(w-16);c.beginPath();c.moveTo(x,0);c.lineTo(x,h);c.stroke();
  }
  function drawAll() {
    ensureRenderer(); const s = scene(); if (renderer && s) renderer.render(s);
    const badge = byId('v3d-renderer-badge'); if (badge) badge.textContent = renderer?.backend || 'Canvas2D';
    if (byId('v3d-gizmo')) window.Viewer3DEngine?.drawGizmo(byId('v3d-gizmo'), state.camera, state.gizmoHover);
    overlay(); drawSpark(); updateHud();
  }
  function animateCamera(target, preset) {
    if (cameraRaf) cancelAnimationFrame(cameraRaf);
    const start = { ...state.camera }, begin = performance.now();
    cameraAnimEnd = { ...start, ...target };
    state.preset = preset || 'custom';
    document.querySelectorAll('[data-v3d-preset]').forEach((b) => b.classList.toggle('active', b.dataset.v3dPreset === state.preset));
    const tick = (now) => { const t = clamp((now-begin)/220,0,1), e = 1-Math.pow(1-t,3);
      for (const k of ['yaw','pitch','zoom','panX','panY']) state.camera[k] = start[k]+(cameraAnimEnd[k]-start[k])*e;
      state.camera.mode=cameraAnimEnd.mode;drawAll();if(t<1)cameraRaf=requestAnimationFrame(tick);else {cameraAnimEnd=null;cameraRaf=0;} };
    cameraRaf=requestAnimationFrame(tick);
  }
  function fitView() { animateCamera({ zoom: 1, panX: 0, panY: 0 }, state.preset); }
  function setTool(tool) { state.tool=tool; document.querySelectorAll('[data-v3d-tool]').forEach((b)=>b.classList.toggle('active',b.dataset.v3dTool===tool)); const wrap=document.querySelector('.v3d-viewport'); if(wrap){wrap.classList.remove('cursor-orbit','cursor-pan','cursor-measure');wrap.classList.add('cursor-'+tool);}drawAll(); }
  function stopLoop() { if(playRaf) cancelAnimationFrame(playRaf);playRaf=0; }
  function setPlaying(on) { state.playing=Boolean(on)&&state.points.length>1;const b=byId('v3d-play');if(b)b.textContent=state.playing?tr('暂停','Pause'):tr('播放','Play');stopLoop();lastTick=0;if(state.playing)playRaf=requestAnimationFrame(tick); }
  function tick(now) { playRaf=0;if(!state.active||!state.playing)return;if(lastTick){let next=state.cursor+Math.min(.1,(now-lastTick)/1000)*30*state.speed;const end=state.abB??state.points.length-1,begin=state.abA??0;if(next>end)next=begin;state.cursor=next;}lastTick=now;drawAll();playRaf=requestAnimationFrame(tick); }
  function stepFrame(delta) { if(!state.points.length)return;state.cursor=clamp(Math.round(state.cursor)+delta,0,state.points.length-1);drawAll(); }
  async function loadSession(rel) {
    if(!rel)return null;const gen=++loadGeneration;state.sessionRel=rel;state.loading=true;setPlaying(false);render();
    let data=null;
    if(window.shell?.daemonCall)try{const r=await window.shell.daemonCall('viewer.trajectory',{session_dir:rel,smooth:state.smooth});if(gen!==loadGeneration)return null;if(r?.ok&&r.data){host?.onDaemonActivity?.(true);const p=r.data;data={...p,present:Array.isArray(p.points)&&p.points.length>0,total_points:p.count??p.points?.length??0,session:p.session_dir||rel,meta:{...p.summary,n_matched:p.summary?.n_returned??p.count??0}};}}catch(_){}
    if(!data&&window.shell?.call)try{const r=await window.shell.call('trajectory',{session:rel});if(gen!==loadGeneration)return null;if(r?.ok)data=r.data;}catch(_){}
    if(gen!==loadGeneration)return null;state.loading=false;state.rawTraj=data;state.points=data?.present?normalizePoints(data.points):[];stats(state.points,data?.bounds);state.cursor=0;state.measure={a:null,b:null};host?.onTrajectoryLoaded?.(rel,data);render();return data;
  }
  function exportCsv() {
    if(!state.points.length){toast(tr('暂无可导出的轨迹点。','No trajectory points to export.'));return;}
    const cell=(v)=>{const x=String(v??'');return /[",\r\n]/.test(x)?'"'+x.replace(/"/g,'""')+'"':x;};
    const rows=['frame,t,x,y,z,speed,confident'];state.points.forEach((p)=>rows.push([p.frame,p.t,p.x,p.y,p.z,p.v,p.confident?1:0].map(cell).join(',')));
    const blob=new Blob(['\uFEFF'+rows.join('\r\n')],{type:'text/csv;charset=utf-8;'}),url=URL.createObjectURL(blob),a=document.createElement('a');
    a.href=url;a.download='traj3d_'+(state.sessionRel.split(/[\\/]/).pop()||'session').replace(/[^A-Za-z0-9_.-]/g,'_')+'.csv';document.body.appendChild(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(url),1000);toast(tr('CSV 已导出：','CSV exported: ')+a.download);
  }
  function render() {
    const stage=document.querySelector('.stage[data-stage="viewer3d"]');if(!stage)return;
    const all=sessions(),known=all.filter((s)=>typeof s.traj_points==='number');
    if(!state.sessionRel&&known.length){state.sessionRel=[...known].sort((a,b)=>b.traj_points-a.traj_points)[0].rel;if(state.active&&!state.rawTraj&&!state.loading)void loadSession(state.sessionRel);}
    const options=all.map((s)=>`<option value="${esc(s.rel)}" ${state.sessionRel===s.rel?'selected':''}>${esc(s.id)}${s.has_traj3d?' · 3D'+(typeof s.traj_points==='number'?' '+s.traj_points:''):''}</option>`).join('');
    const traj=state.rawTraj,meta=traj?.meta||{},has=state.points.length>0,task=host?.getTask?.(),vTask=task?.page==='viewer3d'?task:null;
    const baseline=meta.calibration?.baseline_mm!=null?Number(meta.calibration.baseline_mm).toFixed(1)+' mm':'—';
    const stat=(id,label,value)=>`<div id="${id}"><span>${esc(label)}</span><b class="mono">${esc(value)}</b></div>`;
    stage.innerHTML=`<div class="v3d-cad-shell">
      <header class="v3d-cad-header">
        <label>${tr('双目会话','Stereo session')} <select id="v3d-session">${options||'<option value="">—</option>'}</select></label>
        <button class="btn small" id="v3d-load" ${state.sessionRel?'':'disabled'}>${tr('加载','Load')}</button>
        <button class="btn small primary" id="v3d-rebuild" ${state.sessionRel?'':'disabled'}>${tr('重建 3D','Reconstruct')}</button>
        <label class="v3d-smooth-toggle"><input type="checkbox" id="v3d-smooth" ${state.smooth?'checked':''}> ${tr('平滑','Smooth')}</label>
        <button class="btn small ${state.camera.mode==='orthographic'?'active':''}" id="v3d-proj-toggle" aria-pressed="${state.camera.mode==='orthographic'}">${state.camera.mode==='orthographic'?'ORTHO':'PERSP'}</button>
        <div class="v3d-presets">${[['perspective','3D 透视'],['xy','俯视 XY'],['xz','正视 XZ'],['yz','侧视 YZ']].map(([k,v])=>`<button class="chip ${state.preset===k?'active':''}" data-v3d-preset="${k}">${v}</button>`).join('')}<button class="btn small" id="v3d-fit">${tr('适配画面','Frame All')}</button><button class="btn small" id="v3d-reset">${tr('重置视角','Reset')}</button></div>
        <select id="v3d-color-mode"><option value="speed">Speed</option><option value="z">Z</option><option value="y">Y</option><option value="time">Time</option></select>
        <button class="btn small v3d-export-btn" type="button" data-viewer-action="export-csv">${tr('导出 CSV','Export CSV')}</button>
        <button class="btn small ${state.showTools?'active':''}" id="v3d-toggle-tools" aria-label="Tool shelf">T</button><button class="btn small ${state.showNPanel?'active':''}" id="v3d-toggle-npanel" aria-label="N panel">N</button>
      </header>
      <div class="v3d-cad-body ${state.showTools?'':'tools-collapsed'} ${state.showNPanel?'':'npanel-collapsed'}">
        <aside id="v3d-toolshelf" class="v3d-toolshelf" ${state.showTools?'':'hidden'}>
          <div class="v3d-tool-group">${[['orbit','Orbit'],['pan','Pan'],['measure','DIST']].map(([k,v])=>`<button class="v3d-tool-btn ${state.tool===k?'active':''}" data-v3d-tool="${k}">${v}</button>`).join('')}</div>
          <div class="v3d-tool-divider"></div>
          <div class="v3d-layer-group">${[['tube','Tube','3D 轨迹管 / Tube'],['points','Pts','采样点 / Sample Points'],['grid','Grid','地面网格 / Floor Grid'],['axes','Axes','世界坐标轴 / XYZ Axes'],['drops','Drop','投影落影线 / Drop Lines'],['velocity','Vel','速度矢量 / Velocity Vector'],['bbox','Box','包围盒 / Bounding Box']].map(([k,label,title])=>`<button class="v3d-layer-btn ${state.layers[k]?'active':''}" data-v3d-layer="${k}" aria-pressed="${state.layers[k]}" title="${esc(title)}" aria-label="${esc(title)}">${label}</button>`).join('')}</div>
        </aside>
        <div class="v3d-viewport cloud-wrap cursor-${state.tool}">
          <canvas id="cloud" width="900" height="520"></canvas>
          <canvas id="v3d-overlay" class="v3d-overlay-2d" width="900" height="520"></canvas>
          <canvas id="v3d-gizmo" class="v3d-gizmo" width="116" height="116"></canvas>
          <div class="v3d-viewport-meta"><span class="v3d-hud-pill v3d-view-label"></span><span class="v3d-hud-pill mono" id="v3d-renderer-badge"></span><span class="v3d-hud-pill v3d-tool-label"></span></div>
          <div class="v3d-measure-hud" ${state.tool==='measure'||state.measure.a?'':'hidden'}><span class="v3d-measure-values"></span><button class="btn small" id="v3d-measure-clear">${tr('清除','Clear')}</button></div>
          <div class="v3d-hover-hud"></div>
          <div class="v3d-legend" ${has?'':'hidden'}><span>${tr('慢','Slow')}</span><i class="v3d-grad"></i><span>${tr('快','Fast')}</span></div>
          <div class="cloud-empty" ${has?'hidden':''}>${esc(state.loading?tr('正在加载轨迹…','Loading trajectory…'):tr('暂无 3D 轨迹，请重建。','No 3D trajectory. Reconstruct this session.'))}</div>
        </div>
        <aside id="v3d-npanel" class="v3d-npanel" ${state.showNPanel?'':'hidden'}>
          <section class="v3d-nsection"><h3>Transform & Kinematics</h3><div id="v3d-readout" class="mono">${readoutHtml(state.points[clamp(Math.round(state.cursor),0,Math.max(0,state.points.length-1))],Math.round(state.cursor),state.points.length)}</div></section>
          <section class="v3d-nsection"><h3>DIST</h3><div id="v3d-measure-panel" class="mono"></div></section>
          <section class="v3d-nsection"><h3>Viewport Display</h3>${[['tube-radius','Tube Radius'],['point-size','Point Size'],['grid-scale','Grid Scale']].map(([k,v])=>{const val=state.options[k.replace(/-([a-z])/g,(_,c)=>c.toUpperCase())];return `<label class="v3d-slider-row"><span>${v}</span><input id="v3d-${k}" type="range" min="0.5" max="3.0" step="0.1" value="${val}"><b class="mono">${val}</b></label>`;}).join('')}</section>
          <section class="v3d-nsection cloud-stats">${stat('statPoints',tr('轨迹点数','Points'),traj?.total_points??state.points.length)}${stat('statMatched',tr('匹配帧','Matched'),meta.n_matched??'—')}${stat('statBaseline',tr('基线','Baseline'),baseline)}${stat('statMaxSpeed',tr('峰值速度','Peak speed'),has?state.maxSpeed.toFixed(2)+' m/s':'—')}${stat('statSession',tr('会话','Session'),traj?.session||'—')}</section>
          <section class="v3d-nsection v3d-spark-wrap"><h3>${tr('速度与深度','Speed & Depth')}</h3><canvas id="v3d-spark" height="88"></canvas></section>
          <details class="v3d-details"><summary>${tr('会话元数据与重建日志','Session metadata & rebuild log')}</summary><div class="kv-list">${Object.entries(meta).filter(([,v])=>typeof v!=='object').map(([k,v])=>`<div class="kv-row"><span>${esc(k)}</span><b>${esc(v)}</b></div>`).join('')}</div><pre class="log-box short" id="traj-log">${esc(vTask?.lines?.length?vTask.lines.join('\n'):tr('任务开始后显示日志。','Rebuild log appears here.'))}</pre></details>
        </aside>
      </div>
      <div class="v3d-timeline-dock">
        <div class="v3d-step-group"><button class="v3d-step-btn" id="v3d-step-start">|&lt;</button><button class="v3d-step-btn" id="v3d-step-prev">&lt;</button><button class="btn small primary" id="v3d-play" ${has?'':'disabled'}>${state.playing?tr('暂停','Pause'):tr('播放','Play')}</button><button class="v3d-step-btn" id="v3d-step-next">&gt;</button><button class="v3d-step-btn" id="v3d-step-end">&gt;|</button></div>
        <input id="v3d-scrub" class="v3d-scrubber" type="range" min="0" max="${Math.max(0,state.points.length-1)}" value="${Math.round(state.cursor)}" ${has?'':'disabled'}>
        <span id="v3d-frame-badge" class="v3d-frame-badge mono"></span>
        <div class="v3d-ab-group"><button class="v3d-step-btn" id="v3d-ab-a">${tr('设 A','Set A')}</button><button class="v3d-step-btn" id="v3d-ab-b">${tr('设 B','Set B')}</button><button class="v3d-step-btn" id="v3d-ab-clear">${tr('清','Clear')}</button><span class="v3d-frame-badge mono" id="v3d-ab-badge"></span></div>
        <select id="v3d-speed" class="v3d-speed-select">${[.25,.5,1,2].map((v)=>`<option value="${v}" ${state.speed===v?'selected':''}>${v}x</option>`).join('')}</select>
      </div>
    </div>`;
    if(byId('v3d-color-mode'))byId('v3d-color-mode').value=state.colorMode;
    requestAnimationFrame(drawAll);
  }
  function togglePanel(which) { const key=which==='tools'?'showTools':'showNPanel';state[key]=!state[key];const body=document.querySelector('.v3d-cad-body'),panel=byId(which==='tools'?'v3d-toolshelf':'v3d-npanel');body?.classList.toggle(which==='tools'?'tools-collapsed':'npanel-collapsed',!state[key]);if(panel)panel.hidden=!state[key];byId(which==='tools'?'v3d-toggle-tools':'v3d-toggle-npanel')?.classList.toggle('active',state[key]);requestAnimationFrame(drawAll); }
  function bindEvents() {
    const stage=document.querySelector('.stage[data-stage="viewer3d"]');if(!stage||bound===stage)return;bound=stage;
    stage.addEventListener('click',(e)=>{
      const el=e.target.closest('button');if(!el)return;
      if(el.id==='v3d-load'){const rel=byId('v3d-session')?.value;if(rel)void loadSession(rel);}
      else if(el.id==='v3d-rebuild'){if(state.sessionRel)host?.reconstruct?.(state.sessionRel);}
      else if(el.dataset.viewerAction==='export-csv')exportCsv();
      else if(el.dataset.v3dPreset)animateCamera(PRESETS[el.dataset.v3dPreset],el.dataset.v3dPreset);
      else if(el.id==='v3d-reset')animateCamera(PRESETS.perspective,'perspective');
      else if(el.id==='v3d-fit')fitView();
      else if(el.id==='v3d-proj-toggle'){state.camera.mode=state.camera.mode==='perspective'?'orthographic':'perspective';if(cameraAnimEnd)cameraAnimEnd.mode=state.camera.mode;drawAll();}
      else if(el.dataset.v3dTool)setTool(el.dataset.v3dTool);
      else if(el.dataset.v3dLayer){const k=el.dataset.v3dLayer;state.layers[k]=!state.layers[k];el.classList.toggle('active',state.layers[k]);el.setAttribute('aria-pressed',String(state.layers[k]));drawAll();}
      else if(el.id==='v3d-toggle-tools')togglePanel('tools');else if(el.id==='v3d-toggle-npanel')togglePanel('npanel');
      else if(el.id==='v3d-measure-clear'){state.measure={a:null,b:null};drawAll();}
      else if(el.id==='v3d-play')setPlaying(!state.playing);
      else if(el.id==='v3d-step-start'){state.cursor=0;drawAll();}
      else if(el.id==='v3d-step-prev')stepFrame(-1);else if(el.id==='v3d-step-next')stepFrame(1);
      else if(el.id==='v3d-step-end'){state.cursor=Math.max(0,state.points.length-1);drawAll();}
      else if(el.id==='v3d-ab-a'){state.abA=Math.round(state.cursor);drawAll();}
      else if(el.id==='v3d-ab-b'){state.abB=Math.round(state.cursor);drawAll();}
      else if(el.id==='v3d-ab-clear'){state.abA=null;state.abB=null;drawAll();}
    });
    stage.addEventListener('change',(e)=>{const x=e.target;if(x.id==='v3d-session'){if(x.value)void loadSession(x.value);}else if(x.id==='v3d-smooth'){state.smooth=x.checked;if(state.sessionRel)void loadSession(state.sessionRel);}else if(x.id==='v3d-speed')state.speed=Number(x.value)||1;else if(x.id==='v3d-color-mode'){state.colorMode=x.value;drawAll();}});
    stage.addEventListener('input',(e)=>{const x=e.target;if(x.id==='v3d-scrub'){state.cursor=Number(x.value)||0;drawAll();}else if(['v3d-tube-radius','v3d-point-size','v3d-grid-scale'].includes(x.id)){const k=x.id.slice(4).replace(/-([a-z])/g,(_,c)=>c.toUpperCase());state.options[k]=Number(x.value)||1;const value=x.closest('.v3d-slider-row')?.querySelector('b');if(value)value.textContent=x.value;drawAll();}});
    stage.addEventListener('contextmenu',(e)=>{if(e.target.id==='cloud'||e.target.id==='v3d-gizmo')e.preventDefault();});
    stage.addEventListener('mousedown',(e)=>{if(e.target.id==='cloud'||e.target.id==='v3d-gizmo'){const gizmo=e.target.id==='v3d-gizmo';drag={kind:gizmo?'gizmo':state.tool==='measure'&&e.button===0?'measure':e.button===2||e.shiftKey||state.tool==='pan'?'pan':'orbit',x:e.clientX,y:e.clientY,startX:e.clientX,startY:e.clientY,moved:false,axis:gizmo?window.Viewer3DEngine?.hitTestGizmo(e.target,e.clientX,e.clientY,state.camera):null};e.preventDefault();}else if(e.target.id==='v3d-spark'){drag={kind:'spark'};scrubSpark(e);}});
    stage.addEventListener('mousemove',(e)=>{if(e.target.id==='cloud'&&!drag){ensureRenderer();state.hover=renderer?.pickPoint(e.clientX,e.clientY)||null;if(state.tool==='measure')drawAll();else updateHud();}else if(e.target.id==='v3d-gizmo'&&!drag){state.gizmoHover=window.Viewer3DEngine?.hitTestGizmo(e.target,e.clientX,e.clientY,state.camera)?.axisId||null;window.Viewer3DEngine?.drawGizmo(e.target,state.camera,state.gizmoHover);}});
    stage.addEventListener('mouseleave',(e)=>{if(e.target.id==='cloud'){state.hover=null;drawAll();}});
    window.addEventListener('mousemove',(e)=>{if(!drag)return;if(drag.kind==='spark'){scrubSpark(e);return;}const dx=e.clientX-drag.x,dy=e.clientY-drag.y;if(Math.hypot(e.clientX-drag.startX,e.clientY-drag.startY)>4)drag.moved=true;drag.x=e.clientX;drag.y=e.clientY;if(drag.kind==='orbit'||drag.kind==='gizmo'){state.camera.yaw+=dx*.009;state.camera.pitch=clamp(state.camera.pitch-dy*.008,-1.569,1.569);state.preset='custom';drawAll();}else if(drag.kind==='pan'){state.camera.panX+=dx;state.camera.panY+=dy;drawAll();}});
    window.addEventListener('mouseup',(e)=>{if(!drag)return;const d=drag;drag=null;if(d.kind==='gizmo'&&!d.moved&&d.axis){const a=d.axis;const preset=a.axisId.includes('Y')?'xy':a.axisId.includes('X')?'yz':'xz';animateCamera({yaw:a.yaw,pitch:a.pitch,mode:'orthographic'},preset);}else if(d.kind==='measure'&&!d.moved){ensureRenderer();const hit=renderer?.pickPoint(e.clientX,e.clientY);if(hit){if(!state.measure.a||state.measure.b)state.measure={a:hit.point,b:null};else state.measure.b=hit.point;drawAll();}}});
    stage.addEventListener('wheel',(e)=>{if(e.target.id!=='cloud')return;e.preventDefault();state.camera.zoom=clamp(state.camera.zoom*(e.deltaY>0?.91:1.1),.08,30);drawAll();},{passive:false});
    window.addEventListener('resize',()=>{if(state.active)drawAll();});
    window.addEventListener('keydown',(e)=>{if(!state.active)return;const tag=String(e.target?.tagName||'').toUpperCase();if(['INPUT','SELECT','TEXTAREA','BUTTON'].includes(tag)||e.target?.isContentEditable)return;
      const k=e.code;if(!['Space','ArrowLeft','ArrowRight','Home','NumpadDecimal','Period','Numpad5','Digit5','Numpad7','Digit7','Numpad1','Digit1','Numpad3','Digit3','Numpad0','Digit0','KeyR','KeyT','KeyN','KeyM','Escape'].includes(k))return;
      e.preventDefault();if(e.repeat)return;
      if(k==='Space'){if(state.points.length)setPlaying(!state.playing);else toast(tr('暂无可回放的轨迹点。','No trajectory points to play.'));}
      else if(k==='ArrowLeft')stepFrame(-1);else if(k==='ArrowRight')stepFrame(1);
      else if(['Home','NumpadDecimal','Period'].includes(k))fitView();
      else if(['Numpad5','Digit5'].includes(k)){state.camera.mode=state.camera.mode==='perspective'?'orthographic':'perspective';if(cameraAnimEnd)cameraAnimEnd.mode=state.camera.mode;drawAll();}
      else if(['Numpad7','Digit7'].includes(k))animateCamera(PRESETS.xy,'xy');
      else if(['Numpad1','Digit1'].includes(k))animateCamera(PRESETS.xz,'xz');
      else if(['Numpad3','Digit3'].includes(k))animateCamera(PRESETS.yz,'yz');
      else if(['Numpad0','Digit0','KeyR'].includes(k))animateCamera(PRESETS.perspective,'perspective');
      else if(k==='KeyT')togglePanel('tools');else if(k==='KeyN')togglePanel('npanel');
      else if(k==='KeyM')setTool(state.tool==='measure'?'orbit':'measure');
      else if(k==='Escape'){state.measure={a:null,b:null};setTool('orbit');}
    });
  }
  function scrubSpark(e){if(!state.points.length)return;const c=byId('v3d-spark'),r=c?.getBoundingClientRect();if(!r)return;state.cursor=Math.round(clamp((e.clientX-r.left-8)/Math.max(1,r.width-16),0,1)*(state.points.length-1));drawAll();}
  window.Views.viewer3d={
    init(ctx){host=ctx||{};bindEvents();},render(){bindEvents();render();},
    activate(){state.active=true;loadGeneration++;bindEvents();render();if(state.sessionRel&&!state.rawTraj&&!state.loading)void loadSession(state.sessionRel);else requestAnimationFrame(drawAll);},
    deactivate(){state.active=false;loadGeneration++;state.loading=false;setPlaying(false);},
    loadSession,snapshot:()=>({sessionRel:state.sessionRel,rawTraj:state.rawTraj,pointCount:state.points.length}),redraw:drawAll,
  };
})();
