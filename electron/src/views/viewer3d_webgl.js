'use strict';

(function () {
  const TAU = Math.PI * 2;
  const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
  const sub = (a, b) => a.map((v, i) => v - b[i]);
  const add = (a, b) => a.map((v, i) => v + b[i]);
  const mul = (a, s) => a.map((v) => v * s);
  const dot = (a, b) => a.reduce((v, x, i) => v + x * b[i], 0);
  const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  const unit = (a) => mul(a, 1 / (Math.hypot(...a) || 1));
  const xyz = (p) => [p.x, p.y, p.z];
  function cameraBasis(s) {
    const c = s.camera || {};
    const cy = Math.cos(c.yaw || 0), sy = Math.sin(c.yaw || 0);
    const cp = Math.cos(c.pitch || 0), sp = Math.sin(c.pitch || 0);
    return { right: [cy, 0, sy], up: [sy * sp, cp, -cy * sp], forward: [-sy * cp, sp, cy * cp] };
  }
  function metrics(s) {
    const b = s.bounds || { min: [-1, -1, -1], max: [1, 1, 1] };
    const center = s.center || b.min.map((v, i) => (v + b.max[i]) / 2);
    const span = Math.max(s.span || 0, ...b.max.map((v, i) => v - b.min[i]), 1e-4);
    const width = Math.max(1, s.width || 900), height = Math.max(1, s.height || 520);
    const c = s.camera || {}, basis = cameraBasis(s), zoom = clamp(c.zoom || 1, 0.05, 40);
    const f = 1 / Math.tan(38 * Math.PI / 360);
    const distance = span * 2.65;
    const shiftX = (c.panX || 0) / width * 2, shiftY = -(c.panY || 0) / height * 2;
    return { b, center: c.target || center, span, width, height, basis, zoom, f, distance, shiftX, shiftY,
      orthoScale: span * 0.68 / zoom, mode: c.mode || 'perspective' };
  }
  function project(p, m) {
    const q = sub(p, m.center), x = dot(q, m.basis.right), y = dot(q, m.basis.up), z = dot(q, m.basis.forward);
    const aspect = m.width / m.height;
    const depth = m.distance - z;
    if (depth <= 0.001) return null;
    const nx = m.mode === 'orthographic' ? x / (m.orthoScale * aspect) : x * m.f * m.zoom / (depth * aspect);
    const ny = m.mode === 'orthographic' ? y / m.orthoScale : y * m.f * m.zoom / depth;
    return { x: (nx + m.shiftX + 1) * m.width / 2, y: (1 - ny - m.shiftY) * m.height / 2, depth,
      size: m.mode === 'orthographic' ? m.zoom : m.distance / depth * m.zoom };
  }
  function matrix(m) {
    const { right: r, up: u, forward: f } = m.basis;
    const near = Math.max(1e-4, m.span * 0.001), far = m.distance + m.span * 100;
    const persp = m.mode !== 'orthographic', sx = persp ? m.f * m.zoom / (m.width / m.height) : 1 / (m.orthoScale * m.width / m.height);
    const sy = persp ? m.f * m.zoom : 1 / m.orthoScale;
    const zz = persp ? (far + near) / (near - far) : -2 / (far - near);
    const zw = persp ? 2 * far * near / (near - far) : -(far + near) / (far - near);
    const rows = [
      [sx * r[0] - m.shiftX * f[0] * (persp ? 1 : 0), sx * r[1] - m.shiftX * f[1] * (persp ? 1 : 0), sx * r[2] - m.shiftX * f[2] * (persp ? 1 : 0), -sx * dot(r, m.center) + m.shiftX * (persp ? m.distance + dot(f, m.center) : 1)],
      [sy * u[0] - m.shiftY * f[0] * (persp ? 1 : 0), sy * u[1] - m.shiftY * f[1] * (persp ? 1 : 0), sy * u[2] - m.shiftY * f[2] * (persp ? 1 : 0), -sy * dot(u, m.center) + m.shiftY * (persp ? m.distance + dot(f, m.center) : 1)],
      [zz * f[0], zz * f[1], zz * f[2], -zz * (m.distance + dot(f, m.center)) + zw],
      [persp ? -f[0] : 0, persp ? -f[1] : 0, persp ? -f[2] : 0, persp ? m.distance + dot(f, m.center) : 1],
    ];
    if (!persp) {
      rows[0] = [sx * r[0], sx * r[1], sx * r[2], -sx * dot(r, m.center) + m.shiftX];
      rows[1] = [sy * u[0], sy * u[1], sy * u[2], -sy * dot(u, m.center) + m.shiftY];
    }
    return new Float32Array(rows[0].flatMap((_, i) => rows.map((row) => row[i])));
  }
  function color(p, s) {
    const mode = s.colorMode || 'speed', b = s.bounds || { min: [0, 0, 0], max: [1, 1, 1] };
    const pts = s.points || [], first = pts[0] || p, last = pts[pts.length - 1] || p;
    const value = mode === 'z' ? p.z : mode === 'y' ? p.y : mode === 'time' ? p.t : p.v;
    const lo = mode === 'z' ? b.min[2] : mode === 'y' ? b.min[1] : mode === 'time' ? first.t : 0;
    const hi = mode === 'z' ? b.max[2] : mode === 'y' ? b.max[1] : mode === 'time' ? last.t : (s.maxSpeed || 1);
    const q = clamp((value - lo) / (hi - lo || 1), 0, 1);
    return q < 0.5 ? [0.25 + q * 1.2, 0.78 + q * 0.24, 0.98 - q * 1.1] : [0.85 + (q - 0.5) * 0.3, 0.9 - (q - 0.5) * 1.1, 0.35 - (q - 0.5) * 0.25];
  }
  function createRenderer(canvas) {
    let gl = null, ctx = null, programs = null, disposed = false, last = null, m = null;
    function shader(type, source) { const sh = gl.createShader(type); gl.shaderSource(sh, source); gl.compileShader(sh); if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) throw Error(gl.getShaderInfoLog(sh)); return sh; }
    function program(v, f) { const pr = gl.createProgram(); gl.attachShader(pr, shader(gl.VERTEX_SHADER, v)); gl.attachShader(pr, shader(gl.FRAGMENT_SHADER, f)); gl.linkProgram(pr); if (!gl.getProgramParameter(pr, gl.LINK_STATUS)) throw Error(gl.getProgramInfoLog(pr)); return pr; }
    const vertex = '#version 300 es\nprecision highp float;\nin vec3 aPos; in vec3 aColor; in vec3 aNormal; uniform mat4 uMvp; out vec3 vColor; out vec3 vNormal; out vec3 vWorld; void main(){ vColor=aColor; vNormal=aNormal; vWorld=aPos; gl_Position=uMvp*vec4(aPos,1.0); }';
    const lit = '#version 300 es\nprecision highp float;\nin vec3 vColor; in vec3 vNormal; in vec3 vWorld; out vec4 outColor; void main(){ vec3 n=normalize(vNormal); vec3 l=normalize(vec3(0.42,0.85,0.55)); float diff=max(dot(n,l),0.0); float rim=pow(1.0-abs(n.z),2.0); float spec=pow(max(dot(n,normalize(l+vec3(0,0,1))),0.0),24.0); outColor=vec4(vColor*(0.36+0.66*diff)+vec3(0.24*spec+0.19*rim),1.0); }';
    const line = '#version 300 es\nprecision highp float;\nin vec3 vColor; out vec4 outColor; void main(){outColor=vec4(vColor,1.0);}';
    const grid = '#version 300 es\nprecision highp float;\nin vec3 vWorld; uniform float uStep; uniform vec3 uCenter; uniform vec3 uMinor; uniform vec3 uMajor; uniform float uSpan; out vec4 outColor; void main(){ vec2 q=vWorld.xz/uStep; vec2 w=fwidth(q); vec2 g=abs(fract(q-0.5)-0.5)/max(w,vec2(0.001)); float minor=1.0-min(min(g.x,g.y),1.0); vec2 mq=q/5.0; vec2 mg=abs(fract(mq-0.5)-0.5)/max(fwidth(mq),vec2(0.001)); float major=1.0-min(min(mg.x,mg.y),1.0); float fade=1.0-smoothstep(uSpan*1.1,uSpan*4.5,length(vWorld.xz-uCenter.xz)); outColor=vec4(mix(uMinor,uMajor,major),fade*(0.1*minor+0.3*major)); }';
    try {
      gl = canvas.getContext('webgl2', { antialias: true, alpha: true, preserveDrawingBuffer: true });
      if (!gl) throw Error('WebGL2 unavailable');
      programs = { lit: program(vertex, lit), line: program(vertex, line), grid: program(vertex, grid) };
    } catch (_) {
      if (gl && programs) Object.values(programs).forEach((p) => gl.deleteProgram(p));
      gl = null; ctx = canvas.getContext('2d');
    }
    function resize(s) {
      const w = Math.round((s.width || canvas.clientWidth || 900) * (s.dpr || 1));
      const h = Math.round((s.height || canvas.clientHeight || 520) * (s.dpr || 1));
      if (canvas.width !== w) canvas.width = w;
      if (canvas.height !== h) canvas.height = h;
      if (gl) gl.viewport(0, 0, w, h);
      else if (ctx) ctx.setTransform(s.dpr || 1, 0, 0, s.dpr || 1, 0, 0);
    }
    function pickPoint(x, y, rect) {
      if (!last || !m) return null;
      const box = rect || canvas.getBoundingClientRect();
      const px = x - box.left, py = y - box.top;
      let best = null, dist = 22;
      (last.points || []).forEach((p, index) => {
        if (!p.confident) return;
        const q = project(xyz(p), m); if (!q) return;
        const d = Math.hypot(q.x - px, q.y - py);
        if (d < dist) { dist = d; best = { index, point: p, distPx: d, screenX: q.x, screenY: q.y }; }
      });
      return best;
    }
    function geometry(s) {
      const lines = [], triangles = [], gridVerts = [];
      const put = (dst, p, c, n = [0, 1, 0]) => dst.push(...p, ...c, ...n);
      const segment = (a, b, c) => { put(lines, a, c); put(lines, b, c); };
      const tube = (a, b, ra, rb, ca, cb, n0, n1) => {
        for (let j = 0; j < 8; j++) {
          const k = (j + 1) % 8, q = (n, t) => add(mul(n, Math.cos(t * TAU / 8)), mul(cross(unit(sub(b, a)), n), Math.sin(t * TAU / 8)));
          const u = q(n0, j), v = q(n0, k), w = q(n1, j), z = q(n1, k);
          [[add(a, mul(u, ra)), ca, u], [add(b, mul(w, rb)), cb, w], [add(a, mul(v, ra)), ca, v], [add(a, mul(v, ra)), ca, v], [add(b, mul(w, rb)), cb, w], [add(b, mul(z, rb)), cb, z]].forEach((vtx) => put(triangles, ...vtx));
        }
      };
      const sphere = (p, radius, c) => {
        const dirs = [[1,0,0],[-1,0,0],[0,1,0],[0,-1,0],[0,0,1],[0,0,-1]];
        [[0,2,4],[2,1,4],[1,3,4],[3,0,4],[2,0,5],[1,2,5],[3,1,5],[0,3,5]].forEach((face) => face.forEach((i) => put(triangles, add(p, mul(dirs[i], radius)), c, dirs[i])));
      };
      const b = m.b, lo = b.min, hi = b.max, span = m.span, layers = s.layers || {}, options = s.options || {}, pts = s.points || [];
      if (layers.grid !== false) {
        const extent = span * 5, y = lo[1], center = m.center;
        [[-1,-1],[1,-1],[1,1],[-1,-1],[1,1],[-1,1]].forEach(([x,z]) => put(gridVerts, [center[0]+x*extent,y,center[2]+z*extent], [1,1,1]));
      }
      if (layers.axes !== false) {
        [[0,[1,0,0],[0.973,0.443,0.443]],[1,[0,1,0],[0.204,0.827,0.6]],[2,[0,0,1],[0.376,0.647,0.98]]].forEach(([,d,c]) => { const tip = add(lo, mul(d, span*0.5)); segment(lo,tip,c); sphere(tip,span*0.009,c); });
      }
      if (layers.bbox !== false) {
        const p = (x,y,z) => [x ? hi[0] : lo[0],y ? hi[1] : lo[1],z ? hi[2] : lo[2]];
        for(let a=0;a<2;a++) for(let b0=0;b0<2;b0++) for(let c=0;c<2;c++) for(let axis=0;axis<3;axis++) if(![a,b0,c][axis]) { const e=[a,b0,c]; e[axis]=1; segment(p(a,b0,c),p(...e),[0.35,0.43,0.52]); }
      }
      if (layers.drops !== false && pts.length) {
        const step=Math.max(1,Math.floor(pts.length/20));
        for(let i=0;i<pts.length;i+=step) { const p=pts[i]; if(p.confident) segment(xyz(p),[p.x,lo[1],p.z],[0.32,0.46,0.56]); }
        for(let i=step;i<pts.length;i+=step) { const a=pts[i-step], b0=pts[i]; segment([a.x,lo[1],a.z],[b0.x,lo[1],b0.z],[0.22,0.38,0.5]); }
      }
      if (layers.tube !== false && pts.length>1) {
        let normal=[0,1,0], prevT=null; const radius=span*0.0045*(options.tubeRadius||1);
        for(let i=1;i<pts.length;i++) { const a=pts[i-1], b0=pts[i]; if(!a.confident||!b0.confident) {prevT=null;continue;} const pa=xyz(a),pb=xyz(b0),t=unit(sub(pb,pa)); if(Math.hypot(...sub(pb,pa))<1e-8) continue;
          if(prevT) { const axis=cross(prevT,t), len=Math.hypot(...axis); if(len>1e-6) { const u=mul(axis,1/len), angle=Math.atan2(len,dot(prevT,t)); normal=add(add(mul(normal,Math.cos(angle)),mul(cross(u,normal),Math.sin(angle))),mul(u,dot(u,normal)*(1-Math.cos(angle)))); } }
          normal=unit(sub(normal,mul(t,dot(normal,t)))); if(Math.hypot(...normal)<0.1) normal=unit(cross(t,[1,0,0]));
          const ca=color(a,s),cb=color(b0,s),dim=i>(s.cursor||0)?0.42:1;
          tube(pa,pb,radius,radius,mul(ca,dim),mul(cb,dim),normal,normal);prevT=t;
        }
      }
      if (layers.points !== false) { const step=Math.max(1,Math.ceil(pts.length/800)); for(let i=0;i<pts.length;i+=step) if(pts[i].confident) sphere(xyz(pts[i]),span*0.007*(options.pointSize||1),color(pts[i],s)); }
      if (pts.length >= 2) { const radius=span*0.007*(options.pointSize||1)*1.35; if (pts[0].confident) sphere(xyz(pts[0]),radius,[0.204,0.827,0.6]); if (pts[pts.length-1].confident) sphere(xyz(pts[pts.length-1]),radius,[0.984,0.749,0.141]); }
      if (layers.velocity !== false && pts.length) { const p=pts[clamp(Math.round(s.cursor||0),0,pts.length-1)], a=xyz(p), v=[p.vx||0,p.vy||0,p.vz||0], mag=Math.hypot(...v); sphere(a,span*0.016,[1,0.94,0.72]); if(mag>1e-7) { const end=add(a,mul(unit(v),Math.min(span*0.32,mag*span*0.15))); segment(a,end,[1,0.77,0.28]); sphere(end,span*0.012,[1,0.77,0.28]); } }
      const measure=s.measure||{};
      if(measure.a && measure.b) { const a=xyz(measure.a),b0=xyz(measure.b);segment(a,b0,[0.18,0.91,0.98]);sphere(a,span*0.014,[0.18,0.91,0.98]);sphere(b0,span*0.014,[1,0.72,0.26]); const x=[b0[0],a[1],a[2]],y=[b0[0],b0[1],a[2]];segment(a,x,[0.9,0.32,0.32]);segment(x,y,[0.2,0.8,0.55]);segment(y,b0,[0.3,0.58,0.98]); }
      return { lines, triangles, gridVerts };
    }
    function renderGL(s) {
      const light=s.theme==='light'; gl.clearColor(light?0.94:0.055,light?0.96:0.07,light?0.98:0.105,1);gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);gl.enable(gl.DEPTH_TEST);gl.enable(gl.BLEND);gl.blendFunc(gl.SRC_ALPHA,gl.ONE_MINUS_SRC_ALPHA);
      const geo=geometry(s), mat=matrix(m);
      function draw(pr,data,mode,extra) { if(!data.length)return;gl.useProgram(pr); const buffer=gl.createBuffer();gl.bindBuffer(gl.ARRAY_BUFFER,buffer);gl.bufferData(gl.ARRAY_BUFFER,new Float32Array(data),gl.STREAM_DRAW);[['aPos',0],['aColor',3],['aNormal',6]].forEach(([name,offset])=>{const loc=gl.getAttribLocation(pr,name);if(loc>=0){gl.enableVertexAttribArray(loc);gl.vertexAttribPointer(loc,3,gl.FLOAT,false,36,offset*4);}});gl.uniformMatrix4fv(gl.getUniformLocation(pr,'uMvp'),false,mat);if(extra)extra(pr);gl.drawArrays(mode,0,data.length/9);gl.deleteBuffer(buffer); }
      gl.depthMask(false);draw(programs.grid,geo.gridVerts,gl.TRIANGLES,(pr)=>{const gridScale=clamp(Number(s.options?.gridScale)||1,0.25,4);const step=Math.pow(10,Math.floor(Math.log10(m.span/8)))/gridScale;gl.uniform1f(gl.getUniformLocation(pr,'uStep'),step);gl.uniform3fv(gl.getUniformLocation(pr,'uCenter'),m.center);gl.uniform1f(gl.getUniformLocation(pr,'uSpan'),m.span);gl.uniform3fv(gl.getUniformLocation(pr,'uMinor'),light?[0.28,0.36,0.46]:[0.48,0.56,0.66]);gl.uniform3fv(gl.getUniformLocation(pr,'uMajor'),light?[0.18,0.27,0.37]:[0.65,0.72,0.82]);});gl.depthMask(true);draw(programs.lit,geo.triangles,gl.TRIANGLES);draw(programs.line,geo.lines,gl.LINES);
    }
    function render2D(s) {
      if(!ctx)return;const light=s.theme==='light';ctx.fillStyle=light?'#eef2f7':'#0e121b';ctx.fillRect(0,0,m.width,m.height);const b=m.b,lo=b.min,hi=b.max,span=m.span,pts=s.points||[],layers=s.layers||{};
      const line=(a,b0,c,w=1,dash=[])=>{const x=project(a,m),y=project(b0,m);if(!x||!y)return;ctx.strokeStyle=c;ctx.lineWidth=w;ctx.setLineDash(dash);ctx.beginPath();ctx.moveTo(x.x,x.y);ctx.lineTo(y.x,y.y);ctx.stroke();ctx.setLineDash([]);};
      const orb=(p,r,c)=>{const q=project(p,m);if(!q)return;const rad=Math.max(2,r*q.size);const g=ctx.createRadialGradient(q.x-rad*.3,q.y-rad*.3,0,q.x,q.y,rad);g.addColorStop(0,'#ffffff');g.addColorStop(.3,c);g.addColorStop(1,'#142033');ctx.fillStyle=g;ctx.beginPath();ctx.arc(q.x,q.y,rad,0,TAU);ctx.fill();};
      if(layers.grid!==false){const gridScale=clamp(Number(s.options?.gridScale)||1,0.25,4);const step=Math.pow(10,Math.floor(Math.log10(span/8)))/gridScale,n=16;for(let i=-n;i<=n;i++){const t=i*step,c=i%5===0?'#33485e':'#263343';line([m.center[0]+t,lo[1],m.center[2]-n*step],[m.center[0]+t,lo[1],m.center[2]+n*step],c);line([m.center[0]-n*step,lo[1],m.center[2]+t],[m.center[0]+n*step,lo[1],m.center[2]+t],c);}}
      if(layers.bbox!==false)for(let x=0;x<2;x++)for(let y=0;y<2;y++)for(let z=0;z<2;z++)for(let axis=0;axis<3;axis++)if(![x,y,z][axis]){const a=[x,y,z],c=[x,y,z];c[axis]=1;line(a.map((v,i)=>v?hi[i]:lo[i]),c.map((v,i)=>v?hi[i]:lo[i]),'#42536a',1,[4,4]);}
      if(layers.axes!==false)[[[span*.5,0,0],'#f87171'],[[0,span*.5,0],'#34d399'],[[0,0,span*.5],'#60a5fa']].forEach(([d,c])=>line(lo,add(lo,d),c,2));
      if(layers.drops!==false){const step=Math.max(1,Math.floor(pts.length/20));for(let i=0;i<pts.length;i+=step)line(xyz(pts[i]),[pts[i].x,lo[1],pts[i].z],'#4c6b80',1,[3,4]);}
      if(layers.tube!==false)for(let i=1;i<pts.length;i++){if(!pts[i-1].confident||!pts[i].confident)continue;const c=color(pts[i],s),rgb=`rgb(${c.map((x)=>Math.round(x*255)).join(',')})`;ctx.globalAlpha=i>(s.cursor||0)?.38:1;line(xyz(pts[i-1]),xyz(pts[i]),rgb,Math.max(1.5,3*(s.options?.tubeRadius||1)));}ctx.globalAlpha=1;
      if(layers.points!==false){const step=Math.max(1,Math.ceil(pts.length/800));for(let i=0;i<pts.length;i+=step)if(pts[i].confident){const c=color(pts[i],s);orb(xyz(pts[i]),2.6*(s.options?.pointSize||1),`rgb(${c.map((x)=>Math.round(x*255)).join(',')})`);}}
      if(pts.length>=2){const radius=2.6*(s.options?.pointSize||1)*1.35;if(pts[0].confident)orb(xyz(pts[0]),radius,'#34d399');if(pts[pts.length-1].confident)orb(xyz(pts[pts.length-1]),radius,'#fbbf24');}
      if(layers.velocity!==false&&pts.length){const p=pts[clamp(Math.round(s.cursor||0),0,pts.length-1)];orb(xyz(p),8,'#f8e8a8');const v=[p.vx||0,p.vy||0,p.vz||0],mag=Math.hypot(...v);if(mag)line(xyz(p),add(xyz(p),mul(unit(v),Math.min(span*.32,mag*span*.15))),'#fbbf24',2.5);}
      const measure=s.measure||{};if(measure.a&&measure.b){const a=xyz(measure.a),b0=xyz(measure.b),x=[b0[0],a[1],a[2]],y=[b0[0],b0[1],a[2]];line(a,b0,'#22d3ee',2);line(a,x,'#f87171',1,[5,4]);line(x,y,'#34d399',1,[5,4]);line(y,b0,'#60a5fa',1,[5,4]);orb(a,5,'#22d3ee');orb(b0,5,'#fbbf24');}
    }
    return { backend: gl ? 'WebGL2' : 'Canvas2D', render(s){if(disposed)return;last=s;resize(s);m=metrics(s);if(gl)renderGL(s);else render2D(s);}, projectToScreen(p){return m?project(Array.isArray(p)?p:xyz(p),m):null;}, pickPoint, dispose(){disposed=true;if(gl&&programs)Object.values(programs).forEach((p)=>gl.deleteProgram(p));} };
  }
  const AXES=[['+X',[1,0,0],'X','#f87171',-Math.PI/2,0,'Right'],['-X',[-1,0,0],'−X','#f87171',Math.PI/2,0,'Left'],['+Y',[0,1,0],'Y','#34d399',0,-Math.PI/2+.001,'Top'],['-Y',[0,-1,0],'−Y','#34d399',0,Math.PI/2-.001,'Bottom'],['+Z',[0,0,1],'Z','#60a5fa',0,0,'Front'],['-Z',[0,0,-1],'−Z','#60a5fa',Math.PI,0,'Back']];
  function gizmoPositions(canvas,camera){const b=cameraBasis({camera}),w=canvas.clientWidth||116,h=canvas.clientHeight||116,r=Math.min(w,h)*.31;return AXES.map(([axisId,vec,label,color,yaw,pitch,presetName])=>({axisId,label,color,yaw,pitch,presetName,x:w/2+dot(vec,b.right)*r,y:h/2-dot(vec,b.up)*r,depth:dot(vec,b.forward)})).sort((a,b0)=>b0.depth-a.depth);}
  function drawGizmo(canvas,camera,hoverAxisId){if(!canvas)return;const ctx=canvas.getContext('2d');if(!ctx)return;const dpr=window.devicePixelRatio||1,w=canvas.clientWidth||116,h=canvas.clientHeight||116;if(canvas.width!==Math.round(w*dpr))canvas.width=Math.round(w*dpr);if(canvas.height!==Math.round(h*dpr))canvas.height=Math.round(h*dpr);ctx.setTransform(dpr,0,0,dpr,0,0);ctx.clearRect(0,0,w,h);const items=gizmoPositions(canvas,camera);ctx.fillStyle=hoverAxisId?'rgba(24,36,54,.86)':'rgba(24,36,54,.65)';ctx.beginPath();ctx.arc(w/2,h/2,Math.min(w,h)*.47,0,TAU);ctx.fill();for(const a of items){ctx.strokeStyle=a.color;ctx.globalAlpha=a.depth>0?.4:.8;ctx.lineWidth=2;ctx.beginPath();ctx.moveTo(w/2,h/2);ctx.lineTo(a.x,a.y);ctx.stroke();}ctx.globalAlpha=1;for(const a of items){const pos=a.axisId[0]==='+',rad=hoverAxisId===a.axisId?14:pos?11:8;ctx.fillStyle=pos?a.color:'#243248';ctx.strokeStyle=hoverAxisId===a.axisId?'#ffffff':a.color;ctx.lineWidth=hoverAxisId===a.axisId?2.5:1.5;ctx.beginPath();ctx.arc(a.x,a.y,rad,0,TAU);ctx.fill();ctx.stroke();if(pos){ctx.fillStyle='#0b1520';ctx.font='700 12px sans-serif';ctx.textAlign='center';ctx.textBaseline='middle';ctx.fillText(a.label,a.x,a.y+.5);}}}
  function hitTestGizmo(canvas,x,y,camera){const box=canvas.getBoundingClientRect(),px=x-box.left,py=y-box.top;const items=gizmoPositions(canvas,camera).reverse();for(const a of items)if(Math.hypot(a.x-px,a.y-py)<15)return {axisId:a.axisId,yaw:a.yaw,pitch:a.pitch,presetName:a.presetName};return null;}
  window.Viewer3DEngine={createRenderer,drawGizmo,hitTestGizmo};
})();
