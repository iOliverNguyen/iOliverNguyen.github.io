// The flat demos of "Folding space": the grid warp, the bend, paper snowflakes (fold and cut),
// wide vs deep regions, and the shadows of a high-dimensional layer.

// draw the paper (cells of [-R, R]²) after a map fn(x, y) -> [x', y']: overlapping layers come out darker
function drawSheet(P, fn, { R = 1.6, n = 16, dots = EARPHONES, fill = 'rgba(120,100,80,0.10)', grid = 'rgba(34,39,42,0.28)', axes = true } = {}) {
  const c = P.ctx, step = 2 * R / n, sub = 6;
  for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) {
    const x0 = -R + i * step, y0 = -R + j * step, pts = [];
    for (let k = 0; k <= sub; k++) pts.push(fn(x0 + step * k / sub, y0));
    for (let k = 0; k <= sub; k++) pts.push(fn(x0 + step, y0 + step * k / sub));
    for (let k = sub; k >= 0; k--) pts.push(fn(x0 + step * k / sub, y0 + step));
    for (let k = sub; k >= 0; k--) pts.push(fn(x0, y0 + step * k / sub));
    c.beginPath(); pts.forEach(([x, y], q) => (q ? c.lineTo(P.X(x), P.Y(y)) : c.moveTo(P.X(x), P.Y(y))));
    c.closePath(); c.fillStyle = fill; c.fill();
  }
  const line = (a, horiz, style, w) => {
    const pts = []; for (let k = 0; k <= 60; k++) { const t = -R + 2 * R * k / 60; pts.push(horiz ? fn(t, a) : fn(a, t)); }
    P.line(pts, style, w);
  };
  for (let k = 0; k <= n; k++) { const v = -R + k * step; line(v, true, grid, 0.7); line(v, false, grid, 0.7); }
  if (axes) { line(0, true, 'rgba(34,39,42,0.7)', 1.4); line(0, false, 'rgba(34,39,42,0.7)', 1.4); }
  for (const [x, y, l] of dots || []) { const [u, v] = fn(x, y); P.dot(u, v, 2.6, l ? '#cc2a41' : '#567c77'); }
}
const bm = M => `\\begin{bmatrix}${M.map(r => r.map(v => fmt(v, 2).replace('−', '-')).join(' & ')).join(' \\\\ ')}\\end{bmatrix}`;

// =============== 1. A matrix is what it does to the grid ===============
(() => {
  const cv = $('#warp-cv'); if (!cv) return;
  const P = plane(cv, 3);
  const st = { a: 1, b: 0, c: 0, d: 1, tx: 0, ty: 0, amt: 1 };
  const PRESETS = {
    nothing: [1, 0, 0, 1, 0, 0], rotate: [0.87, -0.5, 0.5, 0.87, 0, 0], stretch: [1.6, 0, 0, 0.6, 0, 0],
    shear: [1, 0.9, 0, 1, 0, 0], flip: [-1, 0, 0, 1, 0, 0], flatten: [1, 0.5, 0.5, 0.25, 0, 0], move: [1, 0, 0, 1, 0.8, 0.5],
  };
  const W = () => { const t = st.amt; return [[1 + (st.a - 1) * t, st.b * t], [st.c * t, 1 + (st.d - 1) * t]]; };
  const f = (x, y) => { const M = W(); return [M[0][0] * x + M[0][1] * y + st.tx * st.amt, M[1][0] * x + M[1][1] * y + st.ty * st.amt]; };
  const upMat = matUpdater('warp', () => {
    const M = W(), b = [st.tx * st.amt, st.ty * st.amt], pts = EARPHONES.slice(0, 5);
    return meq([mt('W', M, { rows: ['x′₁', 'x′₂'], cols: ['x₁', 'x₂'] }), '·', mt('x', [[1.2], [0.5]], { rows: ['x₁', 'x₂'] }), '+', mt('b', b, { rows: ['', ''] }), '=', mt('x′', f(1.2, 0.5), { rows: ['x′₁', 'x′₂'] })]) +
      `<p class="small">All points at once: each row of X is one point, so X′ = X·Wᵀ + b moves the whole paper in one matrix multiply.</p>` +
      meq([mt('X', pts.map(p => [p[0], p[1]]), { of: EARPHONES.length, cols: ['x₁', 'x₂'] }), '→', mt('X′', pts.map(p => f(p[0], p[1])), { of: EARPHONES.length, cols: ['x′₁', 'x′₂'] })]);
  });
  const upMath = mathUpdater('warp', () => {
    const M = W(), det = M[0][0] * M[1][1] - M[0][1] * M[1][0];
    tex($('#warp-tex'), `\\mathbf{x}' = ${bm(M)}\\mathbf{x} + ${bm([[st.tx * st.amt], [st.ty * st.amt]])}, \\qquad \\det W = ${fmt(det, 2).replace('−', '-')}`);
  });
  function draw() {
    if (!P.fit()) return;
    P.clear();
    // the original grid, faint, for reference
    for (let k = -3; k <= 3; k++) { P.line([[k, -3], [k, 3]], 'rgba(34,39,42,0.07)'); P.line([[-3, k], [3, k]], 'rgba(34,39,42,0.07)'); }
    drawSheet(P, f);
    const M = W(), o = [st.tx * st.amt, st.ty * st.amt];
    P.arrow(o[0], o[1], o[0] + M[0][0], o[1] + M[1][0], '#22272a');
    P.arrow(o[0], o[1], o[0] + M[0][1], o[1] + M[1][1], '#22272a');
    const c = P.ctx; c.font = `${12 * P.dpr}px JetBrains Mono, monospace`; c.fillStyle = '#22272a';
    c.fillText('î', P.X(o[0] + M[0][0]) + 6 * P.dpr, P.Y(o[1] + M[1][0]) - 6 * P.dpr);
    c.fillText('ĵ', P.X(o[0] + M[0][1]) + 6 * P.dpr, P.Y(o[1] + M[1][1]) - 6 * P.dpr);
    for (const [x, y] of [[o[0] + M[0][0], o[1] + M[1][0]], [o[0] + M[0][1], o[1] + M[1][1]], o]) P.dot(x, y, 6, '#fff');
    const det = M[0][0] * M[1][1] - M[0][1] * M[1][0];
    const note = Math.abs(det) < 0.06 ? '<b class="red">flattened onto a line</b>: two different points now land on the same spot, and nothing can ever pull them apart again'
      : det < 0 ? '<b>flipped over</b>: the paper now shows its back side (det < 0)'
        : Math.abs(det - 1) < 0.05 ? 'same area as before' : `every patch of paper is now <b>${fmt(Math.abs(det), 2)}×</b> its old area`;
    $('#warp-out').innerHTML = `W = [[${fmt(M[0][0])}, ${fmt(M[0][1])}], [${fmt(M[1][0])}, ${fmt(M[1][1])}]] · b = (${fmt(o[0])}, ${fmt(o[1])}) · det W = <b>${fmt(det)}</b><br>${note}`;
    upMat(); upMath();
  }
  draggable(P, () => {
    if (st.amt < 0.999) return [];
    const M = W(), o = [st.tx, st.ty];
    return [{ id: 'i', x: o[0] + M[0][0], y: o[1] + M[1][0] }, { id: 'j', x: o[0] + M[0][1], y: o[1] + M[1][1] }, { id: 'o', x: o[0], y: o[1] }];
  }, (id, [x, y]) => {
    x = clamp(x, -2.9, 2.9); y = clamp(y, -2.9, 2.9);
    if (id === 'o') { st.tx = x; st.ty = y; } else if (id === 'i') { st.a = x - st.tx; st.c = y - st.ty; } else { st.b = x - st.tx; st.d = y - st.ty; }
    $$('#warp-pre button').forEach(b => b.classList.remove('on'));
    draw();
  });
  $('#warp-pre').addEventListener('click', e => {
    const b = e.target.closest('button'); if (!b) return;
    const [a, bb, c, d, tx, ty] = PRESETS[b.dataset.p];
    $$('#warp-pre button').forEach(x => x.classList.toggle('on', x === b));
    const from = { ...st }, to = { a, b: bb, c, d, tx, ty }, t0 = performance.now();
    const step = now => {
      const t = REDUCED ? 1 : Math.min(1, (now - t0) / 500), e2 = t * t * (3 - 2 * t);
      for (const k in to) st[k] = from[k] + (to[k] - from[k]) * e2;
      draw(); if (t < 1) requestAnimationFrame(step);
    };
    requestAnimationFrame(step);
  });
  $('#warp-amt').oninput = e => { st.amt = +e.target.value; $('#warp-amt-o').textContent = st.amt.toFixed(2); draw(); };
  PYHOOKS.warp = {
    inject: () => ({ X: EARPHONES.map(p => [p[0], p[1]]), W: W(), b: [st.tx * st.amt, st.ty * st.amt] }),
    apply: ex => {
      const M = ex.W, b = ex.b || [0, 0];
      Object.assign(st, { a: M[0][0], b: M[0][1], c: M[1][0], d: M[1][1], tx: b[0], ty: b[1], amt: 1 });
      $('#warp-amt').value = 1; $('#warp-amt-o').textContent = '1.00'; draw();
      return 'the paper above now uses your W and b ↑';
    },
  };
  new ResizeObserver(draw).observe(cv);
})();

// =============== 2. The bend: activation functions ===============
(() => {
  const cvA = $('#bend-a'), cvB = $('#bend-b'); if (!cvA) return;
  const PA = plane(cvA, 3), PB = plane(cvB, 3);
  const st = { a: 1.1, b: -0.6, c: 0.5, d: 0.9, tx: 0.3, ty: -0.2, act: 'relu', amt: 1 };
  const F = { none: v => v, tanh: Math.tanh, relu: v => Math.max(0, v), abs: Math.abs };
  const lin = (x, y) => [st.a * x + st.b * y + st.tx, st.c * x + st.d * y + st.ty];
  const bend = (u, v) => { const f = F[st.act], t = st.amt; return [u + (f(u) - u) * t, v + (f(v) - v) * t]; };
  const NOTES = {
    none: 'No bend: the right picture is the left one. However many of these layers you stack, you only ever get one tilted, stretched sheet.',
    tanh: '<b>tanh</b> squeezes each coordinate into (−1, 1): the paper is pulled into a square, middle kept, far parts crushed against the edges. Straight lines are now curves.',
    relu: '<b>ReLU</b> replaces negative coordinates with 0: everything left of the vertical axis is <b>pressed flat</b> onto it, everything below the horizontal axis onto that one. The axes on the left picture are where the paper creases.',
    abs: '<b>|z|</b> (two ReLUs: relu(z) + relu(−z)) <b>folds</b> the paper along each axis, so the negative half lands exactly on top of the positive half. Darker paper = more layers stacked. Hold this thought: it comes back with the snowflakes.',
  };
  const upMat = matUpdater('bend', () => {
    const pts = EARPHONES.slice(0, 5), Z = pts.map(p => lin(p[0], p[1])), H = Z.map(z => bend(...z));
    return meq([mt('X', pts.map(p => [p[0], p[1]]), { of: EARPHONES.length, cols: ['x₁', 'x₂'] }), '→ W·x + b →', mt('Z', Z, { of: EARPHONES.length, cols: ['z₁', 'z₂'] }), `→ ${st.act === 'none' ? 'nothing' : st.act} →`, mt('H', H, { of: EARPHONES.length, cols: ['h₁', 'h₂'] })]);
  });
  function draw() {
    if (!PA.fit() || !PB.fit()) return;
    PA.clear(); PB.clear();
    for (const P of [PA, PB]) for (let k = -3; k <= 3; k++) { P.line([[k, -3], [k, 3]], 'rgba(34,39,42,0.07)'); P.line([[-3, k], [3, k]], 'rgba(34,39,42,0.07)'); }
    drawSheet(PA, lin, { axes: false });
    // the crease lines: where a coordinate crosses 0
    const crease = st.act === 'relu' || st.act === 'abs';
    PA.line([[0, -3], [0, 3]], crease ? '#cc2a41' : 'rgba(34,39,42,0.5)', crease ? 1.8 : 1, crease ? [6, 4] : []);
    PA.line([[-3, 0], [3, 0]], crease ? '#cc2a41' : 'rgba(34,39,42,0.5)', crease ? 1.8 : 1, crease ? [6, 4] : []);
    drawSheet(PB, (x, y) => bend(...lin(x, y)), { axes: false });
    if (st.act === 'tanh') PB.line([[-1, -1], [1, -1], [1, 1], [-1, 1], [-1, -1]], 'rgba(34,39,42,0.45)', 1, [4, 4]);
    $('#bend-note').innerHTML = NOTES[st.act];
    upMat();
  }
  draggable(PA, () => [{ id: 'i', x: st.tx + st.a, y: st.ty + st.c }, { id: 'j', x: st.tx + st.b, y: st.ty + st.d }, { id: 'o', x: st.tx, y: st.ty }],
    (id, [x, y]) => {
      x = clamp(x, -2.9, 2.9); y = clamp(y, -2.9, 2.9);
      if (id === 'o') { st.tx = x; st.ty = y; } else if (id === 'i') { st.a = x - st.tx; st.c = y - st.ty; } else { st.b = x - st.tx; st.d = y - st.ty; }
      draw(); drawHandles();
    });
  const drawHandles = () => {
    PA.arrow(st.tx, st.ty, st.tx + st.a, st.ty + st.c, '#22272a', 1.8); PA.arrow(st.tx, st.ty, st.tx + st.b, st.ty + st.d, '#22272a', 1.8);
    for (const [x, y] of [[st.tx + st.a, st.ty + st.c], [st.tx + st.b, st.ty + st.d], [st.tx, st.ty]]) PA.dot(x, y, 5.5, '#fff');
  };
  $('#bend-act').addEventListener('click', e => {
    const b = e.target.closest('button'); if (!b) return;
    $$('#bend-act button').forEach(x => x.classList.toggle('on', x === b));
    st.act = b.dataset.v; animate();
  });
  $('#bend-amt').oninput = e => { st.amt = +e.target.value; $('#bend-amt-o').textContent = st.amt.toFixed(2); draw(); drawHandles(); };
  function animate() { // replay the bend from 0 so you see it happen
    const t0 = performance.now();
    const step = now => {
      const t = REDUCED ? 1 : Math.min(1, (now - t0) / 900); st.amt = t * t * (3 - 2 * t);
      $('#bend-amt').value = st.amt; $('#bend-amt-o').textContent = st.amt.toFixed(2);
      draw(); drawHandles(); if (t < 1) requestAnimationFrame(step);
    };
    requestAnimationFrame(step);
  }
  const ro = new ResizeObserver(() => { draw(); drawHandles(); }); ro.observe(cvA); ro.observe(cvB);
})();

// =============== 3. Paper snowflakes: fold and cut ===============
const SNOW = (() => {
  const cvF = $('#snow-fold'), cvU = $('#snow-open'); if (!cvF) return null;
  const PF = plane(cvF, 1.15), PU = plane(cvU, 1.15);
  // a fold: unit normal n (towards the side that stays) and offset c; points with n·x < c are reflected over
  // a cut: unit normal w and offset c; the piece with w·x > c is kept (red)
  const st = { folds: [], cut: { p: [-0.2, 0.75], q: [0.75, -0.2] }, mode: 'cut', target: 'star', anim: null };
  const lineOf = (p, q) => { const dx = q[0] - p[0], dy = q[1] - p[1], L = Math.hypot(dx, dy) || 1, n = [-dy / L, dx / L]; return { n, c: n[0] * p[0] + n[1] * p[1] }; };
  const cutLine = () => lineOf(st.cut.p, st.cut.q);
  // fold the whole sheet; d[k] = signed distance to fold k's line at the moment it is applied
  function foldPoint(x, y, d, upto = st.folds.length, partial = null) {
    for (let k = 0; k < upto; k++) {
      const { n, c } = st.folds[k], s = n[0] * x + n[1] * y - c;
      if (d) d[k] = s;
      if (s < 0) { x -= 2 * s * n[0]; y -= 2 * s * n[1]; }
    }
    if (partial) { // the fold being animated: the flap swings over, seen from above
      const { n, c } = partial.f, s = n[0] * x + n[1] * y - c;
      if (s < 0) { const k = 1 - Math.cos(Math.PI * partial.t); x -= k * s * n[0]; y -= k * s * n[1]; }
    }
    return [x, y];
  }
  // ---- targets: a goal outline (a polygon) and a solution (folds, then the cut) ----
  const ang = a => [Math.cos(a), Math.sin(a)];
  const inPoly = (poly, x, y) => {
    let inside = false;
    for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
      const [xi, yi] = poly[i], [xj, yj] = poly[j];
      if ((yi > y) !== (yj > y) && x < (xj - xi) * (y - yi) / (yj - yi) + xi) inside = !inside;
    }
    return inside;
  };
  // the star: tips at r = 0.88 every 45°, valleys at r = 0.36 halfway between
  const STAR = Array.from({ length: 16 }, (_, k) => { const r = k % 2 ? 0.36 : 0.88, t = k * Math.PI / 8; return [r * Math.cos(t), r * Math.sin(t)]; });
  const TARGETS = {
    diamond: { poly: [[0.7, 0], [0, 0.7], [-0.7, 0], [0, -0.7]], folds: [[[0, 1], [0, -1]], [[-1, 0], [1, 0]]], cut: [[0.7, 0], [0, 0.7]] },
    square: { poly: [[0.55, 0.55], [-0.55, 0.55], [-0.55, -0.55], [0.55, -0.55]], folds: [[[0, 1], [0, -1]], [[-1, 0], [1, 0]], [[0, 0], [1, 1]]], cut: [[0.55, -0.2], [0.55, 1]] },
    star: { poly: STAR, folds: [[[0, 1], [0, -1]], [[-1, 0], [1, 0]], [[0, 0], [1, 1]], [[0, 0], ang(Math.PI / 8)]], cut: [[0.88, 0], STAR[1]] },
    free: null,
  };
  // marching squares over a (G+1)² grid of values v (row-major, y down from +1): segments where v crosses 0, in world units
  function zeroSegs(v, G, x0, y1, span) {
    const out = [], h = span / G, P = (i, j) => [x0 + i * h, y1 - j * h];
    for (let j = 0; j < G; j++) for (let i = 0; i < G; i++) {
      const A = v[j * (G + 1) + i], B = v[j * (G + 1) + i + 1], C = v[(j + 1) * (G + 1) + i + 1], D = v[(j + 1) * (G + 1) + i], pts = [];
      if ((A > 0) !== (B > 0)) pts.push(P(i + A / (A - B), j));
      if ((B > 0) !== (C > 0)) pts.push(P(i + 1, j + B / (B - C)));
      if ((D > 0) !== (C > 0)) pts.push(P(i + D / (D - C), j + 1));
      if ((A > 0) !== (D > 0)) pts.push(P(i, j + A / (A - D)));
      if (pts.length >= 2) out.push([pts[0], pts[1]]);
      if (pts.length === 4) out.push([pts[2], pts[3]]);
    }
    return out;
  }
  const strokeSegs = (P, segs, style, w) => {
    const c = P.ctx; c.beginPath();
    for (const [[x0, y0], [x1, y1]] of segs) { c.moveTo(P.X(x0), P.Y(y0)); c.lineTo(P.X(x1), P.Y(y1)); }
    c.strokeStyle = style; c.lineWidth = w * P.dpr; c.lineCap = 'round'; c.stroke();
  };
  // ---- rendering: every pixel at the screen's real resolution, lines as vector strokes ----
  let score = null, creaseCache = null;
  // quick: while dragging, fill at half resolution (the lines stay sharp); full resolution once the drag pauses
  function drawUnfolded(quick) {
    const S = quick ? Math.round(PU.S / 2) : Math.min(PU.S, 1100), img = new ImageData(S, S), cl = cutLine(), T = TARGETS[st.target];
    const ext = PU.ext, px = 2 * ext / S; let inter = 0, uni = 0;
    for (let j = 0; j < S; j++) {
      const y = ext - (j + 0.5) * px;
      for (let i = 0; i < S; i++) {
        const x = -ext + (i + 0.5) * px, k4 = 4 * (j * S + i);
        let r = 242, g = 240, b = 238;
        if (x >= -1 && x <= 1 && y >= -1 && y <= 1) {
          const [u, v] = foldPoint(x, y), keep = cl.n[0] * u + cl.n[1] * v - cl.c > 0;
          if (keep) { r = 233; g = 170; b = 177; } else { r = 250; g = 248; b = 244; }
          if (T && (i & 1) === 0 && (j & 1) === 0) { const tin = inPoly(T.poly, x, y); if (tin && keep) inter++; if (tin || keep) uni++; }
        }
        img.data[k4] = r; img.data[k4 + 1] = g; img.data[k4 + 2] = b; img.data[k4 + 3] = 255;
      }
    }
    if (!st.anim && !quick) score = T ? inter / Math.max(1, uni) : null;
    if (S === PU.S) PU.ctx.putImageData(img, 0, 0);
    else { const off = document.createElement('canvas'); off.width = off.height = S; off.getContext('2d').putImageData(img, 0, 0); PU.ctx.imageSmoothingEnabled = true; PU.ctx.drawImage(off, 0, 0, PU.S, PU.S); }
    // creases and the cut, traced on a fine grid over the paper and stroked as smooth lines
    // (the creases only change with the folds, so they are traced once and cached; the cut is traced every time)
    const G = 320, K = st.folds.length, cutF = new Float32Array((G + 1) * (G + 1)), d = new Float64Array(16), fkey = JSON.stringify(st.folds);
    const fresh = !creaseCache || creaseCache.key !== fkey, fields = fresh ? Array.from({ length: K }, () => new Float32Array((G + 1) * (G + 1))) : null;
    for (let j = 0; j <= G; j++) for (let i = 0; i <= G; i++) {
      const [u, v] = foldPoint(-1 + 2 * i / G, 1 - 2 * j / G, d), q = j * (G + 1) + i;
      if (fresh) for (let k = 0; k < K; k++) fields[k][q] = d[k];
      cutF[q] = cl.n[0] * u + cl.n[1] * v - cl.c;
    }
    if (fresh) creaseCache = { key: fkey, segs: fields.map(f => zeroSegs(f, G, -1, 1, 2)) };
    for (const segs of creaseCache.segs) strokeSegs(PU, segs, 'rgba(34,39,42,0.32)', 1);
    strokeSegs(PU, zeroSegs(cutF, G, -1, 1, 2), '#22272a', 1.7);
    if (T) PU.line([...T.poly, T.poly[0]], 'rgba(86,124,119,0.95)', 1.6, [5, 4]); // goal outline, dashed
    PU.line([[-1, -1], [1, -1], [1, 1], [-1, 1], [-1, -1]], 'rgba(34,39,42,0.5)', 1);
  }
  // the folded stack: splat many points of the paper through the folds and count layers per pixel.
  // Counting is the slow part, so it is cached until the folds or the view change; dragging the cut only recolours.
  let stack = null;
  function stackCounts() {
    const S = st.anim ? Math.min(PF.S, 260) : Math.min(PF.S, 640);
    const key = JSON.stringify([st.folds, st.anim, PF.cx, PF.cy, PF.ext, S]);
    if (stack && stack.key === key) return stack;
    const span = 2 * PF.ext, x0 = PF.cx - PF.ext, y1 = PF.cy + PF.ext;
    // enough samples for ~3 per pixel per layer of paper
    const N = Math.min(st.anim ? 500 : 1800, Math.ceil(2 / (span / S) * 1.8)), h = 2 / N, cnt = new Uint16Array(S * S);
    let maxc = 1;
    for (let j = 0; j < N; j++) for (let i = 0; i < N; i++) {
      const [u, v] = foldPoint(-1 + (i + 0.5) * h, -1 + (j + 0.5) * h, null, st.folds.length, st.anim);
      const bi = Math.floor((u - x0) / span * S), bj = Math.floor((y1 - v) / span * S);
      if (bi >= 0 && bj >= 0 && bi < S && bj < S) { const q = bj * S + bi; cnt[q]++; if (cnt[q] > maxc) maxc = cnt[q]; }
    }
    const per = (N / 2) * (N / 2) * (span / S) * (span / S); // samples per pixel for one layer
    // smooth (3x3) so the sampling grid doesn't show as a moire pattern
    const sm = new Float32Array(S * S);
    for (let j = 0; j < S; j++) for (let i = 0; i < S; i++) {
      if (!cnt[j * S + i]) continue;
      let a = 0, n = 0;
      for (let dj = -1; dj <= 1; dj++) for (let di = -1; di <= 1; di++) {
        const jj = j + dj, ii = i + di; if (jj < 0 || ii < 0 || jj >= S || ii >= S) continue;
        a += cnt[jj * S + ii]; n++;
      }
      sm[j * S + i] = a / n / per;
    }
    return (stack = { key, S, sm, span, x0, y1, layersMax: Math.min(2 ** st.folds.length, Math.round(maxc / per)) });
  }
  function draw(quick = false) {
    if (!PF.fit() || !PU.fit()) return;
    drawUnfolded(quick);
    const { S, sm, span, x0, y1, layersMax } = stackCounts();
    const img = new ImageData(S, S), cl = cutLine();
    for (let q = 0; q < S * S; q++) {
      const layers = sm[q], k4 = 4 * q;
      let r = 242, g = 240, b = 238;
      if (layers > 0.3) {
        const x = x0 + ((q % S) + 0.5) * span / S, y = y1 - (Math.floor(q / S) + 0.5) * span / S;
        const t = Math.min(1, Math.log2(Math.max(1, layers)) / 5), keep = cl.n[0] * x + cl.n[1] * y - cl.c > 0;
        if (keep) { r = 233 - 70 * t; g = 170 - 80 * t; b = 177 - 80 * t; } else { r = 250 - 90 * t; g = 248 - 95 * t; b = 244 - 100 * t; }
      }
      img.data[k4] = r; img.data[k4 + 1] = g; img.data[k4 + 2] = b; img.data[k4 + 3] = 255;
    }
    if (S === PF.S) PF.ctx.putImageData(img, 0, 0);
    else { const off2 = document.createElement('canvas'); off2.width = off2.height = S; off2.getContext('2d').putImageData(img, 0, 0); PF.ctx.imageSmoothingEnabled = true; PF.ctx.drawImage(off2, 0, 0, PF.S, PF.S); }
    // the cut line and its handles (or the fold being drawn)
    const ext = (p, q, k = 12) => { const dx = q[0] - p[0], dy = q[1] - p[1]; return [[p[0] - dx * k, p[1] - dy * k], [q[0] + dx * k, q[1] + dy * k]]; };
    if (draft) { PF.line(ext(draft.p, draft.q), '#22272a', 1.6, [7, 5]); }
    else if (!st.anim) {
      PF.line(ext(st.cut.p, st.cut.q), '#22272a', 1.8);
      PF.dot(st.cut.p[0], st.cut.p[1], 6, '#fff'); PF.dot(st.cut.q[0], st.cut.q[1], 6, '#fff');
      const c = PF.ctx; c.font = `${14 * PF.dpr}px sans-serif`; c.fillText('✂', PF.X(st.cut.q[0]) + 8 * PF.dpr, PF.Y(st.cut.q[1]) + 5 * PF.dpr);
    }
    // readouts
    $('#snow-info').innerHTML = `${st.folds.length} fold${st.folds.length === 1 ? '' : 's'} · up to <b>${layersMax}</b> layer${layersMax === 1 ? '' : 's'} under one cut` +
      (score != null ? ` · match with the goal: <b class="${score > 0.9 ? 'red' : ''}">${(score * 100).toFixed(0)}%</b>${score > 0.9 ? ' ✨' : ''}` : '');
    $('#snow-mode').textContent = st.mode === 'fold' ? 'drag a line across the folded paper to fold it' : 'drag the ✂ cut line (its two white handles)';
    $('#snow-fold-btn').classList.toggle('on', st.mode === 'fold');
    upMat(); upMath();
    if (!st.anim) saveHash();
  }
  function fitFold() {
    let lo = [Infinity, Infinity], hi = [-Infinity, -Infinity];
    for (let j = 0; j <= 40; j++) for (let i = 0; i <= 40; i++) {
      const p = foldPoint(-1 + i / 20, -1 + j / 20);
      for (const c of [0, 1]) { lo[c] = Math.min(lo[c], p[c]); hi[c] = Math.max(hi[c], p[c]); }
    }
    PF.cx = (lo[0] + hi[0]) / 2; PF.cy = (lo[1] + hi[1]) / 2;
    PF.ext = Math.max(0.3, (hi[0] - lo[0]) / 2, (hi[1] - lo[1]) / 2) * 1.18;
    // keep the scissors' handles on screen
    for (const k of ['p', 'q']) st.cut[k] = [clamp(st.cut[k][0], PF.cx - PF.ext * 0.9, PF.cx + PF.ext * 0.9), clamp(st.cut[k][1], PF.cy - PF.ext * 0.9, PF.cy + PF.ext * 0.9)];
  }
  // ---- interaction ----
  let draft = null, frameReq = 0, restTimer = 0;
  function dragDraw() {
    if (!frameReq) frameReq = requestAnimationFrame(() => { frameReq = 0; draw(true); });
    clearTimeout(restTimer); restTimer = setTimeout(() => draw(false), 160);
  }
  draggable(PF, () => (st.mode === 'cut' ? [{ id: 'p', x: st.cut.p[0], y: st.cut.p[1] }, { id: 'q', x: st.cut.q[0], y: st.cut.q[1] }] : []),
    (id, w) => { st.cut[id] = [clamp(w[0], PF.cx - PF.ext * 0.97, PF.cx + PF.ext * 0.97), clamp(w[1], PF.cy - PF.ext * 0.97, PF.cy + PF.ext * 0.97)]; dragDraw(); },
    () => (st.mode === 'fold' ? 'crosshair' : null));
  cvF.addEventListener('pointerdown', e => { if (st.mode !== 'fold' || st.anim) return; const w = PF.toWorld(e); draft = { p: w, q: w }; cvF.setPointerCapture(e.pointerId); });
  cvF.addEventListener('pointermove', e => { if (draft) { draft.q = PF.toWorld(e); dragDraw(); } });
  cvF.addEventListener('pointerup', () => {
    if (!draft) return;
    const { p, q } = draft; draft = null;
    if (Math.hypot(q[0] - p[0], q[1] - p[1]) < 0.08) { draw(); return; }
    addFold(lineOf(p, q), true);
    st.mode = 'cut';
  });
  // fold the smaller flap over the bigger one, animated like real paper
  function addFold(f, smaller) {
    if (smaller) {
      let neg = 0, tot = 0;
      for (let j = 0; j < 60; j++) for (let i = 0; i < 60; i++) {
        const [u, v] = foldPoint(-1 + (i + 0.5) / 30, -1 + (j + 0.5) / 30); tot++;
        if (f.n[0] * u + f.n[1] * v - f.c < 0) neg++;
      }
      if (neg > tot / 2) f = { n: [-f.n[0], -f.n[1]], c: -f.c };
    }
    const t0 = performance.now();
    const step = now => {
      const t = REDUCED ? 1 : Math.min(1, (now - t0) / 650);
      st.anim = t < 1 ? { f, t: t * t * (3 - 2 * t) } : null;
      if (!st.anim) { st.folds.push(f); fitFold(); }
      draw(); if (t < 1) requestAnimationFrame(step);
    };
    requestAnimationFrame(step);
  }
  function loadTarget(name, solve) {
    st.target = name;
    $$('#snow-target button').forEach(b => b.classList.toggle('on', b.dataset.t === name));
    if (solve && TARGETS[name]) {
      const T = TARGETS[name];
      st.folds = T.folds.map(([p, q]) => lineOf(p, q)); st.cut = { p: T.cut[0].slice(), q: T.cut[1].slice() };
      // make each fold keep the side that holds the cut's kept piece (the first quadrant / first wedge)
      st.folds = st.folds.map(f => (f.n[0] * 0.7 + f.n[1] * 0.2 - f.c < 0 ? { n: [-f.n[0], -f.n[1]], c: -f.c } : f));
      const cl = cutLine(); if (cl.n[0] * 0.1 + cl.n[1] * 0.02 - cl.c < 0) st.cut = { p: st.cut.q, q: st.cut.p };
    }
    fitFold(); draw();
  }
  $('#snow-target').addEventListener('click', e => { const b = e.target.closest('button'); if (b) loadTarget(b.dataset.t, false); });
  $('#snow-solve').onclick = () => { if (!TARGETS[st.target]) loadTarget('star', true); else loadTarget(st.target, true); };
  $('#snow-fold-btn').onclick = () => { st.mode = st.mode === 'fold' ? 'cut' : 'fold'; draw(); };
  $('#snow-undo').onclick = () => { st.folds.pop(); fitFold(); draw(); };
  $('#snow-reset').onclick = () => { st.folds = []; st.cut = { p: [-0.2, 0.75], q: [0.75, -0.2] }; fitFold(); draw(); };
  $('#snow-print').onclick = () => printPattern();
  // ---- share: #snow=target;n1,n2,c;...|w1,w2,c ----
  const r3 = v => +v.toFixed(3);
  function saveHash() {
    if (!location.hash.startsWith('#snow=') && !st.dirty) return;
    history.replaceState(null, '', `#snow=${st.target};${st.folds.map(f => [f.n[0], f.n[1], f.c].map(r3).join(',')).join(';')}|${[...st.cut.p, ...st.cut.q].map(r3).join(',')}`);
  }
  function readHash() {
    const m = location.hash.match(/^#snow=(\w+);([^|]*)\|([-\d.,]+)$/);
    if (!m) return false;
    st.target = TARGETS.hasOwnProperty(m[1]) ? m[1] : 'free';
    st.folds = m[2] ? m[2].split(';').map(s => { const [a, b, c] = s.split(',').map(Number); return { n: [a, b], c }; }) : [];
    const v = m[3].split(',').map(Number); st.cut = { p: [v[0], v[1]], q: [v[2], v[3]] };
    return true;
  }
  ['#snow-fold', '#snow-target', '#snow-solve', '#snow-fold-btn', '#snow-undo', '#snow-reset'].forEach(s => $(s).addEventListener('pointerdown', () => { st.dirty = true; }));
  // ---- drawers ----
  const upMat = matUpdater('snow', () => {
    const cl = cutLine();
    const rows = st.folds.map(f => [f.n[0], f.n[1], f.c]);
    return (rows.length ? meq([mt('folds', rows, { rows: rows.map((_, k) => `fold ${k + 1}`), cols: ['n₁', 'n₂', 'c'] })]) : '<p class="small">No folds yet.</p>') +
      meq([mt('cut', [[cl.n[0], cl.n[1], cl.c]], { rows: ['✂'], cols: ['w₁', 'w₂', 'c'] })]) +
      `<p class="small">Each fold is one ReLU neuron, relu(c − n·x), plus a skip connection that adds the input back. The cut is the output neuron: keep the paper where w·x − c > 0. ${st.folds.length} folds = a ${st.folds.length}-layer network with ${st.folds.length} ReLU neuron${st.folds.length === 1 ? '' : 's'}.</p>`;
  });
  const upMath = mathUpdater('snow', () => {
    const cl = cutLine(), f = st.folds[0];
    tex($('#snow-tex'), '\\begin{gathered}' + (f ? `\\text{fold 1:}\\quad \\mathbf{x} \\leftarrow \\mathbf{x} + 2\\,\\operatorname{relu}\\!\\left(${fmt(f.c, 2).replace('−', '-')} - \\begin{bmatrix}${fmt(f.n[0]).replace('−', '-')} & ${fmt(f.n[1]).replace('−', '-')}\\end{bmatrix}\\mathbf{x}\\right)\\begin{bmatrix}${fmt(f.n[0]).replace('−', '-')}\\\\${fmt(f.n[1]).replace('−', '-')}\\end{bmatrix}\\\\[6pt]` : '') +
      `\\text{cut:}\\quad \\text{keep where } ${fmt(cl.n[0]).replace('−', '-')}\\,x_1 + ${fmt(cl.n[1]).replace('−', '-')}\\,x_2 - ${fmt(cl.c).replace('−', '-')} > 0\\end{gathered}`);
  });
  PYHOOKS.snow = {
    inject: () => ({ folds: st.folds.map(f => [f.n[0], f.n[1], f.c]), cut: [...cutLine().n, cutLine().c] }),
    apply: ex => {
      if (ex.folds) st.folds = ex.folds.map(([a, b, c]) => { const L = Math.hypot(a, b) || 1; return { n: [a / L, b / L], c: c / L }; });
      if (ex.cut) { const [a, b, c] = ex.cut, L = Math.hypot(a, b) || 1, n = [a / L, b / L], c2 = c / L, p0 = [n[0] * c2, n[1] * c2]; st.cut = { p: [p0[0] + n[1] * 0.5, p0[1] - n[0] * 0.5], q: [p0[0] - n[1] * 0.5, p0[1] + n[0] * 0.5] }; }
      draw(); return 'the paper above now uses your folds ↑';
    },
  };
  // ---- the printable crease pattern ----
  function printPattern() {
    const S = 400, d = new Float64Array(8), segs = st.folds.map(() => []), cut = [], cl = cutLine();
    const F = new Float64Array((S + 1) * (S + 1) * (st.folds.length + 1));
    const K = st.folds.length + 1;
    for (let j = 0; j <= S; j++) for (let i = 0; i <= S; i++) {
      const x = -1 + 2 * i / S, y = 1 - 2 * j / S, [u, v] = foldPoint(x, y, d), q = (j * (S + 1) + i) * K;
      for (let k = 0; k < st.folds.length; k++) F[q + k] = d[k];
      F[q + K - 1] = cl.n[0] * u + cl.n[1] * v - cl.c;
    }
    // marching squares per field
    for (let k = 0; k < K; k++) {
      const out = k === K - 1 ? cut : segs[k], g = (i, j) => F[(j * (S + 1) + i) * K + k];
      for (let j = 0; j < S; j++) for (let i = 0; i < S; i++) {
        const a = g(i, j), b = g(i + 1, j), c = g(i + 1, j + 1), e = g(i, j + 1), pts = [];
        if ((a > 0) !== (b > 0)) pts.push([i + a / (a - b), j]);
        if ((b > 0) !== (c > 0)) pts.push([i + 1, j + b / (b - c)]);
        if ((e > 0) !== (c > 0)) pts.push([i + e / (e - c), j + 1]);
        if ((a > 0) !== (e > 0)) pts.push([i, j + a / (a - e)]);
        if (pts.length >= 2) out.push(pts.slice(0, 2));
      }
    }
    const mm = 170, sc = mm / S, path = ss => ss.map(([[x0, y0], [x1, y1]]) => `M${(x0 * sc).toFixed(2)} ${(y0 * sc).toFixed(2)}L${(x1 * sc).toFixed(2)} ${(y1 * sc).toFixed(2)}`).join('');
    const DASH = ['', '4 2', '1.5 1.5', '6 2 1.5 2', '3 3', '8 2'];
    const labels = segs.map((ss, k) => ss.filter((_, i) => i % 90 === 45).map(([[x, y]]) => `<text x="${(x * sc + 1.5).toFixed(1)}" y="${(y * sc - 1.5).toFixed(1)}" font-size="3.4" fill="#555">${k + 1}</text>`).join('')).join('');
    const svg = `<svg xmlns="http://www.w3.org/2000/svg" width="${mm}mm" height="${mm}mm" viewBox="0 0 ${mm} ${mm}">
      <rect x="0" y="0" width="${mm}" height="${mm}" fill="none" stroke="#000" stroke-width="0.4"/>
      ${segs.map((ss, k) => `<path d="${path(ss)}" fill="none" stroke="#777" stroke-width="0.35" stroke-dasharray="${DASH[k % DASH.length]}"/>`).join('')}
      <path d="${path(cut)}" fill="none" stroke="#cc2a41" stroke-width="0.6"/>${labels}</svg>`;
    const steps = st.folds.map((_, k) => `<li>Fold along the lines marked <b>${k + 1}</b>${k ? ' (fold the whole folded stack: the marks on the top layer show where, the rest line up underneath)' : ''}.</li>`).join('');
    const w = window.open('', '_blank');
    if (!w) { alert('Allow pop-ups to print the pattern.'); return; }
    w.document.write(`<!doctype html><meta charset="utf-8"><title>Fold and cut</title>
      <style>body{font:14px/1.5 Georgia,serif;margin:18mm;color:#222}h1{font-size:20px;margin:0 0 4mm}ol{margin:0 0 6mm;padding-left:6mm}@media print{button{display:none}}</style>
      <h1>Fold and cut ✂ (from "Folding space")</h1>
      <ol>${steps}<li>Cut <b>once, straight</b>, along the red line on the top layer. Every red line on every layer is now stacked under your scissors.</li><li>Unfold. Keep the piece on the coloured side of the cut in the article.</li></ol>
      ${svg}<p><button onclick="print()">print</button></p>`);
    w.document.close();
  }
  // ---- start ----
  if (!readHash()) loadTarget('star', true); else { fitFold(); $$('#snow-target button').forEach(b => b.classList.toggle('on', b.dataset.t === st.target)); }
  const ro = new ResizeObserver(() => draw()); ro.observe(cvF); ro.observe(cvU);
  if (location.hash.startsWith('#snow=')) setTimeout(() => $('#snow-fig').scrollIntoView(), 300);
  return { st, draw };
})();

// =============== 4. Counting the pieces: wide vs deep ===============
(() => {
  const cvW = $('#reg-wide'), cvD = $('#reg-deep'); if (!cvW) return;
  const st = { budget: 12, depth: 3, mode: 'random', seed: 3 };
  // a ReLU net as plain arrays: layers [{W (rows), b}] (hidden only)
  function randomNet(widths, seed) {
    const r = rng(seed), L = []; let nin = 2;
    for (const n of widths) {
      L.push({ W: Array.from({ length: n }, () => Array.from({ length: nin }, () => gauss(r) * Math.sqrt(2 / nin))), b: Array.from({ length: n }, () => (r() * 2 - 1) * 0.8) });
      nin = n;
    }
    return L;
  }
  // hand-built: every layer folds x and y in half (tent map t -> 1 - 2|t|), 4 ReLUs per layer
  function tentNet(layers) {
    const L = [];
    for (let k = 0; k < layers; k++) {
      // inputs: k = 0 → (x, y) scaled to [-1, 1]; later → previous [relu(x), relu(-x), relu(y), relu(-y)] whose tent is 1 - 2(u + v)
      if (k === 0) L.push({ W: [[0.5, 0], [-0.5, 0], [0, 0.5], [0, -0.5]], b: [0, 0, 0, 0] });
      else L.push({ W: [[-2, -2, 0, 0], [2, 2, 0, 0], [0, 0, -2, -2], [0, 0, 2, 2]], b: [1, -1, 1, -1] });
    }
    return L;
  }
  // one pixel per screen pixel (retina too); a piece = the set of points with the same on/off pattern of neurons
  function render(cv, net) {
    const S = cv.clientWidth; if (!S) return 0;
    const dpr = Math.min(2, window.devicePixelRatio || 1), R = Math.min(1000, Math.round(S * dpr));
    if (cv.width !== R) { cv.width = cv.height = R; }
    // flatten the weights into typed arrays once, and reuse two scratch buffers per pixel
    const layers = net.map(({ W, b }) => ({ n: W.length, nin: W[0].length, W: Float64Array.from(W.flat()), b: Float64Array.from(b) }));
    const maxW = Math.max(2, ...layers.map(l => l.n));
    let A = new Float64Array(maxW), B = new Float64Array(maxW);
    const ids = new Map(), id = new Int32Array(R * R);
    for (let j = 0; j < R; j++) for (let i = 0; i < R; i++) {
      // nudged off the exact grid: a pixel centre sitting exactly on a crease (z = 0) would count as an extra piece
      A[0] = -2 + 4 * (i + 0.5) / R + 1.3e-4; A[1] = 2 - 4 * (j + 0.5) / R - 0.7e-4;
      let code = 0, mult = 1; // the on/off pattern as a number (up to 16 neurons per layer)
      for (const { n, nin, W, b } of layers) {
        let bits = 0;
        for (let o = 0; o < n; o++) {
          let z = b[o];
          for (let q = 0; q < nin; q++) z += W[o * nin + q] * A[q];
          if (z > 0) { bits |= 1 << o; B[o] = z; } else B[o] = 0;
        }
        code += bits * mult; mult *= 2 ** n;
        const t = A; A = B; B = t;
      }
      let k = ids.get(code);
      if (k === undefined) { k = ids.size; ids.set(code, k); }
      id[j * R + i] = k;
    }
    const img = new ImageData(R, R), base = [251, 250, 248];
    for (let q = 0; q < R * R; q++) {
      const k = id[q], h = Math.imul(k + 1, 2654435761) >>> 0, red = h & 1, t = 0.08 + ((h >>> 8) % 100) / 100 * 0.32;
      const c = red ? [204, 42, 65] : [86, 124, 119], x = q % R;
      // a crease pixel: a neighbour belongs to another piece (both sides, so lines are ~1 CSS px on retina)
      const edge = (x < R - 1 && id[q + 1] !== k) || (x > 0 && id[q - 1] !== k) || (q + R < R * R && id[q + R] !== k) || (q >= R && id[q - R] !== k);
      for (let ch = 0; ch < 3; ch++) img.data[4 * q + ch] = edge ? 70 : base[ch] + (c[ch] - base[ch]) * t;
      img.data[4 * q + 3] = 255;
    }
    cv.getContext('2d').putImageData(img, 0, 0);
    return ids.size;
  }
  const choose2 = n => n * (n - 1) / 2;
  function draw() {
    const B = st.budget, wide = randomNet([B], st.seed);
    let deep, deepDesc;
    if (st.mode === 'tent') { const k = B / 4; deep = tentNet(k); deepDesc = `${k} layer${k > 1 ? 's' : ''} × 4, folded by hand`; }
    else { const w = Math.max(1, Math.floor(B / st.depth)); deep = randomNet(Array(st.depth).fill(w), st.seed + 100); deepDesc = `${st.depth} layers × ${w}, random`; }
    const nw = render(cvW, wide), nd = render(cvD, deep);
    $('#reg-wide-o').innerHTML = `1 layer × ${B} · <b>${nw}</b> pieces <span class="small">(the most ${B} lines can make: ${1 + B + choose2(B)})</span>`;
    $('#reg-deep-o').innerHTML = `${deepDesc} · <b>${nd}</b> pieces` + (st.mode === 'tent' ? ` <span class="small">(exactly 4^${B / 4} = ${4 ** (B / 4)})</span>` : '');
    $('#reg-depth').hidden = st.mode === 'tent';
  }
  $('#reg-budget').oninput = e => { st.budget = +e.target.value; $('#reg-budget-o').textContent = st.budget; draw(); };
  $('#reg-mode').addEventListener('click', e => { const b = e.target.closest('button'); if (!b) return; st.mode = b.dataset.v; $$('#reg-mode button').forEach(x => x.classList.toggle('on', x === b)); draw(); });
  $('#reg-depth').addEventListener('click', e => { const b = e.target.closest('button'); if (!b) return; st.depth = +b.dataset.v; $$('#reg-depth button').forEach(x => x.classList.toggle('on', x === b)); draw(); });
  $('#reg-seed').onclick = () => { st.seed += 7; draw(); };
  const ro = new ResizeObserver(draw); ro.observe(cvW);
})();

// =============== 5. Shadows of higher dimensions ===============
(() => {
  const cv = $('#tour-cv'); if (!cv) return;
  const P = plane(cv, 1);
  const net = new Net([2, 8, 8, 1], 'tanh', 5), fitInfo = fitQuick(net, EARPHONES, 3000);
  const st = { layer: 2, playing: !REDUCED, out: false };
  // paper grid lines and the dots, carried to each layer
  const lines = [];
  for (let k = 0; k <= 12; k++) {
    const v = -1.6 + k * 3.2 / 12, h = [], vv = [];
    for (let q = 0; q <= 50; q++) { const t = -1.6 + q * 3.2 / 50; h.push([t, v]); vv.push([v, t]); }
    lines.push(h, vv);
  }
  const embed = (x, y, layer) => { net.forward(x, y); return layer === 0 ? [x, y] : Array.from(net.a[layer]); };
  let cache = {};
  const data = layer => cache[layer] || (cache[layer] = {
    lines: lines.map(l => l.map(([x, y]) => embed(x, y, layer))),
    dots: EARPHONES.map(([x, y, l]) => [embed(x, y, layer), l]),
  });
  // a projection: two orthonormal vectors in D dimensions, drifting smoothly (a "grand tour")
  const r = rng(9);
  const randDir = D => { const v = Array.from({ length: D }, () => gauss(r)); return v; };
  const gs = (a, b) => {
    const na = Math.hypot(...a), u = a.map(x => x / na);
    const d = b.reduce((s, x, i) => s + x * u[i], 0), w = b.map((x, i) => x - d * u[i]), nw = Math.hypot(...w);
    return [u, w.map(x => x / nw)];
  };
  let from = null, to = null, t = 0;
  function newTarget(D) { from = to || [randDir(D), randDir(D)]; to = [randDir(D), randDir(D)]; t = 0; }
  function frame() {
    const D = st.layer === 0 ? 2 : 8;
    if (!to || to[0].length !== D) { to = null; newTarget(D); }
    let A, B;
    if (st.out && st.layer === 2) { // the one shadow the output neuron looks at: its weight vector as the x axis
      [A, B] = gs(Array.from(net.W[2]), to[1]);
    } else {
      if (st.playing) { t += 0.004; if (t >= 1) newTarget(D); }
      const e = t * t * (3 - 2 * t);
      [A, B] = D === 2 ? [[1, 0], [0, 1]] : gs(from[0].map((x, i) => x + (to[0][i] - x) * e), from[1].map((x, i) => x + (to[1][i] - x) * e));
    }
    draw(A, B);
    requestAnimationFrame(frame);
  }
  let visible = false;
  new IntersectionObserver(es => { visible = es[0].isIntersecting; }).observe(cv);
  function draw(A, B) {
    if (!visible || !P.fit()) return;
    const d = data(st.layer), pr = v => [v.reduce((s, x, i) => s + x * A[i], 0), v.reduce((s, x, i) => s + x * B[i], 0)];
    let m = 1e-6; for (const [v] of d.dots) { const [x, y] = pr(v); m = Math.max(m, Math.abs(x), Math.abs(y)); }
    const sc = 0.88 / m;
    P.clear();
    for (const l of d.lines) P.line(l.map(v => pr(v).map(x => x * sc)), 'rgba(34,39,42,0.16)', 0.8);
    for (const [v, l] of d.dots) { const [x, y] = pr(v); P.dot(x * sc, y * sc, 2.4, l ? '#cc2a41' : '#567c77'); }
    if (st.out && st.layer === 2) { // the output's cut: w·h + b = 0 is a vertical line in this view
      const wn = Math.hypot(...net.W[2]), x0 = -net.b[2][0] / wn * sc;
      P.line([[x0, -1], [x0, 1]], '#22272a', 1.4, [6, 4]);
    }
  }
  $('#tour-layer').addEventListener('click', e => {
    const b = e.target.closest('button'); if (!b) return; st.layer = +b.dataset.v;
    $$('#tour-layer button').forEach(x => x.classList.toggle('on', x === b)); to = null;
    $('#tour-out').disabled = st.layer !== 2; if (st.layer !== 2) { st.out = false; $('#tour-out').classList.remove('on'); }
  });
  $('#tour-play').onclick = () => { st.playing = !st.playing; $('#tour-play').textContent = st.playing ? '❚❚ pause' : '▶ turn'; };
  $('#tour-play').textContent = st.playing ? '❚❚ pause' : '▶ turn';
  $('#tour-out').onclick = () => { st.out = !st.out; $('#tour-out').classList.toggle('on', st.out); };
  $('#tour-info').textContent = `network 2 → 8 → 8 → 1 (tanh), trained on the earphones in ${fitInfo.steps} steps · accuracy ${(fitInfo.acc * 100).toFixed(0)}%`;
  requestAnimationFrame(frame);
})();
