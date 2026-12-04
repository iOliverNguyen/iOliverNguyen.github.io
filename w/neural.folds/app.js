// The living sheet: the input plane carried through a small network, stage by stage, plus its flat views
// (2-D decision map, network diagram), the "which networks can do it?" grid, and the drawers.
// Stages: input → for each hidden layer: linear part (W·x + b), then the bend (activation) → slice (output neuron).
(() => {
  const $ = (s, r = document) => r.querySelector(s);
  const N = 161, EXT = 2.0;               // mesh resolution, paper covers [-EXT, EXT]²
  const NV = N * N, DATA_R = 1.65;         // data region used to fit each stage into view
  const reduced = REDUCED;

  const st = { data: 'ring', act: 'tanh', layers: 1, width: 3, seed: 1, paint: false, training: false };
  let fit = null; // how the last pretraining went: {steps, loss, acc}
  let net, data, stages = [], view, T = 0, playing = null, metrics = { loss: NaN, acc: NaN };

  // ---------- geometry of every stage ----------
  const uv = new Float32Array(NV * 2);
  for (let j = 0; j < N; j++) for (let i = 0; i < N; i++) {
    uv[2 * (j * N + i)] = -EXT + 2 * EXT * i / (N - 1); uv[2 * (j * N + i) + 1] = -EXT + 2 * EXT * j / (N - 1);
  }
  const inRegion = [];
  for (let v = 0; v < NV; v++) if (Math.abs(uv[2 * v]) <= DATA_R && Math.abs(uv[2 * v + 1]) <= DATA_R) inRegion.push(v);

  function stageList() {
    const H = net.L - 1, out = [{ kind: 'input', label: 'input' }];
    for (let l = 0; l < H; l++) {
      out.push({ kind: 'lin', l, label: `L${l + 1} · W·x+b` });
      out.push({ kind: 'act', l, label: `L${l + 1} · ${st.act}` });
    }
    out.push({ kind: 'slice', label: 'slice' });
    return out;
  }
  // raw coordinates of one point at every stage (3 numbers each, padded with 0), plus logit and per-layer crease distance
  function trace(x0, x1, rawOut, k3, creaseOut, k4) {
    const o = net.forward(x0, x1), H = net.L - 1;
    let s = 0;
    rawOut[s][k3] = x0; rawOut[s][k3 + 1] = x1; rawOut[s][k3 + 2] = 0; s++;
    for (let l = 0; l < H; l++) {
      const z = net.z[l], a = net.a[l + 1];
      for (const [arr, src] of [[rawOut[s], z], [rawOut[s + 1], a]])
        for (let c = 0; c < 3; c++) arr[k3 + c] = c < src.length ? src[c] : 0;
      s += 2;
      if (creaseOut) { let m = Infinity; for (let i = 0; i < z.length; i++) m = Math.min(m, Math.abs(z[i])); creaseOut[k4 + l] = m; }
    }
    for (let c = 0; c < 3; c++) rawOut[s][k3 + c] = rawOut[s - 1][k3 + c];
    return o;
  }
  function rebuild() {
    const defs = stageList(), S = defs.length;
    const raw = defs.map(() => new Float32Array(NV * 3)), rawP = defs.map(() => new Float32Array(data.length * 3));
    const out = new Float32Array(NV), crease = new Float32Array(NV * 4).fill(1e3);
    for (let v = 0; v < NV; v++) out[v] = trace(uv[2 * v], uv[2 * v + 1], raw, 3 * v, crease, 4 * v);
    data.forEach((p, i) => trace(p[0], p[1], rawP, 3 * i, null, 0));
    // fit each stage into a ~[-1.1, 1.1]³ box: centre and scale from the data region of the paper
    stages = defs.map((d, s) => {
      const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity], R = raw[s];
      for (const v of inRegion) for (let c = 0; c < 3; c++) { const x = R[3 * v + c]; if (x < lo[c]) lo[c] = x; if (x > hi[c]) hi[c] = x; }
      const ctr = lo.map((l, c) => (l + hi[c]) / 2), half = Math.max(1e-6, ...lo.map((l, c) => (hi[c] - l) / 2));
      const sc = (d.kind === 'input' ? 1 : 1.1) / half;
      const fit = (src, dst) => { for (let i = 0; i < src.length; i += 3) for (let c = 0; c < 3; c++) dst[i + c] = (src[i + c] - ctr[c]) * sc; return dst; };
      return { ...d, ctr, sc, pos: fit(R, new Float32Array(NV * 3)), pts: fit(rawP[s], new Float32Array(data.length * 3)) };
    });
    view.setAttrs(out, crease);
    flatDirty = true; upMat(); upMath();
    view.setPoints(stages[0].pts, Float32Array.from(data, p => p[2]));
    T = Math.min(T, S - 1);
    renderChips();
  }

  // ---------- network / data setup ----------
  function reset() {
    data = DATASETS[st.data](rng(7));
    net = new Net([2, ...Array(st.layers).fill(st.width), 1], st.act, st.seed);
    metrics = { loss: NaN, acc: NaN };
    rebuild(); say();
  }
  function trainSteps(n) { for (let i = 0; i < n; i++) metrics = net.step(data, lrFor(st.act)); }
  // train just until it separates the data: overtrained weights saturate tanh and crush the paper into corners
  function pretrain() { fit = fitQuick(net, data); metrics = { loss: fit.loss, acc: fit.acc }; }

  // ---------- interpolation between stages ----------
  const ease = f => f * f * (3 - 2 * f);
  const lerp3 = (a, b, f, out) => { for (let i = 0; i < out.length; i++) out[i] = a[i] + (b[i] - a[i]) * f; return out; };
  const posBuf = new Float32Array(NV * 3);
  let ptsBuf = new Float32Array(0);
  // where a raw-space point lands in display space at stage s
  const disp = (s, p) => p.map((x, c) => (x - s.ctr[c]) * s.sc);
  const mixv = (a, b, f) => a.map((x, i) => x + (b[i] - x) * f);
  function weightOf(pred) { // how much of the current blend belongs to stages matching pred
    const k = Math.floor(T), f = ease(T - k), a = stages[k], b = stages[Math.min(k + 1, stages.length - 1)];
    return (pred(a) ? 1 - f : 0) + (pred(b) ? f : 0);
  }
  function frameGeometry() {
    const k = Math.min(Math.floor(T), stages.length - 1), f = ease(T - k);
    const A = stages[k], B = stages[Math.min(k + 1, stages.length - 1)];
    view.setSheet(lerp3(A.pos, B.pos, f, posBuf));
    if (ptsBuf.length !== A.pts.length) ptsBuf = new Float32Array(A.pts.length);
    view.gl.bindBuffer(view.gl.ARRAY_BUFFER, view.bPts); view.gl.bufferData(view.gl.ARRAY_BUFFER, lerp3(A.pts, B.pts, f, ptsBuf), view.gl.DYNAMIC_DRAW);
    // axes through the (moving) origin of each stage's space
    const o = mixv(disp(A, [0, 0, 0]), disp(B, [0, 0, 0]), f), L = 1.35;
    const axes = new Float32Array([o[0] - L, o[1], o[2], o[0] + L, o[1], o[2], o[0], o[1] - L, o[2], o[0], o[1] + L, o[2], o[0], o[1], o[2] - L, o[0], o[1], o[2] + L]);
    // the (-1, 1)³ cube that tanh squashes everything into
    const cube = [];
    const corner = (s, x, y, z) => disp(s, [x, y, z]);
    for (const [p, q] of [[[-1, -1, -1], [1, -1, -1]], [[-1, 1, -1], [1, 1, -1]], [[-1, -1, 1], [1, -1, 1]], [[-1, 1, 1], [1, 1, 1]],
      [[-1, -1, -1], [-1, 1, -1]], [[1, -1, -1], [1, 1, -1]], [[-1, -1, 1], [-1, 1, 1]], [[1, -1, 1], [1, 1, 1]],
      [[-1, -1, -1], [-1, -1, 1]], [[1, -1, -1], [1, -1, 1]], [[-1, 1, -1], [-1, 1, 1]], [[1, 1, -1], [1, 1, 1]]])
      cube.push(...mixv(corner(A, ...p), corner(B, ...p), f), ...mixv(corner(A, ...q), corner(B, ...q), f));
    const cubeW = st.act === 'tanh' ? weightOf(s => s.kind === 'act' || (s.kind === 'slice')) : 0;
    const threeD = 1 - weightOf(s => s.kind === 'input');
    // the slicing plane: output logit = w·h + c = 0 in the last hidden space
    const sliceW = weightOf(s => s.kind === 'slice');
    let plane = null;
    if (sliceW > 0.01) {
      const S = stages[stages.length - 1], Wo = net.W[net.L - 1], bo = net.b[net.L - 1][0];
      const w = [0, 1, 2].map(i => (i < Wo.length ? Wo[i] : 0) / S.sc);
      const d = bo + [0, 1, 2].reduce((s, i) => s + (i < Wo.length ? Wo[i] : 0) * S.ctr[i], 0);
      const nn = Math.hypot(...w) || 1, n = w.map(x => x / nn), p0 = n.map(x => -x * d / nn);
      const t = Math.abs(n[2]) < 0.9 ? [0, 0, 1] : [1, 0, 0];
      const u = [n[1] * t[2] - n[2] * t[1], n[2] * t[0] - n[0] * t[2], n[0] * t[1] - n[1] * t[0]];
      const ul = Math.hypot(...u), u1 = u.map(x => x / ul);
      const v1 = [n[1] * u1[2] - n[2] * u1[1], n[2] * u1[0] - n[0] * u1[2], n[0] * u1[1] - n[1] * u1[0]];
      const R = 1.5, P = (a, b) => p0.map((x, i) => x + a * R * u1[i] + b * R * v1[i]);
      const c = [P(-1, -1), P(1, -1), P(1, 1), P(-1, 1)];
      plane = {
        pts: new Float32Array([...c[0], ...c[1], ...c[2], ...c[0], ...c[2], ...c[3]]),
        edge: new Float32Array([...c[0], ...c[1], ...c[1], ...c[2], ...c[2], ...c[3], ...c[3], ...c[0]]),
        color: [0.80, 0.165, 0.255, 0.16 * sliceW],
      };
    }
    // crease lines: a layer's creases appear once its activation has been applied
    const creaseOn = [0, 1, 2, 3].map(l => (l < net.L - 1 ? Math.min(1, weightOf(s => (s.kind === 'act' && s.l >= l) || s.kind === 'slice') * 1.5) : 0) * (st.act === 'relu' ? 1 : 0.45));
    return {
      paint: Math.max(st.paint ? 1 : 0, sliceW), creaseOn, plane,
      lines: [{ pts: axes, color: [0.13, 0.15, 0.16, 0.35 * threeD] }, { pts: new Float32Array(cube), color: [0.13, 0.15, 0.16, 0.28 * cubeW] }],
    };
  }

  // ---------- captions ----------
  const ACT = {
    tanh: 'tanh squashes every coordinate into (−1, 1). The flat sheet <b>bends</b> and gets pushed into the cube: far-away parts of the paper are crushed against its walls.',
    relu: 'ReLU replaces every negative coordinate with 0. Wherever the sheet pokes out of the positive corner it is <b>pressed flat</b> onto a wall, leaving a <b>crease</b> (dark lines on the paper).',
  };
  function caption(s) {
    if (s.kind === 'input') return `<b>The input space.</b> Each spot on the paper is one possible input (x₁, x₂), and the dots are the training examples. The network can't draw a curved line; all it can do is move this paper around.`;
    if (s.kind === 'lin') return st.width === 2
      ? `<b>Layer ${s.l + 1}, linear part.</b> Two neurons give every point two new numbers: the paper is stretched, rotated and sheared, but stays flat and its grid lines stay straight.`
      : s.l === 0 ? `<b>Layer ${s.l + 1}, linear part.</b> Three neurons give every point three numbers, so the paper is lifted into 3D. It is tilted and stretched, but still <b>perfectly flat</b>: a linear map can't bend anything.`
        : `<b>Layer ${s.l + 1}, linear part.</b> The bent sheet is moved again: stretched, rotated, sheared. Straight lines stay straight, so the existing bends just ride along.`;
    if (s.kind === 'act') return `<b>Layer ${s.l + 1}, the bend.</b> ` + ACT[st.act];
    return `<b>The slice.</b> The output neuron is one flat plane in this space: everything on the red side is called red. The flat cut, pulled back onto the paper, is the curved boundary you see drawn on it.`;
  }
  function renderChips() {
    const box = $('#stages');
    box.innerHTML = stages.map((s, i) => `<button class="chip" data-i="${i}">${s.label}</button>`).join('');
    $('#t').max = stages.length - 1;
  }
  let lastCap = -1;
  function syncUI() {
    const i = Math.round(T);
    $('#t').value = T;
    document.querySelectorAll('#stages button').forEach(b => b.classList.toggle('on', +b.dataset.i === i));
    if (i !== lastCap) { $('#caption').innerHTML = caption(stages[i]); lastCap = i; }
  }
  function say() {
    $('#metrics').textContent = isNaN(metrics.loss) ? 'untrained: press train' : `loss ${metrics.loss.toFixed(3)} · accuracy ${(metrics.acc * 100).toFixed(0)}%`;
  }

  // ---------- controls ----------
  function chips(id, key, conv = x => x) {
    const box = $(id);
    box.addEventListener('click', e => {
      const b = e.target.closest('button'); if (!b) return;
      st[key] = conv(b.dataset.v); box.querySelectorAll('button').forEach(x => x.classList.toggle('on', x === b));
      lastCap = -1; reset(); pretrain(); rebuild(); say(); changed(key === 'data');
    });
  }
  function initUI() {
    chips('#ds', 'data'); chips('#act', 'act'); chips('#layers', 'layers', Number); chips('#width', 'width', Number);
    $('#train').onclick = () => { st.training = !st.training; $('#train').textContent = st.training ? '❚❚ pause' : '▶ train'; $('#train').classList.toggle('on', st.training); };
    $('#shuffle').onclick = () => { st.seed++; reset(); pretrain(); rebuild(); say(); changed(true); };
    $('#untrain').onclick = () => { st.training = false; $('#train').textContent = '▶ train'; $('#train').classList.remove('on'); reset(); };
    $('#paint').onchange = e => { st.paint = e.target.checked; };
    $('#t').oninput = e => { playing = null; T = +e.target.value; };
    $('#stages').addEventListener('click', e => { const b = e.target.closest('button'); if (b) playTo(+b.dataset.i); });
    $('#play').onclick = () => { if (T >= stages.length - 1.001) T = 0; playTo(stages.length - 1); };
    $('#home').onclick = () => Object.assign(view.cam, { yaw: -2.2, pitch: 0.62, dist: 6 });
    // orbit: drag to rotate, wheel / pinch to zoom
    const cv = $('#gl'), ptrs = new Map();
    let pinch = 0;
    cv.addEventListener('pointerdown', e => { cv.setPointerCapture(e.pointerId); ptrs.set(e.pointerId, [e.clientX, e.clientY]); $('#hint').classList.add('gone'); });
    cv.addEventListener('pointermove', e => {
      if (!ptrs.has(e.pointerId)) return;
      const [px, py] = ptrs.get(e.pointerId); ptrs.set(e.pointerId, [e.clientX, e.clientY]);
      if (ptrs.size === 1) {
        view.cam.yaw -= (e.clientX - px) * 0.008;
        view.cam.pitch = Math.max(-1.45, Math.min(1.45, view.cam.pitch + (e.clientY - py) * 0.008));
      } else if (ptrs.size === 2) {
        const [a, b] = [...ptrs.values()], d = Math.hypot(a[0] - b[0], a[1] - b[1]);
        if (pinch) view.cam.dist = Math.max(2.2, Math.min(10, view.cam.dist * pinch / d));
        pinch = d;
      }
    });
    const up = e => { ptrs.delete(e.pointerId); if (ptrs.size < 2) pinch = 0; };
    cv.addEventListener('pointerup', up); cv.addEventListener('pointercancel', up);
    cv.addEventListener('wheel', e => { e.preventDefault(); view.cam.dist = Math.max(2.2, Math.min(10, view.cam.dist * Math.exp(e.deltaY * 0.001))); }, { passive: false });
    cv.addEventListener('keydown', e => {
      const k = { ArrowLeft: [0.1, 0], ArrowRight: [-0.1, 0], ArrowUp: [0, 0.08], ArrowDown: [0, -0.08] }[e.key];
      if (k) { e.preventDefault(); view.cam.yaw += k[0]; view.cam.pitch = Math.max(-1.45, Math.min(1.45, view.cam.pitch + k[1])); }
    });
  }
  function playTo(target) {
    if (reduced) { T = target; playing = null; return; }
    playing = { target, speed: 0.9 }; // stages per second
  }

  // ---------- main loop ----------
  let last = performance.now(), visible = false, flatDirty = true, lastFlat = 0, autoplayed = false;
  function frame(now) {
    const dt = Math.min(0.05, (now - last) / 1000); last = now;
    if (playing) {
      const d = playing.target - T, step = Math.sign(d) * playing.speed * dt;
      if (Math.abs(d) <= Math.abs(step)) { T = playing.target; playing = null; } else T += step;
    }
    if (visible) {
      if (st.training) { trainSteps(8); rebuild(); say(); }
      syncUI();
      view.draw(frameGeometry());
      if (flatDirty && now - lastFlat > (st.training ? 150 : 0)) { flatDirty = false; lastFlat = now; drawFlat(); }
    }
    requestAnimationFrame(frame);
  }

  // ---------- flat views, verdict, the comparison grid ----------
  function drawFlat() {
    drawMap($('#flat'), net, data, { res: 150, dot: 2.6, creases: true });
    drawArch($('#arch'), net);
    const n = net.sizes.slice(1, -1).reduce((a, b) => a + b, 0);
    const params = net.W.reduce((a, w, l) => a + w.length + net.b[l].length, 0);
    $('#verdict').innerHTML = metrics.acc === 1
      ? `<b class="red">✓ separates the data</b>${fit && !st.training ? ` after ${fit.steps} steps` : ''}. ${n} hidden neurons, ${params} numbers to learn.`
      : isNaN(metrics.loss) && isNaN(metrics.acc) ? 'Untrained: random weights.'
        : `<b>✗ not yet</b>: ${(metrics.acc * 100).toFixed(0)}% right. Press <b>▶ train</b> to keep going, or try <b>new start</b>.`;
  }
  const cmp = buildCompare($('#compare'), cfg => { load(cfg); $('#sheet-fig').scrollIntoView({ behavior: reduced ? 'auto' : 'smooth', block: 'start' }); });
  function setChips() {
    for (const [id, key] of [['#ds', 'data'], ['#act', 'act'], ['#layers', 'layers'], ['#width', 'width']])
      $$(id + ' button').forEach(b => b.classList.toggle('on', b.dataset.v === String(st[key])));
  }
  function changed(dataChanged) {
    cmp.mark(st);
    if (dataChanged) cmp.run(data, st.seed);
    $('#cmp-data').textContent = $(`#ds [data-v="${st.data}"]`).textContent;
    history.replaceState(null, '', `#sheet=${st.data}.${st.act}.${st.layers}.${st.width}.${st.seed}`);
  }
  function load(cfg) {
    const dataChanged = cfg.data && cfg.data !== st.data;
    Object.assign(st, cfg); setChips(); lastCap = -1;
    reset(); pretrain(); rebuild(); say(); changed(dataChanged);
    T = 0; playTo(stages.length - 1);
  }

  // ---------- drawers ----------
  const hidNames = l => Array.from({ length: net.sizes[l + 1] }, (_, i) => `h${i + 1}`);
  const matOf = l => Array.from({ length: net.sizes[l + 1] }, (_, o) => Array.from(net.W[l].slice(o * net.sizes[l], (o + 1) * net.sizes[l])));
  const upMat = matUpdater('sheet', () => {
    let h = '';
    for (let l = 0; l < net.L; l++) {
      const last = l === net.L - 1, ins = l === 0 ? ['x₁', 'x₂'] : hidNames(l - 1);
      h += `<div class="mlayer">${last ? 'output neuron (the slice)' : `layer ${l + 1}`}</div>` + meq([
        mt(`W${l + 1}`, matOf(l), { rows: last ? ['out'] : hidNames(l), cols: ins }), '·', l === 0 ? 'x' : `h${l}`, '+',
        mt(`b${l + 1}`, Array.from(net.b[l]), { rows: last ? ['out'] : hidNames(l) }), last ? '= the slice: red if > 0' : `→ ${st.act} → h${l + 1}`]);
    }
    return h;
  });
  const upMath = mathUpdater('sheet', () => {
    const W = matOf(0), b = net.b[0], f = st.act === 'tanh' ? '\\tanh' : '\\operatorname{relu}';
    const bm = M => `\\begin{bmatrix}${M.map(r => r.map(v => fmt(v, 2).replace('−', '-')).join(' & ')).join(' \\\\ ')}\\end{bmatrix}`;
    tex($('#sheet-tex'), `\\mathbf{h}_1 = ${f}\\left(${bm(W)}\\begin{bmatrix}x_1\\\\x_2\\end{bmatrix} + ${bm(Array.from(b, v => [v]))}\\right)`);
  });
  PYHOOKS.sheet = {
    inject: () => ({ X: data.map(p => [p[0], p[1]]), y: data.map(p => p[2]), act: st.act, layers: st.layers, width: st.width }),
    apply: ex => {
      const sizes = [2, ...Array(st.layers).fill(st.width), 1];
      if (!ex.W || ex.W.length !== sizes.length - 1) return 'export W has the wrong number of layers';
      ex.W.forEach((M, l) => M.flat().forEach((v, i) => { net.W[l][i] = v; }));
      ex.b.forEach((v, l) => v.forEach((x, i) => { net.b[l][i] = x; }));
      st.training = false;
      let c = 0; for (const p of data) if ((net.forward(p[0], p[1]) >= 0) === (p[2] === 1)) c++;
      metrics = { loss: NaN, acc: c / data.length }; fit = null;
      rebuild(); $('#metrics').textContent = `weights from Python · accuracy ${(metrics.acc * 100).toFixed(0)}%`;
      T = 0; playTo(stages.length - 1);
      return 'the sheet now uses your weights ↑';
    },
  };

  try {
    view = new SheetView($('#gl'), N);
  } catch (e) {
    $('#glfail').hidden = false; $('#glfail').textContent = 'This demo needs WebGL2: ' + e.message; return;
  }
  view.setUV(uv);
  initUI();
  // a shared link restores the configuration: #sheet=data.act.layers.width.seed
  const m = location.hash.match(/^#sheet=(\w+)\.(tanh|relu)\.([123])\.([23])\.(\d+)$/);
  if (m && DATASETS[m[1]]) Object.assign(st, { data: m[1], act: m[2], layers: +m[3], width: +m[4], seed: +m[5] });
  setChips();
  reset();
  // start trained, so the first play-through already shows the trick
  pretrain(); rebuild(); say();
  cmp.mark(st); cmp.run(data, st.seed); $('#cmp-data').textContent = $(`#ds [data-v="${st.data}"]`).textContent;
  if (m) setTimeout(() => $('#sheet-fig').scrollIntoView(), 300);
  new IntersectionObserver(es => {
    visible = es[0].isIntersecting;
    if (visible && !autoplayed) { autoplayed = true; if (!reduced) setTimeout(() => playTo(stages.length - 1), 500); else T = stages.length - 1; }
  }, { threshold: 0.25 }).observe($('#gl'));
  window.addEventListener('resize', () => { flatDirty = true; });
  requestAnimationFrame(frame);
})();
