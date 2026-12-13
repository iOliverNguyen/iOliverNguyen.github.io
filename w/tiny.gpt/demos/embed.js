// demos/embed.js: §5, the token embeddings. Each character's row of wte.weight (64 numbers) projected to 2-D
// with PCA, from the active model. Hover or tap a letter to see its 64 numbers and its nearest neighbours.
// TG.embed is pure (tested in Node); the demo below it needs the DOM, ui.js and state.js.
(function (TG) {
  'use strict';

  // Eigen-decomposition of a symmetric n × n matrix (row-major Float64Array) by cyclic Jacobi rotations.
  // Exact up to rounding and fully deterministic. -> {values, vectors: Float64Array[]} sorted by value, largest first.
  function eigSym(S, n) {
    const A = Float64Array.from(S), Vm = new Float64Array(n * n);
    for (let i = 0; i < n; i++) Vm[i * n + i] = 1;
    for (let sweep = 0; sweep < 100; sweep++) {
      let off = 0, diag = 0;
      for (let p = 0; p < n; p++) { diag += A[p * n + p] * A[p * n + p]; for (let q = p + 1; q < n; q++) off += A[p * n + q] * A[p * n + q]; }
      if (off <= 1e-30 * Math.max(diag, 1e-300)) break;
      for (let p = 0; p < n - 1; p++) for (let q = p + 1; q < n; q++) {
        const apq = A[p * n + q];
        if (Math.abs(apq) < 1e-300) continue;
        const th = (A[q * n + q] - A[p * n + p]) / (2 * apq);
        const t = (th >= 0 ? 1 : -1) / (Math.abs(th) + Math.sqrt(th * th + 1));
        const c = 1 / Math.sqrt(t * t + 1), s = t * c;
        for (let k = 0; k < n; k++) {
          const akp = A[k * n + p], akq = A[k * n + q];
          A[k * n + p] = c * akp - s * akq; A[k * n + q] = s * akp + c * akq;
        }
        for (let k = 0; k < n; k++) {
          const apk = A[p * n + k], aqk = A[q * n + k];
          A[p * n + k] = c * apk - s * aqk; A[q * n + k] = s * apk + c * aqk;
        }
        for (let k = 0; k < n; k++) {
          const vkp = Vm[k * n + p], vkq = Vm[k * n + q];
          Vm[k * n + p] = c * vkp - s * vkq; Vm[k * n + q] = s * vkp + c * vkq;
        }
      }
    }
    const order = Array.from({ length: n }, (_, i) => i).sort((a, b) => A[b * n + b] - A[a * n + a]);
    return {
      values: order.map((i) => A[i * n + i]),
      vectors: order.map((i) => Float64Array.from({ length: n }, (_, k) => Vm[k * n + i])),
    };
  }

  // PCA of rows (each an array of d numbers) to k dimensions.
  // Sign rule (so the picture never flips): along each axis, the row farthest from the middle gets a positive
  // coordinate (the first such row if two tie). -> {mean, comps, coords: [[x, y], …], eig (variances), frac, total}
  function pca(rows, k = 2) {
    const n = rows.length, d = rows[0].length, mean = new Float64Array(d);
    for (const r of rows) for (let j = 0; j < d; j++) mean[j] += r[j] / n;
    const X = rows.map((r) => Float64Array.from({ length: d }, (_, j) => r[j] - mean[j]));
    const C = new Float64Array(d * d);
    for (const x of X) for (let a = 0; a < d; a++) { const xa = x[a] / n; for (let b = 0; b < d; b++) C[a * d + b] += xa * x[b]; }
    let total = 0; for (let a = 0; a < d; a++) total += C[a * d + a];
    const { values, vectors } = eigSym(C, d);
    const comps = vectors.slice(0, k), eig = values.slice(0, k);
    const coords = X.map((x) => comps.map((v) => { let s = 0; for (let j = 0; j < d; j++) s += x[j] * v[j]; return s; }));
    for (let c = 0; c < k; c++) {
      let best = 0;
      for (let i = 1; i < n; i++) if (Math.abs(coords[i][c]) > Math.abs(coords[best][c]) + 1e-12) best = i;
      if (coords[best][c] < 0) { for (const p of coords) p[c] = -p[c]; for (let j = 0; j < d; j++) comps[c][j] = -comps[c][j]; }
    }
    return { mean, comps, coords, eig, frac: eig.map((e) => e / total), total };
  }

  // the characters only: "." is never read (only predicted) and the emoji only ever come first
  const charIds = (vocab) => Array.from({ length: vocab.V - 1 - vocab.nTypes }, (_, i) => 1 + vocab.nTypes + i);
  const rowOf = (P, cfg, i) => P['wte.weight'].subarray(i * cfg.d, (i + 1) * cfg.d);

  function project(P, cfg, vocab) {
    const ids = charIds(vocab);
    return { ids, ...pca(ids.map((i) => rowOf(P, cfg, i)), 2) };
  }
  function cosine(a, b) {
    let s = 0, na = 0, nb = 0;
    for (let j = 0; j < a.length; j++) { s += a[j] * b[j]; na += a[j] * a[j]; nb += b[j] * b[j]; }
    return s / Math.sqrt(na * nb);
  }
  // the k tokens of ids closest to token i by cosine similarity of all d numbers: [[id, cos], …], closest first
  function neighbours(P, cfg, ids, i, k = 4) {
    const u = rowOf(P, cfg, i);
    return ids.filter((j) => j !== i).map((j) => [j, cosine(u, rowOf(P, cfg, j))]).sort((a, b) => b[1] - a[1]).slice(0, k);
  }
  TG.embed = { eigSym, pca, charIds, project, cosine, neighbours };

  if (typeof document === 'undefined') return;
  const { $, fmt, esc, mt, meq, matUpdater, mathUpdater, tex, modelChip, pyWeights, W_PRELUDE, signA } = TG.ui;
  const root = $('#embed');
  if (!root) return;

  const S = TG.state, vocab = S.vocab, cfg = S.cfg, d = cfg.d;
  const NS = 'http://www.w3.org/2000/svg';
  const lab = (i) => (vocab.itos[i] === ' ' ? '␣' : vocab.itos[i]);
  const say = (i) => (vocab.itos[i] === ' ' ? 'the space (␣)' : `"${vocab.itos[i]}"`);
  const DEFAULT = vocab.stoi.get('a');
  let sel = DEFAULT, view = null, P = null;

  const svg = $('#em-map'), out = $('#em-out');
  const SZ = 400, PAD = 22;
  const el = (name, attrs, parent) => { const e = document.createElementNS(NS, name); for (const k in attrs) e.setAttribute(k, attrs[k]); if (parent) parent.appendChild(e); return e; };
  svg.setAttribute('viewBox', `0 0 ${SZ} ${SZ}`);
  const axes = el('g', { class: 'emaxes' }, svg);
  const ax1 = el('line', { x1: 0, x2: SZ }, axes), ax2 = el('line', { y1: 0, y2: SZ }, axes);
  const ax1t = el('text', { x: SZ - 6, 'text-anchor': 'end' }, axes), ax2t = el('text', { y: 14 }, axes);
  const links = el('g', { class: 'emlinks' }, svg);
  const dots = el('g', {}, svg);
  const pts = new Map();
  for (const i of TG.embed.charIds(vocab)) {
    const g = el('g', { class: 'empt', tabindex: '0', role: 'button', 'aria-label': 'token ' + (vocab.itos[i] === ' ' ? 'space' : vocab.itos[i]) }, dots);
    el('circle', { r: 10 }, g);
    const t = el('text', { 'text-anchor': 'middle', dy: '0.35em' }, g); t.textContent = lab(i);
    g.addEventListener('pointerenter', (e) => { if (e.pointerType === 'mouse') pick(i); });
    g.addEventListener('click', () => pick(i));
    g.addEventListener('focus', () => pick(i));
    pts.set(i, g);
  }
  let scale = 1, cx = SZ / 2, cy = SZ / 2;
  const at = (k) => { const [x, y] = view.coords[view.ids.indexOf(k)]; return [cx + x * scale, cy - y * scale]; };

  function compute() {
    P = S.params;
    view = TG.embed.project(P, cfg, vocab);
    // one scale for both axes (distances stay honest), fitted to the letters' bounding box
    const xs = view.coords.map((p) => p[0]), ys = view.coords.map((p) => p[1]);
    const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys), R = 10;
    scale = Math.min((SZ - 2 * PAD - 2 * R) / Math.max(1e-9, x1 - x0), (SZ - 2 * PAD - 2 * R) / Math.max(1e-9, y1 - y0));
    cx = SZ / 2 - scale * (x0 + x1) / 2; cy = SZ / 2 + scale * (y0 + y1) / 2;
    ax1.setAttribute('y1', cy); ax1.setAttribute('y2', cy); ax2.setAttribute('x1', cx); ax2.setAttribute('x2', cx);
    ax1t.setAttribute('y', SZ - 6); ax1t.textContent = `→ axis 1 · ${Math.round(100 * view.frac[0])}% of the spread`;
    ax2t.setAttribute('x', 6); ax2t.textContent = `↑ axis 2 · ${Math.round(100 * view.frac[1])}%`;
    for (const [i, g] of pts) { const [x, y] = at(i); g.style.transform = `translate(${x.toFixed(1)}px, ${y.toFixed(1)}px)`; }
  }

  function pick(i) { if (i === sel) return; sel = i; paint(); }
  function paint() {
    const nb = TG.embed.neighbours(P, cfg, view.ids, sel, 4), near = new Set(nb.map((n) => n[0]));
    for (const [i, g] of pts) { g.classList.toggle('sel', i === sel); g.classList.toggle('near', near.has(i)); }
    links.textContent = '';
    const [sx, sy] = at(sel);
    for (const [j] of nb) { const [x, y] = at(j); el('line', { x1: sx, y1: sy, x2: x, y2: y }, links); }
    dots.appendChild(pts.get(sel)); // draw the selected point on top
    // readout: the 64 numbers as a strip, the neighbours, the coordinates
    const v = Array.from(P['wte.weight'].subarray(sel * d, (sel + 1) * d)), mx = Math.max(...v.map(Math.abs));
    out.textContent = '';
    const line = (cls) => { const e = document.createElement('div'); if (cls) e.className = cls; out.appendChild(e); return e; };
    line('big').textContent = `${say(sel)} · row ${sel} of wte.weight`;
    const strip = line('emstrip');
    v.forEach((x, j) => {
      const c = document.createElement('span'), a = (Math.abs(x / mx) * 0.4).toFixed(3);
      c.style.background = signA(x, a);
      c.title = `wte.weight[${sel}, ${j}] = ${x}`;
      strip.appendChild(c);
    });
    const nl = line();
    nl.textContent = 'closest in all 64 numbers (cosine): ' + nb.map(([j, c]) => `${lab(j)} ${c.toFixed(2)}`).join(' · ');
    const [x, y] = view.coords[view.ids.indexOf(sel)];
    line().textContent = `on the map: axis 1 ${fmt(x)}, axis 2 ${fmt(y)}`;
    matUp(); mathUp();
  }

  // keyboard: arrows move between the points nearest in that direction
  svg.addEventListener('keydown', (e) => {
    const dir = { ArrowRight: [1, 0], ArrowLeft: [-1, 0], ArrowUp: [0, 1], ArrowDown: [0, -1] }[e.key];
    if (!dir) return;
    e.preventDefault();
    const [x0, y0] = view.coords[view.ids.indexOf(sel)];
    let best = null, bd = Infinity;
    view.ids.forEach((j, k) => {
      const dx = view.coords[k][0] - x0, dy = view.coords[k][1] - y0, along = dx * dir[0] + dy * dir[1];
      if (j === sel || along <= 1e-9) return;
      const dist = Math.hypot(dx, dy) + 2 * Math.abs(dx * dir[1] - dy * dir[0]);
      if (dist < bd) { bd = dist; best = j; }
    });
    if (best != null) pts.get(best).focus();
  });

  $('#em-reset').addEventListener('click', () => { sel = DEFAULT; paint(); });
  modelChip($('#em-model'));
  TG.onModel(() => { compute(); paint(); });

  // ---- ▦ Numbers: the selected row as 8 × 8, and every letter's two coordinates ----
  const matUp = matUpdater('embed', () => {
    const v = P['wte.weight'].subarray(sel * d, (sel + 1) * d), m = [];
    for (let r = 0; r < d / 8; r++) m.push(Array.from(v.subarray(r * 8, r * 8 + 8)));
    return meq([mt(`wte.weight[${sel}] (${esc(lab(sel))})`, m, { rows: m.map((_, r) => `${r * 8}–${r * 8 + 7}`), cols: [...Array(8).keys()].map(String) })]) +
      meq([mt('coordinates on the map', [view.coords.map((p) => p[0]), view.coords.map((p) => p[1])], { rows: ['axis 1', 'axis 2'], cols: view.ids.map((i) => esc(lab(i))) })]) +
      `<p class="small">Model: ${esc(S.kind)}. The 64 numbers are shown 8 to a row. The two axes together hold ${(100 * (view.frac[0] + view.frac[1])).toFixed(1)}% of the spread of the ${view.ids.length} letters. Wide tables scroll sideways.</p>`;
  });

  // ---- ∑ Math: PCA and cosine with the current numbers ----
  const mathUp = mathUpdater('embed', () => {
    const k = view.ids.indexOf(sel), [x, y] = view.coords[k], nb = TG.embed.neighbours(P, cfg, view.ids, sel, 1)[0];
    const tl = (i) => (vocab.itos[i] === ' ' ? '\\text{(space)}' : '\\texttt{' + vocab.itos[i].replace(/'/g, "\\text{'}").replace(/-/g, '\\text{-}') + '}');
    tex($('#em-tex'), `x_{${tl(sel)}} = ${fmt(x, 3)} \\qquad y_{${tl(sel)}} = ${fmt(y, 3)} \\qquad \\frac{\\lambda_1}{\\operatorname{tr} C} = ${(100 * view.frac[0]).toFixed(1)}\\% \\qquad \\frac{\\lambda_2}{\\operatorname{tr} C} = ${(100 * view.frac[1]).toFixed(1)}\\%`);
    tex($('#em-tex2'), `\\cos(e_{${tl(sel)}}, e_{${tl(nb[0])}}) = ${nb[1].toFixed(3)}`);
  });

  // ---- 🐍 Python: the same projection with NumPy; export selects a letter ----
  PYHOOKS.embed = {
    prelude: W_PRELUDE,
    inject() {
      return { W: pyWeights(P, cfg), vocab: vocab.itos.slice(), js_xy: view.coords.map((p) => [p[0], p[1]]), selected: vocab.itos[sel], model: S.kind };
    },
    apply(ex) {
      const i = ex && typeof ex.select === 'string' ? vocab.stoi.get(ex.select) : undefined;
      if (i === undefined || !pts.has(i)) return 'export = {"select": "<one letter>"} picks a letter on the map';
      sel = i; paint();
      return `selected ${lab(i)} on the map ↑`;
    },
  };

  compute(); paint();
})(globalThis.TG = globalThis.TG || {});
