// demos/block.js: §7, one block of the GPT. Layer norm → attention → add → layer norm → MLP → add, for one letter of
// a name, with the size (norm) of the residual stream at every step. Reduced motion: a static diagram, steps by tap.
// TG.blockView is pure (tested in Node): it recomputes each step by itself and the tests check it against the residual
// stream TG.forward captures. The demo below it needs the DOM, ui.js, state.js, demos/tokens.js and demos/attention.js.
(function (TG) {
  'use strict';

  const EPS = 1e-5;
  const norm = (a) => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * a[i]; return Math.sqrt(s); };
  const at = (x, d, i) => Float64Array.from(x.subarray(i * d, (i + 1) * d));

  // layer norm of one vector: mean, variance, z = (x − mean) / √(var + eps), y = z · gain + bias
  function layerNorm(x, w, b) {
    const d = x.length;
    let mean = 0; for (let j = 0; j < d; j++) mean += x[j]; mean /= d;
    let v = 0; for (let j = 0; j < d; j++) { const c = x[j] - mean; v += c * c; } v /= d;
    const inv = 1 / Math.sqrt(v + EPS), z = new Float64Array(d), y = new Float64Array(d);
    for (let j = 0; j < d; j++) { z[j] = (x[j] - mean) * inv; y[j] = z[j] * w[j] + b[j]; }
    return { mean, variance: v, std: Math.sqrt(v), z, y };
  }
  // out = x · W + b for one vector, W stored [in, out] row-major
  function lin(x, W, b, n) {
    const out = Float64Array.from(b), k = x.length;
    for (let p = 0; p < k; p++) { const xv = x[p], o = p * n; for (let j = 0; j < n; j++) out[j] += xv * W[o + j]; }
    return out;
  }
  const gelu = (v) => 0.5 * v * (1 + Math.tanh(Math.sqrt(2 / Math.PI) * (v + 0.044715 * v * v * v)));

  // One block (layer l) at position pos, recomputed from the stream entering it (resid[2l], every position ≤ pos).
  // -> {states: [{key, label, vec, norm}] × 7, ln1, ln2, attnOut, hidden (256 before GELU), act (after GELU), mlpOut}
  function steps(P, cfg, resid, l, pos) {
    const { d, H } = cfg, hs = d / H, p = 'h.' + l + '.';
    const X = resid[2 * l], x0 = at(X, d, pos);
    // attention: every position up to pos gives a key and a value; pos gives the query
    const Wa = P[p + 'attn.c_attn.weight'], Ba = P[p + 'attn.c_attn.bias'];
    const qkv = [];
    for (let j = 0; j <= pos; j++) qkv.push(lin(layerNorm(at(X, d, j), P[p + 'ln_1.weight'], P[p + 'ln_1.bias']).y, Wa, Ba, 3 * d));
    const ln1 = layerNorm(x0, P[p + 'ln_1.weight'], P[p + 'ln_1.bias']);
    const y = new Float64Array(d);
    for (let h = 0; h < H; h++) {
      const s = [];
      for (let j = 0; j <= pos; j++) { let v = 0; for (let e = 0; e < hs; e++) v += qkv[pos][h * hs + e] * qkv[j][d + h * hs + e]; s.push(v / Math.sqrt(hs)); }
      const mx = Math.max(...s), ex = s.map((v) => Math.exp(v - mx)), sum = ex.reduce((a, b) => a + b, 0);
      for (let j = 0; j <= pos; j++) for (let e = 0; e < hs; e++) y[h * hs + e] += (ex[j] / sum) * qkv[j][2 * d + h * hs + e];
    }
    const attnOut = lin(y, P[p + 'attn.c_proj.weight'], P[p + 'attn.c_proj.bias'], d);
    const x1 = x0.map((v, j) => v + attnOut[j]);
    const ln2 = layerNorm(x1, P[p + 'ln_2.weight'], P[p + 'ln_2.bias']);
    const hidden = lin(ln2.y, P[p + 'mlp.c_fc.weight'], P[p + 'mlp.c_fc.bias'], 4 * d);
    const act = hidden.map(gelu);
    const mlpOut = lin(act, P[p + 'mlp.c_proj.weight'], P[p + 'mlp.c_proj.bias'], d);
    const x2 = x1.map((v, j) => v + mlpOut[j]);
    const st = (key, label, vec) => ({ key, label, vec, norm: norm(vec) });
    return {
      states: [st('in', 'stream in', x0), st('ln1', 'layer norm', ln1.y), st('attn', 'attention', attnOut), st('add1', 'add', x1),
        st('ln2', 'layer norm', ln2.y), st('mlp', 'MLP', mlpOut), st('add2', 'add', x2)],
      ln1, ln2, attnOut, hidden, act, mlpOut,
    };
  }
  // the stream's size at pos after each step of the whole model: embedding, then (attention add, MLP add) per layer
  const streamNorms = (resid, d, pos) => resid.map((r) => norm(r.subarray(pos * d, (pos + 1) * d)));

  // Mean stream size over every position of every name in rows ([typeIdx, name]), one mean per entry of resid.
  function meanStreamNorms(P, cfg, vocab, rows) {
    const acc = new Float64Array(2 * cfg.L + 1);
    let n = 0;
    for (const [t, name] of rows) {
      const { ids } = TG.attnView.prepare(vocab, t, name, cfg.T);
      if (!ids) continue;
      const out = TG.forward(P, cfg, ids, { capture: true });
      for (let i = 0; i < ids.length; i++) { const s = streamNorms(out.resid, cfg.d, i); s.forEach((v, k) => { acc[k] += v; }); n++; }
    }
    return { mean: Array.from(acc, (v) => v / n), n };
  }
  TG.blockView = { EPS, layerNorm, steps, streamNorms, meanStreamNorms, gelu };

  if (typeof document === 'undefined') return;
  const { $, $$, esc, fmt, mt, meq, matUpdater, mathUpdater, tex, modelChip, pyWeights, W_PRELUDE, reducedMotion, FG, MUTED, RED, signA } = TG.ui;
  const root = $('#block');
  if (!root) return;

  const S = TG.state, vocab = S.vocab, cfg = S.cfg, T = cfg.T, L = cfg.L, d = cfg.d, types = TG.DATA.types;
  const DEFAULT = { t: types.findIndex((x) => x.emoji === '🐸'), text: 'slender bush frog' };
  const show = (c) => (c === ' ' ? '␣' : c);
  let typeIdx = DEFAULT.t, cur = null, out = null, pos = 0, layer = 0, step = 0, B = null, playing = null;

  const pickEl = $('#bk-types'), input = $('#bk-in'), msg = $('#bk-msg'), rowEl = $('#bk-row');
  const svg = $('#bk-svg'), stripEl = $('#bk-strip'), readEl = $('#bk-out'), streamEl = $('#bk-stream');
  const playBtn = $('#bk-play'), layerHost = $('#bk-layers');

  types.forEach((t, i) => {
    const b = document.createElement('button');
    b.type = 'button'; b.className = 'chip emo'; b.dataset.t = i; b.textContent = t.emoji;
    b.title = t.label; b.setAttribute('aria-label', t.label);
    b.addEventListener('click', () => { typeIdx = i; load(); });
    pickEl.appendChild(b);
  });
  const layerBtns = Array.from({ length: L }, (_, l) => {
    const b = document.createElement('button'); b.type = 'button'; b.className = 'chip'; b.textContent = `layer ${l + 1}`;
    b.addEventListener('click', () => { stop(); layer = l; recompute(); });
    layerHost.appendChild(b); return b;
  });

  // ---- the diagram: the residual stream runs down the left; two branches leave it and add back in ----
  const NS = 'http://www.w3.org/2000/svg';
  const el = (name, attrs, parent) => { const e = document.createElementNS(NS, name); for (const k in attrs) e.setAttribute(k, attrs[k]); if (parent) parent.appendChild(e); return e; };
  const txt = (s, attrs, parent) => { const e = el('text', attrs, parent); e.textContent = s; return e; };
  const SX = 58; // x of the stream
  // y of each of the 7 states; boxes for the branch steps, circles (⊕) for the adds
  const LAY = [
    { y: 30, kind: 'io' }, { y: 92, kind: 'box', sub: 'rescale to a standard size' }, { y: 160, kind: 'box', sub: 'look back at earlier tokens' },
    { y: 222, kind: 'add' }, { y: 284, kind: 'box', sub: 'rescale to a standard size' }, { y: 352, kind: 'box', sub: '64 → 256 → GELU → 64' },
    { y: 414, kind: 'add' },
  ];
  const VBW = 360, VBH = 452;
  svg.setAttribute('viewBox', `0 0 ${VBW} ${VBH}`);
  const g = el('g', { 'font-family': 'JetBrains Mono, monospace', 'font-size': '12' }, svg);
  el('defs', {}, svg).innerHTML = '<marker id="bkah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="' + FG + '"/></marker>';
  // the stream line, and the branch paths
  el('line', { x1: SX, y1: 44, x2: SX, y2: VBH - 10, stroke: FG, 'stroke-width': 3, 'marker-end': 'url(#bkah)' }, g);
  const branch = (y0, yA, yB, yAdd) => {
    el('path', { d: `M${SX},${y0} H200 V${yA - 18}`, fill: 'none', stroke: FG, 'stroke-width': 1.5, 'marker-end': 'url(#bkah)' }, g);
    el('line', { x1: 200, y1: yA + 18, x2: 200, y2: yB - 20, stroke: FG, 'stroke-width': 1.5, 'marker-end': 'url(#bkah)' }, g);
    el('path', { d: `M200,${yB + 20} V${yAdd} H${SX + 14}`, fill: 'none', stroke: FG, 'stroke-width': 1.5, 'marker-end': 'url(#bkah)' }, g);
  };
  branch(60, LAY[1].y, LAY[2].y, LAY[3].y);
  branch(252, LAY[4].y, LAY[5].y, LAY[6].y);
  const nodes = LAY.map((n, i) => {
    const grp = el('g', { class: 'bknode', tabindex: '0', role: 'button' }, g);
    let label, sub, val;
    if (n.kind === 'box') {
      el('rect', { x: 110, y: n.y - (i === 2 || i === 5 ? 20 : 18), width: 180, height: i === 2 || i === 5 ? 40 : 36, rx: 7, class: 'bkbox' }, grp);
      label = txt('', { x: 200, y: n.y - 3, 'text-anchor': 'middle', 'font-weight': '600' }, grp);
      sub = txt(n.sub, { x: 200, y: n.y + 11, 'text-anchor': 'middle', 'font-size': '9.5', fill: MUTED }, grp);
      val = txt('', { x: 298, y: n.y + 4, 'font-size': '11', fill: RED }, grp);
    } else if (n.kind === 'add') {
      el('circle', { cx: SX, cy: n.y, r: 13, class: 'bkbox' }, grp);
      txt('+', { x: SX, y: n.y + 5, 'text-anchor': 'middle', 'font-size': '17', 'font-weight': '600' }, grp);
      label = txt('', { x: SX - 18, y: n.y - 4, 'text-anchor': 'end', 'font-size': '10.5', fill: MUTED }, grp);
      val = txt('', { x: SX - 18, y: n.y + 10, 'text-anchor': 'end', 'font-size': '11', fill: RED }, grp);
    } else {
      el('rect', { x: SX - 46, y: n.y - 16, width: 92, height: 28, rx: 7, class: 'bkbox' }, grp);
      label = txt('stream in', { x: SX, y: n.y + 2, 'text-anchor': 'middle', 'font-size': '11' }, grp);
      val = txt('', { x: SX + 56, y: n.y + 2, 'font-size': '11', fill: RED }, grp);
    }
    grp.addEventListener('click', () => { stop(); step = i; paint(); });
    grp.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); stop(); step = i; paint(); }
      const k = { ArrowDown: 1, ArrowUp: -1 }[e.key];
      if (k && nodes[i + k]) { e.preventDefault(); nodes[i + k].grp.focus(); stop(); step = i + k; paint(); }
    });
    return { grp, label, val, sub };
  });
  const dot = el('circle', { r: 6, class: 'bkdot', cx: SX, cy: LAY[0].y }, g);
  const dotAt = (i) => {
    dot.setAttribute('cx', { io: SX - 46, box: 110, add: SX + 13 }[LAY[i].kind]); dot.setAttribute('cy', LAY[i].y - (LAY[i].kind === 'io' ? 2 : 0));
  };

  function load() {
    for (const b of $$('button[data-t]', pickEl)) { const on = +b.dataset.t === typeIdx; b.classList.toggle('on', on); b.setAttribute('aria-pressed', String(on)); }
    const p = TG.attnView.prepare(vocab, typeIdx, input.value, T);
    if (p.error) {
      msg.textContent = p.error + (cur ? ` Still showing ${cur.labels[0]} ${cur.labels.slice(1).join('')}.` : '');
      msg.classList.add('warn'); root.classList.add('stale');
      return;
    }
    msg.textContent = ''; msg.classList.remove('warn'); root.classList.remove('stale');
    stop();
    cur = p; pos = p.ids.length - 1;
    buildRow(); recompute();
  }
  function recompute() {
    if (!cur) return;
    out = TG.forward(S.params, cfg, cur.ids, { capture: true });
    pos = Math.min(pos, cur.ids.length - 1);
    B = steps(S.params, cfg, out.resid, layer, pos);
    paint();
  }

  let chips = [];
  function buildRow() {
    rowEl.textContent = '';
    chips = cur.labels.map((s, i) => {
      const b = document.createElement('button'); b.type = 'button'; b.className = 'tk attk' + (i === 0 ? ' start' : '');
      const a = document.createElement('span'); a.className = 'tk-s'; a.textContent = show(s);
      b.appendChild(a);
      b.setAttribute('aria-label', `position ${i}, ${i === 0 ? 'the prompt ' + s : s === ' ' ? 'space' : s}`);
      b.addEventListener('click', () => { if (pos !== i) { stop(); pos = i; recompute(); } });
      b.addEventListener('keydown', (e) => {
        const k = { ArrowLeft: -1, ArrowRight: 1 }[e.key];
        if (k && chips[i + k]) { e.preventDefault(); chips[i + k].focus(); chips[i + k].click(); }
      });
      rowEl.appendChild(b);
      return b;
    });
  }

  const n2 = (v) => v.toFixed(2);
  const who = () => (pos === 0 ? cur.labels[0] : `"${show(cur.labels[pos])}" (position ${pos})`);
  function paint() {
    chips.forEach((b, i) => { b.classList.toggle('q', i === pos); b.setAttribute('aria-pressed', String(i === pos)); });
    layerBtns.forEach((b, i) => { b.classList.toggle('on', i === layer); b.setAttribute('aria-pressed', String(i === layer)); });
    const s = B.states;
    nodes.forEach((n, i) => {
      const st = s[i];
      n.grp.classList.toggle('on', i === step);
      n.grp.setAttribute('aria-pressed', String(i === step));
      if (LAY[i].kind === 'box') { n.label.textContent = st.label; n.val.textContent = (i === 2 || i === 5 ? '+' : '') + n2(st.norm); }
      else if (LAY[i].kind === 'add') { n.label.textContent = 'stream'; n.val.textContent = n2(st.norm); }
      else n.val.textContent = n2(st.norm);
      n.grp.setAttribute('aria-label', `${st.label}: size ${n2(st.norm)}`);
    });
    dotAt(step);
    // the 64 numbers of the current step, shaded against their own largest value
    const v = s[step].vec, mx = Math.max(1e-9, ...Array.from(v, Math.abs));
    stripEl.textContent = '';
    for (let j = 0; j < v.length; j++) {
      const c = document.createElement('span'), a = (Math.abs(v[j]) / mx * 0.4).toFixed(3);
      c.style.background = signA(v[j], a);
      c.title = `${j}: ${v[j].toFixed(4)}`;
      stripEl.appendChild(c);
    }
    readEl.textContent = '';
    const l1 = document.createElement('div'); l1.className = 'big';
    const l2 = document.createElement('div');
    const pre = `Layer ${layer + 1}, ${who()}: `;
    const ln = step === 1 ? B.ln1 : B.ln2;
    if (step === 0) {
      l1.textContent = pre + `the stream comes in with size ${n2(s[0].norm)}.`;
      l2.textContent = layer === 0 ? 'That is the token\'s row of wte.weight plus the position\'s row of wpe.weight.' : 'That is what layer 1 left in the stream.';
    } else if (step === 1 || step === 4) {
      l1.textContent = pre + `layer norm turns an arrow of size ${n2(s[step - 1].norm)} into one of size ${n2(s[step].norm)}.`;
      l2.textContent = `Its 64 numbers have mean ${fmt(ln.mean, 3)} and spread ${ln.std.toFixed(3)}. Subtract the mean, divide by the spread: size ${norm(ln.z).toFixed(3)}, always √64 = 8. Then the learned gain and bias give ${n2(s[step].norm)}.`;
    } else if (step === 2 || step === 5) {
      l1.textContent = pre + `the ${step === 2 ? 'attention' : 'MLP'} branch hands back an arrow of size ${n2(s[step].norm)}.`;
      l2.textContent = step === 2 ? 'A mix of the values of the tokens it looked at, through attn.c_proj.weight.' : `Only this letter's own arrow goes in; ${B.act.filter((a) => a > 0).length} of the 256 hidden numbers come out of the GELU positive.`;
    } else {
      const before = s[step - 3].norm, added = s[step - 1].norm;
      l1.textContent = pre + `add: ${n2(before)} plus an arrow of ${n2(added)} gives a stream of size ${n2(s[step].norm)}.`;
      l2.textContent = s[step].norm < before + 0.5 * added ? 'Much less than the two sizes added up: the new arrow mostly turns the stream rather than stretching it.' : 'The new arrow mostly points the same way as the stream, so the sizes nearly add up.';
    }
    readEl.append(l1, l2);
    // the whole stream at this letter, both layers
    const sn = streamNorms(out.resid, d, pos), smx = Math.max(...sn);
    const labs = ['embed'].concat(...Array.from({ length: L }, (_, l) => [`L${l + 1} attn`, `L${l + 1} MLP`]));
    streamEl.textContent = '';
    sn.forEach((v, k) => {
      const b = document.createElement('button'); b.type = 'button'; b.className = 'bkbar';
      const inLayer = k === 0 ? -1 : Math.floor((k - 1) / 2);
      if (inLayer === layer || (k === 2 * layer && step === 0)) b.classList.add('cur');
      const box = document.createElement('span'); box.className = 'bkbar-c';
      const bar = document.createElement('span'); bar.className = 'bkbar-b'; bar.style.height = (100 * v / smx).toFixed(1) + '%';
      box.appendChild(bar);
      const lab = document.createElement('span'); lab.className = 'bkbar-l'; lab.textContent = labs[k];
      const val = document.createElement('span'); val.className = 'bkbar-v'; val.textContent = n2(v);
      b.append(val, box, lab);
      b.setAttribute('aria-label', `after ${['the embedding'].concat(...Array.from({ length: L }, (_, l) => [`layer ${l + 1} attention`, `layer ${l + 1} MLP`]))[k]}: size ${n2(v)}`);
      b.addEventListener('click', () => { stop(); if (k === 0) { layer = 0; step = 0; } else { layer = inLayer; step = (k - 1) % 2 ? 6 : 3; } recompute(); });
      streamEl.appendChild(b);
    });
    matUp(); mathUp();
  }

  // ---- ▶ play: walk through the 7 steps (hidden under reduced motion: the diagram is static, steps by tap) ----
  function stop() { if (playing) { clearTimeout(playing); playing = null; } playBtn.classList.remove('on'); playBtn.textContent = '▶ play'; }
  function tick() {
    if (step < 6) { step++; paint(); playing = setTimeout(tick, 900); }
    else if (layer < L - 1) { layer++; step = 0; recompute(); playing = setTimeout(tick, 900); }
    else stop();
  }
  playBtn.addEventListener('click', () => {
    if (playing) return stop();
    if (layer === L - 1 && step === 6) { layer = 0; step = 0; recompute(); }
    playBtn.classList.add('on'); playBtn.textContent = '❚❚ pause';
    playing = setTimeout(tick, 500);
  });
  const rm = globalThis.matchMedia ? matchMedia('(prefers-reduced-motion: reduce)') : null;
  const motion = () => { const off = reducedMotion(); playBtn.hidden = off; root.classList.toggle('still', off); if (off) stop(); };
  if (rm && rm.addEventListener) rm.addEventListener('change', motion);
  motion();

  input.addEventListener('input', load);
  $('#bk-reset').addEventListener('click', () => { stop(); typeIdx = DEFAULT.t; input.value = DEFAULT.text; layer = 0; step = 0; load(); });
  modelChip($('#bk-model'));
  TG.onModel(() => recompute());

  // ---- ▦ Numbers: the 64 numbers at every step, and the MLP's 256 hidden numbers ----
  const matUp = matUpdater('block', () => {
    const cols = [...Array(d).keys()].map(String);
    return `<p class="small">Layer ${layer + 1}, ${esc(who())}, model: ${esc(S.kind)}. One row per step; the last column is the arrow's size. Wide tables scroll sideways.</p>` +
      meq([mt('the arrow at each step', B.states.map((s) => Array.from(s.vec).concat(s.norm)), { rows: B.states.map((s, i) => `${i}. ${s.label}`), cols: cols.concat('size'), d: 2 })]) +
      meq([mt('MLP hidden, before GELU', [Array.from(B.hidden)], { cols: [...Array(4 * d).keys()].map(String) })]) +
      meq([mt('MLP hidden, after GELU', [Array.from(B.act)], { cols: [...Array(4 * d).keys()].map(String) })]);
  });

  // ---- ∑ Math: layer norm and the two adds, with this letter's numbers ----
  const mathUp = mathUpdater('block', () => {
    const s = B.states, a = B.ln1, b = B.ln2, f = (v, n) => (v < 0 ? '-' : '') + Math.abs(v).toFixed(n);
    tex($('#bk-tex'), `\\mu = ${f(a.mean, 4)} \\quad \\sigma^2 = ${a.variance.toFixed(5)} \\quad \\lVert z \\rVert = \\sqrt{64\\cdot\\tfrac{\\sigma^2}{\\sigma^2+10^{-5}}} = ${norm(a.z).toFixed(4)} \\quad \\lVert x \\rVert = ${s[0].norm.toFixed(3)} \\to \\lVert \\gamma \\odot z + \\beta \\rVert = ${s[1].norm.toFixed(3)}`);
    tex($('#bk-tex2'), `\\lVert x' \\rVert = \\lVert x + \\text{Attn} \\rVert = ${s[3].norm.toFixed(3)} \\qquad \\lVert x'' \\rVert = \\lVert x' + \\text{MLP} \\rVert = ${s[6].norm.toFixed(3)} \\qquad \\text{second layer norm: } \\mu = ${f(b.mean, 4)},\\ \\sigma = ${b.std.toFixed(4)}`);
  });

  // ---- 🐍 Python: the same block in NumPy; export picks a step ----
  PYHOOKS.block = {
    prelude: W_PRELUDE,
    inject() {
      return {
        W: pyWeights(S.params, cfg), vocab: vocab.itos.slice(), cfg: { V: cfg.V, T: cfg.T, d: cfg.d, L: cfg.L, H: cfg.H }, model: S.kind,
        name: cur.labels.slice(1).join(''), type_idx: typeIdx, pos, js_norms: streamNorms(out.resid, d, pos),
      };
    },
    apply(ex) {
      if (!ex || !Number.isInteger(ex.layer) || ex.layer < 0 || ex.layer >= L || !Number.isInteger(ex.step) || ex.step < 0 || ex.step > 6)
        return 'export needs {"layer": 0..' + (L - 1) + ', "step": 0..6}';
      stop(); layer = ex.layer; step = ex.step; recompute();
      return `showing layer ${layer + 1}, step ${step}: ${B.states[step].label} ↑`;
    },
  };

  load();
})(globalThis.TG = globalThis.TG || {});
