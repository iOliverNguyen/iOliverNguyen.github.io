// demos/bigram.js: §3, counting pairs. A 38 × 38 heatmap of "which token follows which" in the training names,
// Generate (samples from the raw counts) and the validation loss of the smoothed counts.
// TG.bigram is pure (tested in Node); the demo below it needs the DOM, ui.js and state.js.
(function (TG) {
  'use strict';

  // the tokens of one name without padding: [type, chars…, 0]
  function seq(vocab, typeIdx, name, T) {
    const row = TG.encodeRow(vocab, typeIdx, name, T);
    let n = 0; while (n < row.length && row[n] >= 0) n++;
    return row.subarray(0, n);
  }
  // C[a * V + b] = how often token b follows token a in rows ([typeIdx, name] pairs)
  function count(vocab, rows, T) {
    const V = vocab.V, C = new Float64Array(V * V);
    for (const [t, name] of rows) {
      const s = seq(vocab, t, name, T);
      for (let i = 0; i + 1 < s.length; i++) C[s[i] * V + s[i + 1]]++;
    }
    return C;
  }
  function rowSum(C, V, a) { let s = 0; for (let b = 0; b < V; b++) s += C[a * V + b]; return s; }
  // add-one (Laplace) smoothing: every pair gets one imaginary extra sighting, so no probability is 0
  function prob(C, V, a, b, alpha = 1) { return (C[a * V + b] + alpha) / (rowSum(C, V, a) + alpha * V); }
  // mean surprise −log p over every predicted token of rows (each letter and the end), like the GPT's loss
  function valLoss(C, vocab, rows, T, alpha = 1) {
    const V = vocab.V, sums = new Float64Array(V);
    for (let a = 0; a < V; a++) sums[a] = rowSum(C, V, a);
    let tot = 0, n = 0;
    for (const [t, name] of rows) {
      const s = seq(vocab, t, name, T);
      for (let i = 0; i + 1 < s.length; i++) {
        tot -= Math.log((C[s[i] * V + s[i + 1]] + alpha) / (sums[s[i]] + alpha * V));
        n++;
      }
    }
    return { loss: n ? tot / n : 0, n };
  }
  // one name for a type, drawn from the raw counts (no smoothing), at most T - 1 characters
  function sample(C, vocab, typeIdx, r, T) {
    const V = vocab.V;
    let a = 1 + typeIdx, out = '';
    for (let len = 0; len < T - 1; len++) {
      const tot = rowSum(C, V, a);
      if (!tot) break;
      let u = r() * tot, b = 0;
      for (; b < V - 1; b++) { u -= C[a * V + b]; if (u < 0 && C[a * V + b] > 0) break; }
      if (b === 0) break;
      out += vocab.itos[b]; a = b;
    }
    return out;
  }
  TG.bigram = { seq, count, rowSum, prob, valLoss, sample };

  if (typeof document === 'undefined') return;
  const { $, RED, FG, MUTED, LINE, redA, fgA, int, esc, mt, meq, setup, matUpdater, mathUpdater, tex } = TG.ui;
  const root = $('#bigram');
  if (!root) return;

  const S = TG.state, vocab = S.vocab, T = S.cfg.T, V = vocab.V, nT = vocab.nTypes, types = TG.DATA.types;
  const C = count(vocab, TG.DATA.train, T);
  const VAL = valLoss(C, vocab, TG.DATA.val, T);
  const sums = Array.from({ length: V }, (_, a) => rowSum(C, V, a));
  let max = 0; for (const v of C) max = Math.max(max, v);
  const lab = (i) => (vocab.itos[i] === ' ' ? '␣' : vocab.itos[i]);
  const say = (i) => (i === 0 ? 'the end (.)' : i <= nT ? vocab.itos[i] : vocab.itos[i] === ' ' ? 'a space (␣)' : `"${vocab.itos[i]}"`);
  const argmax = (a) => { let best = 0; for (let b = 1; b < V; b++) if (C[a * V + b] > C[a * V + best]) best = b; return best; };

  const FROG = 1 + types.findIndex((t) => t.emoji === '🐸');
  const DEF = { a: FROG, b: argmax(FROG) };
  let sel = { ...DEF }, hover = null, gen = 0;

  // ---- the heatmap ----
  const cv = $('#bg-cv'), M = 22, CS = 13, W = M + V * CS + 2;
  const ctx = setup(cv, W, W);
  // log scale, capped at the style guide's 0.4; zero counts are not drawn at all (white)
  const shade = (c) => 0.04 + 0.36 * Math.log1p(c) / Math.log1p(max);
  function draw() {
    const c = ctx;
    c.clearRect(0, 0, W, W);
    c.fillStyle = '#fff'; c.fillRect(M, M, V * CS, V * CS);
    for (let a = 0; a < V; a++) for (let b = 0; b < V; b++) {
      const n = C[a * V + b];
      if (!n) continue;
      c.fillStyle = redA(shade(n).toFixed(3));
      c.fillRect(M + b * CS, M + a * CS, CS, CS);
    }
    // group rules: end | prompts | characters
    c.strokeStyle = LINE; c.lineWidth = 1;
    for (const k of [1, 1 + nT]) {
      c.beginPath(); c.moveTo(M + k * CS + 0.5, M); c.lineTo(M + k * CS + 0.5, M + V * CS); c.stroke();
      c.beginPath(); c.moveTo(M, M + k * CS + 0.5); c.lineTo(M + V * CS, M + k * CS + 0.5); c.stroke();
    }
    c.strokeRect(M + 0.5, M + 0.5, V * CS - 1, V * CS - 1);
    // labels
    c.textAlign = 'center'; c.textBaseline = 'middle';
    for (let i = 0; i < V; i++) {
      const emo = i >= 1 && i <= nT;
      c.font = (emo ? '9px' : '10px') + ' JetBrains Mono, monospace';
      const on = (i === sel.a), onc = (i === sel.b);
      c.fillStyle = on ? RED : MUTED; c.fillText(lab(i), M / 2, M + i * CS + CS / 2 + 0.5);
      c.fillStyle = onc ? RED : MUTED; c.fillText(lab(i), M + i * CS + CS / 2, M / 2 + 0.5);
    }
    // the selected row, the selected cell, the hovered cell
    c.strokeStyle = FG; c.lineWidth = 1;
    c.strokeRect(M + 0.5, M + sel.a * CS + 0.5, V * CS - 1, CS - 1);
    c.lineWidth = 2; c.strokeRect(M + sel.b * CS + 1, M + sel.a * CS + 1, CS - 2, CS - 2);
    if (hover && (hover.a !== sel.a || hover.b !== sel.b)) {
      c.lineWidth = 1.5; c.strokeStyle = fgA(0.75); c.strokeRect(M + hover.b * CS + 0.75, M + hover.a * CS + 0.75, CS - 1.5, CS - 1.5);
    }
  }
  function cellAt(e) {
    const r = cv.getBoundingClientRect();
    const x = (e.clientX - r.left) * W / r.width - M, y = (e.clientY - r.top) * W / r.height - M;
    const a = Math.floor(y / CS), b = Math.floor(x / CS);
    return a >= 0 && a < V && b >= 0 && b < V ? { a, b } : null;
  }
  cv.addEventListener('pointermove', (e) => { const h = cellAt(e); if (JSON.stringify(h) !== JSON.stringify(hover)) { hover = h; draw(); readout(); } });
  cv.addEventListener('pointerleave', () => { if (hover) { hover = null; draw(); readout(); } });
  cv.addEventListener('pointerdown', (e) => { const h = cellAt(e); if (h) { sel = h; hover = e.pointerType === 'mouse' ? h : null; update(); } });
  cv.addEventListener('keydown', (e) => {
    const d = { ArrowUp: [-1, 0], ArrowDown: [1, 0], ArrowLeft: [0, -1], ArrowRight: [0, 1] }[e.key];
    if (!d) return;
    e.preventDefault();
    sel = { a: (sel.a + d[0] + V) % V, b: (sel.b + d[1] + V) % V }; hover = null; update();
  });

  // ---- readout: the hovered (or selected) cell, and the top next tokens of its row ----
  const out = $('#bg-out');
  function readout() {
    const { a, b } = hover || sel, n = C[a * V + b], tot = sums[a];
    out.textContent = '';
    const line = (cls) => { const d = document.createElement('div'); if (cls) d.className = cls; out.appendChild(d); return d; };
    if (a === 0) { line().textContent = 'Row "." is empty: nothing comes after the end of a name.'; return; }
    const l1 = line('big');
    l1.textContent = `after ${say(a)} comes ${say(b)}: ${int(n)} of ${int(tot)} times`;
    if (b >= 1 && b <= nT) line().textContent = 'An emoji only ever comes first, so its column is empty.';
    const p = prob(C, V, a, b);
    line().textContent = `p = (${int(n)} + 1) / (${int(tot)} + ${V}) = ${p.toFixed(3)} · surprise −log p = ${(-Math.log(p)).toFixed(2)}`;
    const top = Array.from({ length: V }, (_, j) => j).filter((j) => C[a * V + j] > 0).sort((x, y) => C[a * V + y] - C[a * V + x]).slice(0, 6);
    const bars = line('bgtop');
    const h = document.createElement('span'); h.className = 'lbl'; h.textContent = `most likely after ${lab(a)}:`;
    bars.appendChild(h);
    for (const j of top) {
      const s = document.createElement('span'); s.className = 'bgbar';
      const bar = document.createElement('span'); bar.className = 'dsbar'; bar.style.width = Math.max(2, 60 * C[a * V + j] / tot) + 'px';
      const t = document.createElement('span'); t.textContent = `${lab(j)} ${Math.round(100 * C[a * V + j] / tot)}%`;
      s.append(bar, t); bars.appendChild(s);
    }
  }

  // ---- Generate: one name per type from the counts ----
  const genEl = $('#bg-gen');
  function generate() {
    const r = TG.rng(500 + gen);
    genEl.textContent = '';
    types.forEach((t, i) => {
      const d = document.createElement('div');
      const e = document.createElement('span'); e.className = 'bge'; e.textContent = t.emoji;
      const n = document.createElement('span'); n.textContent = sample(C, vocab, i, r, T) || '(empty)';
      d.append(e, n); genEl.appendChild(d);
    });
  }
  $('#bg-generate').addEventListener('click', () => { gen++; generate(); });
  $('#bg-reset').addEventListener('click', () => { sel = { ...DEF }; hover = null; gen = 0; generate(); update(); });
  $('#bg-loss').textContent = VAL.loss.toFixed(2);
  $('#bg-uniform').textContent = Math.log(V).toFixed(2);

  function update() { draw(); readout(); matUp(); mathUp(); }

  // ---- ▦ Numbers: the selected row as counts and probabilities ----
  const matUp = matUpdater('bigram', () => {
    const a = sel.a, js = Array.from({ length: V }, (_, j) => j).filter((j) => j === 0 || j > nT);
    const cols = js.map((j) => esc(lab(j)));
    return meq([mt(`counts N after ${esc(lab(a))}`, [js.map((j) => C[a * V + j])], { cols, d: 0 })]) +
      meq([mt(`p(next | ${esc(lab(a))}), smoothed`, [js.map((j) => prob(C, V, a, j))], { cols, d: 3 })]) +
      `<p class="small">The ${nT} emoji columns are left out: their counts are always 0. Row total ${int(sums[a])}; tap another row of the heatmap to see it here. Wide tables scroll sideways.</p>`;
  });

  // ---- ∑ Math: the probability of the selected cell and the loss ----
  const mathUp = mathUpdater('bigram', () => {
    const { a, b } = sel, n = C[a * V + b], p = prob(C, V, a, b);
    const tl = (i) => (i === 0 ? '\\texttt{.}' : i <= nT ? '\\langle\\text{' + types[i - 1].label + '}\\rangle' : vocab.itos[i] === ' ' ? '\\text{(space)}' : '\\texttt{' + vocab.itos[i].replace(/'/g, "\\text{'}").replace(/-/g, '\\text{-}') + '}');
    tex($('#bg-tex'), `p(${tl(b)} \\mid ${tl(a)}) = \\frac{${n} + 1}{${sums[a]} + ${V}} = ${p.toFixed(4)} \\qquad -\\log p = ${(-Math.log(p)).toFixed(3)}`);
    tex($('#bg-tex2'), `L_{\\text{val}} = \\frac{1}{${VAL.n}} \\sum_{i} -\\log p(x_{i+1} \\mid x_i) = ${VAL.loss.toFixed(4)} \\qquad \\log ${V} = ${Math.log(V).toFixed(4)}`);
  });

  // ---- 🐍 Python: the same counts and the same loss in NumPy ----
  PYHOOKS.bigram = {
    inject() {
      const rows = (list) => list.map((r) => [r[0], r[1]]);
      return { vocab: vocab.itos.slice(), train: rows(TG.DATA.train), val: rows(TG.DATA.val), js_val_loss: VAL.loss, T };
    },
  };

  generate(); update();
})(globalThis.TG = globalThis.TG || {});
