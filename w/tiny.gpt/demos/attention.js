// demos/attention.js: §6, the attention explorer. Pick a name, hover or tap a letter, and see how much each head of
// each layer looks back at every earlier token. The ∑ drawer shows q·k/√16 → softmax for that letter.
// TG.attnView is pure (tested in Node); the demo below it needs the DOM, ui.js, state.js and demos/tokens.js.
(function (TG) {
  'use strict';

  // The model's input for a name: the emoji, then the letters (the end "." is only ever predicted, never read).
  // Never throws: -> {ids: number[] | null, labels: string[] | null, error: string | null}
  function prepare(vocab, typeIdx, text, T) {
    const v = TG.tokenView(vocab, typeIdx, String(text).slice(0, 200), T);
    if (v.error) {
      const long = [...String(text)].length > T - 1;
      return { ids: null, labels: null, error: long ? `That's ${[...String(text)].length} characters. The model reads the emoji and at most ${T - 1} characters, so names stop at ${T - 1}.` : v.error.text };
    }
    const toks = v.tokens.slice(0, -1);
    return { ids: toks.map((t) => t.id), labels: toks.map((t) => t.s), error: null };
  }

  const run = (P, cfg, ids) => TG.forward(P, cfg, ids, { capture: true });

  // the query and key vectors of one head, recomputed from the residual stream TG.forward captured:
  // layer l reads resid[2l], layer-normed (ln_1), times the q and k columns of attn.c_attn for head h.
  function qk(P, cfg, resid, l, h) {
    const { d, H } = cfg, hs = d / H, x = resid[2 * l], t = x.length / d, p = 'h.' + l + '.';
    const lw = P[p + 'ln_1.weight'], lb = P[p + 'ln_1.bias'], W = P[p + 'attn.c_attn.weight'], B = P[p + 'attn.c_attn.bias'];
    const q = new Float64Array(t * hs), k = new Float64Array(t * hs), n = new Float64Array(d);
    for (let i = 0; i < t; i++) {
      let m = 0; for (let j = 0; j < d; j++) m += x[i * d + j]; m /= d;
      let v = 0; for (let j = 0; j < d; j++) { const c = x[i * d + j] - m; v += c * c; }
      const inv = 1 / Math.sqrt(v / d + 1e-5);
      for (let j = 0; j < d; j++) n[j] = (x[i * d + j] - m) * inv * lw[j] + lb[j];
      for (let e = 0; e < hs; e++) {
        const cq = h * hs + e, ck = d + h * hs + e;
        let sq = B[cq], sk = B[ck];
        for (let j = 0; j < d; j++) { sq += n[j] * W[j * 3 * d + cq]; sk += n[j] * W[j * 3 * d + ck]; }
        q[i * hs + e] = sq; k[i * hs + e] = sk;
      }
    }
    return { q, k, hs, t };
  }
  // for query position i: dots q_i·k_j, scores s = dots/√hs, e = exp(s − max), weights a = e / Σe, for j = 0..i
  function scores(QK, i) {
    const { q, k, hs } = QK, sc = 1 / Math.sqrt(hs), dots = [], s = [];
    for (let j = 0; j <= i; j++) { let v = 0; for (let e = 0; e < hs; e++) v += q[i * hs + e] * k[j * hs + e]; dots.push(v); s.push(v * sc); }
    const mx = Math.max(...s), e = s.map((v) => Math.exp(v - mx)), sum = e.reduce((a, b) => a + b, 0);
    return { dots, s, e, sum, a: e.map((v) => v / sum) };
  }
  // the weights of query i in layer l, head h (j = 0..i), and the whole t × t map as nested arrays
  const row = (out, l, h, i) => { const A = out.attn[l][h], t = Math.round(Math.sqrt(A.length)); return A.subarray(i * t, i * t + i + 1); };
  const matrix = (out, l, h) => { const A = out.attn[l][h], t = Math.round(Math.sqrt(A.length)); return Array.from({ length: t }, (_, i) => Array.from(A.subarray(i * t, (i + 1) * t))); };

  // DESIGN §9 risk 2: n frog names that contain "frog", validation split first, then train, in data order
  function frogNames(DATA, n = 20, typeIdx = 3, word = 'frog') {
    const pick = (rows) => rows.filter((r) => r[0] === typeIdx && r[1].includes(word)).map((r) => r[1]);
    return pick(DATA.val).concat(pick(DATA.train)).slice(0, n);
  }
  // Mean attention weight on position 0 (the emoji) from the letters of the last `word` in each name, per layer and
  // head; `uniform` is what an even spread over every earlier token would give. opts.others: instead use every letter
  // at position ≥ 4 that isn't part of the word. -> {mean: L × H, overall, uniform, n}
  function emojiMass(P, cfg, vocab, typeIdx, names, opts) {
    const word = (opts && opts.word) || 'frog', others = !!(opts && opts.others);
    const mean = Array.from({ length: cfg.L }, () => new Array(cfg.H).fill(0));
    let uni = 0, cnt = 0;
    for (const name of names) {
      const { ids } = prepare(vocab, typeIdx, name, cfg.T);
      if (!ids) continue;
      const out = run(P, cfg, ids), t = ids.length, s = 1 + name.lastIndexOf(word);
      const inWord = (i) => s > 0 && i >= s && i < s + word.length;
      const pos = [];
      for (let i = others ? 4 : s; i < (others ? t : s + word.length); i++) if (others !== inWord(i)) pos.push(i);
      for (const i of pos) {
        cnt++; uni += 1 / (i + 1);
        for (let l = 0; l < cfg.L; l++) for (let h = 0; h < cfg.H; h++) mean[l][h] += out.attn[l][h][i * t];
      }
    }
    for (const r of mean) for (let h = 0; h < r.length; h++) r[h] /= cnt;
    const overall = mean.flat().reduce((a, b) => a + b, 0) / (cfg.L * cfg.H);
    return { mean, overall, uniform: uni / cnt, n: cnt };
  }
  TG.attnView = { prepare, run, qk, scores, row, matrix, frogNames, emojiMass };

  if (typeof document === 'undefined') return;
  const { $, $$, esc, mt, meq, setup, matUpdater, mathUpdater, tex, modelChip, pyWeights, W_PRELUDE, FG, redA } = TG.ui;
  const root = $('#attention');
  if (!root) return;

  const S = TG.state, vocab = S.vocab, cfg = S.cfg, T = cfg.T, L = cfg.L, H = cfg.H, types = TG.DATA.types;
  const DEFAULT = { t: types.findIndex((x) => x.emoji === '🐸'), text: 'slender bush frog' };
  const show = (c) => (c === ' ' ? '␣' : c);
  let typeIdx = DEFAULT.t, cur = null, out = null, layer = 0, head = 0, query = 0, picked = false, pyKey = null;
  let hovered = false; // the letter was chosen by a mouse hover, not a tap, click or focus (the Try this box counts only those)

  const pickEl = $('#at-types'), input = $('#at-in'), msg = $('#at-msg'), rowEl = $('#at-row'), readEl = $('#at-out');
  const layerBtns = $('#at-layers'), headBtns = $('#at-headbtns'), mapsEl = $('#at-heads');

  types.forEach((t, i) => {
    const b = document.createElement('button');
    b.type = 'button'; b.className = 'chip emo'; b.dataset.t = i; b.textContent = t.emoji;
    b.title = t.label; b.setAttribute('aria-label', t.label);
    b.addEventListener('click', () => { typeIdx = i; load(); });
    pickEl.appendChild(b);
  });
  const chipRow = (host, n, word, onPick) => Array.from({ length: n }, (_, i) => {
    const b = document.createElement('button'); b.type = 'button'; b.className = 'chip'; b.textContent = `${word} ${i + 1}`;
    b.addEventListener('click', () => onPick(i)); host.appendChild(b); return b;
  });
  const lChips = chipRow(layerBtns, L, 'layer', (l) => { layer = l; picked = true; pyKey = null; paint(); });
  const hChips = chipRow(headBtns, H, 'head', (h) => { head = h; picked = true; pyKey = null; paint(); });

  // the 2 × 4 small maps, one per layer and head: click one to look at it
  const MAP = 84, maps = [];
  for (let l = 0; l < L; l++) for (let h = 0; h < H; h++) {
    const b = document.createElement('button'); b.type = 'button'; b.className = 'atmini';
    b.setAttribute('aria-label', `layer ${l + 1}, head ${h + 1}`);
    const cv = document.createElement('canvas'); cv.setAttribute('aria-hidden', 'true');
    const cap = document.createElement('span'); cap.className = 'atcap';
    b.append(cv, cap);
    b.addEventListener('click', () => { layer = l; head = h; picked = true; pyKey = null; paint(); });
    mapsEl.appendChild(b);
    maps.push({ l, h, b, cap, ctx: setup(cv, MAP, MAP) });
  }

  // the strongest head on the emoji for the current letter (layer 1), until the reader picks one
  function autoHead() {
    if (picked) return;
    let best = 0;
    for (let h = 1; h < H; h++) if (out.attn[0][h][query * cur.ids.length] > out.attn[0][best][query * cur.ids.length]) best = h;
    layer = 0; head = best;
  }

  function load() {
    for (const b of $$('button[data-t]', pickEl)) { const on = +b.dataset.t === typeIdx; b.classList.toggle('on', on); b.setAttribute('aria-pressed', String(on)); }
    const p = prepare(vocab, typeIdx, input.value, T);
    if (p.error) {
      msg.textContent = p.error + (cur ? ` Still showing ${cur.labels[0]} ${cur.labels.slice(1).join('')}.` : '');
      msg.classList.add('warn'); root.classList.add('stale');
      return;
    }
    msg.textContent = ''; msg.classList.remove('warn'); root.classList.remove('stale');
    cur = p; query = p.ids.length - 1; pyKey = null; hovered = false;
    recompute();
  }
  function recompute() {
    if (!cur) return;
    out = run(S.params, cfg, cur.ids);
    query = Math.min(query, cur.ids.length - 1);
    autoHead();
    buildRow(); paint();
  }

  let chips = [];
  function buildRow() {
    rowEl.textContent = '';
    chips = cur.labels.map((s, i) => {
      const b = document.createElement('button'); b.type = 'button'; b.className = 'tk attk' + (i === 0 ? ' start' : '');
      const a = document.createElement('span'); a.className = 'tk-s'; a.textContent = show(s);
      const w = document.createElement('span'); w.className = 'tk-i';
      b.append(a, w);
      b.setAttribute('aria-label', `position ${i}, ${i === 0 ? 'the prompt ' + s : s === ' ' ? 'space' : s}`);
      b.addEventListener('pointerenter', (e) => { if (e.pointerType === 'mouse') setQuery(i, true); });
      b.addEventListener('click', () => setQuery(i, false));
      b.addEventListener('focus', () => setQuery(i, false));
      b.addEventListener('keydown', (e) => {
        const k = { ArrowLeft: -1, ArrowRight: 1 }[e.key];
        if (k && chips[i + k]) { e.preventDefault(); chips[i + k].focus(); }
      });
      rowEl.appendChild(b);
      return { b, w };
    });
  }
  function setQuery(i, hover) { if (i === query && hover === hovered) return; query = i; hovered = hover; pyKey = null; autoHead(); paint(); }

  // one decimal near the Try this threshold, so the number it is judged on never rounds onto the line
  const pct = (v) => (TG.challenges && TG.challenges.nearPct(v, TG.challenges.ATT)) || (v >= 0.995 ? '100' : v < 0.005 ? '0' : (100 * v).toFixed(0));
  function paint() {
    lChips.forEach((b, i) => { b.classList.toggle('on', i === layer); b.setAttribute('aria-pressed', String(i === layer)); });
    hChips.forEach((b, i) => { b.classList.toggle('on', i === head); b.setAttribute('aria-pressed', String(i === head)); });
    const t = cur.ids.length, w = row(out, layer, head, query), mx = Math.max(...w);
    chips.forEach(({ b, w: wl }, j) => {
      const on = j <= query;
      b.classList.toggle('q', j === query); b.classList.toggle('ahead', !on); b.classList.toggle('pyhl', pyKey === j);
      b.style.background = on ? redA((0.4 * w[j] / mx).toFixed(3)) : '';
      wl.textContent = on ? pct(w[j]) + '%' : '';
    });
    // readout: who the selected letter looks at most
    const top = Array.from(w, (v, j) => [j, v]).sort((a, b) => b[1] - a[1]).slice(0, 3);
    const nm = (j) => (j === 0 ? cur.labels[0] : `"${show(cur.labels[j])}" (${j})`);
    readEl.textContent = '';
    const l1 = document.createElement('div'); l1.className = 'big';
    l1.textContent = `layer ${layer + 1}, head ${head + 1}: ${nm(query)} looks at ` + top.map(([j, v]) => `${nm(j)} ${pct(v)}%`).join(', ');
    const l2 = document.createElement('div');
    l2.textContent = query === 0 ? 'The emoji is first, so it can only look at itself.' : `On the ${cur.labels[0]} at position 0: ${pct(w[0])}%. Spread evenly over the ${query + 1} tokens up to here, each would get ${pct(1 / (query + 1))}%.`;
    readEl.append(l1, l2);
    // the small maps
    for (const m of maps) {
      const c = m.ctx, A = out.attn[m.l][m.h], cs = MAP / t;
      let amx = 1e-9; for (let k = t; k < A.length; k++) amx = Math.max(amx, A[k]); // row 0 is always 100%: leave it out of the scale
      c.clearRect(0, 0, MAP, MAP); c.fillStyle = '#fff'; c.fillRect(0, 0, MAP, MAP);
      for (let i = 0; i < t; i++) for (let j = 0; j <= i; j++) {
        c.fillStyle = redA((0.4 * Math.min(1, A[i * t + j] / amx)).toFixed(3));
        c.fillRect(j * cs, i * cs, Math.ceil(cs), Math.ceil(cs));
      }
      c.strokeStyle = FG; c.lineWidth = 1; c.strokeRect(0.5, query * cs + 0.5, (query + 1) * cs - 1, Math.max(1, cs - 1));
      m.b.classList.toggle('on', m.l === layer && m.h === head);
      m.b.setAttribute('aria-pressed', String(m.l === layer && m.h === head));
      m.cap.textContent = `L${m.l + 1} H${m.h + 1}\n${cur.labels[0]} ${pct(A[query * t])}%`;
    }
    if (TG.challenges) TG.challenges.report('attention', { pos: query, label: cur.labels[query], layer, head, w: w[0], hover: hovered });
    matUp(); mathUp();
  }

  input.addEventListener('input', load);
  $('#at-reset').addEventListener('click', () => { typeIdx = DEFAULT.t; input.value = DEFAULT.text; picked = false; load(); });
  modelChip($('#at-model'));
  TG.onModel(() => recompute());

  // ---- ▦ Numbers: the selected head's whole map, and q, k for the selected letter ----
  const labs = () => cur.labels.map((s) => esc(show(s)));
  const matUp = matUpdater('attention', () => {
    const QK = qk(S.params, cfg, out.resid, layer, head), hs = QK.hs;
    const qv = Array.from(QK.q.subarray(query * hs, (query + 1) * hs));
    const K = Array.from({ length: query + 1 }, (_, j) => Array.from(QK.k.subarray(j * hs, (j + 1) * hs)));
    return meq([mt(`attention weights, layer ${layer + 1} head ${head + 1}`, matrix(out, layer, head), { rows: labs(), cols: labs(), d: 2 })]) +
      `<p class="small">Row = the letter that looks (the query), column = the token it looks at. Each row sums to 1, and everything right of the diagonal is 0: a letter never sees what comes after it.</p>` +
      meq([mt(`q for ${esc(show(cur.labels[query]))} (${query})`, [qv], { cols: [...Array(hs).keys()].map(String) })]) +
      meq([mt('k for every token up to it', K, { rows: labs().slice(0, query + 1), cols: [...Array(hs).keys()].map(String) })]) +
      `<p class="small">Model: ${esc(S.kind)}. Wide tables scroll sideways.</p>`;
  });

  // ---- ∑ Math: q·k/√16 → softmax for the selected letter ----
  const tl = (s, j) => (j === 0 ? '\\langle\\text{' + types[typeIdx].label + '}\\rangle' : s === ' ' ? '\\text{(space)}' : '\\texttt{' + s.replace(/'/g, "\\text{'}").replace(/-/g, '\\text{-}') + '}');
  const mathUp = mathUpdater('attention', () => {
    const QK = qk(S.params, cfg, out.resid, layer, head), r = scores(QK, query), f = (v, n) => (v < 0 ? '-' : '') + Math.abs(v).toFixed(n);
    let s = `\\begin{array}{r l r r r r}\\text{key } j & & q_i\\cdot k_j & s_{ij} = q_i\\cdot k_j/4 & e^{\\,s_{ij}-m} & a_{ij} \\\\ \\hline `;
    for (let j = 0; j <= query; j++) s += `${j} & ${tl(cur.labels[j], j)} & ${f(r.dots[j], 3)} & ${f(r.s[j], 3)} & ${f(r.e[j], 4)} & ${r.a[j].toFixed(4)} \\\\ `;
    s += `\\hline & & & & ${r.sum.toFixed(4)} & 1 \\end{array}`;
    tex($('#at-tex'), `i = ${query}\\ (${tl(cur.labels[query], query)}),\\quad \\text{layer } ${layer + 1},\\ \\text{head } ${head + 1},\\quad m = \\max_j s_{ij} = ${f(Math.max(...r.s), 3)}`);
    tex($('#at-tex2'), s);
  });

  // ---- 🐍 Python: the same attention map in NumPy; export highlights a cell ----
  PYHOOKS.attention = {
    prelude: W_PRELUDE,
    inject() {
      return {
        W: pyWeights(S.params, cfg), vocab: vocab.itos.slice(), cfg: { V: cfg.V, T: cfg.T, d: cfg.d, L: cfg.L, H: cfg.H }, model: S.kind,
        name: cur.labels.slice(1).join(''), type_idx: typeIdx, layer, head, js_att: matrix(out, layer, head),
      };
    },
    apply(ex) {
      const ok = (v, n) => Number.isInteger(v) && v >= 0 && v < n;
      const t = cur.ids.length;
      if (!ex || !ok(ex.layer, L) || !ok(ex.head, H) || !ok(ex.query, t) || !ok(ex.key, t) || ex.key > ex.query)
        return 'export needs {"layer", "head", "query", "key"} with key ≤ query, counted from 0';
      layer = ex.layer; head = ex.head; query = ex.query; pyKey = ex.key; picked = true; paint();
      return `highlighted layer ${layer + 1}, head ${head + 1}: ${show(cur.labels[query])} → ${show(cur.labels[pyKey])} ↑`;
    },
  };

  load();
})(globalThis.TG = globalThis.TG || {});
