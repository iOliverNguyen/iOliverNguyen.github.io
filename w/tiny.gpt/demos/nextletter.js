// demos/nextletter.js: §8, scoring the guess. The model's probabilities for the next token after any prefix of a
// name, as a keyboard of bars; tap a key to see its surprise −log p, and the true next token is marked.
// TG.nextView is pure (tested in Node). TG.nextView.keys (the keyboard) needs the DOM and is shared with §10.
// The demo needs the DOM, ui.js, state.js, demos/tokens.js, demos/attention.js and demos/bigram.js.
(function (TG) {
  'use strict';

  // The model's input for a name: the emoji, then the letters. An empty name is fine here (just the emoji).
  // Never throws: -> {ids, labels, error}
  function prepare(vocab, typeIdx, text, T) {
    if (String(text) === '') return { ids: [1 + typeIdx], labels: [vocab.itos[1 + typeIdx]], error: null };
    return TG.attnView.prepare(vocab, typeIdx, text, T);
  }
  // softmax over one row of logits at offset o, all V tokens, temperature 1: the distribution the loss scores
  function softmax(logits, o, V) {
    const p = new Float64Array(V);
    let mx = -Infinity; for (let j = 0; j < V; j++) mx = Math.max(mx, logits[o + j]);
    let s = 0; for (let j = 0; j < V; j++) { p[j] = Math.exp(logits[o + j] - mx); s += p[j]; }
    for (let j = 0; j < V; j++) p[j] /= s;
    return p;
  }
  // One forward pass over ids; for every position i, the probabilities of the token after it, the real next token
  // (ids[i + 1], or the end "." after the last one) and its surprise −log p. mean = the name's loss (TG.rowLoss).
  function view(P, cfg, ids) {
    const { logits } = TG.forward(P, cfg, ids), V = cfg.V;
    const probs = [], target = [], surprise = [];
    for (let i = 0; i < ids.length; i++) {
      const p = softmax(logits, i * V, V), tg = i + 1 < ids.length ? ids[i + 1] : 0;
      probs.push(p); target.push(tg); surprise.push(-Math.log(p[tg]));
    }
    return { logits, probs, target, surprise, mean: surprise.reduce((a, b) => a + b, 0) / surprise.length };
  }
  // the sum of −log p and the count over rows[start, end) ([typeIdx, name] pairs): the same targets as TG.batchLoss
  // (every letter and the end), so the page can add it up in small slices without blocking
  function lossSlice(P, cfg, vocab, rows, start, end) {
    let sum = 0, n = 0;
    for (let i = start; i < Math.min(end, rows.length); i++) {
      const [t, name] = rows[i], row = TG.encodeRow(vocab, t, name, cfg.T);
      let k = 0; while (k + 1 < row.length && row[k + 1] >= 0) k++;
      sum += TG.rowLoss(P, cfg, row) * k; n += k;
    }
    return { sum, n };
  }
  // the order of the keys: the characters in vocabulary order, then the end "."
  const keyOrder = (vocab) => { const o = []; for (let i = vocab.nTypes + 1; i < vocab.V; i++) o.push(i); o.push(0); return o; };
  TG.nextView = { prepare, softmax, view, lossSlice, keyOrder };

  if (typeof document === 'undefined') return;
  const { $, $$, esc, mt, meq, matUpdater, mathUpdater, tex, modelChip, pyWeights, W_PRELUDE, redA } = TG.ui;

  // ---- the keyboard of bars: one key per token the model can write next; onPick(id) on tap ----
  const keyLabel = (vocab, i) => (i === 0 ? 'end' : vocab.itos[i] === ' ' ? '␣' : vocab.itos[i]);
  const keyName = (vocab, i) => (i === 0 ? 'the end' : vocab.itos[i] === ' ' ? 'space' : vocab.itos[i]);
  TG.nextView.keys = function (host, vocab, onPick) {
    host.classList.add('pkeys');
    const order = keyOrder(vocab), keys = new Map();
    for (const i of order) {
      const b = document.createElement('button'); b.type = 'button'; b.className = 'pkey' + (i === 0 ? ' pend' : '');
      const s = document.createElement('span'); s.className = 'pk-s'; s.textContent = keyLabel(vocab, i);
      const bar = document.createElement('span'); bar.className = 'pk-bar'; const fill = document.createElement('span'); bar.appendChild(fill);
      const v = document.createElement('span'); v.className = 'pk-v';
      b.append(s, bar, v);
      b.addEventListener('click', () => onPick(i));
      host.appendChild(b);
      keys.set(i, { b, fill, v });
    }
    // one decimal near the Try this threshold (more than 99% sure), so 99.2% never shows as 99%
    const pct = (p) => (TG.challenges && TG.challenges.nearPct(p, TG.challenges.SURE)) || (p >= 0.995 ? '100' : p >= 0.095 ? (100 * p).toFixed(0) : p >= 0.0005 ? (100 * p).toFixed(1) : '0');
    // probs: per token id; opts.mark: the real next id; opts.sel: the picked id; opts.disabled: Set of ids
    return function update(probs, opts) {
      opts = opts || {};
      for (const i of order) {
        const k = keys.get(i), p = probs[i];
        k.fill.style.width = (100 * p).toFixed(1) + '%';
        k.v.textContent = pct(p) + '%';
        k.b.classList.toggle('mark', opts.mark === i);
        k.b.classList.toggle('sel', opts.sel === i);
        k.b.disabled = !!(opts.disabled && opts.disabled.has(i));
        k.b.title = `${keyName(vocab, i)}: p = ${p.toFixed(4)}, surprise −log p = ${(-Math.log(p)).toFixed(3)}`;
        k.b.setAttribute('aria-label', `${keyName(vocab, i)}, ${pct(p)}%${opts.mark === i ? ', the real next one' : ''}`);
      }
    };
  };

  const root = $('#nextletter');
  if (!root) return;

  const S = TG.state, vocab = S.vocab, cfg = S.cfg, T = cfg.T, V = cfg.V, nT = vocab.nTypes, types = TG.DATA.types;
  const DEFAULT = { t: types.findIndex((x) => x.emoji === '🐸'), text: 'slender bush frog', cut: 14 };
  const show = (c) => (c === ' ' ? '␣' : c);
  let typeIdx = DEFAULT.t, cur = null, R = null, cut = DEFAULT.cut, pick = null, pyCut = null;

  const pickEl = $('#nl-types'), input = $('#nl-in'), msg = $('#nl-msg'), rowEl = $('#nl-row'), readEl = $('#nl-out');
  const prefEl = $('#nl-prefix');
  const update = TG.nextView.keys($('#nl-keys'), vocab, (i) => { pick = i; paint(); });

  types.forEach((t, i) => {
    const b = document.createElement('button');
    b.type = 'button'; b.className = 'chip emo'; b.dataset.t = i; b.textContent = t.emoji;
    b.title = t.label; b.setAttribute('aria-label', t.label);
    b.addEventListener('click', () => { typeIdx = i; load(); });
    pickEl.appendChild(b);
  });

  // toEnd: guess the end of the typed text (the reader is typing); the cut moves only once the text is valid
  function load(toEnd) {
    for (const b of $$('button[data-t]', pickEl)) { const on = +b.dataset.t === typeIdx; b.classList.toggle('on', on); b.setAttribute('aria-pressed', String(on)); }
    const p = prepare(vocab, typeIdx, input.value, T);
    if (p.error) {
      msg.textContent = p.error + (cur ? ` Still showing ${cur.labels[0]} ${cur.labels.slice(1).join('') || '(just the emoji)'}.` : '');
      msg.classList.add('warn'); root.classList.add('stale');
      return;
    }
    msg.textContent = ''; msg.classList.remove('warn'); root.classList.remove('stale');
    cur = p; cut = toEnd ? p.ids.length : Math.min(cut, p.ids.length); pick = null; pyCut = null;
    recompute();
  }
  function recompute() {
    if (!cur) return;
    R = view(S.params, cfg, cur.ids);
    buildRow(); paint();
  }

  // the name as chips, plus the end: tap a chip to guess it from everything before it
  let chips = [];
  function buildRow() {
    rowEl.textContent = '';
    const labels = cur.labels.concat('.');
    chips = labels.map((s, i) => {
      const b = document.createElement('button'); b.type = 'button';
      b.className = 'tk attk' + (i === 0 ? ' start' : i === labels.length - 1 ? ' end' : '');
      const a = document.createElement('span'); a.className = 'tk-s'; a.textContent = i === labels.length - 1 ? 'end' : show(s);
      const w = document.createElement('span'); w.className = 'tk-i';
      b.append(a, w);
      if (i === 0) { b.disabled = true; b.title = 'the prompt: the model never guesses it'; }
      else {
        b.setAttribute('aria-label', `guess ${i === labels.length - 1 ? 'the end' : s === ' ' ? 'the space' : s} from what comes before it`);
        b.addEventListener('click', () => { cut = i; pick = null; pyCut = null; paint(); });
        b.addEventListener('keydown', (e) => {
          const k = { ArrowLeft: -1, ArrowRight: 1 }[e.key];
          if (k && chips[i + k] && !chips[i + k].disabled) { e.preventDefault(); chips[i + k].focus(); chips[i + k].click(); }
        });
      }
      rowEl.appendChild(b);
      return { b, w };
    });
  }

  const say = (i) => (i === 0 ? 'the end' : vocab.itos[i] === ' ' ? 'a space' : `"${vocab.itos[i]}"`);
  const pc = (p) => ((TG.challenges && TG.challenges.nearPct(p, TG.challenges.SURE)) || (p >= 0.9995 ? '100' : (100 * p).toFixed(p >= 0.1 ? 0 : p >= 0.001 ? 1 : 2))) + '%';
  function paint() {
    const i = cut - 1, p = R.probs[i], tg = R.target[i], smx = Math.max(1e-9, ...R.surprise);
    chips.forEach(({ b, w }, j) => {
      b.classList.toggle('q', j === cut); b.classList.toggle('ahead', j > cut); b.classList.toggle('pyhl', j === pyCut);
      b.setAttribute('aria-pressed', String(j === cut));
      w.textContent = j === 0 ? '' : R.surprise[j - 1].toFixed(1);
      const a = R.surprise[j - 1] / smx * 0.4;
      b.style.background = j === 0 ? '' : redA(a.toFixed(3));
    });
    prefEl.textContent = cur.labels[0] + ' ' + cur.labels.slice(1, cut).join('');
    update(p, { mark: pick != null ? tg : null, sel: pick });
    if (TG.challenges) { let k = 0; for (let j = 1; j < V; j++) if (p[j] > p[k]) k = j; TG.challenges.report('nextletter', { top: p[k], tok: k === 0 ? 'the end' : vocab.itos[k], prefix: prefEl.textContent }); }
    readEl.textContent = '';
    const l1 = document.createElement('div'); l1.className = 'big';
    const l2 = document.createElement('div');
    if (pick == null) {
      const top = keyOrder(vocab).sort((a, b) => p[b] - p[a]).slice(0, 3);
      l1.textContent = 'Its top guesses: ' + top.map((k) => `${say(k)} ${pc(p[k])}`).join(', ') + '.';
      l2.textContent = 'Which one really comes next? Tap it to see how surprised the model is.';
    } else if (pick === tg) {
      l1.textContent = `Right: ${say(tg)} really comes next. The model gave it ${pc(p[tg])}, so its surprise is −log ${p[tg].toFixed(3)} = ${R.surprise[i].toFixed(2)}.`;
      l2.textContent = `Over the whole name, the surprise of every real next token averages ${R.mean.toFixed(2)}: that's this name's loss.`;
    } else {
      l1.textContent = `If the next one were ${say(pick)} (${pc(p[pick])}), the surprise would be ${(-Math.log(p[pick])).toFixed(2)}.`;
      l2.textContent = `In this name it's ${say(tg)}, marked with a dashed line: ${pc(p[tg])}, surprise ${R.surprise[i].toFixed(2)}.`;
    }
    readEl.append(l1, l2);
    matUp(); mathUp();
  }

  input.addEventListener('input', () => load(true));
  $('#nl-reset').addEventListener('click', () => { typeIdx = DEFAULT.t; input.value = DEFAULT.text; cut = DEFAULT.cut; load(); });
  modelChip($('#nl-model'));

  // ---- the validation loss of the active model, added up in small slices (the page stays responsive) ----
  const lossCache = new WeakMap(), bigramC = TG.bigram.count(vocab, TG.DATA.train, T);
  const BIGRAM = TG.bigram.valLoss(bigramC, vocab, TG.DATA.val, T).loss;
  let lossJob = 0;
  function valLoss() {
    const P = S.params, kind = S.kind, job = ++lossJob, gptEl = $('#nl-gpt');
    $('#nl-kind').textContent = kind;
    if (lossCache.has(P)) { gptEl.textContent = lossCache.get(P).toFixed(2); return; }
    gptEl.textContent = '…';
    const rows = TG.DATA.val;
    let i = 0, sum = 0, n = 0;
    const next = () => {
      if (job !== lossJob) return;
      const t0 = performance.now();
      while (i < rows.length && performance.now() - t0 < 8) { const r = lossSlice(P, cfg, vocab, rows, i, i + 5); sum += r.sum; n += r.n; i += 5; }
      if (i < rows.length) return setTimeout(next, 0);
      lossCache.set(P, sum / n); gptEl.textContent = (sum / n).toFixed(2); mathUp();
    };
    setTimeout(next, 0);
  }
  $('#nl-bigram').textContent = BIGRAM.toFixed(2);
  $('#nl-uniform').textContent = Math.log(V).toFixed(2);
  TG.onModel(() => { recompute(); valLoss(); });

  // ---- ▦ Numbers: the logits and the probabilities after the prefix ----
  const matUp = matUpdater('nextletter', () => {
    const i = cut - 1, ord = keyOrder(vocab), cols = ord.map((k) => esc(k === 0 ? '.' : show(vocab.itos[k])));
    let emo = 0; for (let k = 1; k <= nT; k++) emo += R.probs[i][k];
    return `<p class="small">After ${esc(prefEl.textContent)} (model: ${esc(S.kind)}). Wide tables scroll sideways.</p>` +
      meq([mt('logits z', [ord.map((k) => R.logits[i * V + k])], { cols })]) + meq(['softmax →']) +
      meq([mt('p = softmax(z)', [ord.map((k) => R.probs[i][k])], { cols, d: 3 })]) +
      `<p class="small">The ${nT} emoji share the remaining ${(100 * emo).toFixed(3)}%: the model learned that an emoji never comes after a letter.</p>` +
      meq([mt('surprise −log p of each real next token', [R.surprise], { cols: R.target.map((k) => esc(k === 0 ? 'end' : show(vocab.itos[k]))), d: 2 })]) +
      `<p class="small">Their average, ${R.mean.toFixed(4)}, is this name's loss.</p>`;
  });

  // ---- ∑ Math: softmax, the surprise, and the average ----
  const tl = (k) => (k === 0 ? '\\texttt{.}' : vocab.itos[k] === ' ' ? '\\text{(space)}' : '\\texttt{' + vocab.itos[k].replace(/'/g, "\\text{'}").replace(/-/g, '\\text{-}') + '}');
  const mathUp = mathUpdater('nextletter', () => {
    const i = cut - 1, tg = R.target[i], z = R.logits, o = i * V;
    let mx = -Infinity; for (let k = 0; k < V; k++) mx = Math.max(mx, z[o + k]);
    let s = 0; for (let k = 0; k < V; k++) s += Math.exp(z[o + k] - mx);
    tex($('#nl-tex'), `p(${tl(tg)}) = \\frac{e^{\\,z_{${tl(tg)}} - m}}{\\sum_k e^{\\,z_k - m}} = \\frac{e^{\\,${z[o + tg].toFixed(3)} - ${mx.toFixed(3)}}}{${s.toFixed(4)}} = ${R.probs[i][tg].toFixed(4)} \\qquad -\\log p = ${R.surprise[i].toFixed(4)}`);
    const gl = lossCache.get(S.params);
    tex($('#nl-tex2'), `L_{\\text{name}} = \\frac{1}{${R.surprise.length}}\\sum_i -\\log p_i = ${R.mean.toFixed(4)}` + (gl != null ? ` \\qquad L_{\\text{val}} = ${gl.toFixed(4)}\\ \\text{(${S.kind})}` : ''));
  });

  // ---- 🐍 Python: the forward pass in NumPy, the same probabilities and surprises; export picks a letter ----
  PYHOOKS.nextletter = {
    prelude: W_PRELUDE,
    inject() {
      return {
        W: pyWeights(S.params, cfg), vocab: vocab.itos.slice(), cfg: { V: cfg.V, T: cfg.T, d: cfg.d, L: cfg.L, H: cfg.H }, model: S.kind,
        name: cur.labels.slice(1).join(''), type_idx: typeIdx, cut, js_probs: Array.from(R.probs[cut - 1]), js_loss: R.mean,
      };
    },
    apply(ex) {
      const n = cur.ids.length;
      if (!ex || !Number.isInteger(ex.cut) || ex.cut < 1 || ex.cut > n) return `export needs {"cut": 1..${n}}: the position of the token to guess`;
      cut = ex.cut; pyCut = ex.cut; pick = R.target[cut - 1]; paint();
      return `showing the guess for position ${cut}, ${say(R.target[cut - 1])} ↑`;
    },
  };

  load(); valLoss();
})(globalThis.TG = globalThis.TG || {});
