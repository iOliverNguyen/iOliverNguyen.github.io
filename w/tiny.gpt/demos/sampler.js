// demos/sampler.js: §10, steering it. Pick an emoji, set the temperature, Generate; or be the sampler yourself:
// tap any key of the probability bar to append that letter, and write a name together with the model.
// TG.samplerView is pure (tested in Node) and never throws on reader input. The demo below it needs the DOM, ui.js,
// state.js, demos/tokens.js, demos/attention.js and demos/nextletter.js (for the keyboard of bars).
(function (TG) {
  'use strict';

  const TMIN = 0.1, TMAX = 2, TDEF = 0.8;
  const clampTemp = (t) => (Number.isFinite(+t) ? Math.min(TMAX, Math.max(TMIN, +t)) : TDEF);

  // A name the reader is writing with the model: the emoji, then the letters. An empty name is fine (just the emoji).
  // -> {ids, error, full}: full when the name has T − 1 = 25 letters, the most the model can hold.
  function prepare(vocab, cfg, typeIdx, text) {
    const s = String(text);
    if (s === '') return { ids: [1 + typeIdx], error: null, full: false };
    const p = TG.attnView.prepare(vocab, typeIdx, s, cfg.T);
    if (p.error) return { ids: null, error: p.error, full: false };
    return { ids: p.ids, error: null, full: p.ids.length >= cfg.T };
  }
  // the probabilities the sampler draws the next token from: emoji masked, temperature applied (TG.nextProbs)
  function stepProbs(P, cfg, vocab, typeIdx, text, temp) {
    const p = prepare(vocab, cfg, typeIdx, text);
    if (!p.ids || p.full) return { probs: null, error: p.error, full: p.full };
    return { probs: TG.nextProbs(P, cfg, p.ids, clampTemp(temp)), error: null, full: false };
  }
  // the token a uniform draw u in [0, 1) lands on, walking the probabilities in id order (as TG.sample does)
  function pickFrom(probs, u) {
    let last = 0;
    for (let i = 0; i < probs.length; i++) {
      if (probs[i] === 0) continue;
      last = i; u -= probs[i];
      if (u < 0) return i;
    }
    return last;
  }
  // one whole name, at most T − 1 letters, never an emoji inside it
  const generate = (P, cfg, vocab, typeIdx, opts) => TG.sample(P, cfg, vocab, typeIdx, { temp: clampTemp(opts && opts.temp), r: (opts && opts.r) || Math.random });

  // §10 step 4: what temperature does to the names. For each temperature, perType names of every type from a
  // generator seeded with seed (the same draws at every temperature). real: Set<string>[] of real names per type;
  // words: Set of the words (split at spaces and hyphens) in the training names; judge: TG.judge.build(train).
  // -> [{temp, names: string[types][perType], n, real, distinct, repeats, wordShare, style, meanLen, capped}]
  function measure(P, cfg, vocab, o) {
    return o.temps.map((temp) => {
      const r = TG.rng(o.seed), names = [];
      for (let t = 0; t < vocab.nTypes; t++) { const l = []; for (let k = 0; k < o.perType; k++) l.push(generate(P, cfg, vocab, t, { temp, r })); names.push(l); }
      const flat = names.flat(), n = flat.length;
      const words = flat.flatMap((s) => s.split(/[ -]/).filter(Boolean));
      return {
        temp, names, n,
        real: names.reduce((a, l, t) => a + l.filter((s) => o.real[t].has(s)).length, 0),
        distinct: new Set(flat).size,
        repeats: n - new Set(flat).size,
        wordShare: words.filter((w) => o.words.has(w)).length / words.length,
        style: o.judge.styleMatch(names).overall,
        meanLen: flat.reduce((a, s) => a + [...s].length, 0) / n,
        capped: flat.filter((s) => [...s].length >= cfg.T - 1).length,
      };
    });
  }
  const trainWords = (rows) => { const w = new Set(); for (const [, name] of rows) for (const x of name.split(/[ -]/)) if (x) w.add(x); return w; };
  TG.samplerView = { TMIN, TMAX, TDEF, clampTemp, prepare, stepProbs, pickFrom, generate, measure, trainWords };

  if (typeof document === 'undefined') return;
  const { $, $$, esc, mt, meq, matUpdater, mathUpdater, tex, modelChip, badge, pyWeights, W_PRELUDE } = TG.ui;
  const root = $('#sampler');
  if (!root) return;

  const S = TG.state, vocab = S.vocab, cfg = S.cfg, T = cfg.T, nT = vocab.nTypes, types = TG.DATA.types;
  const DEF_T = types.findIndex((x) => x.emoji === '🐸');
  const show = (c) => (c === ' ' ? '␣' : c);
  let typeIdx = DEF_T, temp = TDEF, list = [], text = '', ended = false, real = null, cur = null;
  let hand = []; // per letter of text: true if the reader tapped it, false if the model picked it (for the Try this box)

  const pickEl = $('#sa-types'), slider = $('#sa-temp'), tout = $('#sa-tout'), listEl = $('#sa-list'), statEl = $('#sa-stat');
  const beEl = $('#sa-be'), beMsg = $('#sa-bemsg');
  const update = TG.nextView.keys($('#sa-keys'), vocab, (i) => append(i, true));

  types.forEach((t, i) => {
    const b = document.createElement('button');
    b.type = 'button'; b.className = 'chip emo'; b.dataset.t = i; b.textContent = t.emoji;
    b.title = t.label; b.setAttribute('aria-label', t.label);
    b.addEventListener('click', () => { if (typeIdx !== i) { typeIdx = i; text = ''; hand = []; ended = false; paintTypes(); be(); } });
    pickEl.appendChild(b);
  });
  const paintTypes = () => { for (const b of $$('button[data-t]', pickEl)) { const on = +b.dataset.t === typeIdx; b.classList.toggle('on', on); b.setAttribute('aria-pressed', String(on)); } };

  // ---- Generate: five names at the slider's temperature, newest on top, each with its New! / real badge ----
  function generateFive(r) {
    const made = [];
    for (let k = 0; k < 5; k++) made.push({ t: typeIdx, name: generate(S.params, cfg, vocab, typeIdx, { temp, r }), temp, by: S.kind });
    addNames(made);
  }
  function addNames(made) { list = made.concat(list).slice(0, 15); paintList(); }
  function paintList() {
    listEl.textContent = '';
    let nNew = 0, nReal = 0;
    for (const it of list) {
      const li = document.createElement('li');
      const e = document.createElement('span'); e.className = 'sa-e'; e.textContent = types[it.t].emoji;
      const s = document.createElement('span'); s.textContent = it.name || '(empty)';
      const m = document.createElement('span'); m.className = 'sa-m'; m.textContent = `${it.temp.toFixed(1)}${it.py ? ' · 🐍' : ''}`;
      m.title = `temperature ${it.temp.toFixed(1)}, model ${it.by}${it.py ? ', sampled by the Python drawer' : ''}`;
      li.append(e, s);
      const b = badge(real, it.t, it.name, types[it.t].label);
      if (b) { li.appendChild(b); if (b.classList.contains('isreal')) nReal++; else nNew++; }
      li.appendChild(m);
      listEl.appendChild(li);
    }
    statEl.textContent = real && list.length ? `${nNew} New! · ${nReal} real, of the ${list.length} names above` : '';
  }

  slider.addEventListener('input', () => { temp = clampTemp(slider.value); tout.textContent = temp.toFixed(1); be(); });
  $('#sa-default').addEventListener('click', () => { slider.value = TDEF; temp = TDEF; tout.textContent = temp.toFixed(1); be(); });
  $('#sa-generate').addEventListener('click', () => generateFive(Math.random));

  // ---- Be the sampler: tap a key to append it, or let the model draw one ----
  function be() {
    const p = stepProbs(S.params, cfg, vocab, typeIdx, text, temp), done = ended || p.full;
    cur = p;
    beEl.textContent = '';
    const e = document.createElement('span'); e.className = 'sa-e'; e.textContent = types[typeIdx].emoji;
    const s = document.createElement('span'); s.className = 'sa-text'; s.textContent = text;
    const caret = document.createElement('span'); caret.className = 'sa-caret'; caret.textContent = done ? '' : '▌';
    beEl.append(e, s, caret);
    if (done) {
      const b = badge(real, typeIdx, text, types[typeIdx].label);
      if (b) beEl.appendChild(b);
      challenge(done, b);
    } else challenge(false, null);
    const off = new Set(TG.nextView.keyOrder(vocab));
    if (p.error) { beMsg.textContent = p.error; beMsg.classList.add('warn'); update(new Float64Array(cfg.V), { disabled: off }); }
    else if (done) {
      beMsg.classList.remove('warn');
      beMsg.textContent = ended ? (text ? 'Done. Press clear to write another, or undo to go back a letter.' : 'The model ended it before any letter. Press clear to try again.')
        : `${[...text].length} letters: the most the model can hold (${T} tokens with the emoji). The name ends here.`;
      update(new Float64Array(cfg.V), { disabled: off });
    } else {
      beMsg.classList.remove('warn');
      beMsg.textContent = text ? 'Tap the next letter, or let the model pick one.' : 'Tap a first letter, or let the model pick one.';
      update(p.probs, {});
    }
    $('#sa-undo').disabled = !text && !ended;
    $('#sa-pick').disabled = !p.probs || done;
    matUp(); mathUp();
  }
  function append(i, byHand) {
    if (ended || !cur || !cur.probs) return;
    if (i === 0) ended = true; else { text += vocab.itos[i]; hand.push(!!byHand); }
    be();
  }
  $('#sa-pick').addEventListener('click', () => { if (cur && cur.probs) append(pickFrom(cur.probs, Math.random()), false); });
  $('#sa-undo').addEventListener('click', () => { if (ended) ended = false; else { text = [...text].slice(0, -1).join(''); hand.pop(); } be(); });
  $('#sa-clear').addEventListener('click', () => { text = ''; hand = []; ended = false; be(); });

  // ---- Try this (challenges.js): the written name, its New! badge (the element be() shows) and its style match ----
  // The style check is the nursery's trigram judge, built from the training names on first use.
  let judge = null;
  function challenge(finished, b) {
    if (!TG.challenges) return;
    const s = { name: text, finished: !!finished, byHand: hand.every(Boolean), isNew: b ? b.classList.contains('isnew') : null, t: typeIdx, emoji: types[typeIdx].emoji, emojis: types.map((x) => x.emoji), style: null, styleType: null };
    if (finished && text && s.isNew) {
      judge = judge || TG.judge.build(types.map((_, i) => TG.DATA.train.filter((r) => r[0] === i).map((r) => r[1])));
      s.style = judge.styleMatch(types.map((_, i) => (i === typeIdx ? [text] : []))).perType[typeIdx];
      s.styleType = judge.classify(text);
    }
    TG.challenges.report('sampler', s);
  }
  $('#sa-reset').addEventListener('click', () => {
    typeIdx = DEF_T; temp = TDEF; slider.value = TDEF; tout.textContent = TDEF.toFixed(1); text = ''; hand = []; ended = false; list = [];
    paintTypes(); generateFive(TG.rng(1)); be();
  });
  modelChip($('#sa-model'));
  TG.onModel(() => be());
  // the real-name lists (real.js, ~1.3 MB) load only when the sampler comes near the screen
  const loadBadges = () => TG.loadReal().then((sets) => { real = sets; paintList(); be(); }).catch(() => { /* badges stay off */ });
  if (globalThis.IntersectionObserver) {
    const io = new IntersectionObserver((es) => { if (es.some((e) => e.isIntersecting)) { io.disconnect(); loadBadges(); } }, { rootMargin: '600px 0px' });
    io.observe(root);
  } else loadBadges();

  // ---- ▦ Numbers: the next-token probabilities at this temperature next to the plain softmax (temperature 1) ----
  const ord = TG.nextView.keyOrder(vocab), cols = ord.map((k) => esc(k === 0 ? '.' : show(vocab.itos[k])));
  const matUp = matUpdater('sampler', () => {
    if (!cur || !cur.probs) return '<p class="small">The name is finished (or can\'t be read): press <strong>undo</strong> or <strong>clear</strong> to see the probabilities again.</p>';
    const ids = prepare(vocab, cfg, typeIdx, text).ids, p1 = TG.nextProbs(S.params, cfg, ids, 1);
    return `<p class="small">After ${esc(types[typeIdx].emoji + ' ' + text)} (model: ${esc(S.kind)}). Wide tables scroll sideways.</p>` +
      meq([mt('p at temperature 1', [ord.map((k) => p1[k])], { cols, d: 3 })]) +
      meq([mt(`p at temperature ${temp.toFixed(1)}`, [ord.map((k) => cur.probs[k])], { cols, d: 3 })]);
  });

  // ---- ∑ Math: softmax with a temperature, for the likeliest next token ----
  const tl = (k) => (k === 0 ? '\\texttt{.}' : vocab.itos[k] === ' ' ? '\\text{(space)}' : '\\texttt{' + vocab.itos[k].replace(/'/g, "\\text{'}").replace(/-/g, '\\text{-}') + '}');
  const mathUp = mathUpdater('sampler', () => {
    if (!cur || !cur.probs) { tex($('#sa-tex'), '\\text{(the name is finished)}'); return; }
    const ids = prepare(vocab, cfg, typeIdx, text).ids, p1 = TG.nextProbs(S.params, cfg, ids, 1);
    const top = ord.slice().sort((a, b) => cur.probs[b] - cur.probs[a])[0];
    tex($('#sa-tex'), `\\tau = ${temp.toFixed(1)}: \\quad p_{${tl(top)}} = ${p1[top].toFixed(4)} \\text{ at } \\tau = 1 \\;\\to\\; ${cur.probs[top].toFixed(4)} \\qquad \\text{entropy } ${ent(p1).toFixed(3)} \\to ${ent(cur.probs).toFixed(3)}`);
  });
  const ent = (p) => { let h = 0; for (const v of p) if (v > 0) h -= v * Math.log(v); return h; };

  // ---- 🐍 Python: sampling with a temperature in NumPy; export sends the names to the list ----
  PYHOOKS.sampler = {
    prelude: W_PRELUDE,
    inject() {
      const p = prepare(vocab, cfg, typeIdx, text);
      return {
        W: pyWeights(S.params, cfg), vocab: vocab.itos.slice(), cfg: { V: cfg.V, T: cfg.T, d: cfg.d, L: cfg.L, H: cfg.H }, model: S.kind,
        n_types: nT, type_idx: typeIdx, temp, prefix: p.ids && !p.full ? text : '', js_probs: cur && cur.probs ? Array.from(cur.probs) : null,
      };
    },
    apply(ex) {
      if (!ex || !Array.isArray(ex.names) || !ex.names.length) return 'export needs {"names": [...]}: a list of generated names';
      const made = ex.names.slice(0, 15).map((n) => ({ t: typeIdx, name: String(n).slice(0, 40), temp, by: S.kind, py: true }));
      addNames(made);
      return `added ${made.length} names to the list ↑`;
    },
  };

  paintTypes(); generateFive(TG.rng(1)); be();
})(globalThis.TG = globalThis.TG || {});
