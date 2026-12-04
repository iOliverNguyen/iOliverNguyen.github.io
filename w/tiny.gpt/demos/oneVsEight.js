// demos/oneVsEight.js: §12, one model or eight. Trains a small model on 🌾 grasses only (TG.labSetup.grasses, 1,500
// steps, seed 1) and compares it with the main 8-type model on the same 78 🌾 validation names.
// TG.oneVsEight is pure (tested in Node: _tests/labs-measure.test.mjs). The demo below it needs the DOM, ui.js,
// state.js and judge.js.
(function (TG) {
  'use strict';

  const N = 200, TEMP = 0.8, SEED = 1;

  // Mean cross-entropy over every next token (letters and the end) of the names, each row started by the model's
  // own token for the prompt (type ti in that model's vocab). If keep (a Set of token ids) is given, the softmax
  // runs over those tokens only: the main model scored as if its vocab were the 🌾 model's.
  function nll(P, cfg, vocab, ti, name, keep) {
    const row = TG.encodeRow(vocab, ti, name, cfg.T), ids = [];
    for (let i = 0; i < row.length && row[i] >= 0 && ids.length < cfg.T; i++) ids.push(row[i]);
    const { logits } = TG.forward(P, cfg, ids), V = cfg.V;
    let sum = 0, n = 0;
    for (let i = 0; i < ids.length; i++) {
      const tgt = row[i + 1];
      if (tgt < 0) break;
      const o = i * V;
      let mx = -Infinity;
      for (let j = 0; j < V; j++) if ((!keep || keep.has(j)) && logits[o + j] > mx) mx = logits[o + j];
      let z = 0;
      for (let j = 0; j < V; j++) if (!keep || keep.has(j)) z += Math.exp(logits[o + j] - mx);
      sum += Math.log(z) + mx - logits[o + tgt]; n++;
    }
    return { sum, n };
  }
  function valLoss(P, cfg, vocab, ti, names, keep) {
    let sum = 0, n = 0;
    for (const name of names) { const r = nll(P, cfg, vocab, ti, name, keep); sum += r.sum; n += r.n; }
    return n ? sum / n : 0;
  }
  // the main vocab's ids of the tokens the other vocab also has
  const sharedIds = (vocab, other) => new Set(vocab.itos.map((s, i) => (other.stoi.has(s) ? i : -1)).filter((i) => i >= 0));

  // a stream of names for prompt ti, temperature 0.8, from a generator seeded with seed: the page draws it in
  // chunks between frames, Node all at once; the names are the same either way
  function sampler(P, cfg, vocab, ti, seed) {
    const r = TG.rng(seed == null ? SEED : seed);
    return () => TG.sample(P, cfg, vocab, ti, { temp: TEMP, r });
  }
  // style: the share of the non-empty names the trigram judge (built from the 8 types' training names) files under
  // judgeType; fresh: the share of the names that are not among the 704 🌾 training names; styleFresh: style among
  // those new names only (a copied training name sounds right for free)
  function score(names, judge, judgeType, trainSet) {
    const ne = names.filter(Boolean), nf = ne.filter((s) => !trainSet.has(s));
    const share = (l) => (l.length ? l.filter((s) => judge.classify(s) === judgeType).length / l.length : 0);
    return {
      n: names.length,
      style: share(ne),
      fresh: names.filter((s) => !trainSet.has(s)).length / names.length,
      nFresh: nf.length,
      styleFresh: share(nf), // style among the new names only
    };
  }
  // the whole comparison for one model, synchronously (Node, the _ref numbers): o = {ti, valNames, judge,
  // judgeType, trainSet, keep?, n?, seed?}
  function measure(P, cfg, vocab, o) {
    const next = sampler(P, cfg, vocab, o.ti, o.seed), names = [];
    for (let i = 0; i < (o.n || N); i++) names.push(next());
    const s = score(names, o.judge, o.judgeType, o.trainSet);
    s.valLoss = valLoss(P, cfg, vocab, o.ti, o.valNames);
    if (o.keep) s.sharedLoss = valLoss(P, cfg, vocab, o.ti, o.valNames, o.keep);
    s.names = names;
    return s;
  }
  // the weights rounded to 16-bit floats and back, exactly as a .safetensors F16 file stores them (the pretrained
  // model ships that way, and the §12 table was measured from F16 files), so a live run scores like the table
  function asF16(P, cfg) {
    const tensors = {};
    for (const { name, shape } of TG.layout(cfg)) tensors[name] = { data: P[name], shape };
    return TG.paramsFromSt(TG.st.decode(TG.st.encode(tensors, {}, { dtype: 'F16' })), '', cfg);
  }
  // the checkpoint with the lowest validation loss
  const best = (cps) => cps.filter((c) => c.valLoss != null).reduce((a, c) => (c.valLoss < a.valLoss ? c : a));

  // the recorded seed-1 🌾-only run (replay.js), measured offline from its final weights: style and new share of 200 names
  const REPLAY_SCORES = { style: 0.935, fresh: 0.115 };

  TG.oneVsEight = { N, TEMP, SEED, valLoss, sharedIds, sampler, score, measure, best, nll, asF16, REPLAY_SCORES };
})(globalThis.TG = globalThis.TG || {});

// ---- the demo ----
(function (TG) {
  'use strict';
  if (typeof document === 'undefined' || !TG.ui) return;
  const { $, $$, RED, FG, MUTED, fgA, int, setup, modelChip, mt, meq, matUpdater, mathUpdater, tex, pyWeights, W_PRELUDE } = TG.ui;
  const root = $('#onevseight');
  if (!root) return;
  const O = TG.oneVsEight, D = TG.DATA, S = TG.state;
  const st = TG.labSetup.grasses(D), g = st.mainType;
  const valNames = st.val.map((r) => r[1]), trainSet = new Set(st.train.map((r) => r[1]));
  const judge = TG.judge.build(D.types.map((_, i) => D.train.filter((r) => r[0] === i).map((r) => r[1])));
  const keep = O.sharedIds(S.vocab, st.vocab);

  const NARROW = !!(globalThis.matchMedia && matchMedia('(max-width: 600px)').matches);
  const cv = $('#ov-cv'), W = NARROW ? 400 : 640, Hh = 220, ctx = setup(cv, W, Hh);
  const tableEl = $('#ov-table'), namesEl = $('#ov-names');
  modelChip($('#ov-model'));

  let H = null;
  // results per side: {valLoss, sharedLoss?, style, fresh, names, best?, measuring, note?}
  let mine = null, main = null, mainFor = null;

  // draw n names in chunks between frames (sampling 200 names takes a few hundred ms); token cancels a stale job
  function drawNames(P, cfg, vocab, ti, n, isLive) {
    return new Promise((resolve) => {
      const next = O.sampler(P, cfg, vocab, ti, O.SEED), out = [];
      const step = () => {
        if (!isLive()) return resolve(null);
        for (let k = 0; k < 8 && out.length < n; k++) out.push(next());
        if (out.length < n) setTimeout(step, 0); else resolve(out);
      };
      setTimeout(step, 0);
    });
  }
  // the same mean as O.valLoss, 10 names per frame (keepSets: [null] for the plain loss, or [null, keep] for both)
  function lossChunked(P, cfg, vocab, ti, keepSets, isLive) {
    return new Promise((resolve) => {
      const acc = keepSets.map(() => ({ sum: 0, n: 0 }));
      let i = 0;
      const step = () => {
        if (!isLive()) return resolve(null);
        for (let k = 0; k < 10 && i < valNames.length; k++, i++)
          keepSets.forEach((ks, j) => { const r = O.nll(P, cfg, vocab, ti, valNames[i], ks); acc[j].sum += r.sum; acc[j].n += r.n; });
        if (i < valNames.length) setTimeout(step, 0); else resolve(acc.map((a) => a.sum / a.n));
      };
      setTimeout(step, 0);
    });
  }
  async function measureMain() {
    const P = S.params, kind = S.kind;
    if (!P || mainFor === P) return;
    mainFor = P;
    main = { kind, measuring: true };
    paint();
    const ls = await lossChunked(P, S.cfg, S.vocab, g, [null, keep], () => mainFor === P);
    if (!ls) return;
    const [valLoss, sharedLoss] = ls;
    main = Object.assign(main, { valLoss, sharedLoss });
    paint(); draw();
    const names = await drawNames(P, S.cfg, S.vocab, g, O.N, () => mainFor === P);
    if (!names) return;
    main = Object.assign({ kind, valLoss, sharedLoss, names }, O.score(names, judge, g, trainSet));
    paint();
  }
  async function measureMine(P, cps) {
    const token = mine = { measuring: true, best: O.best(cps) };
    paint();
    const ls = await lossChunked(P, st.cfg, st.vocab, 0, [null], () => mine === token);
    if (!ls) return;
    const valLoss = ls[0];
    Object.assign(token, { valLoss });
    paint();
    const names = await drawNames(P, st.cfg, st.vocab, 0, O.N, () => mine === token);
    if (!names) return;
    mine = Object.assign({ valLoss, names, best: token.best }, O.score(names, judge, g, trainSet));
    paint();
  }

  // ---- the chart: the 🌾-only model's losses, and the main model's 🌾 validation loss as the line to beat ----
  const STEPS = TG.LAB_STEPS, Y0 = 0, Y1 = 4;
  function draw() {
    const c = ctx, l = 34, r = 24, t = 10, b = 20, w = W - l - r, h = Hh - t - b;
    const X = (s) => l + s / STEPS * w, Y = (v) => t + (1 - (Math.min(Y1, Math.max(Y0, v)) - Y0) / (Y1 - Y0)) * h;
    c.clearRect(0, 0, W, Hh); c.fillStyle = '#fff'; c.fillRect(0, 0, W, Hh);
    c.font = '10.5px JetBrains Mono, monospace'; c.textBaseline = 'middle';
    for (const v of [0, 1, 2, 3, 4]) {
      c.strokeStyle = fgA(0.08); c.lineWidth = 1; c.beginPath(); c.moveTo(l, Y(v)); c.lineTo(W - r, Y(v)); c.stroke();
      c.fillStyle = MUTED; c.textAlign = 'right'; c.fillText(String(v), l - 6, Y(v));
    }
    c.textAlign = 'center'; c.textBaseline = 'top';
    for (const s of [0, 500, 1000, 1500]) c.fillText(int(s), X(s), Hh - b + 5);
    c.textAlign = 'left'; c.fillText('loss', l + 4, t + 2);
    if (main && main.valLoss != null) {
      c.save(); c.setLineDash([4, 4]); c.strokeStyle = fgA(0.6); c.beginPath(); c.moveTo(l, Y(main.valLoss)); c.lineTo(W - r, Y(main.valLoss)); c.stroke(); c.restore();
      c.fillStyle = FG; c.textAlign = 'right'; c.textBaseline = 'top';
      c.fillText((NARROW ? '8 types (' + main.kind + '): ' : '8-type model (' + main.kind + ') on the same 🌾 names: ') + main.valLoss.toFixed(2), W - r - 4, Y(main.valLoss) + 3);
    }
    if (!H) return;
    c.strokeStyle = FG; c.globalAlpha = 0.7; c.lineWidth = 1.3; c.beginPath();
    H.losses.forEach((v, i) => { const x = X(i * 10 + 10), y = Y(v); i ? c.lineTo(x, y) : c.moveTo(x, y); });
    c.stroke(); c.globalAlpha = 1;
    const cps = H.checkpoints.filter((k) => k.valLoss != null);
    c.strokeStyle = RED; c.fillStyle = RED; c.lineWidth = 2; c.beginPath();
    cps.forEach((k, i) => { const x = X(k.step), y = Y(k.valLoss); i ? c.lineTo(x, y) : c.moveTo(x, y); });
    c.stroke();
    for (const k of cps) { c.beginPath(); c.arc(X(k.step), Y(k.valLoss), 2.2, 0, 2 * Math.PI); c.fill(); }
  }

  // ---- the comparison table and five names from each side (all text, never innerHTML) ----
  const pct = (v) => Math.round(100 * v) + '%';
  function paint() {
    const mineLabel = H && H.meta.replay ? '🌾 only (recorded run)' : '🌾 only (your run)';
    const mainLabel = '8 types (' + (main ? main.kind : S.kind) + ')';
    const val = (x, k, f) => (!x ? '·' : x[k] == null ? (x.measuring ? '…' : '·') : f(x[k]));
    const rowsData = [
      ['validation loss on the 78 🌾 names', val(mine, 'valLoss', (v) => v.toFixed(2)), val(main, 'valLoss', (v) => v.toFixed(2))],
      ['its lowest during training', mine && mine.best ? mine.best.valLoss.toFixed(2) + ' (step ' + int(mine.best.step) + ')' : (mine ? '…' : '·'), 'not measured'],
      ['style match, 200 🌾 names', val(mine, 'style', pct), val(main, 'style', pct)],
      ['new: not among the 704 🌾 it trained on', val(mine, 'fresh', pct), val(main, 'fresh', pct)],
    ];
    tableEl.textContent = '';
    const tr = (cells, th) => { const r = document.createElement('tr'); cells.forEach((v, i) => { const c = document.createElement(th || i === 0 ? 'th' : 'td'); c.textContent = v; r.appendChild(c); }); tableEl.appendChild(r); };
    tr(['', mineLabel, mainLabel], true);
    for (const r of rowsData) tr(r);
    // without WebGPU (html.nogpu, set in index.html's <head>) nothing can be trained here: no instruction to press Train
    const noGpu = document.documentElement.classList.contains('nogpu');
    if (!mine) tableEl.rows[1].cells[1].textContent = noGpu ? '·' : 'press Train';
    namesEl.textContent = '';
    for (const [label, x, idle] of [[mineLabel, mine, noGpu ? '·' : 'press Train 🌾 only'], [mainLabel, main, 'not measured yet']]) {
      const card = document.createElement('div'); card.className = 'ncard';
      const h = document.createElement('div'); h.className = 'ncard-h'; h.textContent = label;
      const ul = document.createElement('ul');
      for (const n of (x && x.names ? x.names.slice(0, 5) : [])) {
        const li = document.createElement('li'); const s = document.createElement('span'); s.textContent = '🌾 ' + (n || '(empty)'); li.appendChild(s);
        const b = document.createElement('span'); b.className = 'badge ' + (trainSet.has(n) ? 'isreal' : 'isnew');
        b.textContent = trainSet.has(n) ? 'copied' : 'New!';
        b.title = trainSet.has(n) ? 'one of the 704 🌾 training names' : 'not among the 704 🌾 training names';
        li.appendChild(b); ul.appendChild(li);
      }
      if (!x || !x.names) { const li = document.createElement('li'); li.className = 'small'; li.textContent = x ? 'drawing 200 names…' : idle; ul.appendChild(li); }
      if (x && x.note) { const li = document.createElement('li'); li.className = 'small'; li.textContent = x.note; ul.appendChild(li); }
      card.append(h, ul); namesEl.appendChild(card);
    }
    matUp(); mathUp();
  }

  // ---- ▦ Numbers ----
  const matUp = matUpdater('onevseight', () => {
    let h = '';
    if (main && main.valLoss != null) {
      h += meq([mt('8-type model on the 78 🌾 names', [[main.valLoss, main.sharedLoss]], { rows: [main.kind], cols: ['all 38 tokens', 'the 31 shared'], d: 4 })]);
    }
    if (H && H.checkpoints.length) {
      const cps = H.checkpoints.filter((c) => c.trainLoss != null);
      if (cps.length) h += meq([mt('🌾-only checkpoints', cps.map((c) => [c.trainLoss, c.valLoss]), { rows: cps.map((c) => int(c.step)), cols: ['train', 'val'], d: 3 })]);
    }
    return h || '<p class="small">Measuring…</p>';
  });
  // ---- ∑ Math ----
  const mathUp = mathUpdater('onevseight', () => {
    if (!main || main.valLoss == null) return;
    tex($('#ov-tex'), `L_{\\text{8 types}} = ${main.valLoss.toFixed(4)} \\qquad L_{\\text{8 types}}^{\\text{31 shared}} = ${main.sharedLoss.toFixed(4)}` +
      (mine && mine.valLoss != null ? ` \\qquad L_{\\text{grasses only}} = ${mine.valLoss.toFixed(4)}` : ''));
  });
  // ---- 🐍 Python: the 8-type model's 🌾 validation loss, two ways ----
  PYHOOKS.onevseight = {
    prelude: W_PRELUDE,
    inject() {
      return {
        W: pyWeights(S.params, S.cfg), vocab: S.vocab.itos.slice(), grass_vocab: st.vocab.itos.slice(),
        cfg: { V: S.cfg.V, T: S.cfg.T, d: S.cfg.d, L: S.cfg.L, H: S.cfg.H }, type_idx: g, val_names: valNames,
        js_loss: main && main.valLoss != null ? main.valLoss : null, model: S.kind,
      };
    },
  };

  // the 🌾-only model's style and new-name share in the replay: measured offline from the recorded run's final
  // weights (_ref/grasses-seed1.safetensors, the same seed-1 run replay.js holds), pinned in labs-measure.test.mjs
  TG.ui.labRun({
    root, owner: 'grasses', replayKey: 'grasses', setup: () => st,
    el: { train: $('#ov-train'), reset: $('#ov-reset'), status: $('#ov-status'), notice: $('#ov-notice'), pace: $$('[data-pace]', root) },
    view: {
      idle() { H = null; mine = null; draw(); paint(); },
      begin(h) { H = h; mine = null; draw(); paint(); measureMain(); },
      checkpoint() { draw(); matUp(); },
      progress() { draw(); },
      done(h, params) {
        draw();
        if (params) { measureMine(O.asF16(params, st.cfg), h.checkpoints); return; }
        const R = O.REPLAY_SCORES, last = h.checkpoints[h.checkpoints.length - 1];
        mine = { valLoss: last.valLoss, best: O.best(h.checkpoints), style: R.style, fresh: R.fresh, names: last.names[0],
          note: 'Replay: the five names are the recording\'s last checkpoint. Style and new were measured from the recorded run\'s final weights on 200 names, offline.' };
        paint();
      },
    },
  });

  TG.onModel(() => { measureMain(); });
  draw(); paint();
  // measure the main model once the demo is near the screen (a few hundred ms of CPU)
  if (globalThis.IntersectionObserver) {
    const io = new IntersectionObserver((es) => { if (es.some((e) => e.isIntersecting)) { io.disconnect(); measureMain(); } }, { rootMargin: '400px' });
    io.observe(root);
  } else measureMain();
})(globalThis.TG = globalThis.TG || {});
