// app.js: the active tiny model (pretrained or the reader's own file) and shared evaluation helpers.
// Uses tiny.gpt's standalone engine (TG.loadModel, TG.forward, TG.sample, TG.batchLoss) and its data + judge.
const APP = (() => {
  const listeners = [];
  const S = { kind: 'pretrained', P: null, cfg: null, vocab: null, metadata: null, file: null, fileName: '' };

  // the f32 .safetensors file this model would download as (same encoder tiny.gpt's Download uses)
  function encodeFile(P, cfg, metadata) {
    const tensors = {};
    for (const { name, shape } of TG.layout(cfg)) tensors[name] = { shape, data: P[name] };
    return TG.st.encode(tensors, metadata);
  }
  function setFrom(bytes, kind, fileName) {
    if (kind === 'yours') MI.st.checkRunnable(bytes);
    const m = TG.loadModel(bytes);
    const metadata = TG.st.decode(bytes).metadata;
    Object.assign(S, { kind, P: m.params, cfg: m.cfg, vocab: m.vocab, metadata, fileName: fileName || 'frog-namer.safetensors' });
    S.file = kind === 'yours' ? bytes : encodeFile(S.P, S.cfg, metadata);
    S.layout = TG.layout(S.cfg);
    cache.clear(); pending.clear(); rows = null; generation++;
    listeners.forEach(f => f(S));
  }
  function loadPretrained() {
    // the model tiny.gpt ships (its pretrained.js): the same one a reader gets by downloading without training
    setFrom(TG.st.fromB64(TG.PRETRAINED_B64), 'pretrained');
  }

  // ---------- evaluation ----------
  let rows = null, judge = null, generation = 0;
  function valRows() {
    if (!rows) {
      const val = TG.DATA.val, step = Math.max(1, Math.floor(val.length / 400));
      rows = [];
      for (let i = 0; i < val.length && rows.length < 400; i += step) {
        const [t, n] = val[i];
        try { rows.push(TG.encodeRow(S.vocab, t, n, S.cfg.T)); } catch (e) { /* a character this vocab lacks */ }
      }
    }
    return rows;
  }
  function getJudge() {
    if (!judge) judge = TG.judge.build(TG.DATA.types.map((_, i) => TG.DATA.train.filter(([t]) => t === i).map(([, n]) => n)));
    return judge;
  }
  const types = () => S.vocab.types;

  // n names per type, seeded so that the same model gives the same names
  function names(P, cfg, n, seed) {
    const r = TG.rng(seed || 7);
    return types().map((_, i) => Array.from({ length: n }, () => {
      try { return TG.sample(P, cfg, S.vocab, i, { r, temp: 0.8 }); } catch (e) { return '…'; }
    }));
  }

  // held-out loss in small chunks so the page never freezes; jobs with the same key are shared.
  // Returns a cancel function (it only drops this caller's callback).
  const cache = new Map(), pending = new Map();
  function lossAsync(P, cfg, key, done) {
    if (key === 'q:f32') key = 'base';
    if (key && cache.has(key)) { done(cache.get(key)); return () => {}; }
    if (key && pending.has(key)) { const cbs = pending.get(key); cbs.push(done); return () => { const i = cbs.indexOf(done); if (i >= 0) cbs.splice(i, 1); }; }
    const cbs = [done], R = valRows(), gen = generation;
    if (key) pending.set(key, cbs);
    let i = 0, sum = 0, n = 0;
    const tick = () => {
      if (gen !== generation) return; // the model changed
      if (!cbs.length && !key) return;
      const t0 = performance.now();
      while (i < R.length && performance.now() - t0 < 12) {
        const row = R[i++];
        let k = 0;
        while (k + 1 < row.length && row[k + 1] >= 0) k++;
        const l = TG.rowLoss(P, cfg, row);
        if (isFinite(l)) { sum += l * k; n += k; } else { sum = Infinity; n = 1; }
      }
      if (i < R.length) { setTimeout(tick, 0); return; }
      const v = n ? sum / n : NaN;
      if (key) { cache.set(key, v); pending.delete(key); }
      cbs.slice().forEach(f => f(v));
    };
    setTimeout(tick, 0);
    return () => { const j = cbs.indexOf(done); if (j >= 0) cbs.splice(j, 1); };
  }
  function style(samples) { return getJudge().styleMatch(samples); }

  return { S, setFrom, loadPretrained, encodeFile, names, lossAsync, style, types, onChange: f => listeners.push(f) };
})();

// a little "model: pretrained / yours" chip that every model-driven demo shows
function modelChip(host) {
  const paint = () => {
    host.innerHTML = `<span class="modelchip" title="${esc(APP.S.fileName)}">model: <b>${APP.S.kind === 'yours' ? 'yours' : 'pretrained'}</b></span>`;
  };
  APP.onChange(paint);
  if (APP.S.P) paint();
}

// render names per type as rows: 🐸 name · name
function namesHtml(samples, n) {
  return `<div class="names">${APP.types().map((e, i) => `<div><span class="em">${e}</span>${samples[i].slice(0, n || samples[i].length).map(s => `<span class="nm">${esc(s)}</span>`).join('<span class="sep">·</span>')}</div>`).join('')}</div>`;
}
