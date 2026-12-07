// state.js: the active model (pretrained / yours / replay), the model-change event, and the training-run
// controller (at most one run at a time). No DOM at load time, so Node tests can drive it with a fake trainer.
// Needs data.js, tokenizer.js and model.js for the main vocab/cfg (skipped when TG.DATA is absent), and
// pretrained.js + safetensors.js before it to start with the shipped model active.
(function (TG) {
  'use strict';

  // Training hyperparameters of the main run (PLAN global constraints; key names as gpu.js reads them).
  TG.HP = { batch: 32, steps: 4000, lr: 3e-3, warmup: 100, minLrFrac: 0.1, weightDecay: 0.01, beta1: 0.9, beta2: 0.999, eps: 1e-8, stepsPerSubmit: 50 };
  TG.CHECKPOINT_EVERY = 100;
  TG.PACE = { watch: { steps: 6, tickMs: 100 }, full: { steps: 50, tickMs: 0 } };

  // ---- the active model ----
  // kind: which model the demos use; models: every model that exists, by kind; history: the last run's
  // {checkpoints: Checkpoint[], losses: number[] (mean train loss per 10 steps), meta: {wallMs, gpuMs, device}}.
  // info: where each model came from, by kind ({seed, steps, val_loss, trained_on}, strings), for its download.
  const state = TG.state = { kind: null, params: null, cfg: null, vocab: null, history: null, models: {}, info: {} };
  TG.TRAINED_ON = 'tiny.gpt 8-type snapshot 2026-12-02';
  if (TG.DATA && TG.buildVocab) {
    state.vocab = TG.buildVocab({ types: TG.DATA.types.map((t) => t.emoji), names: TG.DATA.train.concat(TG.DATA.val).map((r) => r[1]) });
    state.cfg = TG.cfgFor(state.vocab);
  }

  // ---- the recording for browsers without WebGPU (DESIGN §6.4) ----
  // Adds replay.js with a dynamic <script> tag, so browsers that can train never download it. Call it only
  // after TG.gpu.available() comes back false. Idempotent: every call returns the same promise, which
  // resolves once TG.REPLAY is defined and rejects if the script fails to load.
  let replayP = null;
  TG.useReplay = function (base) {
    if (replayP) return replayP;
    replayP = new Promise((resolve, reject) => {
      if (TG.REPLAY) return resolve();
      const s = document.createElement('script');
      s.src = (base || '') + 'replay.js';
      s.onload = () => (TG.REPLAY ? resolve() : reject(new Error(s.src + ' did not define TG.REPLAY')));
      s.onerror = () => reject(new Error('failed to load ' + s.src));
      document.head.appendChild(s);
    }).catch((e) => {
      if (document.documentElement) document.documentElement.classList.add('noreplay'); // the page's replay wording gives way to the failure (style.css)
      throw e;
    });
    return replayP;
  };

  const listeners = [];
  // fn(state) runs after every model change. Returns an unsubscribe function.
  TG.onModel = function (fn) {
    listeners.push(fn);
    return () => { const i = listeners.indexOf(fn); if (i >= 0) listeners.splice(i, 1); };
  };
  // Switch the active model. params is required the first time a kind is set; later it may be omitted
  // to switch back to that kind's stored params. Params are only ever whole models (never mid-write).
  // info (optional, with new params): {seed, steps, val_loss, trained_on} as strings, kept for TG.modelFile.
  TG.setModel = function (kind, params, info) {
    if (params) { state.models[kind] = params; state.info[kind] = info || null; }
    if (!state.models[kind]) throw new Error('setModel: no ' + kind + ' model yet');
    state.kind = kind;
    state.params = state.models[kind];
    for (const fn of listeners.slice()) {
      try { fn(state); } catch (e) { console.error(e); }
    }
    if (typeof globalThis.dispatchEvent === 'function' && typeof CustomEvent === 'function')
      globalThis.dispatchEvent(new CustomEvent('tg:model', { detail: { kind, params: state.params } }));
  };

  // ---- the shipped model: active until the reader trains their own (DESIGN §6.4) ----
  if (TG.PRETRAINED_B64 && TG.loadModel) {
    try {
      const m = TG.loadModel(TG.st.fromB64(TG.PRETRAINED_B64));
      if (state.vocab && m.vocab.itos.join('\u0000') !== state.vocab.itos.join('\u0000'))
        throw new Error('pretrained.js vocab does not match data.js');
      const md = TG.st.decode(TG.st.fromB64(TG.PRETRAINED_B64)).metadata;
      TG.setModel('pretrained', m.params, { seed: md.seed, steps: md.steps, val_loss: md.val_loss, trained_on: md.trained_on });
    } catch (e) { console.error('tiny.gpt: pretrained model not loaded:', e); }
  }

  // ---- the model file (DESIGN §7.3) ----
  // safetensors bytes with GPT-2 tensor names (TG.layout order) and __metadata__ vocab, config, types plus meta
  // (all string values). opts.dtype: 'F32' (default, the downloadable file) or 'F16' (what pretrained.js ships).
  TG.modelBytes = function (params, vocab, cfg, types, meta, opts) {
    const tensors = {};
    for (const { name, shape } of TG.layout(cfg)) tensors[name] = { data: params[name], shape };
    return TG.st.encode(tensors, Object.assign({
      vocab: JSON.stringify(vocab.itos),
      config: JSON.stringify({ d: cfg.d, L: cfg.L, H: cfg.H, T: cfg.T, V: cfg.V }),
      types: JSON.stringify(types),
    }, meta), { dtype: (opts && opts.dtype) || 'F32' });
  };
  // The active model as a download: {name: 'tiny-gpt-<kind>.safetensors', bytes (F32)}. created = now (ISO).
  // src (optional): {kind, params, vocab, cfg, info} for a model that is not the active one and has its own
  // vocabulary (the §13 playground), written the same way.
  TG.modelFile = function (now, src) {
    const m = src || { kind: state.kind, params: state.params, vocab: state.vocab, cfg: state.cfg, info: state.info[state.kind] };
    const kind = m.kind, info = m.info;
    if (!m.params || !m.vocab) throw new Error('modelFile: no active model');
    if (!info) throw new Error('modelFile: the ' + kind + ' model has no record of its seed, steps and val_loss');
    const meta = { seed: info.seed, steps: info.steps, val_loss: info.val_loss, trained_on: info.trained_on, created: (now || new Date()).toISOString() };
    for (const k of Object.keys(meta)) if (typeof meta[k] !== 'string') throw new Error('modelFile: ' + k + ' is not a string');
    return { name: 'tiny-gpt-' + kind + '.safetensors', bytes: TG.modelBytes(m.params, m.vocab, m.cfg, m.vocab.types, meta) };
  };

  // ---- pause gate (tab hidden) ----
  // on(fn) calls fn(paused) on every change (pause while paused is not one); returns an unsubscribe.
  TG.gate = function () {
    let paused = false, waiters = [];
    const listeners = new Set();
    const tell = () => listeners.forEach((f) => f(paused));
    return {
      get paused() { return paused; },
      pause() { if (paused) return; paused = true; tell(); },
      resume() { if (!paused) return; paused = false; tell(); const w = waiters; waiters = []; w.forEach((f) => f()); },
      wait() { return paused ? new Promise((r) => waiters.push(r)) : null; },
      on(fn) { listeners.add(fn); return () => listeners.delete(fn); },
    };
  };

  // ---- one training run ----
  // o.create(): Promise<trainer>  (trainer: run(n), step, gpuMsTotal, device?.lost, destroy())
  // o.checkpoint(trainer, step, recentLosses): Promise<record>  (called at step 0 and every o.every steps)
  // o.finish(trainer): Promise<params>  (after the last step)
  // o.getMode(): 'watch' | 'full', read before every chunk so the toggle takes effect live
  // o.onStart(trainer), o.onChunk(res, stats), o.onCheckpoint(rec, stats), o.onEnd(result)
  //   stats = {step, activeMs, gpuMs, stepsPerSec}; result = {status: 'done'|'cancelled'|'error', error?, lost?, params?, stats}
  // o.gate: TG.gate(); o.now(), o.sleep(ms): injectable clock (tests). Any rejection is fatal for the run.
  TG.trainRun = function (o) {
    const steps = o.steps, every = o.every || TG.CHECKPOINT_EVERY, pace = o.pace || TG.PACE;
    const now = o.now || (() => performance.now());
    const sleep = o.sleep || ((ms) => new Promise((r) => setTimeout(r, ms)));
    const gate = o.gate || TG.gate();
    const LOST = {}, CANCEL = {};
    let cancelled = false, wakeCancel, lostInfo = null;
    const cancelP = new Promise((r) => { wakeCancel = () => r(CANCEL); });
    let lostP = new Promise(() => {});
    const run = { trainer: null, status: 'running', owner: o.owner || null, cancel() { cancelled = true; wakeCancel(); } };
    let activeMs = 0;
    // time spent paused (tab hidden), on the run's clock; a chunk in flight when the tab hides keeps going,
    // so its paused part is taken back out of activeMs
    let pausedMs = 0, pausedAt = gate.paused ? now() : null;
    const offGate = gate.on ? gate.on((p) => {
      if (p) pausedAt = now();
      else if (pausedAt != null) { pausedMs += now() - pausedAt; pausedAt = null; }
    }) : () => {};
    const pausedSoFar = () => pausedMs + (pausedAt != null ? now() - pausedAt : 0);
    const stats = (tr) => ({ step: tr.step, activeMs, gpuMs: tr.gpuMsTotal || 0, stepsPerSec: activeMs > 0 ? tr.step / (activeMs / 1000) : 0 });
    // await p, but give up if the device is lost (p may never settle then); p's own rejection is observed
    const guard = async (p) => {
      p.catch(() => {});
      const v = await Promise.race([p, lostP]);
      if (v === LOST) throw Object.assign(new Error('GPU device lost'), { lost: true, info: lostInfo });
      return v;
    };
    // sleep or wait, interrupted by cancel
    const pauseFor = (p) => (p ? Promise.race([p, cancelP]) : null);

    run.done = (async () => {
      let tr = null, result;
      try {
        tr = await o.create();
        run.trainer = tr;
        if (tr.device && tr.device.lost) lostP = tr.device.lost.then((info) => { lostInfo = info; return LOST; });
        if (cancelled) throw CANCEL;
        if (o.onStart) o.onStart(tr);
        let rec = await guard(o.checkpoint(tr, tr.step, []));
        if (o.onCheckpoint) o.onCheckpoint(rec, stats(tr));
        let recent = [];
        while (tr.step < steps) {
          const w = gate.wait();
          if (w) await pauseFor(w);
          if (cancelled) throw CANCEL;
          const t0 = now(), p0 = pausedSoFar();
          const mode = o.getMode ? o.getMode() : 'watch', p = pace[mode] || pace.watch;
          const nextCp = (Math.floor(tr.step / every) + 1) * every;
          const n = Math.min(p.steps, steps - tr.step, nextCp - tr.step);
          const res = await guard(tr.run(n));
          for (const l of res.losses) recent.push(l);
          if (cancelled) throw CANCEL;
          if (tr.step % every === 0 || tr.step >= steps) {
            rec = await guard(o.checkpoint(tr, tr.step, recent));
            recent = [];
            if (cancelled) throw CANCEL;
          }
          const left = p.tickMs - (now() - t0);
          if (left > 0) await pauseFor(sleep(left));
          if (cancelled) throw CANCEL;
          activeMs += Math.max(0, now() - t0 - (pausedSoFar() - p0));
          if (o.onChunk) o.onChunk(res, stats(tr));
          if (rec && rec.step === tr.step && o.onCheckpoint) o.onCheckpoint(rec, stats(tr));
          if (cancelled) throw CANCEL;
        }
        const params = o.finish ? await guard(o.finish(tr)) : null;
        result = { status: 'done', params, stats: stats(tr) };
      } catch (e) {
        // a lost device often shows up first as a rejected mapAsync; give device.lost a moment to settle
        if (e !== CANCEL && !cancelled && !lostInfo && tr && tr.device && tr.device.lost) {
          try { await Promise.race([lostP, sleep(300)]); } catch (e2) { /* ignore */ }
        }
        if (e === CANCEL || (cancelled && !(e && e.lost))) result = { status: 'cancelled', stats: tr ? stats(tr) : null };
        else result = { status: 'error', error: e, lost: !!(e && e.lost) || !!lostInfo, stats: tr ? stats(tr) : null };
      }
      offGate();
      run.status = result.status;
      if (tr) { try { tr.destroy(); } catch (e) { /* already gone */ } }
      if (TG.runs.current === run) { TG.runs.current = null; runChanged(); }
      if (o.onEnd) { try { o.onEnd(result); } catch (e) { console.error(e); } }
      return result;
    })();
    return run;
  };

  // At most one run on the whole page (nursery, overfit lab, one-vs-eight). start() while a run exists returns
  // null (the press is ignored). o.owner names the demo that started it (run.owner), so the others can say who
  // is training. TG.onRun(fn) calls fn(TG.runs.current) whenever a run starts or ends; returns an unsubscribe.
  const runListeners = [];
  TG.onRun = function (fn) {
    runListeners.push(fn);
    return () => { const i = runListeners.indexOf(fn); if (i >= 0) runListeners.splice(i, 1); };
  };
  function runChanged() {
    for (const fn of runListeners.slice()) {
      try { fn(TG.runs.current); } catch (e) { console.error(e); }
    }
  }
  TG.runs = {
    current: null,
    start(o) {
      if (this.current) return null;
      const r = TG.trainRun(o);
      if (r.status === 'running') { this.current = r; runChanged(); }
      return r;
    },
    // cancel the current run and wait until its trainer is destroyed
    async stop() {
      const r = this.current;
      if (!r) return null;
      r.cancel();
      return r.done;
    },
  };

  // ---- the two lab runs of §11 and §12 (ledger R7; replay.js was recorded with exactly these) ----
  // Each setup: {vocab, cfg, train, val: [typeIdx, name][], steps, hp, seed}. hp is the main run's with steps 1500,
  // so the cosine runs over 1500 steps after the same 100-step warm-up.
  TG.LAB_STEPS = 1500;
  TG.OVERFIT_PER_TYPE = 50;
  const labHp = () => Object.assign({}, TG.HP, { steps: TG.LAB_STEPS });
  TG.labSetup = {
    // overfit: the first 50 train names of each type in data.js order, the full main validation split, main vocab/cfg
    overfit(D, vocab, cfg) {
      const per = D.types.map(() => 0);
      const train = D.train.filter((r) => per[r[0]]++ < TG.OVERFIT_PER_TYPE);
      return { vocab, cfg, train, val: D.val, steps: TG.LAB_STEPS, hp: labHp(), seed: 1 };
    },
    // grasses-only: the 🌾 train and validation names of the main split, a vocab built from them with types [🌾]
    // (so 🌾 is type 0 here), main cfg (T 26, d 64, L 2, H 4)
    grasses(D) {
      const g = D.types.findIndex((t) => t.emoji === '🌾');
      const train = D.train.filter((r) => r[0] === g).map((r) => [0, r[1]]);
      const val = D.val.filter((r) => r[0] === g).map((r) => [0, r[1]]);
      const vocab = TG.buildVocab({ types: ['🌾'], names: train.concat(val).map((r) => r[1]) });
      return { vocab, cfg: TG.cfgFor(vocab), train, val, steps: TG.LAB_STEPS, hp: labHp(), seed: 1, mainType: g };
    },
  };
  // [typeIdx, name][] -> the flat Int32Array of rows (T + 1 each) the GPU trainer takes
  TG.encodeRows = function (vocab, cfg, list) {
    const a = new Int32Array(list.length * (cfg.T + 1));
    list.forEach(([ti, name], i) => a.set(TG.encodeRow(vocab, ti, name, cfg.T), i * (cfg.T + 1)));
    return a;
  };

  // ---- the checkpoint record (shared with the replay): {step, trainLoss, valLoss, names: string[nTypes][5]} ----
  // Names are sampled on the CPU from params with temperature 0.8 and a generator seeded by the step,
  // so the same params always give the same names.
  TG.sampleNames = function (P, cfg, vocab, step, perType) {
    const r = TG.rng(1000 + step), k = perType || 5, nT = Math.max(1, vocab.nTypes);
    const out = [];
    for (let t = 0; t < nT; t++) {
      const list = [];
      for (let i = 0; i < k; i++) list.push(TG.sample(P, cfg, vocab, vocab.nTypes ? t : null, { temp: 0.8, r }));
      out.push(list);
    }
    return out;
  };
  const mean = (a) => (a.length ? a.reduce((s, v) => s + v, 0) / a.length : null);
  TG.checkpointRecord = function (step, recentLosses, valLoss, names) {
    return { step, trainLoss: mean(Array.from(recentLosses)), valLoss, names };
  };
})(globalThis.TG = globalThis.TG || {});
