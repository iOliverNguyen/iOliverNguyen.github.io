// demos/nursery.js: §9, the signature demo. A real GPT trains on the reader's GPU; every 100 steps the page
// copies the weights back, samples 5 names per type on the CPU, and adds a row to the 8-column grid.
// Needs ui.js and state.js (and through them data.js, tokenizer.js, model.js, judge.js, gpu.js).
(function (TG) {
  'use strict';
  const { $, $$, RED, FG, MUTED, fgA, srStatus, srKey, int, mt, meq, setup, radio, matUpdater, mathUpdater, tex, modelChip, badge, pyWeights, W_PRELUDE, reducedMotion } = TG.ui;
  const root = $('#nursery');
  if (!root) return;

  const S = TG.state, vocab = S.vocab, cfg = S.cfg, HP = TG.HP, types = TG.DATA.types;
  const nT = types.length;
  const enc = (list) => {
    const a = new Int32Array(list.length * (cfg.T + 1));
    list.forEach(([ti, name], i) => a.set(TG.encodeRow(vocab, ti, name, cfg.T), i * (cfg.T + 1)));
    return a;
  };
  let rows = null; // encoded train/val rows, built on first Train
  const judge = TG.judge.build(types.map((_, i) => TG.DATA.train.filter((r) => r[0] === i).map((r) => r[1])));
  const gate = TG.gate();

  // ---- view state ----
  const SEED = 1;       // the init and batch-order seed of every nursery run (the pretrained model's too)
  const init = TG.initParams(cfg, SEED);
  let H = null;          // the live/last run's history: {checkpoints, losses (mean per 10 steps), meta}
  let stepLoss = [];     // per-step train losses of the current run (for the 10-step buckets)
  let live = null;       // {step, loss, sps, activeMs, gpuMs} of the current run
  let cur = { P: init, grads: null, step: 0 }; // latest params copied back (init before any run)
  let sel = null;        // selected checkpoint index (null = follow the latest)
  let pace = 'watch';
  let real = null;       // Set<string>[] once real.js is loaded
  let message = null;    // {kind: 'lost'|'error'|'nogpu', text}
  let busy = false;      // Train/Reset in progress (between press and run start / cleanup)

  const btnTrain = $('#nu-train'), btnReset = $('#nu-reset');
  const statusEl = $('#nu-status'), noticeEl = $('#nu-notice');
  const gridWrap = $('#nu-gridwrap'), grid = $('#nu-grid'), detail = $('#nu-detail');
  const stripEl = $('#nu-strip'), shareEl = $('#nu-share');
  const scrub = $('#nu-scrub'), scrubOut = $('#nu-scrubout'), btnLive = $('#nu-live');
  const lossCv = $('#nu-loss'), LW = 440, LH = 170, lctx = setup(lossCv, LW, LH);
  modelChip($('#nu-model'));

  // ---- the grid ----
  const meters = [];
  function buildHeader() {
    grid.textContent = '';
    const corner = document.createElement('div'); corner.className = 'nh nstep'; corner.textContent = 'step';
    grid.appendChild(corner);
    types.forEach((t, i) => {
      const h = document.createElement('div'); h.className = 'nh';
      h.innerHTML = '<div class="nemo"></div><div class="nlab"></div><div class="meter" title="style match"><div></div></div><div class="nmv"></div>';
      h.querySelector('.nemo').textContent = t.emoji;
      h.querySelector('.nlab').textContent = t.label;
      meters[i] = { bar: h.querySelector('.meter > div'), val: h.querySelector('.nmv') };
      grid.appendChild(h);
    });
  }
  const isReal = (ti, name) => !!(real && real[ti] && real[ti].has(name));
  function addRow(rec, idx) {
    const st = document.createElement('div'); st.className = 'nc nstep'; st.textContent = int(rec.step);
    st.dataset.i = idx;
    grid.appendChild(st);
    rec.names.forEach((list, ti) => {
      const c = document.createElement('div'); c.className = 'nc'; c.dataset.i = idx; c.dataset.t = ti;
      c.textContent = list[0] || ' ';
      grid.appendChild(c);
    });
  }
  function markRows() {
    const i = selIndex();
    for (const c of $$('.nc', grid)) {
      c.classList.toggle('sel', H && H.checkpoints.length > 1 && +c.dataset.i === i && sel !== null);
      if (c.dataset.t != null) {
        const rec = H ? H.checkpoints[+c.dataset.i] : null;
        c.classList.toggle('real', !!rec && isReal(+c.dataset.t, rec.names[+c.dataset.t][0]));
      }
    }
  }
  function follow() {
    // keep the newest row in view unless the reader scrolled up to look at older ones
    const nearBottom = gridWrap.scrollHeight - gridWrap.scrollTop - gridWrap.clientHeight < 80;
    if (nearBottom || !gridWrap._touched) gridWrap.scrollTo({ top: gridWrap.scrollHeight, behavior: reducedMotion() ? 'auto' : 'smooth' });
  }
  gridWrap.addEventListener('wheel', () => { gridWrap._touched = true; }, { passive: true });
  gridWrap.addEventListener('touchstart', () => { gridWrap._touched = true; }, { passive: true });
  grid.addEventListener('click', (e) => {
    const c = e.target.closest('.nc');
    if (!c || !H || TG.runs.current || scrub.disabled) return;
    select(+c.dataset.i);
  });

  // ---- growing up at a glance: the first name of each type at step 0, 500 and the last checkpoint ----
  // Shown once a run is done, so the finished state shows gibberish -> names without scrolling.
  // Wide screens: one row per step, a column per type. Narrow screens: one row per type, a column per step.
  const narrow = globalThis.matchMedia ? matchMedia('(max-width: 600px)') : { matches: false, addEventListener() {} };
  function renderStrip() {
    stripEl.textContent = '';
    if (!H || !H.meta.done || !H.checkpoints.length) { stripEl.hidden = true; return; }
    const cps = H.checkpoints, picks = [];
    for (const s of [0, 500, cps[cps.length - 1].step]) {
      const i = cps.findIndex((c) => c.step === s);
      if (i >= 0 && !picks.includes(i)) picks.push(i);
    }
    stripEl.hidden = false;
    const h = document.createElement('div'); h.className = 'nstrip-h';
    h.textContent = 'growing up, at a glance: ' + picks.map((i) => 'step ' + int(cps[i].step)).join(' → ');
    const g = document.createElement('div'); g.className = 'nstrip-g';
    const cell = (cls, text, i) => {
      const c = document.createElement('div'); c.className = cls; c.textContent = text;
      if (i != null) c.dataset.i = i;
      g.appendChild(c); return c;
    };
    const name = (i, t) => {
      const n = cps[i].names[t][0] || '\u00a0', c = cell('ns-n', n, i);
      if (isReal(t, n)) c.classList.add('real');
    };
    if (!narrow.matches) {
      g.style.gridTemplateColumns = '4.4rem repeat(' + nT + ', minmax(0, 1fr))';
      cell('ns-k', '');
      types.forEach((t) => cell('ns-e', t.emoji));
      for (const i of picks) { cell('ns-k', 'step ' + int(cps[i].step), i); types.forEach((_, t) => name(i, t)); }
    } else {
      g.style.gridTemplateColumns = '1.8rem repeat(' + picks.length + ', minmax(0, 1fr))';
      cell('ns-k', '');
      for (const i of picks) cell('ns-k', 'step ' + int(cps[i].step), i);
      types.forEach((t, ti) => { cell('ns-e', t.emoji); for (const i of picks) name(i, ti); });
    }
    stripEl.append(h, g);
  }
  narrow.addEventListener('change', renderStrip);
  stripEl.addEventListener('click', (e) => {
    const c = e.target.closest('[data-i]');
    if (c && H && !TG.runs.current && !scrub.disabled) select(+c.dataset.i);
  });

  // ---- detail: all 5 names of the selected checkpoint, with badges ----
  function renderDetail() {
    detail.textContent = '';
    const rec = selRec();
    const names = rec ? rec.names : preNames;
    const style = judge.styleMatch(names);
    types.forEach((t, ti) => {
      const card = document.createElement('div'); card.className = 'ncard';
      const h = document.createElement('div'); h.className = 'ncard-h';
      h.textContent = t.emoji + ' ' + t.label;
      card.appendChild(h);
      const ul = document.createElement('ul');
      for (const name of names[ti]) {
        const li = document.createElement('li');
        // a live run's New! names open the share card (DESIGN §7.1). Not the replay, not the untrained preview, and
        // not a real name or one not yet checked against the real lists: the card says "invented by"
        const s = document.createElement(rec && name && shareTimes() && real && real[ti] && !real[ti].has(name) ? 'button' : 'span');
        s.textContent = name || '(empty)';
        if (s.tagName === 'BUTTON') {
          s.type = 'button'; s.className = 'nmlink'; s.title = 'share this name';
          s.onclick = () => share(ti, name);
        }
        li.appendChild(s);
        const b = badge(real, ti, name, t.label);
        if (b) li.appendChild(b);
        ul.appendChild(li);
      }
      card.appendChild(ul);
      detail.appendChild(card);
      meters[ti].bar.style.width = (style.perType[ti] * 100).toFixed(0) + '%';
      meters[ti].val.textContent = Math.round(style.perType[ti] * 5) + '/5';
    });
  }

  // ---- share a creature (DESIGN §7.1): the selected checkpoint's step and the times it took to get there ----
  const shareTimes = () => (H && H.times && !H.meta.replay ? H.times[selIndex()] : null);
  function share(ti, name) {
    const t = shareTimes(), rec = selRec();
    if (!t || !rec) return;
    TG.share.panel(shareEl, { name, emoji: types[ti].emoji, step: rec.step, wallMs: t.wallMs, gpuMs: t.gpuMs }, {});
  }

  // ---- loss curve: train (mean of every 10 steps, dark) and validation (at checkpoints, red) ----
  const Y0 = 1, Y1 = 3.8;
  function drawLoss() {
    const c = lctx, l = 30, r = 8, t = 10, b = 20, w = LW - l - r, h = LH - t - b;
    const X = (s) => l + s / HP.steps * w, Y = (v) => t + (1 - (Math.min(Y1, Math.max(Y0, v)) - Y0) / (Y1 - Y0)) * h;
    c.clearRect(0, 0, LW, LH);
    c.fillStyle = '#fff'; c.fillRect(0, 0, LW, LH);
    c.font = '10.5px JetBrains Mono, monospace'; c.textBaseline = 'middle';
    for (const v of [1, 2, 3]) {
      c.strokeStyle = fgA(0.08); c.lineWidth = 1; c.beginPath(); c.moveTo(l, Y(v)); c.lineTo(LW - r, Y(v)); c.stroke();
      c.fillStyle = MUTED; c.textAlign = 'right'; c.fillText(String(v), l - 6, Y(v));
    }
    c.textAlign = 'center'; c.textBaseline = 'top';
    for (const s of [0, 1000, 2000, 3000, 4000]) c.fillText(s ? (s / 1000) + 'k' : '0', X(s), LH - b + 5);
    c.textAlign = 'left'; c.textBaseline = 'top'; c.fillText('loss', l + 4, t);
    if (H) {
      const sc = selRec();
      if (sc && sel !== null) {
        c.save(); c.setLineDash([4, 4]); c.strokeStyle = fgA(0.45); c.beginPath(); c.moveTo(X(sc.step), t); c.lineTo(X(sc.step), t + h); c.stroke(); c.restore();
      }
      c.strokeStyle = FG; c.globalAlpha = 0.7; c.lineWidth = 1.3; c.beginPath();
      H.losses.forEach((v, i) => { const x = X(i * 10 + 10), y = Y(v); i ? c.lineTo(x, y) : c.moveTo(x, y); });
      c.stroke(); c.globalAlpha = 1;
      const cps = H.checkpoints.filter((k) => k.valLoss != null);
      c.strokeStyle = RED; c.fillStyle = RED; c.lineWidth = 2; c.beginPath();
      cps.forEach((k, i) => { const x = X(k.step), y = Y(k.valLoss); i ? c.lineTo(x, y) : c.moveTo(x, y); });
      c.stroke();
      for (const k of cps) { c.beginPath(); c.arc(X(k.step), Y(k.valLoss), 2.2, 0, 2 * Math.PI); c.fill(); }
    }
  }

  // ---- status line (rewritten every chunk; a screen reader hears it only at each 1,000 steps and the end) ----
  const say = srStatus(statusEl);
  function setStatus() {
    paintStatus();
    say(srKey(message, live, H && H.meta.done, statusEl.textContent), statusEl.textContent);
  }
  function paintStatus() {
    statusEl.textContent = '';
    if (message) {
      if (message.kind === 'lost') {
        statusEl.append('The GPU stopped (device lost). Press ');
        const b = document.createElement('strong'); b.textContent = 'Train'; statusEl.append(b, ' to start again.');
      } else statusEl.textContent = message.text;
      statusEl.classList.add('warn');
      return;
    }
    statusEl.classList.remove('warn');
    if (replayMode && !live) { statusEl.textContent = TG.REPLAY ? 'replay · the recorded run plays once it is on screen' : 'replay · loading the recorded run…'; return; }
    if (live && live.replay) {
      // the recorded run: step and loss as it plays, its own wall and GPU times once it's done
      const parts = ['replay', 'step ' + int(live.step)];
      if (live.loss != null) parts.push('loss ' + live.loss.toFixed(2));
      if (H && H.meta.done) parts.push('trained in ' + Math.round(H.meta.wallMs / 1000) + ' s', (H.meta.gpuMs / 1000).toFixed(1) + ' s of GPU work');
      statusEl.textContent = parts.join(' · ');
      return;
    }
    if (!live) { statusEl.textContent = 'step 0 · random weights' + (gpuOk === false || document.documentElement.classList.contains('nogpu') ? '' : ' · press Train to start'); return; }
    const parts = ['step ' + int(live.step)];
    if (live.loss != null) parts.push('loss ' + live.loss.toFixed(2));
    if (live.sps) parts.push(Math.round(live.sps) + ' steps/s');
    if (live.activeMs) parts.push('trained in ' + Math.round(live.activeMs / 1000) + ' s');
    if (live.step > 0) parts.push((live.gpuMs / 1000).toFixed(1) + ' s of GPU work');
    if (live.paused) parts.push('paused while this tab is hidden');
    statusEl.textContent = parts.join(' · ');
  }

  // ---- scrubber ----
  const selIndex = () => (H ? (sel === null ? H.checkpoints.length - 1 : sel) : -1);
  const selRec = () => (H && H.checkpoints.length ? H.checkpoints[selIndex()] : null);
  function select(i) {
    if (!H) return;
    const last = H.checkpoints.length - 1;
    sel = i >= last ? null : Math.max(0, i);
    scrub.value = String(selIndex());
    const rec = selRec();
    scrubOut.textContent = rec ? 'step ' + int(rec.step) + (rec.valLoss != null ? ' · val loss ' + rec.valLoss.toFixed(2) : '') : '';
    btnLive.disabled = sel === null;
    renderDetail(); markRows(); drawLoss();
    const row = grid.querySelector(`.nc.nstep[data-i="${selIndex()}"]`);
    if (row && sel !== null) {
      const top = row.offsetTop - gridWrap.clientHeight / 2;
      gridWrap.scrollTo({ top, behavior: 'auto' });
    }
  }
  scrub.addEventListener('input', () => select(+scrub.value));
  btnLive.addEventListener('click', () => select(Infinity));
  function scrubberEnabled(on) {
    scrub.disabled = !on || !H || H.checkpoints.length < 2;
    root.classList.toggle('scrubbable', !scrub.disabled);
    if (H) { scrub.max = String(Math.max(0, H.checkpoints.length - 1)); scrub.value = String(selIndex()); }
    btnLive.disabled = scrub.disabled || sel === null;
  }

  // ---- the step-0 row before any run: the same names the run's first checkpoint will sample ----
  const preNames = TG.sampleNames(init, cfg, vocab, 0);
  function showIdle() {
    H = null; sel = null; live = null; stepLoss = []; cur = { P: init, grads: null, step: 0 };
    shareEl.hidden = true; shareEl.textContent = '';
    gridWrap._touched = false;
    buildHeader();
    addRow({ step: 0, names: preNames }, 0);
    scrub.value = '0'; scrubOut.textContent = '';
    scrubberEnabled(false);
    renderDetail(); drawLoss(); setStatus(); matUp(); mathUp(); renderStrip();
  }

  // ---- training ----
  async function checkpoint(tr, step, recent) {
    const P = await tr.readParams();
    const valLoss = await tr.evalLoss('val');
    const grads = step > 0 && matUp.isOpen && matUp.isOpen() ? await tr.readGrads() : null;
    const names = TG.sampleNames(P, cfg, vocab, step);
    cur = { P, grads: grads || cur.grads, step };
    return TG.checkpointRecord(step, recent, valLoss, names);
  }
  function onChunk(res, st) {
    const s0 = res.step - res.losses.length;
    for (let i = 0; i < res.losses.length; i++) stepLoss[s0 + i] = res.losses[i];
    while ((H.losses.length + 1) * 10 <= res.step) {
      const b = H.losses.length * 10;
      let sum = 0; for (let i = b; i < b + 10; i++) sum += stepLoss[i];
      H.losses.push(sum / 10);
    }
    const tail = stepLoss.slice(Math.max(0, res.step - 50), res.step);
    live = { step: res.step, loss: tail.reduce((a, v) => a + v, 0) / tail.length, sps: st.stepsPerSec, activeMs: st.activeMs, gpuMs: st.gpuMs, paused: gate.paused };
    H.meta.wallMs = st.activeMs; H.meta.gpuMs = st.gpuMs;
    setStatus(); drawLoss(); matUp(); mathUp();
  }
  function onCheckpoint(rec, st) {
    if (H.checkpoints.length && H.checkpoints[H.checkpoints.length - 1].step === rec.step) return;
    H.checkpoints.push(rec);
    if (H.times) H.times.push({ wallMs: st ? st.activeMs : 0, gpuMs: st ? st.gpuMs : 0 });
    if (rec.step === 0) { grid.querySelectorAll('.nc').forEach((c) => c.remove()); }
    addRow(rec, H.checkpoints.length - 1);
    markRows(); renderDetail(); drawLoss(); follow();
  }
  function onEnd(r) {
    root.classList.remove('running');
    btnTrain.classList.remove('on');
    if (r.status === 'done') {
      H.meta.done = true;
      // provenance for §14's Download: this run's seed, steps, and the GPU's loss on the 999 validation names at the last checkpoint
      const last = H.checkpoints[H.checkpoints.length - 1];
      TG.setModel('yours', r.params, { seed: String(SEED), steps: String(last.step), val_loss: last.valLoss.toFixed(4), trained_on: TG.TRAINED_ON });
      cur.P = r.params;
      scrubberEnabled(true);
      renderStrip();
      TG.loadReal().then((sets) => { real = sets; renderDetail(); markRows(); renderStrip(); }).catch(() => { /* badges stay off */ });
    } else if (r.status === 'error') {
      message = r.lost ? { kind: 'lost' } : { kind: 'error', text: errorText(r.error) };
      if (!r.lost) console.warn('tiny.gpt: training stopped:', r.error);
    }
    setStatus(); matUp();
  }
  function errorText(e) {
    if (e instanceof TG.gpu.LimitError) return `Your GPU can't run this trainer: its ${e.limit} is ${int(e.have)}, and training needs ${int(e.need)}.`;
    return 'Training stopped (' + (e && e.message ? e.message : String(e)) + '). Press Train to start again.';
  }

  async function train() {
    if (TG.runs.current || busy || btnTrain.disabled) return; // one run at a time; presses during a run are ignored
    busy = true;
    try {
      message = null;
      showIdle();
      if (!rows) rows = { train: enc(TG.DATA.train), val: enc(TG.DATA.val) };
      H = { checkpoints: [], losses: [], times: [], meta: { wallMs: 0, gpuMs: 0, steps: HP.steps, done: false } };
      S.history = H;
      live = { step: 0, loss: null, sps: 0, activeMs: 0, gpuMs: 0 };
      statusEl.textContent = 'starting the GPU…';
      root.classList.add('running'); btnTrain.classList.add('on');
      const run = TG.runs.start({
        owner: 'nursery', steps: HP.steps, gate, getMode: () => pace,
        create: () => TG.gpu.Trainer.create({ cfg, params: init, trainRows: rows.train, valRows: rows.val, hp: HP, seed: SEED }),
        checkpoint, finish: (tr) => tr.readParams(),
        onStart: () => setStatus(), onChunk, onCheckpoint, onEnd,
      });
      if (!run) { root.classList.remove('running'); btnTrain.classList.remove('on'); }
    } finally { busy = false; }
  }
  async function reset() {
    if (replayMode) { if (TG.REPLAY) playReplay(); return; }
    if (busy) return;
    busy = true;
    try {
      if (TG.runs.current && TG.runs.current.owner === 'nursery') await TG.runs.stop(); // cancels and waits until the trainer is destroyed; never another demo's run
      message = gpuOk === false ? message : null;
      if (S.history === H) S.history = null;
      showIdle();
      root.classList.remove('running'); btnTrain.classList.remove('on');
    } finally { busy = false; }
  }
  btnTrain.addEventListener('click', train);
  btnReset.addEventListener('click', reset);
  radio($$('[data-pace]', root), (b) => { pace = b.dataset.pace; });

  // pause while the tab is hidden; resume when it's back (the loop just continues, no catch-up burst)
  document.addEventListener('visibilitychange', () => {
    if (document.hidden) { gate.pause(); if (live && TG.runs.current) { live.paused = true; setStatus(); } }
    else { gate.resume(); if (live) { live.paused = false; setStatus(); } }
  });

  // ---- ▦ Numbers: lr, loss, gradient norm per tensor ----
  const norm = (a) => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * a[i]; return Math.sqrt(s); };
  const matUp = matUpdater('nursery', () => {
    const step = live ? live.step : 0;
    if (!live || step === 0) return '<p class="small">' + TG.ui.pressTrain('the numbers appear after the first 100 steps') + '</p>';
    const lr = TG.lrAt(Math.max(0, step - 1), HP);
    const scal = (name, v) => `<div class="mt"><div class="mt-h">${name}</div><span class="mscalar">${v}</span></div>`;
    let h = meq([scal('step t', int(step)), scal('learning rate η', lr.toExponential(2)), scal('train loss', live.loss.toFixed(3)),
      scal('val loss', H && H.checkpoints.length ? H.checkpoints[H.checkpoints.length - 1].valLoss.toFixed(3) : '…')]);
    if (cur.grads) {
      const names = TG.layout(cfg).map((t) => t.name);
      const m = names.map((n) => [norm(cur.grads[n]), norm(cur.P[n])]);
      h += meq([mt('‖gradient‖, ‖weights‖ per tensor at step ' + int(cur.step), m, { rows: names.map((n) => `<code>${n}</code>`), cols: ['‖g‖', '‖w‖'], d: 3 })]);
    } else h += '<p class="small">Gradient norms are read from the GPU at the next checkpoint (every 100 steps) while this drawer is open.</p>';
    return h;
  });

  // ---- ∑ Math: AdamW with the current numbers ----
  const mathUp = mathUpdater('nursery', () => {
    const t = live && live.step ? live.step : 1, lr = TG.lrAt(t - 1, HP);
    const b1t = 1 - Math.pow(HP.beta1, t), b2t = 1 - Math.pow(HP.beta2, t);
    tex($('#nu-tex'), `t = ${t},\\quad \\eta_t = ${lr.toExponential(2).replace(/e(-?\d+)/, '\\times 10^{$1}')},\\quad 1-\\eta_t\\lambda = ${(1 - lr * HP.weightDecay).toFixed(6)},\\quad 1-\\beta_1^{\\,t} = ${b1t.toFixed(4)},\\quad 1-\\beta_2^{\\,t} = ${b2t.toFixed(4)}`);
  });

  // ---- 🐍 Python: NumPy forward pass on one name, against the CPU loss ----
  PYHOOKS.nursery = {
    prelude: W_PRELUDE,
    inject() {
      const P = S.params || cur.P;
      const model = S.params ? S.kind : (cur.step ? 'nursery, step ' + cur.step : 'random start (step 0)');
      // the model's own most recent 🐸 name, else a real one
      const frog = types.findIndex((t) => t.emoji === '🐸');
      const rec = H && H.checkpoints.length ? H.checkpoints[H.checkpoints.length - 1] : null;
      let name = rec && rec.names[frog].find((n) => n && [...n].length <= cfg.T - 1);
      if (!name || name.length < 2) name = 'slender bush frog';
      const row = TG.encodeRow(vocab, frog, name, cfg.T);
      return { W: pyWeights(P, cfg), vocab: vocab.itos.slice(), cfg: { V: cfg.V, T: cfg.T, d: cfg.d, L: cfg.L, H: cfg.H }, name, type_idx: frog, cpu_loss: TG.batchLoss(P, cfg, [row]), model };
    },
  };

  // ---- without WebGPU: play the recorded main run (DESIGN §6.4) ----
  // Train stays disabled, the label stays visible, the status line says replay, and the times shown are
  // the recorded run's own. Reset becomes Replay. The recording plays once the nursery is on screen.
  const REPLAY_LABEL = TG.ui.REPLAY_LABEL;
  const REPLAY_TICK = { watch: 20, full: 200 }; // recorded steps per 100 ms
  let replayMode = false, replayTimer = null, onScreen = false;
  function playReplay() {
    clearTimeout(replayTimer);
    const R = TG.REPLAY.main, steps = R.meta.steps;
    showIdle();
    H = { checkpoints: [], losses: [], meta: { wallMs: R.meta.wallMs, gpuMs: R.meta.gpuMs, steps, done: false, replay: true } };
    live = { step: 0, loss: null, replay: true };
    let step = 0, ci = 0;
    const tick = () => {
      if (document.hidden) { replayTimer = setTimeout(tick, 250); return; }
      step = reducedMotion() ? steps : Math.min(steps, step + (REPLAY_TICK[pace] || REPLAY_TICK.watch));
      while ((H.losses.length + 1) * 10 <= step && H.losses.length < R.losses.length) H.losses.push(R.losses[H.losses.length]);
      while (ci < R.checkpoints.length && R.checkpoints[ci].step <= step) onCheckpoint(R.checkpoints[ci++]);
      const tail = H.losses.slice(-5);
      live = { step, loss: tail.length ? tail.reduce((a, v) => a + v, 0) / tail.length : null, replay: true };
      if (step >= steps) {
        H.meta.done = true;
        scrubberEnabled(true);
        renderStrip();
        TG.loadReal().then((sets) => { real = sets; renderDetail(); markRows(); renderStrip(); }).catch(() => { /* badges stay off */ });
      } else replayTimer = setTimeout(tick, 100);
      setStatus(); drawLoss(); matUp(); mathUp();
    };
    tick();
  }
  function startReplay() {
    replayMode = true;
    document.documentElement.classList.add('nogpu'); // the replay wording of the label, caption and prose (style.css)
    btnTrain.title = 'training needs WebGPU';
    btnReset.textContent = 'Replay'; btnReset.title = 'play the recorded run again';
    noticeEl.hidden = false; noticeEl.textContent = REPLAY_LABEL;
    setStatus();
    const ready = () => { if (onScreen && TG.REPLAY && !H) playReplay(); else setStatus(); };
    if (globalThis.IntersectionObserver) {
      new IntersectionObserver((es) => { if (es.some((e) => e.isIntersecting)) { onScreen = true; ready(); } }, { threshold: 0.15 }).observe(root);
    } else onScreen = true;
    TG.useReplay().then(ready, (e) => {
      replayMode = false;
      btnReset.textContent = 'Reset'; btnReset.title = '';
      noticeEl.textContent = "Your browser can't train it live: training needs WebGPU (recent Chrome, Edge, Safari on iOS 26+). The recorded run couldn't load either, so the grid shows the untrained model's first guesses.";
      console.warn('tiny.gpt: replay not loaded:', e.message);
      setStatus();
    });
  }

  // ---- the single-run rule: while a lab (§11, §12) trains, Train is disabled and the notice says why ----
  let other = null;
  function paintBusy() {
    if (gpuOk !== true) return;
    btnTrain.disabled = !!other;
    btnTrain.title = other ? TG.ui.busyText(other) : '';
    noticeEl.hidden = !other;
    noticeEl.textContent = other ? TG.ui.busyText(other) : '';
  }
  TG.onRun((run) => { other = run && run.owner !== 'nursery' ? run : null; paintBusy(); });

  // ---- start ----
  let gpuOk = null;
  showIdle();
  btnTrain.disabled = true;
  TG.gpu.available().then((ok) => {
    gpuOk = ok;
    if (ok) { paintBusy(); return; }
    startReplay();
  });
})(globalThis.TG = globalThis.TG || {});
