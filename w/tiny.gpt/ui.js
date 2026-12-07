// ui.js: DOM and figure helpers for the tiny.gpt page, ported from ../neural.network/demos.js.
// Everything lives under TG.ui. Also owns the global PYHOOKS table that py.js reads:
// PYHOOKS[name] = {inject() -> variables for Python, apply(export) -> update the demo, prelude?}.
(function (TG) {
  globalThis.PYHOOKS = globalThis.PYHOOKS || {};

  const $ = (s, r = document) => r.querySelector(s);
  const $$ = (s, r = document) => [...r.querySelectorAll(s)];
  const DPR = Math.min(2, (globalThis.devicePixelRatio) || 1);
  const RED = '#cc2a41', TEAL = '#567c77', FG = '#22272a', MUTED = '#6b6b6b', LINE = '#d8d2cc';
  // the same tokens with an alpha: red / teal shading (style guide §6) and soft dark strokes
  const redA = (a) => `rgba(204,42,65,${a})`, tealA = (a) => `rgba(86,124,119,${a})`, fgA = (a) => `rgba(34,39,42,${a})`;
  // red for positive, teal for negative
  const signA = (v, a) => (v >= 0 ? redA(a) : tealA(a));
  const clamp = (v, a, b) => Math.max(a, Math.min(b, v));

  function fmt(v, d = 2) { const s = Math.abs(v).toFixed(d); return (v < 0 && +s !== 0 ? '−' : '') + s; }
  // 2300 -> "2,300"
  const int = (n) => Math.round(n).toLocaleString('en-US');
  const esc = (s) => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
  const reducedMotion = () => !!(globalThis.matchMedia && matchMedia('(prefers-reduced-motion: reduce)').matches);

  // ---- display math: shrink to fit (down to 70%), else split at \qquad, else scroll with a fade cue ----
  function splitTex(tex) {
    for (const sep of ['\\qquad', '\\quad']) {
      const parts = []; let depth = 0, env = 0, start = 0;
      for (let i = 0; i < tex.length; i++) {
        const c = tex[i];
        if (c === '\\') {
          if (tex.startsWith('\\begin', i)) env++;
          else if (tex.startsWith('\\end', i)) env--;
          else if (depth === 0 && env === 0 && tex.startsWith(sep, i) && !/[a-zA-Z]/.test(tex[i + sep.length] || '')) {
            parts.push(tex.slice(start, i)); start = i + sep.length; i += sep.length - 1; continue;
          }
          i++; continue;
        }
        if (c === '{') depth++; else if (c === '}') depth--;
      }
      parts.push(tex.slice(start));
      const out = parts.map((p) => p.trim()).filter(Boolean);
      if (out.length > 1) return out;
    }
    return null;
  }
  function scaleOne(d) {
    d.style.fontSize = '';
    const w = d.clientWidth;
    if (!w) return false; // inside a closed drawer: fitted when it opens
    let size = 1;
    for (let i = 0; i < 4 && d.scrollWidth > w + 1 && size > 0.7; i++) {
      size = Math.max(0.7, size * (w - 4) / d.scrollWidth);
      d.style.fontSize = size.toFixed(3) + 'em';
    }
    const wide = d.scrollWidth > w + 1;
    d.classList.toggle('scrolls', wide);
    d.onscroll = () => d.classList.toggle('at-end', d.scrollLeft + d.clientWidth >= d.scrollWidth - 2);
    return wide;
  }
  function fitMath(root = document) {
    for (const d of root.querySelectorAll('.katex-display')) {
      if (d.closest('.ksplit-parts')) continue;
      const box = d.parentElement && d.parentElement.classList.contains('ksplit') ? d.parentElement : null;
      if (box) box.classList.remove('split');
      if (!scaleOne(d)) continue;
      const ann = d.querySelector('annotation');
      const parts = ann && globalThis.katex && splitTex(ann.textContent);
      if (!parts) continue;
      let b = box;
      if (!b) {
        b = document.createElement('div'); b.className = 'ksplit'; d.replaceWith(b); b.appendChild(d);
        const st = document.createElement('div'); st.className = 'ksplit-parts';
        b.appendChild(st); b.classList.add('split');
        const fits = (t) => { const e = document.createElement('div'); katex.render(t, e, { displayMode: true, throwOnError: false }); st.appendChild(e); const k = e.querySelector('.katex-display'); const ok = k.scrollWidth <= k.clientWidth + 1; e.remove(); return ok; };
        const lines = [];
        let cur = parts[0];
        for (const p of parts.slice(1)) { const t = cur + ' \\qquad ' + p; if (fits(t)) cur = t; else { lines.push(cur); cur = p; } }
        lines.push(cur);
        for (const t of lines) { const e = document.createElement('div'); katex.render(t, e, { displayMode: true, throwOnError: false }); st.appendChild(e); }
      }
      b.classList.add('split');
      for (const pd of b.querySelectorAll('.ksplit-parts .katex-display')) scaleOne(pd);
    }
  }
  function fitMathSoon(root = document) {
    fitMath(root);
    if (document.fonts && document.fonts.ready) document.fonts.ready.then(() => fitMath(root));
    setTimeout(() => fitMath(root), 500);
  }
  function tex(el, s) {
    if (!el) return;
    if (globalThis.katex) { katex.render(s, el, { displayMode: true, throwOnError: false }); fitMathSoon(el); }
    else el.textContent = s;
  }
  // runs fn only while the ∑ Math drawer is open (and when it opens)
  function mathUpdater(name, fn) {
    const d = $(`details[data-math="${name}"]`);
    if (!d) return () => {};
    d.addEventListener('toggle', () => { if (d.open) fn(); });
    return () => { if (d.open) fn(); };
  }

  // ---- ▦ Numbers: labelled matrix tables ----
  // m: 2-D array (or 1-D, shown as a column); opts: rows/cols labels, d digits, of: total rows when trimmed
  function mt(name, m, { rows, cols, d = 2, of, note } = {}) {
    const M = m.length && !Array.isArray(m[0]) ? Array.from(m, (v) => [v]) : m;
    const flat = M.flat().filter(isFinite), mx = Math.max(1e-9, ...flat.map(Math.abs));
    const R = of || M.length, C = M[0] ? M[0].length : 0;
    const cell = (v) => {
      const t = clamp(v / mx, -1, 1), a = (Math.abs(t) * 0.42).toFixed(3);
      return `<td style="background:${signA(t, a)}" title="${v}">${isFinite(v) ? fmt(v, d) : '∞'}</td>`;
    };
    let h = `<div class="mt"><div class="mt-h">${name}<span class="mt-s">${R} × ${C}${of && of > M.length ? `, first ${M.length} shown` : ''}</span></div><table class="mt-t">`;
    if (cols) h += `<tr>${rows ? '<th></th>' : ''}${cols.map((c) => `<th>${c}</th>`).join('')}</tr>`;
    M.forEach((r, i) => { h += `<tr>${rows ? `<th>${rows[i]}</th>` : ''}${r.map(cell).join('')}</tr>`; });
    if (of && of > M.length) h += `<tr class="gaprow">${rows ? '<th>⋮</th>' : ''}${M[0].map(() => '<td>⋮</td>').join('')}</tr>`;
    return h + `</table>${note ? `<div class="mt-n">${note}</div>` : ''}</div>`;
  }
  const meq = (parts) => `<div class="meq">${parts.map((p) => p.startsWith('<') ? p : `<span class="mop">${p}</span>`).join('')}</div>`;
  // like mathUpdater, for ▦ Numbers drawers: fn returns html; repaints at most every 120 ms
  function matUpdater(name, fn) {
    const d = $(`details[data-mat="${name}"]`);
    if (!d) return () => {};
    const box = $('.mats', d);
    let last = 0, timer = null;
    const paint = () => { last = performance.now(); timer = null; box.innerHTML = fn(); };
    d.addEventListener('toggle', () => { if (d.open) paint(); });
    const up = () => {
      if (!d.open) return;
      const wait = 120 - (performance.now() - last);
      if (wait <= 0) paint(); else if (!timer) timer = setTimeout(paint, wait);
    };
    up.isOpen = () => d.open;
    return up;
  }

  // ---- canvas, buttons ----
  function setup(cv, w, h) {
    cv.width = Math.round(w * DPR); cv.height = Math.round(h * DPR);
    const ctx = cv.getContext('2d'); ctx.setTransform(DPR, 0, 0, DPR, 0, 0);
    cv._w = w; cv._h = h; return ctx;
  }
  function radio(btns, onPick) {
    btns.forEach((b) => b.addEventListener('click', () => { btns.forEach((x) => x.classList.toggle('on', x === b)); onPick(b); }));
  }
  function animator(btn, labels, tick) {
    let raf = null;
    const stop = () => { if (raf) cancelAnimationFrame(raf); raf = null; btn.classList.remove('on'); btn.textContent = labels[0]; };
    const start = () => {
      btn.classList.add('on'); btn.textContent = labels[1];
      const loop = () => { if (tick() === false) return stop(); raf = requestAnimationFrame(loop); };
      raf = requestAnimationFrame(loop);
    };
    btn.addEventListener('click', () => (raf ? stop() : start()));
    return { stop, running: () => !!raf };
  }

  // ---- the `model: pretrained ↔ yours` chip (DESIGN §6.4) ----
  // Renders into el; visible once the reader has a model of their own; buttons for every kind that exists.
  function modelChip(el) {
    el.classList.add('modelchip');
    const paint = (st) => {
      const kinds = ['pretrained', 'yours', 'replay'].filter((k) => st.models[k]);
      el.hidden = !st.models.yours;
      el.textContent = '';
      const lab = document.createElement('span'); lab.className = 'lbl'; lab.textContent = 'model:';
      el.appendChild(lab);
      kinds.forEach((k, i) => {
        if (i) { const s = document.createElement('span'); s.className = 'sep'; s.textContent = '↔'; el.appendChild(s); }
        const b = document.createElement('button'); b.type = 'button'; b.className = 'chip' + (st.kind === k ? ' on' : '');
        b.textContent = k; b.setAttribute('aria-pressed', String(st.kind === k));
        b.onclick = () => { if (TG.state.kind !== k) TG.setModel(k); };
        el.appendChild(b);
      });
    };
    TG.onModel(paint);
    paint(TG.state);
  }

  // The New! / real badge for a generated name of type ti (real: Set<string>[] from TG.loadReal, label: the type's
  // label). null until the real names have loaded, or for an empty name.
  function badge(real, ti, name, label) {
    if (!real || !real[ti] || !name) return null;
    const r = real[ti].has(name), b = document.createElement('span');
    b.className = 'badge ' + (r ? 'isreal' : 'isnew'); b.textContent = r ? 'real' : 'New!';
    b.title = r ? 'a real name: it is in the Wikidata list of ' + label : 'not in the Wikidata list of ' + label + ' (' + real[ti].size.toLocaleString('en-US') + ' real names): most likely made up';
    return b;
  }

  // The model's tensors for a 🐍 drawer: W[name] = nested lists shaped per TG.layout (GPT-2 names).
  // py.js turns them into float32 NumPy arrays before the drawer's code runs (W_PRELUDE).
  function pyWeights(P, cfg) {
    const W = {};
    for (const { name, shape } of TG.layout(cfg)) {
      const a = P[name];
      if (shape.length === 1) W[name] = Array.from(a);
      else { const [r, c] = shape, rows = new Array(r); for (let i = 0; i < r; i++) rows[i] = Array.from(a.subarray(i * c, (i + 1) * c)); W[name] = rows; }
    }
    return W;
  }
  const W_PRELUDE = 'import numpy as np\nif "W" in globals(): W = {k: np.asarray(v, dtype=np.float32) for k, v in W.items()}\n';

  // ---- the training labs of §11 and §12: one controller for Train / Reset / speed / replay ----
  // What a screen reader hears from a status line that is rewritten every 100 ms during a run: the status
  // element itself is not a live region; a visually hidden polite region next to it is, and it only speaks
  // when the caller's key changes (a new phase, every 1,000 steps, the end, a message).
  function srStatus(statusEl) {
    statusEl.removeAttribute('aria-live');
    const r = document.createElement('div');
    r.className = 'sr-only'; r.setAttribute('aria-live', 'polite');
    statusEl.after(r);
    let last = null;
    return (key, text) => { if (key !== last) { last = key; r.textContent = text; } };
  }
  // the key srStatus speaks on for a run's status: idle text, a message, each 1,000 steps, the end
  const srKey = (message, live, done, text) => (message ? 'm:' + text : !live ? 'i:' + text : done ? 'done' : 's:' + Math.floor(live.step / 1000));

  // the empty ▦ drawer of a training demo: "Press Train: <what>" with WebGPU; without it, no instruction to train
  // (DESIGN §6.4): the recorded run fills it, or, if that couldn't load, nothing will
  const pressTrain = (what) => {
    const cl = document.documentElement.classList;
    if (!cl.contains('nogpu')) return 'Press <b>Train</b>: ' + what + '.';
    if (cl.contains('noreplay')) return "Training needs WebGPU, and the recorded run couldn't load, so nothing fills this drawer.";
    return 'From the recorded run: ' + what + '.';
  };
  const REPLAY_LABEL = "Replay of a run trained with this exact code on an M1 GPU. Your browser can't train it live: training needs WebGPU (recent Chrome, Edge, Safari on iOS 26+).";
  const OWNER_TEXT = { nursery: 'the nursery (§9)', overfit: 'the overfit lab (§11)', grasses: 'the 🌾-only model (§12)', playground: 'the playground (§13)' };
  // what a demo says while another demo's run holds the GPU (the single-run rule)
  const busyText = (run) => 'One training run at a time: ' + (OWNER_TEXT[run.owner] || 'another demo') + ' is training right now. Wait for it to finish, or press its Reset.';
  function trainErrorText(e) {
    if (TG.gpu && e instanceof TG.gpu.LimitError) return `Your GPU can't run this trainer: its ${e.limit} is ${int(e.have)}, and training needs ${int(e.need)}.`;
    return 'Training stopped (' + (e && e.message ? e.message : String(e)) + '). Press Train to start again.';
  }

  // o: {root, owner, el: {train, reset, status, notice, pace: button[]}, setup(): TG.labSetup.* result (or null: no run),
  //     replayKey: 'overfit' | 'grasses' (none: without WebGPU, show o.noGpuText only, no replay; DESIGN §6.4),
  //     autoplay?: false waits for the Replay press instead of playing the recording once the demo is on screen,
  //     ready?(): false keeps Train disabled (with o.notReadyText?() as its title),
  //     keepBest?: true keeps a copy of the weights at the checkpoint with the lowest validation loss in H.best
  //       ({step, valLoss, P}; early stopping, for small lists that overfit),
  //     preflight?: true checks the adapter's limits for the setup's cfg before any GPU work (a LimitError is shown),
  //     view: {idle(), begin(H), checkpoint(rec, H), progress(H), done(H, params|null), statusExtra?(H): string[]}}
  // H = {checkpoints, losses (mean train loss per 10 steps), times: [{wallMs, gpuMs}] per checkpoint (live runs),
  //      meta: {steps, done, replay, wallMs, gpuMs}}.
  // Lab runs never touch the reader's model (no TG.setModel). The trainer is created fresh for every run, so a
  // failed run() (fatal in TG.trainRun) is followed by a new trainer on the next Train.
  function labRun(o) {
    const el = o.el, view = o.view, gate = TG.gate();
    let H = null, live = null, stepLoss = [], pace = 'watch', message = null, busy = false, gpuOk = null;
    let replayMode = false, replayTimer = null, onScreen = false, other = null;
    const mine = () => TG.runs.current && TG.runs.current.owner === o.owner;

    const say = srStatus(el.status);
    function setStatus() {
      paintStatus();
      say(srKey(message, live, H && H.meta.done, el.status.textContent), el.status.textContent);
    }
    function paintStatus() {
      const s = el.status;
      s.textContent = ''; s.classList.toggle('warn', !!message);
      if (message) {
        if (message.kind === 'lost') { s.append('The GPU stopped (device lost). Press '); const b = document.createElement('strong'); b.textContent = 'Train'; s.append(b, ' to start again.'); }
        else s.textContent = message.text;
        return;
      }
      const parts = [];
      if (replayMode) parts.push('replay');
      if (!live) {
        if (replayMode) parts.push(!TG.REPLAY ? 'loading the recorded run…' : o.autoplay === false ? 'press Replay to play the recorded run' : 'the recorded run plays once it is on screen');
        else if (gpuOk === false) parts.push('no WebGPU in this browser, so no training');
        else parts.push('step 0 · random weights', 'press Train to start');
        s.textContent = parts.filter(Boolean).join(' · '); return;
      }
      parts.push('step ' + int(live.step) + ' of ' + int(H.meta.steps));
      if (live.loss != null) parts.push('train loss ' + live.loss.toFixed(2));
      const lastCp = H.checkpoints[H.checkpoints.length - 1];
      if (lastCp && lastCp.valLoss != null) parts.push('val loss ' + lastCp.valLoss.toFixed(2));
      if (view.statusExtra) parts.push(...view.statusExtra(H));
      if (!replayMode && live.sps) parts.push(Math.round(live.sps) + ' steps/s');
      if (replayMode && H.meta.done) parts.push('trained in ' + Math.round(H.meta.wallMs / 1000) + ' s on the recording GPU');
      if (live.paused) parts.push('paused while this tab is hidden');
      s.textContent = parts.join(' · ');
    }
    function showIdle() {
      H = null; live = null; stepLoss = [];
      view.idle(); setStatus();
    }
    // the single-run rule, made visible: Train is disabled while another demo's run holds the GPU
    function paintBusy() {
      if (replayMode || gpuOk === false) return;
      const notReady = o.ready && !o.ready();
      el.train.disabled = gpuOk !== true || !!other || !!notReady;
      el.train.title = other ? busyText(other) : (notReady && o.notReadyText ? o.notReadyText() : '');
      el.notice.hidden = !other;
      el.notice.textContent = other ? busyText(other) : '';
    }
    TG.onRun((run) => { other = run && run.owner !== o.owner ? run : null; paintBusy(); });

    async function train() {
      if (TG.runs.current || busy || el.train.disabled) return;
      busy = true;
      try {
        message = null;
        showIdle();
        const st = o.setup();
        if (!st) return;
        const rows = { train: TG.encodeRows(st.vocab, st.cfg, st.train), val: TG.encodeRows(st.vocab, st.cfg, st.val) };
        let adapter;
        if (o.preflight) {
          // the limits first, so a GPU that can't run this cfg gets a message naming the limit, never a WGSL error
          el.status.textContent = 'checking your GPU…';
          try {
            adapter = await navigator.gpu.requestAdapter();
            if (!adapter) throw new Error('WebGPU: no adapter');
            TG.gpu.checkLimits(adapter.limits, st.cfg, st.hp, st.train.length + st.val.length);
          } catch (e) {
            message = { kind: 'error', text: trainErrorText(e) };
            setStatus();
            return;
          }
          if (TG.runs.current) { setStatus(); return; }
        }
        H = { checkpoints: [], losses: [], times: [], meta: { steps: st.steps, done: false, replay: false, wallMs: 0, gpuMs: 0 } };
        live = { step: 0, loss: null, sps: 0 };
        el.status.textContent = 'starting the GPU…';
        o.root.classList.add('running'); el.train.classList.add('on');
        view.begin(H);
        const run = TG.runs.start({
          owner: o.owner, steps: st.steps, gate, getMode: () => pace,
          create: () => TG.gpu.Trainer.create({ cfg: st.cfg, params: TG.initParams(st.cfg, st.seed), trainRows: rows.train, valRows: rows.val, hp: st.hp, seed: st.seed, adapter }),
          checkpoint: async (tr, step, recent) => {
            const P = await tr.readParams();
            const valLoss = await tr.evalLoss('val');
            if (o.keepBest && (!H.best || valLoss < H.best.valLoss)) H.best = { step, valLoss, P };
            return TG.checkpointRecord(step, recent, valLoss, TG.sampleNames(P, st.cfg, st.vocab, step));
          },
          finish: (tr) => tr.readParams(),
          onStart: setStatus,
          onChunk(res, stt) {
            const s0 = res.step - res.losses.length;
            for (let i = 0; i < res.losses.length; i++) stepLoss[s0 + i] = res.losses[i];
            while ((H.losses.length + 1) * 10 <= res.step) {
              const b = H.losses.length * 10;
              let sum = 0; for (let i = b; i < b + 10; i++) sum += stepLoss[i];
              H.losses.push(sum / 10);
            }
            const tail = stepLoss.slice(Math.max(0, res.step - 50), res.step);
            live = { step: res.step, loss: tail.reduce((a, v) => a + v, 0) / tail.length, sps: stt.stepsPerSec, paused: gate.paused };
            H.meta.wallMs = stt.activeMs; H.meta.gpuMs = stt.gpuMs;
            view.progress(H); setStatus();
          },
          onCheckpoint(rec, stt) {
            if (H.checkpoints.length && H.checkpoints[H.checkpoints.length - 1].step === rec.step) return;
            H.checkpoints.push(rec);
            H.times.push({ wallMs: stt ? stt.activeMs : 0, gpuMs: stt ? stt.gpuMs : 0 });
            view.checkpoint(rec, H); setStatus();
          },
          onEnd(r) {
            o.root.classList.remove('running'); el.train.classList.remove('on');
            if (r.status === 'done') { H.meta.done = true; view.done(H, r.params); }
            else if (r.status === 'error') {
              message = r.lost ? { kind: 'lost' } : { kind: 'error', text: trainErrorText(r.error) };
              if (!r.lost) console.warn('tiny.gpt: ' + o.owner + ' run stopped:', r.error);
            }
            setStatus();
          },
        });
        if (!run) { o.root.classList.remove('running'); el.train.classList.remove('on'); showIdle(); }
      } finally { busy = false; }
    }
    async function reset() {
      if (replayMode) { if (TG.REPLAY) playReplay(); return; }
      if (busy) return;
      busy = true;
      try {
        if (mine()) await TG.runs.stop(); // never cancels another demo's run
        message = null;
        o.root.classList.remove('running'); el.train.classList.remove('on');
        showIdle();
      } finally { busy = false; }
    }
    el.train.addEventListener('click', train);
    el.reset.addEventListener('click', reset);
    radio(el.pace, (b) => { pace = b.dataset.pace; });
    document.addEventListener('visibilitychange', () => {
      if (document.hidden) { gate.pause(); if (live && mine()) { live.paused = true; setStatus(); } }
      else { gate.resume(); if (live) { live.paused = false; setStatus(); } }
    });

    // ---- without WebGPU: the recorded run (DESIGN §6.4), played once the demo is on screen ----
    const TICK = { watch: 20, full: 200 }; // recorded steps per 100 ms
    function playReplay() {
      clearTimeout(replayTimer);
      const R = TG.REPLAY[o.replayKey], steps = R.meta.steps;
      showIdle();
      H = { checkpoints: [], losses: [], meta: { steps, done: false, replay: true, wallMs: R.meta.wallMs, gpuMs: R.meta.gpuMs } };
      live = { step: 0, loss: null };
      view.begin(H);
      let step = 0, ci = 0;
      const tick = () => {
        if (document.hidden) { replayTimer = setTimeout(tick, 250); return; }
        step = reducedMotion() ? steps : Math.min(steps, step + (TICK[pace] || TICK.watch));
        while ((H.losses.length + 1) * 10 <= step && H.losses.length < R.losses.length) H.losses.push(R.losses[H.losses.length]);
        while (ci < R.checkpoints.length && R.checkpoints[ci].step <= step) { const rec = R.checkpoints[ci++]; H.checkpoints.push(rec); view.checkpoint(rec, H); }
        const tail = H.losses.slice(-5);
        live = { step, loss: tail.length ? tail.reduce((a, v) => a + v, 0) / tail.length : null };
        view.progress(H);
        if (step >= steps) { H.meta.done = true; view.done(H, null); }
        else replayTimer = setTimeout(tick, 100);
        setStatus();
      };
      tick();
    }
    function startReplay() {
      replayMode = true;
      document.documentElement.classList.add('nogpu'); // the replay wording in the page (style.css)
      el.train.disabled = true; el.train.title = 'training needs WebGPU';
      el.reset.textContent = 'Replay'; el.reset.title = o.autoplay === false ? 'play the recorded run' : 'play the recorded run again';
      el.notice.hidden = false; el.notice.textContent = REPLAY_LABEL;
      setStatus();
      const ready = () => { if (o.autoplay !== false && onScreen && TG.REPLAY && !H) playReplay(); else setStatus(); };
      if (globalThis.IntersectionObserver) {
        new IntersectionObserver((es) => { if (es.some((e) => e.isIntersecting)) { onScreen = true; ready(); } }, { threshold: 0.15 }).observe(o.root);
      } else onScreen = true;
      TG.useReplay().then(ready, (e) => {
        el.notice.textContent = "Your browser can't train it live: training needs WebGPU (recent Chrome, Edge, Safari on iOS 26+). The recorded run couldn't load either.";
        message = { kind: 'error', text: 'replay · the recording did not load' };
        console.warn('tiny.gpt: replay not loaded:', e.message);
        setStatus();
      });
    }

    // without WebGPU and without a recording (the playground): the notice only, Train disabled, not hidden
    function noGpu() {
      el.train.disabled = true; el.train.title = 'training needs WebGPU';
      el.notice.hidden = false; el.notice.textContent = o.noGpuText || "Your browser can't train it live: training needs WebGPU (recent Chrome, Edge, Safari on iOS 26+).";
      setStatus();
    }

    showIdle();
    el.train.disabled = true;
    TG.gpu.available().then((ok) => {
      gpuOk = ok;
      if (ok) paintBusy(); else if (o.replayKey) startReplay(); else noGpu();
    });
    return { get H() { return H; }, get replay() { return replayMode; }, get gpuOk() { return gpuOk; }, setStatus, refresh: paintBusy };
  }

  TG.ui = { $, $$, DPR, RED, TEAL, FG, MUTED, LINE, redA, tealA, fgA, signA, srStatus, srKey, clamp, fmt, int, esc, reducedMotion, splitTex, fitMath, fitMathSoon, tex, mathUpdater, mt, meq, matUpdater, setup, radio, animator, modelChip, badge, pyWeights, W_PRELUDE, REPLAY_LABEL, pressTrain, busyText, trainErrorText, labRun };

  // page-level: refit math on resize and when a drawer opens; typeset static math once scripts have run
  if (typeof document !== 'undefined') {
    let fitTimer = null;
    addEventListener('resize', () => { clearTimeout(fitTimer); fitTimer = setTimeout(() => fitMath(), 150); });
    document.addEventListener('toggle', (e) => { if (e.target.open) fitMath(e.target); }, true);
    document.addEventListener('DOMContentLoaded', () => {
      if (globalThis.renderMathInElement) renderMathInElement(document.body, {
        delimiters: [{ left: '$$', right: '$$', display: true }, { left: '\\(', right: '\\)', display: false }],
        ignoredTags: ['script', 'noscript', 'style', 'textarea', 'pre', 'code'], throwOnError: false,
      });
      fitMathSoon();
    });
  }
})(globalThis.TG = globalThis.TG || {});
