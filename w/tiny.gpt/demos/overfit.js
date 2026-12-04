// demos/overfit.js: §11, did it learn or memorise? Trains the main model's architecture on only 50 names per type
// (TG.labSetup.overfit, 1,500 steps) and plots train and validation loss live, plus how many of each checkpoint's
// 40 names are real. Without WebGPU it plays TG.REPLAY.overfit. TG.overfitView is pure (tested in Node).
// The demo needs the DOM, ui.js (TG.ui.labRun) and state.js.
(function (TG) {
  'use strict';

  // how many of a checkpoint's names (string[type][k]) are in sets[type]
  const realCount = (names, sets) => names.reduce((a, l, t) => a + l.filter((s) => s && sets[t] && sets[t].has(s)).length, 0);
  // the full 8-type run's validation loss (the pretrained model, §8), drawn as the line to beat
  const FULL_VAL = 1.45;
  TG.overfitView = { realCount, FULL_VAL };

  if (typeof document === 'undefined') return;
  const { $, $$, RED, FG, MUTED, fgA, int, setup, mt, meq, matUpdater, mathUpdater, tex, badge } = TG.ui;
  const root = $('#overfit');
  if (!root) return;

  const D = TG.DATA, types = D.types;
  let st = null; // the setup, built on first use
  const getSetup = () => st || (st = TG.labSetup.overfit(D, TG.state.vocab, TG.state.cfg));
  let trainSets = null; // the 50 training names of each type
  const getTrainSets = () => trainSets || (trainSets = types.map((_, i) => new Set(getSetup().train.filter((r) => r[0] === i).map((r) => r[1]))));
  let real = null;
  const loadReal = () => TG.loadReal().then((s) => { real = s; draw(); renderNames(); matUp(); lab.setStatus(); }).catch(() => { /* badges stay off */ });

  // a narrower drawing on phones, so the labels stay readable when the canvas shrinks to fit
  const NARROW = !!(globalThis.matchMedia && matchMedia('(max-width: 600px)').matches);
  const cv = $('#of-cv'), W = NARROW ? 400 : 640, Hh = 300, ctx = setup(cv, W, Hh);
  const namesEl = $('#of-names');
  let H = null;

  // ---- the chart: loss on top, real names per checkpoint below ----
  const STEPS = TG.LAB_STEPS, Y0 = 0, Y1 = 6;
  function draw() {
    const c = ctx, l = 34, r = 24, t = 10, lossH = 190, gap = 22, barH = Hh - t - lossH - gap - 18, w = W - l - r;
    const X = (s) => l + s / STEPS * w, Y = (v) => t + (1 - (Math.min(Y1, Math.max(Y0, v)) - Y0) / (Y1 - Y0)) * lossH;
    const bt = t + lossH + gap;
    c.clearRect(0, 0, W, Hh);
    c.fillStyle = '#fff'; c.fillRect(0, 0, W, Hh);
    c.font = '10.5px JetBrains Mono, monospace';
    c.textBaseline = 'middle';
    for (const v of [0, 1, 2, 3, 4, 5, 6]) {
      c.strokeStyle = fgA(0.08); c.lineWidth = 1; c.beginPath(); c.moveTo(l, Y(v)); c.lineTo(W - r, Y(v)); c.stroke();
      c.fillStyle = MUTED; c.textAlign = 'right'; c.fillText(String(v), l - 6, Y(v));
    }
    c.textAlign = 'left'; c.textBaseline = 'top'; c.fillText('loss', l + 4, t + 2);
    // the full run's validation loss: the line to beat
    c.save(); c.setLineDash([4, 4]); c.strokeStyle = fgA(0.45); c.beginPath(); c.moveTo(l, Y(FULL_VAL)); c.lineTo(W - r, Y(FULL_VAL)); c.stroke(); c.restore();
    c.fillStyle = MUTED; c.textAlign = 'right'; c.textBaseline = 'bottom'; c.fillText('full run, all names: ' + FULL_VAL.toFixed(2), W - r - 4, Y(FULL_VAL) - 3);
    // bars panel
    c.textAlign = 'left'; c.textBaseline = 'bottom'; c.fillStyle = MUTED;
    c.fillText('real names among its 40, per checkpoint', l + 4, bt - 3);
    c.strokeStyle = fgA(0.15); c.beginPath(); c.moveTo(l, bt + barH); c.lineTo(W - r, bt + barH); c.stroke();
    c.textAlign = 'right'; c.textBaseline = 'middle'; c.fillText('40', l - 6, bt + 12); c.fillText('0', l - 6, bt + barH);
    c.textAlign = 'center'; c.textBaseline = 'top';
    for (const s of [0, 500, 1000, 1500]) c.fillText(int(s), X(s), bt + barH + 4);
    if (!H) return;
    c.strokeStyle = FG; c.globalAlpha = 0.7; c.lineWidth = 1.3; c.beginPath();
    H.losses.forEach((v, i) => { const x = X(i * 10 + 10), y = Y(v); i ? c.lineTo(x, y) : c.moveTo(x, y); });
    c.stroke(); c.globalAlpha = 1;
    const cps = H.checkpoints.filter((k) => k.valLoss != null);
    c.strokeStyle = RED; c.fillStyle = RED; c.lineWidth = 2; c.beginPath();
    cps.forEach((k, i) => { const x = X(k.step), y = Y(k.valLoss); i ? c.lineTo(x, y) : c.moveTo(x, y); });
    c.stroke();
    for (const k of cps) { c.beginPath(); c.arc(X(k.step), Y(k.valLoss), 2.2, 0, 2 * Math.PI); c.fill(); }
    if (real) {
      const bw = Math.max(4, w / 16 * 0.55);
      for (const k of H.checkpoints) {
        // 12 px of headroom above a full bar for its count
        const n = realCount(k.names, real), total = k.names.reduce((a, l2) => a + l2.length, 0) || 1, h = n / total * (barH - 12);
        c.fillStyle = fgA(0.55); c.fillRect(X(k.step) - bw / 2, bt + barH - h, bw, h);
        if (n) { c.fillStyle = FG; c.textAlign = 'center'; c.textBaseline = 'bottom'; c.fillText(String(n), X(k.step), bt + barH - h - 1); }
      }
    }
  }

  // ---- the latest checkpoint's names, with badges ----
  function renderNames() {
    namesEl.textContent = '';
    const rec = H && H.checkpoints.length ? H.checkpoints[H.checkpoints.length - 1] : null;
    if (!rec) return;
    types.forEach((t, ti) => {
      const card = document.createElement('div'); card.className = 'ncard';
      const h = document.createElement('div'); h.className = 'ncard-h'; h.textContent = t.emoji + ' ' + t.label + ' · step ' + int(rec.step);
      const ul = document.createElement('ul');
      for (const name of rec.names[ti]) {
        const li = document.createElement('li');
        const s = document.createElement('span'); s.textContent = name || '(empty)';
        li.appendChild(s);
        const b = badge(real, ti, name, t.label);
        if (b) {
          if (getTrainSets()[ti].has(name)) b.title = 'a real name, and one of the 50 ' + t.label + ' this model trained on';
          li.appendChild(b);
        }
        ul.appendChild(li);
      }
      card.append(h, ul);
      namesEl.appendChild(card);
    });
  }

  // ---- ▦ Numbers: every checkpoint so far ----
  const matUp = matUpdater('overfit', () => {
    const cps = H ? H.checkpoints.filter((c) => c.trainLoss != null) : [];
    if (!cps.length) return '<p class="small">' + TG.ui.pressTrain('a row appears every 100 steps') + '</p>';
    const rows = cps.map((c) => int(c.step));
    const parts = [mt('losses', cps.map((c) => [c.trainLoss, c.valLoss, c.valLoss - c.trainLoss]), { rows, cols: ['train', 'val', 'gap'], d: 2 })];
    if (real) parts.push(mt('real names', cps.map((c) => [realCount(c.names, real)]), { rows, cols: ['of 40'], d: 0 }));
    return meq(parts) +
      '<p class="small">train: the mean training loss over the 100 steps before the checkpoint; val: the loss on all 999 validation names; gap = val − train; real /40: how many of the 40 names at that step are in Wikidata\'s lists.</p>';
  });
  // ---- ∑ Math: the gap, live ----
  const mathUp = mathUpdater('overfit', () => {
    const rec = H && H.checkpoints.length ? H.checkpoints[H.checkpoints.length - 1] : null;
    if (!rec || rec.trainLoss == null) { tex($('#of-tex'), document.documentElement.classList.contains('nogpu') ? '\\text{the numbers appear at step 100 of the run}' : '\\text{press Train: the numbers appear at step 100}'); return; }
    tex($('#of-tex'), `t = ${rec.step}:\\quad L_{\\text{val}} - L_{\\text{train}} = ${rec.valLoss.toFixed(3)} - ${rec.trainLoss.toFixed(3)} = ${(rec.valLoss - rec.trainLoss).toFixed(3)}`);
  });

  // the "Try this" prediction (challenges.js): locked when a run or replay begins, checked when it ends
  const challenge = (s) => { if (TG.challenges) TG.challenges.report('overfit', s); };
  const lab = TG.ui.labRun({
    // no autoplay: the recording waits for Replay, so the reader can predict the curve first (the Try this box)
    root, owner: 'overfit', replayKey: 'overfit', autoplay: false, setup: getSetup,
    el: { train: $('#of-train'), reset: $('#of-reset'), status: $('#of-status'), notice: $('#of-notice'), pace: $$('[data-pace]', root) },
    view: {
      idle() { H = null; draw(); renderNames(); matUp(); mathUp(); challenge({ phase: 'idle' }); },
      begin(h) { H = h; if (!real) loadReal(); draw(); challenge({ phase: 'running' }); },
      checkpoint() { draw(); renderNames(); matUp(); mathUp(); },
      progress() { draw(); },
      done(h) { draw(); renderNames(); matUp(); mathUp(); challenge({ phase: 'done', val: h.checkpoints.map((c) => c.valLoss) }); },
      statusExtra(h) {
        const rec = h.checkpoints[h.checkpoints.length - 1];
        return real && rec ? [realCount(rec.names, real) + ' of ' + rec.names.reduce((a, l) => a + l.length, 0) + ' names real'] : [];
      },
    },
  });

  // ---- 🐍 Python: find the low point, and which names it copied ----
  PYHOOKS.overfit = {
    inject() {
      const cps = H ? H.checkpoints : [];
      return {
        steps: cps.map((c) => c.step),
        train_loss: cps.map((c) => (c.trainLoss == null ? null : c.trainLoss)),
        val_loss: cps.map((c) => c.valLoss),
        names: cps.length ? cps[cps.length - 1].names.flat() : [],
        train_names: getSetup().train.map((r) => r[1]),
        source: H ? (H.meta.replay ? 'the recorded run (replay)' : 'your run') : 'no run yet',
      };
    },
  };
})(globalThis.TG = globalThis.TG || {});
