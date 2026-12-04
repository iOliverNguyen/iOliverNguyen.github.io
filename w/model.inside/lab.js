// Sections 5–7: the same numbers under a different program, brain surgery, and squeezing the numbers.

// the active model's weights for Python: flat lists + shapes (Python reshapes them)
function injectWeights(P) {
  const S = APP.S, W = {}, shapes = {};
  for (const { name, shape } of S.layout) { W[name] = Array.from((P || S.P)[name]); shapes[name] = shape; }
  return { W, shapes, vocab: S.vocab.itos, cfg: { d: S.cfg.d, L: S.cfg.L, H: S.cfg.H, T: S.cfg.T, V: S.cfg.V } };
}
// one row per type with n names, plus loss + style, compared against a baseline
function resultBox(host, label, P, cfg, key, n, onLoss) {
  const samples = APP.names(P, cfg, Math.max(n, 10), 7);
  const st = APP.style(samples).overall;
  host.innerHTML = `<div class="rhead">${label}</div>${namesHtml(samples, n)}<div class="stats"><span>loss <b class="lv">…</b></span><span>style match <b>${(st * 100).toFixed(0)}%</b></span></div>`;
  return APP.lossAsync(P, cfg, key, v => { const el = $('.lv', host); if (el) el.textContent = isFinite(v) ? v.toFixed(3) : '∞'; if (onLoss) onLoss(v, samples); });
}

// ---------- 5. the file is not the program ----------
(() => {
  const host = $('#cfg-ctl');
  if (!host) return;
  let H = null, L = null, swap = false, cancel = [];
  function controls() {
    const c = APP.S.cfg, hs = [1, 2, 4, 8, 16].filter(h => c.d % h === 0);
    host.innerHTML = `<div class="btns"><span class="lbl">heads</span>${hs.map(h => `<button class="chip${h === H ? ' on' : ''}" data-h="${h}">${h}${h === c.H ? ' ✓' : ''}</button>`).join('')}</div>
      <div class="btns"><span class="lbl">layers</span>${Array.from({ length: c.L }, (_, i) => i + 1).map(l => `<button class="chip${l === L ? ' on' : ''}" data-l="${l}">${l}${l === c.L ? ' ✓' : ''}</button>`).join('')}
      ${c.L > 1 ? `<button class="chip${swap ? ' on' : ''}" data-swap="1">swap layer order</button>` : ''}<button id="cfg-reset">↺ original</button></div>`;
  }
  function run() {
    cancel.forEach(f => f()); cancel = [];
    const S = APP.S, cfg = Object.assign({}, S.cfg, { H, L });
    const P = swap ? MI.surgery.swapLayers(S.P, 0, 1) : S.P;
    const same = H === S.cfg.H && L === S.cfg.L && !swap;
    $('#cfg-note').innerHTML = `The program reads <b>the same ${nfmt(S.file.length)} bytes</b> and cuts each 64-number query into <b>${H} head${H > 1 ? 's' : ''} of ${S.cfg.d / H}</b>, runs <b>${L} layer${L > 1 ? 's' : ''}</b>${swap ? ', <b>in swapped order</b>' : ''}.${same ? ' This is the config the model was trained with.' : ' Every tensor still has the right shape, so nothing complains.'}`;
    cancel.push(resultBox($('#cfg-a'), 'as trained', S.P, S.cfg, 'base', 2));
    if (same) $('#cfg-b').innerHTML = '<div class="rhead">this config</div><p class="small">Pick a different number of heads or layers above.</p>';
    else cancel.push(resultBox($('#cfg-b'), 'this config', P, cfg, `cfg:${H}:${L}:${swap}`, 2));
    upTex();
  }
  host.addEventListener('click', e => {
    const b = e.target.closest('button'); if (!b) return;
    if (b.id === 'cfg-reset') { H = APP.S.cfg.H; L = APP.S.cfg.L; swap = false; }
    else if (b.dataset.h) H = +b.dataset.h;
    else if (b.dataset.l) L = +b.dataset.l;
    else if (b.dataset.swap) swap = !swap;
    controls(); run();
  });
  const upTex = mathUpdater('cfg', () => {
    const d = APP.S.cfg.d;
    tex($('#cfg-tex'), `\\underbrace{q}_{${d}} = [\\,\\underbrace{q_1}_{${d / H}} \\mid ${H > 2 ? '\\cdots \\mid ' : ''}${H > 1 ? `\\underbrace{q_{${H}}}_{${d / H}}` : ''}\\,] \\qquad \\text{score}_{ij} = \\frac{q_i^{(h)} \\cdot k_j^{(h)}}{\\sqrt{${d / H}}}`);
  });
  PYHOOKS.cfg = { inject: () => Object.assign(injectWeights(), { H_try: H }) };
  APP.onChange(() => { H = APP.S.cfg.H; L = APP.S.cfg.L; swap = false; controls(); run(); });
})();

// ---------- 6. brain surgery ----------
const SURGERY = (() => {
  const host = $('#sx-ctl');
  if (!host) return null;
  const cuts = new Set();
  let sigma = 0, pyEdits = null, cancel = [], timer = null, swapA = '🐸', swapB = '🐍';
  function controls() {
    const c = APP.S.cfg, em = APP.types();
    if (!em.includes(swapA)) swapA = em[0];
    if (!em.includes(swapB) || swapB === swapA) swapB = em.find(e => e !== swapA);
    const opts = cur => em.map(e => `<option${e === cur ? ' selected' : ''}>${e}</option>`).join('');
    let h = '';
    for (let l = 0; l < c.L; l++) {
      h += `<div class="btns"><span class="lbl">layer ${l}</span>${Array.from({ length: c.H }, (_, k) => `<button class="chip cut" data-c="head:${l}:${k}">head ${k}</button>`).join('')}<button class="chip cut" data-c="attn:${l}">all attention</button><button class="chip cut" data-c="mlp:${l}">MLP</button></div>`;
    }
    h += `<div class="btns"><span class="lbl">inputs</span><button class="chip cut" data-c="wpe">forget positions</button>${em.length > 1 ? `<span class="swapper"><button class="chip cut" data-c="swap">swap rows</button><select id="sx-sa" aria-label="first emoji">${opts(swapA)}</select>↔<select id="sx-sb" aria-label="second emoji">${opts(swapB)}</select></span>` : ''}</div>
      <label class="sl"><span>noise</span><input type="range" id="sx-noise" min="0" max="0.5" step="0.01" value="${sigma}"><output>${sigma.toFixed(2)}</output></label>
      <div class="btns"><button id="sx-reset">↺ original</button><span class="small" id="sx-py"></span></div>`;
    host.innerHTML = h;
    paintCuts();
    $$('#sx-sa, #sx-sb', host).forEach(sel => sel.addEventListener('change', () => {
      const a = $('#sx-sa').value, b = $('#sx-sb').value;
      if (a === b) { sel.value = sel.id === 'sx-sa' ? swapA : swapB; return; }
      swapA = a; swapB = b; if (cuts.has('swap')) run();
    }));
    $('#sx-noise').addEventListener('input', e => { sigma = +e.target.value; e.target.nextElementSibling.textContent = sigma.toFixed(2); clearTimeout(timer); timer = setTimeout(run, 120); });
  }
  function paintCuts() { $$('.cut', host).forEach(b => { const on = cuts.has(b.dataset.c); b.classList.toggle('on', on); b.setAttribute('aria-pressed', on); }); }
  function edited() {
    const S = APP.S, em = APP.types();
    let P = S.P;
    for (const c of cuts) {
      const [k, a, b] = c.split(':');
      if (k === 'head') P = MI.surgery.zeroHead(P, S.cfg, +a, +b);
      else if (k === 'attn' || k === 'mlp') P = MI.surgery.zeroBlock(P, +a, k);
      else if (k === 'wpe') P = MI.surgery.zeroTensor(P, 'wpe.weight');
      else if (k === 'swap') P = MI.surgery.swapRows(P, 'wte.weight', S.cfg.d, 1 + em.indexOf(swapA), 1 + em.indexOf(swapB));
    }
    if (sigma > 0) P = MI.surgery.noise(P, sigma, 3);
    if (pyEdits) P = Object.assign({}, P, pyEdits);
    return P;
  }
  function key() { return 'sx:' + [...cuts].sort().join(',') + ':' + sigma + (cuts.has('swap') ? ':' + swapA + swapB : '') + (pyEdits ? ':py' + Object.keys(pyEdits).join(',') : ''); }
  function run() {
    cancel.forEach(f => f()); cancel = [];
    const S = APP.S;
    cancel.push(resultBox($('#sx-a'), 'before', S.P, S.cfg, 'base', 2));
    if (!cuts.size && !sigma && !pyEdits) $('#sx-b').innerHTML = '<div class="rhead">after surgery</div><p class="small">Pick something to cut.</p>';
    else {
      const P = edited(), state = { cuts: [...cuts], sigma, py: !!pyEdits, swapA, swapB, P };
      cancel.push(resultBox($('#sx-b'), 'after surgery', P, S.cfg, key(), 2, v => CH.notify('sx', Object.assign(state, { loss: v }))));
    }
    $('#sx-py').textContent = pyEdits ? 'includes your edit from Python: ' + Object.keys(pyEdits).join(', ') : '';
    upMat();
  }
  host.addEventListener('click', e => {
    const b = e.target.closest('button'); if (!b) return;
    if (b.id === 'sx-reset') { cuts.clear(); sigma = 0; pyEdits = null; controls(); run(); return; }
    if (!b.dataset.c) return;
    cuts.has(b.dataset.c) ? cuts.delete(b.dataset.c) : cuts.add(b.dataset.c);
    paintCuts(); run();
  });
  const upMat = matUpdater('sx', () => {
    const S = APP.S, P = edited(), em = APP.types(), d = S.cfg.d;
    const rowOf = (e) => { const i = 1 + em.indexOf(e); return Array.from(P['wte.weight'].subarray(i * d, i * d + 10)); };
    const pair = cuts.has('swap') ? [swapA, swapB] : ['🐸', '🐍'].filter(e => em.includes(e));
    const hs = d / S.cfg.H, W = P['h.0.attn.c_proj.weight'];
    const proj = Array.from({ length: S.cfg.H }, (_, h) => Array.from({ length: 8 }, (_, j) => W[(h * hs) * d + j]));
    return meq([mt('wte.weight rows', pair.map(rowOf), { rows: pair, cols: Array.from({ length: 10 }, (_, j) => j), d: 3, note: 'first 10 of ' + d + ' numbers' })]) +
      meq([mt('h.0.attn.c_proj.weight', proj, { rows: Array.from({ length: S.cfg.H }, (_, h) => 'head ' + h + ', row ' + h * hs), cols: Array.from({ length: 8 }, (_, j) => j), d: 3, note: 'the first row each head writes into; zeroing a head zeroes its ' + hs + ' rows' })]);
  });
  PYHOOKS.sx = {
    inject: () => injectWeights(edited()),
    apply: ex => {
      const S = APP.S, edits = {};
      for (const [k, v] of Object.entries(ex || {})) {
        const t = S.layout.find(x => x.name === k);
        if (!t) return `"${k}" is not a tensor name (try "h.0.attn.c_proj.weight")`;
        const out = [], walk = x => { if (ArrayBuffer.isView(x)) out.push(...x); else if (Array.isArray(x)) x.forEach(walk); else out.push(+x); };
        walk(v); // NumPy arrays arrive as (nested) typed arrays
        const flat = Float32Array.from(out);
        if (flat.length !== S.P[k].length) return `"${k}" needs ${S.P[k].length} numbers, got ${flat.length}`;
        edits[k] = flat;
      }
      pyEdits = Object.keys(edits).length ? edits : null; run();
      return 'surgery updated ↑';
    },
  };
  APP.onChange(() => { cuts.clear(); sigma = 0; pyEdits = null; controls(); run(); });
  // every single cut (no swap, no noise), for the "gentlest cut" challenge; keys match run()'s
  function singles() {
    const c = APP.S.cfg, out = [];
    for (let l = 0; l < c.L; l++) { for (let k = 0; k < c.H; k++) out.push('head:' + l + ':' + k); out.push('attn:' + l, 'mlp:' + l); }
    return out.concat('wpe');
  }
  function lossOfSingle(c, done) {
    const S = APP.S, [k, a, b] = c.split(':');
    const P = k === 'head' ? MI.surgery.zeroHead(S.P, S.cfg, +a, +b) : k === 'wpe' ? MI.surgery.zeroTensor(S.P, 'wpe.weight') : MI.surgery.zeroBlock(S.P, +a, k);
    return APP.lossAsync(P, S.cfg, 'sx:' + c + ':0', done);
  }
  return { cuts, singles, lossOfSingle };
})();

// ---------- 7. squeezing the numbers ----------
(() => {
  const host = $('#q-ctl');
  if (!host) return;
  const F = MI.quant.FORMATS;
  let fi = 0, tensor = 'h.0.mlp.c_fc.weight', cancel = [], results = {}, bgRun = 0;
  host.innerHTML = `<div class="btns"><span class="lbl">format</span>${F.map((f, i) => `<button class="chip" data-i="${i}">${f.label}</button>`).join('')}<button id="q-reset">↺ f32</button></div>`;
  host.addEventListener('click', e => {
    const b = e.target.closest('button'); if (!b) return;
    fi = b.id === 'q-reset' ? 0 : +b.dataset.i; run();
  });
  host.addEventListener('keydown', e => {
    if (e.key !== 'ArrowRight' && e.key !== 'ArrowLeft') return;
    fi = clamp(fi + (e.key === 'ArrowRight' ? 1 : -1), 0, F.length - 1); run(); $$('button', host)[fi].focus();
  });
  $('#q-tensor').addEventListener('change', e => { tensor = e.target.value; block(); });
  function run() {
    cancel.forEach(f => f()); cancel = [];
    $$('button[data-i]', host).forEach(b => b.classList.toggle('on', +b.dataset.i === fi));
    const S = APP.S, f = F[fi], q = MI.quant.quantize(S.P, S.layout, f.id);
    $('#q-size').innerHTML = `<b>${fmtBytes(q.bytes)}</b> of numbers · ${f.bpw} bits per weight in the big matrices${f.bits ? ` (${f.bits}-bit integers + one 16-bit scale per 32 weights)` : ''} · ${(q.bytes / (S.layout.reduce((s, t) => s + t.shape.reduce((a, b) => a * b, 1), 0) * 4) * 100).toFixed(0)}% of f32`;
    cancel.push(resultBox($('#q-res'), f.label, q.params, S.cfg, 'q:' + f.id, 2));
    block(); upTex();
    CH.notify('q', { fi, F, results });
  }
  // one block of 32 weights before and after
  function block() {
    const S = APP.S, f = F[fi], a = S.P[tensor].subarray(0, 32);
    const W = $('#q-cv').parentElement.clientWidth || 600, H = 110, ctx = setup($('#q-cv'), W, H);
    let mx = 1e-9; for (const v of a) mx = Math.max(mx, Math.abs(v));
    const x = v => 20 + (v / mx + 1) / 2 * (W - 40);
    ctx.clearRect(0, 0, W, H);
    let qv = Array.from(a), scale = null;
    if (f.bits) { const r = MI.quant.blockQuant(a, f.bits); qv = Array.from(r.values); scale = r.scales[0]; }
    else if (f.id === 'f16') qv = qv.map(MI.quant.toF16);
    else if (f.id === 'bf16') qv = qv.map(MI.quant.toBF16);
    // grid of the allowed values
    if (scale) {
      const qmax = (1 << (f.bits - 1)) - 1;
      ctx.strokeStyle = 'rgba(34,39,42,0.18)'; ctx.lineWidth = 1;
      for (let k = -qmax; k <= qmax; k++) { const gx = x(k * scale); ctx.beginPath(); ctx.moveTo(gx, 58); ctx.lineTo(gx, 92); ctx.stroke(); }
    }
    ctx.strokeStyle = FG; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(20, 30); ctx.lineTo(W - 20, 30); ctx.moveTo(20, 80); ctx.lineTo(W - 20, 80); ctx.stroke();
    ctx.font = '11px JetBrains Mono, monospace'; ctx.fillStyle = MUTED;
    ctx.fillText('original (f32)', 20, 16); ctx.fillText(f.label + (scale ? ` · step ${+scale.toPrecision(3)}` : ''), 20, 104);
    for (let i = 0; i < a.length; i++) {
      ctx.strokeStyle = 'rgba(34,39,42,0.25)'; ctx.beginPath(); ctx.moveTo(x(a[i]), 30); ctx.lineTo(x(qv[i]), 80); ctx.stroke();
    }
    for (let i = 0; i < a.length; i++) {
      ctx.fillStyle = a[i] >= 0 ? RED : TEAL;
      ctx.beginPath(); ctx.arc(x(a[i]), 30, 3.5, 0, 7); ctx.fill();
      ctx.beginPath(); ctx.arc(x(qv[i]), 80, 3.5, 0, 7); ctx.fill();
    }
    $('#q-cv').setAttribute('aria-label', `The first 32 weights of ${tensor} before and after ${f.label}`);
  }
  // every format's loss, computed in the background once the demo is on screen
  function background() {
    const id = ++bgRun, S = APP.S;
    results = {};
    let i = 0;
    const next = () => {
      if (id !== bgRun || i >= F.length) return;
      const f = F[i++], q = MI.quant.quantize(S.P, S.layout, f.id);
      APP.lossAsync(q.params, S.cfg, 'q:' + f.id, v => { results[f.id] = { loss: v, bytes: q.bytes }; chart(); next(); });
    };
    next();
  }
  function chart() {
    const W = 600, H = 150, top = 4.5, bw = (W - 40) / F.length;
    let s = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Held-out loss for each number format">`;
    s += `<line x1="30" y1="${H - 30}" x2="${W - 10}" y2="${H - 30}" stroke="#22272a"/>`;
    F.forEach((f, i) => {
      const r = results[f.id], x = 34 + i * bw;
      if (r) {
        const h = Math.min(1, r.loss / top) * (H - 50), y = H - 30 - h;
        s += `<rect x="${x}" y="${y}" width="${bw - 10}" height="${h}" fill="${i === fi ? '#cc2a41' : 'rgba(34,39,42,0.35)'}" rx="2"/>`;
        s += `<text x="${x + (bw - 10) / 2}" y="${y - 4}" text-anchor="middle" font-size="11" font-family="JetBrains Mono, monospace" fill="#22272a">${r.loss.toFixed(2)}</text>`;
        s += `<text x="${x + (bw - 10) / 2}" y="${H - 6}" text-anchor="middle" font-size="10" font-family="JetBrains Mono, monospace" fill="#6b6b6b">${fmtBytes(r.bytes).replace(' ', '')}</text>`;
      }
      s += `<text x="${x + (bw - 10) / 2}" y="${H - 17}" text-anchor="middle" font-size="11" font-family="JetBrains Mono, monospace" fill="#22272a">${f.label}</text>`;
    });
    $('#q-chart').innerHTML = s + '</svg>';
    CH.notify('q', { fi, F, results });
  }
  const upTex = mathUpdater('q', () => {
    const f = F[fi], a = APP.S.P[tensor].subarray(0, 32), w = a[0];
    if (!f.bits) { tex($('#q-tex'), f.id === 'f32' ? '\\text{f32: every weight keeps all 32 bits}' : `\\text{${f.label}: each weight rounded to the nearest ${f.label} number}\\quad ${num(w, 6)} \\to ${num(f.id === 'f16' ? MI.quant.toF16(w) : MI.quant.toBF16(w), 6)}`); return; }
    const r = MI.quant.blockQuant(a, f.bits), qmax = (1 << (f.bits - 1)) - 1;
    let m = 0; for (const v of a) m = Math.max(m, Math.abs(v));
    tex($('#q-tex'), `s = \\frac{\\max|w|}{${qmax}} = \\frac{${num(m, 4)}}{${qmax}} = ${num(r.scales[0], 5)} \\qquad q = \\text{round}\\!\\left(\\frac{${num(w, 4)}}{${num(r.scales[0], 5)}}\\right) = ${r.q[0]} \\qquad w' = q\\,s = ${num(r.values[0], 4)}`);
  });
  PYHOOKS.q = { inject: () => ({ block: Array.from(APP.S.P[tensor].subarray(0, 32)), bits: F[fi].bits || 4, tensor }) };
  let seen = false;
  const io = new IntersectionObserver(es => { if (es.some(e => e.isIntersecting) && !seen) { seen = true; background(); } });
  io.observe($('#q-chart'));
  APP.onChange(() => {
    const sel = $('#q-tensor');
    sel.innerHTML = APP.S.layout.filter(t => t.shape.length === 2).map(t => `<option${t.name === tensor ? ' selected' : ''}>${t.name}</option>`).join('');
    fi = 0; run(); if (seen) background();
  });
  window.addEventListener('resize', () => { if (APP.S.P) block(); });
})();
