// Interactive demos for the neural network article. Depends on /lib/ia/figure.js and core.js (loaded first).
// Each demo registers a Python hook in PYHOOKS: inject() -> variables for Python, apply(export) -> update the demo.
function probColor(p, strength = 0.62) {
  if (!isFinite(p)) p = 0.5;
  const t = Math.min(1, Math.abs(p - 0.5) * 2) * strength, c = p >= 0.5 ? C1 : C0;
  return [BG[0] + (c[0] - BG[0]) * t, BG[1] + (c[1] - BG[1]) * t, BG[2] + (c[2] - BG[2]) * t];
}
const rgb = c => `rgb(${c.map(Math.round).join(',')})`;
const offs = {};
function heatImage(f, res, strength) {
  const off = offs[res] || (offs[res] = document.createElement('canvas'));
  off.width = res; off.height = res;
  const o = off.getContext('2d'), img = o.createImageData(res, res);
  for (let j = 0; j < res; j++) for (let i = 0; i < res; i++) {
    const c = probColor(f(-1 + 2 * (i + 0.5) / res, 1 - 2 * (j + 0.5) / res), strength), k = 4 * (j * res + i);
    img.data[k] = c[0]; img.data[k + 1] = c[1]; img.data[k + 2] = c[2]; img.data[k + 3] = 255;
  }
  o.putImageData(img, 0, 0); return off;
}
function drawHeat(ctx, W, H, f, res = 64, strength) {
  ctx.imageSmoothingEnabled = true; ctx.imageSmoothingQuality = 'high'; ctx.drawImage(heatImage(f, res, strength), 0, 0, W, H);
}
const toPx = (x, y, W, H) => [(x + 1) / 2 * W, (1 - y) / 2 * H];
const fromPx = (px, py, W, H) => [px / W * 2 - 1, 1 - py / H * 2];
function drawAxes(ctx, W, H) {
  ctx.strokeStyle = 'rgba(34,39,42,0.12)'; ctx.lineWidth = 1; ctx.beginPath();
  ctx.moveTo(W / 2, 0); ctx.lineTo(W / 2, H); ctx.moveTo(0, H / 2); ctx.lineTo(W, H / 2); ctx.stroke();
}
function drawPoints(ctx, W, H, pts, rad = 4) {
  for (const p of pts) {
    const [a, b] = toPx(p.x, p.y, W, H);
    ctx.beginPath(); ctx.arc(a, b, rad, 0, 2 * Math.PI);
    ctx.fillStyle = p.l ? RED : TEAL; ctx.fill();
    ctx.lineWidth = 1.2; ctx.strokeStyle = '#fff'; ctx.stroke();
  }
}
function drawProbe(ctx, W, H, probe) {
  const [px, py] = toPx(probe[0], probe[1], W, H);
  ctx.beginPath(); ctx.arc(px, py, 9, 0, 2 * Math.PI); ctx.fillStyle = '#fff'; ctx.fill(); ctx.lineWidth = 2.5; ctx.strokeStyle = FG; ctx.stroke();
}
function dragProbe(cv, W, H, onMove) {
  let drag = false;
  const move = e => { const [a, b] = evtPos(cv, e); onMove(fromPx(a, b, W, H).map(v => clamp(v, -1, 1))); };
  cv.addEventListener('mousedown', e => { drag = true; move(e); });
  window.addEventListener('mousemove', e => { if (drag) move(e); });
  window.addEventListener('mouseup', () => { drag = false; });
  cv.addEventListener('touchstart', e => { move(e); e.preventDefault(); }, { passive: false });
  cv.addEventListener('touchmove', e => { move(e); e.preventDefault(); }, { passive: false });
}
// sliders with data-k inside root, two-way bound to state[k]
function bindSliders(root, state, cb, fmts = {}) {
  for (const inp of $$('input[type=range][data-k]', root)) {
    const k = inp.dataset.k, out = inp.parentElement.querySelector('output');
    const show = () => { out.textContent = (fmts[k] || (v => fmt(v)))(state[k]); };
    if (state[k] === undefined) state[k] = +inp.value; else inp.value = state[k];
    show();
    inp.addEventListener('input', () => { state[k] = +inp.value; show(); cb(k); });
    inp._set = v => { inp.value = v; state[k] = +inp.value; show(); };
  }
}
function setSlider(root, k, v) { $(`input[data-k="${k}"]`, root)._set(v); }
function radio(btns, onPick) {
  btns.forEach(b => b.addEventListener('click', () => { btns.forEach(x => x.classList.toggle('on', x === b)); onPick(b); }));
}
// a row of numbered buttons [min..max] rendered into el
function countButtons(el, min, max, cur, onPick, cls = '') {
  el.innerHTML = '';
  const btns = [];
  for (let k = min; k <= max; k++) {
    const b = document.createElement('button'); b.textContent = k; b.className = cls; if (k === cur) b.classList.add('on');
    b.onclick = () => { btns.forEach(x => x.classList.toggle('on', x === b)); onPick(k); };
    el.appendChild(b); btns.push(b);
  }
  return btns;
}
// briefly pulse a button to signal "press this next" (skipped while it's already running)
function nudge(btn) {
  if (!btn || btn.classList.contains('on')) return;
  btn.classList.remove('nudge'); void btn.offsetWidth; btn.classList.add('nudge');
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

// ---------- network view (Demos 5 and 9) ----------
class NetView {
  constructor(el, { w = 440, h = 300, thumb = 40, res = 22, labels = true, onNode = null } = {}) {
    this.el = el; this.w = w; this.h = h; this.thumb = thumb; this.res = res; this.labels = labels; this.onNode = onNode;
    el.classList.add('netview'); el.style.aspectRatio = `${w} / ${h}`;
    this.svg = document.createElementNS(NS, 'svg');
    this.svg.setAttribute('viewBox', `0 0 ${w} ${h}`); this.svg.setAttribute('preserveAspectRatio', 'none');
    el.appendChild(this.svg); this.key = '';
    // node canvases are sized to their on-screen pixels (x devicePixelRatio) so they stay sharp
    if (window.ResizeObserver) new ResizeObserver(() => { if (this.fit() && this.last) this.update(...this.last); }).observe(el);
  }
  fit() {
    let changed = false;
    for (const colm of this.pos || []) for (const nd of colm) {
      const px = Math.max(this.res, Math.round(nd.cv.getBoundingClientRect().width * DPR));
      if (px && nd.cv.width !== px) { nd.cv.width = nd.cv.height = px; changed = true; }
    }
    return changed;
  }
  layout(sizes, names) {
    const key = sizes.join('-');
    if (key === this.key) return; this.key = key;
    for (const n of $$('canvas, .nlabel, .lhead', this.el)) n.remove();
    const { w, h, thumb } = this, L = sizes.length, padX = 10, top = 22, bot = this.labels ? 20 : 8;
    this.pos = [];
    for (let l = 0; l < L; l++) {
      const x = L === 1 ? (w - thumb) / 2 : padX + l * (w - 2 * padX - thumb) / (L - 1);
      const n = sizes[l], avail = h - top - bot, gap = Math.min(thumb + (this.labels ? 22 : 10), avail / n);
      const y0 = top + (avail - gap * (n - 1) - thumb) / 2, colm = [];
      for (let i = 0; i < n; i++) {
        const y = y0 + i * gap, cv = document.createElement('canvas');
        cv.className = 'node'; cv.width = this.res; cv.height = this.res;
        const off = document.createElement('canvas'); off.width = off.height = this.res;
        Object.assign(cv.style, { left: `${x / w * 100}%`, top: `${y / h * 100}%`, width: `${thumb / w * 100}%`, height: `${thumb / h * 100}%` });
        if (this.onNode && l > 0 && l < L - 1) { cv.classList.add('click'); cv.addEventListener('click', () => this.onNode(l, i)); }
        this.el.appendChild(cv);
        let lab = null;
        if (this.labels) {
          lab = document.createElement('div'); lab.className = 'nlabel';
          Object.assign(lab.style, { left: `${(x + thumb / 2) / w * 100}%`, top: `${(y + thumb + 1) / h * 100}%` });
          this.el.appendChild(lab);
        }
        colm.push({ x, y, cv, off, lab, l, i, name: names ? names[l][i] : '' });
      }
      const head = document.createElement('div'); head.className = 'lhead';
      head.textContent = l === 0 ? 'input' : l === L - 1 ? 'output' : (L > 3 ? `hidden ${l}` : 'hidden');
      head.style.left = `${(x + thumb / 2) / w * 100}%`;
      this.el.appendChild(head);
      this.pos.push(colm);
    }
    this.fit();
  }
  update(net, probe, sel) {
    this.last = [net, probe, sel];
    const sizes = net.sizes, L = sizes.length, view = ACTS[net.act].view, { thumb, res } = this;
    let s = '', maxw = 0;
    for (let l = 1; l < L; l++) for (const row of net.W[l]) for (const v of row) maxw = Math.max(maxw, Math.abs(v));
    const scale = 5 / Math.max(2, maxw);
    for (let l = 1; l < L; l++) for (let j = 0; j < sizes[l]; j++) for (let i = 0; i < sizes[l - 1]; i++) {
      const a = this.pos[l - 1][i], b = this.pos[l][j], v = net.W[l][j][i];
      const off = net.mask && ((net.mask[l] && net.mask[l][j] === 0) || (net.mask[l - 1] && net.mask[l - 1][i] === 0));
      const x1 = a.x + thumb, y1 = a.y + thumb / 2, x2 = b.x, y2 = b.y + thumb / 2, mx = (x1 + x2) / 2;
      s += `<path d="M${x1},${y1} C${mx},${y1} ${mx},${y2} ${x2},${y2}" fill="none" stroke="${v >= 0 ? RED : TEAL}" stroke-width="${(0.4 + Math.abs(v) * scale).toFixed(2)}" stroke-opacity="${off ? 0.12 : 0.75}" vector-effect="non-scaling-stroke"/>`;
    }
    this.svg.innerHTML = s;
    const imgs = this.pos.map(c => c.map(nd => nd.off.getContext('2d').createImageData(res, res)));
    for (let jy = 0; jy < res; jy++) for (let ix = 0; ix < res; ix++) {
      const x = -1 + 2 * (ix + 0.5) / res, y = 1 - 2 * (jy + 0.5) / res, { A } = net.forward(x, y), k = 4 * (jy * res + ix);
      for (let l = 0; l < L; l++) for (let i = 0; i < sizes[l]; i++) {
        const a = A[l][i], p = l === 0 ? (a + 1) / 2 : l === L - 1 ? a : view(a), c = probColor(p, 0.85), d = imgs[l][i].data;
        d[k] = c[0]; d[k + 1] = c[1]; d[k + 2] = c[2]; d[k + 3] = 255;
      }
    }
    const pv = probe ? net.forward(probe[0], probe[1]).A : null;
    for (let l = 0; l < L; l++) for (const nd of this.pos[l]) {
      // low-res heat image -> smooth upscale to the full-resolution canvas; probe drawn crisp on top
      nd.off.getContext('2d').putImageData(imgs[l][nd.i], 0, 0);
      const ctx = nd.cv.getContext('2d'), S = nd.cv.width;
      ctx.imageSmoothingEnabled = true; ctx.imageSmoothingQuality = 'high';
      ctx.drawImage(nd.off, 0, 0, S, S);
      if (probe) {
        const px = (probe[0] + 1) / 2 * S, py = (1 - probe[1]) / 2 * S;
        ctx.fillStyle = '#fff'; ctx.strokeStyle = FG; ctx.lineWidth = Math.max(1, S * 0.03);
        ctx.beginPath(); ctx.arc(px, py, S * 0.075, 0, 2 * Math.PI); ctx.fill(); ctx.stroke();
      }
      if (nd.lab) nd.lab.textContent = (nd.name ? nd.name + (pv ? '=' : '') : '') + (pv ? fmt(pv[l][nd.i]) : '');
      nd.cv.classList.toggle('off', !!(net.mask && net.mask[l] && net.mask[l][nd.i] === 0));
      nd.cv.classList.toggle('sel', !!sel && sel[0] === l && sel[1] === nd.i);
    }
  }
}

// =============== Demo 1: a neuron, then a layer (spam filter) ===============
(() => {
  const root = $('#spam');
  const PRESETS = [
    { name: 'spam?', w1: 0.9, w2: -0.7, b: -2 },
    { name: 'from a friend?', w1: -0.4, w2: 0.8, b: -3 },
    { name: 'newsletter?', w1: 0.7, w2: 0.35, b: -5 },
  ];
  const N = PRESETS.map(p => ({ ...p }));
  let k = 1;
  const x1In = $('#spam-x1'), x2In = $('#spam-x2');
  const X = () => [+x1In.value, +x2In.value];
  const out = (z) => sig(z);
  const mathUp = mathUpdater('spam', () => {
    const [a, c] = X(), act = N.slice(0, k);
    const z = act.map(n => n.w1 * a + n.w2 * c + n.b);
    tex($('#spam-tex'), `\\underbrace{${bmat(act.map(n => [n.w1, n.w2]))}}_{W}\\underbrace{${col([a, c])}}_{\\mathbf{x}} + \\underbrace{${col(act.map(n => n.b))}}_{\\mathbf{b}} = \\underbrace{${col(z)}}_{\\mathbf{z}} \\qquad \\mathbf{p} = \\sigma(\\mathbf{z}) = ${col(z.map(v => num(out(v), 3)))}`);
  });
  const matUp = matUpdater('spam', () => {
    const [a, c] = X(), act = N.slice(0, k), names = act.map(n => n.name);
    const z = act.map(n => n.w1 * a + n.w2 * c + n.b);
    return meq([mt('W', act.map(n => [n.w1, n.w2]), { rows: names, cols: ['x₁ links', 'x₂ past'] }), '·',
      mt('x', [a, c], { rows: ['links', 'past'], d: 0 }), '+', mt('b', act.map(n => n.b), { d: 1 }), '=', mt('z', z), 'σ →', mt('p', z.map(sig), { d: 3 })]);
  });
  const renderSvg = () => {
    const [a, c] = X(), W = 560, H = Math.max(170, k * 78 + 40), yIn = [H / 2 - 38, H / 2 + 38], xIn = 110, xN = 370;
    const yN = i => H / 2 + (i - (k - 1) / 2) * 78;
    let s = `<svg viewBox="0 0 ${W} ${H}" font-family="JetBrains Mono, monospace" font-size="12">`;
    N.slice(0, k).forEach((n, i) => {
      [n.w1, n.w2].forEach((w, j) => {
        const x0 = xIn + 22, y0 = yIn[j], x1 = xN - 30, y1 = yN(i), t = 0.74;
        s += `<line x1="${x0}" y1="${y0}" x2="${x1}" y2="${y1}" stroke="${w >= 0 ? RED : TEAL}" stroke-width="${(0.6 + Math.abs(w) * 2.4).toFixed(2)}" stroke-opacity="0.75"/>`;
        const lx = x0 + (x1 - x0) * t, ly = y0 + (y1 - y0) * t + 4;
        s += `<text x="${lx}" y="${ly}" text-anchor="middle" font-size="11" fill="${w >= 0 ? RED : TEAL}" paint-order="stroke" stroke="#f8f7f5" stroke-width="4">${fmt(w)}</text>`;
      });
    });
    [['links', a], ['past', c]].forEach(([nm, v], j) => {
      s += `<circle cx="${xIn}" cy="${yIn[j]}" r="22" fill="#fff" stroke="${FG}" stroke-width="1.5"/><text x="${xIn}" y="${yIn[j] + 4}" text-anchor="middle" font-weight="600">${v}</text>`;
      s += `<text x="${xIn - 30}" y="${yIn[j] + 4}" text-anchor="end" fill="${MUTED}">${nm} x${sub(j + 1)}</text>`;
    });
    N.slice(0, k).forEach((n, i) => {
      const z = n.w1 * a + n.w2 * c + n.b, p = out(z);
      s += `<circle cx="${xN}" cy="${yN(i)}" r="28" fill="${rgb(probColor(p, 0.8))}" stroke="${FG}" stroke-width="1.5"/>`;
      s += `<text x="${xN}" y="${yN(i) - 3}" text-anchor="middle" font-size="11">z=${fmt(z, 1)}</text><text x="${xN}" y="${yN(i) + 12}" text-anchor="middle" font-weight="600">${p.toFixed(2)}</text>`;
      s += `<text x="${xN + 36}" y="${yN(i) - 2}" font-weight="600">${n.name}</text><text x="${xN + 36}" y="${yN(i) + 14}" fill="${p >= 0.5 ? RED : TEAL}">${p >= 0.5 ? 'yes' : 'no'} · ${pct(p >= 0.5 ? p : 1 - p)} sure</text>`;
      s += `<text x="${xN}" y="${yN(i) + 44}" text-anchor="middle" fill="${MUTED}" font-size="10.5">b = ${fmt(n.b, 1)}</text>`;
    });
    s += '</svg>';
    $('#spam-svg').innerHTML = s;
  };
  const render = () => {
    x1In.parentElement.querySelector('output').textContent = x1In.value;
    x2In.parentElement.querySelector('output').textContent = x2In.value;
    renderSvg();
    const [a, c] = X();
    $('#spam-verdicts').innerHTML = N.slice(0, k).map(n => {
      const z = n.w1 * a + n.w2 * c + n.b, p = out(z);
      return `<div class="verdict">${n.name} z = ${fmt(n.w1)}·${a} + (${fmt(n.w2)})·${c} + (${fmt(n.b, 1)}) = <b>${fmt(z)}</b> → σ = <b class="${p >= 0.5 ? 'red' : 'teal'}">${p.toFixed(2)}</b><div class="meter"><div style="width:${pct(p)}"></div></div></div>`;
    }).join('');
    mathUp(); matUp();
  };
  const buildRows = () => {
    const box = $('#spam-neurons'); box.innerHTML = '';
    N.slice(0, k).forEach((n, i) => {
      const row = document.createElement('div'); row.className = 'nrow';
      row.innerHTML = `<div class="nname">neuron ${i + 1}: ${n.name}</div>
        <label class="sl"><span>w₁ links</span><input type="range" min="-2" max="2" step="0.05" data-k="w1"><output></output></label>
        <label class="sl"><span>w₂ past</span><input type="range" min="-2" max="2" step="0.05" data-k="w2"><output></output></label>
        <label class="sl"><span>b</span><input type="range" min="-8" max="8" step="0.1" data-k="b"><output></output></label>`;
      box.appendChild(row);
      bindSliders(row, n, render, { b: v => fmt(v, 1) });
    });
  };
  radio($$('[data-k]', root).filter(b => b.tagName === 'BUTTON'), b => { k = +b.dataset.k; buildRows(); render(); });
  x1In.addEventListener('input', render); x2In.addEventListener('input', render);
  buildRows(); render();
  PYHOOKS.spam = {
    inject: () => ({ links: +x1In.value, past: +x2In.value, W: N.slice(0, k).map(n => [n.w1, n.w2]), b: N.slice(0, k).map(n => n.b), names: N.slice(0, k).map(n => n.name) }),
  };
})();

// =============== Demo 2: one neuron on a plane ===============
(() => {
  const root = $('#neuron'), cv = $('#neuron-cv'), W = 360, H = 360, ctx = setup(cv, W, H), st = {};
  let data = makeData('blobs', 120, 0.25, 3), hover = null;
  const evalN = () => {
    let s = 0, c = 0;
    for (const p of data) {
      const q = clamp(sig(st.w1 * p.x + st.w2 * p.y + st.b), 1e-7, 1 - 1e-7);
      s += p.l ? -Math.log(q) : -Math.log(1 - q); if ((q >= 0.5) === (p.l === 1)) c++;
    }
    return { loss: s / data.length, acc: c / data.length };
  };
  const render = () => {
    drawHeat(ctx, W, H, (x, y) => sig(st.w1 * x + st.w2 * y + st.b), 120);
    drawAxes(ctx, W, H);
    ctx.save(); ctx.setLineDash([6, 5]); ctx.strokeStyle = FG; ctx.lineWidth = 1.5; ctx.beginPath();
    if (Math.abs(st.w2) > 1e-6) {
      const yAt = x => -(st.w1 * x + st.b) / st.w2;
      ctx.moveTo(...toPx(-1, yAt(-1), W, H)); ctx.lineTo(...toPx(1, yAt(1), W, H));
    } else if (Math.abs(st.w1) > 1e-6) {
      const x0 = -st.b / st.w1; ctx.moveTo(...toPx(x0, -1, W, H)); ctx.lineTo(...toPx(x0, 1, W, H));
    }
    ctx.stroke(); ctx.restore();
    const n2 = st.w1 * st.w1 + st.w2 * st.w2;
    if (n2 > 1e-6) {
      const cx = -st.b * st.w1 / n2, cy = -st.b * st.w2 / n2, n = Math.sqrt(n2), len = 0.22;
      if (Math.abs(cx) < 1 && Math.abs(cy) < 1) {
        const [ax, ay] = toPx(cx, cy, W, H), [bx, by] = toPx(cx + st.w1 / n * len, cy + st.w2 / n * len, W, H);
        ctx.strokeStyle = RED; ctx.fillStyle = RED; ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(ax, ay); ctx.lineTo(bx, by); ctx.stroke();
        const ang = Math.atan2(by - ay, bx - ax); ctx.beginPath(); ctx.moveTo(bx, by);
        ctx.lineTo(bx - 9 * Math.cos(ang - 0.4), by - 9 * Math.sin(ang - 0.4)); ctx.lineTo(bx - 9 * Math.cos(ang + 0.4), by - 9 * Math.sin(ang + 0.4)); ctx.fill();
      }
    }
    drawPoints(ctx, W, H, data);
    if (hover) {
      const [hx, hy] = toPx(hover.x, hover.y, W, H);
      ctx.beginPath(); ctx.arc(hx, hy, 8, 0, 2 * Math.PI); ctx.strokeStyle = FG; ctx.lineWidth = 2; ctx.stroke();
      const z = st.w1 * hover.x + st.w2 * hover.y + st.b, p = sig(z);
      $('#neuron-hover').innerHTML =
        `point (${fmt(hover.x)}, ${fmt(hover.y)}), true label <span class="${hover.l ? 'red' : 'teal'}">${hover.l ? 'red' : 'teal'}</span><br>` +
        `z = ${fmt(st.w1)}·${fmt(hover.x)} + ${fmt(st.w2)}·${fmt(hover.y)} + ${fmt(st.b)} = <b>${fmt(z)}</b><br>` +
        `σ(z) = <b>${p.toFixed(2)}</b> → says <span class="${p >= 0.5 ? 'red' : 'teal'}">${p >= 0.5 ? 'red' : 'teal'}</span> ${(p >= 0.5) === (hover.l === 1) ? '✓' : '✗'}`;
    }
    const { loss, acc } = evalN();
    $('#neuron-acc').textContent = pct(acc); $('#neuron-loss').textContent = loss.toFixed(3);
    matUp();
  };
  const matUp = matUpdater('neuron', () => {
    const show = (hover ? [hover] : []).concat(data.filter(p => p !== hover)).slice(0, 8);
    const ids = show.map(p => (p === hover ? '◎ ' : '') + data.indexOf(p));
    const z = show.map(p => st.w1 * p.x + st.w2 * p.y + st.b), p = z.map(sig);
    return meq([mt('X', show.map(q => [q.x, q.y]), { rows: ids, cols: ['x₁', 'x₂'], of: data.length }), '·',
      mt('w', [st.w1, st.w2], { rows: ['w₁', 'w₂'] }), '+', `<div class="mt"><div class="mt-h">b</div><div class="mscalar">${fmt(st.b)}</div></div>`, '=',
      mt('z', z, { of: data.length }), 'σ →', mt('p', p, { of: data.length, d: 3 }), 'vs', mt('y (truth)', show.map(q => q.l), { of: data.length, d: 0 })]);
  });
  let steps = 0;
  const anim = animator($('#neuron-train'), ['▶ let it learn', '⏸ learning…'], () => {
    for (let k = 0; k < 2; k++) {
      let g1 = 0, g2 = 0, gb = 0;
      for (const p of data) { const e = sig(st.w1 * p.x + st.w2 * p.y + st.b) - p.l; g1 += e * p.x; g2 += e * p.y; gb += e; }
      const n = data.length, lr = 1.5;
      setSlider(root, 'w1', clamp(st.w1 - lr * g1 / n, -8, 8)); setSlider(root, 'w2', clamp(st.w2 - lr * g2 / n, -8, 8)); setSlider(root, 'b', clamp(st.b - lr * gb / n, -6, 6));
    }
    render();
    return ++steps <= 250;
  });
  $('#neuron-train').addEventListener('click', () => { steps = 0; });
  bindSliders(root, st, () => { anim.stop(); render(); });
  radio($$('[data-d]', root), b => { anim.stop(); data = makeData(b.dataset.d, 120, 0.25, 3); render(); nudge($('#neuron-train')); });
  $('#neuron-rand').onclick = () => { anim.stop(); setSlider(root, 'w1', (Math.random() * 2 - 1) * 4); setSlider(root, 'w2', (Math.random() * 2 - 1) * 4); setSlider(root, 'b', (Math.random() * 2 - 1) * 2); render(); };
  const near = e => {
    const [px, py] = evtPos(cv, e); let best = null, bd = 14 * 14;
    for (const p of data) { const [a, b] = toPx(p.x, p.y, W, H), d = (a - px) ** 2 + (b - py) ** 2; if (d < bd) { bd = d; best = p; } }
    return best;
  };
  cv.addEventListener('mousemove', e => { const h = near(e); if (h !== hover) { hover = h; render(); } });
  cv.addEventListener('touchstart', e => { hover = near(e); render(); }, { passive: true });
  render();
  PYHOOKS.neuron = {
    inject: () => ({ X: data.map(p => [p.x, p.y]), y: data.map(p => p.l), w1: st.w1, w2: st.w2, b0: st.b }),
    apply: ex => { anim.stop(); setSlider(root, 'w1', clamp(ex.w1, -8, 8)); setSlider(root, 'w2', clamp(ex.w2, -8, 8)); setSlider(root, 'b', clamp(ex.b, -6, 6)); render(); return 'sliders updated ↑'; },
  };
})();

// =============== Demo 3: activations ===============
(() => {
  const cv = $('#act-cv'), W = 620, H = 240, ctx = setup(cv, W, H);
  const F = {
    step: { f: z => (z >= 0 ? 1 : 0), d: () => 0, txt: 'step(z) = 1 if z ≥ 0 else 0' },
    sigmoid: { f: sig, d: z => sig(z) * (1 - sig(z)), txt: 'σ(z) = 1 / (1 + e^−z)        range (0, 1)' },
    tanh: { f: Math.tanh, d: z => 1 - Math.tanh(z) ** 2, txt: 'tanh(z)                      range (−1, 1)' },
    relu: { f: z => Math.max(0, z), d: z => (z > 0 ? 1 : 0), txt: 'ReLU(z) = max(0, z)          range [0, ∞)' },
    linear: { f: z => z, d: () => 1, txt: 'f(z) = z    (no squash: stacking these stays a straight line)' },
  };
  let cur = 'sigmoid', hx = null;
  const X0 = -5, X1 = 5, Y0 = -1.5, Y1 = 2.5;
  const tx = x => (x - X0) / (X1 - X0) * W, ty = y => H - (y - Y0) / (Y1 - Y0) * H;
  const curve = (fn, color, dash) => {
    ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = 2.5; if (dash) ctx.setLineDash(dash);
    ctx.beginPath();
    let prev = null;
    for (let i = 0; i <= W; i++) {
      const x = X0 + (X1 - X0) * i / W, y = clamp(fn(x), Y0 - 1, Y1 + 1);
      if (i === 0 || (prev !== null && Math.abs(y - prev) > 0.5)) ctx.moveTo(i, ty(y)); else ctx.lineTo(i, ty(y));
      prev = y;
    }
    ctx.stroke(); ctx.restore();
  };
  const render = () => {
    ctx.fillStyle = '#fff'; ctx.fillRect(0, 0, W, H);
    ctx.strokeStyle = 'rgba(34,39,42,0.08)'; ctx.lineWidth = 1; ctx.beginPath();
    for (let x = X0; x <= X1; x++) { ctx.moveTo(tx(x), 0); ctx.lineTo(tx(x), H); }
    for (let y = -1; y <= 2; y++) { ctx.moveTo(0, ty(y)); ctx.lineTo(W, ty(y)); }
    ctx.stroke();
    ctx.strokeStyle = 'rgba(34,39,42,0.45)'; ctx.beginPath(); ctx.moveTo(tx(0), 0); ctx.lineTo(tx(0), H); ctx.moveTo(0, ty(0)); ctx.lineTo(W, ty(0)); ctx.stroke();
    ctx.fillStyle = MUTED; ctx.font = '11px JetBrains Mono, monospace';
    for (const y of [-1, 1, 2]) ctx.fillText(String(y).replace('-', '−'), tx(0) + 4, ty(y) - 3);
    for (const x of [-4, -2, 2, 4]) ctx.fillText(String(x).replace('-', '−'), tx(x) - 6, ty(0) + 13);
    const fn = F[cur];
    if ($('#act-deriv').checked) curve(fn.d, TEAL, [5, 4]);
    curve(fn.f, RED);
    let info = fn.txt;
    if (hx !== null) {
      ctx.fillStyle = RED; ctx.beginPath(); ctx.arc(tx(hx), ty(clamp(fn.f(hx), Y0, Y1)), 4.5, 0, 2 * Math.PI); ctx.fill();
      info += `\nz = ${fmt(hx)} → output ${fmt(fn.f(hx), 3)}, slope ${fmt(fn.d(hx), 3)}`;
    } else info += '\nhover the chart to read values';
    $('#act-info').innerText = info;
  };
  radio($$('#act-btns [data-a]'), b => { cur = b.dataset.a; render(); });
  $('#act-deriv').onchange = render;
  const mv = e => { const [px] = evtPos(cv, e); hx = X0 + (X1 - X0) * px / W; render(); };
  cv.addEventListener('mousemove', mv); cv.addEventListener('touchmove', e => { mv(e); e.preventDefault(); }, { passive: false });
  cv.addEventListener('mouseleave', () => { hx = null; render(); });
  render();
  PYHOOKS.act = { inject: () => ({}) };
})();

// =============== Demo 4: building a curve from k neurons ===============
(() => {
  const root = $('#curve'), cv = $('#curve-cv'), W = 640, H = 290, ctx = setup(cv, W, H);
  const xs = Array.from({ length: 61 }, (_, i) => -3 + i * 0.1);
  let k = 3, act = 'tanh', target = 'bump', sel = 0, seed = 3, model, steps = 0, msg = '';
  const ys = () => xs.map(TARGETS[target]);
  const X0 = -3.2, X1 = 3.2, Y0 = -1.5, Y1 = 1.7;
  const tx = x => (x - X0) / (X1 - X0) * W, ty = y => H - (y - Y0) / (Y1 - Y0) * H;
  const st = {};
  const NAMES = { tanh: 'tanh', relu: 'ReLU', sigmoid: 'σ', linear: '' };
  const term = (i, digits = 2) => `${fmt(model.v[i], digits)}·${NAMES[act]}(${fmt(model.w[i], digits)}x ${model.b[i] < 0 ? '−' : '+'} ${Math.abs(model.b[i]).toFixed(digits)})`;
  const mathUp = mathUpdater('curve', () => {
    const tn = act === 'relu' ? '\\mathrm{ReLU}' : act === 'sigmoid' ? '\\sigma' : act === 'tanh' ? '\\tanh' : '';
    const terms = model.w.map((_, i) => `${num(model.v[i])}\\,${tn}(${num(model.w[i])}x ${model.b[i] < 0 ? '-' : '+'} ${Math.abs(model.b[i]).toFixed(2)})`);
    let s = `\\hat y(x) &= ${num(model.c)}`;
    const per = window.innerWidth < 640 ? 1 : 2; // terms per line
    terms.forEach((t, i) => { s += (i % per === 0 ? ' \\\\ &\\quad ' : ' ') + (t.startsWith('-') ? t : '+ ' + t); });
    tex($('#curve-tex'), `\\begin{aligned}${s}\\end{aligned}`);
  });
  const matUp = matUpdater('curve', () => {
    const f = ACTS[act].f, xs5 = [-2, -1, 0, 1, 2], hn = model.w.map((_, i) => 'h' + sub(i + 1));
    const Hm = xs5.map(x => model.w.map((w, i) => f(w * x + model.b[i])));
    const yh = Hm.map(r => r.reduce((s, h, i) => s + h * model.v[i], model.c));
    return meq([mt('parameters, one row per neuron', model.w.map((w, i) => [w, model.b[i], model.v[i]]), { rows: hn, cols: ['w', 'b', 'v'] })]) +
      meq([mt('x', xs5, { d: 0 }), '→', mt(`H = ${NAMES[act] || 'linear'}(x·w + b)`, Hm, { rows: xs5.map(x => 'x=' + x), cols: hn }), '·',
        mt('v', model.v, { rows: hn }), '+', `<div class="mt"><div class="mt-h">c</div><div class="mscalar">${fmt(model.c)}</div></div>`, '=', mt('ŷ', yh), 'vs', mt('target', xs5.map(TARGETS[target]))]);
  });
  const syncSliders = () => { setSlider(root, 'w', clamp(model.w[sel], -6, 6)); setSlider(root, 'b', clamp(model.b[sel], -10, 10)); setSlider(root, 'v', clamp(model.v[sel], -4, 4)); };
  const selBtns = () => { countButtons($('#curve-sel'), 1, k, sel + 1, i => { sel = i - 1; syncSliders(); render(); }, 'chip'); };
  const reset = () => { model = new Curve(k, act, seed); sel = Math.min(sel, k - 1); steps = 0; msg = ''; selBtns(); syncSliders(); render(); };
  const render = () => {
    ctx.fillStyle = '#fff'; ctx.fillRect(0, 0, W, H);
    ctx.strokeStyle = 'rgba(34,39,42,0.08)'; ctx.lineWidth = 1; ctx.beginPath();
    for (let x = -3; x <= 3; x++) { ctx.moveTo(tx(x), 0); ctx.lineTo(tx(x), H); }
    for (let y = -1; y <= 1.5; y += 0.5) { ctx.moveTo(0, ty(y)); ctx.lineTo(W, ty(y)); }
    ctx.stroke();
    ctx.strokeStyle = 'rgba(34,39,42,0.4)'; ctx.beginPath(); ctx.moveTo(0, ty(0)); ctx.lineTo(W, ty(0)); ctx.moveTo(tx(0), 0); ctx.lineTo(tx(0), H); ctx.stroke();
    const line = (fn, color, width, dash) => {
      ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = width; if (dash) ctx.setLineDash(dash); ctx.beginPath();
      let prev = null;
      for (let i = 0; i <= W; i += 2) {
        const x = X0 + (X1 - X0) * i / W, y = clamp(fn(x), Y0 - 2, Y1 + 2);
        if (i === 0 || (prev !== null && Math.abs(y - prev) > 0.6)) ctx.moveTo(i, ty(y)); else ctx.lineTo(i, ty(y));
        prev = y;
      }
      ctx.stroke(); ctx.restore();
    };
    line(TARGETS[target], MUTED, 2, [6, 5]);
    for (let i = 0; i < k; i++) line(x => model.v[i] * model.unit(i, x), i === sel ? TEAL : 'rgba(86,124,119,0.45)', i === sel ? 2.4 : 1.2);
    if (Math.abs(model.w[sel]) > 1e-3 && act !== 'linear') {
      const xc = -model.b[sel] / model.w[sel];
      if (xc > X0 && xc < X1) { ctx.fillStyle = TEAL; ctx.beginPath(); ctx.moveTo(tx(xc), H - 2); ctx.lineTo(tx(xc) - 6, H - 12); ctx.lineTo(tx(xc) + 6, H - 12); ctx.fill(); }
    }
    line(x => model.predict(x), RED, 3);
    ctx.fillStyle = MUTED; ctx.font = '11px JetBrains Mono, monospace';
    ctx.fillText('x →', W - 34, ty(0) - 6);
    const L = model.loss(xs, ys());
    $('#curve-loss').textContent = isFinite(L) ? L.toFixed(4) : '∞';
    $('#curve-params').textContent = 3 * k + 1;
    const xc = -model.b[sel] / model.w[sel];
    const hint = !anim.running() && steps === 0 && L > 0.002 ? '<br><span class="hint">the red curve doesn\'t match yet: press <b>▶ fit</b>, or drag the sliders</span>' : '';
    $('#curve-info').innerHTML = (msg ? `<b class="red">${msg}</b><br>` : '') +
      `ŷ(x) = ${fmt(model.c)} + Σ ${k} neuron${k > 1 ? 's' : ''}<br>neuron ${sel + 1}: <b>${term(sel)}</b>` +
      (act === 'linear' ? '<br>linear: just a sloped line' : isFinite(xc) ? `<br>its ${act === 'relu' ? 'kink' : 'bend'} sits at x = −b/w = ${fmt(xc)} (▲)` : '') + hint;
    mathUp(); matUp();
  };
  bindSliders(root, st, key => { model[key][sel] = st[key]; anim.stop(); msg = ''; render(); });
  const anim = animator($('#curve-fit'), ['▶ fit', '⏸ fitting…'], () => {
    const lr = 0.05 / (act === 'linear' ? k : 1), Y = ys();
    for (let s = 0; s < 30; s++) model.step(xs, Y, lr);
    steps += 30;
    if (!isFinite(model.loss(xs, Y))) { msg = 'blew up (learning rate too big for this setup); randomized'; seed++; model = new Curve(k, act, seed); }
    syncSliders(); render();
    return steps < 4000 && !msg;
  });
  $('#curve-fit').addEventListener('click', () => { steps = 0; msg = ''; });
  const fresh = () => { msg = ''; render(); nudge($('#curve-fit')); };
  countButtons($('#curve-k'), 1, 8, k, v => { anim.stop(); k = v; reset(); fresh(); });
  radio($$('[data-a]', root), b => { anim.stop(); act = b.dataset.a; reset(); fresh(); });
  radio($$('[data-t]', root), b => { anim.stop(); target = b.dataset.t; steps = 0; fresh(); });
  $('#curve-rand').onclick = () => { anim.stop(); seed++; reset(); fresh(); };
  reset();
  PYHOOKS.curve = {
    inject: () => ({ act, xs, ys: ys(), w: model.w, b: model.b, v: model.v, c0: model.c }),
    apply: ex => {
      anim.stop();
      if (ex.w.length !== k) { k = ex.w.length; countButtons($('#curve-k'), 1, 8, k, v => { anim.stop(); k = v; reset(); }); model = new Curve(k, act, seed); }
      Object.assign(model, { w: ex.w, b: ex.b, v: ex.v, c: ex.c });
      sel = Math.min(sel, k - 1); selBtns(); syncSliders(); msg = ''; render();
      return 'curve updated ↑';
    },
  };
})();

// =============== Demo 5: a hidden layer with k neurons ===============
(() => {
  const root = $('#xor'), cv = $('#xor-cv'), W = 360, H = 360, ctx = setup(cv, W, H);
  let k = 2, ds = 'xor4', data, net, sel = 0, seed = 5, probe = [0.5, -0.45], steps = 0;
  const st = {};
  const view = new NetView($('#xor-net'), { w: 400, h: 250, thumb: 46, res: 44, onNode: (l, i) => { sel = i; syncSliders(); selBtns(); render(); } });
  const handWired = () => { net.W[1] = [[6, -6], [-6, 6]]; net.b[1] = [-3, -3]; net.W[2] = [[8, 8]]; net.b[2] = [-4]; };
  const build = (keepWeights, randomized) => {
    data = makeData(ds, 120, 0.15, 11);
    if (!keepWeights) {
      net = new Net([2, k, 1], 'sigmoid', seed);
      if (ds === 'xor4' && k === 2 && !randomized) handWired();
    }
    net.mask = [null, Array(k).fill(1), [1]];
    sel = Math.min(sel, k - 1);
    view.layout([2, k, 1], [['x₁', 'x₂'], Array.from({ length: k }, (_, i) => 'h' + sub(i + 1)), ['out']]);
    selBtns(); syncSliders(); render();
    if (!keepWeights && net.evaluate(data).acc < 0.97) nudge($('#xor-train'));
  };
  const selBtns = () => countButtons($('#xor-sel'), 1, k, sel + 1, i => { sel = i - 1; syncSliders(); render(); }, 'chip')
    .forEach((b, i) => { b.textContent = 'h' + sub(i + 1); });
  const syncSliders = () => {
    setSlider(root, 'w1', clamp(net.W[1][sel][0], -12, 12)); setSlider(root, 'w2', clamp(net.W[1][sel][1], -12, 12));
    setSlider(root, 'b', clamp(net.b[1][sel], -12, 12)); setSlider(root, 'v', clamp(net.W[2][0][sel], -12, 12)); setSlider(root, 'c', clamp(net.b[2][0], -12, 12));
    $('#xor-off').checked = net.mask[1][sel] === 0;
  };
  const matUp = matUpdater('xor', () => {
    const { A, Z } = net.forward(probe[0], probe[1]), hn = Array.from({ length: k }, (_, i) => 'h' + sub(i + 1));
    const h = A[1].map((v, i) => net.mask[1][i] ? v : 0);
    return meq([mt('W₁', net.W[1], { rows: hn, cols: ['x₁', 'x₂'] }), '·', mt('x', probe, { rows: ['x₁', 'x₂'] }), '+', mt('b₁', net.b[1], { rows: hn }), '=',
      mt('z₁', Z[1], { rows: hn }), 'σ →', mt('h', h, { rows: hn, d: 3 })]) +
      meq([mt('w₂', net.W[2], { rows: ['out'], cols: hn }), '·', mt('h', h, { rows: hn, d: 3 }), '+', mt('b₂', net.b[2]), '=',
        mt('z₂', Z[2]), 'σ →', mt('p', A[2], { d: 3 })]);
  });
  const mathUp = mathUpdater('xor', () => {
    const { A } = net.forward(probe[0], probe[1]);
    tex($('#xor-tex'), `W_1 = ${bmat(net.W[1])}, \\qquad \\mathbf{b}_1 = ${col(net.b[1])}, \\qquad \\mathbf{w}_2 = ${bmat([net.W[2][0]])}, \\qquad b_2 = ${num(net.b[2][0])}`);
    tex($('#xor-tex2'), `\\mathbf{x} = ${col(probe)} \\qquad \\Rightarrow \\qquad \\mathbf{h} = ${col(A[1].map(v => num(v, 3)))} \\qquad \\Rightarrow \\qquad p = ${num(A[2][0], 3)}`);
  });
  const render = () => {
    drawHeat(ctx, W, H, (x, y) => net.predict(x, y), 120);
    drawAxes(ctx, W, H); drawPoints(ctx, W, H, data, 3.5); drawProbe(ctx, W, H, probe);
    view.update(net, probe, [1, sel]);
    const { A, Z } = net.forward(probe[0], probe[1]);
    const lines = [];
    for (let i = 0; i < k; i++) {
      const [a, b] = net.W[1][i], bb = net.b[1][i];
      lines.push(`h${sub(i + 1)} = σ(${fmt(a, 1)}·x₁ ${b < 0 ? '−' : '+'} ${Math.abs(b).toFixed(1)}·x₂ ${bb < 0 ? '−' : '+'} ${Math.abs(bb).toFixed(1)}) = σ(${fmt(Z[1][i])}) = <b>${net.mask[1][i] ? fmt(A[1][i]) : 'off'}</b>`);
    }
    const terms = net.W[2][0].map((v, i) => `${fmt(v, 1)}·h${sub(i + 1)}`).join(' + ').replace(/\+ −/g, '− ');
    lines.push(`out = σ(${terms} ${net.b[2][0] < 0 ? '−' : '+'} ${Math.abs(net.b[2][0]).toFixed(1)}) = σ(${fmt(Z[2][0])}) = <b class="${A[2][0] >= 0.5 ? 'red' : 'teal'}">${fmt(A[2][0])}</b> <span class="small">at x = (${fmt(probe[0])}, ${fmt(probe[1])})</span>`);
    $('#xor-out').innerHTML = lines.join('<br>');
    $('#xor-acc').textContent = pct(net.evaluate(data).acc);
    mathUp(); matUp();
  };
  bindSliders(root, st, key => {
    anim.stop();
    if (key === 'w1') net.W[1][sel][0] = st.w1; else if (key === 'w2') net.W[1][sel][1] = st.w2;
    else if (key === 'b') net.b[1][sel] = st.b; else if (key === 'v') net.W[2][0][sel] = st.v; else net.b[2][0] = st.c;
    render();
  }, { w1: v => fmt(v, 1), w2: v => fmt(v, 1), b: v => fmt(v, 1), v: v => fmt(v, 1), c: v => fmt(v, 1) });
  $('#xor-off').onchange = () => { net.mask[1][sel] = $('#xor-off').checked ? 0 : 1; render(); };
  const anim = animator($('#xor-train'), ['▶ let it learn', '⏸ learning…'], () => {
    for (let s = 0; s < 25; s++) net.trainBatch(data, 2);
    steps += 25; syncSliders(); render();
    return steps < 3000;
  });
  $('#xor-train').addEventListener('click', () => { steps = 0; });
  $('#xor-rand').onclick = () => { anim.stop(); seed++; build(false, true); };
  countButtons($('#xor-k'), 1, 6, k, v => { anim.stop(); k = v; build(false); });
  radio($$('[data-d]', root), b => { anim.stop(); ds = b.dataset.d; build(false); });
  dragProbe(cv, W, H, p => { probe = p; render(); });
  build(false);
  PYHOOKS.xor = {
    inject: () => ({ X: data.map(p => [p.x, p.y]), y: data.map(p => p.l), W1: net.W[1], b1: net.b[1], W2: net.W[2], b2: net.b[2] }),
    apply: ex => {
      anim.stop();
      const kk = ex.W1.length;
      if (kk !== k) { k = kk; countButtons($('#xor-k'), 1, 6, k, v => { anim.stop(); k = v; build(false); }); net = new Net([2, k, 1], 'sigmoid', seed); }
      net.W[1] = ex.W1; net.b[1] = ex.b1; net.W[2] = ex.W2; net.b[2] = ex.b2;
      build(true);
      return 'network updated ↑';
    },
  };
})();

// =============== Demo 6: loss ===============
(() => {
  const root = $('#loss'), cv = $('#loss-cv'), W = 620, H = 220, ctx = setup(cv, W, H), inp = $('#loss-p');
  let y = 1;
  const YM = 5, pad = 28;
  const tx = p => pad + p * (W - pad - 10), ty = v => H - 20 - Math.min(v, YM) / YM * (H - 34);
  const L = p => (y ? -Math.log(p) : -Math.log(1 - p));
  const render = () => {
    const p = +inp.value; inp.parentElement.querySelector('output').textContent = p.toFixed(3);
    ctx.fillStyle = '#fff'; ctx.fillRect(0, 0, W, H);
    ctx.strokeStyle = 'rgba(34,39,42,0.08)'; ctx.beginPath();
    for (let v = 1; v <= YM; v++) { ctx.moveTo(pad, ty(v)); ctx.lineTo(W, ty(v)); }
    ctx.stroke();
    ctx.fillStyle = MUTED; ctx.font = '11px JetBrains Mono, monospace';
    for (let v = 0; v <= YM; v++) ctx.fillText(v, 8, ty(v) + 4);
    for (const q of [0, 0.5, 1]) ctx.fillText(q, tx(q) - 6, H - 5);
    ctx.fillText('loss', pad + 4, 12); ctx.fillText('guess p →', W - 80, H - 24);
    ctx.strokeStyle = y ? RED : TEAL; ctx.lineWidth = 2.5; ctx.beginPath();
    for (let i = 1; i < 400; i++) { const q = i / 400, X = tx(q), Y = ty(L(q)); i > 1 ? ctx.lineTo(X, Y) : ctx.moveTo(X, Y); }
    ctx.stroke();
    ctx.fillStyle = FG; ctx.beginPath(); ctx.arc(tx(p), ty(L(p)), 6, 0, 2 * Math.PI); ctx.fill();
    const l = L(p), right = (p >= 0.5) === (y === 1), conf = Math.max(p, 1 - p);
    const mood = right ? (conf > 0.9 ? 'right and confident: almost no penalty 😌' : 'right, but hesitant: a small penalty')
      : (conf > 0.9 ? 'confidently WRONG: huge penalty 😱' : 'wrong: a real penalty');
    $('#loss-out').innerHTML = `true label ${y ? '<span class="red">red</span>' : '<span class="teal">teal</span>'}, network says p(red) = ${p.toFixed(3)}<br>` +
      `loss = −log(${y ? p.toFixed(3) : (1 - p).toFixed(3)}) = <span class="big">${l.toFixed(3)}</span> · ${mood}`;
  };
  radio($$('[data-y]', root), b => { y = +b.dataset.y; render(); });
  inp.addEventListener('input', render);
  render();
  PYHOOKS.loss = { inject: () => ({}) };
})();

// =============== Demo 7: gradient descent with 1 or 2 knobs ===============
(() => {
  const cv = $('#gd-cv'), W = 620, H = 280, ctx = setup(cv, W, H), lrIn = $('#gd-lr');
  const cv2 = $('#gd-cv2'), S = 440, ctx2 = setup(cv2, S, S);
  const f = w => 0.08 * w ** 4 - 0.55 * w * w + 0.25 * w + 1.2, df = w => 0.32 * w ** 3 - 1.1 * w + 0.25;
  const f2 = (a, b) => { const u = 0.8 * a + 0.6 * b, s = -0.6 * a + 0.8 * b; return f(u) + 1.2 * s * s; };
  const g2 = (a, b) => { const u = 0.8 * a + 0.6 * b, s = -0.6 * a + 0.8 * b, d = df(u); return [0.8 * d - 1.44 * s, 0.6 * d + 1.92 * s]; };
  const X0 = -3.2, X1 = 3.2, Y0 = -0.6, Y1 = 3.8;
  const tx = w => (w - X0) / (X1 - X0) * W, ty = v => H - (v - Y0) / (Y1 - Y0) * H;
  const t2 = v => (v + 3.2) / 6.4 * S, t2y = v => S - (v + 3.2) / 6.4 * S;
  let mode = 1, w = 2.6, trail = [w], boom = false, p2 = [2.4, -1.2], trail2 = [p2.slice()], boom2 = false, timer = null;
  const lr = () => +lrIn.value;
  // 2-knob landscape, computed once: a smooth color fill (image) + contour lines as vector paths
  const contour = (() => {
    const cap = 12, T = v => Math.log1p(Math.max(0, v + 0.3)) / Math.log1p(cap);
    const lo = [64, 100, 95], hi = [250, 248, 246];
    const R = 200, off = document.createElement('canvas'); off.width = R; off.height = R;
    const o = off.getContext('2d'), img = o.createImageData(R, R);
    for (let j = 0; j < R; j++) for (let i = 0; i < R; i++) {
      const t = clamp(T(f2(-3.2 + 6.4 * (i + 0.5) / R, 3.2 - 6.4 * (j + 0.5) / R)), 0, 1), k = 4 * (j * R + i);
      for (let c = 0; c < 3; c++) img.data[k + c] = lo[c] + (hi[c] - lo[c]) * Math.sqrt(t);
      img.data[k + 3] = 255;
    }
    o.putImageData(img, 0, 0);
    // marching squares on an (N+1)^2 grid of samples; segments interpolated linearly along cell edges
    const N = 180, M = N + 1, G = new Float32Array(M * M);
    for (let j = 0; j < M; j++) for (let i = 0; i < M; i++) G[j * M + i] = f2(-3.2 + 6.4 * i / N, 3.2 - 6.4 * j / N);
    const CASES = [[], [[3, 0]], [[0, 1]], [[3, 1]], [[1, 2]], [[3, 0], [1, 2]], [[0, 2]], [[3, 2]], [[2, 3]], [[0, 2]], [[0, 1], [2, 3]], [[1, 2]], [[1, 3]], [[0, 1]], [[3, 0]], []];
    const path = new Path2D(), sc = S / N;
    for (let k = 1; k < 16; k++) {
      const L = Math.expm1(k / 16 * Math.log1p(cap)) - 0.3;
      for (let j = 0; j < N; j++) for (let i = 0; i < N; i++) {
        const v0 = G[j * M + i], v1 = G[j * M + i + 1], v2 = G[(j + 1) * M + i + 1], v3 = G[(j + 1) * M + i];
        const c = (v0 > L) | ((v1 > L) << 1) | ((v2 > L) << 2) | ((v3 > L) << 3);
        if (c === 0 || c === 15) continue;
        const pt = e => {
          if (e === 0) return [i + (L - v0) / (v1 - v0), j];
          if (e === 1) return [i + 1, j + (L - v1) / (v2 - v1)];
          if (e === 2) return [i + (L - v3) / (v2 - v3), j + 1];
          return [i, j + (L - v0) / (v3 - v0)];
        };
        for (const [ea, eb] of CASES[c]) {
          const [ax, ay] = pt(ea), [bx, by] = pt(eb);
          path.moveTo(ax * sc, ay * sc); path.lineTo(bx * sc, by * sc);
        }
      }
    }
    return { img: off, path };
  })();
  // simulate ahead from a start point at the current learning rate: what will happen?
  const forecast = (start, eta, two) => {
    let x = start.slice ? start.slice() : start, flips = 0, prevDir = 0;
    const path = [x];
    for (let n = 1; n <= 400; n++) {
      let dir;
      if (two) { const g = g2(...x); x = [x[0] - eta * g[0], x[1] - eta * g[1]]; dir = Math.sign(g[1] * 0.8 - g[0] * 0.6) || Math.sign(g[0]); }
      else { const g = df(x); x = x - eta * g; dir = Math.sign(g); }
      if (prevDir && dir && dir !== prevDir) flips++;
      prevDir = dir || prevDir;
      path.push(x);
      const far = two ? (!x.every(isFinite) || Math.abs(x[0]) > 6 || Math.abs(x[1]) > 6) : (!isFinite(x) || Math.abs(x) > 5);
      if (far) return { path, kind: 'boom', n };
      if ((two ? Math.hypot(...g2(...x)) : Math.abs(df(x))) < 1e-3) return { path, kind: 'settle', n, at: x, flips };
    }
    return { path, kind: 'bounce', n: 400, flips };
  };
  const outcome = (fc, two) => {
    if (fc.kind === 'boom') return `<b class="red">💥 flies off after ${fc.n} step${fc.n > 1 ? 's' : ''}</b>`;
    if (fc.kind === 'bounce') return '<b>keeps bouncing, never settles</b>';
    if (fc.n <= 1) return '<b>already at the bottom</b>';
    const deep = two ? 0.8 * fc.at[0] + 0.6 * fc.at[1] < 0 : fc.at < 0;
    const where = deep ? 'the deep valley' : 'the shallow valley (a local minimum)';
    const how = fc.flips >= 3 ? 'zigzags, then settles' : fc.n > 120 ? 'crawls slowly, then settles' : 'settles';
    return `<b>${how}</b> in ${where} after ${fc.n} steps`;
  };
  const previewLine = fc => `<span class="hint">at learning rate ${lr().toFixed(2)}: ${outcome(fc, mode === 2)} · dashed = the next steps · press <b>step</b> or <b>▶ run</b></span>`;
  const render1 = () => {
    ctx.fillStyle = '#fff'; ctx.fillRect(0, 0, W, H);
    ctx.fillStyle = 'rgba(204,42,65,0.06)'; ctx.beginPath(); ctx.moveTo(0, H);
    for (let i = 0; i <= W; i++) ctx.lineTo(i, ty(f(X0 + (X1 - X0) * i / W)));
    ctx.lineTo(W, H); ctx.fill();
    ctx.strokeStyle = FG; ctx.lineWidth = 2.2; ctx.beginPath();
    for (let i = 0; i <= W; i++) { const v = ty(f(X0 + (X1 - X0) * i / W)); i ? ctx.lineTo(i, v) : ctx.moveTo(i, v); }
    ctx.stroke();
    ctx.fillStyle = MUTED; ctx.font = '11px JetBrains Mono, monospace';
    ctx.fillText('loss', 6, 14); ctx.fillText('knob w →', W - 66, H - 8);
    ctx.strokeStyle = 'rgba(204,42,65,0.45)'; ctx.lineWidth = 1.2; ctx.beginPath();
    trail.forEach((t, i) => { const X = tx(t), Y = ty(f(t)); i ? ctx.lineTo(X, Y) : ctx.moveTo(X, Y); });
    ctx.stroke();
    for (const t of trail) { if (t < X0 || t > X1) continue; ctx.fillStyle = 'rgba(204,42,65,0.35)'; ctx.beginPath(); ctx.arc(tx(t), ty(f(t)), 3, 0, 2 * Math.PI); ctx.fill(); }
    if (boom) {
      $('#gd-out').innerHTML = `💥 The ball flew off the chart (w = ${fmt(w, 1)}). The learning rate was so big that each step overshot the valley by more than the last. Press <b>reset</b>.`;
      return;
    }
    const fc = timer ? null : forecast(w, lr(), false);
    if (fc && fc.n > 1) {
      const pts = fc.path.slice(0, 14).filter(t => t >= X0 && t <= X1);
      ctx.save(); ctx.setLineDash([3, 4]); ctx.strokeStyle = 'rgba(204,42,65,0.7)'; ctx.lineWidth = 1.3; ctx.beginPath();
      pts.forEach((t, i) => { const X = tx(t), Y = ty(f(t)); i ? ctx.lineTo(X, Y) : ctx.moveTo(X, Y); });
      ctx.stroke(); ctx.restore();
      ctx.strokeStyle = 'rgba(204,42,65,0.8)'; ctx.lineWidth = 1.2;
      for (const t of pts.slice(1)) { ctx.beginPath(); ctx.arc(tx(t), ty(f(t)), 3.5, 0, 2 * Math.PI); ctx.stroke(); }
    }
    const s = df(w), dx = 0.6;
    ctx.save(); ctx.setLineDash([5, 4]); ctx.strokeStyle = TEAL; ctx.lineWidth = 1.8; ctx.beginPath();
    ctx.moveTo(tx(w - dx), ty(f(w) - s * dx)); ctx.lineTo(tx(w + dx), ty(f(w) + s * dx)); ctx.stroke(); ctx.restore();
    ctx.fillStyle = RED; ctx.beginPath(); ctx.arc(tx(w), ty(f(w)), 8, 0, 2 * Math.PI); ctx.fill();
    ctx.strokeStyle = '#fff'; ctx.lineWidth = 2; ctx.stroke();
    const step = -lr() * s;
    $('#gd-out').innerHTML = `w = <b>${fmt(w, 3)}</b> · loss = <b>${fmt(f(w), 3)}</b> · slope = <b>${fmt(s, 3)}</b><br>` +
      `next step = −${lr().toFixed(2)} × ${fmt(s, 3)} = <b>${fmt(step, 3)}</b> ${Math.abs(s) < 0.01 ? '· flat here, arrived 🏁' : step > 0 ? '→ move right' : '← move left'} · steps: ${trail.length - 1}` +
      (fc ? '<br>' + previewLine(fc) : '');
  };
  const render2 = () => {
    ctx2.imageSmoothingEnabled = true; ctx2.imageSmoothingQuality = 'high'; ctx2.drawImage(contour.img, 0, 0, S, S);
    ctx2.strokeStyle = 'rgba(34,39,42,0.2)'; ctx2.lineWidth = 1; ctx2.lineJoin = 'round'; ctx2.stroke(contour.path);
    ctx2.strokeStyle = 'rgba(34,39,42,0.25)'; ctx2.lineWidth = 1; ctx2.beginPath();
    ctx2.moveTo(t2(0), 0); ctx2.lineTo(t2(0), S); ctx2.moveTo(0, t2y(0)); ctx2.lineTo(S, t2y(0)); ctx2.stroke();
    ctx2.fillStyle = FG; ctx2.font = '11px JetBrains Mono, monospace'; ctx2.fillText('w₁ →', S - 34, t2y(0) - 6); ctx2.fillText('w₂ ↑', t2(0) + 6, 14);
    ctx2.strokeStyle = RED; ctx2.lineWidth = 1.5; ctx2.beginPath();
    trail2.forEach(([a, b], i) => { i ? ctx2.lineTo(t2(a), t2y(b)) : ctx2.moveTo(t2(a), t2y(b)); });
    ctx2.stroke();
    ctx2.fillStyle = 'rgba(204,42,65,0.6)';
    for (const [a, b] of trail2) { ctx2.beginPath(); ctx2.arc(t2(a), t2y(b), 2.6, 0, 2 * Math.PI); ctx2.fill(); }
    if (boom2) {
      $('#gd-out').innerHTML = `💥 Flew off the map. Across the narrow valley the curvature is 2.4, so any learning rate above 2/2.4 ≈ 0.83 makes each zigzag bigger than the last. Press <b>reset</b>.`;
      return;
    }
    const [a, b] = p2, [ga, gb] = g2(a, b), gn = Math.hypot(ga, gb);
    const fc = timer ? null : forecast(p2, lr(), true);
    if (fc && fc.n > 1) {
      const pts = fc.path.slice(0, 20).filter(([u, v]) => Math.abs(u) <= 3.3 && Math.abs(v) <= 3.3);
      ctx2.save(); ctx2.setLineDash([3, 4]); ctx2.strokeStyle = 'rgba(204,42,65,0.8)'; ctx2.lineWidth = 1.3; ctx2.beginPath();
      pts.forEach(([u, v], i) => { i ? ctx2.lineTo(t2(u), t2y(v)) : ctx2.moveTo(t2(u), t2y(v)); });
      ctx2.stroke(); ctx2.restore();
      ctx2.strokeStyle = 'rgba(204,42,65,0.85)'; ctx2.lineWidth = 1.2;
      for (const [u, v] of pts.slice(1)) { ctx2.beginPath(); ctx2.arc(t2(u), t2y(v), 3, 0, 2 * Math.PI); ctx2.stroke(); }
    }
    if (gn > 1e-6) {
      const L = Math.min(60, 12 + gn * 8), ex = t2(a) - ga / gn * L, ey = t2y(b) + gb / gn * L;
      ctx2.strokeStyle = FG; ctx2.fillStyle = FG; ctx2.lineWidth = 2; ctx2.beginPath(); ctx2.moveTo(t2(a), t2y(b)); ctx2.lineTo(ex, ey); ctx2.stroke();
      const ang = Math.atan2(ey - t2y(b), ex - t2(a)); ctx2.beginPath(); ctx2.moveTo(ex, ey);
      ctx2.lineTo(ex - 9 * Math.cos(ang - 0.4), ey - 9 * Math.sin(ang - 0.4)); ctx2.lineTo(ex - 9 * Math.cos(ang + 0.4), ey - 9 * Math.sin(ang + 0.4)); ctx2.fill();
    }
    ctx2.fillStyle = RED; ctx2.beginPath(); ctx2.arc(t2(a), t2y(b), 7, 0, 2 * Math.PI); ctx2.fill(); ctx2.strokeStyle = '#fff'; ctx2.lineWidth = 2; ctx2.stroke();
    $('#gd-out').innerHTML = `(w₁, w₂) = (<b>${fmt(a, 3)}</b>, <b>${fmt(b, 3)}</b>) · loss = <b>${fmt(f2(a, b), 3)}</b><br>` +
      `gradient = (${fmt(ga, 3)}, ${fmt(gb, 3)}) · next step = −${lr().toFixed(2)} × gradient = (${fmt(-lr() * ga, 3)}, ${fmt(-lr() * gb, 3)})` +
      `${gn < 0.01 ? ' · flat, arrived 🏁' : ''} · steps: ${trail2.length - 1}` + (fc ? '<br>' + previewLine(fc) : '');
  };
  const render = () => { lrIn.parentElement.querySelector('output').textContent = lr().toFixed(2); mode === 1 ? render1() : render2(); };
  const stop = () => { clearInterval(timer); timer = null; $('#gd-run').textContent = '▶ run'; $('#gd-run').classList.remove('on'); };
  const doStep = () => {
    if (mode === 1) {
      if (boom) return;
      w = w - lr() * df(w); trail.push(w);
      if (!isFinite(w) || Math.abs(w) > 5) { boom = true; stop(); }
    } else {
      if (boom2) return;
      const [ga, gb] = g2(...p2); p2 = [p2[0] - lr() * ga, p2[1] - lr() * gb]; trail2.push(p2.slice());
      if (!p2.every(isFinite) || Math.abs(p2[0]) > 6 || Math.abs(p2[1]) > 6) { boom2 = true; stop(); }
    }
    render();
  };
  const flat = () => (mode === 1 ? Math.abs(df(w)) < 1e-3 : Math.hypot(...g2(...p2)) < 1e-3);
  $('#gd-step').onclick = doStep;
  $('#gd-run').onclick = () => {
    if (timer) return stop();
    $('#gd-run').textContent = '⏸ pause'; $('#gd-run').classList.add('on');
    timer = setInterval(() => { doStep(); if (flat()) stop(); }, mode === 1 ? 220 : 120);
  };
  const reset = () => { stop(); if (mode === 1) { w = 2.6; trail = [w]; boom = false; } else { p2 = [2.4, -1.2]; trail2 = [p2.slice()]; boom2 = false; } render(); };
  $('#gd-reset').onclick = reset;
  lrIn.addEventListener('input', () => {
    stop();
    if (mode === 1 && trail.length > 1) { w = trail[0]; trail = [w]; boom = false; }
    if (mode === 2 && trail2.length > 1) { p2 = trail2[0].slice(); trail2 = [p2.slice()]; boom2 = false; }
    render();
  });
  lrIn.addEventListener('change', () => nudge($('#gd-run')));
  cv.addEventListener('click', e => { const [px] = evtPos(cv, e); stop(); w = clamp(X0 + (X1 - X0) * px / W, -3, 3); trail = [w]; boom = false; render(); });
  cv2.addEventListener('click', e => { const [px, py] = evtPos(cv2, e); stop(); p2 = [px / S * 6.4 - 3.2, (S - py) / S * 6.4 - 3.2]; trail2 = [p2.slice()]; boom2 = false; render(); });
  const setMode = m => { stop(); mode = m; cv.style.display = m === 1 ? '' : 'none'; cv2.style.display = m === 2 ? '' : 'none'; render(); };
  radio($$('#gd [data-m]'), b => setMode(+b.dataset.m));
  render();
  PYHOOKS.gd = {
    inject: () => ({ w0: w, lr: lr() }),
    apply: ex => {
      if (mode !== 1) { $$('#gd [data-m]').forEach(b => b.classList.toggle('on', b.dataset.m === '1')); setMode(1); }
      stop(); const path = ex.trail; let i = 1; w = path[0]; trail = [w]; boom = false; render();
      timer = setInterval(() => {
        if (i >= path.length) { stop(); return; }
        w = path[i++]; trail.push(w);
        if (!isFinite(w) || Math.abs(w) > 5) { boom = true; stop(); }
        render();
      }, 150);
      $('#gd-run').textContent = '⏸ pause'; $('#gd-run').classList.add('on');
      return 'replaying the path ↑';
    },
  };
})();

// =============== Demo 8: backprop through 1 -> k -> 1 ===============
(() => {
  const root = $('#bp'), x = 1.5, y = 1, LR = 0.5;
  const DEF = { w: [0.8, -0.5, 1.5], v: [-1.2, 0.6, -0.4] };
  let k = 1, step = 0, P = { w: [], v: [] }, V = {}, note = '';
  const compute = () => {
    const z1 = P.w.map(w => w * x), h = z1.map(sig), z2 = h.reduce((s, hi, i) => s + P.v[i] * hi, 0), p = sig(z2), L = -Math.log(p);
    const gz2 = p - y, gv = h.map(hi => gz2 * hi), gh = P.v.map(v => gz2 * v), gz1 = gh.map((g, i) => g * h[i] * (1 - h[i])), gw = gz1.map(g => g * x);
    V = { z1, h, z2, p, L, gz2, gv, gh, gz1, gw };
  };
  const list = (arr, f) => arr.map((v, i) => f(v, i)).join(', ');
  const steps = () => [
    `<b>Forward 1: hidden layer.</b> For each hidden neuron, zᵢ = wᵢ·x and hᵢ = σ(zᵢ):<br>${list(V.z1, (z, i) => `z${sub(i + 1)} = ${fmt(P.w[i])}×${x} = ${fmt(z, 3)} → h${sub(i + 1)} = ${fmt(V.h[i], 3)}`)}`,
    `<b>Forward 2: output.</b> z = ${list(P.v, (v, i) => `${fmt(v)}·h${sub(i + 1)}`).replace(/, /g, ' + ')} = <b>${fmt(V.z2, 3)}</b>, p = σ(z) = <b>${fmt(V.p, 3)}</b>. The guess that y = 1.`,
    `<b>Forward 3: loss.</b> L = −log(p) = <b>${fmt(V.L, 3)}</b>. The truth is y = 1, so we want p bigger. Now let's assign blame, going backward.`,
    `<b>Backward 1.</b> ∂L/∂z = p − y = ${fmt(V.p, 3)} − 1 = <b>${fmt(V.gz2, 3)}</b> (sigmoid + cross-entropy simplify to "guess minus truth"). Negative: raising z would lower the loss.`,
    `<b>Backward 2: output weights.</b> ∂L/∂vᵢ = ∂L/∂z × hᵢ:<br>${list(V.gv, (g, i) => `∂L/∂v${sub(i + 1)} = ${fmt(V.gz2, 3)}×${fmt(V.h[i], 3)} = <b>${fmt(g, 3)}</b>`)}`,
    `<b>Backward 3: into the hidden neurons.</b> ∂L/∂hᵢ = ∂L/∂z × vᵢ. Each neuron's blame is proportional to its outgoing weight:<br>${list(V.gh, (g, i) => `∂L/∂h${sub(i + 1)} = ${fmt(V.gz2, 3)}×${fmt(P.v[i])} = <b>${fmt(g, 3)}</b>`)}`,
    `<b>Backward 4: through σ.</b> ∂L/∂zᵢ = ∂L/∂hᵢ × hᵢ(1−hᵢ), the activation's slope:<br>${list(V.gz1, (g, i) => `∂L/∂z${sub(i + 1)} = ${fmt(V.gh[i], 3)}×${fmt(V.h[i] * (1 - V.h[i]), 3)} = <b>${fmt(g, 3)}</b>`)}`,
    `<b>Backward 5: input weights.</b> ∂L/∂wᵢ = ∂L/∂zᵢ × x:<br>${list(V.gw, (g, i) => `∂L/∂w${sub(i + 1)} = <b>${fmt(g, 3)}</b>`)}<br>Done: a slope for every knob. Press <b>apply update</b>.`,
  ];
  const NSTEP = 8;
  const graph = () => {
    const rowH = 92, H = Math.max(150, k * rowH + 24), Wd = 720, mid = H / 2, ys = i => mid + (i - (k - 1) / 2) * rowH;
    const box = (cx, cy, w, h, name, fl, gl, hot) =>
      `<rect x="${cx - w / 2}" y="${cy - h / 2}" width="${w}" height="${h}" rx="8" fill="${hot ? '#fff1d6' : '#fff'}" stroke="${FG}" stroke-width="1.5"/>` +
      `<text x="${cx}" y="${cy - h / 2 + 16}" text-anchor="middle" font-weight="600">${name}</text>` +
      `<text x="${cx}" y="${cy + 4}" text-anchor="middle">${fl}</text><text x="${cx}" y="${cy + h / 2 - 8}" text-anchor="middle" fill="${RED}">${gl}</text>`;
    const edge = (x1, y1, x2, y2, lab, glab) => {
      const mx = x1 + (x2 - x1) * 0.5, my = y1 + (y2 - y1) * 0.5;
      return `<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="${FG}" stroke-width="1.4" marker-end="url(#bpa)"/>` +
        `<text x="${mx}" y="${my - 6}" text-anchor="middle" fill="${MUTED}" paint-order="stroke" stroke="#f8f7f5" stroke-width="4">${lab}</text>` +
        (glab ? `<text x="${mx}" y="${my + 14}" text-anchor="middle" fill="${RED}" paint-order="stroke" stroke="#f8f7f5" stroke-width="4">${glab}</text>` : '');
    };
    const xX = 45, xH = 270, xO = 510, xL = 668;
    let s = `<svg viewBox="0 0 ${Wd} ${H}" font-family="JetBrains Mono, monospace" font-size="12"><defs><marker id="bpa" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="${FG}"/></marker></defs>`;
    for (let i = 0; i < k; i++) {
      s += edge(xX + 32, mid, xH - 76, ys(i), `w${sub(i + 1)}=${fmt(P.w[i])}`, step >= 8 ? `∂ ${fmt(V.gw[i], 3)}` : '');
      s += edge(xH + 76, ys(i), xO - 72, mid, `v${sub(i + 1)}=${fmt(P.v[i])}`, step >= 5 ? `∂ ${fmt(V.gv[i], 3)}` : '');
    }
    s += edge(xO + 72, mid, xL - 36, mid, '−log', '');
    s += box(xX, mid, 64, 58, 'x', String(x), '', false);
    for (let i = 0; i < k; i++) {
      const fl = step >= 1 ? `z ${fmt(V.z1[i])} · h ${fmt(V.h[i])}` : '';
      const gl = step >= 7 ? `∂h ${fmt(V.gh[i])} · ∂z ${fmt(V.gz1[i])}` : step >= 6 ? `∂h ${fmt(V.gh[i])}` : '';
      s += box(xH, ys(i), 152, 64, `hidden h${sub(i + 1)}`, fl, gl, step === 1 || step === 6 || step === 7);
    }
    s += box(xO, mid, 144, 64, 'output', step >= 2 ? `z ${fmt(V.z2)} · p ${fmt(V.p)}` : '', step >= 4 ? `∂z ${fmt(V.gz2, 3)}` : '', step === 2 || step === 4);
    s += box(xL, mid, 72, 64, 'L', step >= 3 ? fmt(V.L, 3) : '', step >= 4 ? '∂ 1' : '', step === 3);
    s += '</svg>';
    $('#bp-graph').innerHTML = s;
  };
  const matUp = matUpdater('bp', () => {
    const hn = P.w.map((_, i) => 'h' + sub(i + 1));
    const rowsF = P.w.map((w, i) => [w, V.z1[i], V.h[i], P.v[i]]);
    const rowsB = P.w.map((_, i) => [V.gv[i], V.gh[i], V.gz1[i], V.gw[i]]);
    return meq([mt('forward, one row per hidden neuron', rowsF, { rows: hn, cols: ['w', 'z = w·x', 'h = σ(z)', 'v'], d: 3 }), '→',
      mt('output', [[V.z2, V.p, V.L]], { cols: ['z', 'p', 'L'], d: 3 })]) +
      meq([mt('output blame', [[V.gz2]], { cols: ['∂L/∂z = p − y'], d: 3 }), '→',
        mt('backward, one row per hidden neuron', rowsB, { rows: hn, cols: ['∂L/∂v', '∂L/∂h', '∂L/∂z', '∂L/∂w'], d: 3 })]);
  });
  const render = () => {
    compute(); graph(); matUp();
    $('#bp-explain').innerHTML = note || (step === 0 ? `Weights: ${list(P.w, (w, i) => `w${sub(i + 1)} = ${fmt(w)}`)}; ${list(P.v, (v, i) => `v${sub(i + 1)} = ${fmt(v)}`)}. Press <b>next</b> to run the forward pass.` : steps()[step - 1]);
    $('#bp-next').disabled = step >= NSTEP;
    $('#bp-upd').disabled = step < NSTEP;
  };
  const sliders = () => {
    const box = $('#bp-sliders'); box.innerHTML = '';
    for (let i = 0; i < k; i++) {
      box.insertAdjacentHTML('beforeend',
        `<label class="sl"><span>w${sub(i + 1)} in</span><input type="range" min="-3" max="3" step="0.05" data-k="w${i}"><output></output></label>` +
        `<label class="sl"><span>v${sub(i + 1)} out</span><input type="range" min="-3" max="3" step="0.05" data-k="v${i}"><output></output></label>`);
    }
    const st = {};
    for (let i = 0; i < k; i++) { st['w' + i] = P.w[i]; st['v' + i] = P.v[i]; }
    bindSliders(box, st, key => { P[key[0]][+key.slice(1)] = st[key]; step = 0; note = ''; render(); nudge($('#bp-next')); });
  };
  const setK = kk => { k = kk; P = { w: DEF.w.slice(0, k), v: DEF.v.slice(0, k) }; step = 0; note = ''; sliders(); render(); };
  radio($$('#bp [data-k]').filter(b => b.tagName === 'BUTTON'), b => setK(+b.dataset.k));
  $('#bp-next').onclick = () => { step++; note = ''; render(); };
  $('#bp-all').onclick = () => { step = NSTEP; note = ''; render(); };
  $('#bp-reset').onclick = () => setK(k);
  $('#bp-upd').onclick = () => {
    const before = V.L;
    P.w = P.w.map((w, i) => clamp(w - LR * V.gw[i], -3, 3)); P.v = P.v.map((v, i) => clamp(v - LR * V.gv[i], -3, 3));
    sliders(); step = NSTEP; compute();
    note = `Updated every weight: w ← w − ${LR}·∂L/∂w, v ← v − ${LR}·∂L/∂v.<br>Now ${list(P.w, (w, i) => `w${sub(i + 1)} = ${fmt(w)}`)}; ${list(P.v, (v, i) => `v${sub(i + 1)} = ${fmt(v)}`)}.<br>` +
      `Loss went from <b>${fmt(before, 3)}</b> to <b class="red">${fmt(V.L, 3)}</b>. That's one step of training. Click again for another.`;
    render();
  };
  setK(1);
  PYHOOKS.bp = { inject: () => ({ w: P.w, v: P.v }) };
})();

// =============== Demo 9: playground ===============
(() => {
  const root = $('#pg'), cv = $('#pg-cv'), W = 360, H = 360, ctx = setup(cv, W, H);
  const lcv = $('#pg-loss'), LW = 360, LH = 80, lctx = setup(lcv, LW, LH);
  const LRS = [0.003, 0.01, 0.03, 0.1, 0.3, 1, 3, 10];
  const view = new NetView($('#pg-net'), { w: 420, h: 360, thumb: 34, res: 32, labels: false });
  let dataset = 'circle', act = 'tanh', layers = 1, neurons = 3, noise = 0.2, speed = 5, seed = 1;
  let data, net, epoch, hist, running = false, raf = null;
  const r = rng(42);
  const sizes = () => [2, ...Array(layers).fill(neurons), 1];
  const reset = () => {
    seed++; net = new Net(sizes(), act, seed); epoch = 0; hist = [];
    view.layout(net.sizes); $('#pg-params').textContent = net.nParams();
    record(); render();
  };
  const newData = () => { data = makeData(dataset, 200, noise, 5); };
  const record = () => { const e = net.evaluate(data); hist.push(e.loss); return e; };
  const render = () => {
    drawHeat(ctx, W, H, (x, y) => net.predict(x, y), 90);
    drawAxes(ctx, W, H); drawPoints(ctx, W, H, data, 3.5);
    view.update(net); matUp();
    const e = net.evaluate(data);
    $('#pg-epoch').textContent = epoch; $('#pg-lossv').textContent = isFinite(e.loss) ? e.loss.toFixed(3) : '∞'; $('#pg-acc').textContent = pct(e.acc);
    lctx.fillStyle = '#fff'; lctx.fillRect(0, 0, LW, LH);
    const ymax = Math.max(0.8, ...hist.slice(0, 5).filter(isFinite));
    lctx.strokeStyle = 'rgba(34,39,42,0.1)'; lctx.beginPath(); lctx.moveTo(0, LH - 4); lctx.lineTo(LW, LH - 4); lctx.stroke();
    lctx.strokeStyle = RED; lctx.lineWidth = 1.8; lctx.beginPath();
    const n = hist.length;
    hist.forEach((v, i) => { const X = n > 1 ? i / (n - 1) * (LW - 4) + 2 : 2, Y = LH - 4 - clamp(v / ymax, 0, 1.05) * (LH - 12); i ? lctx.lineTo(X, Y) : lctx.moveTo(X, Y); });
    lctx.stroke();
    lctx.fillStyle = MUTED; lctx.font = '10.5px JetBrains Mono, monospace'; lctx.fillText('loss over epochs', 6, 12);
  };
  const matUp = matUpdater('pg', () => {
    const L = net.sizes.length - 1;
    const lab = (l, i) => l === 0 ? ['x₁', 'x₂'][i] : l === L ? 'out' : (L > 2 ? `h${sub(l)}.${i + 1}` : `h${sub(i + 1)}`);
    let h = '';
    for (let l = 1; l <= L; l++) {
      const rows = Array.from({ length: net.sizes[l] }, (_, i) => lab(l, i)), cols = Array.from({ length: net.sizes[l - 1] }, (_, i) => lab(l - 1, i));
      h += meq([`<span class="mlayer">layer ${l}</span>`, mt(`W${sub(l)}`, net.W[l], { rows, cols }), mt(`b${sub(l)}`, net.b[l], { rows })]);
    }
    return h;
  });
  const msgEl = document.createElement('div'); msgEl.className = 'readout small'; msgEl.hidden = true;
  $('#pg-acc').closest('.stats').after(msgEl);
  const say = html => { msgEl.hidden = !html; msgEl.innerHTML = html || ''; };
  const train = k => {
    const lr = LRS[+$('#pg-lr').value];
    for (let i = 0; i < k; i++) { trainEpoch(net, data, lr, r); epoch++; }
    record(); if (hist.length > 600) hist = hist.filter((_, i) => i % 2 === 0);
    if (!isFinite(hist[hist.length - 1])) {
      setRun(false);
      say('<b class="red">💥 Training blew up:</b> the weights grew to infinity because each step overshot. Lower the <b>learn rate</b>, then press <b>reset weights</b>.');
    }
  };
  // settings that only matter once training runs: say so, and point at the train button
  const changed = () => { if (!running) { nudge($('#pg-run')); say(epoch === 0 ? 'New network with random weights. Press <b>▶ train</b> to start learning.' : 'Setting changed. Press <b>▶ train</b> to continue with it.'); } };
  const loop = () => { train(speed); render(); if (running) raf = requestAnimationFrame(loop); };
  const setRun = on => {
    running = on; const b = $('#pg-run'); b.textContent = on ? '⏸ pause' : '▶ train'; b.classList.toggle('on', on);
    if (on) raf = requestAnimationFrame(loop); else cancelAnimationFrame(raf);
  };
  $('#pg-run').onclick = () => { say(''); setRun(!running); };
  $('#pg-step').onclick = () => { say(''); train(1); render(); };
  $('#pg-reset').onclick = () => { say(''); reset(); changed(); };
  radio($$('[data-d]', root), b => { dataset = b.dataset.d; newData(); reset(); changed(); });
  radio($$('[data-a]', root), b => { act = b.dataset.a; reset(); changed(); });
  radio($$('[data-l]', root), b => { layers = +b.dataset.l; reset(); changed(); });
  radio($$('[data-s]', root), b => { speed = +b.dataset.s; changed(); });
  countButtons($('#pg-k'), 1, 8, neurons, v => { neurons = v; reset(); changed(); }, 'chip');
  const lrOut = () => { $('#pg-lr').parentElement.querySelector('output').textContent = LRS[+$('#pg-lr').value]; };
  $('#pg-lr').addEventListener('input', lrOut); lrOut();
  $('#pg-lr').addEventListener('change', changed);
  const nz = $('#pg-noise');
  const nzOut = () => { nz.parentElement.querySelector('output').textContent = pct(+nz.value); };
  nz.addEventListener('input', () => { noise = +nz.value; nzOut(); newData(); hist = []; record(); render(); }); nzOut();
  nz.addEventListener('change', changed);
  newData(); reset();
  PYHOOKS.pg = {
    inject: () => ({ X: data.map(p => [p.x, p.y]), y: data.map(p => p.l), act, layers, neurons, demo_lr: LRS[+$('#pg-lr').value] }),
    apply: ex => {
      setRun(false); say('');
      net = new Net(ex.sizes, act, seed).load(ex); epoch = 0; hist = [];
      view.layout(net.sizes); $('#pg-params').textContent = net.nParams(); record(); render();
      $('#pg-epoch').textContent = 'from 🐍';
      return 'network replaced with the Python-trained one ↑';
    },
  };
})();

// typeset the static math drawers
(() => {
  const go = () => window.renderMathInElement && window.renderMathInElement(document.body, {
    delimiters: [{ left: '$$', right: '$$', display: true }, { left: '\\(', right: '\\)', display: false }],
    ignoredTags: ['script', 'noscript', 'style', 'textarea', 'pre', 'code'], throwOnError: false,
  });
  go();
  fitMathSoon();
})();
