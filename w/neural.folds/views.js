// Flat companion views: the 2D decision map (with every neuron's z = 0 line), the network diagram,
// and the "which networks can do it?" grid of small trained runs.

const MAP_EXT = 2.0; // the map shows [-MAP_EXT, MAP_EXT]², same as the paper

// marching squares: segments where grid values v (R×R, row-major, y down) cross 0
function zeroSegments(v, R) {
  const seg = [];
  const P = (i, j) => [i, j];
  for (let j = 0; j < R - 1; j++) for (let i = 0; i < R - 1; i++) {
    const a = v[j * R + i], b = v[j * R + i + 1], c = v[(j + 1) * R + i + 1], d = v[(j + 1) * R + i];
    const pts = [];
    if ((a > 0) !== (b > 0)) pts.push(P(i + a / (a - b), j));
    if ((b > 0) !== (c > 0)) pts.push(P(i + 1, j + b / (b - c)));
    if ((d > 0) !== (c > 0)) pts.push(P(i + d / (d - c), j + 1));
    if ((a > 0) !== (d > 0)) pts.push(P(i, j + a / (a - d)));
    if (pts.length === 2) seg.push(pts);
    else if (pts.length === 4) seg.push([pts[0], pts[1]], [pts[2], pts[3]]);
  }
  return seg;
}

// draws the network's answer over the flat input plane.
// opts: {res, dot (radius px), creases (bool), lines (bool)}
function drawMap(cv, net, data, opts = {}) {
  const W = cv.clientWidth, H = cv.clientHeight;
  if (!W || !H) return;
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  if (cv.width !== Math.round(W * dpr)) { cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr); }
  const ctx = cv.getContext('2d'), R = opts.res || 90, E = MAP_EXT;
  const out = new Float32Array(R * R);
  const hid = opts.creases ? net.sizes.slice(1, -1).flatMap(n => Array.from({ length: n }, () => new Float32Array(R * R))) : [];
  for (let j = 0; j < R; j++) for (let i = 0; i < R; i++) {
    const x = -E + 2 * E * (i + 0.5) / R, y = E - 2 * E * (j + 0.5) / R, k = j * R + i;
    out[k] = net.forward(x, y);
    if (hid.length) { let h = 0; for (let l = 0; l < net.L - 1; l++) for (const z of net.z[l]) hid[h++][k] = z; }
  }
  // background: red where the network says 1, teal where it says 0, paler near 50/50
  const off = document.createElement('canvas'); off.width = off.height = R;
  const oc = off.getContext('2d'), img = oc.createImageData(R, R);
  for (let k = 0; k < R * R; k++) {
    const p = 1 / (1 + Math.exp(-out[k])), t = Math.min(1, Math.abs(p * 2 - 1) * 1.3) * 0.5;
    const c = p >= 0.5 ? [204, 42, 65] : [86, 124, 119], bg = [248, 247, 245];
    for (let q = 0; q < 3; q++) img.data[4 * k + q] = bg[q] + (c[q] - bg[q]) * t;
    img.data[4 * k + 3] = 255;
  }
  oc.putImageData(img, 0, 0);
  ctx.imageSmoothingEnabled = true;
  ctx.drawImage(off, 0, 0, cv.width, cv.height);
  const sx = cv.width / R, sy = cv.height / R;
  const stroke = (segs, style, width, dash) => {
    ctx.beginPath();
    for (const [[x0, y0], [x1, y1]] of segs) { ctx.moveTo((x0 + 0.5) * sx, (y0 + 0.5) * sy); ctx.lineTo((x1 + 0.5) * sx, (y1 + 0.5) * sy); }
    ctx.strokeStyle = style; ctx.lineWidth = width * dpr; ctx.setLineDash(dash.map(d => d * dpr)); ctx.stroke(); ctx.setLineDash([]);
  };
  // every hidden neuron's z = 0 line: where it switches (relu crease / tanh bend centre)
  for (const v of hid) stroke(zeroSegments(v, R), 'rgba(34,39,42,0.38)', 1, [3, 3]);
  // the decision boundary
  stroke(zeroSegments(out, R), '#22272a', opts.dot > 2 ? 2 : 1.4, []);
  // the data
  const r = (opts.dot || 3) * dpr, toPx = (x, y) => [(x + E) / (2 * E) * cv.width, (E - y) / (2 * E) * cv.height];
  for (const [x, y, l] of data) {
    const [px, py] = toPx(x, y);
    ctx.beginPath(); ctx.arc(px, py, r, 0, 2 * Math.PI);
    ctx.fillStyle = l ? '#cc2a41' : '#567c77'; ctx.fill();
    if (r > 2) { ctx.lineWidth = 0.8 * dpr; ctx.strokeStyle = '#22272a'; ctx.stroke(); }
  }
}

// the network as circles and weighted edges (red positive, teal negative, thicker = bigger)
function drawArch(svg, net) {
  const sizes = net.sizes, Wd = 300, Hd = 150, cols = sizes.length;
  const X = c => 24 + c * (Wd - 48) / (cols - 1), Y = (n, i) => Hd / 2 + (i - (n - 1) / 2) * 34;
  let h = '';
  for (let l = 0; l < net.L; l++) {
    const nin = sizes[l], nout = sizes[l + 1], m = Math.max(1e-6, ...Array.from(net.W[l], Math.abs));
    for (let o = 0; o < nout; o++) for (let i = 0; i < nin; i++) {
      const w = net.W[l][o * nin + i];
      h += `<line x1="${X(l)}" y1="${Y(nin, i)}" x2="${X(l + 1)}" y2="${Y(nout, o)}" stroke="${w >= 0 ? '#cc2a41' : '#567c77'}" stroke-opacity="${0.25 + 0.6 * Math.abs(w) / m}" stroke-width="${0.6 + 3 * Math.abs(w) / m}"/>`;
    }
  }
  sizes.forEach((n, c) => {
    for (let i = 0; i < n; i++) h += `<circle cx="${X(c)}" cy="${Y(n, i)}" r="9" fill="${c === 0 ? '#fff' : c === cols - 1 ? '#22272a' : '#f8f7f5'}" stroke="#22272a" stroke-width="1.5"/>`;
    const lab = c === 0 ? 'x₁ x₂' : c === cols - 1 ? 'out' : `${n} ${net.act}`;
    h += `<text x="${X(c)}" y="${Hd - 4}" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="10" fill="#6b6b6b">${lab}</text>`;
  });
  svg.innerHTML = h;
}

// train one small network the same way the main view does; returns the net and how it went
function fitRun(cfg, data, seed) {
  const net = new Net([2, ...Array(cfg.layers).fill(cfg.width), 1], cfg.act, seed);
  const res = fitQuick(net, data);
  return { net, ...res };
}

// "which networks can do it?": every combination, trained in the background one per tick
const CONFIGS = [];
for (const act of ['tanh', 'relu']) for (const width of [2, 3]) for (const layers of [1, 2, 3]) CONFIGS.push({ act, width, layers });
const cfgKey = c => `${c.act}-${c.width}-${c.layers}`;

function buildCompare(host, onPick) {
  host.innerHTML = `<div class="cmp-grid">${CONFIGS.map(c => `
    <button class="tile" data-k="${cfgKey(c)}" title="load this network above">
      <canvas></canvas>
      <span class="tl">${c.act} · ${Array(c.layers).fill(c.width).join('→')}</span>
      <span class="tv small">training…</span>
    </button>`).join('')}</div>`;
  host.addEventListener('click', e => {
    const b = e.target.closest('.tile'); if (!b) return;
    const [act, width, layers] = b.dataset.k.split('-');
    onPick({ act, width: +width, layers: +layers });
  });
  let job = 0;
  return {
    // retrain every tile for this dataset and seed (cancels a run in progress)
    run(data, seed) {
      const my = ++job;
      host.querySelectorAll('.tile').forEach(t => { t.classList.remove('ok', 'no'); t.querySelector('.tv').textContent = 'training…'; });
      let i = 0;
      const next = () => {
        if (my !== job || i >= CONFIGS.length) return;
        const c = CONFIGS[i++], t = host.querySelector(`[data-k="${cfgKey(c)}"]`), r = fitRun(c, data, seed);
        const ok = r.acc === 1;
        t.classList.add(ok ? 'ok' : 'no');
        t.querySelector('.tv').textContent = ok ? `✓ 100% in ${r.steps} steps` : `✗ ${(r.acc * 100).toFixed(0)}% after ${r.steps}`;
        drawMap(t.querySelector('canvas'), r.net, data, { res: 48, dot: 1.4 });
        setTimeout(next, 0);
      };
      setTimeout(next, 30);
    },
    mark(cfg) { host.querySelectorAll('.tile').forEach(t => t.classList.toggle('cur', t.dataset.k === cfgKey(cfg))); },
  };
}
