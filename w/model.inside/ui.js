// model.inside figure helpers on top of /lib/ia/figure.js: treemap, role colours and hatching, heat colours.
// ---------- squarified treemap ----------
// items: [{w (weight > 0), ...}] -> each gets {x, y, w2, h2} inside rect; order is kept as far as the algorithm allows
function treemap(items, x, y, W, H) {
  const out = items.filter(it => it.w > 0).map(it => Object.assign({}, it));
  const total = out.reduce((s, it) => s + it.w, 0);
  if (!out.length || W <= 0 || H <= 0) return out;
  const scale = W * H / total;
  out.forEach(it => { it.a = it.w * scale; });
  let i = 0;
  while (i < out.length) {
    const short = Math.min(W, H);
    let row = [out[i]], sum = out[i].a, best = worst(row, sum, short), j = i + 1;
    while (j < out.length) {
      const s2 = sum + out[j].a, r2 = row.concat(out[j]), w2 = worst(r2, s2, short);
      if (w2 > best) break;
      row = r2; sum = s2; best = w2; j++;
    }
    const thick = sum / short;
    let off = 0;
    for (const it of row) {
      const len = it.a / thick;
      if (W >= H) Object.assign(it, { x, y: y + off, w2: thick, h2: len });
      else Object.assign(it, { x: x + off, y, w2: len, h2: thick });
      off += len;
    }
    if (W >= H) { x += thick; W -= thick; } else { y += thick; H -= thick; }
    i = j;
  }
  return out;
  function worst(row, sum, side) {
    let mx = 0, mn = Infinity;
    for (const it of row) { mx = Math.max(mx, it.a); mn = Math.min(mn, it.a); }
    const s2 = sum * sum, w2 = side * side;
    return Math.max(w2 * mx / s2, s2 / (w2 * mn));
  }
}

// Role look: no new hues. Shades of the ink colour plus hatching; red is reserved for "selected".
const ROLE = {
  embed: { label: 'embeddings', fill: 'rgba(34,39,42,0.62)', text: '#fff' },
  pos: { label: 'positions', fill: 'rgba(34,39,42,0.45)', text: '#fff' },
  attn: { label: 'attention', fill: 'rgba(34,39,42,0.30)', text: '#22272a' },
  mlp: { label: 'MLP', fill: 'rgba(34,39,42,0.14)', text: '#22272a' },
  router: { label: 'router', fill: 'rgba(34,39,42,0.40)', text: '#fff', hatch: true },
  norm: { label: 'norms', fill: 'rgba(34,39,42,0.05)', text: '#22272a' },
  head: { label: 'output head', fill: 'rgba(34,39,42,0.78)', text: '#fff', hatch: true },
  buffer: { label: 'buffer (not a weight)', fill: 'rgba(255,255,255,0.9)', text: '#6b6b6b', hatch: true },
  other: { label: 'other', fill: 'rgba(255,255,255,0.9)', text: '#6b6b6b' },
};
let hatchPat = null;
function hatch(ctx) {
  if (hatchPat) return hatchPat;
  const c = document.createElement('canvas'); c.width = c.height = 6;
  const g = c.getContext('2d'); g.strokeStyle = 'rgba(34,39,42,0.35)'; g.lineWidth = 1;
  g.beginPath(); g.moveTo(0, 6); g.lineTo(6, 0); g.stroke();
  return (hatchPat = ctx.createPattern(c, 'repeat'));
}
function roleLegend(roles) {
  return `<div class="legend">${roles.map(r => `<span><i class="sq${ROLE[r].hatch ? ' hatch' : ''}" style="background-color:${ROLE[r].fill}"></i>${ROLE[r].label}</span>`).join('')}</div>`;
}

// red/teal heat colour for a value relative to the tensor's max |v|
function heatRGB(v, mx) {
  const t = clamp(v / mx, -1, 1), a = Math.abs(t), c = t >= 0 ? C1 : C0;
  return [Math.round(BG[0] + (c[0] - BG[0]) * a), Math.round(BG[1] + (c[1] - BG[1]) * a), Math.round(BG[2] + (c[2] - BG[2]) * a)];
}
