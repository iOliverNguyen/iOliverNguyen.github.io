// Shared helpers for the folds article: DOM, numbers, matrix tables, drawers, KaTeX, 2-D plane canvases.
const PYHOOKS = {}; // read by ../neural.network/py.js: PYHOOKS[name] = {inject() -> vars, apply(export)}
const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => [...r.querySelectorAll(s)];
const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
const REDUCED = matchMedia('(prefers-reduced-motion: reduce)').matches;
function fmt(v, d = 2) { const s = Math.abs(v).toFixed(d); return (v < 0 && +s !== 0 ? '−' : '') + s; }

// ---------- matrix tables (same look as part 1) ----------
function mt(name, m, { rows, cols, d = 2, of, note } = {}) {
  const M = m.length && !Array.isArray(m[0]) ? m.map(v => [v]) : m;
  const flat = M.flat().filter(isFinite), mx = Math.max(1e-9, ...flat.map(Math.abs));
  const R = of || M.length, C = M[0] ? M[0].length : 0;
  const cell = v => {
    const t = clamp(v / mx, -1, 1), a = (Math.abs(t) * 0.42).toFixed(3);
    return `<td style="background:${t >= 0 ? `rgba(204,42,65,${a})` : `rgba(86,124,119,${a})`}" title="${v}">${isFinite(v) ? fmt(v, d) : '∞'}</td>`;
  };
  let h = `<div class="mt"><div class="mt-h">${name}<span class="mt-s">${R} × ${C}${of && of > M.length ? `, first ${M.length} shown` : ''}</span></div><table class="mt-t">`;
  if (cols) h += `<tr>${rows ? '<th></th>' : ''}${cols.map(c => `<th>${c}</th>`).join('')}</tr>`;
  M.forEach((r, i) => { h += `<tr>${rows ? `<th>${rows[i]}</th>` : ''}${r.map(cell).join('')}</tr>`; });
  if (of && of > M.length) h += `<tr class="gaprow">${rows ? '<th>⋮</th>' : ''}${M[0].map(() => '<td>⋮</td>').join('')}</tr>`;
  return h + `</table>${note ? `<div class="mt-n">${note}</div>` : ''}</div>`;
}
const meq = parts => `<div class="meq">${parts.map(p => p.startsWith('<') ? p : `<span class="mop">${p}</span>`).join('')}</div>`;
const mscalar = (name, v, d = 2) => `<div class="mt"><div class="mt-h">${name}</div><span class="mscalar">${fmt(v, d)}</span></div>`;

// drawers repaint only while open; the ▦ ones at most every 120 ms
function matUpdater(name, fn) {
  const d = $(`details[data-mat="${name}"]`);
  if (!d) return () => {};
  const box = $('.mats', d);
  let last = 0, timer = null;
  const paint = () => { last = performance.now(); timer = null; box.innerHTML = fn(); };
  d.addEventListener('toggle', () => { if (d.open) paint(); });
  return () => {
    if (!d.open) return;
    const wait = 120 - (performance.now() - last);
    if (wait <= 0) paint(); else if (!timer) timer = setTimeout(paint, wait);
  };
}
function mathUpdater(name, fn) {
  const d = $(`details[data-math="${name}"]`);
  if (!d) return () => {};
  d.addEventListener('toggle', () => { if (d.open) fn(); });
  return () => { if (d.open) fn(); };
}
function tex(el, s) {
  if (!el || !window.katex) return;
  try { katex.render(s, el, { displayMode: true, throwOnError: false }); } catch (e) { el.textContent = s; }
}
function renderStaticMath() {
  if (!window.renderMathInElement) return setTimeout(renderStaticMath, 100);
  renderMathInElement(document.body, {
    delimiters: [{ left: '$$', right: '$$', display: true }, { left: '\\(', right: '\\)', display: false }],
    ignoredClasses: ['texlive', 'code'],
  });
}
window.addEventListener('DOMContentLoaded', renderStaticMath);

// ---------- 2-D plane canvas: world [-ext, ext]² mapped to a square canvas ----------
function plane(cv, ext) {
  const P = { cv, ext, cx: 0, cy: 0, ctx: cv.getContext('2d'), dpr: 1, S: 0 };
  P.fit = () => {
    const dpr = Math.min(2, window.devicePixelRatio || 1), w = cv.clientWidth;
    if (!w) return false;
    const px = Math.round(w * dpr);
    if (cv.width !== px || cv.height !== px) { cv.width = cv.height = px; }
    P.dpr = dpr; P.S = px; return true;
  };
  P.X = x => (x - P.cx + P.ext) / (2 * P.ext) * P.S;
  P.Y = y => (P.ext - y + P.cy) / (2 * P.ext) * P.S;
  P.toWorld = e => {
    const r = cv.getBoundingClientRect();
    return [P.cx + ((e.clientX - r.left) / r.width) * 2 * P.ext - P.ext, P.cy + P.ext - ((e.clientY - r.top) / r.height) * 2 * P.ext];
  };
  P.clear = (bg = '#fbfaf8') => { P.ctx.fillStyle = bg; P.ctx.fillRect(0, 0, P.S, P.S); };
  P.line = (pts, style, w = 1, dash = []) => {
    const c = P.ctx; c.beginPath();
    pts.forEach(([x, y], i) => (i ? c.lineTo(P.X(x), P.Y(y)) : c.moveTo(P.X(x), P.Y(y))));
    c.strokeStyle = style; c.lineWidth = w * P.dpr; c.setLineDash(dash.map(d => d * P.dpr)); c.stroke(); c.setLineDash([]);
  };
  P.dot = (x, y, r, fill, stroke = '#22272a') => {
    const c = P.ctx; c.beginPath(); c.arc(P.X(x), P.Y(y), r * P.dpr, 0, 2 * Math.PI);
    c.fillStyle = fill; c.fill(); if (stroke) { c.lineWidth = 0.8 * P.dpr; c.strokeStyle = stroke; c.stroke(); }
  };
  P.arrow = (x0, y0, x1, y1, color, w = 2.2) => {
    const c = P.ctx, a = Math.atan2(P.Y(y1) - P.Y(y0), P.X(x1) - P.X(x0)), h = 9 * P.dpr;
    P.line([[x0, y0], [x1, y1]], color, w);
    c.beginPath(); c.moveTo(P.X(x1), P.Y(y1));
    c.lineTo(P.X(x1) - h * Math.cos(a - 0.4), P.Y(y1) - h * Math.sin(a - 0.4));
    c.lineTo(P.X(x1) - h * Math.cos(a + 0.4), P.Y(y1) - h * Math.sin(a + 0.4));
    c.closePath(); c.fillStyle = color; c.fill();
  };
  return P;
}
// pointer dragging of handles: handles() -> [{x, y, id}], onDrag(id, [x, y]); returns nothing
function draggable(P, handles, onDrag, onHover) {
  let drag = null;
  const near = w => {
    let best = null, bd = (16 / P.cv.clientWidth) * 2 * P.ext;
    for (const h of handles()) { const d = Math.hypot(h.x - w[0], h.y - w[1]); if (d < bd) { bd = d; best = h.id; } }
    return best;
  };
  P.cv.addEventListener('pointerdown', e => { const id = near(P.toWorld(e)); if (id == null) return; drag = id; P.cv.setPointerCapture(e.pointerId); e.preventDefault(); });
  P.cv.addEventListener('pointermove', e => {
    const w = P.toWorld(e);
    if (drag != null) onDrag(drag, w);
    else P.cv.style.cursor = near(w) != null ? 'grab' : (onHover ? onHover(w) || 'default' : 'default');
  });
  const up = () => { drag = null; };
  P.cv.addEventListener('pointerup', up); P.cv.addEventListener('pointercancel', up);
}
// the running example: two tangled earphone cables (red and teal spirals)
const EARPHONES = (() => {
  const r = rng(11), P = [];
  for (let i = 0; i < 160; i++) {
    const k = i % 2, t = (i >> 1) / 80, a = t * 2.2 * Math.PI + k * Math.PI, rad = 0.2 + t * 1.25;
    P.push([rad * Math.cos(a) + gauss(r) * 0.04, rad * Math.sin(a) + gauss(r) * 0.04, k]);
  }
  return P;
})();
