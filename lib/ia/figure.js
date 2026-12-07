// Shared figure helpers for the interactive pieces: DOM shortcuts, colours, number formatting, KaTeX fitting,
// matrix tables, drawer updaters, canvas setup. Classic script: these are globals, so pieces must not redeclare them.
// PYHOOKS is the global /lib/ia/py.js reads.
const clamp = (v, a, b) => Math.max(a, Math.min(b, v));

const PYHOOKS = {};

const NS = 'http://www.w3.org/2000/svg';
const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => [...r.querySelectorAll(s)];
const DPR = Math.min(2, window.devicePixelRatio || 1);
const RED = '#cc2a41', TEAL = '#567c77', FG = '#22272a', MUTED = '#6b6b6b';
const C0 = [86, 124, 119], C1 = [204, 42, 65], BG = [246, 244, 242];
const SUB = '₀₁₂₃₄₅₆₇₈₉';
const sub = n => String(n).split('').map(d => SUB[+d]).join('');

function fmt(v, d = 2) { const s = Math.abs(v).toFixed(d); return (v < 0 && +s !== 0 ? '−' : '') + s; }
function pct(v) { return (v * 100).toFixed(0) + '%'; }
function num(v, d = 2) { const s = Math.abs(v).toFixed(d); return (v < 0 && +s !== 0 ? '-' : '') + s; } // for TeX
const bmat = rows => `\\begin{bmatrix}${rows.map(r => r.map(v => (typeof v === 'number' ? num(v) : v)).join(' & ')).join(' \\\\ ')}\\end{bmatrix}`;
const col = vs => bmat(vs.map(v => [v]));

// Display equations wider than their column shrink to fit (down to 70%). If still too wide, an equation made of
// several formulas side by side (separated by \qquad) is re-rendered as a stack; anything else scrolls, with a fade cue.
function splitTex(tex) {
  // split at top-level \qquad (else \quad), outside braces and \begin..\end environments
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
    const out = parts.map(p => p.trim()).filter(Boolean);
    if (out.length > 1) return out;
  }
  return null;
}
function scaleOne(d) {
  d.style.fontSize = '';
  const w = d.clientWidth;
  if (!w) return false; // inside a closed drawer: fitted when it opens
  // some KaTeX spacing doesn't scale with font size, so refine a few times
  let size = 1;
  for (let i = 0; i < 4 && d.scrollWidth > w + 1 && size > 0.7; i++) {
    size = Math.max(0.7, size * (w - 4) / d.scrollWidth);
    d.style.fontSize = size.toFixed(3) + 'em';
  }
  const wide = d.scrollWidth > w + 1;
  d.classList.toggle('scrolls', wide); // still too wide: fade the right edge as a "more →" cue
  d.onscroll = () => d.classList.toggle('at-end', d.scrollLeft + d.clientWidth >= d.scrollWidth - 2);
  return wide;
}
function fitMath(root = document) {
  for (const d of root.querySelectorAll('.katex-display')) {
    if (d.closest('.ksplit-parts')) continue;
    const box = d.parentElement && d.parentElement.classList.contains('ksplit') ? d.parentElement : null;
    if (box) box.classList.remove('split'); // measure the one-line version again (the window may be wider now)
    if (!scaleOne(d)) continue;
    const ann = d.querySelector('annotation');
    const parts = ann && window.katex && splitTex(ann.textContent);
    if (!parts) continue;
    let b = box;
    if (!b) {
      b = document.createElement('div'); b.className = 'ksplit'; d.replaceWith(b); b.appendChild(d);
      const st = document.createElement('div'); st.className = 'ksplit-parts';
      b.appendChild(st); b.classList.add('split');
      const fits = t => { const e = document.createElement('div'); window.katex.render(t, e, { displayMode: true, throwOnError: false }); st.appendChild(e); const k = e.querySelector('.katex-display'); const ok = k.scrollWidth <= k.clientWidth + 1; e.remove(); return ok; };
      const lines = [];
      let cur = parts[0];
      for (const p of parts.slice(1)) { const t = cur + ' \\qquad ' + p; if (fits(t)) cur = t; else { lines.push(cur); cur = p; } }
      lines.push(cur);
      for (const t of lines) { const e = document.createElement('div'); window.katex.render(t, e, { displayMode: true, throwOnError: false }); st.appendChild(e); }
    }
    b.classList.add('split');
    for (const pd of b.querySelectorAll('.ksplit-parts .katex-display')) scaleOne(pd);
  }
}

// KaTeX fonts load lazily (on first use), which changes widths: refit once they've arrived
function fitMathSoon(root = document) {
  fitMath(root);
  if (document.fonts && document.fonts.ready) document.fonts.ready.then(() => fitMath(root));
  setTimeout(() => fitMath(root), 500);
}
let fitTimer = null;
window.addEventListener('resize', () => { clearTimeout(fitTimer); fitTimer = setTimeout(() => fitMath(), 150); });
document.addEventListener('toggle', e => { if (e.target.open) fitMath(e.target); }, true);
if (document.fonts && document.fonts.ready) document.fonts.ready.then(() => fitMath());

function tex(el, s) {
  if (!el) return;
  if (window.katex) { window.katex.render(s, el, { displayMode: true, throwOnError: false }); fitMathSoon(el); }
  else el.textContent = s;
}
// returns a function that runs fn only while the math drawer is open (and runs it when opened)
function mathUpdater(name, fn) {
  const d = $(`details[data-math="${name}"]`);
  if (!d) return () => {};
  d.addEventListener('toggle', () => { if (d.open) fn(); });
  return () => { if (d.open) fn(); };
}

// ---------- matrix tables: the actual numbers, as labelled matrices ----------
// m: 2-D array (or 1-D, shown as a column); opts: rows/cols labels, d digits, of: total row count when trimmed
function mt(name, m, { rows, cols, d = 2, of, note } = {}) {
  const M = m.length && !Array.isArray(m[0]) ? m.map(v => [v]) : m;
  const flat = M.flat().filter(isFinite), mx = Math.max(1e-9, ...flat.map(Math.abs));
  const R = of || M.length, C = M[0] ? M[0].length : 0;
  const cell = v => {
    const t = clamp(v / mx, -1, 1), a = (Math.abs(t) * 0.42).toFixed(3);
    return `<td style="background:${t >= 0 ? `rgba(204,42,65,${a})` : `rgba(86,124,119,${a})`}" title="${v}">${isFinite(v) ? fmt(v, d) : v < 0 ? '−∞' : '∞'}</td>`;
  };
  let h = `<div class="mt"><div class="mt-h">${name}<span class="mt-s">${R} × ${C}${of && of > M.length ? `, first ${M.length} shown` : ''}</span></div><table class="mt-t">`;
  if (cols) h += `<tr>${rows ? '<th></th>' : ''}${cols.map(c => `<th>${c}</th>`).join('')}</tr>`;
  M.forEach((r, i) => { h += `<tr>${rows ? `<th>${rows[i]}</th>` : ''}${r.map(cell).join('')}</tr>`; });
  if (of && of > M.length) h += `<tr class="gaprow">${rows ? '<th>⋮</th>' : ''}${M[0].map(() => '<td>⋮</td>').join('')}</tr>`;
  return h + `</table>${note ? `<div class="mt-n">${note}</div>` : ''}</div>`;
}
// a row of tables and operators: meq([mt(...), '·', mt(...), '=', ...])
const meq = parts => `<div class="meq">${parts.map(p => p.startsWith('<') ? p : `<span class="mop">${p}</span>`).join('')}</div>`;
// like mathUpdater, for the "▦ Numbers" drawers: fn returns the html; throttled while training animates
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
function setup(cv, w, h) {
  cv.width = Math.round(w * DPR); cv.height = Math.round(h * DPR);
  const ctx = cv.getContext('2d'); ctx.setTransform(DPR, 0, 0, DPR, 0, 0);
  cv._w = w; cv._h = h; return ctx;
}
function evtPos(cv, e) {
  const r = cv.getBoundingClientRect(), t = e.touches ? e.touches[0] : e;
  return [(t.clientX - r.left) * cv._w / r.width, (t.clientY - r.top) * cv._h / r.height];
}
const esc = s => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
const reduceMotion = () => window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;

// ---------- numbers people read ----------
const nfmt = n => Math.round(n).toLocaleString('en-US');
function fmtCount(n) { // 107,000 -> 107K, 124.4M, 8.03B
  if (n == null) return '?';
  const a = Math.abs(n);
  if (a >= 1e12) return +(n / 1e12).toPrecision(3) + 'T';
  if (a >= 1e9) return +(n / 1e9).toPrecision(3) + 'B';
  if (a >= 1e6) return +(n / 1e6).toPrecision(3) + 'M';
  if (a >= 1e4) return +(n / 1e3).toPrecision(3) + 'K';
  return nfmt(n);
}
function fmtBytes(n) { // decimal units, as Hugging Face and most download pages show them
  if (n == null) return '?';
  if (n >= 1e12) return +(n / 1e12).toPrecision(3) + ' TB';
  if (n >= 1e9) return +(n / 1e9).toPrecision(3) + ' GB';
  if (n >= 1e6) return +(n / 1e6).toPrecision(3) + ' MB';
  if (n >= 1e3) return +(n / 1e3).toPrecision(3) + ' KB';
  return n + ' bytes';
}
const hex2 = b => b.toString(16).padStart(2, '0');
