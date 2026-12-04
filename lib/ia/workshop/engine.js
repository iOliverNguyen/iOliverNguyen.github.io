// Workshop engine: Pyodide runner, code editor (highlight overlay + line numbers), visualization renderers.
// Depends on challenges.js (PRELUDE, DRIVER).
const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => [...r.querySelectorAll(s)];
const DPR = Math.min(2, window.devicePixelRatio || 1);
const COLORS = { red: '#cc2a41', teal: '#567c77', gray: '#8a8f93', blue: '#3355a0', orange: '#b0591a', fg: '#22272a' };
const esc = s => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');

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

// ------------------------------------------------------------------ storage (per-viewer convenience only)
const Store = {
  key: (ch, k) => `nnws:${ch}:${k}`,
  get(ch, k) { try { return JSON.parse(localStorage.getItem(this.key(ch, k))) || {}; } catch (e) { return {}; } },
  set(ch, k, v) { try { localStorage.setItem(this.key(ch, k), JSON.stringify({ ...this.get(ch, k), ...v })); } catch (e) { /* private mode */ } },
  clear(ch, n) { try { for (let k = 0; k < n; k++) localStorage.removeItem(this.key(ch, k)); } catch (e) { /* ignore */ } },
};

// ------------------------------------------------------------------ Pyodide
const Py = (() => {
  const URL = 'https://cdn.jsdelivr.net/pyodide/v0.26.4/full/';
  let ready = null;
  const S = { phase: 'idle', python: '', numpy: '', ms: 0, error: '' };
  const listeners = new Set();
  const set = (phase, extra = {}) => { Object.assign(S, { phase }, extra); listeners.forEach(f => f(S)); };
  const loadScript = src => new Promise((res, rej) => {
    const s = document.createElement('script'); s.src = src; s.onload = res; s.onerror = () => rej(new Error('could not load ' + src)); document.head.appendChild(s);
  });
  function boot() {
    if (!ready) {
      ready = (async () => {
        const t0 = performance.now();
        set('downloading');
        await loadScript(URL + 'pyodide.js');
        const py = await window.loadPyodide({ indexURL: URL });
        set('numpy');
        await py.loadPackage('numpy');
        const [python, numpy] = py.runPython('import sys, numpy; (sys.version.split()[0], numpy.__version__)').toJs();
        set('ready', { python, numpy, ms: performance.now() - t0 });
        return py;
      })();
      ready.catch(e => { ready = null; set('error', { error: e.message || String(e) }); });
    }
    return ready;
  }
  // run one step: prior step sources, the user's code, the step's tests and viz; returns the parsed result
  async function run({ prior, user, tests, viz, kase, probe, onOut }) {
    const py = await boot();
    const ns = py.globals.get('dict')();
    try {
      py.setStdout({ batched: s => onOut(s + '\n') });
      py.setStderr({ batched: s => { if (!/Warning/.test(s)) onOut(s + '\n', 'err'); } });
      ns.set('_PRIOR', py.toPy(prior)); ns.set('_USER', user); ns.set('_TESTS', tests); ns.set('_VIZ', viz); ns.set('CASE', kase);
      ns.set('_PROBE', probe ? probe.code : ''); ns.set('_PROBE_FN', probe ? probe.fn : '');
      await py.runPythonAsync(PRELUDE, { globals: ns });
      await py.runPythonAsync(PROBE_PY, { globals: ns });
      await py.runPythonAsync(DRIVER, { globals: ns });
      const out = ns.get('_OUT');
      return JSON.parse(out.replace(/\bNaN\b|-?\bInfinity\b/g, 'null'));
    } finally {
      ns.destroy();
    }
  }
  // run a reference example: earlier steps' code silently, then the snippet with its output streamed
  const SNIPPET = [
    'import io, contextlib, sys',
    'with contextlib.redirect_stdout(io.StringIO()):',
    '    for _i, _src in _PRIOR:',
    '        try:',
    '            exec(compile(_src, "<step %d>" % _i, "exec"), globals())',
    '        except Exception:',
    '            pass',
    'try:',
    '    exec(compile(_USER, "<example>", "exec"), globals())',
    'except Exception as _e:',
    '    print("%s: %s" % (type(_e).__name__, _e), file=sys.stderr)',
  ].join('\n');
  async function snippet({ prior, code, onOut }) {
    const py = await boot();
    const ns = py.globals.get('dict')();
    try {
      py.setStdout({ batched: s => onOut(s + '\n') });
      py.setStderr({ batched: s => { if (!/Warning/.test(s)) onOut(s + '\n', 'err'); } });
      ns.set('_PRIOR', py.toPy(prior)); ns.set('_USER', code);
      await py.runPythonAsync(PRELUDE, { globals: ns });
      await py.runPythonAsync(PROBE_PY, { globals: ns });
      await py.loadPackagesFromImports(code);
      await py.runPythonAsync(SNIPPET, { globals: ns });
      await py.runPythonAsync('_VJ = _shown_json()', { globals: ns });
      return JSON.parse(ns.get('_VJ').replace(/\bNaN\b|-?\bInfinity\b/g, 'null'));
    } finally {
      ns.destroy();
    }
  }
  return { boot, run, snippet, state: S, on: f => { listeners.add(f); f(S); return () => listeners.delete(f); } };
})();

// ------------------------------------------------------------------ Python highlighter
const KW = new Set('False None True and as assert async await break class continue def del elif else except finally for from global if import in is lambda nonlocal not or pass raise return try while with yield'.split(' '));
const BI = new Set('print range len zip enumerate abs float int round list dict sum min max reversed sorted map str bool isinstance set tuple'.split(' '));
const TOK = /(#[^\n]*)|((?:[rRbBfF]{1,2})?(?:"""[\s\S]*?(?:"""|$)|'''[\s\S]*?(?:'''|$)|"(?:\\.|[^"\\\n])*"?|'(?:\\.|[^'\\\n])*'?))|((?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)|([A-Za-z_]\w*)|(\s+)|([\s\S])/g;
function highlight(src) {
  let out = '', m, prev = '';
  TOK.lastIndex = 0;
  while ((m = TOK.exec(src))) {
    const [t, com, str, numb, id, ws] = m;
    let cls = '';
    if (com) cls = /TODO/.test(com) ? 't-todo' : 't-c';
    else if (str) cls = 't-s';
    else if (numb) cls = 't-n';
    else if (id) {
      if (KW.has(id)) cls = 't-k';
      else if (prev === 'def' || src[TOK.lastIndex] === '(') cls = BI.has(id) ? 't-b' : 't-f';
      else if (BI.has(id)) cls = 't-b';
    } else if (!ws) cls = t === '.' && (src[m.index + 1] === '.' || src[m.index - 1] === '.') ? 't-todo' : 't-o';
    out += cls ? `<span class="${cls}">${esc(t)}</span>` : esc(t);
    if (!ws) prev = t;
  }
  return out;
}

// ------------------------------------------------------------------ editor
function createEditor(host, code, { onRun, onChange } = {}) {
  host.classList.add('ed');
  host.innerHTML = '<div class="ed-gutter" aria-hidden="true"></div><div class="ed-stack"><pre class="ed-hl" aria-hidden="true"><code></code></pre><textarea class="ed-ta" spellcheck="false" autocapitalize="off" autocomplete="off" aria-label="Your Python code"></textarea></div>';
  const gut = $('.ed-gutter', host), hl = $('.ed-hl code', host), pre = $('.ed-hl', host), ta = $('.ed-ta', host);
  let marked = 0;
  const paint = () => {
    hl.innerHTML = highlight(ta.value) + (ta.value.endsWith('\n') ? ' ' : '');
    const n = ta.value.split('\n').length;
    gut.innerHTML = Array.from({ length: n }, (_, i) => `<div${i + 1 === marked ? ' class="bad"' : ''}>${i + 1}</div>`).join('');
  };
  const fit = () => { ta.style.height = 'auto'; ta.style.height = (ta.scrollHeight + 2) + 'px'; };
  ta.value = code; paint(); requestAnimationFrame(fit);
  ta.addEventListener('input', () => { marked = 0; paint(); fit(); onChange && onChange(ta.value); });
  ta.addEventListener('scroll', () => { pre.scrollLeft = ta.scrollLeft; });
  ta.addEventListener('keydown', e => {
    if (e.key === 'Enter' && (e.metaKey || e.ctrlKey)) { e.preventDefault(); onRun && onRun(); return; }
    // insert text keeping the browser's undo history (execCommand), with a plain fallback
    const insert = text => {
      if (document.execCommand && document.execCommand('insertText', false, text)) return;
      const s = ta.selectionStart;
      ta.value = ta.value.slice(0, s) + text + ta.value.slice(ta.selectionEnd); ta.selectionStart = ta.selectionEnd = s + text.length;
      ta.dispatchEvent(new Event('input'));
    };
    if (e.key === 'Tab' && !e.shiftKey) { e.preventDefault(); insert('    '); }
    else if (e.key === 'Enter' && !e.isComposing) {
      // keep the current indentation, plus one level after a colon
      const line = ta.value.slice(0, ta.selectionStart).split('\n').pop();
      let ind = line.match(/^\s*/)[0];
      if (/:\s*(#.*)?$/.test(line)) ind += '    ';
      e.preventDefault(); insert('\n' + ind);
    }
  });
  return {
    get: () => ta.value,
    set: v => { ta.value = v; marked = 0; paint(); fit(); onChange && onChange(v); },
    mark: n => { marked = n; paint(); },
    focus: () => ta.focus(),
  };
}

// ------------------------------------------------------------------ visualization
function canvas(w, h) {
  const cv = document.createElement('canvas');
  cv.width = Math.round(w * DPR); cv.height = Math.round(h * DPR); cv.style.aspectRatio = `${w} / ${h}`;
  const ctx = cv.getContext('2d'); ctx.setTransform(DPR, 0, 0, DPR, 0, 0);
  return [cv, ctx];
}
const C0 = [86, 124, 119], C1 = [204, 42, 65], BG = [246, 244, 242];
function probColor(p, strength = 0.62) {
  if (p === null || !isFinite(p)) p = 0.5;
  const t = Math.min(1, Math.abs(p - 0.5) * 2) * strength, c = p >= 0.5 ? C1 : C0;
  return [BG[0] + (c[0] - BG[0]) * t, BG[1] + (c[1] - BG[1]) * t, BG[2] + (c[2] - BG[2]) * t];
}
function niceTicks(lo, hi, n = 5) {
  const span = hi - lo || 1, step0 = span / n, mag = Math.pow(10, Math.floor(Math.log10(step0)));
  const step = [1, 2, 2.5, 5, 10].map(m => m * mag).find(s => span / s <= n) || step0;
  const out = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) out.push(+v.toFixed(10));
  return out;
}
const fmtTick = v => {
  const a = Math.abs(v);
  if (a !== 0 && (a < 1e-3 || a >= 1e5)) return v.toExponential(0).replace('e+', 'e');
  return String(+v.toFixed(3)).replace('-', '−');
};
function heatTo(ctx, grid, res, x, y, w, h, mapFn = p => p) {
  const off = document.createElement('canvas'); off.width = res; off.height = res;
  const o = off.getContext('2d'), img = o.createImageData(res, res);
  for (let i = 0; i < res * res; i++) {
    const c = probColor(mapFn(grid[i]), 0.7);
    img.data[4 * i] = c[0]; img.data[4 * i + 1] = c[1]; img.data[4 * i + 2] = c[2]; img.data[4 * i + 3] = 255;
  }
  o.putImageData(img, 0, 0);
  ctx.imageSmoothingEnabled = true; ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(off, x, y, w, h);
}
function legend(items) {
  const seen = new Set(), out = [];
  for (const it of items) {
    const name = /^neuron \d+$/.test(it.name) ? 'each neuron' : it.name, key = name + it.color;
    if (seen.has(key) || !name) continue; seen.add(key);
    out.push(`<span><i style="background:${COLORS[it.color] || it.color};${it.dash ? 'opacity:.6' : ''}"></i>${esc(name)}</span>`);
  }
  return out.length > 1 ? `<div class="vlegend">${out.join('')}</div>` : '';
}

const Viz = {
  lines(p) {
    const W = 560, H = 270, L = 48, Rr = 14, Tp = 14, B = 34, [cv, ctx] = canvas(W, H);
    const xsOf = s => s.xs || p.xs;
    const tf = p.logy ? v => (v > 0 ? Math.log10(v) : null) : v => v;
    let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
    for (const s of p.series) {
      const xs = xsOf(s);
      s.ys.forEach((y, i) => { const v = y === null ? null : tf(y); if (v === null || !isFinite(v)) return; y0 = Math.min(y0, v); y1 = Math.max(y1, v); x0 = Math.min(x0, xs[i]); x1 = Math.max(x1, xs[i]); });
    }
    for (const q of p.points || []) { x0 = Math.min(x0, q[0]); x1 = Math.max(x1, q[0]); }
    if (!isFinite(x0)) { x0 = 0; x1 = 1; }
    if (p.ylim) { [y0, y1] = p.logy ? p.ylim.map(Math.log10) : p.ylim; }
    else if (!isFinite(y0)) { y0 = 0; y1 = 1; }
    else { const pad = (y1 - y0) * 0.08 || 0.5; y0 -= pad; y1 += pad; }
    const tx = x => L + (x - x0) / (x1 - x0 || 1) * (W - L - Rr), ty = y => Tp + (1 - (y - y0) / (y1 - y0 || 1)) * (H - Tp - B);
    ctx.fillStyle = '#fff'; ctx.fillRect(0, 0, W, H);
    ctx.font = '10.5px JetBrains Mono, monospace'; ctx.fillStyle = '#6b6b6b'; ctx.strokeStyle = 'rgba(34,39,42,0.08)'; ctx.lineWidth = 1;
    const yt = p.logy ? niceTicks(Math.floor(y0), Math.ceil(y1), 5).filter(v => Number.isInteger(v)) : niceTicks(y0, y1);
    for (const v of yt) { if (v < y0 || v > y1) continue; ctx.beginPath(); ctx.moveTo(L, ty(v)); ctx.lineTo(W - Rr, ty(v)); ctx.stroke(); ctx.textAlign = 'right'; ctx.fillText(p.logy ? fmtTick(Math.pow(10, v)) : fmtTick(v), L - 6, ty(v) + 3.5); }
    for (const v of niceTicks(x0, x1, 6)) { ctx.beginPath(); ctx.moveTo(tx(v), Tp); ctx.lineTo(tx(v), H - B); ctx.stroke(); ctx.textAlign = 'center'; ctx.fillText(fmtTick(v), tx(v), H - B + 14); }
    ctx.strokeStyle = 'rgba(34,39,42,0.35)';
    if (y0 < 0 && y1 > 0 && !p.logy) { ctx.beginPath(); ctx.moveTo(L, ty(0)); ctx.lineTo(W - Rr, ty(0)); ctx.stroke(); }
    ctx.beginPath(); ctx.moveTo(L, Tp); ctx.lineTo(L, H - B); ctx.lineTo(W - Rr, H - B); ctx.stroke();
    ctx.textAlign = 'right'; ctx.fillText(p.xlabel || '', W - Rr, H - 4); ctx.textAlign = 'left'; ctx.fillText(p.ylabel || '', L + 4, Tp + 8);
    if (p.vline !== undefined) { ctx.save(); ctx.setLineDash([4, 4]); ctx.strokeStyle = COLORS.blue; ctx.beginPath(); ctx.moveTo(tx(p.vline), Tp); ctx.lineTo(tx(p.vline), H - B); ctx.stroke(); ctx.restore(); }
    ctx.save(); ctx.beginPath(); ctx.rect(L, Tp - 2, W - L - Rr, H - Tp - B + 4); ctx.clip();
    if (p.residuals && p.series.length >= 2) {
      ctx.strokeStyle = 'rgba(204,42,65,0.35)'; ctx.lineWidth = 1.2;
      const a = p.series[0].ys, b = p.series[1].ys, xs = xsOf(p.series[0]);
      for (let i = 0; i < xs.length; i += 2) { ctx.beginPath(); ctx.moveTo(tx(xs[i]), ty(a[i])); ctx.lineTo(tx(xs[i]), ty(b[i])); ctx.stroke(); }
    }
    // data points go under the curves; many points are drawn small and grey so the fit stays visible
    const many = (p.points || []).length > 40;
    for (const q of p.points || []) {
      ctx.beginPath(); ctx.arc(tx(q[0]), ty(q[1]), many ? 2.6 : 4, 0, 2 * Math.PI);
      ctx.fillStyle = COLORS[q[2]] || (many ? '#a7a29c' : COLORS.fg); ctx.fill();
      if (!many) { ctx.strokeStyle = '#fff'; ctx.lineWidth = 1.2; ctx.stroke(); }
    }
    for (const s of p.series) {
      const xs = xsOf(s);
      ctx.strokeStyle = COLORS[s.color] || s.color || COLORS.red; ctx.lineWidth = s.width || 2; ctx.setLineDash(s.dash ? [6, 5] : []);
      ctx.beginPath(); let pen = false;
      s.ys.forEach((y, i) => {
        const v = y === null ? null : tf(y);
        if (v === null || !isFinite(v)) { pen = false; return; }
        const X = tx(xs[i]), Y = ty(Math.max(y0 - (y1 - y0), Math.min(y1 + (y1 - y0), v)));
        pen ? ctx.lineTo(X, Y) : ctx.moveTo(X, Y); pen = true;
      });
      ctx.stroke();
    }
    ctx.setLineDash([]);
    ctx.restore();
    return [cv, legend(p.series)];
  },
  boundary(p) {
    const S = 300, [cv, ctx] = canvas(S, S), res = p.res;
    heatTo(ctx, p.grid, res, 0, 0, S, S);
    ctx.strokeStyle = 'rgba(34,39,42,0.15)'; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(S / 2, 0); ctx.lineTo(S / 2, S); ctx.moveTo(0, S / 2); ctx.lineTo(S, S / 2); ctx.stroke();
    const tp = (x, y) => [(x + 1) / 2 * S, (1 - y) / 2 * S];
    if (p.line) {
      const [a, b, c] = p.line;
      ctx.save(); ctx.setLineDash([6, 5]); ctx.strokeStyle = COLORS.fg; ctx.lineWidth = 1.5; ctx.beginPath();
      if (Math.abs(b) > 1e-9) { ctx.moveTo(...tp(-1, -(a * -1 + c) / b)); ctx.lineTo(...tp(1, -(a + c) / b)); }
      else if (Math.abs(a) > 1e-9) { ctx.moveTo(...tp(-c / a, -1)); ctx.lineTo(...tp(-c / a, 1)); }
      ctx.stroke(); ctx.restore();
    }
    for (const [x, y, l] of p.points || []) {
      const [X, Y] = tp(x, y); ctx.beginPath(); ctx.arc(X, Y, 3.6, 0, 2 * Math.PI);
      ctx.fillStyle = l ? COLORS.red : COLORS.teal; ctx.fill(); ctx.strokeStyle = '#fff'; ctx.lineWidth = 1.2; ctx.stroke();
    }
    if (p.arrow) {
      const [dx, dy] = p.arrow, n = Math.hypot(dx, dy);
      if (n > 1e-9) {
        const [ax, ay] = tp(0, 0), [bx, by] = tp(dx / n * 0.45, dy / n * 0.45), ang = Math.atan2(by - ay, bx - ax);
        ctx.strokeStyle = COLORS.fg; ctx.fillStyle = COLORS.fg; ctx.lineWidth = 2.5; ctx.beginPath(); ctx.moveTo(ax, ay); ctx.lineTo(bx, by); ctx.stroke();
        ctx.beginPath(); ctx.moveTo(bx, by); ctx.lineTo(bx - 11 * Math.cos(ang - 0.4), by - 11 * Math.sin(ang - 0.4)); ctx.lineTo(bx - 11 * Math.cos(ang + 0.4), by - 11 * Math.sin(ang + 0.4)); ctx.fill();
      }
    }
    const wrap = document.createElement('div'); wrap.className = 'vboundary'; wrap.appendChild(cv);
    if (p.hidden && p.hidden.length) {
      const row = document.createElement('div'); row.className = 'vhidden';
      row.innerHTML = '<div class="small">hidden neurons (red = active)</div>';
      for (const h of p.hidden) {
        const [c2, x2] = canvas(76, 76); heatTo(x2, h.grid, res, 0, 0, 76, 76, a => 0.5 + a / 2);
        const f = document.createElement('figure'); f.appendChild(c2); f.insertAdjacentHTML('beforeend', `<figcaption>${esc(h.title)}</figcaption>`); row.appendChild(f);
      }
      wrap.appendChild(row);
    }
    return [wrap, ''];
  },
  bars(p) {
    const W = 560, H = 250, L = 48, Rr = 12, Tp = 12, B = 40, [cv, ctx] = canvas(W, H);
    const tf = p.logy ? v => Math.log10(Math.max(v, 1e-12)) : v => v;
    const all = p.series.flatMap(s => s.values.map(tf)).filter(isFinite);
    let y0 = p.logy ? Math.floor(Math.min(...all)) : 0, y1 = p.logy ? Math.ceil(Math.max(...all)) : Math.max(...all) * 1.12 || 1;
    const ty = v => Tp + (1 - (v - y0) / (y1 - y0 || 1)) * (H - Tp - B);
    ctx.fillStyle = '#fff'; ctx.fillRect(0, 0, W, H);
    ctx.font = '10.5px JetBrains Mono, monospace'; ctx.fillStyle = '#6b6b6b'; ctx.strokeStyle = 'rgba(34,39,42,0.08)';
    const ticks = p.logy ? niceTicks(y0, y1, 6).filter(Number.isInteger) : niceTicks(y0, y1);
    for (const v of ticks) { ctx.beginPath(); ctx.moveTo(L, ty(v)); ctx.lineTo(W - Rr, ty(v)); ctx.stroke(); ctx.textAlign = 'right'; ctx.fillText(p.logy ? fmtTick(Math.pow(10, v)) : fmtTick(v), L - 6, ty(v) + 3.5); }
    const n = p.labels.length, gw = (W - L - Rr) / n, bw = Math.min(26, gw * 0.8 / p.series.length);
    p.labels.forEach((lab, i) => {
      const cx = L + gw * (i + 0.5);
      p.series.forEach((s, j) => {
        const v = tf(s.values[i]); if (!isFinite(v)) return;
        const x = cx + (j - p.series.length / 2) * bw;
        ctx.fillStyle = COLORS[s.color] || s.color; ctx.fillRect(x, ty(v), bw - 2, ty(y0) - ty(v));
      });
      ctx.fillStyle = '#6b6b6b'; ctx.textAlign = 'center'; ctx.fillText(lab, cx, H - B + 14);
    });
    ctx.textAlign = 'right'; ctx.fillText(p.xlabel || '', W - Rr, H - 6);
    return [cv, legend(p.series.map(s => ({ name: s.name, color: s.color })))];
  },
  // a square view of the plane: an image (layers / kept side / pieces), zero-contours, lines, arrows, a goal polygon, points
  plane(p) {
    const S = 300, [cv, ctx] = canvas(S, S), e = p.ext || 1.1, [cx, cy] = p.center || [0, 0];
    const X = x => (x - cx + e) / (2 * e) * S, Y = y => (e - (y - cy)) / (2 * e) * S;
    ctx.fillStyle = '#fbfaf8'; ctx.fillRect(0, 0, S, S);
    const col = c => COLORS[c] || c || COLORS.fg;
    if (p.image) {
      const { values: v, res, kind, ext: [x0, x1, y0, y1] } = p.image, img = ctx.createImageData(res, res);
      for (let i = 0; i < res * res; i++) {
        let c = [251, 250, 248];
        if (kind === 'sign') c = v[i] > 0 ? [233, 170, 177] : [250, 248, 244];
        else if (kind === 'layers') {
          if (v[i] > 0.3) { const t = Math.min(1, Math.log2(Math.max(1, v[i])) / 5); c = [232 - 95 * t, 226 - 100 * t, 218 - 100 * t]; }
          else c = [251, 250, 248];
        } else if (kind === 'regions') {
          const h = Math.imul(v[i] + 1, 2654435761) >>> 0, t = 0.08 + ((h >>> 8) % 100) / 100 * 0.3, k = h & 1 ? C1 : C0;
          c = [251 + (k[0] - 251) * t, 250 + (k[1] - 250) * t, 248 + (k[2] - 248) * t];
        }
        img.data[4 * i] = c[0]; img.data[4 * i + 1] = c[1]; img.data[4 * i + 2] = c[2]; img.data[4 * i + 3] = 255;
      }
      const off = document.createElement('canvas'); off.width = off.height = res; off.getContext('2d').putImageData(img, 0, 0);
      ctx.imageSmoothingEnabled = kind !== 'regions'; ctx.imageSmoothingQuality = 'high';
      ctx.drawImage(off, X(x0), Y(y1), X(x1) - X(x0), Y(y0) - Y(y1));
      ctx.imageSmoothingEnabled = true;
    }
    const stroke = (pts, s) => {
      ctx.save(); ctx.globalAlpha = s.alpha == null ? 1 : s.alpha; ctx.strokeStyle = col(s.color); ctx.lineWidth = s.width || 1.2;
      ctx.setLineDash(s.dash ? [6, 5] : []); ctx.lineCap = 'round'; ctx.beginPath();
      pts.forEach(([x, y], i) => (i ? ctx.lineTo(X(x), Y(y)) : ctx.moveTo(X(x), Y(y)))); ctx.stroke(); ctx.restore();
    };
    // zero-contours of a field sampled on a res x res grid (rows top -> bottom), traced with marching squares
    for (const c of p.contours || []) {
      const { values: v, res: n, ext: [x0, x1, y0, y1] } = c, hx = (x1 - x0) / (n - 1), hy = (y1 - y0) / (n - 1);
      const P = (i, j) => [X(x0 + i * hx), Y(y1 - j * hy)];
      ctx.save(); ctx.globalAlpha = c.alpha == null ? 1 : c.alpha; ctx.strokeStyle = col(c.color); ctx.lineWidth = c.width || 1.2; ctx.lineCap = 'round'; ctx.beginPath();
      for (let j = 0; j < n - 1; j++) for (let i = 0; i < n - 1; i++) {
        const a = v[j * n + i], b = v[j * n + i + 1], d = v[(j + 1) * n + i], cc = v[(j + 1) * n + i + 1], q = [];
        if ((a > 0) !== (b > 0)) q.push(P(i + a / (a - b), j));
        if ((b > 0) !== (cc > 0)) q.push(P(i + 1, j + b / (b - cc)));
        if ((d > 0) !== (cc > 0)) q.push(P(i + d / (d - cc), j + 1));
        if ((a > 0) !== (d > 0)) q.push(P(i, j + a / (a - d)));
        for (let k = 0; k + 1 < q.length; k += 2) { ctx.moveTo(...q[k]); ctx.lineTo(...q[k + 1]); }
      }
      ctx.stroke(); ctx.restore();
    }
    for (const l of p.lines || []) stroke(l.pts, l);
    if (p.frame) stroke([[-1, -1], [1, -1], [1, 1], [-1, 1], [-1, -1]], { color: COLORS.fg, alpha: 0.5, width: 1 });
    if (p.poly) stroke([...p.poly, p.poly[0]], { color: COLORS.teal, width: 1.8, dash: true });
    for (const [[ax, ay], [bx, by]] of p.arrows || []) {
      stroke([[ax, ay], [bx, by]], { color: COLORS.fg, width: 2.4 });
      const ang = Math.atan2(Y(by) - Y(ay), X(bx) - X(ax));
      ctx.fillStyle = COLORS.fg; ctx.beginPath(); ctx.moveTo(X(bx), Y(by));
      ctx.lineTo(X(bx) - 10 * Math.cos(ang - 0.4), Y(by) - 10 * Math.sin(ang - 0.4)); ctx.lineTo(X(bx) - 10 * Math.cos(ang + 0.4), Y(by) - 10 * Math.sin(ang + 0.4)); ctx.fill();
    }
    for (const [x, y, l] of p.points || []) {
      ctx.beginPath(); ctx.arc(X(x), Y(y), 3.2, 0, 2 * Math.PI);
      ctx.fillStyle = l ? COLORS.red : COLORS.teal; ctx.fill(); ctx.strokeStyle = '#fff'; ctx.lineWidth = 1; ctx.stroke();
    }
    return [cv, ''];
  },
  table(p) {
    const t = document.createElement('div'); t.className = 'vtable';
    t.innerHTML = `<table><tr>${p.columns.map(c => `<th>${esc(c)}</th>`).join('')}${p.ok ? '<th></th>' : ''}</tr>` +
      p.rows.map((r, i) => `<tr>${r.map(c => `<td>${esc(c)}</td>`).join('')}${p.ok ? `<td>${p.ok[i] ? '<b class="ok">✓</b>' : '<b class="no">✗</b>'}</td>` : ''}</tr>`).join('') + '</table>';
    return [t, ''];
  },
};
function renderViz(host, panels) {
  host.innerHTML = '';
  for (const p of panels || []) {
    const fig = document.createElement('figure'); fig.className = 'vpanel vpanel-' + p.type;
    fig.innerHTML = `<h4>${esc(p.title || '')}</h4>`;
    try {
      const [el, leg] = Viz[p.type](p);
      fig.appendChild(el);
      if (leg) fig.insertAdjacentHTML('beforeend', leg);
    } catch (e) { fig.insertAdjacentHTML('beforeend', `<div class="small">could not draw: ${esc(e.message)}</div>`); }
    if (p.caption) fig.insertAdjacentHTML('beforeend', `<figcaption>${esc(p.caption)}</figcaption>`);
    host.appendChild(fig);
  }
}

// ------------------------------------------------------------------ matrix tables: actual values
function fmtNum(v) {
  if (v === null || v === undefined) return 'nan';
  if (Number.isInteger(v) && Math.abs(v) < 1e6) return String(v);
  const a = Math.abs(v);
  if (a >= 1e4 || a < 1e-3) return v.toExponential(1).replace('e+', 'e');
  return String(+v.toPrecision(3));
}
function shade(v, m) {
  if (v === null || !m) return '';
  const t = Math.max(-1, Math.min(1, v / m)), a = (Math.abs(t) * 0.4).toFixed(3);
  return ` style="background:${t >= 0 ? `rgba(204,42,65,${a})` : `rgba(86,124,119,${a})`}"`;
}
// it: {name, shape, rows?, cols, data, absmax, rlabels?, clabels?} (rows/cols list the shown indices; gaps mean "…")
function matrixHTML(it) {
  const two = it.shape.length === 2, cols = it.cols, rows = two ? it.rows : [0];
  const gap = (arr, i) => i < arr.length - 1 && arr[i + 1] !== arr[i] + 1;
  const shape = two ? `${it.shape[0]} × ${it.shape[1]}` : `(${it.shape[0]},)`;
  const hasHead = !(it.clabels && it.clabels.every(c => !c));
  let h = `<div class="mt"><div class="mt-h"><code>${esc(it.name)}</code><span class="mt-s">${shape}</span></div><div class="mt-scroll"><table class="mt-t">`;
  if (hasHead) h += `<tr>${two ? '<th></th>' : ''}${cols.map((c, j) => `<th>${esc(it.clabels ? it.clabels[j] : c)}</th>${gap(cols, j) ? '<th></th>' : ''}`).join('')}</tr>`;
  it.data.forEach((r, i) => {
    const ix = j => two ? `[${rows[i]}, ${cols[j]}]` : `[${cols[j]}]`;
    h += `<tr>${two ? `<th>${esc(it.rlabels ? it.rlabels[i] : rows[i])}</th>` : ''}${r.map((v, j) => `<td${shade(v, it.absmax)} title="${esc(it.name)}${ix(j)} = ${v === null ? 'nan' : v}">${fmtNum(v)}</td>${gap(cols, j) ? '<td class="gap">…</td>' : ''}`).join('')}</tr>`;
    if (two && gap(rows, i)) h += `<tr class="gaprow"><th>⋮</th>${r.map((_, j) => `<td>⋮</td>${gap(cols, j) ? '<td></td>' : ''}`).join('')}</tr>`;
  });
  return h + '</table></div></div>';
}
const VGROUPS = { show: 'values', in: 'what went in', local: 'inside, at the moment it returned', ret: 'what came out' };
function renderValues(host, v, probe, open) {
  if (!v || (!v.items.length && !v.error)) { host.innerHTML = ''; return; }
  const fname = probe && probe.fn ? `<code>${esc(probe.fn)}()</code>` : 'your code';
  let h = `<details class="values"${open ? ' open' : ''}><summary>▦ ${probe ? `Inside ${fname}: the actual numbers` : 'Values from <code>show()</code>'}</summary>` +
    (probe ? `<div class="small vnote">${esc(probe.note)}. We ran:</div><pre class="hl vcode">${highlight(probe.code)}</pre>` : '');
  if (v.error) h += `<div class="errbox small"><b>It stopped with an error</b>; below are the values up to that point.<pre>${esc(v.error)}</pre></div>`;
  for (const g of ['show', 'in', 'local', 'ret']) {
    const its = v.items.filter(i => i.g === g);
    if (!its.length) continue;
    const parts = [], chips = { push: x => parts.push(x) }, mats = chips;
    for (const it of its) {
      if ('scalar' in it) chips.push(`<span class="vchip"><code>${esc(it.name)}</code> = <b>${fmtNum(it.scalar)}</b></span>`);
      else if ('text' in it) chips.push(`<span class="vchip"><code>${esc(it.name)}</code> = <b>"${esc(it.text)}"</b></span>`);
      else if (it.none) chips.push(`<span class="vchip warn"><code>${esc(it.name)}</code> = <b>None</b>${g === 'ret' ? ' (forgot to <code>return</code>?)' : ''}</span>`);
      else if (it.alias) chips.push(`<span class="vchip"><code>${esc(it.name)}</code> is <code>${esc(it.alias)}</code> (above)</span>`);
      else if (it.more) chips.push(`<span class="vchip">…and ${it.more} more in <code>${esc(it.name)}</code></span>`);
      else if (it.toobig) chips.push(`<span class="vchip"><code>${esc(it.name)}</code> shape ${esc(it.shape.join(' × '))}</span>`);
      else mats.push(matrixHTML(it));
    }
    h += `<div class="vgroup"><div class="vlabel">${VGROUPS[g]}</div><div class="mts">${parts.join('')}</div></div>`;
  }
  host.innerHTML = h + `<div class="vlegend">Shading: <span class="sw pos"></span> positive, <span class="sw neg"></span> negative, stronger = larger in that table. Long arrays show their first and last entries; hover a cell for full precision.</div></details>`;
}
