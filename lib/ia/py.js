// Runs the 🐍 Python drawers with Pyodide (CPython in WebAssembly), preloaded in the background after page load.
// Each drawer's variables come from PYHOOKS[name].inject(); a Python `export` dict goes to PYHOOKS[name].apply().
// Optional PYHOOKS[name].prelude (Python source) runs in the drawer's namespace before its code.
(() => {
  const PYODIDE = 'https://cdn.jsdelivr.net/pyodide/v0.26.4/full/';
  let ready = null;
  // shared loading state, shown in every drawer's status and its (i) panel
  const S = { phase: 'idle', error: '', python: '', numpy: '', ms: 0 };
  const PHASE_TEXT = {
    idle: '', waiting: 'Python loads on first run', downloading: 'downloading Python…',
    numpy: 'loading NumPy…', ready: 'Python ready', error: 'Python failed to load',
  };
  const listeners = [];
  const setPhase = (phase, extra = {}) => { Object.assign(S, { phase }, extra); listeners.forEach(f => f()); };

  function loadScript(src) {
    return new Promise((res, rej) => {
      const s = document.createElement('script'); s.src = src; s.onload = res; s.onerror = () => rej(new Error('could not load ' + src));
      document.head.appendChild(s);
    });
  }
  function boot() {
    if (!ready) {
      ready = (async () => {
        const t0 = performance.now();
        setPhase('downloading');
        await loadScript(PYODIDE + 'pyodide.js');
        const py = await window.loadPyodide({ indexURL: PYODIDE });
        setPhase('numpy');
        await py.loadPackage('numpy');
        const [python, numpy] = py.runPython('import sys, numpy; (sys.version.split()[0], numpy.__version__)').toJs();
        setPhase('ready', { python, numpy, ms: performance.now() - t0 });
        return py;
      })();
      ready.catch(e => { ready = null; setPhase('error', { error: e.message || String(e) }); });
    }
    return ready;
  }
  // Pyodide has one stdout/stderr, so drawers take turns: each run waits for the one before it to finish
  let turn = Promise.resolve();
  const esc0 = s => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;');
  function helpHtml(name) {
    const hook = (typeof PYHOOKS !== 'undefined' && PYHOOKS[name]) || {};
    let vars = [];
    try { vars = Object.keys(hook.inject ? hook.inject() : {}); } catch (e) { /* demo not ready */ }
    const state = {
      idle: 'Not loaded yet.',
      waiting: 'Not loaded yet: your browser asked to save data, so Python will download when you press <b>run</b>.',
      downloading: 'Downloading Pyodide, the Python interpreter (about 6 MB)…',
      numpy: 'Python is running; now downloading the NumPy package (about 3 MB)…',
      ready: `Ready: <b>Python ${esc0(S.python)}</b> with <b>NumPy ${esc0(S.numpy)}</b>, loaded in ${(S.ms / 1000).toFixed(1)}s (instant next time, from your browser's cache).`,
      error: `Could not load: ${esc0(S.error)}. Python needs an internet connection the first time; press <b>run</b> to retry.`,
    }[S.phase];
    return `<p><b>Status.</b> ${state}</p>
      <p><b>What runs here.</b> <a href="https://pyodide.org" target="_blank" rel="noopener">Pyodide</a> ${PYODIDE.match(/v[\d.]+/)[0]} is the real CPython interpreter compiled to WebAssembly, so it runs inside this browser tab. It starts downloading in the background once the page has loaded, and is shared by every 🐍 drawer on the page. Your code and data never leave your computer.</p>
      <p><b>This drawer.</b> ${vars.length ? `The demo hands your code these variables: ${vars.map(v => `<code>${esc0(v)}</code>`).join(', ')}.` : 'This code is self-contained.'} ${hook.apply ? 'Set <code>export = {...}</code> and the demo above updates with the result.' : 'Results are printed below; nothing is sent back to the demo.'} Call <code>show("name", value, rows=[...], cols=[...])</code> to draw any number, list or NumPy array (or a dict of them) as a labelled table under the output. Edit freely; <b>reset code</b> restores the original. Shortcut: ⌘/Ctrl + Enter runs.</p>
      <p><b>Limits.</b> Python runs on the page's main thread, so the page pauses while your code runs. NumPy is preloaded; other packages Pyodide ships (SciPy, pandas, matplotlib…) download automatically the first time you <code>import</code> them.</p>`;
  }

  // ---- show(name, value, rows=, cols=): draw arrays as matrix tables under the output ----
  const SHOW_PY = `
import numpy as _np
_SHOWN = []
def show(name, value, rows=None, cols=None):
    """draw value (number, list, array, or dict of them) as a table below the output; rows/cols label it"""
    _SHOWN.append((str(name), value, rows, cols))
def _isnum(x):
    return isinstance(x, (int, float, _np.integer, _np.floating)) and not isinstance(x, (bool, _np.bool_))
def _cut(n, keep, head):
    return list(range(n)) if n <= keep else list(range(head)) + list(range(n - (keep - head - 1), n))
def _f(x):
    return float(x) if _np.isfinite(x) else None
def _items(name, v, out, rows=None, cols=None):
    if len(out) >= 40: return
    if _isnum(v) or (isinstance(v, _np.ndarray) and v.ndim == 0 and v.dtype.kind in "biuf"):
        out.append({"name": name, "scalar": _f(v)}); return
    if isinstance(v, (str, bool, _np.bool_)) or v is None:
        out.append({"name": name, "text": repr(v)}); return
    if isinstance(v, dict):
        for k, x in v.items(): _items("%s[%r]" % (name, k), x, out)
        return
    if isinstance(v, (list, tuple)):
        try: a = _np.array(v, dtype=float)
        except Exception: a = None
        if a is None or a.ndim > 2:
            for i, x in enumerate(v[:6]): _items("%s[%d]" % (name, i), x, out)
            if len(v) > 6: out.append({"name": name, "text": "... and %d more" % (len(v) - 6)})
            return
        v = a
    if not (isinstance(v, _np.ndarray) and v.dtype.kind in "biuf"):
        out.append({"name": name, "text": repr(v)[:200]}); return
    a = v.astype(float)
    if a.ndim > 2:
        out.append({"name": name, "text": "array of shape %s (show a 2-D slice)" % (a.shape,)}); return
    fin = a[_np.isfinite(a)]
    it = {"name": name, "shape": list(a.shape), "absmax": float(_np.max(_np.abs(fin))) if fin.size else 0.0}
    if a.ndim == 1:
        c = _cut(a.shape[0], 12, 8); it["cols"] = c; it["data"] = [[_f(a[j]) for j in c]]
        lab = rows if rows is not None else cols
        if lab is not None: it["clabels"] = [str(lab[j]) for j in c]
        if rows is not None: it["vertical"] = True
    else:
        r, c = _cut(a.shape[0], 10, 6), _cut(a.shape[1], 10, 6)
        it["rows"], it["cols"] = r, c
        it["data"] = [[_f(a[i, j]) for j in c] for i in r]
        if rows is not None: it["rlabels"] = [str(rows[i]) for i in r]
        if cols is not None: it["clabels"] = [str(cols[j]) for j in c]
    out.append(it)
def _shown_json():
    import json
    out = []
    for name, v, rows, cols in _SHOWN:
        try: _items(name, v, out, rows, cols)
        except Exception as e: out.append({"name": name, "text": "could not show: %s" % e})
    return json.dumps(out)
`;
  const num = v => {
    if (v === null || v === undefined) return 'nan';
    if (Number.isInteger(v) && Math.abs(v) < 1e6) return String(v);
    const a = Math.abs(v);
    return a >= 1e4 || a < 1e-3 ? v.toExponential(1).replace('e+', 'e') : String(+v.toPrecision(3));
  };
  const tint = (v, m) => {
    if (v === null || !m) return '';
    const t = Math.max(-1, Math.min(1, v / m)), a = (Math.abs(t) * 0.42).toFixed(3);
    return ` style="background:${t >= 0 ? `rgba(204,42,65,${a})` : `rgba(86,124,119,${a})`}"`;
  };
  // it: {name, shape, rows?, cols, data, absmax, rlabels?, clabels?, vertical?}; gaps in rows/cols are drawn as … / ⋮
  function tableHtml(it) {
    let two = it.shape.length === 2, rows = two ? it.rows : [0], cols = it.cols, data = it.data, rl = it.rlabels, cl = it.clabels;
    const ix = (i, j) => two ? `[${rows[i]}, ${cols[j]}]` : `[${cols[j]}]`;
    let at = (i, j) => ix(i, j);
    if (it.vertical) { // a 1-D vector with row labels: draw it as a column
      const c0 = cols; rows = c0; cols = [0]; rl = cl; cl = null; data = data[0].map(v => [v]); at = i => `[${c0[i]}]`; two = true;
    }
    const gap = (arr, i) => i < arr.length - 1 && arr[i + 1] !== arr[i] + 1;
    const shape = it.shape.length === 2 ? `${it.shape[0]} × ${it.shape[1]}` : `(${it.shape[0]},)`;
    const side = two && !(it.vertical && !rl);
    let h = `<div class="mt"><div class="mt-h">${esc0(it.name)}<span class="mt-s">${shape}</span></div><table class="mt-t">`;
    if (!it.vertical && (cl || two)) h += `<tr>${side ? '<th></th>' : ''}${cols.map((c, j) => `<th>${esc0(cl ? cl[j] : c)}</th>${gap(cols, j) ? '<th></th>' : ''}`).join('')}</tr>`;
    data.forEach((r, i) => {
      h += `<tr>${side ? `<th>${esc0(rl ? rl[i] : rows[i])}</th>` : ''}${r.map((v, j) => `<td${tint(v, it.absmax)} title="${esc0(it.name)}${at(i, j)} = ${v === null ? 'nan' : v}">${num(v)}</td>${gap(cols, j) ? '<td class="gap">…</td>' : ''}`).join('')}</tr>`;
      if (two && gap(rows, i)) h += `<tr class="gaprow">${side ? '<th>⋮</th>' : ''}${r.map((_, j) => `<td>⋮</td>${gap(cols, j) ? '<td></td>' : ''}`).join('')}</tr>`;
    });
    return h + '</table></div>';
  }
  function renderShown(host, items) {
    if (!items.length) { host.innerHTML = ''; return; }
    host.innerHTML = `<div class="small pyvals-h">▦ from <code>show()</code> · <span class="sw pos"></span> positive <span class="sw neg"></span> negative · hover a cell for full precision</div><div class="meq">` +
      items.map(it => it.data ? tableHtml(it)
        : `<div class="mt"><div class="mt-h">${esc0(it.name)}</div><span class="mscalar"${'scalar' in it ? tint(it.scalar, Math.abs(it.scalar) * 2) : ''}>${'scalar' in it ? num(it.scalar) : esc0(it.text)}</span></div>`).join('') + '</div>';
  }

  // ---- tiny Python syntax highlighter (enough for these snippets; no dependency) ----
  const KW = new Set('False None True and as assert async await break class continue def del elif else except finally for from global if import in is lambda nonlocal not or pass raise return try while with yield'.split(' '));
  const BI = new Set('print range len zip enumerate abs float int round list dict sum min max reversed sorted map str bool isinstance'.split(' '));
  const TOK = /(#[^\n]*)|((?:[rRbBfF]{1,2})?(?:"""[\s\S]*?(?:"""|$)|'''[\s\S]*?(?:'''|$)|"(?:\\.|[^"\\\n])*"?|'(?:\\.|[^'\\\n])*'?))|((?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)|([A-Za-z_]\w*)|(\s+)|([\s\S])/g;
  const esc = s => s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
  function highlight(src) {
    let out = '', m, prev = '';
    TOK.lastIndex = 0;
    while ((m = TOK.exec(src))) {
      const [t, com, str, numb, id, ws] = m;
      let cls = '';
      if (com) cls = 't-c';
      else if (str) cls = 't-s';
      else if (numb) cls = 't-n';
      else if (id) {
        if (KW.has(id)) cls = 't-k';
        else if (prev === 'def' || src[TOK.lastIndex] === '(') cls = BI.has(id) ? 't-b' : 't-f';
        else if (BI.has(id)) cls = 't-b';
      } else if (!ws) cls = 't-o';
      out += cls ? `<span class="${cls}">${esc(t)}</span>` : esc(t);
      if (!ws) prev = t;
    }
    return out;
  }

  // static code blocks in the article
  for (const c of document.querySelectorAll('pre.static code.language-python')) c.innerHTML = highlight(c.textContent);

  // Preload in the background once the page is idle, so the first "run" is instant.
  // Skipped when the browser asks to save data; then it loads on the first run instead.
  const boxes = [...document.querySelectorAll('details.py[data-py]')];
  const preload = () => {
    if (navigator.connection && navigator.connection.saveData) return setPhase('waiting');
    boot().catch(() => {});
  };
  const idle = window.requestIdleCallback || (cb => setTimeout(cb, 1500));
  if (document.readyState === 'complete') idle(preload); else window.addEventListener('load', () => idle(preload));

  for (const box of boxes) {
    const name = box.dataset.py, ta = box.querySelector('textarea.code'), out = box.querySelector('pre.pyout');
    const vals = document.createElement('div'); vals.className = 'pyvals'; out.after(vals);
    const runBtn = box.querySelector('.run'), resetBtn = box.querySelector('.reset'), statusEl = box.querySelector('.pystatus');
    const original = ta.value;
    // status shows this drawer's own message (running / done / error) or else the shared loading phase
    let own = '';
    const showStatus = () => { statusEl.textContent = own || PHASE_TEXT[S.phase]; };
    const status = s => { own = s; showStatus(); };
    // (i) button + help panel
    const info = document.createElement('button');
    Object.assign(info, { type: 'button', className: 'pyinfo', textContent: 'i', title: 'About Python on this page' });
    info.setAttribute('aria-expanded', 'false');
    statusEl.after(info);
    const help = document.createElement('div'); help.className = 'pyhelp'; help.hidden = true;
    box.querySelector('.btns').after(help);
    const showHelp = () => { if (!help.hidden) help.innerHTML = helpHtml(name); };
    info.onclick = () => { help.hidden = !help.hidden; info.setAttribute('aria-expanded', String(!help.hidden)); showHelp(); };
    listeners.push(showStatus, showHelp);
    showStatus();
    // wrap the textarea: colored <pre> underneath, transparent textarea on top
    const ed = document.createElement('div'); ed.className = 'editor';
    const pre = document.createElement('pre'); pre.className = 'hl'; pre.setAttribute('aria-hidden', 'true');
    const code = document.createElement('code'); pre.appendChild(code);
    ta.replaceWith(ed); ed.append(pre, ta);
    const paint = () => { code.innerHTML = highlight(ta.value) + (ta.value.endsWith('\n') ? ' ' : ''); };
    const sync = () => { pre.scrollTop = ta.scrollTop; pre.scrollLeft = ta.scrollLeft; };
    const fit = () => { ta.style.height = 'auto'; ta.style.height = (ta.scrollHeight + 4) + 'px'; sync(); };
    box.addEventListener('toggle', () => { if (box.open) fit(); });
    ta.addEventListener('input', () => { paint(); fit(); });
    ta.addEventListener('scroll', sync);
    paint();
    ta.addEventListener('keydown', e => {
      if (e.key === 'Tab') {
        e.preventDefault();
        const s = ta.selectionStart, en = ta.selectionEnd;
        ta.value = ta.value.slice(0, s) + '    ' + ta.value.slice(en); ta.selectionStart = ta.selectionEnd = s + 4;
        paint();
      } else if (e.key === 'Enter' && (e.metaKey || e.ctrlKey)) { e.preventDefault(); runBtn.click(); }
    });
    resetBtn.onclick = () => { ta.value = original; paint(); fit(); };

    runBtn.onclick = async () => {
      runBtn.disabled = true; out.textContent = ''; vals.innerHTML = '';
      const write = (s, cls) => {
        if (cls) { const sp = document.createElement('span'); sp.className = cls; sp.textContent = s; out.appendChild(sp); }
        else out.appendChild(document.createTextNode(s));
        out.scrollTop = out.scrollHeight;
      };
      let py, done;
      const prev = turn;
      turn = new Promise(r => { done = r; });
      status('waiting for another drawer…');
      await prev;
      status('');
      try { py = await boot(); } catch (e) { write('Could not load Pyodide: ' + e.message + '\n(it needs an internet connection the first time)', 'err'); runBtn.disabled = false; done(); return; }
      status('running…');
      let t0 = performance.now();
      const hook = (typeof PYHOOKS !== 'undefined' && PYHOOKS[name]) || {};
      const ns = py.globals.get('dict')();
      try {
        const vars = hook.inject ? hook.inject() : {};
        for (const [k, v] of Object.entries(vars)) ns.set(k, py.toPy(v));
        py.setStdout({ batched: s => write(s + '\n') });
        py.setStderr({ batched: s => write(s + '\n', 'err') });
        await new Promise(r => setTimeout(r, 20)); // let the status paint before Python blocks the page
        const imports = py.pyodide_py.code.find_imports(ta.value).toJs();
        if (imports.some(m => !['numpy', 'sys', 'math', 'random'].includes(m) && !py.loadedPackages[m])) {
          status('loading packages…');
          await new Promise(r => setTimeout(r, 20));
        }
        await py.loadPackagesFromImports(ta.value); // e.g. `import scipy` fetches SciPy on demand
        status('running…');
        await new Promise(r => setTimeout(r, 20));
        py.runPython(SHOW_PY, { globals: ns });
        if (hook.prelude) py.runPython(hook.prelude, { globals: ns });
        t0 = performance.now();
        await py.runPythonAsync(ta.value, { globals: ns });
        let msg = `done in ${((performance.now() - t0) / 1000).toFixed(2)}s`;
        if (ns.has('export') && hook.apply) {
          const ex = ns.get('export');
          const js = ex && ex.toJs ? ex.toJs({ dict_converter: Object.fromEntries }) : ex;
          if (ex && ex.destroy) ex.destroy();
          msg += ' · ' + (hook.apply(js) || 'sent to the demo');
        }
        status(msg);
      } catch (e) {
        const lines = String(e.message || e).trim().split('\n');
        // keep the user-facing part of the traceback (drop Pyodide's internal frames)
        const i = lines.findIndex(l => l.includes('File "<exec>"'));
        write((i >= 0 ? ['Traceback (most recent call last):', ...lines.slice(i)] : lines).join('\n') + '\n', 'err');
        status('error');
      } finally {
        try { if (ns.has('_shown_json')) renderShown(vals, JSON.parse(py.runPython('_shown_json()', { globals: ns }))); } catch (e) { /* keep the text output */ }
        ns.destroy();
        runBtn.disabled = false;
        done();
      }
    };
  }
})();
