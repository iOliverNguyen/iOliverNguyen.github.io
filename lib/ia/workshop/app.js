// Workshop UI: routing (#/, #/<challenge>, #/<challenge>/<step>), pages, step runner.
// Shared by every workshop bundle. Depends on core.js, the bundle's challenges.js (CHALLENGES, PROBES, WS) and engine.js.
// WS: { name (for tab titles), hook (html for the home page), moved: { challengeId: '../other.workshop/' } }
const app = $('#app');
const byId = id => CHALLENGES.find(c => c.id === id);
const passed = (ch, k) => !!Store.get(ch.id, k).passed;
const nPassed = ch => ch.steps.filter((_, k) => passed(ch, k)).length;
const typeset = el => {
  if (!window.renderMathInElement) return;
  window.renderMathInElement(el, {
    delimiters: [{ left: '$$', right: '$$', display: true }, { left: '\\(', right: '\\)', display: false }],
    ignoredTags: ['script', 'noscript', 'style', 'textarea', 'pre', 'code'], throwOnError: false,
  });
  fitMathSoon(el);
};
const nudge = btn => { if (!btn) return; btn.classList.remove('nudge'); void btn.offsetWidth; btn.classList.add('nudge'); };
// a button that asks "sure?" on the first click and acts on the second (no blocking dialogs)
function confirmButton(btn, ask, act) {
  let armed = null; const label = btn.innerHTML;
  btn.addEventListener('click', () => {
    if (armed) { clearTimeout(armed); armed = null; btn.innerHTML = label; btn.classList.remove('armed'); act(); return; }
    btn.innerHTML = ask; btn.classList.add('armed');
    armed = setTimeout(() => { armed = null; btn.innerHTML = label; btn.classList.remove('armed'); }, 3500);
  });
}

// earlier steps' code for a run: your passed code, or the reference solution for steps you haven't passed
function priorFor(ch, upto) {
  const prior = [], fallback = [];
  for (let i = 0; i < upto; i++) {
    const s = Store.get(ch.id, i);
    if (s.passed && s.passedCode) prior.push([i + 1, s.passedCode]); else { prior.push([i + 1, ch.steps[i].solution]); fallback.push(i + 1); }
  }
  return { prior, fallback };
}

// ------------------------------------------------------------------ function reference
const KIND = { this: 'you write this', yours: 'your function', given: 'given helper', numpy: 'NumPy', python: 'Python' };
// entries for a step: [kind, entry, stepNo]; your own functions come with the step that defines them
function stepRefs(ch, k) {
  const out = [];
  for (const f of API[ch.id][k + 1] || []) out.push(['this', f, k + 1]);
  for (let i = k; i >= 1; i--) for (const f of API[ch.id][i] || []) out.push(['yours', f, i]);
  for (const key of STEP_DOCS[ch.id][k] || []) out.push([DOCS[key].kind, DOCS[key], 0]);
  return out;
}
// stream a snippet's output into a <pre>, and its show() values into a host element
async function runSnippet({ prior, code, outEl, valsEl }) {
  outEl.hidden = false;
  outEl.textContent = Py.state.phase === 'ready' ? 'running…' : 'loading Python…\n';
  let first = true;
  try {
    const vals = await Py.snippet({ prior, code, onOut: (t, cls) => {
      if (first) { outEl.textContent = ''; first = false; }
      if (cls) { const sp = document.createElement('span'); sp.className = cls; sp.textContent = t; outEl.appendChild(sp); } else outEl.appendChild(document.createTextNode(t));
    } });
    if (first) outEl.textContent = '(no output)';
    if (valsEl) renderValues(valsEl, vals, null, true);
  } catch (err) { outEl.textContent = 'Could not run Python: ' + (err.message || err); }
}

// ------------------------------------------------------------------ playground tabs (stored in this browser)
const PG = {
  key: 'nnws:playground',
  load() { try { const v = JSON.parse(localStorage.getItem(this.key)); if (v && v.tabs && v.tabs.length) return v; } catch (e) { /* ignore */ } return { tabs: [PG.blank(1)], active: 0 }; },
  save(v) { try { localStorage.setItem(this.key, JSON.stringify(v)); } catch (e) { /* private mode */ } },
  blank: n => ({ name: `scratch ${n}`, ctx: '', code: `import numpy as np

# Anything goes: Python + NumPy. show(name, value) draws a value as a matrix table.
W = np.array([[1.0, -2.0], [0.5, 3.0]])
x = np.array([1.0, 2.0])
print("W @ x =", W @ x)
show("W", W)
show("W @ x", W @ x)
` }),
  open(name, code, ctx) {
    const v = PG.load();
    v.tabs.push({ name, code, ctx: ctx || '' }); v.active = v.tabs.length - 1;
    PG.save(v); location.hash = '#/playground';
  },
};

// a reference card; ch/stepNo set for the learner's own functions (examples then run after those steps)
function refCard([kind, e, stepNo], ch, { closable = false } = {}) {
  const card = document.createElement('div');
  card.className = 'refcard';
  const link = stepNo && ch ? `<a href="#/${ch.id}/${stepNo}">written in step ${stepNo} →</a>`
    : e.url ? `<a href="${e.url}" target="_blank" rel="noopener">${kind === 'numpy' ? 'NumPy' : 'Python'} docs ↗</a>` : '';
  card.innerHTML = `
    <div class="rc-head"><span class="rc-kind k-${kind}">${KIND[kind]}</span><code class="rc-sig">${esc(e.sig)}</code>${closable ? '<button class="rc-close" aria-label="close">×</button>' : ''}</div>
    <div class="rc-desc">${e.desc}${e.returns ? `<div class="rc-ret"><b>returns</b> ${esc(e.returns)}</div>` : ''}</div>
    <div class="rc-ed"></div>
    <div class="rc-foot"><button class="rc-try">▶ run</button><button class="rc-reset" hidden>↺ original</button><button class="rc-pg" title="copy this example into a new playground tab">⧉ open in playground</button>${kind === 'this' ? '<span class="small">runs the reference version until you pass this step</span>' : ''}${link}</div>
    <pre class="stdout rc-out" hidden></pre><div class="rc-vals"></div>`;
  typeset(card);
  const outEl = $('.rc-out', card), tryBtn = $('.rc-try', card), resetBtn = $('.rc-reset', card);
  const go = async () => {
    tryBtn.disabled = true;
    const { prior } = ch && stepNo ? priorFor(ch, stepNo) : { prior: [] };
    await runSnippet({ prior, code: ed.get(), outEl, valsEl: $('.rc-vals', card) });
    tryBtn.disabled = false;
  };
  const ed = createEditor($('.rc-ed', card), e.ex, { onRun: go, onChange: v => { resetBtn.hidden = v === e.ex; } });
  $('.rc-ed', card).classList.add('compact');
  tryBtn.onclick = go;
  resetBtn.onclick = () => ed.set(e.ex);
  $('.rc-pg', card).onclick = () => PG.open(e.name, ed.get(), ch && stepNo ? ch.id : '');
  return card;
}
// the chip bar above the editor: click a name to open its card
function refBar(host, ch, k) {
  const refs = stepRefs(ch, k);
  const GROUP = { this: 'write', yours: 'yours', given: 'helpers', numpy: 'NumPy', python: 'Python' };
  let last = '';
  const chips = refs.map(([kind, e], i) => {
    const head = kind !== last ? `<span class="grp">${GROUP[kind]}</span>` : '';
    last = kind;
    return head + `<button class="chip-btn k-${kind}" data-ref="${i}" title="${esc(e.sig)}">${esc(e.name)}</button>`;
  }).join('');
  host.innerHTML = `<div class="refbar"><span class="lbl">📖 reference</span>${chips}<a class="small" href="#/reference">all functions →</a></div><div class="refslot"></div>`;
  const slot = $('.refslot', host);
  let open = -1;
  $$('[data-ref]', host).forEach(b => b.addEventListener('click', () => {
    const i = +b.dataset.ref;
    $$('[data-ref]', host).forEach(x => x.classList.toggle('on', x === b && open !== i));
    slot.innerHTML = '';
    if (open === i) { open = -1; return; }
    open = i;
    const card = refCard(refs[i], ch, { closable: true });
    $('.rc-close', card).onclick = () => { slot.innerHTML = ''; open = -1; $$('[data-ref]', host).forEach(x => x.classList.remove('on')); };
    slot.appendChild(card);
  }));
}

// ------------------------------------------------------------------ python status pill (in the nav)
(() => {
  const pill = $('#pystatus');
  // short labels, one width (workshop.css .pill): "🐍 Python" + dots while loading, the details in the title
  const dots = '<span class="dots"><i>.</i><i>.</i><i>.</i></span>';
  const label = { idle: '🐍 Python' + dots, downloading: '🐍 Python' + dots, numpy: '🐍 Python' + dots, ready: '🐍 Python ready', error: '🐍 Python error' };
  const detail = { idle: 'Python: not loaded yet.', downloading: 'Python: downloading Pyodide…', numpy: 'Python: loading NumPy…' };
  Py.on(S => {
    const pl = pill.querySelector('.pl'), html = label[S.phase];
    if (!pl || pl.dataset.label !== html) {  // same label (idle → downloading → numpy): keep the dots, their cycle runs on
      pill.innerHTML = `<span class="pl">${html}</span><span class="pl-size" aria-hidden="true">🐍 Python ready</span>`;
      pill.querySelector('.pl').dataset.label = html;
    }
    pill.className = 'pill ' + S.phase;
    pill.title = S.phase === 'ready'
      ? `Python ${S.python} + NumPy ${S.numpy} running in your browser via Pyodide (loaded in ${(S.ms / 1000).toFixed(1)}s). Your code never leaves this page.`
      : S.phase === 'error' ? 'Python failed to load: ' + S.error + ' (needs an internet connection the first time)'
      : detail[S.phase] + ' Pyodide (Python compiled to WebAssembly) downloads in the background, about 10 MB, cached afterwards.';
  });
  const go = () => { if (!(navigator.connection && navigator.connection.saveData)) Py.boot().catch(() => {}); };
  const idle = window.requestIdleCallback || (cb => setTimeout(cb, 1200));
  if (document.readyState === 'complete') idle(go); else window.addEventListener('load', () => idle(go));
})();

// ------------------------------------------------------------------ home
const HOWTO = `
    <h2>How it works</h2>
    <ol class="howto">
      <li><strong>Read</strong> the goal, a short explanation and the math for the step.</li>
      <li><strong>Write</strong> the missing lines. Starter code marks them with <code>TODO</code>; hints unlock one at a time, and the full solution is there if you're stuck.</li>
      <li><strong>Run</strong> (▶ or ⌘/Ctrl + Enter). Your code runs in real Python, in this tab. Checks explain failures in plain words ("exactly N times too big: divide by N").</li>
      <li><strong>See</strong> it work: charts drawn from <em>your</em> functions, with buttons to try other inputs and break things on purpose.</li>
      <li><strong>Build on it.</strong> Later steps call the functions you wrote earlier, so the final network is entirely yours. (Skipped a step? The reference solution fills in.)</li>
    </ol>`;
const HOME_TITLE = document.title;
function renderHome() {
  if (CHALLENGES.length === 1) return renderOverview(CHALLENGES[0], true);
  document.title = HOME_TITLE;
  document.body.classList.remove('wide-mode');
  app.innerHTML = `
    ${WS.hook}
    <h2>Pick a challenge</h2>
    <div class="cards">${CHALLENGES.map(ch => {
      const done = nPassed(ch), n = ch.steps.length;
      return `<a class="card" href="#/${ch.id}">
        <div class="card-icon">${ch.icon}</div>
        <div class="card-body">
          <div class="card-title">${ch.title}</div>
          <div class="chips"><span class="chip lvl-${ch.level.replace('+', 'p')}">${ch.level}</span><span class="chip">${n} steps</span><span class="chip">${ch.time}</span></div>
          <p>${ch.tagline}</p>
          <div class="progress"><div style="width:${100 * done / n}%"></div></div>
          <div class="small">${done ? `${done} of ${n} steps done` : 'not started'}</div>
        </div></a>`;
    }).join('')}</div>
    ${HOWTO}`;
}

// ------------------------------------------------------------------ challenge overview
function renderOverview(ch, home = false) {
  document.title = home ? HOME_TITLE : ch.title + ' · ' + WS.name;
  document.body.classList.remove('wide-mode');
  const done = nPassed(ch), n = ch.steps.length, next = ch.steps.findIndex((_, k) => !passed(ch, k));
  app.innerHTML = `
    ${home ? WS.hook : `<div class="crumbs"><a href="#/">Workshop</a> › ${ch.title}</div>`}
    <h1>${ch.icon} ${ch.title}</h1>
    <div class="chips"><span class="chip lvl-${ch.level.replace('+', 'p')}">${ch.level}</span><span class="chip">${n} steps</span><span class="chip">${ch.time}</span>${done ? `<span class="chip">${done}/${n} done</span>` : ''}</div>
    <p class="lead">${ch.tagline}</p>
    <div class="goalbox"><b>The goal</b><div>${ch.goal}</div></div>
    <div class="grid2">
      <div><h3>What you'll build</h3><ul>${ch.build.map(b => `<li>${b}</li>`).join('')}</ul></div>
      <div><h3>What you'll learn</h3><ul>${ch.learn.map(b => `<li>${b}</li>`).join('')}</ul></div>
    </div>
    <h3>Before you start</h3><p>${ch.prereq}</p>
    <h3>The steps</h3>
    <ol class="steplist">${ch.steps.map((s, k) => `<li class="${passed(ch, k) ? 'done' : ''}"><a href="#/${ch.id}/${k + 1}">${s.title}</a> <span class="small">${passed(ch, k) ? '✓ done' : ''}</span><div class="small">${s.goal}</div></li>`).join('')}</ol>
    <div class="btns">
      <a class="button primary" href="#/${ch.id}/${(next < 0 ? 0 : next) + 1}">${done === 0 ? 'Start step 1 →' : next < 0 ? 'Review from step 1 →' : `Continue with step ${next + 1} →`}</a>
      ${done ? '<button id="reset-progress">reset progress</button>' : ''}
    </div>${home ? HOWTO : ''}`;
  typeset(app);
  const rp = $('#reset-progress');
  if (rp) confirmButton(rp, 'really erase your code for all steps?', () => { Store.clear(ch.id, n); renderOverview(ch, home); });
}

// ------------------------------------------------------------------ step page
function renderStep(ch, k) {
  const step = ch.steps[k], n = ch.steps.length, saved = Store.get(ch.id, k);
  document.title = `Step ${k + 1}: ${step.title} · ${ch.title}`;
  document.body.classList.add('wide-mode');
  let kase = saved.kase && step.cases.some(c => c.id === saved.kase) ? saved.kase : step.cases[0].id;
  let hintsShown = saved.hints || 0, running = false;
  app.innerHTML = `
    <div class="crumbs"><a href="#/">Workshop</a> › <a href="#/${ch.id}">${ch.title}</a> › step ${k + 1} of ${n}</div>
    <nav class="stepper" aria-label="steps">${ch.steps.map((s, i) => `<a href="#/${ch.id}/${i + 1}" class="${i === k ? 'cur' : ''} ${passed(ch, i) ? 'done' : ''}" title="${esc(s.title)}">${passed(ch, i) ? '✓' : i + 1}</a>`).join('')}</nav>
    <h1 class="step-title"><span class="stepno">Step ${k + 1}</span> ${step.title}</h1>
    <div class="goalbox"><b>Goal</b><div>${step.goal}</div></div>
    <div class="cols">
      <section class="learn">
        <h3>Understand</h3>
        ${step.explain}
        <details class="panel" open><summary>∑ The math</summary><div class="panel-body">${step.math}</div></details>
      </section>
      <section class="work">
        <h3>Write it</h3>
        <div id="refs"></div>
        <div id="editor"></div>
        <div class="btns runbar">
          <button class="primary" id="run">▶ Run &amp; test</button>
          <button id="hint"></button>
          <button id="sol">show solution</button>
          <button id="restore" hidden>↩ my code</button>
          <button id="reset">reset</button>
          <span class="small" id="runstatus">⌘/Ctrl + Enter runs</span>
        </div>
        <div id="hints"></div>
        <div id="notice"></div>
        <div id="results" class="results"><div class="small placeholder">Press <b>▶ Run &amp; test</b> to check your code.</div></div>
        <pre id="stdout" class="stdout" hidden></pre>
        <div id="values"></div>
      </section>
      <section class="see">
        <h3>See it</h3>
        <div class="btns cases"><span class="lbl">try with</span>${step.cases.map(c => `<button data-case="${c.id}" class="${c.id === kase ? 'on' : ''}">${c.label}</button>`).join('')}</div>
        <div id="viz" class="vizgrid"><div class="small placeholder">Your results appear here after you run your code.</div></div>
        <div class="grid2 notes">
          <div><h4>What to watch</h4><ul>${step.watch.map(w => `<li>${w}</li>`).join('')}</ul></div>
          <div><h4>When it goes wrong</h4><table class="fail"><tr><th>you see</th><th>likely cause</th><th>fix</th></tr>${step.failures.map(f => `<tr><td>${f.symptom}</td><td>${f.cause}</td><td>${f.fix}</td></tr>`).join('')}</table></div>
        </div>
      </section>
    </div>
    <div class="stepnav">
      ${k > 0 ? `<a class="button" href="#/${ch.id}/${k}">← ${esc(ch.steps[k - 1].title)}</a>` : `<a class="button" href="#/${ch.id}">← overview</a>`}
      ${k < n - 1 ? `<a class="button" id="next" href="#/${ch.id}/${k + 2}">${esc(ch.steps[k + 1].title)} →</a>` : `<a class="button" id="next" href="#/${ch.id}">finish ✓</a>`}
    </div>`;
  typeset(app);
  refBar($('#refs'), ch, k);

  const ed = createEditor($('#editor'), saved.code || step.starter, { onRun: () => run(), onChange: v => Store.set(ch.id, k, { code: v }) });
  // hints
  const hintBtn = $('#hint'), hintsBox = $('#hints');
  const showHints = () => {
    hintsBox.innerHTML = step.hints.slice(0, hintsShown).map((h, i) => `<div class="hint"><b>Hint ${i + 1}</b> ${h}</div>`).join('');
    typeset(hintsBox);
    hintBtn.textContent = hintsShown < step.hints.length ? `💡 hint ${hintsShown + 1} of ${step.hints.length}` : 'no more hints';
    hintBtn.disabled = hintsShown >= step.hints.length;
  };
  hintBtn.onclick = () => { hintsShown++; Store.set(ch.id, k, { hints: hintsShown }); showHints(); };
  showHints();
  // solution / restore / reset
  let before = null;
  confirmButton($('#sol'), 'replace your code with it?', () => { before = ed.get(); ed.set(step.solution); $('#restore').hidden = false; });
  $('#restore').onclick = () => { if (before !== null) ed.set(before); $('#restore').hidden = true; };
  confirmButton($('#reset'), 'back to the starter code?', () => { before = ed.get(); ed.set(step.starter); $('#restore').hidden = false; });
  // cases
  const caseBtns = $$('[data-case]', app);
  caseBtns.forEach(b => b.addEventListener('click', () => {
    caseBtns.forEach(x => x.classList.toggle('on', x === b));
    kase = b.dataset.case; Store.set(ch.id, k, { kase });
    run(true);
  }));

  // ---- run
  const statusEl = $('#runstatus'), runBtn = $('#run'), out = $('#stdout');
  async function run(fromCase) {
    if (running) return;
    running = true; runBtn.disabled = true;
    const code = ed.get(); Store.set(ch.id, k, { code });
    statusEl.textContent = Py.state.phase === 'ready' ? 'running…' : 'loading Python first (one-time, ~10 MB)…';
    out.textContent = ''; out.hidden = true;
    if (!fromCase) $('#results').innerHTML = '<div class="small placeholder">running…</div>';
    const { prior, fallback } = priorFor(ch, k);
    await new Promise(r => setTimeout(r, 30));
    const t0 = performance.now();
    let res;
    try {
      res = await Py.run({ prior, user: code, tests: step.tests, viz: step.viz, kase, probe: step.probe, onOut: (s, cls) => {
        out.hidden = false;
        if (cls) { const sp = document.createElement('span'); sp.className = cls; sp.textContent = s; out.appendChild(sp); } else out.appendChild(document.createTextNode(s));
      } });
    } catch (e) {
      $('#results').innerHTML = `<div class="errbox"><b>Couldn't run Python.</b> ${esc(e.message || e)}<div class="small">It needs an internet connection the first time, to download Pyodide.</div></div>`;
      statusEl.textContent = ''; running = false; runBtn.disabled = false; return;
    }
    show(res, fallback, code, (performance.now() - t0) / 1000);
    running = false; runBtn.disabled = false;
  }

  function show(res, fallback, code, secs) {
    const box = $('#results');
    const lineOf = s => { const m = /your code, line (\d+)/.exec(s || ''); return m ? +m[1] : 0; };
    let html = '';
    if (res.error) {
      html += `<div class="errbox"><b>Your code didn't run.</b><pre>${esc(res.error)}</pre><div class="small">Fix this first; the checks run once the code loads without errors.</div></div>`;
      ed.mark(lineOf(res.error));
    }
    const tests = res.tests || [];
    const fails = tests.filter(t => t.ok === false), checks = tests.filter(t => t.ok !== null);
    const ok = !res.error && checks.length > 0 && fails.length === 0;
    if (!res.error) {
      html += `<div class="summary ${ok ? 'pass' : 'fail'}">${ok ? '✓ all checks pass' : `${checks.length - fails.length} of ${checks.length} checks pass`}<span class="small"> · ${secs.toFixed(2)}s</span></div>`;
      html += '<ul class="checks">' + tests.map(t => `<li class="${t.ok === true ? 'ok' : t.ok === false ? 'no' : 'info'}"><span class="mark">${t.ok === true ? '✓' : t.ok === false ? '✗' : 'ℹ'}</span><div><div class="cname">${esc(t.name)}</div>${t.detail ? `<div class="cdetail">${esc(t.detail)}</div>` : ''}</div></li>`).join('') + '</ul>';
      const firstBad = fails.map(t => lineOf(t.detail)).find(Boolean);
      if (firstBad) ed.mark(firstBad);
    }
    if (ok) {
      const wasPassed = passed(ch, k);
      Store.set(ch.id, k, { passed: true, passedCode: code });
      const last = k === n - 1;
      html = `<div class="success"><span>🎉 <b>Step complete.</b> ${last ? `You finished <em>${ch.title}</em>. Everything in the final network is code you wrote.` : `Your functions are saved and will be used in the next steps.`}</span> <a class="button primary" href="${last ? `#/${ch.id}` : `#/${ch.id}/${k + 2}`}">${last ? 'back to the overview' : `next: ${esc(ch.steps[k + 1].title)} →`}</a></div>` + html;
      if (!wasPassed) {
        const pill = $$('.stepper a')[k]; pill.classList.add('done'); pill.textContent = '✓';
        nudge($('#next'));
      }
    }
    box.innerHTML = html;
    // notices about earlier steps
    const notes = [];
    if (fallback.length) notes.push(`Using the reference solution for step${fallback.length > 1 ? 's' : ''} ${fallback.join(', ')} (not passed yet), so this step can still run.`);
    if (res.prior && res.prior.length) notes.push('Problems in earlier steps: ' + res.prior.map(esc).join('; '));
    $('#notice').innerHTML = notes.map(t => `<div class="notice">${t}</div>`).join('');
    // visualization
    const viz = $('#viz');
    if (res.viz && res.viz.length) renderViz(viz, res.viz);
    else viz.innerHTML = `<div class="small placeholder">${res.error ? 'Nothing to show until the code runs.' : 'The visualization needs your functions to work first.'}${res.vizerr ? `<pre class="vizerr">${esc(res.vizerr)}</pre>` : ''}</div>`;
    // actual values inside the function
    const vh = $('#values'), was = vh.querySelector('details');
    renderValues(vh, res.values, step.probe, was ? was.open : true);
    statusEl.textContent = '';
  }
  runBtn.onclick = () => run();
  // returning to a step you already passed: show your results right away
  if (saved.passed && Py.state.phase === 'ready') run();
}

// ------------------------------------------------------------------ reference page
function renderReference() {
  document.title = 'Function reference · ' + WS.name;
  document.body.classList.remove('wide-mode');
  // leave out entries only another workshop's steps use (e.g. the fold helpers in the neural network workshop)
  const ours = new Set(CHALLENGES.flatMap(ch => STEP_DOCS[ch.id].flat()));
  const theirs = new Set(Object.keys(STEP_DOCS).filter(id => !byId(id)).flatMap(id => STEP_DOCS[id].flat()));
  const docs = Object.entries(DOCS).filter(([key]) => ours.has(key) || !theirs.has(key)).map(([, d]) => d);
  const groups = [
    ['NumPy', docs.filter(d => d.kind === 'numpy').map(d => ['numpy', d, 0, null])],
    ['Python', docs.filter(d => d.kind === 'python').map(d => ['python', d, 0, null])],
    ['Given helpers', docs.filter(d => d.kind === 'given').map(d => ['given', d, 0, null])],
    ...CHALLENGES.map(ch => [`Functions you write: ${ch.title}`, Object.entries(API[ch.id]).flatMap(([n, fns]) => fns.map(f => ['yours', f, +n, ch]))]),
  ];
  app.innerHTML = `
    <div class="crumbs"><a href="#/">Workshop</a> › reference</div>
    <h1>Function reference 📖</h1>
    <p class="lead">Everything the challenges use: NumPy and Python building blocks, the helpers the workshop gives you, and the functions you write. Each has an example you can run right here.</p>
    <input id="refsearch" class="search" type="search" placeholder="filter: exp, shape, outer, dict, backward…" aria-label="filter functions">
    <div id="refgroups">${groups.map((g, gi) => `<section class="refgroup" data-g="${gi}"><h2>${g[0]}</h2><div class="refcards"></div></section>`).join('')}</div>`;
  const items = [];
  groups.forEach((g, gi) => {
    const box = $(`[data-g="${gi}"] .refcards`, app);
    for (const [kind, e, stepNo, ch] of g[1]) {
      const card = refCard([kind, e, stepNo], ch);
      box.appendChild(card);
      items.push([card, (e.name + ' ' + e.sig + ' ' + e.desc.replace(/<[^>]+>/g, '')).toLowerCase(), gi]);
    }
  });
  $('#refsearch').addEventListener('input', ev => {
    const q = ev.target.value.trim().toLowerCase();
    const shown = new Set();
    for (const [card, text, gi] of items) { const ok = !q || text.includes(q); card.hidden = !ok; if (ok) shown.add(gi); }
    $$('.refgroup', app).forEach(sec => { sec.hidden = !shown.has(+sec.dataset.g); });
  });
}

// ------------------------------------------------------------------ playground
function renderPlayground() {
  document.title = 'Playground · ' + WS.name;
  document.body.classList.remove('wide-mode');
  const st = PG.load();
  st.active = Math.min(st.active || 0, st.tabs.length - 1);
  app.innerHTML = `
    <div class="crumbs"><a href="#/">Workshop</a> › playground</div>
    <h1>Playground 🧪</h1>
    <p class="lead">Scratch space for trying things: any Python and NumPy, in as many tabs as you like. Tabs are saved in this browser. Pick a challenge under "with" to load your functions from it (the reference solution for steps you haven't passed), and use <code>show(name, value)</code> to see any array as a matrix table.</p>
    <div class="pgtabs" role="tablist"></div>
    <div class="pgbar btns">
      <button class="primary" id="pgrun">▶ run</button>
      <label class="small">with <select id="pgctx"><option value="">nothing extra (just NumPy + helpers)</option>${CHALLENGES.map(c => `<option value="${c.id}">my functions from ${esc(c.title)}</option>`).join('')}</select></label>
      <button id="pgdup">⧉ duplicate</button>
      <span class="small">⌘/Ctrl + Enter runs · double-click a tab to rename</span>
    </div>
    <div id="pged"></div>
    <pre id="pgout" class="stdout" hidden></pre>
    <div id="pgvals"></div>`;
  const tabsEl = $('.pgtabs', app), ctxEl = $('#pgctx'), outEl = $('#pgout'), valsEl = $('#pgvals');
  let ed;
  const save = () => PG.save(st);
  const cur = () => st.tabs[st.active];
  function drawTabs() {
    tabsEl.innerHTML = st.tabs.map((t, i) => `<div class="pgtab${i === st.active ? ' on' : ''}" data-i="${i}" role="tab" aria-selected="${i === st.active}"><span class="pgname">${esc(t.name)}</span>${st.tabs.length > 1 ? `<button class="pgx" data-x="${i}" aria-label="close tab">×</button>` : ''}</div>`).join('') + '<button class="pgadd" title="new tab" aria-label="new tab">+</button>';
    $$('.pgtab', tabsEl).forEach(el => {
      el.addEventListener('click', ev => { if (ev.target.closest('.pgx') || ev.target.isContentEditable) return; select(+el.dataset.i); });
      el.addEventListener('dblclick', () => {
        const nm = $('.pgname', el); nm.contentEditable = 'true'; nm.focus();
        document.getSelection().selectAllChildren(nm);
        const done = () => { nm.contentEditable = 'false'; st.tabs[+el.dataset.i].name = nm.textContent.trim() || 'untitled'; save(); drawTabs(); };
        nm.addEventListener('blur', done, { once: true });
        nm.addEventListener('keydown', k => { if (k.key === 'Enter' || k.key === 'Escape') { k.preventDefault(); nm.blur(); } });
      });
    });
    $$('.pgx', tabsEl).forEach(b => b.addEventListener('click', () => {
      const i = +b.dataset.x; st.tabs.splice(i, 1);
      if (st.active >= i && st.active > 0) st.active--;
      save(); select(st.active);
    }));
    $('.pgadd', tabsEl).onclick = () => { st.tabs.push(PG.blank(st.tabs.length + 1)); select(st.tabs.length - 1); };
  }
  function select(i) {
    st.active = i; save(); drawTabs();
    ctxEl.value = cur().ctx || '';
    ed = createEditor($('#pged'), cur().code, { onRun: run, onChange: v => { cur().code = v; save(); } });
    outEl.hidden = true; valsEl.innerHTML = '';
  }
  async function run() {
    const btn = $('#pgrun'); btn.disabled = true;
    const ch = byId(ctxEl.value);
    const { prior } = ch ? priorFor(ch, ch.steps.length) : { prior: [] };
    await runSnippet({ prior, code: ed.get(), outEl, valsEl });
    btn.disabled = false;
  }
  ctxEl.onchange = () => { cur().ctx = ctxEl.value; save(); };
  $('#pgrun').onclick = run;
  $('#pgdup').onclick = () => { st.tabs.push({ ...cur(), name: cur().name + ' copy' }); select(st.tabs.length - 1); };
  select(st.active);
}

// ------------------------------------------------------------------ router
function route() {
  const [, id, stepNo] = (location.hash.match(/^#\/([\w-]+)?(?:\/(\d+))?/) || []);
  if (id && WS.moved && WS.moved[id]) { location.replace(WS.moved[id] + location.hash); return; }
  const ch = id && byId(id);
  document.body.classList.toggle('ws-sub', id === 'reference' || id === 'playground' || !!ch);
  if (id === 'reference') renderReference();
  else if (id === 'playground') renderPlayground();
  else if (!ch) renderHome();
  else if (!stepNo) renderOverview(ch);
  else renderStep(ch, Math.min(ch.steps.length, Math.max(1, +stepNo)) - 1);
  window.scrollTo(0, 0);
}
window.addEventListener('hashchange', route);
route();
