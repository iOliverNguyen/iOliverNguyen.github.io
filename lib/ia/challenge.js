// challenge.js: small 🎯 challenges under the demos. Optional, checked live from each demo's own state.
// Three kinds:
//   live    — the demo calls CH.notify(topic, state); test(state) returns true (solved), a string (a nudge) or null
//   predict — the reader picks an answer first; reveal(choice, done) measures and reports {ok, text}
//   answer  — the reader types a value; answer(value) returns {ok, text}
// Progress is kept in localStorage under "<store>:challenges", where <store> is the script tag's data-store
// (wrapped, so a blocked storage never breaks the page). <script defer src="/lib/ia/challenge.js" data-store="db">
const CH = ((store) => {
  const KEY = store + ':challenges', defs = [], byTopic = {};
  let done = {};
  try { done = JSON.parse(localStorage.getItem(KEY) || '{}') || {}; } catch (e) { done = {}; }
  const save = () => { try { localStorage.setItem(KEY, JSON.stringify(done)); } catch (e) { /* private mode */ } };

  function solve(d, text) {
    const first = !done[d.id];
    done[d.id] = text || true; save();
    status(d, '✓ ' + (text || 'solved'), 'ok');
    d.el.classList.add('solved');
    if (first) progress();
  }
  function status(d, text, cls) {
    const s = $('.ch-status', d.el);
    s.textContent = text; s.className = 'ch-status' + (cls ? ' ' + cls : '');
  }
  function progress() {
    const n = defs.filter(d => done[d.id]).length;
    $$('.ch-count').forEach(e => { e.textContent = `${n} of ${defs.length} solved`; });
  }

  function register(d) {
    const fig = $(d.demo);
    if (!fig) return;
    const el = document.createElement('div');
    el.className = 'challenge';
    el.id = 'ch-' + d.id;
    let body = '';
    if (d.kind === 'predict') body = `<div class="btns ch-choices">${d.choices.map((c, i) => `<button class="chip" data-i="${i}">${c}</button>`).join('')}</div>`;
    if (d.kind === 'answer') body = `<div class="btns"><input class="num ch-in" aria-label="your answer" inputmode="numeric"><button class="ch-go">check</button></div>`;
    el.innerHTML = `<div class="ch-head"><span>🎯 Challenge</span><span class="ch-count small"></span></div>
      <div class="ch-goal">${d.goal}</div>${body}
      ${d.hint ? `<details class="ch-hint"><summary>hint</summary>${d.hint}</details>` : ''}
      <div class="ch-status" role="status" aria-live="polite"></div>`;
    // several challenges on one figure stack in the order they were registered; only the first shows the count
    const prev = $$('.challenge', fig).pop(), cap = $('figcaption', fig);
    if (prev) { prev.after(el); $('.ch-count', el).classList.replace('ch-count', 'ch-n'); }
    else cap ? cap.after(el) : fig.appendChild(el);
    d.el = el;
    defs.push(d);
    if (d.kind === 'live') (byTopic[d.topic] = byTopic[d.topic] || []).push(d);
    if (d.kind === 'predict') {
      el.addEventListener('click', e => {
        const b = e.target.closest('.ch-choices button');
        if (!b || d.busy) return;
        d.busy = true;
        $$('.ch-choices button', el).forEach(x => { x.classList.toggle('on', x === b); x.disabled = true; });
        status(d, 'your call is in, measuring…');
        d.reveal(+b.dataset.i, r => {
          d.busy = false;
          $$('.ch-choices button', el).forEach(x => { x.disabled = false; });
          if (r.ok) solve(d, 'you called it: ' + r.text);
          else { status(d, '✗ not this time: ' + r.text, 'no'); done[d.id] = done[d.id] || 'tried'; save(); progress(); el.classList.add('solved'); }
        });
      });
    }
    if (d.kind === 'answer') {
      const go = () => { const r = d.answer($('.ch-in', el).value.trim()); r.ok ? solve(d, r.text) : status(d, r.text, 'no'); };
      $('.ch-go', el).onclick = go;
      $('.ch-in', el).addEventListener('keydown', e => { if (e.key === 'Enter') go(); });
    }
    if (done[d.id]) { el.classList.add('solved'); status(d, done[d.id] === 'tried' ? 'you made your call earlier: try it again any time' : '✓ solved earlier: ' + (done[d.id] === true ? '' : done[d.id]), 'ok'); }
    progress();
  }

  // a demo reports its state; live challenges on that topic check it
  function notify(topic, state) {
    for (const d of byTopic[topic] || []) {
      let r = null;
      try { r = d.test(state, d); } catch (e) { console.warn('challenge', d.id, e); }
      if (r === true) solve(d, d.win);
      else if (typeof r === 'string') status(d, r);
      else if (r && r.ok) solve(d, r.text);
    }
  }
  function reset() { done = {}; save(); defs.forEach(d => { d.el.classList.remove('solved'); status(d, ''); $$('.ch-choices button', d.el).forEach(x => x.classList.remove('on')); }); progress(); }

  return { register, notify, reset, status, solve };
})((document.currentScript && document.currentScript.dataset.store) || 'ia');
