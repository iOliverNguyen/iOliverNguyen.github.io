// challenges.js: the "Try this" boxes (DESIGN §7.4). Five demos end with a small challenge, checked against the
// demo's own state: each demo calls TG.challenges.report(id, state) with what it already computes, and the check
// here decides. A ✓ stays once earned (in localStorage under tinygpt:, and in memory when storage is blocked).
// The registry, checks and storage are pure (tested in Node); the boxes need the DOM and a <div class="try"
// data-challenge="id"> placeholder in the demo's card. Load after ui.js and before the demos.
(function (TG) {
  'use strict';

  const KEY = 'tinygpt:challenges';
  let mountBox = null, paint = null; // set by the DOM part below
  const defs = new Map(), live = new Map(); // live: id -> {r: the last report's result, fresh: just earned}
  const isNum = (v) => typeof v === 'number' && Number.isFinite(v);
  // v as a percentage, with one decimal within a point of the threshold thr (so a "99%" never sits next to a
  // verdict on "more than 99%"); nearPct is that one-decimal string, or null away from thr (the demos use it too)
  const nearPct = (v, thr) => (isNum(v) && isNum(thr) && Math.abs(v - thr) < 0.01 && v < 0.9995 ? (100 * v).toFixed(1) : null);
  const pct = (v, thr) => (nearPct(v, thr) || (v >= 0.9995 ? '100' : (100 * v).toFixed(v >= 0.1 ? 0 : 1))) + '%';

  // ---- progress storage: every access in try/catch, the page works without it ----
  function readStore() {
    try {
      const raw = globalThis.localStorage.getItem(KEY);
      const a = raw ? JSON.parse(raw) : [];
      return Array.isArray(a) ? a.filter((x) => typeof x === 'string') : [];
    } catch (e) { return []; }
  }
  const earned = new Set(readStore());
  function writeStore() {
    try { globalThis.localStorage.setItem(KEY, JSON.stringify([...earned])); } catch (e) { /* blocked: memory only */ }
  }

  // ---- §11: the shape of a validation curve (val losses per checkpoint, nulls skipped) ----
  // 'climbs': the final loss is more than CLIMB above its lowest point; else 'falls': it dropped by more than FALL
  // over the last third of the checkpoints; else 'flat'. null for fewer than 3 points.
  const CLIMB = 0.25, FALL = 0.05;
  function shape(val) {
    if (!Array.isArray(val)) return null;
    const v = val.filter(isNum);
    if (v.length < 3) return null;
    const f = v[v.length - 1], m = Math.min(...v);
    if (f - m > CLIMB) return 'climbs';
    const a = v[Math.floor(v.length * 2 / 3) - 1];
    return a - f > FALL ? 'falls' : 'flat';
  }
  const SHAPES = { falls: 'it keeps falling', flat: 'it falls, then levels off', climbs: 'it falls, then climbs back up' };

  // ---- the registry ----
  // def: {id, section, goal (may hold <strong>), hint, check(state) -> {done, progress}, choices?: {key: label}}
  function register(def) {
    defs.set(def.id, def);
    if (mountBox) mountBox(def);
  }
  const ids = () => [...defs.keys()];
  const get = (id) => defs.get(id);
  const done = () => ids().filter((id) => earned.has(id));
  function safeCheck(def, state) {
    try {
      const r = def.check(state);
      return { done: !!(r && r.done === true), progress: r && typeof r.progress === 'string' ? r.progress : '' };
    } catch (e) { return { done: false, progress: '' }; }
  }

  // the §11 prediction: chosen in the box, locked when a run starts, unlocked when the lab goes idle
  const pick = new Map(), locked = new Map();
  function choose(id, key) {
    const d = defs.get(id);
    if (!d || !d.choices || locked.has(id) || !(key in d.choices)) return;
    pick.set(id, key);
    if (paint) paint(id);
  }

  // A demo reports its current state. -> {done (this state solves it), progress}. Never throws.
  function report(id, state) {
    const def = defs.get(id);
    if (!def) return { done: false, progress: '' };
    let r;
    if (def.choices) {
      const phase = state && state.phase;
      if (phase === 'running') { locked.set(id, pick.get(id) || null); r = { done: false, progress: '' }; }
      else if (phase === 'done' && locked.has(id)) r = safeCheck(def, { prediction: locked.get(id), val: state.val });
      else { locked.delete(id); r = { done: false, progress: '' }; }
      if (phase === 'done') locked.delete(id);
      r.phase = phase;
    } else r = safeCheck(def, state);
    const fresh = r.done && !earned.has(id);
    if (fresh) { earned.add(id); writeStore(); }
    live.set(id, { r, fresh });
    if (paint) paint(id);
    return { done: r.done, progress: r.progress };
  }

  // ---- the five challenges ----
  const SURE = 0.99, ATT = 0.9, ATT_POS = 4, TOKENS = 10, STYLE = 0.8;

  register({
    id: 'tokens', section: '§2',
    goal: 'Make a name that turns into exactly <strong>10 tokens</strong>, counting the emoji and the end.',
    hint: 'The emoji and the end are always there. Count what that leaves for the name, and remember a space is a token too.',
    check(s) {
      if (!s || !isNum(s.count)) return { done: false, progress: '' };
      if (!s.ok) return { done: false, progress: 'Fix the name above first: it has a character the vocabulary doesn\'t know.' };
      return { done: s.count === TOKENS, progress: `Now: ${s.count} tokens.` };
    },
  });

  register({
    id: 'attention', section: '§6',
    goal: `Pick a letter, the ${ATT_POS}th of its name or later, that puts <strong>more than 90%</strong> of its attention on the emoji in the head shown.`,
    hint: 'Letters that start something new have the most reason to check what they are writing. Tap spaces and the letters after them, and read the line under the name.',
    // s = {pos, label, layer, head (from 0), w: that head's weight on the emoji, hover: chosen by a mouse hover, not a tap}
    check(s) {
      if (!s || !Number.isInteger(s.pos) || !Number.isInteger(s.layer) || !Number.isInteger(s.head) || !isNum(s.w)) return { done: false, progress: '' };
      const lab = String(s.label) === ' ' ? 'the space' : `"${String(s.label)}"`;
      if (s.pos < ATT_POS) return { done: false, progress: `Now: ${lab} is letter ${s.pos}. Early letters have little else to look at: pick one from the ${ATT_POS}th on.` };
      const now = `Now: ${lab} (letter ${s.pos}) puts ${pct(s.w, ATT)} on the emoji in layer ${s.layer + 1}, head ${s.head + 1}.`;
      if (s.hover) return { done: false, progress: now + (s.w > ATT ? ' Tap it to pick it.' : '') };
      return { done: s.w > ATT, progress: now };
    },
  });

  register({
    id: 'nextletter', section: '§8',
    goal: 'Find a spot in a name where the model is <strong>more than 99%</strong> sure of what comes next.',
    hint: 'Look inside a word the model has seen hundreds of times, near its end. Tap the letters one by one and watch the tallest bar.',
    check(s) {
      if (!s || !isNum(s.top) || typeof s.tok !== 'string') return { done: false, progress: '' };
      const tok = s.tok === ' ' ? 'a space' : s.tok === 'the end' ? 'the end' : `"${s.tok}"`;
      return { done: s.top > SURE, progress: `Now: after ${String(s.prefix || '').replace(/ $/, '␣')}, its best guess is ${tok} at ${pct(s.top, SURE)}.` };
    },
  });

  register({
    id: 'sampler', section: '§10',
    goal: 'Be the sampler: tap every letter yourself, then <strong>end</strong>, to write a name that gets the <strong>New!</strong> badge and that the style check files under its emoji.',
    hint: 'Mostly tap tall bars so it sounds right, but take one or two smaller ones so it isn\'t a real name. Tap end when its bar grows.',
    check(s) {
      if (!s || typeof s.name !== 'string') return { done: false, progress: '' };
      if (!s.finished) return { done: false, progress: s.name ? `Now: ${[...s.name].length} letters. Tap end to finish the name.` : 'Now: no letters yet.' };
      if (!s.name) return { done: false, progress: 'Now: the name ended before any letter. Press clear and start again.' };
      if (!s.byHand) return { done: false, progress: 'The model picked some of these letters. Press clear and tap every letter yourself.' };
      if (s.isNew == null) return { done: false, progress: 'Loading the list of real names…' };
      if (!s.isNew) return { done: false, progress: 'Now: that one is a real name. Make one up!' };
      if (!isNum(s.style)) return { done: false, progress: '' };
      // one name's style match is 0 or 1: the share of it (one name) the style check files under its emoji
      const ok = s.style >= STYLE, other = Number.isInteger(s.styleType) && Array.isArray(s.emojis) ? s.emojis[s.styleType] : null;
      return { done: ok, progress: ok ? `Now: New!, and the style check files it under ${String(s.emoji || 'its emoji')}.`
        : `Now: New!, but the style check files it under ${other ? String(other) : 'another emoji'}, not ${String(s.emoji || 'its emoji')}.` };
    },
  });

  register({
    id: 'overfit', section: '§11',
    // html.nogpu (head.html): no Train to press, only the recorded run's Replay; html.noreplay: nothing to press at all
    goal: '<span class="when-gpu">Before you press <strong>Train</strong>, predict</span><span class="when-nogpu replay">Before you press <strong>Replay</strong>, predict</span><span class="when-noreplay">Predict</span> the red validation curve:',
    hint: 'It sees each of its 400 names about 120 times. What happens to its guesses on names it never saw, once it knows its own by heart?',
    choices: { falls: 'keeps falling', flat: 'falls, then levels off', climbs: 'falls, then climbs back up' },
    check(s) {
      if (!s) return { done: false, progress: '' };
      const sh = shape(s.val);
      if (!sh) return { done: false, progress: '' };
      if (!s.prediction) return { done: false, progress: 'That run started without a prediction. Pick one, then press ' + (globalThis.document && document.documentElement.classList.contains('nogpu') ? 'Replay' : 'Train') + '.' };
      return { done: s.prediction === sh, progress: s.prediction === sh ? `Right: ${SHAPES[sh]}.` : `Not quite: ${SHAPES[sh]}. Read on to see why.` };
    },
  });

  // ---- the boxes (DOM) ----
  TG.challenges = { register, report, done, ids, get, choose, shape, nearPct, SURE, ATT, KEY };
  if (typeof document === 'undefined') return;

  const boxes = new Map();
  const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; };
  const reduced = () => !!(globalThis.matchMedia && matchMedia('(prefers-reduced-motion: reduce)').matches);

  mountBox = function (def) {
    const host = document.querySelector(`.try[data-challenge="${def.id}"]`);
    if (!host) return;
    host.textContent = '';
    const head = el('div', 'try-h');
    const mark = el('span', 'try-mark', '○'); mark.setAttribute('aria-hidden', 'true');
    head.append(mark, el('span', null, 'Try this'));
    const goal = el('p', 'try-goal'); goal.innerHTML = def.goal; // fixed strings from the registry above
    host.append(head, goal);
    const b = { host, mark, chips: null };
    if (def.choices) {
      const row = el('div', 'btns try-choices'); row.setAttribute('role', 'group'); row.setAttribute('aria-label', 'your prediction');
      b.chips = Object.keys(def.choices).map((k) => {
        const c = el('button', 'chip', def.choices[k]); c.type = 'button'; c.dataset.k = k;
        c.addEventListener('click', () => choose(def.id, k));
        row.appendChild(c); return c;
      });
      host.appendChild(row);
    }
    b.status = el('p', 'try-status'); b.status.setAttribute('aria-live', 'polite');
    b.progress = el('p', 'try-progress');
    const hintId = 'try-hint-' + def.id;
    const hb = el('button', 'chip try-hint-b', 'Hint'); hb.type = 'button';
    hb.setAttribute('aria-expanded', 'false'); hb.setAttribute('aria-controls', hintId);
    const hint = el('p', 'try-hint', def.hint); hint.id = hintId; hint.hidden = true;
    hb.addEventListener('click', () => { hint.hidden = !hint.hidden; hb.setAttribute('aria-expanded', String(!hint.hidden)); });
    host.append(b.status, b.progress, hb, hint);
    boxes.set(def.id, b);
    paint(def.id);
  };

  paint = function (id) {
    const b = boxes.get(id), def = defs.get(id);
    if (!b) return;
    const l = live.get(id), ok = earned.has(id);
    b.host.classList.toggle('solved', ok);
    b.mark.textContent = ok ? '✓' : '○';
    if (l && l.fresh) {
      l.fresh = false;
      if (!reduced()) { b.mark.classList.remove('pop'); void b.mark.offsetWidth; b.mark.classList.add('pop'); }
    }
    let status = ok ? (l && l.r.done ? 'Solved ✓' : 'Solved ✓ earlier.') : 'Not yet.';
    if (def.choices) {
      const lk = locked.has(id), p = lk ? locked.get(id) : pick.get(id);
      b.chips.forEach((c) => { const on = c.dataset.k === p; c.classList.toggle('on', on); c.setAttribute('aria-pressed', String(on)); c.disabled = lk; });
      if (lk) status += p ? ` Locked in: ${def.choices[p]}. Watch the red curve.` : ' No prediction for this run.';
      else if (!(l && l.r.phase === 'done')) status += p ? ` Your prediction: ${def.choices[p]}.` : ' Pick a prediction.';
    }
    if (b.status.textContent !== status) b.status.textContent = status;
    b.progress.textContent = l ? l.r.progress : '';
  };
  for (const def of defs.values()) mountBox(def);
})(globalThis.TG = globalThis.TG || {});
