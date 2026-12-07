// demos/context.js: §4, the context explosion. Slide the context length k from 1 to 6: a counting table
// needs 38^k rows, and the page counts, live from the training names, how many of them were ever seen.
// TG.contexts is pure (tested in Node); the demo below it needs the DOM, ui.js, state.js and demos/bigram.js.
(function (TG) {
  'use strict';

  // A context of length k is the k tokens just before a predicted token. Contexts come from [type, chars…]
  // (the final "." is predicted, never read). Predictions with fewer than k tokens before them are skipped.
  function counter(vocab, rows, T) {
    const seqs = rows.map(([t, name]) => TG.bigram.seq(vocab, t, name, T));
    const sets = [];
    const set = (k) => {
      if (!sets[k]) {
        const s = new Set();
        for (const q of seqs) for (let i = 0; i + k <= q.length - 1; i++) s.add(q.subarray(i, i + k).join(','));
        sets[k] = s;
      }
      return sets[k];
    };
    return {
      set,
      seen: (k) => set(k).size,
      // of the predictions in other rows that have k tokens before them: how many contexts were never seen here
      unseen(other, k) {
        const s = set(k);
        let miss = 0, n = 0;
        for (const [t, name] of other) {
          const q = TG.bigram.seq(vocab, t, name, T);
          for (let j = k; j < q.length; j++) { n++; if (!s.has(q.subarray(j - k, j).join(','))) miss++; }
        }
        return { miss, n };
      },
    };
  }
  function stats(c, k, V) {
    const seen = c.seen(k), total = Math.pow(V, k);
    return { k, seen, total, empty: 1 - seen / total };
  }
  TG.contexts = { counter, stats };

  if (typeof document === 'undefined') return;
  const { $, int, setup, matUpdater, RED, LINE } = TG.ui;
  const root = $('#context');
  if (!root) return;

  const S = TG.state, vocab = S.vocab, T = S.cfg.T, V = vocab.V, types = TG.DATA.types;
  const DEFAULT_K = 3;
  const cnt = counter(vocab, TG.DATA.train, T);
  const valMiss = [];
  const missAt = (k) => valMiss[k] || (valMiss[k] = cnt.unseen(TG.DATA.val, k));
  // example names from the validation split, one per type, in type order
  const examples = types.map((_, i) => TG.DATA.val.find((r) => r[0] === i)).filter(Boolean);
  const FROG = examples.findIndex((r) => types[r[0]].emoji === '🐸');
  let k = DEFAULT_K, ex = FROG;

  const slider = $('#cx-k'), kOut = $('#cx-kout'), statsEl = $('#cx-stats'), valEl = $('#cx-val'), exEl = $('#cx-ex');
  const cv = $('#cx-cv'), SZ = 220, ctx = setup(cv, SZ, SZ);

  // the whole square is the table (38^k rows); the red square's area is the share that was ever seen
  function draw(st) {
    const c = ctx, f = st.seen / st.total, side = Math.sqrt(f) * (SZ - 2);
    c.clearRect(0, 0, SZ, SZ);
    c.fillStyle = '#fff'; c.fillRect(0, 0, SZ, SZ);
    c.strokeStyle = LINE; c.lineWidth = 1; c.strokeRect(0.5, 0.5, SZ - 1, SZ - 1);
    // centred, so the ring that marks a tiny square is never clipped by the edge
    const w = Math.max(1, side), o = (SZ - w) / 2;
    c.fillStyle = RED; c.fillRect(o, o, w, w);
    if (side < 6) { // too small to find: ring it
      c.strokeStyle = RED; c.lineWidth = 1.5; c.beginPath(); c.arc(SZ / 2, SZ / 2, 10, 0, 2 * Math.PI); c.stroke();
    }
    cv.setAttribute('aria-label', `A square standing for all ${int(st.total)} possible contexts of ${k} tokens. The red square in its middle, ${(100 * f).toPrecision(3)}% of the area, is the ${int(st.seen)} contexts that appear in the training names.`);
  }

  const pct = (x) => {
    const p = 100 * x;
    return p >= 99.95 && p < 100 ? p.toFixed(p >= 99.995 ? 3 : 2) + '%' : p.toFixed(1) + '%';
  };
  function render() {
    slider.value = String(k);
    kOut.textContent = String(k);
    const st = stats(cnt, k, V), m = missAt(k);
    statsEl.textContent = '';
    const stat = (label, v, cls) => { const sp = document.createElement('span'); const b = document.createElement('b'); b.textContent = v; if (cls) b.className = cls; sp.append(label + ' ', b); statsEl.appendChild(sp); };
    stat('table rows 38' + '⁰¹²³⁴⁵⁶'[k] + ' =', int(st.total));
    stat('seen in training', int(st.seen));
    stat('empty', pct(st.empty));
    valEl.textContent = `In the ${int(TG.DATA.val.length)} validation names, ${pct(m.miss / m.n)} of the guesses that have ${k} token${k > 1 ? 's' : ''} before them follow a context never seen in training: the table has nothing to say there.`;
    draw(st);
    renderExample();
    matUp();
  }

  // one validation name, every next token marked by whether its k tokens before it were seen in training
  function renderExample() {
    const [t, name] = examples[ex], q = TG.bigram.seq(vocab, t, name, T), s = cnt.set(k);
    exEl.textContent = '';
    const h = document.createElement('div'); h.className = 'lbl';
    h.textContent = `a held-out name, read ${k} token${k > 1 ? 's' : ''} at a time:`;
    exEl.appendChild(h);
    const row = document.createElement('div'); row.className = 'tkrow';
    let unseen = 0;
    for (let j = 0; j < q.length; j++) {
      const c = document.createElement('span');
      const id = q[j], label = id === 0 ? '.' : vocab.itos[id] === ' ' ? '␣' : vocab.itos[id];
      if (j < k) c.className = 'tk ctx';
      else {
        const ok = s.has(q.subarray(j - k, j).join(','));
        if (!ok) unseen++;
        c.className = 'tk ' + (ok ? 'seen' : 'miss');
        c.title = (ok ? 'seen in training: ' : 'never seen in training: ') + Array.from(q.subarray(j - k, j), (x) => vocab.itos[x]).join('') + ' → ' + label;
      }
      const sp = document.createElement('span'); sp.className = 'tk-s'; sp.textContent = label;
      c.appendChild(sp); row.appendChild(c);
    }
    exEl.appendChild(row);
    const note = document.createElement('div'); note.className = 'small';
    const m = q.length - k;
    note.textContent = m <= 0 ? `This name is too short to have ${k} tokens before any of its next tokens.`
      : unseen ? `${unseen} of its ${m} next tokens ${unseen === 1 ? 'follows' : 'follow'} a context the training names never contain.`
        : `Every one of its ${m} next tokens follows a context the training names contain.`;
    exEl.appendChild(note);
  }

  slider.addEventListener('input', () => { k = +slider.value; render(); });
  $('#cx-next').addEventListener('click', () => { ex = (ex + 1) % examples.length; renderExample(); });
  $('#cx-reset').addEventListener('click', () => { k = DEFAULT_K; ex = FROG; render(); });

  // ---- ▦ Numbers: every k at once ----
  const matUp = matUpdater('context', () => {
    const ks = [1, 2, 3, 4, 5, 6], rows = ks.map((j) => {
      const st = stats(cnt, j, V), m = missAt(j);
      return [st.seen, st.total, 100 * st.empty, 100 * m.miss / m.n];
    });
    const cells = rows.map((r, i) => `<tr${i === k - 1 ? ' class="cur"' : ''}><th>k = ${ks[i]}</th><td>${int(r[0])}</td><td>${int(r[1])}</td><td>${pct(r[2] / 100)}</td><td>${pct(r[3] / 100)}</td></tr>`).join('');
    return `<div class="mt"><div class="mt-h">contexts by length<span class="mt-s">6 × 4</span></div><table class="mt-t"><tr><th></th><th>seen</th><th>38^k</th><th>empty</th><th>val unseen</th></tr>${cells}</table></div>` +
      `<p class="small"><b>seen</b>: distinct runs of k tokens (prompt emoji and characters) that come before some next token in the ${int(TG.DATA.train.length)} training names. <b>val unseen</b>: the share of next tokens in the validation names whose k tokens before them never appear in training. Next tokens with fewer than k tokens before them are left out.</p>`;
  });

  // ---- 🐍 Python: count the contexts with a set of tuples ----
  PYHOOKS.context = {
    inject() {
      return { vocab: vocab.itos.slice(), train: TG.DATA.train.map((r) => [r[0], r[1]]), k, js_seen: [1, 2, 3, 4, 5, 6].map((j) => cnt.seen(j)) };
    },
  };

  render();
})(globalThis.TG = globalThis.TG || {});
