// demos/dataset.js: §1, the name browser. Type chips, a scrolling list of the real names, small stats.
// TG.datasetStats is pure (tested in Node); the demo below it needs the DOM, ui.js and data.js.
(function (TG) {
  'use strict';

  // per type: n (train + val), train, val, avgLen / minLen / maxLen in characters, lastWords [[word, count]] by count
  TG.datasetStats = function (data) {
    const types = data.types.map(() => ({ n: 0, train: 0, val: 0, sumLen: 0, minLen: Infinity, maxLen: 0, words: new Map() }));
    const add = (split) => (r) => {
      const t = types[r[0]], len = [...r[1]].length, w = r[1].split(' ').pop();
      t.n++; t[split]++; t.sumLen += len;
      t.minLen = Math.min(t.minLen, len); t.maxLen = Math.max(t.maxLen, len);
      t.words.set(w, (t.words.get(w) || 0) + 1);
    };
    data.train.forEach(add('train'));
    data.val.forEach(add('val'));
    return {
      total: data.train.length + data.val.length,
      types: types.map((t) => ({
        n: t.n, train: t.train, val: t.val, avgLen: t.sumLen / t.n, minLen: t.minLen, maxLen: t.maxLen,
        lastWords: [...t.words].sort((a, b) => b[1] - a[1] || (a[0] < b[0] ? -1 : 1)),
      })),
    };
  };

  if (typeof document === 'undefined') return;
  const { $, $$, int, esc, mt, meq, matUpdater } = TG.ui;
  const root = $('#dataset');
  if (!root) return;

  const D = TG.DATA, types = D.types, stats = TG.datasetStats(D);
  const DEFAULT = types.findIndex((t) => t.emoji === '🐸');
  const all = D.train.concat(D.val);
  const byType = types.map((_, i) => all.filter((r) => r[0] === i).map((r) => r[1]));
  let cur = DEFAULT, order = null, shuffles = 0;

  const chipsEl = $('#ds-types'), statsEl = $('#ds-stats'), lastEl = $('#ds-last'), listEl = $('#ds-list');
  types.forEach((t, i) => {
    const b = document.createElement('button');
    b.type = 'button'; b.className = 'chip'; b.dataset.t = i;
    b.textContent = t.emoji + ' ' + t.label;
    b.addEventListener('click', () => { cur = i; order = null; render(); });
    chipsEl.appendChild(b);
  });

  function shuffled(list) {
    const r = TG.rng(100 + shuffles), a = list.slice();
    for (let i = a.length - 1; i > 0; i--) { const j = TG.randInt(r, i + 1); [a[i], a[j]] = [a[j], a[i]]; }
    return a;
  }
  function render() {
    for (const b of $$('button[data-t]', chipsEl)) {
      const on = +b.dataset.t === cur;
      b.classList.toggle('on', on); b.setAttribute('aria-pressed', String(on));
    }
    const s = stats.types[cur], t = types[cur];
    statsEl.textContent = '';
    const stat = (label, v) => { const sp = document.createElement('span'); const b = document.createElement('b'); b.textContent = v; sp.append(label + ' ', b); statsEl.appendChild(sp); };
    stat(t.emoji + ' names', int(s.n));
    stat('average length', s.avgLen.toFixed(1));
    stat('shortest', String(s.minLen));
    stat('longest', String(s.maxLen));
    lastEl.textContent = '';
    const lab = document.createElement('span'); lab.className = 'lbl'; lab.textContent = 'most common last words';
    lastEl.appendChild(lab);
    for (const [w, c] of s.lastWords.slice(0, 4)) {
      const sp = document.createElement('span'); sp.className = 'dsword';
      const pct = Math.round(100 * c / s.n);
      const bar = document.createElement('span'); bar.className = 'dsbar'; bar.style.width = Math.max(2, pct * 0.6) + 'px';
      const txt = document.createElement('span'); txt.textContent = w + ' ' + pct + '%';
      sp.append(bar, txt); lastEl.appendChild(sp);
    }
    const names = order || byType[cur];
    listEl.textContent = '';
    const frag = document.createDocumentFragment();
    for (const n of names) { const d = document.createElement('div'); d.textContent = n; frag.appendChild(d); }
    listEl.appendChild(frag);
    listEl.scrollTop = 0;
    listEl.setAttribute('aria-label', `${int(names.length)} real ${t.label} names`);
    matUp();
  }
  $('#ds-shuffle').addEventListener('click', () => { shuffles++; order = shuffled(byType[cur]); render(); });
  $('#ds-reset').addEventListener('click', () => { cur = DEFAULT; order = null; shuffles = 0; render(); });

  // ---- ▦ Numbers: names per type and split ----
  const matUp = matUpdater('dataset', () => {
    const rows = types.map((t) => `${t.emoji} ${esc(t.label)}`);
    const counts = stats.types.map((s) => [s.train, s.val, s.n]);
    const lens = stats.types.map((s) => [s.avgLen, s.minLen, s.maxLen]);
    return meq([mt('names per type', counts, { rows, cols: ['train', 'val', 'all'], d: 0 }), mt('length in characters', lens, { rows, cols: ['average', 'min', 'max'], d: 1 })]) +
      `<p class="small">Each table is shaded against its own largest value. Lengths count every character, spaces and hyphens included. Totals: ${int(D.train.length)} training names, ${int(D.val.length)} held out for validation, ${int(stats.total)} in all.</p>`;
  });

  // ---- 🐍 Python: the same counts from the raw list ----
  PYHOOKS.dataset = {
    inject() {
      return { names: all.map((r) => [r[0], r[1]]), types: types.map((t) => t.emoji), n_train: D.train.length, selected: cur };
    },
  };

  render();
})(globalThis.TG = globalThis.TG || {});
