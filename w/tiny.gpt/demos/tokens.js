// demos/tokens.js: §2, the tokenizer. Pick a type, type a name, see its token ids and the encoded row.
// TG.tokenView is pure (tested in Node) and never throws: it explains bad input in a friendly message.
(function (TG) {
  'use strict';

  const show = (c) => (c === ' ' ? '␣' : c);

  // -> {tokens: [{s, id, bad?}], row: Int32Array(T + 1) | null, error: null | {kind, text}}
  // kinds: 'empty', 'unknown' (not in the vocab), 'reserved' ('.' or a type emoji inside the name), 'long'
  TG.tokenView = function (vocab, typeIdx, text, T) {
    const cs = [...String(text).normalize('NFC')];
    const tokens = [{ s: vocab.itos[1 + typeIdx], id: 1 + typeIdx }];
    let error = null;
    const fail = (kind, msg) => { if (!error) error = { kind, text: msg }; };
    for (const c of cs) {
      const id = vocab.stoi.get(c);
      if (id === undefined) {
        tokens.push({ s: c, id: null, bad: true });
        const lower = c.toLowerCase();
        fail('unknown', `"${c}" isn't in the vocabulary, so it has no number. ` +
          (lower !== c && vocab.stoi.has(lower) ? 'The names are all lowercase: try "' + lower + '".' : "The names only use lowercase a to z, space, ' and -."));
      } else if (id <= vocab.nTypes) {
        tokens.push({ s: c, id, bad: true });
        fail('reserved', id === 0
          ? '"." is reserved: it is token 0, the end-of-name marker, so it can\'t appear inside a name.'
          : `${c} is a prompt token: it only goes at the start. Pick it with the emoji buttons instead.`);
      } else tokens.push({ s: c, id });
    }
    tokens.push({ s: '.', id: 0 });
    if (!cs.length) fail('empty', 'Type a name to see its tokens.');
    if (cs.length > T - 1) fail('long', `That's ${cs.length} characters. The model reads at most ${T} tokens, the emoji and ${T - 1} characters, and then predicts the end marker, so names stop at ${T - 1}.`);
    let row = null;
    if (!error) {
      try { row = TG.encodeRow(vocab, typeIdx, text, T); } catch (e) { error = { kind: 'unknown', text: "This name can't be encoded: " + e.message }; }
    }
    return { tokens, row, error };
  };

  if (typeof document === 'undefined') return;
  const { $, $$, esc, matUpdater } = TG.ui;
  const root = $('#tokens');
  if (!root) return;

  const S = TG.state, vocab = S.vocab, T = S.cfg.T, types = TG.DATA.types;
  const DEFAULT = { t: types.findIndex((x) => x.emoji === '🐸'), text: 'slender bush frog' };
  let typeIdx = DEFAULT.t, view = null;

  const pick = $('#tk-types'), input = $('#tk-in'), chipsEl = $('#tk-chips'), msg = $('#tk-msg');
  types.forEach((t, i) => {
    const b = document.createElement('button');
    b.type = 'button'; b.className = 'chip emo'; b.dataset.t = i; b.textContent = t.emoji;
    b.title = t.label; b.setAttribute('aria-label', t.label);
    b.addEventListener('click', () => { typeIdx = i; render(); });
    pick.appendChild(b);
  });

  function render() {
    for (const b of $$('button[data-t]', pick)) {
      const on = +b.dataset.t === typeIdx;
      b.classList.toggle('on', on); b.setAttribute('aria-pressed', String(on));
    }
    view = TG.tokenView(vocab, typeIdx, input.value, T);
    chipsEl.textContent = '';
    view.tokens.forEach((tk, i) => {
      const c = document.createElement('span');
      c.className = 'tk' + (tk.bad ? ' bad' : '') + (i === 0 ? ' start' : '') + (i === view.tokens.length - 1 ? ' end' : '');
      const s = document.createElement('span'); s.className = 'tk-s'; s.textContent = show(tk.s);
      const n = document.createElement('span'); n.className = 'tk-i'; n.textContent = tk.id == null ? '?' : String(tk.id);
      c.append(s, n);
      c.title = i === 0 ? 'the prompt: which type to invent' : i === view.tokens.length - 1 ? 'end of name' : tk.bad ? 'not allowed here' : 'character ' + JSON.stringify(tk.s);
      chipsEl.appendChild(c);
    });
    msg.textContent = view.error ? view.error.text : `${view.tokens.length} tokens: the prompt, ${view.tokens.length - 2} characters, the end. Padded to ${T + 1} with −1.`;
    msg.classList.toggle('warn', !!view.error);
    if (TG.challenges) TG.challenges.report('tokens', { count: view.tokens.length, ok: !view.error });
    matUp();
  }
  input.addEventListener('input', render);
  $('#tk-reset').addEventListener('click', () => { typeIdx = DEFAULT.t; input.value = DEFAULT.text; render(); });

  // ---- ▦ Numbers: the encoded row (T + 1,) and the whole vocabulary ----
  const idTable = (name, shape, labels, vals, cls) => {
    let h = `<div class="mt"><div class="mt-h">${name}<span class="mt-s">${shape}</span></div><table class="mt-t ${cls || ''}"><tr>`;
    h += labels.map((l) => `<th>${esc(l)}</th>`).join('') + '</tr><tr>';
    h += vals.map((v) => `<td${v < 0 ? ' class="pad"' : ''}>${v < 0 ? '−1' : v}</td>`).join('') + '</tr></table></div>';
    return h;
  };
  const matUp = matUpdater('tokens', () => {
    let h = '';
    if (view && view.row) {
      h += idTable('row', `(${T + 1},)`, Array.from(view.row, (_, i) => String(i)), Array.from(view.row));
      h += '<p class="small">Position 0 is the prompt, then one id per character, then 0 for the end. The rest is padding (−1): every row is the same length so a whole batch fits in one block of memory, and training skips the padding.</p>';
    } else h += '<p class="small">Fix the name above to see its row.</p>';
    h += idTable('vocabulary', `${vocab.V} tokens`, vocab.itos.map(show), vocab.itos.map((_, i) => i), 'vocab');
    h += `<p class="small">Token 0 is the end marker, 1 to ${vocab.nTypes} are the prompts, and the ${vocab.V - 1 - vocab.nTypes} characters that appear in the names follow, sorted by their Unicode code point (␣ is the space).</p>`;
    return h;
  });

  // ---- 🐍 Python: build the vocabulary and encode the same name ----
  PYHOOKS.tokens = {
    inject() {
      return {
        names: TG.DATA.train.concat(TG.DATA.val).map((r) => r[1]), types: types.map((t) => t.emoji),
        type_idx: typeIdx, name: input.value, T, js_row: view && view.row ? Array.from(view.row) : null,
      };
    },
  };

  render();
})(globalThis.TG = globalThis.TG || {});
