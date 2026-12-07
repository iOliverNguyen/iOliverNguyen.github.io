// tokenizer.js: character-level vocab, row encoding, decoding. Standalone: no TG.DATA, no DOM.
(function (TG) {
  TG.MAIN = { T: 26, d: 64, L: 2, H: 4 };

  const chars = (s) => [...String(s).normalize('NFC')];

  // ids: '.' = 0, type emoji = 1..nTypes, then name characters sorted by code point.
  TG.buildVocab = function ({ types, names }) {
    const set = new Set();
    for (const n of names) for (const c of chars(n)) set.add(c);
    set.delete('.');
    for (const t of types) set.delete(t);
    const sorted = [...set].sort((a, b) => a.codePointAt(0) - b.codePointAt(0));
    const itos = ['.', ...types, ...sorted];
    const stoi = new Map(itos.map((s, i) => [s, i]));
    return { itos, stoi, V: itos.length, nTypes: types.length, types: types.slice() };
  };

  // [start, ...chars, 0, -1 padding], length T + 1
  TG.encodeRow = function (vocab, typeIdx, name, T) {
    const cs = chars(name);
    const n = cs.length + 2;
    if (n > T + 1) throw new Error(`name "${name}" encodes to ${n} tokens, more than T+1 = ${T + 1} (T=${T})`);
    const row = new Int32Array(T + 1).fill(-1);
    row[0] = typeIdx == null ? 0 : 1 + typeIdx;
    cs.forEach((c, i) => {
      const id = vocab.stoi.get(c);
      if (id === undefined) throw new Error(`unknown character "${c}" in "${name}"`);
      if (id <= vocab.nTypes) throw new Error(`reserved character "${c}" (start/end token) in "${name}"`);
      row[1 + i] = id;
    });
    row[1 + cs.length] = 0;
    return row;
  };

  // drops start/end tokens (ids 0..nTypes)
  TG.decode = function (vocab, ids) {
    let s = '';
    for (const i of ids) if (i > vocab.nTypes) s += vocab.itos[i];
    return s;
  };
})(globalThis.TG = globalThis.TG || {});
