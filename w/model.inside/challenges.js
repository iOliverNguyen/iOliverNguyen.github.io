// challenges.js: the 🎯 challenge for each demo. Checks read live demo state; nothing is hard-coded to one model,
// so a reader's own frog-namer is judged by what IT does (thresholds were measured first, see _ref/measure.txt).
(() => {
  const f32bytes = (w, b) => { const v = new DataView(new ArrayBuffer(8)); v.setFloat32(0, w, true); v.setFloat32(4, b, true); return [...new Uint8Array(v.buffer)]; };
  const ORIGINAL = f32bytes(0.48, 0.3);

  // 1 · bytes
  CH.register({
    id: 'flip', demo: '#line', kind: 'live', topic: 'line',
    goal: 'Starting from <b>↺ original</b>, turn the line <b>downhill</b> (a negative <b>w</b>) by changing <b>exactly one byte</b>.',
    hint: 'The sign is the very first bit of the number. In little-endian order, which of w\'s 4 bytes holds the first bit?',
    win: 'one byte, one bit: the top bit of w\'s last byte is its sign.',
    test: s => {
      const diff = s.bytes.filter((v, i) => v !== ORIGINAL[i]).length;
      if (s.w < 0 && diff === 1) return true;
      if (s.w < 0) return `downhill, but ${diff} bytes changed: press ↺ original and try with one`;
      return null;
    },
  });

  // 2 · floats
  CH.register({
    id: 'tiny', demo: '#float', kind: 'live', topic: 'float',
    goal: 'Find a <b>positive</b> number that <b>f16</b> stores as exactly <b>0</b>, but <b>bf16</b> keeps.',
    hint: 'f16 has only 5 exponent bits. How small can 2 to a negative power get with 5 bits? Try typing something like 1e-9.',
    win: 'f16 bottoms out near 6 × 10⁻⁸; bf16 has f32\'s exponent, so it reaches about 10⁻³⁸.',
    test: s => (s.x > 0 && isFinite(s.x) && MI.quant.toF16(s.x) === 0 && MI.quant.toBF16(s.x) > 0 ? true : null),
  });

  // 3 · the file
  CH.register({
    id: 'offset', demo: '#file', kind: 'answer',
    goal: 'At which byte of the file does <code>lm_head.weight</code> start? Read it off the header, then type it in.',
    hint: 'Its <code>data_offsets</code> count from the start of the body, and the body starts after the 8-byte length and the header.',
    answer: v => {
      const h = frogTensors(), t = h.tensors.find(x => x.name === 'lm_head.weight'), want = h.dataStart + t.start, got = +String(v).replace(/[,_\s]/g, '');
      if (!isFinite(got) || v === '') return { ok: false, text: 'type a byte number' };
      if (got === want) return { ok: true, text: `byte ${nfmt(want)} = 8 + ${nfmt(h.headerLen)} + ${nfmt(t.start)}.` };
      if (got === t.start) return { ok: false, text: 'that is where it starts in the body. Where does the body start?' };
      return { ok: false, text: 'not quite: click lm_head.weight in the header to see its bytes highlighted' };
    },
  });

  // 4 · tensors
  CH.register({
    id: 'biggest', demo: '#tensors', kind: 'predict',
    goal: 'Before you click anything: which holds more numbers?',
    choices: ['the embeddings (wte + wpe)', 'one layer\'s MLP'],
    reveal: (i, done) => {
      const S = APP.S, n = name => S.P[name].length;
      const emb = n('wte.weight') + n('wpe.weight');
      const mlp = ['mlp.c_fc.weight', 'mlp.c_fc.bias', 'mlp.c_proj.weight', 'mlp.c_proj.bias'].reduce((s, k) => s + n('h.0.' + k), 0);
      done({ ok: (mlp > emb) === (i === 1), text: `the embeddings hold ${nfmt(emb)} numbers, one layer's MLP ${nfmt(mlp)}. With only ${S.cfg.V} tokens, the vocabulary is cheap here; with Llama's 128,256 it is not.` });
    },
  });

  // 5 · config
  CH.register({
    id: 'worse', demo: '#config', kind: 'predict',
    goal: 'Predict, then we measure: which hurts the names more?',
    choices: ['running the two layers in swapped order', 'cutting the queries into 2 heads instead of 4'],
    reveal: (i, done) => {
      const S = APP.S, c = S.cfg;
      if (c.L < 2) return done({ ok: false, text: 'this model has only one layer, so there is nothing to swap.' });
      const h2 = c.H === 2 ? 1 : 2, got = {};
      const fin = () => {
        if (got.swap == null || got.heads == null) return;
        const swapWorse = got.swap > got.heads;
        done({ ok: swapWorse === (i === 0), text: `the loss is ${got.swap.toFixed(2)} with the layers swapped and ${got.heads.toFixed(2)} with ${h2} heads${swapWorse ? '. Each layer was trained to read what the layer before it writes.' : '.'}` });
      };
      APP.lossAsync(MI.surgery.swapLayers(S.P, 0, 1), c, `cfg:${c.H}:${c.L}:true`, v => { got.swap = v; fin(); });
      APP.lossAsync(S.P, Object.assign({}, c, { H: h2 }), `cfg:${h2}:${c.L}:false`, v => { got.heads = v; fin(); });
    },
  });

  // 6 · surgery: wreck it, and the gentlest cut
  const cutName = c => { const [k, a, b] = c.split(':'); return k === 'head' ? `layer ${a} head ${b}` : k === 'wpe' ? 'forgetting positions' : `layer ${a} ${k === 'mlp' ? 'MLP' : 'attention'}`; };
  CH.register({
    id: 'wreck', demo: '#surgery', kind: 'live', topic: 'sx',
    goal: 'Wreck it with <b>one cut</b> (no noise, no swap): get the loss above <b>3</b>.',
    hint: 'Earlier parts feed everything after them. Try the first layer.',
    test: s => {
      if (s.cuts.length !== 1 || s.sigma || s.py || s.cuts[0] === 'swap') return null;
      return s.loss > 3 ? { ok: true, text: `${cutName(s.cuts[0])} alone: loss ${s.loss.toFixed(2)}.` } : `loss ${s.loss.toFixed(2)}: it survives that one`;
    },
  });
  let gentleRun = 0;
  CH.register({
    id: 'gentle', demo: '#surgery', kind: 'live', topic: 'sx',
    goal: 'Now the opposite: find the <b>single cut that hurts least</b> (the smallest loss of all the heads, blocks and positions).',
    hint: 'Look at the second layer\'s heads.',
    test: (s, d) => {
      const run = ++gentleRun;
      if (s.cuts.length !== 1 || s.sigma || s.py || s.cuts[0] === 'swap') return null;
      const all = SURGERY.singles(), got = {}, mine = cutName(s.cuts[0]), loss = s.loss;
      let left = all.length;
      CH.status(d, `${mine}: loss ${loss.toFixed(3)} · comparing with the other ${all.length - 1} cuts…`);
      all.forEach(c => SURGERY.lossOfSingle(c, v => {
        got[c] = v;
        if (--left || run !== gentleRun) return;   // a newer cut was made meanwhile
        const better = all.filter(c2 => got[c2] < loss - 1e-9).length;
        if (!better) CH.solve(d, `${mine}: loss ${loss.toFixed(3)} is the cheapest part to lose. Some parts matter far less than others.`);
        else CH.status(d, `${mine}: loss ${loss.toFixed(3)}. ${better} cut${better > 1 ? 's hurt' : ' hurts'} even less.`);
      }));
      return null;
    },
  });

  // 6 · surgery: make 🌾 grow trees
  let judge = null;
  CH.register({
    id: 'trees', demo: '#surgery', kind: 'live', topic: 'sx',
    goal: 'Make <b>🌾</b> grow <b>trees</b>: get at least half of the 🌾 names to look like tree names.',
    hint: 'The prompt is one row of <code>wte</code>. Which two rows would you swap?',
    test: s => {
      const g = APP.types().indexOf('🌾'), t = TG.DATA.types.findIndex(x => x.emoji === '🌳');
      if (g < 0 || t < 0 || !s.cuts.includes('swap')) return null;
      const S = APP.S, r = TG.rng(11);
      judge = judge || TG.judge.build(TG.DATA.types.map((_, i) => TG.DATA.train.filter(([k]) => k === i).map(([, n]) => n)));
      const names = Array.from({ length: 30 }, () => TG.sample(s.P, S.cfg, S.vocab, g, { r, temp: 0.8 }));
      const share = names.filter(n => judge.classify(n) === t).length / names.length;
      if (share >= 0.5) return { ok: true, text: `${Math.round(share * 100)}% of 🌾 names now look like trees, e.g. "${names.find(n => judge.classify(n) === t)}".` };
      return `${Math.round(share * 100)}% of 🌾 names look like trees`;
    },
  });

  // 7 · quantization
  CH.register({
    id: 'bits', demo: '#quant', kind: 'live', topic: 'q',
    goal: 'Pick the <b>fewest bits</b> that keep the held-out loss within <b>0.15</b> of f32.',
    hint: 'Wait for the "every format" chart to fill in, then read it.',
    test: s => {
      const base = s.results.f32;
      if (!base || Object.keys(s.results).length < s.F.length) return s.fi > 2 ? 'measuring every format first…' : null;
      const ok = s.F.filter(f => s.results[f.id] && s.results[f.id].loss <= base.loss + 0.15);
      const best = ok.reduce((a, f) => (f.bpw < a.bpw ? f : a), ok[0]), mine = s.F[s.fi], r = s.results[mine.id];
      if (mine.id === best.id) return { ok: true, text: `${mine.label}: loss ${r.loss.toFixed(3)} vs ${base.loss.toFixed(3)} at ${mine.bpw} bits per weight, ${(32 / mine.bpw).toFixed(1)}× smaller.` };
      if (s.fi === 0) return null;
      return r.loss > base.loss + 0.15 ? `${mine.label} goes too far: loss ${r.loss.toFixed(3)}` : `${mine.label} is within 0.15, but you can go lower`;
    },
  });

  // 8 · X-ray
  CH.register({
    id: 'giant', demo: '#xray', kind: 'live', topic: 'xray',
    goal: 'In <b>Llama 3.1 8B</b>, click a single tensor that holds more than <b>1,000×</b> as many numbers as the whole frog-namer.',
    hint: 'Not inside a layer. Think about what grows with a 128,256-token vocabulary.',
    test: s => {
      if (!/^llama-3\.1-8b/.test(s.A) || !s.sel) return null;
      const frog = XR.get('frog').an.params, k = s.sel.elements / frog;
      if (k > 1000) return { ok: true, text: `${s.sel.name}: ${fmtCount(s.sel.elements)} numbers, ${nfmt(k)}× the frog-namer.` };
      return `${s.sel.name} is "only" ${k >= 10 ? nfmt(k) : k.toFixed(1)}× the frog-namer`;
    },
  });

  // 9 · size and speed
  CH.register({
    id: 'mine', demo: '#calc', kind: 'live', topic: 'calc',
    goal: 'Set the calculator to your own machine, then click the <b>biggest model</b> (most parameters) that fits and runs at <b>10 tokens/s or more</b>.',
    hint: 'Try a smaller number format too: 4-bit models are smaller and faster.',
    test: s => {
      if (!s.picked) return null;
      const ok = s.rows.filter(r => r.fits !== 'no' && r.tps >= 10);
      if (!ok.length) return 'nothing reaches 10 tokens/s with these settings';
      const best = ok.reduce((a, r) => (r.params > a.params ? r : a), ok[0]);
      const p = s.rows.find(r => r.id === s.picked);
      if (p.id === best.id) return { ok: true, text: `${p.label}, at up to ${nfmt(Math.round(p.tps))} tokens/s on ${s.bw} GB/s.` };
      if (p.fits === 'no' || p.tps < 10) return `${p.label} ${p.fits === 'no' ? "doesn't fit" : 'is under 10 tokens/s'} here`;
      return `${p.label} works; is there a bigger one?`;
    },
  });
})();
