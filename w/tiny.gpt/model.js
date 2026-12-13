// model.js: CPU forward pass of the tiny GPT (sampling, attention maps, visualisations).
// Matches _ref/ref.py to 1e-4. Pure functions: no DOM, no TG.DATA, no page state.
// Needs kit.js (rng/gauss), tokenizer.js (MAIN) and safetensors.js (st) loaded first.
(function (TG) {
  const exp = Math.exp;
  // gelu_tanh(v) = v * sigmoid(2c(v + 0.044715 v^3)), c = sqrt(2/pi): same function, one exp instead of tanh.
  const GELU_C = Math.sqrt(2 / Math.PI);

  TG.cfgFor = function (vocab, base) {
    base = base || TG.MAIN;
    return { V: vocab.V, T: base.T, d: base.d, L: base.L, H: base.H, nTypes: vocab.nTypes };
  };

  // Tensor names and shapes in DESIGN §7.3 order (GPT-2 names, weights stored [in, out]).
  TG.layout = function (cfg) {
    const { V, T, d, L } = cfg;
    const s = [{ name: 'wte.weight', shape: [V, d] }, { name: 'wpe.weight', shape: [T, d] }];
    for (let i = 0; i < L; i++) {
      const p = 'h.' + i + '.';
      s.push(
        { name: p + 'ln_1.weight', shape: [d] }, { name: p + 'ln_1.bias', shape: [d] },
        { name: p + 'attn.c_attn.weight', shape: [d, 3 * d] }, { name: p + 'attn.c_attn.bias', shape: [3 * d] },
        { name: p + 'attn.c_proj.weight', shape: [d, d] }, { name: p + 'attn.c_proj.bias', shape: [d] },
        { name: p + 'ln_2.weight', shape: [d] }, { name: p + 'ln_2.bias', shape: [d] },
        { name: p + 'mlp.c_fc.weight', shape: [d, 4 * d] }, { name: p + 'mlp.c_fc.bias', shape: [4 * d] },
        { name: p + 'mlp.c_proj.weight', shape: [4 * d, d] }, { name: p + 'mlp.c_proj.bias', shape: [d] });
    }
    s.push({ name: 'ln_f.weight', shape: [d] }, { name: 'ln_f.bias', shape: [d] },
      { name: 'lm_head.weight', shape: [d, V] }, { name: 'lm_head.bias', shape: [V] });
    return s;
  };

  const count = (shape) => shape.reduce((a, b) => a * b, 1);

  TG.initParams = function (cfg, seed) {
    const r = TG.rng(seed);
    const std = 0.02, projStd = 0.02 / Math.sqrt(2 * cfg.L);
    const P = {};
    for (const { name, shape } of TG.layout(cfg)) {
      const a = new Float32Array(count(shape));
      if (name.endsWith('c_proj.weight')) for (let i = 0; i < a.length; i++) a[i] = TG.gauss(r) * projStd;
      else if (name.startsWith('ln_') || name.indexOf('.ln_') >= 0) { if (name.endsWith('.weight')) a.fill(1); }
      else if (name.endsWith('.bias')) { /* zeros */ }
      else for (let i = 0; i < a.length; i++) a[i] = TG.gauss(r) * std;
      P[name] = a;
    }
    return P;
  };

  // Number of consecutive layers h.0.., h.1.. present under prefix.
  function countLayers(tensors, prefix) {
    let n = 0;
    while (tensors[prefix + 'h.' + n + '.ln_1.weight']) n++;
    return n;
  }

  // True if any tensor named prefix + h.{i}. exists for i >= L.
  function hasExtraLayer(tensors, prefix, L) {
    const re = /^h\.(\d+)\./;
    for (const k of Object.keys(tensors)) {
      if (k.indexOf(prefix) !== 0) continue;
      const m = re.exec(k.slice(prefix.length));
      if (m && +m[1] >= L) return +m[1];
    }
    return -1;
  }

  // decoded: TG.st.decode output. Takes tensors named prefix + name; keys of the result have no prefix.
  // Without cfg the tensors must match TG.MAIN (T, d, L inferred from wpe / h.{i} and compared);
  // H appears in no tensor shape, so any other model must pass its cfg.
  TG.paramsFromSt = function (decoded, prefix, cfg) {
    prefix = prefix || '';
    const tensors = decoded.tensors;
    if (!cfg) {
      const w = tensors[prefix + 'wte.weight'], pe = tensors[prefix + 'wpe.weight'];
      if (!w) throw new Error('model: missing tensor "' + prefix + 'wte.weight"');
      if (!pe) throw new Error('model: missing tensor "' + prefix + 'wpe.weight"');
      const M = TG.MAIN, L = countLayers(tensors, prefix);
      if (pe.shape[0] !== M.T || pe.shape[1] !== M.d || L !== M.L)
        throw new Error('model: tensors have T=' + pe.shape[0] + ', d=' + pe.shape[1] + ', L=' + L +
          ' but TG.MAIN is T=' + M.T + ', d=' + M.d + ', L=' + M.L + '; H cannot be inferred, pass a cfg');
      cfg = { V: w.shape[0], T: M.T, d: M.d, L: M.L, H: M.H, nTypes: 0 }; // nTypes is unused here
    }
    const P = {};
    for (const { name, shape } of TG.layout(cfg)) {
      const t = tensors[prefix + name];
      if (!t) throw new Error('model: missing tensor "' + prefix + name + '"');
      if (t.shape.length !== shape.length || t.shape.some((v, i) => v !== shape[i]))
        throw new Error('model: tensor "' + prefix + name + '" has shape [' + t.shape + '], expected [' + shape + ']');
      P[name] = t.data instanceof Float32Array || Object.prototype.toString.call(t.data) === '[object Float32Array]'
        ? t.data : Float32Array.from(t.data);
    }
    return P;
  };

  const ACC = new Float64Array(1024);
  // out[t x n] = x[t x k] . W[k x n] + b   (n <= 1024; float64 accumulator, rounds once;
  // eight weight rows per pass over the accumulator)
  function linear(out, x, W, b, t, k, n) {
    if (n > ACC.length) throw new Error('linear: n too large');
    const acc = ACC, k8 = k - (k % 8);
    for (let i = 0; i < t; i++) {
      const xo = i * k, oo = i * n;
      for (let j = 0; j < n; j++) acc[j] = b[j];
      let p = 0;
      for (; p < k8; p += 8) {
        const x0 = x[xo + p], x1 = x[xo + p + 1], x2 = x[xo + p + 2], x3 = x[xo + p + 3];
        const x4 = x[xo + p + 4], x5 = x[xo + p + 5], x6 = x[xo + p + 6], x7 = x[xo + p + 7];
        const w0 = p * n, w1 = w0 + n, w2 = w1 + n, w3 = w2 + n, w4 = w3 + n, w5 = w4 + n, w6 = w5 + n, w7 = w6 + n;
        for (let j = 0; j < n; j++) {
          acc[j] += x0 * W[w0 + j] + x1 * W[w1 + j] + x2 * W[w2 + j] + x3 * W[w3 + j] +
            x4 * W[w4 + j] + x5 * W[w5 + j] + x6 * W[w6 + j] + x7 * W[w7 + j];
        }
      }
      for (; p < k; p++) {
        const xv = x[xo + p], wo = p * n;
        for (let j = 0; j < n; j++) acc[j] += xv * W[wo + j];
      }
      for (let j = 0; j < n; j++) out[oo + j] = acc[j];
    }
  }

  function gelu(a) {
    const n = a.length;
    for (let i = 0; i < n; i++) {
      const v = a[i];
      a[i] = v / (1 + exp(-2 * GELU_C * (v + 0.044715 * v * v * v)));
    }
  }

  function layerNorm(out, x, w, b, t, d) {
    for (let i = 0; i < t; i++) {
      const o = i * d;
      let m = 0;
      for (let j = 0; j < d; j++) m += x[o + j];
      m /= d;
      let v = 0;
      for (let j = 0; j < d; j++) { const c = x[o + j] - m; v += c * c; }
      const inv = 1 / Math.sqrt(v / d + 1e-5);
      for (let j = 0; j < d; j++) out[o + j] = (x[o + j] - m) * inv * w[j] + b[j];
    }
  }

  TG.forward = function (P, cfg, ids, opts) {
    const capture = !!(opts && opts.capture);
    const { V, d, L, H } = cfg;
    const t = ids.length, hs = d / H, scale = 1 / Math.sqrt(hs);
    if (t < 1 || t > cfg.T) throw new Error('forward: context length ' + t + ' not in 1..' + cfg.T);
    const x = new Float32Array(t * d), h = new Float32Array(t * d), qkv = new Float32Array(t * 3 * d);
    const y = new Float32Array(t * d), tmp = new Float32Array(t * d), ff = new Float32Array(t * 4 * d);
    const sc = new Float32Array(t);
    const wte = P['wte.weight'], wpe = P['wpe.weight'];
    for (let i = 0; i < t; i++) {
      const id = ids[i];
      if (!(id >= 0 && id < V)) throw new Error('forward: bad token id ' + id);
      for (let j = 0; j < d; j++) x[i * d + j] = wte[id * d + j] + wpe[i * d + j];
    }
    const attn = capture ? [] : null, resid = capture ? [x.slice()] : null;
    for (let l = 0; l < L; l++) {
      const p = 'h.' + l + '.';
      layerNorm(h, x, P[p + 'ln_1.weight'], P[p + 'ln_1.bias'], t, d);
      linear(qkv, h, P[p + 'attn.c_attn.weight'], P[p + 'attn.c_attn.bias'], t, d, 3 * d);
      const maps = capture ? [] : null;
      if (capture) attn.push(maps);
      for (let hd = 0; hd < H; hd++) {
        const qo = hd * hs, ko = d + hd * hs, vo = 2 * d + hd * hs;
        const A = capture ? new Float32Array(t * t) : null;
        for (let i = 0; i < t; i++) {
          const qi = i * 3 * d + qo, yi = i * d + hd * hs;
          let mx = -Infinity;
          for (let j = 0; j <= i; j++) {
            const kj = j * 3 * d + ko;
            let s = 0;
            for (let e = 0; e < hs; e++) s += qkv[qi + e] * qkv[kj + e];
            s *= scale;
            sc[j] = s;
            if (s > mx) mx = s;
          }
          let sum = 0;
          for (let j = 0; j <= i; j++) { const e = exp(sc[j] - mx); sc[j] = e; sum += e; }
          const inv = 1 / sum;
          for (let e = 0; e < hs; e++) y[yi + e] = 0;
          for (let j = 0; j <= i; j++) {
            const a = sc[j] * inv, vj = j * 3 * d + vo;
            if (capture) A[i * t + j] = a;
            for (let e = 0; e < hs; e++) y[yi + e] += a * qkv[vj + e];
          }
        }
        if (capture) maps.push(A);
      }
      linear(tmp, y, P[p + 'attn.c_proj.weight'], P[p + 'attn.c_proj.bias'], t, d, d);
      for (let i = 0; i < t * d; i++) x[i] += tmp[i];
      if (capture) resid.push(x.slice());
      layerNorm(h, x, P[p + 'ln_2.weight'], P[p + 'ln_2.bias'], t, d);
      linear(ff, h, P[p + 'mlp.c_fc.weight'], P[p + 'mlp.c_fc.bias'], t, d, 4 * d);
      gelu(ff);
      linear(tmp, ff, P[p + 'mlp.c_proj.weight'], P[p + 'mlp.c_proj.bias'], t, 4 * d, d);
      for (let i = 0; i < t * d; i++) x[i] += tmp[i];
      if (capture) resid.push(x.slice());
    }
    layerNorm(h, x, P['ln_f.weight'], P['ln_f.bias'], t, d);
    const logits = new Float32Array(t * V);
    linear(logits, h, P['lm_head.weight'], P['lm_head.bias'], t, d, V);
    const out = { logits };
    if (capture) { out.attn = attn; out.resid = resid; }
    return out;
  };

  // Temperature softmax over one row of logits (at offset o), type tokens masked to -inf.
  function maskedProbs(logits, o, cfg, temp) {
    const V = cfg.V, p = new Float32Array(V);
    let mx = -Infinity;
    for (let i = 0; i < V; i++) {
      if (i >= 1 && i <= cfg.nTypes) continue;
      const v = logits[o + i] / temp;
      if (v > mx) mx = v;
    }
    let sum = 0;
    for (let i = 0; i < V; i++) {
      if (i >= 1 && i <= cfg.nTypes) continue;
      const e = exp(logits[o + i] / temp - mx);
      p[i] = e; sum += e;
    }
    for (let i = 0; i < V; i++) p[i] /= sum;
    return p;
  }

  // Probabilities for the token after `ids` (last position), type tokens masked, temperature applied.
  TG.nextProbs = function (P, cfg, ids, temp) {
    temp = temp == null ? 0.8 : temp;
    const { logits } = TG.forward(P, cfg, ids);
    return maskedProbs(logits, (ids.length - 1) * cfg.V, cfg, temp);
  };

  // Incremental decoder with a K/V cache: feed one token at a time, get that position's logits.
  // Same arithmetic as forward(), O(t) per step instead of O(t^2); used by sample().
  function makeDecoder(P, cfg) {
    const { V, T, d, L, H } = cfg, hs = d / H, scale = 1 / Math.sqrt(hs);
    const K = [], Vc = [];
    for (let l = 0; l < L; l++) { K.push(new Float32Array(T * d)); Vc.push(new Float32Array(T * d)); }
    const x = new Float32Array(d), h = new Float32Array(d), qkv = new Float32Array(3 * d), y = new Float32Array(d);
    const tmp = new Float32Array(d), ff = new Float32Array(4 * d), sc = new Float32Array(T), logits = new Float32Array(V);
    return function step(id, pos) {
      for (let j = 0; j < d; j++) x[j] = P['wte.weight'][id * d + j] + P['wpe.weight'][pos * d + j];
      for (let l = 0; l < L; l++) {
        const p = 'h.' + l + '.';
        layerNorm(h, x, P[p + 'ln_1.weight'], P[p + 'ln_1.bias'], 1, d);
        linear(qkv, h, P[p + 'attn.c_attn.weight'], P[p + 'attn.c_attn.bias'], 1, d, 3 * d);
        K[l].set(qkv.subarray(d, 2 * d), pos * d);
        Vc[l].set(qkv.subarray(2 * d, 3 * d), pos * d);
        for (let hd = 0; hd < H; hd++) {
          const o = hd * hs, Kl = K[l], Vl = Vc[l];
          let mx = -Infinity;
          for (let j = 0; j <= pos; j++) {
            const kj = j * d + o;
            let s = 0;
            for (let e = 0; e < hs; e++) s += qkv[o + e] * Kl[kj + e];
            s *= scale;
            sc[j] = s;
            if (s > mx) mx = s;
          }
          let sum = 0;
          for (let j = 0; j <= pos; j++) { const e = exp(sc[j] - mx); sc[j] = e; sum += e; }
          for (let e = 0; e < hs; e++) y[o + e] = 0;
          for (let j = 0; j <= pos; j++) {
            const a = sc[j] / sum, vj = j * d + o;
            for (let e = 0; e < hs; e++) y[o + e] += a * Vl[vj + e];
          }
        }
        linear(tmp, y, P[p + 'attn.c_proj.weight'], P[p + 'attn.c_proj.bias'], 1, d, d);
        for (let j = 0; j < d; j++) x[j] += tmp[j];
        layerNorm(h, x, P[p + 'ln_2.weight'], P[p + 'ln_2.bias'], 1, d);
        linear(ff, h, P[p + 'mlp.c_fc.weight'], P[p + 'mlp.c_fc.bias'], 1, d, 4 * d);
        gelu(ff);
        linear(tmp, ff, P[p + 'mlp.c_proj.weight'], P[p + 'mlp.c_proj.bias'], 1, 4 * d, d);
        for (let j = 0; j < d; j++) x[j] += tmp[j];
      }
      layerNorm(h, x, P['ln_f.weight'], P['ln_f.bias'], 1, d);
      linear(logits, h, P['lm_head.weight'], P['lm_head.bias'], 1, d, V);
      return logits;
    };
  }

  // Generate one name: start token for typeIdx (null = untyped start id 0), optional prefix string.
  TG.sample = function (P, cfg, vocab, typeIdx, opts) {
    opts = opts || {};
    const temp = opts.temp == null ? 0.8 : opts.temp;
    const r = opts.r || Math.random;
    const ids = [typeIdx == null ? 0 : 1 + typeIdx];
    for (const c of String(opts.prefix || '').normalize('NFC')) {
      const id = vocab.stoi.get(c);
      if (id === undefined || id <= vocab.nTypes) throw new Error('sample: bad prefix character "' + c + '"');
      ids.push(id);
    }
    if (ids.length > cfg.T) throw new Error('sample: prefix too long');
    const step = makeDecoder(P, cfg);
    let logits = null;
    for (let i = 0; i < ids.length; i++) logits = step(ids[i], i);
    while (ids.length < cfg.T) {
      const p = maskedProbs(logits, 0, cfg, temp);
      let u = r(), pick = -1, last = 0;
      for (let i = 0; i < p.length; i++) {
        if (p[i] === 0) continue;
        last = i;
        u -= p[i];
        if (u < 0) { pick = i; break; }
      }
      if (pick < 0) pick = last;
      if (pick === 0) break;
      ids.push(pick);
      if (ids.length < cfg.T) logits = step(pick, ids.length - 1);
    }
    return TG.decode(vocab, ids);
  };

  // Sum of -log p over valid targets (row[1:] != -1) and their count, for one row.
  function rowNll(P, cfg, row) {
    const V = cfg.V;
    let n = 0;
    for (let i = 1; i < row.length && n < cfg.T; i++) { if (row[i] < 0) break; n++; }
    if (n === 0) return { sum: 0, n: 0 };
    // causality: positions past the last valid target cannot affect scored ones, so truncate.
    const ids = new Array(n);
    for (let i = 0; i < n; i++) ids[i] = row[i] < 0 ? 0 : row[i];
    const { logits } = TG.forward(P, cfg, ids);
    let sum = 0;
    for (let i = 0; i < n; i++) {
      const o = i * V;
      let mx = -Infinity;
      for (let j = 0; j < V; j++) if (logits[o + j] > mx) mx = logits[o + j];
      let z = 0;
      for (let j = 0; j < V; j++) z += exp(logits[o + j] - mx);
      sum += Math.log(z) + mx - logits[o + row[i + 1]];
    }
    return { sum, n };
  }

  // Mean loss of one row over its valid targets.
  TG.rowLoss = function (P, cfg, row) {
    const { sum, n } = rowNll(P, cfg, row);
    return n ? sum / n : 0;
  };

  // One mean over all valid targets in all rows (matches the reference's batch loss).
  TG.batchLoss = function (P, cfg, rows) {
    let sum = 0, n = 0;
    for (const row of rows) { const r = rowNll(P, cfg, row); sum += r.sum; n += r.n; }
    return n ? sum / n : 0;
  };

  // bytes: safetensors file whose __metadata__ has vocab (JSON itos), config (JSON), types (JSON).
  TG.loadModel = function (bytes) {
    const dec = TG.st.decode(bytes);
    const m = dec.metadata || {};
    for (const k of ['vocab', 'config', 'types'])
      if (typeof m[k] !== 'string') throw new Error('loadModel: __metadata__ is missing "' + k + '"');
    const itos = JSON.parse(m.vocab), c = JSON.parse(m.config), types = JSON.parse(m.types);
    for (const k of ['T', 'd', 'L', 'H'])
      if (!Number.isInteger(c[k]) || c[k] <= 0) throw new Error('loadModel: config.' + k + ' must be a positive integer, got ' + JSON.stringify(c[k]));
    if (c.d % c.H !== 0) throw new Error('loadModel: config.d (' + c.d + ') is not divisible by config.H (' + c.H + ')');
    if (c.V !== undefined && c.V !== itos.length) throw new Error('loadModel: config.V (' + c.V + ') disagrees with vocab length (' + itos.length + ')');
    const pe = dec.tensors['wpe.weight'];
    if (!pe) throw new Error('loadModel: missing tensor "wpe.weight"');
    if (pe.shape[0] !== c.T || pe.shape[1] !== c.d)
      throw new Error('loadModel: wpe.weight shape [' + pe.shape + '] disagrees with config T=' + c.T + ', d=' + c.d);
    const extra = hasExtraLayer(dec.tensors, '', c.L);
    if (extra >= 0) throw new Error('loadModel: tensors for layer h.' + extra + ' present but config.L = ' + c.L);
    const stoi = new Map(itos.map((s, i) => [s, i]));
    const vocab = { itos, stoi, V: itos.length, nTypes: types.length, types: types.slice() };
    const cfg = { V: itos.length, T: c.T, d: c.d, L: c.L, H: c.H, nTypes: types.length };
    return { params: TG.paramsFromSt(dec, '', cfg), cfg, vocab };
  };
})(globalThis.TG = globalThis.TG || {});
