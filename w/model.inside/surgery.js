// surgery.js: edits on a copy of the tiny model's params (GPT-2 tensor names, weights stored [in, out]).
// Every function returns a NEW params object; the original is never touched.
(function (MI) {
  const copy = (P) => { const o = {}; for (const k in P) o[k] = P[k]; return o; }; // shallow: tensors replaced when edited

  // Head h of layer l writes its 16 outputs into rows h*hs..(h+1)*hs of attn.c_proj.weight [d, d]:
  // zeroing those rows removes exactly that head's contribution.
  function zeroHead(P, cfg, l, h) {
    const o = copy(P), name = 'h.' + l + '.attn.c_proj.weight', hs = cfg.d / cfg.H, W = P[name].slice();
    for (let r = h * hs; r < (h + 1) * hs; r++) W.fill(0, r * cfg.d, (r + 1) * cfg.d);
    o[name] = W;
    return o;
  }
  // zero a whole sub-block's output: attention (attn.c_proj) or MLP (mlp.c_proj), weight and bias
  function zeroBlock(P, l, which) {
    const o = copy(P), p = 'h.' + l + '.' + (which === 'attn' ? 'attn' : 'mlp') + '.c_proj.';
    o[p + 'weight'] = new Float32Array(P[p + 'weight'].length);
    o[p + 'bias'] = new Float32Array(P[p + 'bias'].length);
    return o;
  }
  function zeroTensor(P, name) { const o = copy(P); o[name] = new Float32Array(P[name].length); return o; }
  // add Gaussian noise of std sigma × (that tensor's own std), so big and small tensors are hurt alike
  function noise(P, sigma, seed, only) {
    const o = copy(P), r = rng(seed || 1);
    for (const k in P) {
      if (only && only !== k) continue;
      const a = P[k], b = new Float32Array(a.length);
      let m = 0, s = 0;
      for (const v of a) m += v;
      m /= a.length;
      for (const v of a) s += (v - m) * (v - m);
      const sd = Math.sqrt(s / a.length) || 1e-3;
      for (let i = 0; i < a.length; i++) b[i] = a[i] + gauss(r) * sigma * sd;
      o[k] = b;
    }
    return o;
  }
  function swapRows(P, name, width, i, j) {
    const o = copy(P), W = P[name].slice();
    const a = W.slice(i * width, (i + 1) * width);
    W.copyWithin(i * width, j * width, (j + 1) * width);
    W.set(a, j * width);
    o[name] = W;
    return o;
  }
  // rename every h.a.* tensor to h.b.* and back
  function swapLayers(P, a, b) {
    const o = copy(P), pa = 'h.' + a + '.', pb = 'h.' + b + '.';
    for (const k in P) {
      if (k.startsWith(pa)) o[pb + k.slice(pa.length)] = P[k];
      else if (k.startsWith(pb)) o[pa + k.slice(pb.length)] = P[k];
    }
    return o;
  }

  function rng(seed) {
    return function () {
      seed |= 0; seed = (seed + 0x6D2B79F5) | 0;
      let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }
  function gauss(r) { let u = 0; while (!u) u = r(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * r()); }

  MI.surgery = { zeroHead, zeroBlock, zeroTensor, noise, swapRows, swapLayers };
})(globalThis.MI = globalThis.MI || {});
