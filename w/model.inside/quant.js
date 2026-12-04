// quant.js: real number-format squeezing for the tiny model, in plain JS.
// f16 / bf16 rounding, and block quantization in the spirit of llama.cpp's Q8_0 / Q4_0:
// blocks of 32 weights share one scale; each weight becomes a small signed integer.
(function (MI) {
  const f32 = new Float32Array(1), u32 = new Uint32Array(f32.buffer);

  // round to the nearest IEEE half (f16) and back: 1 sign, 5 exponent, 10 mantissa bits
  function toF16(x) {
    if (!isFinite(x) || x === 0) return x;
    const a = Math.abs(x);
    if (a >= 65520) return Math.sign(x) * Infinity;
    const e = Math.max(Math.floor(Math.log2(a)), -14); // subnormals below 2^-14
    const step = Math.pow(2, e - 10);
    return Math.sign(x) * Math.round(a / step) * step;
  }
  // bfloat16: keep the f32 exponent, cut the mantissa to 7 bits (round to nearest even)
  function toBF16(x) {
    f32[0] = x;
    const u = u32[0], lsb = (u >>> 16) & 1;
    u32[0] = ((u + 0x7fff + lsb) >>> 16) << 16;
    return f32[0];
  }

  // symmetric block quantization: scale = max|w| / (2^(bits-1) - 1), q = round(w / scale)
  function blockQuant(a, bits, block) {
    block = block || 32;
    const out = new Float32Array(a.length), qmax = (1 << (bits - 1)) - 1;
    const q = new Int8Array(a.length), scales = new Float32Array(Math.ceil(a.length / block));
    for (let s = 0, bi = 0; s < a.length; s += block, bi++) {
      let m = 0;
      const e = Math.min(a.length, s + block);
      for (let i = s; i < e; i++) m = Math.max(m, Math.abs(a[i]));
      const scale = toF16(m / qmax) || 1e-12; // the scale itself is stored as f16, as in llama.cpp
      scales[bi] = scale;
      for (let i = s; i < e; i++) {
        const v = Math.max(-qmax, Math.min(qmax, Math.round(a[i] / scale)));
        q[i] = v; out[i] = v * scale;
      }
    }
    return { values: out, q, scales };
  }

  // formats: id -> {label, bits per weight (incl. the f16 scale per 32-block), fn}
  const FORMATS = [
    { id: 'f32', label: 'f32', bpw: 32 },
    { id: 'f16', label: 'f16', bpw: 16 },
    { id: 'bf16', label: 'bf16', bpw: 16 },
    { id: 'q8', label: 'int8', bits: 8, bpw: 8.5 },
    { id: 'q6', label: 'int6', bits: 6, bpw: 6.5 },
    { id: 'q4', label: 'int4', bits: 4, bpw: 4.5 },
    { id: 'q3', label: 'int3', bits: 3, bpw: 3.5 },
    { id: 'q2', label: 'int2', bits: 2, bpw: 2.5 },
  ];

  // Which tensors get squeezed: the big 2-D weight matrices. Biases and layer-norm vectors stay f32
  // (llama.cpp also keeps norms in f32; they're a tiny share of the bytes).
  const squeezable = (shape) => shape.length === 2;

  // P: {name: Float32Array}; layout: [{name, shape}] -> new P plus byte counts
  function quantize(P, layout, id) {
    const f = FORMATS.find((x) => x.id === id);
    const out = {};
    let bits = 0, n = 0;
    for (const { name, shape } of layout) {
      const a = P[name];
      n += a.length;
      if (!squeezable(shape) || id === 'f32') { out[name] = a; bits += 32 * a.length; continue; }
      bits += f.bpw * a.length;
      if (id === 'f16') out[name] = a.map(toF16);
      else if (id === 'bf16') out[name] = a.map(toBF16);
      else out[name] = blockQuant(a, f.bits).values;
    }
    return { params: out, bytes: Math.ceil(bits / 8), params_n: n };
  }

  MI.quant = { toF16, toBF16, blockQuant, quantize, FORMATS, squeezable };
})(globalThis.MI = globalThis.MI || {});
