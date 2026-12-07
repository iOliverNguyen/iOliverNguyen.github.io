// gpu.js: the WebGPU trainer for tiny.gpt: forward + backward, fused AdamW, the multi-step loop, eval.
// Kernels are in kernels.js. Needs model.js (TG.layout) loaded first.
//
// Memory: two storage buffers bound to every kernel.
//   arena (f32): params P | grads G | Adam m | Adam v | activations | backward scratch.
//     P, G, m and v share one layout (each tensor 64-float aligned), so one dispatch can update
//     every parameter. Grads are fully overwritten each step (no zeroing needed).
//     The activations include `sched` (one 8-float AdamW schedule row per step slot) and `ring`
//     (2 floats per slot: a training step's loss, or an eval batch's [sum, count]).
//   ints (i32): train rows | val rows | batch indices (stepsPerSubmit * B) | ids [BT] | targets [BT].
// Step slots: run(n) encodes n steps in one submit. Steps are grouped into chunks of stepsPerSubmit
// (default 50) slots; before each chunk's compute pass the encoder copies that chunk's batch indices
// and schedule rows from a per-run upload buffer into the slot regions, and after it copies the
// chunk's losses from the ring to the readback buffer. One submit and one mapAsync per run.
// A step is a static list of dispatches (pipeline + bind group with its own small uniform buffer of
// offsets), built once in create() and encoded into one compute pass.
(function (TG) {
  'use strict';
  const gpu = TG.gpu = TG.gpu || {};

  class LimitError extends Error {
    constructor(limit, need, have) {
      super(limit + ': need ' + need + ', have ' + have);
      this.name = 'LimitError';
      this.limit = limit; this.need = need; this.have = have;
    }
  }
  gpu.LimitError = LimitError;

  gpu.available = async function () {
    try {
      if (typeof location !== 'undefined' && /[?&]nogpu\b/.test(location.search)) return false;
      if (typeof navigator === 'undefined' || !navigator.gpu) return false;
      return !!(await navigator.gpu.requestAdapter());
    } catch (e) {
      return false;
    }
  };

  const count = (shape) => shape.reduce((a, b) => a * b, 1);
  const ALIGN = 64; // floats (256 bytes)
  const SCHED = 8; // floats per schedule row
  const stepsPerSubmit = (hp) => hp.stepsPerSubmit || 50;

  // Learning rate for 0-based step s: linear warmup to hp.lr, then cosine down to lr*minLrFrac at
  // hp.steps (s past the end is clamped). Same as lr_at in _ref/ref.py.
  TG.lrAt = function (s, hp) {
    const lr = hp.lr, w = hp.warmup, n = hp.steps, mn = lr * hp.minLrFrac;
    if (s > n) s = n;
    if (s < w) return lr * (s + 1) / w;
    return mn + 0.5 * (lr - mn) * (1 + Math.cos(Math.PI * (s - w) / (n - w)));
  };

  // Arena layout in floats. Pure: depends on cfg, hp.batch and hp.stepsPerSubmit only.
  function arenaLayout(cfg, hp) {
    const { V, T, d, L, H } = cfg, B = hp.batch, BT = B * T;
    let off = 0;
    const al = (n) => { const o = off; off += Math.ceil(n / ALIGN) * ALIGN; return o; };
    const tensors = TG.layout(cfg);
    const p = {};
    for (const t of tensors) p[t.name] = al(count(t.shape));
    const pLen = off;
    const P0 = 0, G0 = al(pLen), M0 = al(pLen), V0 = al(pLen);
    const r = {}; // named activation / scratch regions: {off, len}
    const reg = (name, n) => { r[name] = { off: al(n), len: n }; };
    for (let k = 0; k <= 2 * L; k++) reg('xs' + k, BT * d);
    for (let l = 0; l < L; l++) {
      reg('ln1_' + l, BT * d); reg('ln1m_' + l, BT); reg('ln1r_' + l, BT);
      reg('qkv_' + l, BT * 3 * d); reg('att_' + l, B * H * T * T); reg('y_' + l, BT * d);
      reg('ln2_' + l, BT * d); reg('ln2m_' + l, BT); reg('ln2r_' + l, BT);
      reg('fc_' + l, BT * 4 * d); reg('gl_' + l, BT * 4 * d);
    }
    reg('tmp', BT * d);
    reg('lnf', BT * d); reg('lnfm', BT); reg('lnfr', BT);
    reg('logits', BT * V); reg('dlogits', BT * V); reg('loss', 4);
    reg('dx', BT * d); reg('dh', BT * d); reg('dy', BT * d); reg('dqkv', BT * 3 * d); reg('dg', BT * 4 * d);
    const S = stepsPerSubmit(hp);
    reg('sched', S * SCHED); reg('ring', S * 2);
    return { p, pLen, P0, G0, M0, V0, r, size: off, tensors };
  }

  function intsLayout(cfg, hp, nTrain, nVal) {
    const T1 = cfg.T + 1, B = hp.batch, BT = B * cfg.T, S = stepsPerSubmit(hp);
    let off = 0;
    const al = (n) => { const o = off; off += Math.ceil(Math.max(n, 1) / ALIGN) * ALIGN; return o; };
    const train = al(nTrain * T1), val = al(nVal * T1), idx = al(S * B), ids = al(BT), tgt = al(BT);
    return { train, val, idx, ids, tgt, size: off, stepsPerSubmit: S };
  }

  // What the trainer needs from the adapter, per limit name.
  gpu.needs = function (cfg, hp, nRows) {
    const { T, d, H, V } = cfg, B = hp.batch, BT = B * T, hs = d / H;
    const a = arenaLayout(cfg, hp), ints = intsLayout(cfg, hp, nRows || 0, 0);
    const bind = Math.max(a.size, ints.size) * 4;
    return {
      maxStorageBufferBindingSize: bind,
      maxBufferSize: bind,
      maxComputeWorkgroupStorageSize: Math.max((2 * T * hs + T * T) * 4, 256 * 4 * 2),
      maxComputeInvocationsPerWorkgroup: Math.max(256, T),
      maxComputeWorkgroupSizeX: Math.max(256, T),
      maxComputeWorkgroupSizeY: 16,
      maxComputeWorkgroupsPerDimension: Math.max(Math.ceil(BT * 4 * d / 64), Math.ceil(V * d / 64), B * H, Math.ceil(BT / 16), Math.ceil(a.pLen / 64)),
      maxStorageBuffersPerShaderStage: 2,
      maxUniformBufferBindingSize: 64,
      maxBindGroups: 1,
    };
  };

  // WebGPU spec defaults: a device gets these without asking.
  const DEFAULTS = {
    maxStorageBufferBindingSize: 134217728, maxBufferSize: 268435456, maxComputeWorkgroupStorageSize: 16384,
    maxComputeInvocationsPerWorkgroup: 256, maxComputeWorkgroupSizeX: 256, maxComputeWorkgroupSizeY: 256,
    maxComputeWorkgroupsPerDimension: 65535, maxStorageBuffersPerShaderStage: 8, maxUniformBufferBindingSize: 65536,
    maxBindGroups: 4,
  };

  // Pure: throws LimitError for the first limit the adapter can't meet.
  gpu.checkLimits = function (limits, cfg, hp, nRows) {
    const need = gpu.needs(cfg, hp, nRows);
    for (const k of Object.keys(need)) {
      const have = limits[k];
      if (!(have >= need[k])) throw new LimitError(k, need[k], have);
    }
    return need;
  };

  class Trainer {
    static async create(opts) {
      const { cfg, params, hp } = opts;
      const trainRows = opts.trainRows, valRows = opts.valRows || new Int32Array(0);
      const T1 = cfg.T + 1;
      if (trainRows.length % T1 || valRows.length % T1) throw new Error('Trainer: rows must be N*(T+1) long');
      if (cfg.d % cfg.H) throw new Error('Trainer: d must be divisible by H');
      const nTrain = trainRows.length / T1, nVal = valRows.length / T1;
      const adapter = opts.adapter || (navigator.gpu && await navigator.gpu.requestAdapter());
      if (!adapter) throw new Error('WebGPU: no adapter');
      const need = gpu.checkLimits(adapter.limits, cfg, hp, nTrain + nVal);
      const requiredLimits = {};
      for (const k of Object.keys(need)) if (need[k] > DEFAULTS[k]) requiredLimits[k] = need[k];
      // GPU time from timestamp queries when the adapter has them, else wall clock to onSubmittedWorkDone.
      const ts = !!(adapter.features && adapter.features.has('timestamp-query'));
      const device = await adapter.requestDevice({ requiredLimits, requiredFeatures: ts ? ['timestamp-query'] : [] });
      const tr = new Trainer(device, cfg, hp, opts.seed, nTrain, nVal);
      tr.gpuTiming = ts ? 'timestamp-query' : 'wall clock';
      try {
        await tr._init(params, trainRows, valRows);
      } catch (e) {
        device.destroy();
        throw e;
      }
      return tr;
    }

    constructor(device, cfg, hp, seed, nTrain, nVal) {
      this.device = device;
      this.cfg = cfg;
      this.hp = hp;
      this.seed = seed;
      this.B = hp.batch;
      this.lay = arenaLayout(cfg, hp);
      this.ints = intsLayout(cfg, hp, nTrain, nVal);
      this.nTrain = nTrain; this.nVal = nVal;
      this._uniforms = [];
      this.step = 0;          // AdamW steps done
      this.gpuMsTotal = 0;    // summed gpuMs of every run()
      this.gpuTiming = '';
      this._rng = TG.rng(seed == null ? 1 : seed); // batch sampling when run() gets no indices
      this._slotOps = {};
    }

    async _init(params, trainRows, valRows) {
      const dev = this.device, lay = this.lay, ints = this.ints;
      dev.pushErrorScope('validation');
      this.arena = dev.createBuffer({ size: lay.size * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
      this.intBuf = dev.createBuffer({ size: ints.size * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
      this.setParams(params);
      if (trainRows.length) dev.queue.writeBuffer(this.intBuf, ints.train * 4, trainRows);
      if (valRows.length) dev.queue.writeBuffer(this.intBuf, ints.val * 4, valRows);

      this.bgl = dev.createBindGroupLayout({ entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
      ] });
      const playout = dev.createPipelineLayout({ bindGroupLayouts: [this.bgl] });
      const c = { T: this.cfg.T, d: this.cfg.d, H: this.cfg.H, V: this.cfg.V, B: this.B };
      this.pipes = {};
      await Promise.all(Object.keys(TG.wgsl.kernels).map(async (name) => {
        const module = dev.createShaderModule({ code: TG.wgsl.build(name, c), label: name });
        const info = await module.getCompilationInfo();
        const errs = info.messages.filter((m) => m.type === 'error');
        if (errs.length) throw new Error('WGSL ' + name + ': ' + errs.map((m) => m.lineNum + ':' + m.linePos + ' ' + m.message).join('; '));
        this.pipes[name] = await dev.createComputePipelineAsync({ layout: playout, compute: { module, entryPoint: 'main' }, label: name });
      }));
      this._fwd = this._buildForward();
      this._bwd = this._buildBackward();
      this._gather = {};
      if (dev.features.has('timestamp-query')) {
        this._qs = dev.createQuerySet({ type: 'timestamp', count: 2 });
        this._qsBuf = dev.createBuffer({ size: 16, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
      }
      const err = await dev.popErrorScope();
      if (err) throw new Error('WebGPU: ' + err.message);
    }

    // Uploads params (name -> Float32Array) into the P block.
    setParams(params) {
      const img = new Float32Array(this.lay.pLen);
      for (const t of this.lay.tensors) {
        const a = params[t.name];
        if (!a || a.length !== count(t.shape)) throw new Error('Trainer: bad param "' + t.name + '"');
        img.set(a, this.lay.p[t.name]);
      }
      this.device.queue.writeBuffer(this.arena, this.lay.P0 * 4, img);
    }

    // One dispatch: kernel name, uniform values by field name, workgroup counts.
    _op(name, u, wg) {
      const k = TG.wgsl.kernels[name], vals = new Uint32Array(16);
      k.fields.forEach((f, i) => {
        const v = u[f] === undefined ? 0 : u[f];
        if (!(v >= 0) || v !== Math.floor(v)) throw new Error('Trainer: uniform ' + name + '.' + f + ' = ' + v);
        vals[i] = v;
      });
      for (const f of Object.keys(u)) if (k.fields.indexOf(f) < 0) throw new Error('Trainer: ' + name + ' has no uniform "' + f + '"');
      const buf = this.device.createBuffer({ size: 64, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      this.device.queue.writeBuffer(buf, 0, vals);
      this._uniforms.push(buf);
      const bg = this.device.createBindGroup({ layout: this.bgl, entries: [
        { binding: 0, resource: { buffer: this.arena } },
        { binding: 1, resource: { buffer: this.intBuf } },
        { binding: 2, resource: { buffer: buf } },
      ] });
      return { pipe: this.pipes[name], bg, wg: Array.isArray(wg) ? wg : [wg, 1, 1], name };
    }

    _r(name) { return this.lay.r[name].off; }
    _p(name) { return this.lay.P0 + this.lay.p[name]; }
    _g(name) { return this.lay.G0 + this.lay.p[name]; }

    _mm(kind, M, N, K, a, b, c, bias, accumulate) {
      return this._op('matmul_' + kind, { M, N, K, a, b, c, bias: bias == null ? 0 : bias, flags: (bias == null ? 0 : 1) | (accumulate ? 2 : 0) },
        [Math.ceil(N / 16), Math.ceil(M / 16), 1]);
    }

    // Gather dispatch for batch-index slot s (rows from 'train' or 'val').
    _gatherOp(slot, which) {
      const key = (which || 'train') + slot;
      if (!this._gather[key]) {
        this._gather[key] = this._op('gather', { rows: which === 'val' ? this.ints.val : this.ints.train,
          idx: this.ints.idx + slot * this.B, ids: this.ints.ids, tgt: this.ints.tgt }, Math.ceil(this.B * this.cfg.T / 64));
      }
      return this._gather[key];
    }

    // Embedding -> logits -> loss and dlogits (gather not included).
    _buildForward() {
      const { T, d, L, H, V } = this.cfg, B = this.B, BT = B * T, ops = [], R = (n) => this._r(n), P = (n) => this._p(n);
      const ew = (n) => Math.ceil(n / 64);
      ops.push(this._op('embed_fwd', { ids: this.ints.ids, wte: P('wte.weight'), wpe: P('wpe.weight'), x: R('xs0') }, ew(BT * d)));
      for (let l = 0; l < L; l++) {
        const p = 'h.' + l + '.', x0 = R('xs' + (2 * l)), x1 = R('xs' + (2 * l + 1)), x2 = R('xs' + (2 * l + 2));
        ops.push(this._op('layernorm_fwd', { x: x0, w: P(p + 'ln_1.weight'), b: P(p + 'ln_1.bias'), y: R('ln1_' + l), mean: R('ln1m_' + l), rstd: R('ln1r_' + l) }, ew(BT)));
        ops.push(this._mm('nn', BT, 3 * d, d, R('ln1_' + l), P(p + 'attn.c_attn.weight'), R('qkv_' + l), P(p + 'attn.c_attn.bias')));
        ops.push(this._op('attn_fwd', { qkv: R('qkv_' + l), att: R('att_' + l), y: R('y_' + l) }, B * H));
        ops.push(this._mm('nn', BT, d, d, R('y_' + l), P(p + 'attn.c_proj.weight'), R('tmp'), P(p + 'attn.c_proj.bias')));
        ops.push(this._op('add', { a: x0, b: R('tmp'), out: x1, n: BT * d }, ew(BT * d)));
        ops.push(this._op('layernorm_fwd', { x: x1, w: P(p + 'ln_2.weight'), b: P(p + 'ln_2.bias'), y: R('ln2_' + l), mean: R('ln2m_' + l), rstd: R('ln2r_' + l) }, ew(BT)));
        ops.push(this._mm('nn', BT, 4 * d, d, R('ln2_' + l), P(p + 'mlp.c_fc.weight'), R('fc_' + l), P(p + 'mlp.c_fc.bias')));
        ops.push(this._op('gelu_fwd', { x: R('fc_' + l), y: R('gl_' + l), n: BT * 4 * d }, ew(BT * 4 * d)));
        ops.push(this._mm('nn', BT, d, 4 * d, R('gl_' + l), P(p + 'mlp.c_proj.weight'), R('tmp'), P(p + 'mlp.c_proj.bias')));
        ops.push(this._op('add', { a: x1, b: R('tmp'), out: x2, n: BT * d }, ew(BT * d)));
      }
      const xL = R('xs' + 2 * L);
      ops.push(this._op('layernorm_fwd', { x: xL, w: P('ln_f.weight'), b: P('ln_f.bias'), y: R('lnf'), mean: R('lnfm'), rstd: R('lnfr') }, ew(BT)));
      ops.push(this._mm('nn', BT, V, d, R('lnf'), P('lm_head.weight'), R('logits'), P('lm_head.bias')));
      ops.push(this._op('xent_fwd_bwd', { logits: R('logits'), dlogits: R('dlogits'), tgt: this.ints.tgt, loss: R('loss') }, 1));
      return ops;
    }

    // dlogits -> every grad in the G block.
    _buildBackward() {
      const { T, d, L, H, V } = this.cfg, B = this.B, BT = B * T, ops = [];
      const R = (n) => this._r(n), P = (n) => this._p(n), G = (n) => this._g(n), ew = (n) => Math.ceil(n / 64);
      const biasGrad = (dy, db, N) => this._op('bias_grad', { dy, db, M: BT, N }, ew(N));
      const lnBwd = (dh, x, pre, m, r, acc) => {
        ops.push(this._op('layernorm_bwd', { dy: dh, x, w: P(pre + '.weight'), mean: m, rstd: r, dx: R('dx'), flags: acc ? 2 : 0 }, ew(BT)));
        ops.push(this._op('layernorm_bwd_wb', { dy: dh, x, mean: m, rstd: r, dw: G(pre + '.weight'), db: G(pre + '.bias') }, ew(d)));
      };
      // head
      ops.push(this._mm('tn', d, V, BT, R('lnf'), R('dlogits'), G('lm_head.weight')));
      ops.push(biasGrad(R('dlogits'), G('lm_head.bias'), V));
      ops.push(this._mm('nt', BT, d, V, R('dlogits'), P('lm_head.weight'), R('dh')));
      lnBwd(R('dh'), R('xs' + 2 * L), 'ln_f', R('lnfm'), R('lnfr'), false);
      for (let l = L - 1; l >= 0; l--) {
        const p = 'h.' + l + '.', x0 = R('xs' + (2 * l)), x1 = R('xs' + (2 * l + 1));
        // MLP: x2 = x1 + gelu(ln2(x1) Wfc + bfc) Wp + bp
        ops.push(this._mm('nt', BT, 4 * d, d, R('dx'), P(p + 'mlp.c_proj.weight'), R('dg')));
        ops.push(this._mm('tn', 4 * d, d, BT, R('gl_' + l), R('dx'), G(p + 'mlp.c_proj.weight')));
        ops.push(biasGrad(R('dx'), G(p + 'mlp.c_proj.bias'), d));
        ops.push(this._op('gelu_bwd', { x: R('fc_' + l), dy: R('dg'), n: BT * 4 * d }, ew(BT * 4 * d)));
        ops.push(this._mm('tn', d, 4 * d, BT, R('ln2_' + l), R('dg'), G(p + 'mlp.c_fc.weight')));
        ops.push(biasGrad(R('dg'), G(p + 'mlp.c_fc.bias'), 4 * d));
        ops.push(this._mm('nt', BT, d, 4 * d, R('dg'), P(p + 'mlp.c_fc.weight'), R('dh')));
        lnBwd(R('dh'), x1, p + 'ln_2', R('ln2m_' + l), R('ln2r_' + l), true);
        // attention: x1 = x0 + attn(ln1(x0)) Wo + bo
        ops.push(this._mm('nt', BT, d, d, R('dx'), P(p + 'attn.c_proj.weight'), R('dy')));
        ops.push(this._mm('tn', d, d, BT, R('y_' + l), R('dx'), G(p + 'attn.c_proj.weight')));
        ops.push(biasGrad(R('dx'), G(p + 'attn.c_proj.bias'), d));
        ops.push(this._op('attn_bwd', { qkv: R('qkv_' + l), att: R('att_' + l), dy: R('dy'), dqkv: R('dqkv') }, B * H));
        ops.push(this._mm('tn', d, 3 * d, BT, R('ln1_' + l), R('dqkv'), G(p + 'attn.c_attn.weight')));
        ops.push(biasGrad(R('dqkv'), G(p + 'attn.c_attn.bias'), 3 * d));
        ops.push(this._mm('nt', BT, d, 3 * d, R('dqkv'), P(p + 'attn.c_attn.weight'), R('dh')));
        lnBwd(R('dh'), x0, p + 'ln_1', R('ln1m_' + l), R('ln1r_' + l), true);
      }
      ops.push(this._op('embed_bwd', { ids: this.ints.ids, dx: R('dx'), dwte: G('wte.weight') }, ew(V * d)));
      ops.push(this._op('pos_bwd', { dx: R('dx'), dwpe: G('wpe.weight') }, ew(T * d)));
      return ops;
    }

    _encode(pass, ops) {
      for (const o of ops) {
        pass.setPipeline(o.pipe);
        pass.setBindGroup(0, o.bg);
        pass.dispatchWorkgroups(o.wg[0], o.wg[1], o.wg[2]);
      }
    }

    // Encodes one training step's forward + backward for batch-index slot `slot` into an open compute pass.
    encodeForwardBackward(pass, slot) {
      this._encode(pass, [this._gatherOp(slot || 0, 'train')]);
      this._encode(pass, this._fwd);
      this._encode(pass, this._bwd);
    }

    // Row count of a row set ('train' or 'val').
    _rowCount(which) {
      if (which === 'train') return this.nTrain;
      if (which === 'val') return this.nVal;
      throw new Error('Trainer: unknown row set "' + which + '"');
    }

    // Throws unless every index is -1 (empty row) or a row of `which`.
    _checkIndices(indices, which) {
      const n = this._rowCount(which);
      for (const i of indices) if (!(i >= -1 && i < n && i === Math.floor(i))) throw new Error('Trainer: bad row index ' + i + ' (' + which + ' has ' + n + ' rows)');
    }

    // Writes B row indices into slot `slot` of the index buffer, validated against row set `which`.
    writeIndices(indices, slot, which) {
      which = which || 'train';
      if (indices.length !== this.B) throw new Error('Trainer: need ' + this.B + ' indices, got ' + indices.length);
      this._checkIndices(indices, which);
      this.device.queue.writeBuffer(this.intBuf, (this.ints.idx + (slot || 0) * this.B) * 4, Int32Array.from(indices));
    }

    // Per-slot dispatches, built once: AdamW reading schedule row `slot`, and the loss copies into the ring.
    _slotOp(kind, slot) {
      const key = kind + slot;
      if (!this._slotOps[key]) {
        const lay = this.lay, loss = this._r('loss'), ring = this._r('ring');
        if (kind === 'adamw') {
          this._slotOps[key] = this._op('adamw', { p: lay.P0, g: lay.G0, m: lay.M0, v: lay.V0, n: lay.pLen, sched: this._r('sched') + slot * SCHED }, Math.ceil(lay.pLen / 64));
        } else if (kind === 'loss') { // training: ring[slot] = mean loss
          this._slotOps[key] = this._op('copy', { src: loss, dst: ring + slot, n: 1 }, 1);
        } else { // eval: ring[2 slot..] = [sum, count]
          this._slotOps[key] = this._op('copy', { src: loss + 1, dst: ring + 2 * slot, n: 2 }, 1);
        }
      }
      return this._slotOps[key];
    }

    // Schedule row for 0-based step s (AdamW step t = s + 1), the factors torch.optim.AdamW uses.
    _schedRow(s) {
      const hp = this.hp, lr = TG.lrAt(s, hp), t = s + 1;
      const b1 = hp.beta1 == null ? 0.9 : hp.beta1, b2 = hp.beta2 == null ? 0.999 : hp.beta2;
      const wd = hp.weightDecay == null ? 0.01 : hp.weightDecay, eps = hp.eps == null ? 1e-8 : hp.eps;
      return [1 - lr * wd, lr / (1 - Math.pow(b1, t)), Math.sqrt(1 - Math.pow(b2, t)), b1, b2, eps, 0, 0];
    }

    // Encodes `count` work items (steps or eval batches) in chunks of stepsPerSubmit slots, submits once,
    // maps once. perSlot(pass, slot) encodes one item; ringPer = ring floats per item.
    // Upload buffer: [indices: count*B i32][schedule rows: count*SCHED f32 (only if sched)].
    // Readback buffer: [timestamps 16 B][ring values: count*ringPer f32].
    async _submitChunks(count, indices, sched, perSlot, ringPer) {
      const dev = this.device, S = this.ints.stepsPerSubmit, B = this.B;
      const idxBytes = count * B * 4, schedBytes = sched ? count * SCHED * 4 : 0;
      const up = dev.createBuffer({ size: idxBytes + schedBytes, usage: GPUBufferUsage.COPY_SRC, mappedAtCreation: true });
      new Int32Array(up.getMappedRange(0, idxBytes)).set(indices);
      if (sched) new Float32Array(up.getMappedRange(idxBytes, schedBytes)).set(sched);
      up.unmap();
      const rb = dev.createBuffer({ size: 16 + count * ringPer * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
      const ringOff = this._r('ring') * 4, schedOff = this._r('sched') * 4;
      dev.pushErrorScope('validation');
      const enc = dev.createCommandEncoder();
      const nChunks = Math.ceil(count / S);
      for (let c = 0; c < nChunks; c++) {
        const k = Math.min(S, count - c * S);
        enc.copyBufferToBuffer(up, c * S * B * 4, this.intBuf, this.ints.idx * 4, k * B * 4);
        if (sched) enc.copyBufferToBuffer(up, idxBytes + c * S * SCHED * 4, this.arena, schedOff, k * SCHED * 4);
        const desc = {};
        if (this._qs && (c === 0 || c === nChunks - 1)) {
          desc.timestampWrites = { querySet: this._qs };
          if (c === 0) desc.timestampWrites.beginningOfPassWriteIndex = 0;
          if (c === nChunks - 1) desc.timestampWrites.endOfPassWriteIndex = 1;
        }
        const pass = enc.beginComputePass(desc);
        for (let s = 0; s < k; s++) perSlot(pass, s);
        pass.end();
        enc.copyBufferToBuffer(this.arena, ringOff, rb, 16 + c * S * ringPer * 4, k * ringPer * 4);
      }
      if (this._qs) {
        enc.resolveQuerySet(this._qs, 0, 2, this._qsBuf, 0);
        enc.copyBufferToBuffer(this._qsBuf, 0, rb, 0, 16);
      }
      const t0 = performance.now();
      dev.queue.submit([enc.finish()]);
      const errP = dev.popErrorScope();
      const doneP = this._qs ? null : dev.queue.onSubmittedWorkDone().then(() => performance.now() - t0);
      const err = await errP;
      if (err) { up.destroy(); rb.destroy(); throw new Error('WebGPU: ' + err.message); }
      await rb.mapAsync(GPUMapMode.READ);
      up.destroy();
      const raw = rb.getMappedRange();
      const values = new Float32Array(raw.slice(16));
      let gpuMs;
      if (this._qs) {
        const t = new BigUint64Array(raw, 0, 2);
        gpuMs = Number(t[1] - t[0]) / 1e6;
      }
      rb.unmap(); rb.destroy();
      if (!this._qs) gpuMs = await doneP;
      return { values, gpuMs };
    }

    // n AdamW steps in one submit. indices: n*B train-row indices (step i uses [i*B, (i+1)*B)); when
    // omitted, each index is TG.randInt(rng, nTrain) from the trainer's generator (seeded with opts.seed).
    async run(n, opts) {
      const B = this.B, indices = opts && opts.indices;
      if (!(n >= 1 && n === Math.floor(n))) throw new Error('Trainer: run(n) needs a positive integer, got ' + n);
      let idx;
      if (indices) {
        if (indices.length !== n * B) throw new Error('Trainer: run(' + n + ') needs ' + n * B + ' indices, got ' + indices.length);
        this._checkIndices(indices, 'train');
        idx = indices;
      } else {
        if (!this.nTrain) throw new Error('Trainer: no train rows to sample');
        idx = new Int32Array(n * B);
        for (let i = 0; i < idx.length; i++) idx[i] = TG.randInt(this._rng, this.nTrain);
      }
      const s0 = this.step, sched = new Float32Array(n * SCHED);
      for (let i = 0; i < n; i++) sched.set(this._schedRow(s0 + i), i * SCHED);
      this.step += n; // claimed now, so overlapping run() calls get consecutive steps
      const { values, gpuMs } = await this._submitChunks(n, idx, sched, (pass, slot) => {
        this.encodeForwardBackward(pass, slot);
        this._encode(pass, [this._slotOp('loss', slot), this._slotOp('adamw', slot)]);
      }, 1);
      this.gpuMsTotal += gpuMs;
      return { step: s0 + n, losses: values, gpuMs };
    }

    // Mean loss over every valid target of a whole row set, in batches of B (the last batch padded with
    // empty -1 rows), combined as total sum / total count. Params are not changed.
    async evalLoss(which) {
      const N = this._rowCount(which), B = this.B, nb = Math.ceil(N / B);
      if (!N) throw new Error('Trainer: no ' + which + ' rows');
      const idx = new Int32Array(nb * B).fill(-1);
      for (let i = 0; i < N; i++) idx[i] = i;
      const fwd = this._fwd;
      const { values } = await this._submitChunks(nb, idx, null, (pass, slot) => {
        this._encode(pass, [this._gatherOp(slot, which)]);
        this._encode(pass, fwd);
        this._encode(pass, [this._slotOp('eval', slot)]);
      }, 2);
      let sum = 0, cnt = 0;
      for (let b = 0; b < nb; b++) { sum += values[2 * b]; cnt += values[2 * b + 1]; }
      return sum / cnt;
    }

    // Current params, name -> Float32Array.
    async readParams() { return this._readBlock(this.lay.P0); }

    // Gradients of the last training step's batch (grads are overwritten every step), name -> Float32Array.
    async readGrads() { return this._readBlock(this.lay.G0); }

    async _readBlock(base) {
      const lay = this.lay, len = lay.pLen;
      const stage = this.device.createBuffer({ size: len * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
      const enc = this.device.createCommandEncoder();
      enc.copyBufferToBuffer(this.arena, base * 4, stage, 0, len * 4);
      this.device.queue.submit([enc.finish()]);
      await stage.mapAsync(GPUMapMode.READ);
      const all = new Float32Array(stage.getMappedRange().slice(0));
      stage.unmap(); stage.destroy();
      const out = {};
      for (const t of lay.tensors) out[t.name] = all.slice(lay.p[t.name], lay.p[t.name] + count(t.shape));
      return out;
    }

    // Tests: loss and every grad for one batch (B indices into trainRows).
    async forwardBackward(indices) {
      const dev = this.device, lay = this.lay;
      this.writeIndices(indices, 0); // validates and throws before any error scope is pushed
      dev.pushErrorScope('validation');
      const enc = dev.createCommandEncoder();
      const pass = enc.beginComputePass();
      this.encodeForwardBackward(pass, 0);
      pass.end();
      const lossOff = lay.r.loss.off;
      const stage = dev.createBuffer({ size: (lay.pLen + 4) * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
      enc.copyBufferToBuffer(this.arena, lay.G0 * 4, stage, 0, lay.pLen * 4);
      enc.copyBufferToBuffer(this.arena, lossOff * 4, stage, lay.pLen * 4, 16);
      dev.queue.submit([enc.finish()]);
      const err = await dev.popErrorScope();
      if (err) { stage.destroy(); throw new Error('WebGPU: ' + err.message); }
      await stage.mapAsync(GPUMapMode.READ);
      const all = new Float32Array(stage.getMappedRange().slice(0));
      stage.unmap(); stage.destroy();
      const grads = {};
      for (const t of lay.tensors) grads[t.name] = all.slice(lay.p[t.name], lay.p[t.name] + count(t.shape));
      return { loss: all[lay.pLen], grads };
    }

    // Debug: copy a named arena region ('xs0', 'logits', 'att_0', …) or a param/grad ('P:name', 'G:name') to the CPU.
    async _read(name) {
      let off, len;
      if (name.startsWith('P:') || name.startsWith('G:')) {
        const t = this.lay.tensors.find((x) => x.name === name.slice(2));
        if (!t) throw new Error('_read: no tensor ' + name);
        off = (name[0] === 'P' ? this.lay.P0 : this.lay.G0) + this.lay.p[t.name]; len = count(t.shape);
      } else {
        const r = this.lay.r[name];
        if (!r) throw new Error('_read: no region ' + name);
        off = r.off; len = r.len;
      }
      const stage = this.device.createBuffer({ size: len * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
      const enc = this.device.createCommandEncoder();
      enc.copyBufferToBuffer(this.arena, off * 4, stage, 0, len * 4);
      this.device.queue.submit([enc.finish()]);
      await stage.mapAsync(GPUMapMode.READ);
      const out = new Float32Array(stage.getMappedRange().slice(0));
      stage.unmap(); stage.destroy();
      return out;
    }

    destroy() {
      if (this.arena) this.arena.destroy();
      if (this.intBuf) this.intBuf.destroy();
      if (this._qs) this._qs.destroy();
      if (this._qsBuf) this._qsBuf.destroy();
      for (const b of this._uniforms) b.destroy();
      this._uniforms = [];
      this.device.destroy();
    }
  }
  gpu.Trainer = Trainer;
})(globalThis.TG = globalThis.TG || {});
