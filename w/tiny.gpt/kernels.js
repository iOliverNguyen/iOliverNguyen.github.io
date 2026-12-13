// kernels.js: WGSL compute shaders for the tiny.gpt trainer (gpu.js). f32 everywhere.
//
// Every kernel sees the same three bindings:
//   A: one f32 "arena" holding params, grads, Adam m/v, activations and scratch (gpu.js lays it out);
//   I: one i32 buffer holding the token rows, batch indices, gathered input ids and targets;
//   u: a per-dispatch uniform struct of u32 offsets (in elements) into A / I, plus a few sizes and flags.
// Model dims are WGSL constants substituted from cfg when the trainer is created ({{T}} etc.),
// so the same source serves the main model and the playground (V <= 128, T <= 48, any nTypes).
// Matmul sizes are uniforms (one pipeline per transpose variant, shared by all shapes).
(function (TG) {
  'use strict';

  const K = {};

  // inputs ids[b*T+t] = max(row[t], 0), targets tgt[b*T+t] = row[t+1]; idx[b] < 0 means an empty row.
  K.gather = { fields: ['rows', 'idx', 'ids', 'tgt'], src: `
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3u) {
  let i = g.x;
  if (i >= BT) { return; }
  let b = i / T; let t = i % T;
  let r = I[u.idx + b];
  var id = 0; var tg = -1;
  if (r >= 0) {
    let o = u.rows + u32(r) * (T + 1u) + t;
    id = max(I[o], 0);
    tg = I[o + 1u];
  }
  I[u.ids + i] = id;
  I[u.tgt + i] = tg;
}` };

  // x[bt, j] = wte[ids[bt], j] + wpe[t, j]
  K.embed_fwd = { fields: ['ids', 'wte', 'wpe', 'x'], src: `
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3u) {
  let i = g.x;
  if (i >= BT * D) { return; }
  let bt = i / D; let j = i % D; let t = bt % T;
  A[u.x + i] = A[u.wte + u32(I[u.ids + bt]) * D + j] + A[u.wpe + t * D + j];
}` };

  // dwte[v, j] = sum over tokens bt with ids[bt] == v of dx[bt, j]  (no float atomics: one thread per (v, j))
  K.embed_bwd = { fields: ['ids', 'dx', 'dwte'], src: `
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3u) {
  let i = g.x;
  if (i >= V * D) { return; }
  let v = i32(i / D); let j = i % D;
  var acc = 0.0;
  for (var bt = 0u; bt < BT; bt++) {
    if (I[u.ids + bt] == v) { acc += A[u.dx + bt * D + j]; }
  }
  A[u.dwte + i] = acc;
}` };

  // dwpe[t, j] = sum over b of dx[b*T + t, j]
  K.pos_bwd = { fields: ['dx', 'dwpe'], src: `
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3u) {
  let i = g.x;
  if (i >= T * D) { return; }
  var acc = 0.0;
  for (var b = 0u; b < B; b++) { acc += A[u.dx + b * T * D + i]; }
  A[u.dwpe + i] = acc;
}` };

  // One thread per row. y = (x - mean) * rstd * w + b; keeps mean and rstd for the backward.
  K.layernorm_fwd = { fields: ['x', 'w', 'b', 'y', 'mean', 'rstd'], src: `
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3u) {
  let r = g.x;
  if (r >= BT) { return; }
  let o = r * D;
  var m = 0.0;
  for (var j = 0u; j < D; j++) { m += A[u.x + o + j]; }
  m = m / f32(D);
  var s = 0.0;
  for (var j = 0u; j < D; j++) { let c = A[u.x + o + j] - m; s += c * c; }
  let rs = 1.0 / sqrt(s / f32(D) + LN_EPS);
  for (var j = 0u; j < D; j++) {
    A[u.y + o + j] = (A[u.x + o + j] - m) * rs * A[u.w + j] + A[u.b + j];
  }
  A[u.mean + r] = m;
  A[u.rstd + r] = rs;
}` };

  // One thread per row: dx = rstd * (dxh - mean(dxh) - xhat * mean(dxh * xhat)), dxh = dy * w.
  // flags & 2: accumulate into dx (residual stream gradient).
  K.layernorm_bwd = { fields: ['dy', 'x', 'w', 'mean', 'rstd', 'dx', 'flags'], src: `
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3u) {
  let r = g.x;
  if (r >= BT) { return; }
  let o = r * D;
  let m = A[u.mean + r]; let rs = A[u.rstd + r];
  var s1 = 0.0; var s2 = 0.0;
  for (var j = 0u; j < D; j++) {
    let dxh = A[u.dy + o + j] * A[u.w + j];
    s1 += dxh;
    s2 += dxh * (A[u.x + o + j] - m) * rs;
  }
  s1 = s1 / f32(D); s2 = s2 / f32(D);
  let acc = (u.flags & 2u) != 0u;
  for (var j = 0u; j < D; j++) {
    let xh = (A[u.x + o + j] - m) * rs;
    let v = rs * (A[u.dy + o + j] * A[u.w + j] - s1 - xh * s2);
    if (acc) { A[u.dx + o + j] += v; } else { A[u.dx + o + j] = v; }
  }
}` };

  // One thread per column: dw[j] = sum_r dy * xhat, db[j] = sum_r dy.
  K.layernorm_bwd_wb = { fields: ['dy', 'x', 'mean', 'rstd', 'dw', 'db'], src: `
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3u) {
  let j = g.x;
  if (j >= D) { return; }
  var dw = 0.0; var db = 0.0;
  for (var r = 0u; r < BT; r++) {
    let dy = A[u.dy + r * D + j];
    dw += dy * (A[u.x + r * D + j] - A[u.mean + r]) * A[u.rstd + r];
    db += dy;
  }
  A[u.dw + j] = dw;
  A[u.db + j] = db;
}` };

  // C[M,N] (+)= op(A) . op(B) (+ bias[N]); 16x16 tiles. flags & 1: add bias, flags & 2: accumulate into C.
  //   nn: A [M,K], B [K,N]     tn: A stored [K,M] (A^T . B, weight grads)     nt: B stored [N,K] (A . B^T, input grads)
  const loadA = {
    n: `{ let r = m0 + l.y; let k = k0 + l.x; var v = 0.0;
      if (r < u.M && k < u.K) { v = A[u.a + r * u.K + k]; } As[l.y * 16u + l.x] = v; }`,
    t: `{ let r = m0 + l.x; let k = k0 + l.y; var v = 0.0;
      if (r < u.M && k < u.K) { v = A[u.a + k * u.M + r]; } As[l.x * 16u + l.y] = v; }`,
  };
  const loadB = {
    n: `{ let k = k0 + l.y; let c = n0 + l.x; var v = 0.0;
      if (k < u.K && c < u.N) { v = A[u.b + k * u.N + c]; } Bs[l.y * 16u + l.x] = v; }`,
    t: `{ let c = n0 + l.y; let k = k0 + l.x; var v = 0.0;
      if (k < u.K && c < u.N) { v = A[u.b + c * u.K + k]; } Bs[l.x * 16u + l.y] = v; }`,
  };
  function matmul(ta, tb) {
    return { fields: ['M', 'N', 'K', 'a', 'b', 'c', 'bias', 'flags'], src: `
var<workgroup> As: array<f32, 256>; // [m][k]
var<workgroup> Bs: array<f32, 256>; // [k][n]
@compute @workgroup_size(16, 16)
fn main(@builtin(workgroup_id) w: vec3u, @builtin(local_invocation_id) l: vec3u) {
  let m0 = w.y * 16u; let n0 = w.x * 16u;
  var acc = 0.0;
  for (var k0 = 0u; k0 < u.K; k0 += 16u) {
    ${loadA[ta]}
    ${loadB[tb]}
    workgroupBarrier();
    for (var kk = 0u; kk < 16u; kk++) { acc += As[l.y * 16u + kk] * Bs[kk * 16u + l.x]; }
    workgroupBarrier();
  }
  let r = m0 + l.y; let c = n0 + l.x;
  if (r < u.M && c < u.N) {
    var v = acc;
    if ((u.flags & 1u) != 0u) { v += A[u.bias + c]; }
    let o = u.c + r * u.N + c;
    if ((u.flags & 2u) != 0u) { v += A[o]; }
    A[o] = v;
  }
}` };
  }
  K.matmul_nn = matmul('n', 'n');
  K.matmul_tn = matmul('t', 'n');
  K.matmul_nt = matmul('n', 't');

  // y[i] += bias[i % N] over n elements (kept for completeness; the matmuls fuse their bias).
  K.bias_add = { fields: ['y', 'bias', 'N', 'n'], src: `
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3u) {
  let i = g.x;
  if (i >= u.n) { return; }
  A[u.y + i] += A[u.bias + i % u.N];
}` };

  // db[c] = sum over M rows of dy[r, c]; one thread per column.
  K.bias_grad = { fields: ['dy', 'db', 'M', 'N'], src: `
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3u) {
  let c = g.x;
  if (c >= u.N) { return; }
  var acc = 0.0;
  for (var r = 0u; r < u.M; r++) { acc += A[u.dy + r * u.N + c]; }
  A[u.db + c] = acc;
}` };

  // out = a + b over n elements (residual stream).
  K.add = { fields: ['a', 'b', 'out', 'n'], src: `
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3u) {
  let i = g.x;
  if (i >= u.n) { return; }
  A[u.out + i] = A[u.a + i] + A[u.b + i];
}` };

  // gelu_tanh(v) = 0.5 v (1 + tanh(z/2)) = v * sigmoid(z), z = 2c(v + 0.044715 v^3), c = sqrt(2/pi).
  // The sigmoid form never overflows into NaN (exp(+big) = inf gives 0).
  const GELU = `
const GELU_C: f32 = 0.7978845608028654;
fn gelu_s(v: f32) -> f32 { return 1.0 / (1.0 + exp(-2.0 * GELU_C * (v + 0.044715 * v * v * v))); }`;
  K.gelu_fwd = { fields: ['x', 'y', 'n'], src: GELU + `
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3u) {
  let i = g.x;
  if (i >= u.n) { return; }
  let v = A[u.x + i];
  A[u.y + i] = v * gelu_s(v);
}` };
  // dy *= gelu'(x), in place: d/dv [v s(z)] = s + v s (1 - s) z'(v).
  K.gelu_bwd = { fields: ['x', 'dy', 'n'], src: GELU + `
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3u) {
  let i = g.x;
  if (i >= u.n) { return; }
  let v = A[u.x + i];
  let s = gelu_s(v);
  let dz = 2.0 * GELU_C * (1.0 + 3.0 * 0.044715 * v * v);
  A[u.dy + i] *= s + v * s * (1.0 - s) * dz;
}` };

  // Causal self-attention, one workgroup per (batch row, head), one thread per query position.
  // qkv [BT, 3D] (columns q | k | v, head h = cols h*HS..), att [B, H, T, T] probabilities, y [BT, D].
  K.attn_fwd = { fields: ['qkv', 'att', 'y'], src: `
var<workgroup> Ks: array<f32, T * HS>;
var<workgroup> Vs: array<f32, T * HS>;
@compute @workgroup_size(T)
fn main(@builtin(workgroup_id) w: vec3u, @builtin(local_invocation_id) l: vec3u) {
  let bh = w.x; let b = bh / H; let h = bh % H; let i = l.x;
  let base = u.qkv + (b * T + i) * 3u * D + h * HS;
  var q: array<f32, HS>;
  for (var e = 0u; e < HS; e++) {
    q[e] = A[base + e];
    Ks[i * HS + e] = A[base + D + e];
    Vs[i * HS + e] = A[base + 2u * D + e];
  }
  workgroupBarrier();
  var s: array<f32, T>;
  var mx = -3.0e38;
  for (var j = 0u; j <= i; j++) {
    var dot = 0.0;
    for (var e = 0u; e < HS; e++) { dot += q[e] * Ks[j * HS + e]; }
    s[j] = dot * SCALE;
    mx = max(mx, s[j]);
  }
  var sum = 0.0;
  for (var j = 0u; j <= i; j++) { s[j] = exp(s[j] - mx); sum += s[j]; }
  let inv = 1.0 / sum;
  let ao = u.att + (bh * T + i) * T;
  var y: array<f32, HS>;
  for (var j = 0u; j < T; j++) {
    var p = 0.0;
    if (j <= i) {
      p = s[j] * inv;
      for (var e = 0u; e < HS; e++) { y[e] += p * Vs[j * HS + e]; }
    }
    A[ao + j] = p;
  }
  let yo = u.y + (b * T + i) * D + h * HS;
  for (var e = 0u; e < HS; e++) { A[yo + e] = y[e]; }
}` };

  // Backward of attn_fwd. dy [BT, D] -> dqkv [BT, 3D].
  //   dP_ij = dy_i . v_j;  dS_ij = P_ij (dP_ij - sum_j' P_ij' dP_ij');
  //   dq_i = SCALE sum_j dS_ij k_j;  dk_j = SCALE sum_i dS_ij q_i;  dv_j = sum_i P_ij dy_i.
  // Phase 1: thread i owns query row i (dS row, dq_i). Phase 2: thread j owns key column j (dk_j, dv_j).
  // Workgroup memory: K, V and dS = (2 T HS + T T) floats (15 KB at T = 48).
  K.attn_bwd = { fields: ['qkv', 'att', 'dy', 'dqkv'], src: `
var<workgroup> Ks: array<f32, T * HS>;
var<workgroup> Vs: array<f32, T * HS>;
var<workgroup> dS: array<f32, T * T>;
@compute @workgroup_size(T)
fn main(@builtin(workgroup_id) w: vec3u, @builtin(local_invocation_id) l: vec3u) {
  let bh = w.x; let b = bh / H; let h = bh % H; let i = l.x;
  let base = u.qkv + (b * T + i) * 3u * D + h * HS;
  for (var e = 0u; e < HS; e++) {
    Ks[i * HS + e] = A[base + D + e];
    Vs[i * HS + e] = A[base + 2u * D + e];
  }
  workgroupBarrier();
  let ao = u.att + (bh * T + i) * T;
  let dyo = u.dy + (b * T + i) * D + h * HS;
  var dyi: array<f32, HS>;
  for (var e = 0u; e < HS; e++) { dyi[e] = A[dyo + e]; }
  var dp: array<f32, T>;
  var pdp = 0.0;
  for (var j = 0u; j <= i; j++) {
    var dot = 0.0;
    for (var e = 0u; e < HS; e++) { dot += dyi[e] * Vs[j * HS + e]; }
    dp[j] = dot;
    pdp += A[ao + j] * dot;
  }
  var dq: array<f32, HS>;
  for (var j = 0u; j < T; j++) {
    var ds = 0.0;
    if (j <= i) {
      ds = A[ao + j] * (dp[j] - pdp);
      for (var e = 0u; e < HS; e++) { dq[e] += ds * Ks[j * HS + e]; }
    }
    dS[i * T + j] = ds;
  }
  let dqo = u.dqkv + (b * T + i) * 3u * D + h * HS;
  for (var e = 0u; e < HS; e++) { A[dqo + e] = dq[e] * SCALE; }
  workgroupBarrier();
  // phase 2: column j = i
  let j = i;
  var dk: array<f32, HS>;
  var dv: array<f32, HS>;
  for (var r = j; r < T; r++) {
    let qo = u.qkv + (b * T + r) * 3u * D + h * HS;
    let p = A[u.att + (bh * T + r) * T + j];
    let ds = dS[r * T + j];
    let dro = u.dy + (b * T + r) * D + h * HS;
    for (var e = 0u; e < HS; e++) {
      dk[e] += ds * A[qo + e];
      dv[e] += p * A[dro + e];
    }
  }
  for (var e = 0u; e < HS; e++) { // row j == i: same row offset as dq
    A[dqo + D + e] = dk[e] * SCALE;
    A[dqo + 2u * D + e] = dv[e];
  }
}` };

  // Softmax cross-entropy over BT rows of V logits, in ONE workgroup (deterministic reduction order).
  // Targets < 0 are ignored. n = number of valid targets; dlogits = (softmax - onehot) / n, 0 on ignored rows.
  // loss[0] = sum nll / n, loss[1] = sum nll, loss[2] = n.
  K.xent_fwd_bwd = { fields: ['logits', 'dlogits', 'tgt', 'loss'], src: `
var<workgroup> red: array<f32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) l: vec3u) {
  let t = l.x;
  var c = 0.0;
  for (var r = t; r < BT; r += 256u) { if (I[u.tgt + r] >= 0) { c += 1.0; } }
  red[t] = c;
  workgroupBarrier();
  for (var s = 128u; s > 0u; s = s >> 1u) {
    if (t < s) { red[t] += red[t + s]; }
    workgroupBarrier();
  }
  let n = red[0];
  workgroupBarrier();
  let inv = 1.0 / max(n, 1.0);
  var part = 0.0;
  for (var r = t; r < BT; r += 256u) {
    let o = r * V;
    let tg = I[u.tgt + r];
    if (tg < 0) {
      for (var j = 0u; j < V; j++) { A[u.dlogits + o + j] = 0.0; }
      continue;
    }
    var mx = -3.0e38;
    for (var j = 0u; j < V; j++) { mx = max(mx, A[u.logits + o + j]); }
    var z = 0.0;
    for (var j = 0u; j < V; j++) { z += exp(A[u.logits + o + j] - mx); }
    part += log(z) + mx - A[u.logits + o + u32(tg)];
    let iz = 1.0 / z;
    for (var j = 0u; j < V; j++) {
      var p = exp(A[u.logits + o + j] - mx) * iz;
      if (j == u32(tg)) { p -= 1.0; }
      A[u.dlogits + o + j] = p * inv;
    }
  }
  red[t] = part;
  workgroupBarrier();
  for (var s = 128u; s > 0u; s = s >> 1u) {
    if (t < s) { red[t] += red[t + s]; }
    workgroupBarrier();
  }
  if (t == 0u) {
    A[u.loss] = red[0] / max(n, 1.0);
    A[u.loss + 1u] = red[0];
    A[u.loss + 2u] = n;
  }
}` };

  // Fused AdamW over every param float (P, G, m, v share one layout, so index i is the same param in each),
  // mirroring torch.optim.AdamW (foreach=False). The step's schedule row S = A[u.sched..+6] holds
  // [1 - lr*wd, lr / (1 - b1^t), sqrt(1 - b2^t), b1, b2, eps], written per step slot by gpu.js.
  K.adamw = { fields: ['p', 'g', 'm', 'v', 'n', 'sched'], src: `
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= u.n) { return; }
  let decay = A[u.sched]; let stepSize = A[u.sched + 1u]; let bc2s = A[u.sched + 2u];
  let b1 = A[u.sched + 3u]; let b2 = A[u.sched + 4u]; let eps = A[u.sched + 5u];
  let g = A[u.g + i];
  let p = A[u.p + i] * decay;
  var m = A[u.m + i];
  m = m + (g - m) * (1.0 - b1);
  let v = A[u.v + i] * b2 + g * g * (1.0 - b2);
  A[u.m + i] = m;
  A[u.v + i] = v;
  A[u.p + i] = p - stepSize * m / (sqrt(v) / bc2s + eps);
}` };

  // dst[0..n) = src[0..n) within the arena (e.g. the step's loss into its slot of the loss ring).
  K.copy = { fields: ['src', 'dst', 'n'], src: `
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3u) {
  let i = g.x;
  if (i >= u.n) { return; }
  A[u.dst + i] = A[u.src + i];
}` };

  // Header shared by every kernel: constants, bindings, and the kernel's uniform struct.
  function header(c, fields) {
    return `
const T: u32 = ${c.T}u;
const D: u32 = ${c.d}u;
const H: u32 = ${c.H}u;
const HS: u32 = ${c.d / c.H}u;
const V: u32 = ${c.V}u;
const B: u32 = ${c.B}u;
const BT: u32 = ${c.B * c.T}u;
const LN_EPS: f32 = 1e-5;
const SCALE: f32 = ${(1 / Math.sqrt(c.d / c.H)).toPrecision(17)};
struct U { ${fields.map((f) => f + ': u32').join(', ')} }
@group(0) @binding(0) var<storage, read_write> A: array<f32>;
@group(0) @binding(1) var<storage, read_write> I: array<i32>;
@group(0) @binding(2) var<uniform> u: U;
`;
  }

  TG.wgsl = {
    kernels: K,
    // c: {T, d, H, V, B}
    build(name, c) {
      const k = K[name];
      if (!k) throw new Error('wgsl: no kernel "' + name + '"');
      if (k.fields.length > 16) throw new Error('wgsl: kernel "' + name + '" has more than 16 uniforms');
      return header(c, k.fields) + k.src;
    },
  };
})(globalThis.TG = globalThis.TG || {});
