// Shared math for the neural network article. Plain JS, no dependencies.
// Loaded as a classic <script> in the page, and require()-able from node for tests.

function rng(seed) {
  return function () {
    seed |= 0; seed = (seed + 0x6D2B79F5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
function gauss(r) { let u = 0; while (!u) u = r(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * r()); }
const sig = z => 1 / (1 + Math.exp(-z));

// f: activation, d: derivative given (z, a=f(z)), view: maps output to 0..1 for coloring (0.5 = neutral)
const ACTS = {
  sigmoid: { f: sig, d: (_z, a) => a * (1 - a), view: a => 0.5 + a / 2 },
  tanh: { f: Math.tanh, d: (_z, a) => 1 - a * a, view: a => (a + 1) / 2 },
  relu: { f: z => (z > 0 ? z : 0), d: z => (z > 0 ? 1 : 0), view: a => 0.5 + Math.min(a, 2) / 4 },
  linear: { f: z => z, d: () => 1, view: a => 0.5 + clamp(a, -2, 2) / 4 },
};

function makeData(kind, n = 200, noise = 0.2, seed = 7) {
  const r = rng(seed), pts = [], J = () => gauss(r) * noise * 0.18, U = () => r() * 2 - 1;
  if (kind === 'blobs') {
    const s = 0.13 + noise * 0.15;
    for (let i = 0; i < n; i++) { const l = i % 2; pts.push({ x: (l ? 0.42 : -0.42) + gauss(r) * s, y: (l ? 0.38 : -0.38) + gauss(r) * s, l }); }
  } else if (kind === 'xor') {
    while (pts.length < n) {
      const x = U() * 0.95, y = U() * 0.95;
      if (Math.abs(x) < 0.08 || Math.abs(y) < 0.08) continue;
      pts.push({ x: x + J(), y: y + J(), l: x * y < 0 ? 1 : 0 });
    }
  } else if (kind === 'xor4') { // classic XOR: four clusters, opposite corners share a label
    for (let i = 0; i < n; i++) {
      const sx = i % 2 ? 1 : -1, sy = (i >> 1) % 2 ? 1 : -1;
      pts.push({ x: sx * 0.5 + gauss(r) * 0.13, y: sy * 0.5 + gauss(r) * 0.13, l: sx * sy < 0 ? 1 : 0 });
    }
  } else if (kind === 'circle') {
    for (let i = 0; i < n; i++) {
      const l = i % 2, rad = l ? Math.sqrt(r()) * 0.4 : 0.62 + r() * 0.33, a = r() * 2 * Math.PI;
      pts.push({ x: rad * Math.cos(a) + J(), y: rad * Math.sin(a) + J(), l });
    }
  } else if (kind === 'spiral') {
    const m = n / 2;
    for (let c = 0; c < 2; c++) for (let i = 0; i < m; i++) {
      const t = i / m, rad = 0.08 + 0.84 * t, a = t * 1.5 * 2 * Math.PI + c * Math.PI;
      pts.push({ x: rad * Math.cos(a) + J() * 0.6, y: rad * Math.sin(a) + J() * 0.6, l: c });
    }
  }
  for (const p of pts) { p.x = clamp(p.x, -0.98, 0.98); p.y = clamp(p.y, -0.98, 0.98); }
  return pts;
}

// Fully-connected network: 2 inputs -> hidden layers (act) -> 1 sigmoid output.
// W[l] has shape (sizes[l], sizes[l-1]); W[0] and b[0] are unused (null).
class Net {
  constructor(sizes, act = 'tanh', seed = 1) {
    this.sizes = sizes; this.act = act; this.mask = null;
    const r = rng(seed);
    this.W = [null]; this.b = [null];
    for (let l = 1; l < sizes.length; l++) {
      const fin = sizes[l - 1], sc = Math.sqrt((act === 'relu' ? 2 : 1) / fin) * (act === 'sigmoid' ? 2 : 1);
      this.W.push(Array.from({ length: sizes[l] }, () => Array.from({ length: fin }, () => gauss(r) * sc)));
      this.b.push(Array.from({ length: sizes[l] }, () => (act === 'relu' && l < sizes.length - 1 ? 0.1 : 0)));
    }
  }
  load({ sizes, W, b }) { // from a python export: W/b are lists without the leading null
    this.sizes = sizes; this.W = [null, ...W]; this.b = [null, ...b]; this.mask = null; return this;
  }
  forward(x, y) {
    const L = this.sizes.length, A = [[x, y]], Z = [null], f = ACTS[this.act].f;
    for (let l = 1; l < L; l++) {
      const W = this.W[l], b = this.b[l], prev = A[l - 1], last = l === L - 1;
      const z = new Array(W.length), a = new Array(W.length);
      for (let j = 0; j < W.length; j++) {
        let s = b[j]; const wj = W[j];
        for (let i = 0; i < prev.length; i++) s += wj[i] * prev[i];
        z[j] = s; a[j] = last ? sig(s) : f(s);
        if (this.mask && this.mask[l] && this.mask[l][j] === 0) a[j] = 0;
      }
      Z.push(z); A.push(a);
    }
    return { A, Z };
  }
  predict(x, y) { const { A } = this.forward(x, y); return A[A.length - 1][0]; }
  nParams() { let n = 0; for (let l = 1; l < this.sizes.length; l++) n += this.sizes[l] * (this.sizes[l - 1] + 1); return n; }
  trainBatch(pts, lr) {
    const L = this.sizes.length, act = ACTS[this.act];
    const gW = this.W.map(m => m && m.map(row => row.map(() => 0)));
    const gb = this.b.map(v => v && v.map(() => 0));
    for (const p of pts) {
      const { A, Z } = this.forward(p.x, p.y);
      let delta = [A[L - 1][0] - p.l]; // dLoss/dz at the output (sigmoid + cross-entropy)
      for (let l = L - 1; l >= 1; l--) {
        const W = this.W[l], prev = A[l - 1];
        for (let j = 0; j < delta.length; j++) {
          gb[l][j] += delta[j];
          const g = gW[l][j];
          for (let i = 0; i < prev.length; i++) g[i] += delta[j] * prev[i];
        }
        if (l > 1) {
          const nd = new Array(prev.length);
          for (let i = 0; i < prev.length; i++) {
            let s = 0;
            for (let j = 0; j < delta.length; j++) s += W[j][i] * delta[j];
            const off = this.mask && this.mask[l - 1] && this.mask[l - 1][i] === 0;
            nd[i] = off ? 0 : s * act.d(Z[l - 1][i], prev[i]);
          }
          delta = nd;
        }
      }
    }
    const k = lr / pts.length;
    for (let l = 1; l < L; l++) for (let j = 0; j < this.W[l].length; j++) {
      this.b[l][j] -= k * gb[l][j];
      for (let i = 0; i < this.W[l][j].length; i++) this.W[l][j][i] -= k * gW[l][j][i];
    }
  }
  evaluate(pts) {
    let s = 0, c = 0;
    for (const p of pts) {
      const q = clamp(this.predict(p.x, p.y), 1e-7, 1 - 1e-7);
      s += p.l ? -Math.log(q) : -Math.log(1 - q);
      if ((q >= 0.5) === (p.l === 1)) c++;
    }
    return { loss: s / pts.length, acc: c / pts.length };
  }
}
function shuffle(a, r) { for (let i = a.length - 1; i > 0; i--) { const j = Math.floor(r() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; } return a; }
function trainEpoch(net, pts, lr, r, batch = 16) {
  const order = shuffle(pts.slice(), r);
  for (let i = 0; i < order.length; i += batch) net.trainBatch(order.slice(i, i + batch), lr);
}

// 1-D curve model: yhat(x) = c + sum_i v_i * f(w_i * x + b_i), trained with mean squared error.
const TARGETS = {
  bump: x => Math.exp(-x * x),
  sine: x => 0.8 * Math.sin(1.6 * x),
  step: x => (x > 0.5 ? 1 : 0),
  valley: x => Math.abs(x) / 2 - 0.5,
};
class Curve {
  constructor(n, act = 'tanh', seed = 1) {
    const r = rng(seed);
    this.n = n; this.act = act; this.w = []; this.b = []; this.v = []; this.c = 0;
    for (let i = 0; i < n; i++) {
      const w = (r() < 0.5 ? -1 : 1) * (0.8 + r() * 1.2), centre = -2.4 + 4.8 * (i + 0.5) / n;
      this.w.push(w); this.b.push(-w * centre); this.v.push((r() * 2 - 1) * 0.6);
    }
  }
  unit(i, x) { return ACTS[this.act].f(this.w[i] * x + this.b[i]); }
  predict(x) { let s = this.c; for (let i = 0; i < this.n; i++) s += this.v[i] * this.unit(i, x); return s; }
  loss(xs, ys) { let s = 0; for (let k = 0; k < xs.length; k++) s += (this.predict(xs[k]) - ys[k]) ** 2; return s / xs.length; }
  step(xs, ys, lr) {
    const A = ACTS[this.act], n = this.n, N = xs.length;
    const gw = new Array(n).fill(0), gb = new Array(n).fill(0), gv = new Array(n).fill(0);
    let gc = 0;
    for (let k = 0; k < N; k++) {
      const x = xs[k], z = new Array(n), a = new Array(n);
      let yhat = this.c;
      for (let i = 0; i < n; i++) { z[i] = this.w[i] * x + this.b[i]; a[i] = A.f(z[i]); yhat += this.v[i] * a[i]; }
      const e = 2 * (yhat - ys[k]) / N;
      gc += e;
      for (let i = 0; i < n; i++) { gv[i] += e * a[i]; const g = e * this.v[i] * A.d(z[i], a[i]); gw[i] += g * x; gb[i] += g; }
    }
    for (let i = 0; i < n; i++) { this.w[i] -= lr * gw[i]; this.b[i] -= lr * gb[i]; this.v[i] -= lr * gv[i]; }
    this.c -= lr * gc;
  }
}

if (typeof module !== 'undefined') module.exports = { rng, gauss, sig, clamp, ACTS, makeData, Net, trainEpoch, TARGETS, Curve };
