// A tiny fully connected network (2 inputs → hidden layers → 1 output logit), trained with Adam on full batches.
// Everything is plain arrays so we can push 26k grid points through it every frame while it trains.

function rng(seed) {
  return () => {
    seed = (seed + 0x6D2B79F5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
function gauss(r) { return Math.sqrt(-2 * Math.log(r() + 1e-12)) * Math.cos(2 * Math.PI * r()); }

// datasets: points in roughly [-1.6, 1.6]², label 1 = red, 0 = teal
const DATASETS = {
  xor(r) {
    const P = [];
    for (let i = 0; i < 200; i++) {
      const sx = i % 2 ? 1 : -1, sy = (i >> 1) % 2 ? 1 : -1;
      P.push([sx * 0.85 + gauss(r) * 0.28, sy * 0.85 + gauss(r) * 0.28, sx * sy > 0 ? 1 : 0]);
    }
    return P;
  },
  ring(r) {
    const P = [];
    for (let i = 0; i < 200; i++) {
      const inner = i % 2 === 0, a = r() * 2 * Math.PI;
      const rad = inner ? Math.sqrt(r()) * 0.55 : 1.05 + r() * 0.4;
      P.push([rad * Math.cos(a), rad * Math.sin(a), inner ? 1 : 0]);
    }
    return P;
  },
  moons(r) {
    const P = [];
    for (let i = 0; i < 200; i++) {
      const top = i % 2 === 0, a = r() * Math.PI;
      const x = top ? Math.cos(a) : 1 - Math.cos(a), y = top ? Math.sin(a) : 0.5 - Math.sin(a);
      P.push([(x - 0.5) * 1.3 + gauss(r) * 0.08, (y - 0.25) * 1.3 + gauss(r) * 0.08, top ? 1 : 0]);
    }
    return P;
  },
  spiral(r) {
    const P = [];
    for (let i = 0; i < 200; i++) {
      const k = i % 2, t = (i >> 1) / 100, a = t * 2.6 * Math.PI + k * Math.PI, rad = 0.18 + t * 1.35;
      P.push([rad * Math.cos(a) + gauss(r) * 0.05, rad * Math.sin(a) + gauss(r) * 0.05, k]);
    }
    return P;
  },
};

class Net {
  // sizes like [2, 3, 3, 1]; act 'tanh' | 'relu' for the hidden layers; the last layer is a plain logit
  constructor(sizes, act, seed) {
    this.sizes = sizes; this.act = act; this.L = sizes.length - 1;
    const r = rng(seed);
    this.W = []; this.b = []; this.mW = []; this.vW = []; this.mb = []; this.vb = []; this.t = 0;
    for (let l = 0; l < this.L; l++) {
      const nin = sizes[l], nout = sizes[l + 1], hidden = l < this.L - 1;
      const sc = Math.sqrt((hidden && act === 'relu' ? 2 : 1) / nin) * 1.2;
      this.W.push(Float64Array.from({ length: nout * nin }, () => gauss(r) * sc));
      this.b.push(new Float64Array(nout).fill(hidden && act === 'relu' ? 0.2 : 0));
      for (const k of ['mW', 'vW']) this[k].push(new Float64Array(nout * nin));
      for (const k of ['mb', 'vb']) this[k].push(new Float64Array(nout));
    }
    // scratch buffers: z[l] pre-activations, a[l] layer inputs (a[0] = x)
    this.z = sizes.slice(1).map(n => new Float64Array(n));
    this.a = sizes.map(n => new Float64Array(n));
  }
  f(v) { return this.act === 'tanh' ? Math.tanh(v) : v > 0 ? v : 0; }
  df(z, a) { return this.act === 'tanh' ? 1 - a * a : z > 0 ? 1 : 0; }
  // fills this.z / this.a; returns the output logit
  forward(x0, x1) {
    const { W, b, z, a, sizes, L } = this;
    a[0][0] = x0; a[0][1] = x1;
    for (let l = 0; l < L; l++) {
      const nin = sizes[l], nout = sizes[l + 1], Wl = W[l], inp = a[l], zl = z[l];
      for (let o = 0; o < nout; o++) {
        let s = b[l][o];
        for (let i = 0; i < nin; i++) s += Wl[o * nin + i] * inp[i];
        zl[o] = s;
        if (l < L - 1) a[l + 1][o] = this.f(s);
      }
    }
    return z[L - 1][0];
  }
  // one Adam step on the whole dataset; returns {loss, acc}
  step(data, lr) {
    const { W, b, z, a, sizes, L } = this;
    const gW = W.map(m => new Float64Array(m.length)), gb = b.map(v => new Float64Array(v.length));
    let loss = 0, correct = 0;
    for (const [x0, x1, y] of data) {
      const o = this.forward(x0, x1), p = 1 / (1 + Math.exp(-o));
      loss += -(y * Math.log(p + 1e-9) + (1 - y) * Math.log(1 - p + 1e-9));
      if ((p >= 0.5) === (y === 1)) correct++;
      let delta = [p - y];
      for (let l = L - 1; l >= 0; l--) {
        const nin = sizes[l], nout = sizes[l + 1], inp = a[l];
        for (let o2 = 0; o2 < nout; o2++) {
          gb[l][o2] += delta[o2];
          for (let i = 0; i < nin; i++) gW[l][o2 * nin + i] += delta[o2] * inp[i];
        }
        if (l > 0) {
          const nd = new Array(nin).fill(0);
          for (let i = 0; i < nin; i++) {
            let s = 0;
            for (let o2 = 0; o2 < nout; o2++) s += delta[o2] * W[l][o2 * nin + i];
            nd[i] = s * this.df(z[l - 1][i], a[l][i]);
          }
          delta = nd;
        }
      }
    }
    const n = data.length, b1 = 0.9, b2 = 0.999; this.t++;
    const c1 = 1 - Math.pow(b1, this.t), c2 = 1 - Math.pow(b2, this.t);
    const upd = (P, G, M, V, wd) => {
      for (let i = 0; i < P.length; i++) {
        const g = G[i] / n + wd * P[i];
        M[i] = b1 * M[i] + (1 - b1) * g; V[i] = b2 * V[i] + (1 - b2) * g * g;
        P[i] -= lr * (M[i] / c1) / (Math.sqrt(V[i] / c2) + 1e-8);
      }
    };
    for (let l = 0; l < L; l++) { upd(W[l], gW[l], this.mW[l], this.vW[l], 1e-3); upd(b[l], gb[l], this.mb[l], this.vb[l], 0); }
    return { loss: loss / n, acc: correct / n };
  }
}

const lrFor = act => (act === 'relu' ? 0.02 : 0.05);
// train until the data is separated (100% and loss < 0.15), at most maxSteps full-batch steps.
// Stopping early keeps the weights moderate: overtrained tanh saturates and crushes the paper into corners.
function fitQuick(net, data, maxSteps = 1500) {
  let m = { loss: NaN, acc: 0 }, s = 0;
  for (; s < maxSteps; s++) { m = net.step(data, lrFor(net.act)); if (m.acc === 1 && m.loss < 0.15) { s++; break; } }
  return { steps: s, loss: m.loss, acc: m.acc };
}
