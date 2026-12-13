// Prototype learner for the article, graded against the exact 3×3 solver.
// node _ref/train.mjs [seed] [games] [hidden]
// Learner A: a value net V(edges) = expected (my boxes − theirs) from here, trained by self-play with one-step
// lookahead targets (TD, max backup). Moves: argmax over edges of (k + V(next)) if it completes k boxes, else −V(next).
const seed = +(process.argv[2] || 1), GAMES = +(process.argv[3] || 20000), HID = +(process.argv[4] || 64);
const m = 3, n = 3, H = (m + 1) * n, E = H + m * (n + 1), NB = m * n;
const h = (r, c) => r * n + c, v = (r, c) => H + r * (n + 1) + c;
const boxes = []; for (let r = 0; r < m; r++) for (let c = 0; c < n; c++) boxes.push([h(r, c), h(r + 1, c), v(r, c), v(r, c + 1)].reduce((a, e) => a | (1 << e), 0));
const byEdge = Array.from({ length: E }, (_, e) => boxes.filter(b => b & (1 << e)));
const FULL = (1 << E) - 1;
const gain = (s, e) => { const t = s | (1 << e); let k = 0; for (const x of byEdge[e]) if ((t & x) === x) k++; return k; };

// exact solve (the grader)
const V = new Int8Array(1 << E);
for (let s = FULL - 1; s >= 0; s--) { let best = -127; for (let e = 0; e < E; e++) { if (s >> e & 1) continue; const k = gain(s, e), val = k ? k + V[s | 1 << e] : -V[s | 1 << e]; if (val > best) best = val; } V[s] = best; }
const exactQ = (s, e) => { const k = gain(s, e); return k ? k + V[s | 1 << e] : -V[s | 1 << e]; };

// rng
let st = seed >>> 0 || 1; const rnd = () => { st ^= st << 13; st >>>= 0; st ^= st >> 17; st ^= st << 5; st >>>= 0; return st / 4294967296; };
const randn = () => Math.sqrt(-2 * Math.log(rnd() + 1e-12)) * Math.cos(2 * Math.PI * rnd());

// MLP E → HID → HID → 1, ReLU, Adam
function layer(i, o) { const s = Math.sqrt(2 / i); return { W: Float32Array.from({ length: i * o }, () => randn() * s), b: new Float32Array(o), i, o }; }
const L = [layer(E, HID), layer(HID, HID), layer(HID, 1)];
L[2].W.forEach((_, j) => (L[2].W[j] *= 0.1));
const P = L.flatMap(l => [l.W, l.b]), M1 = P.map(p => new Float32Array(p.length)), M2 = P.map(p => new Float32Array(p.length)), G = P.map(p => new Float32Array(p.length));
const SCALE = NB;
function forward(s, keep) {
  let x = new Float32Array(E); for (let e = 0; e < E; e++) x[e] = s >> e & 1;
  const acts = [x];
  for (let li = 0; li < L.length; li++) {
    const l = L[li], y = new Float32Array(l.o);
    for (let o = 0; o < l.o; o++) { let a = l.b[o]; for (let i = 0; i < l.i; i++) a += x[i] * l.W[i * l.o + o]; y[o] = li < L.length - 1 ? Math.max(0, a) : a; }
    x = y; acts.push(y);
  }
  return keep ? acts : x[0];
}
const val = s => (s === FULL ? 0 : forward(s) * SCALE);
function backward(acts, g) {
  let d = new Float32Array([g]);
  for (let li = L.length - 1; li >= 0; li--) {
    const l = L[li], x = acts[li], y = acts[li + 1], dx = new Float32Array(l.i), gW = G[2 * li], gb = G[2 * li + 1];
    if (li < L.length - 1) for (let o = 0; o < l.o; o++) if (y[o] <= 0) d[o] = 0;
    for (let o = 0; o < l.o; o++) { gb[o] += d[o]; for (let i = 0; i < l.i; i++) { gW[i * l.o + o] += x[i] * d[o]; dx[i] += l.W[i * l.o + o] * d[o]; } }
    d = dx;
  }
}
let tstep = 0; const LR = 1e-3;
function adam(bs) {
  tstep++; const b1 = 0.9, b2 = 0.999, c1 = 1 - b1 ** tstep, c2 = 1 - b2 ** tstep;
  for (let p = 0; p < P.length; p++) { const w = P[p], g = G[p], m1 = M1[p], m2 = M2[p];
    for (let j = 0; j < w.length; j++) { const gj = g[j] / bs; m1[j] = b1 * m1[j] + (1 - b1) * gj; m2[j] = b2 * m2[j] + (1 - b2) * gj * gj; w[j] -= LR * (m1[j] / c1) / (Math.sqrt(m2[j] / c2) + 1e-8); g[j] = 0; } }
}

const legal = s => { const out = []; for (let e = 0; e < E; e++) if (!(s >> e & 1)) out.push(e); return out; };
const q = (s, e) => { const k = gain(s, e), t = s | 1 << e; return k ? k + val(t) : -val(t); };
function best(s) { let be = -1, bq = -1e9; for (const e of legal(s)) { const x = q(s, e); if (x > bq) { bq = x; be = e; } } return [be, bq]; }

// opponents
const randomMove = s => { const l = legal(s); return l[Math.floor(rnd() * l.length)]; };
function greedyMove(s) { // take a box if you can; else avoid giving one (a third side); else random
  const l = legal(s), take = l.filter(e => gain(s, e)); if (take.length) return take[Math.floor(rnd() * take.length)];
  const safe = l.filter(e => !byEdge[e].some(b => { const t = s | 1 << e; let c = 0; for (let j = 0; j < E; j++) if ((b >> j & 1) && (t >> j & 1)) c++; return c === 3; }));
  const pool = safe.length ? safe : l; return pool[Math.floor(rnd() * pool.length)];
}
function play(p0, p1) { // returns box margin for p0
  let s = 0, turn = 0, score = [0, 0];
  while (s !== FULL) { const e = (turn ? p1 : p0)(s), k = gain(s, e); s |= 1 << e; score[turn] += k; if (!k) turn ^= 1; }
  return score[0] - score[1];
}
const netMove = s => best(s)[0];

// test sets from the solver: positions where declining is the only right answer, and positions from greedy-vs-greedy games
const declineSet = [], playSet = [];
while (declineSet.length < 2000) {
  const s = Math.floor(rnd() * FULL); let g = -127, o = -127;
  for (const e of legal(s)) { const x = exactQ(s, e); if (gain(s, e)) g = Math.max(g, x); else o = Math.max(o, x); }
  if (g > -127 && o > g) declineSet.push(s);
}
for (let i = 0; i < 400; i++) { let s = 0; while (s !== FULL) { if (rnd() < 0.3 && legal(s).length > 1) playSet.push(s); s |= 1 << greedyMove(s); } }
const pctOptimal = set => { let ok = 0; for (const s of set) { const e = netMove(s); if (exactQ(s, e) === V[s]) ok++; } return (100 * ok / set.length).toFixed(1); };
// "real" sacrifices: positions in greedy-vs-greedy games where declining is the only right answer
const realDecl = playSet.filter(s => { let g = -127, o = -127; for (const e of legal(s)) { const x = exactQ(s, e); if (gain(s, e)) g = Math.max(g, x); else o = Math.max(o, x); } return g > -127 && o > g; });

function evaluate(gi, t0) {
  let mg = 0, wg = 0, mr = 0, mp = 0; const R = 100;
  for (let i = 0; i < R; i++) { const a = play(netMove, greedyMove), b = -play(greedyMove, netMove); mg += a + b; wg += (a > 0) + (b > 0); mr += play(netMove, randomMove) - play(randomMove, netMove); }
  console.log(`games ${String(gi).padStart(6)} ${((Date.now() - t0) / 1000).toFixed(0).padStart(4)}s | optimal moves: in play ${pctOptimal(playSet)}%  sacrifice ${pctOptimal(declineSet)}%  real-sacrifice ${pctOptimal(realDecl)}% | vs greedy: wins ${(100 * wg / (2 * R)).toFixed(0)}% margin ${(mg / (2 * R)).toFixed(2)} | vs random margin ${(mr / (2 * R)).toFixed(2)}`);
}

console.log(`seed ${seed}, hidden ${HID}, test: ${playSet.length} play positions, ${realDecl.length} real sacrifices, ${declineSet.length} random sacrifices`);
const t0 = Date.now(), EPS = 0.1, BS = 32;
let buf = [];
evaluate(0, t0);
for (let gi = 1; gi <= GAMES; gi++) {
  let s = 0;
  while (s !== FULL) {
    const [be, bq] = best(s);
    buf.push([s, bq / SCALE]);
    const e = rnd() < EPS ? randomMove(s) : be;
    s |= 1 << e;
    if (buf.length === BS) { for (const [x, tgt] of buf) { const acts = forward(x, true); backward(acts, acts[acts.length - 1][0] - tgt); } adam(BS); buf = []; }
  }
  if (gi % (GAMES / 10) === 0) evaluate(gi, t0);
}
