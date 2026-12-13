// Learner T: a table with one value per position (all 2^24), trained by self-play with one-step lookahead (max backup).
// node _ref/table.mjs [seed] [games] [eps]
const seed = +(process.argv[2] || 1), GAMES = +(process.argv[3] || 2e6), EPS = +(process.argv[4] || 0.1);
const m = 3, n = 3, H = (m + 1) * n, E = H + m * (n + 1), NB = m * n, FULL = (1 << E) - 1;
const h = (r, c) => r * n + c, v = (r, c) => H + r * (n + 1) + c;
const boxes = []; for (let r = 0; r < m; r++) for (let c = 0; c < n; c++) boxes.push([h(r, c), h(r + 1, c), v(r, c), v(r, c + 1)].reduce((a, e) => a | (1 << e), 0));
const byEdge = Array.from({ length: E }, (_, e) => boxes.filter(b => b & (1 << e)));
const gain = (s, e) => { const t = s | (1 << e); let k = 0; for (const x of byEdge[e]) if ((t & x) === x) k++; return k; };
const V = new Int8Array(1 << E);
for (let s = FULL - 1; s >= 0; s--) { let best = -127; for (let e = 0; e < E; e++) { if (s >> e & 1) continue; const k = gain(s, e), x = k ? k + V[s | 1 << e] : -V[s | 1 << e]; if (x > best) best = x; } V[s] = best; }
const exactQ = (s, e) => { const k = gain(s, e); return k ? k + V[s | 1 << e] : -V[s | 1 << e]; };
let st = seed >>> 0 || 1; const rnd = () => { st ^= st << 13; st >>>= 0; st ^= st >> 17; st ^= st << 5; st >>>= 0; return st / 4294967296; };
const T = new Float32Array(1 << E), seen = new Uint8Array(1 << E);
const legal = s => { const o = []; for (let e = 0; e < E; e++) if (!(s >> e & 1)) o.push(e); return o; };
const q = (s, e) => { const k = gain(s, e), t = s | 1 << e; return k ? k + T[t] : -T[t]; };
function best(s) { let be = -1, bq = -1e9, ties = 0; for (let e = 0; e < E; e++) { if (s >> e & 1) continue; const x = q(s, e); if (x > bq + 1e-6) { bq = x; be = e; ties = 1; } else if (x > bq - 1e-6 && rnd() < 1 / ++ties) be = e; } return [be, bq]; }
const randomMove = s => { const l = legal(s); return l[Math.floor(rnd() * l.length)]; };
function greedyMove(s) {
  const l = legal(s), take = l.filter(e => gain(s, e)); if (take.length) return take[Math.floor(rnd() * take.length)];
  const safe = l.filter(e => !byEdge[e].some(b => { let c = 0, bb = b & (s | 1 << e); while (bb) { bb &= bb - 1; c++; } return c === 3; }));
  const pool = safe.length ? safe : l; return pool[Math.floor(rnd() * pool.length)];
}
const perfectMove = s => { const l = legal(s), bestv = V[s], ok = l.filter(e => exactQ(s, e) === bestv); return ok[Math.floor(rnd() * ok.length)]; };
const netMove = s => best(s)[0];
const isSacrifice = s => { let g = -127, o = -127; for (let e = 0; e < E; e++) { if (s >> e & 1) continue; const x = exactQ(s, e); if (gain(s, e)) g = Math.max(g, x); else o = Math.max(o, x); } return g > -127 && o > g; };
// play p0 vs p1; record per-move optimality of the learner (who = 0 or 1)
function play(p0, p1, who, stats) {
  let s = 0, turn = 0, sc = [0, 0];
  while (s !== FULL) {
    const e = (turn ? p1 : p0)(s);
    if (stats && turn === who) { const ok = exactQ(s, e) === V[s]; stats.n++; stats.ok += ok; if (isSacrifice(s)) { stats.sn++; stats.sok += ok; } }
    const k = gain(s, e); s |= 1 << e; sc[turn] += k; if (!k) turn ^= 1;
  }
  return sc[0] - sc[1];
}
function evaluate(gi, t0) {
  const R = 300, out = [];
  for (const [name, opp] of [['greedy', greedyMove], ['perfect', perfectMove]]) {
    const st2 = { n: 0, ok: 0, sn: 0, sok: 0 }; let w = 0, mg = 0;
    for (let i = 0; i < R; i++) { const a = play(netMove, opp, 0, st2), b = -play(opp, netMove, 1, st2); w += (a > 0) + (b > 0); mg += a + b; }
    out.push(`vs ${name}: win ${(100 * w / (2 * R)).toFixed(0)}% margin ${(mg / (2 * R)).toFixed(2).padStart(5)} optimal ${(100 * st2.ok / st2.n).toFixed(1)}% sacrifice ${st2.sok}/${st2.sn}`);
  }
  let vis = 0; for (let i = 0; i < seen.length; i += 64) vis += seen[i]; 
  console.log(`games ${String(gi).padStart(8)} ${((Date.now() - t0) / 1000).toFixed(0).padStart(4)}s visited~${(vis * 64 / 1e6).toFixed(2)}M | ${out.join(' | ')}`);
}
const t0 = Date.now(); let firstSac = 0;
console.log(`seed ${seed} eps ${EPS}`);
evaluate(0, t0);
const marks = new Set([1e3, 3e3, 1e4, 3e4, 1e5, 3e5, 1e6, 3e6, 1e7, 2e7]);
for (let gi = 1; gi <= GAMES; gi++) {
  let s = 0;
  while (s !== FULL) {
    const [be, bq] = best(s);
    T[s] = bq; seen[s] = 1;
    if (!firstSac && gain(s, be) === 0 && legal(s).some(e => gain(s, e)) && exactQ(s, be) === V[s] && isSacrifice(s)) { firstSac = gi; console.log(`  first correct sacrifice in self-play: game ${gi}`); }
    s |= 1 << (rnd() < EPS ? randomMove(s) : be);
  }
  if (marks.has(gi)) evaluate(gi, t0);
}
