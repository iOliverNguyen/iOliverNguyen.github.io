// The table learner exactly as the page runs it (game.js, Int8 values).  node _ref/learn.mjs [seed] [games]
import fs from 'node:fs'; import vm from 'node:vm';
const ctx = vm.createContext({ console }); vm.runInContext(fs.readFileSync(new URL('../game.js', import.meta.url), 'utf8'), ctx);
const { DB } = ctx, seed = +(process.argv[2] || 1), GAMES = +(process.argv[3] || 1e7), r = DB.rng(seed);
const G = DB.board(3, 3), S = DB.solver(G); while (!S.step(1 << 22)); const V = S.V;
const L = DB.table(G), perfect = DB.perfectPlayer(G, V), learner = L.player;
function vs(opp, R) {
  let w = 0, mg = 0, n = 0, ok = 0, sn = 0, sok = 0;
  const watch = p => (G2, d, rr) => { const e = p(G2, d, rr), s = DB.toMask(d), good = DB.qOf(G, V, s, e) === V[s]; n++; ok += good; if (DB.isSacrifice(G, V, s)) { sn++; sok += good; } return e; };
  for (let i = 0; i < R; i++) { const a = DB.match(G, watch(learner), opp, r).margin, b = -DB.match(G, opp, watch(learner), r).margin; w += (a > 0) + (b > 0); mg += a + b; }
  return `win ${(100 * w / (2 * R)).toFixed(0)}% margin ${(mg / (2 * R)).toFixed(2)} optimal ${(100 * ok / n).toFixed(1)}% sacrifices ${sok}/${sn}`;
}
const marks = new Set([1e4, 3e4, 1e5, 3e5, 1e6, 3e6, 1e7]), t0 = Date.now(); let first = 0;
for (let g = 1; g <= GAMES; g++) {
  const tr = L.selfPlay(r, 0.1);
  if (!first) for (const m of tr) if (m.e === m.greedy && !DB.gainM(G, m.s, m.e) && DB.isSacrifice(G, V, m.s) && DB.qOf(G, V, m.s, m.e) === V[m.s]) { first = g; console.log('first correct sacrifice in self-play: game', g); break; }
  if (marks.has(g)) console.log(`games ${String(g).padStart(8)} ${((Date.now() - t0) / 1000).toFixed(0).padStart(3)}s visited ${(L.stats().visited / 1e6).toFixed(2)}M | vs greedy: ${vs(DB.greedyPlayer, 300)} | vs perfect: ${vs(perfect, 300)}`);
}
