// Measure the search player (safe moves, then exact endgame search) on 3×3 and 4×4.  node _ref/search.mjs
import fs from 'node:fs'; import vm from 'node:vm';
const ctx = vm.createContext({ console }); vm.runInContext(fs.readFileSync(new URL('../game.js', import.meta.url), 'utf8'), ctx);
const { DB } = ctx, r = DB.rng(1);
function bout(G, a, b, R, label) {
  let w = 0, mg = 0, t0 = Date.now();
  for (let i = 0; i < R; i++) { const x = DB.match(G, a, b, r).margin, y = -DB.match(G, b, a, r).margin; w += (x > 0) + (y > 0); mg += x + y; }
  console.log(`${label.padEnd(36)} wins ${(100 * w / (2 * R)).toFixed(0).padStart(3)}%  margin ${(mg / (2 * R)).toFixed(2).padStart(6)}  (${((Date.now() - t0) / (2 * R)).toFixed(0)} ms/game)`);
}
const G3 = DB.board(3, 3), S = DB.solver(G3); while (!S.step(1 << 22));
const perfect = DB.perfectPlayer(G3, S.V); let search = DB.searchPlayer();
console.log('3×3 solver: first player', S.V[0]);
bout(G3, DB.greedyPlayer, DB.randomPlayer, 300, '3×3 greedy vs random');
bout(G3, search, DB.greedyPlayer, 300, '3×3 search vs greedy');
bout(G3, search, perfect, 300, '3×3 search vs perfect');
bout(G3, perfect, DB.greedyPlayer, 300, '3×3 perfect vs greedy');
const G4 = DB.board(4, 4);
// endgame size on 4×4: undrawn edges when safe moves run out
let sizes = [];
for (let i = 0; i < 200; i++) { const g = DB.newGame(G4); while (!DB.over(g)) { const l = DB.legalA(G4, g.d); if (!l.some(e => !DB.gainA(G4, g.d, e) && !DB.givesA(G4, g.d, e))) { sizes.push(l.length); break; } DB.play(g, DB.greedyPlayer(G4, g.d, r)); } }
sizes.sort((a, b) => a - b); console.log('4×4 undrawn edges when the endgame starts: median', sizes[100], 'max', sizes[199]);
bout(G4, DB.greedyPlayer, DB.randomPlayer, 100, '4×4 greedy vs random');
search = DB.searchPlayer(); let maxMemo = 0; const s4 = (G, d, r) => { const e = search(G, d, r); maxMemo = Math.max(maxMemo, search.memo()); return e; };
bout(G4, s4, DB.greedyPlayer, 100, '4×4 search vs greedy');
console.log('4×4 endgame searches', search.stats.calls, 'gave up', search.stats.gaveUp, 'largest memo', maxMemo);
