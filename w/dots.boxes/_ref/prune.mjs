// Is EVERY "capture whose edge doesn't give the neighbouring box a third side" always optimal? Exhaustive on 3×3.
import fs from 'node:fs'; import vm from 'node:vm';
const ctx = vm.createContext({ console }); vm.runInContext(fs.readFileSync(new URL('../game.js', import.meta.url), 'utf8'), ctx);
const { DB } = ctx, G = DB.board(3, 3), S = DB.solver(G); while (!S.step(1 << 22));
const V = S.V; let pos = 0, bad = 0, ex = -1, cov = 0;
for (let s = 0; s < G.FULL; s++) {
  let has = false, applies = false, wrong = false;
  for (let e = 0; e < G.E; e++) { if ((s >>> e) & 1 || !DB.gainM(G, s, e)) continue; has = true;
    // the rule: e completes a box and leaves no box with exactly 3 sides; EVERY such capture must be optimal
    if (!DB.givesM(G, s, e)) { applies = true; if (DB.qOf(G, V, s, e) !== V[s]) wrong = true; } }
  if (!has) continue; pos++; if (!applies) continue; cov++;
  if (wrong) { bad++; if (ex < 0) ex = s; }
}
console.log(`positions with a capture: ${pos}; rule applies in ${cov} (${(100 * cov / pos).toFixed(1)}%); rule wrong in ${bad}${bad ? ' e.g. ' + ex : ''}`);
