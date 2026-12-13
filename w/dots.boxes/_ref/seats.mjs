// The trained table against the perfect player, per seat.  node --max-old-space-size=4096 _ref/seats.mjs
import fs from 'node:fs'; import vm from 'node:vm';
const ctx = vm.createContext({ console }); vm.runInContext(fs.readFileSync(new URL('../game.js', import.meta.url), 'utf8'), ctx);
const { DB } = ctx, G = DB.board(3, 3), S = DB.solver(G); while (!S.step(1 << 22));
const perfect = DB.perfectPlayer(G, S.V);
for (const seed of [1, 2, 3]) {
  const L = DB.table(G), r = DB.rng(seed); for (let i = 0; i < 1e7; i++) L.selfPlay(r, 0.1);
  const res = { first: [], second: [] };
  for (let i = 0; i < 300; i++) { res.first.push(DB.match(G, L.player, perfect, r).margin); res.second.push(-DB.match(G, perfect, L.player, r).margin); }
  const sum = a => `wins ${a.filter(x => x > 0).length}/300, losses ${a.filter(x => x < 0).length}, avg margin ${(a.reduce((x, y) => x + y, 0) / a.length).toFixed(2)}`;
  console.log(`seed ${seed}: table moving first (a lost seat, perfect −3): ${sum(res.first)} | table moving second (the winning seat, perfect +3): ${sum(res.second)}`);
}
