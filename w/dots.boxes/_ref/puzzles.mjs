// Mine "greedy trap" puzzles: from greedy-vs-greedy games, positions where every box-taking move loses the game
// (with the score so far) and some refusal wins it.  node _ref/puzzles.mjs
import fs from 'node:fs'; import vm from 'node:vm';
const ctx = vm.createContext({ console }); vm.runInContext(fs.readFileSync(new URL('../game.js', import.meta.url), 'utf8'), ctx);
const { DB } = ctx, G = DB.board(3, 3), S = DB.solver(G); while (!S.step(1 << 22)); const V = S.V, r = DB.rng(7);
function draw(d, owner, mark) {
  const out = [];
  for (let row = 0; row <= 3; row++) {
    let l = ''; for (let c = 0; c < 3; c++) { const e = row * 3 + c; l += '·' + (d[e] ? '───' : mark.includes(e) ? ' * ' : '   '); } out.push(l + '·');
    if (row < 3) { let l2 = ''; for (let c = 0; c <= 3; c++) { const e = 12 + row * 4 + c; l2 += (d[e] ? '│' : mark.includes(e) ? '*' : ' ') + (c < 3 ? (owner[row * 3 + c] < 0 ? '   ' : owner[row * 3 + c] === 0 ? ' A ' : ' B ') : ''); } out.push(l2); }
  }
  return out.join('\n');
}
const found = [], seen = new Set();
for (let i = 0; i < 4000 && found.length < 400; i++) {
  const g = DB.newGame(G);
  while (!DB.over(g)) {
    const s = DB.toMask(g.d);
    if (!seen.has(s) && DB.isSacrifice(G, V, s)) {
      seen.add(s);
      const me = g.score[g.turn], them = g.score[1 - g.turn], left = G.NB - me - them;
      const fin = q => me + (left + q) / 2; // my final boxes if I play a move worth q and both play perfectly after
      const moves = DB.legalM(G, s).map(e => ({ e, q: DB.qOf(G, V, s, e), take: DB.gainM(G, s, e) > 0 }));
      const bestTake = Math.max(...moves.filter(m => m.take).map(m => m.q)), bestAll = V[s];
      const winners = moves.filter(m => m.q === bestAll);
      if (fin(bestTake) < 4.5 && fin(bestAll) > 4.5) found.push({ s, d: [...g.d], owner: [...g.owner], me, them, left, undrawn: moves.length, winners: winners.map(m => m.e), takeFinal: fin(bestTake), bestFinal: fin(bestAll), turn: g.turn });
    }
    DB.play(g, DB.greedyPlayer(G, g.d, r));
  }
}
console.log('candidates', found.length);
found.sort((a, b) => a.winners.length - b.winners.length || a.undrawn - b.undrawn);
for (const p of found.slice(0, 8)) {
  console.log(`\nmask ${p.s} score me ${p.me} them ${p.them}, left ${p.left}, undrawn ${p.undrawn}; grab -> ${p.takeFinal}–${9 - p.takeFinal}, best -> ${p.bestFinal}–${9 - p.bestFinal}; winning moves ${p.winners}`);
  console.log(draw(p.d, p.owner.map(o => (o < 0 ? -1 : o === p.turn ? 0 : 1)), p.winners));
}
fs.writeFileSync(new URL('./puzzles.json', import.meta.url), JSON.stringify(found.slice(0, 40)));

// ---- whole-turn puzzles: the mover keeps playing while they capture. Compare "perfect turn" with "grab everything".
function turnLine(s, policy) { // returns {moves, s, captured, declined}
  const moves = []; let captured = 0, declined = false;
  for (;;) {
    if (s === G.FULL) break;
    const e = policy(s); const k = DB.gainM(G, s, e);
    if (!k && DB.legalM(G, s).some(x => DB.gainM(G, s, x))) declined = true;
    moves.push(e); s |= 1 << e; captured += k; if (!k) break;
  }
  return { moves, s, captured, declined };
}
const perfectTurn = s => { const l = DB.legalM(G, s), best = V[s], ok = l.filter(e => DB.qOf(G, V, s, e) === best); return ok.find(e => DB.gainM(G, s, e)) ?? ok[0]; };
const grabTurn = s => { const l = DB.legalM(G, s), take = l.filter(e => DB.gainM(G, s, e)); if (take.length) return take[0]; let be = l[0], bq = -1e9; for (const e of l) { const q = DB.qOf(G, V, s, e); if (q > bq) { bq = q; be = e; } } return be; };
const whole = [], seen2 = new Set();
for (let i = 0; i < 6000; i++) {
  const g = DB.newGame(G);
  while (!DB.over(g)) {
    const s = DB.toMask(g.d);
    if (!seen2.has(s) && DB.legalM(G, s).some(e => DB.gainM(G, s, e))) {
      seen2.add(s);
      const me = g.score[g.turn], them = g.score[1 - g.turn];
      const P = turnLine(s, perfectTurn), Gr = turnLine(s, grabTurn);
      const finP = me + P.captured + (9 - me - them - P.captured - (P.s === G.FULL ? 0 : V[P.s])) / 2 - (P.s === G.FULL ? 0 : 0);
      // after my turn ends at P.s, the opponent moves: their net from there is V[P.s]
      const myFinal = t => { const left = 9 - me - them - t.captured; return me + t.captured + (left - (t.s === G.FULL ? 0 : V[t.s])) / 2; };
      const fp = myFinal(P), fg = myFinal(Gr);
      if (P.declined && fp > 4.5 && fg < 4.5) {
        const handed = (() => { let s2 = P.s, k = 0; for (;;) { const take = DB.legalM(G, s2).filter(e => DB.gainM(G, s2, e)); if (!take.length) return k; const e = take[0]; k += DB.gainM(G, s2, e); s2 |= 1 << e; } })();
        whole.push({ s, d: [...g.d], owner: [...g.owner].map(o => (o < 0 ? -1 : o === g.turn ? 0 : 1)), me, them, P: P.moves, perfect: fp, grab: fg, takeFirst: P.captured, handed, undrawn: DB.legalM(G, s).length });
      }
    }
    DB.play(g, DB.greedyPlayer(G, g.d, r));
  }
}
console.log('\nwhole-turn candidates', whole.length);
const pickBy = f => whole.filter(f).sort((a, b) => a.undrawn - b.undrawn).slice(0, 2);
for (const [label, f] of [['take some first, then hand back 2', p => p.takeFirst >= 1 && p.handed === 2], ['hand back 4 (a loop)', p => p.handed === 4]]) {
  console.log('\n=== ' + label);
  for (const p of pickBy(f)) { console.log(`mask ${p.s} me ${p.me} them ${p.them} perfect line ${p.P} -> ${p.perfect}–${9 - p.perfect}; grab -> ${p.grab}–${9 - p.grab}; take ${p.takeFirst} then hand ${p.handed}`); console.log(draw(p.d, p.owner, p.P)); }
}
fs.writeFileSync(new URL('./puzzles-whole.json', import.meta.url), JSON.stringify(whole.slice(0, 2000)));
