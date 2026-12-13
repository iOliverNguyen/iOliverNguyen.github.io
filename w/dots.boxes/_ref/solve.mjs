// exact solve of m×n-box dots and boxes: V[mask] = best (mover's boxes − opponent's) from here on
const [m, n] = process.argv.slice(2).map(Number);
const H = (m + 1) * n, E = H + m * (n + 1);
const h = (r, c) => r * n + c, v = (r, c) => H + r * (n + 1) + c;
const boxes = []; for (let r = 0; r < m; r++) for (let c = 0; c < n; c++) boxes.push([h(r, c), h(r + 1, c), v(r, c), v(r, c + 1)].reduce((a, e) => a | (1 << e), 0));
const byEdge = Array.from({ length: E }, (_, e) => boxes.filter(b => b & (1 << e)));
const N = 1 << E, V = new Int8Array(N), t0 = Date.now();
for (let s = N - 2; s >= 0; s--) {
  let best = -127;
  for (let e = 0; e < E; e++) { const b = 1 << e; if (s & b) continue; const t = s | b;
    let k = 0; for (const x of byEdge[e]) if ((t & x) === x) k++;
    const val = k ? k + V[t] : -V[t]; if (val > best) best = val; }
  V[s] = best;
}
console.log(`${m}×${n} boxes, ${E} edges, ${N} positions: first player net ${V[0]} (solved in ${((Date.now() - t0) / 1000).toFixed(1)}s)`);
// opening moves: how many are optimal
const vals = [...Array(E).keys()].map(e => -V[1 << e]);
console.log('opening move values:', vals.join(' '), '| optimal:', vals.filter(x => x === V[0]).length, 'of', E);
// positions where a box is available: is grabbing always right?
let avail = 0, grabOk = 0, mustDecline = 0, declineEx = -1;
for (let s = 0; s < N - 1; s++) {
  let bestGrab = -127, bestOther = -127;
  for (let e = 0; e < E; e++) { const b = 1 << e; if (s & b) continue; const t = s | b;
    let k = 0; for (const x of byEdge[e]) if ((t & x) === x) k++;
    const val = k ? k + V[t] : -V[t]; if (k) bestGrab = Math.max(bestGrab, val); else bestOther = Math.max(bestOther, val); }
  if (bestGrab === -127) continue;
  avail++; if (bestGrab >= bestOther) grabOk++; else { mustDecline++; if (declineEx < 0 && s.toString(2).split('1').length > E * 0.5) declineEx = s; }
}
console.log(`positions with a box to take: ${avail}; taking one is optimal in ${(100 * grabOk / avail).toFixed(2)}%; refusing every box is strictly better in ${mustDecline} (${(100 * mustDecline / avail).toFixed(2)}%)`);
