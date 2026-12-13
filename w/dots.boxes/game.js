// game.js: dots and boxes rules, players, the exact solver, the self-play table and the endgame search.
// Classic script: attaches to the global DB, runs in the browser and in node vm (no DOM).
// Edges: horizontal ones first, row by row (r = 0..m, c = 0..n-1), then vertical ones (r = 0..m-1, c = 0..n).
// A position is the set of drawn edges: a bitmask (a plain number) for boards up to 3×3 (24 edges, see `mask`),
// or a Uint8Array of 0/1 for any board. Values are always "boxes for the player to move, minus the opponent's,
// from here to the end": a box you complete gives you another move, so the mover keeps the turn.
(function (DB) {
  function board(m, n) {
    const H = (m + 1) * n, E = H + m * (n + 1), NB = m * n;
    const h = (r, c) => r * n + c, v = (r, c) => H + r * (n + 1) + c;
    const edges = [];
    for (let r = 0; r <= m; r++) for (let c = 0; c < n; c++) edges.push({ dir: 'h', r, c });
    for (let r = 0; r < m; r++) for (let c = 0; c <= n; c++) edges.push({ dir: 'v', r, c });
    const boxEdges = [];
    for (let r = 0; r < m; r++) for (let c = 0; c < n; c++) boxEdges.push([h(r, c), h(r + 1, c), v(r, c), v(r, c + 1)]);
    const edgeBoxes = edges.map((_, e) => boxEdges.map((b, i) => (b.includes(e) ? i : -1)).filter(i => i >= 0));
    const G = { m, n, E, NB, H, edges, boxEdges, edgeBoxes, mask: E <= 30 };
    if (G.mask) {
      G.boxMask = boxEdges.map(b => b.reduce((a, e) => a | (1 << e), 0));
      G.edgeBoxMask = edgeBoxes.map(bs => bs.map(b => G.boxMask[b]));
      G.FULL = E === 30 ? 0x3fffffff : (1 << E) - 1;
    }
    return G;
  }

  // ---------- bitmask helpers (boards up to 30 edges) ----------
  const bits = x => { let c = 0; while (x) { x &= x - 1; c++; } return c; };
  // boxes completed by drawing edge e in position s
  function gainM(G, s, e) { const t = s | (1 << e); let k = 0; for (const b of G.edgeBoxMask[e]) if ((t & b) === b) k++; return k; }
  // drawing e gives the opponent a box (it makes a third side and completes nothing)
  function givesM(G, s, e) { const t = s | (1 << e); for (const b of G.edgeBoxMask[e]) if (bits(t & b) === 3) return true; return false; }
  function legalM(G, s) { const o = []; for (let e = 0; e < G.E; e++) if (!((s >>> e) & 1)) o.push(e); return o; }

  // ---------- generic positions (any size): Uint8Array of drawn edges ----------
  function sidesOf(G, d, b) { let c = 0; for (const e of G.boxEdges[b]) c += d[e]; return c; }
  function gainA(G, d, e) { let k = 0; for (const b of G.edgeBoxes[e]) if (sidesOf(G, d, b) === 3) k++; return k; } // before drawing e
  function givesA(G, d, e) { for (const b of G.edgeBoxes[e]) if (sidesOf(G, d, b) === 2) return true; return false; }
  function legalA(G, d) { const o = []; for (let e = 0; e < G.E; e++) if (!d[e]) o.push(e); return o; }
  const toMask = d => { let s = 0; for (let e = 0; e < d.length; e++) if (d[e]) s |= 1 << e; return s; };

  // ---------- a game in progress ----------
  // {G, d: drawn edges, owner: per box (−1 none, 0/1 player), edgeBy: per edge (−1, 0, 1), turn, score[2], log}
  function newGame(G) { return { G, d: new Uint8Array(G.E), owner: new Int8Array(G.NB).fill(-1), edgeBy: new Int8Array(G.E).fill(-1), turn: 0, score: [0, 0], log: [] }; }
  // draw edge e for the player to move; returns the boxes it completed (the mover keeps the turn if any)
  function play(g, e) {
    const G = g.G;
    if (g.d[e]) throw new Error('edge ' + e + ' is already drawn');
    g.d[e] = 1; g.edgeBy[e] = g.turn;
    const done = G.edgeBoxes[e].filter(b => sidesOf(G, g.d, b) === 4);
    for (const b of done) g.owner[b] = g.turn;
    g.score[g.turn] += done.length;
    g.log.push({ e, by: g.turn, boxes: done });
    if (!done.length) g.turn ^= 1;
    return done;
  }
  const over = g => g.log.length === g.G.E;
  function copyGame(g) { return { G: g.G, d: g.d.slice(), owner: g.owner.slice(), edgeBy: g.edgeBy.slice(), turn: g.turn, score: g.score.slice(), log: g.log.slice() }; }

  // ---------- simple players: (G, d, rng) -> edge ----------
  const pick = (a, r) => a[Math.floor(r() * a.length)];
  const randomPlayer = (G, d, r) => pick(legalA(G, d), r);
  // the beginner: take a box whenever you can; otherwise never draw a third side; otherwise anything
  function greedyPlayer(G, d, r) {
    const l = legalA(G, d), take = l.filter(e => gainA(G, d, e));
    if (take.length) return pick(take, r);
    const safe = l.filter(e => !givesA(G, d, e));
    return pick(safe.length ? safe : l, r);
  }

  // ---------- the exact solver (boards up to 24 edges): V[s] for every position ----------
  // V[s] = max over undrawn e of (k + V[s|e]) if e completes k boxes, else −V[s|e].  V[full] = 0.
  // Positions are processed from the most edges down, `chunk` at a time, so the page can yield between chunks.
  function solver(G) {
    const N = G.FULL + 1, V = new Int8Array(N);
    let s = G.FULL - 1;
    function step(chunk) {
      const stop = Math.max(-1, s - chunk);
      for (; s > stop; s--) {
        let best = -127;
        for (let e = 0; e < G.E; e++) {
          if ((s >>> e) & 1) continue;
          const k = gainM(G, s, e), x = k ? k + V[s | (1 << e)] : -V[s | (1 << e)];
          if (x > best) best = x;
        }
        V[s] = best;
      }
      return s < 0;
    }
    return { V, step, progress: () => 1 - (s + 1) / N, done: () => s < 0 };
  }
  // value of drawing e in s, from the mover's side, given a full value table V (exact or learned)
  function qOf(G, V, s, e) { const k = gainM(G, s, e), t = s | (1 << e); return k ? k + V[t] : -V[t]; }
  // is s a position where some box can be taken, but every move that takes one is strictly worse than the best?
  function isSacrifice(G, V, s) {
    let g = -127, o = -127;
    for (let e = 0; e < G.E; e++) { if ((s >>> e) & 1) continue; const x = qOf(G, V, s, e); if (gainM(G, s, e)) { if (x > g) g = x; } else if (x > o) o = x; }
    return g > -127 && o > g;
  }
  function perfectPlayer(G, V) {
    return (G2, d, r) => { const s = toMask(d), l = legalM(G, s), best = V[s]; return pick(l.filter(e => qOf(G, V, s, e) === best), r); };
  }

  // ---------- the learner: one number per position, learned by self-play ----------
  // T[s] starts at 0 for every position. Each move of a self-play game: look one move ahead with T,
  // write the best of those values into T[s] (the update), then play the best move (or, with chance eps, a random one).
  function table(G) {
    const T = new Int8Array(G.FULL + 1), seen = new Uint32Array((G.FULL >>> 5) + 1); // 1 bit per position
    let games = 0, visited = 0;
    function best(s, r) {
      let be = -1, bq = -1e9, ties = 0;
      for (let e = 0; e < G.E; e++) {
        if ((s >>> e) & 1) continue;
        const x = qOf(G, T, s, e);
        if (x > bq) { bq = x; be = e; ties = 1; } else if (x === bq && r() * ++ties < 1) be = e;
      }
      return [be, bq];
    }
    // one self-play game; onMove(s, e, before, after) sees every update (for the drawers and the replay)
    function selfPlay(r, eps, onMove) {
      let s = 0;
      const trace = [];
      while (s !== G.FULL) {
        const [be, bq] = best(s, r), before = T[s];
        if (!((seen[s >>> 5] >>> (s & 31)) & 1)) { seen[s >>> 5] |= 1 << (s & 31); visited++; }
        T[s] = bq;
        const e = r() < eps ? pick(legalM(G, s), r) : be;
        trace.push({ s, e, greedy: be, before, after: bq });
        if (onMove) onMove(s, e, before, bq);
        s |= 1 << e;
      }
      games++;
      return trace;
    }
    const player = (G2, d, r) => best(toMask(d), r)[0];
    const isSeen = s => ((seen[s >>> 5] >>> (s & 31)) & 1) === 1;
    return { T, seen, isSeen, best, selfPlay, player, stats: () => ({ games, visited }), reset() { T.fill(0); seen.fill(0); games = 0; visited = 0; } };
  }

  // ---------- search: play safe, then count to the end ----------
  // Middle game: take boxes, never hand one over (a hand rule, not learned: it is also why search alone loses the
  // fight for control that perfect play wins earlier). Once every move hands something over, the endgame: search every
  // continuation exactly. Two things keep that small:
  //  - a capture that leaves no box with three sides is always among the best moves, so it is taken without branching
  //    (checked against the exact solver on every 3×3 position: _ref/prune.mjs);
  //  - the memo is keyed by which of the endgame's undrawn edges are drawn, and kept for the rest of the game,
  //    since every later position uses a subset of the same edges.
  const LIMIT = 2e6; // memo entries (~100 MB at most); past it, search gives up on this position
  function endgame(G, rest) {
    const idx = new Map(rest.map((e, i) => [e, i]));
    const need = G.boxEdges.map(be => be.reduce((a, e) => (idx.has(e) ? a | (1 << idx.get(e)) : a), 0));
    const eb = rest.map(e => G.edgeBoxes[e].map(b => need[b]));
    const FULLR = rest.length >= 30 ? 0x3fffffff : (1 << rest.length) - 1, memo = new Map();
    let blown = false;
    const gain = (t, i) => { let k = 0; for (const b of eb[i]) if ((t & b) === b) k++; return k; };
    const opens = (t, i) => { for (const b of eb[i]) if (bits(b & ~t) === 1) return true; return false; }; // a box left needing one edge
    function val(u) {
      if (u === FULLR || blown) return 0;
      const hit = memo.get(u); if (hit !== undefined) return hit;
      let best = -127;
      for (let i = 0; i < rest.length; i++) { // a capture that opens nothing: take it, no branching
        if ((u >>> i) & 1) continue;
        const t = u | (1 << i), k = gain(t, i);
        if (k && !opens(t, i)) { best = k + val(t); break; }
      }
      if (best === -127) for (let i = 0; i < rest.length; i++) {
        if ((u >>> i) & 1) continue;
        const t = u | (1 << i), k = gain(t, i), x = k ? k + val(t) : -val(t);
        if (x > best) best = x;
      }
      if (memo.size >= LIMIT) { blown = true; return 0; }
      memo.set(u, best);
      return best;
    }
    // best moves from a position whose undrawn edges are all in rest; null if the search was too big
    function moves(d) {
      let u = 0; for (let i = 0; i < rest.length; i++) if (d[rest[i]]) u |= 1 << i;
      let be = [], bq = -1e9;
      for (let i = 0; i < rest.length; i++) {
        if ((u >>> i) & 1) continue;
        const t = u | (1 << i), k = gain(t, i), x = k ? k + val(t) : -val(t);
        if (x > bq) { bq = x; be = [rest[i]]; } else if (x === bq) be.push(rest[i]);
      }
      return blown ? null : { moves: be, value: bq };
    }
    return { rest, idx, moves, size: () => memo.size, blown: () => blown };
  }
  function searchPlayer() {
    let cache = null;
    const player = (G, d, r) => {
      const l = legalA(G, d), take = l.filter(e => gainA(G, d, e)), safe = l.filter(e => !gainA(G, d, e) && !givesA(G, d, e));
      if (safe.length) return take.length ? pick(take, r) : pick(safe, r);
      if (!cache || cache.G !== G || cache.blown() || !l.every(e => cache.idx.has(e))) cache = l.length <= 30 ? Object.assign(endgame(G, l), { G }) : null;
      const res = cache && cache.moves(d);
      player.stats.calls++;
      if (res) return pick(res.moves, r);
      // too big to search (never happened in our 4×4 runs): take a capture that opens nothing, else any move
      player.stats.gaveUp++;
      const quiet = take.filter(e => { const dd = d.slice(); dd[e] = 1; return !G.edgeBoxes[e].some(b => sidesOf(G, dd, b) === 3); });
      if (quiet.length) return pick(quiet, r);
      return pick(l, r);
    };
    player.stats = { calls: 0, gaveUp: 0 };
    player.memo = () => (cache ? cache.size() : 0);
    return player;
  }

  // play a whole game between two players; returns {margin: p0 boxes − p1 boxes, game}
  function match(G, p0, p1, r) {
    const g = newGame(G);
    while (!over(g)) play(g, (g.turn ? p1 : p0)(G, g.d, r));
    return { margin: g.score[0] - g.score[1], game: g };
  }

  // xorshift32, seeded
  function rng(seed) { let x = (seed >>> 0) || 1; return () => { x ^= x << 13; x >>>= 0; x ^= x >> 17; x ^= x << 5; x >>>= 0; return x / 4294967296; }; }

  Object.assign(DB, { board, bits, gainM, givesM, legalM, gainA, givesA, legalA, sidesOf, toMask, newGame, play, over, copyGame,
    randomPlayer, greedyPlayer, solver, qOf, isSacrifice, perfectPlayer, table, endgame, searchPlayer, match, rng, pick });
})(globalThis.DB = globalThis.DB || {});
