// demos.js: every figure on the page. Shared state: the boards, the exact 3×3 solve (the grader) and the table learner.
const G3 = DB.board(3, 3), G2 = DB.board(2, 2), G4 = DB.board(4, 4);
const NAMES = { random: 'the random player', greedy: 'the greedy player', perfect: 'the perfect player', table: 'your trained table', search: 'the search player' };
const wait = ms => new Promise(res => setTimeout(res, reduceMotion() ? 0 : ms));
const sgn = v => (v > 0 ? '+' + v : v < 0 ? '−' + -v : '0');
const scoreHtml = (a, b, na = 'you', nb = 'them') => `<span class="red">${na} ${a}</span> · <span class="teal">${nb} ${b}</span>`;

// ---------- the exact 3×3 solve, shared by the oracle, the grader and the perfect player ----------
const SOLVE = (() => {
  let S = null, V = null, running = null;
  const listeners = [];
  function start() {
    if (V) return Promise.resolve(V);
    if (running) return running;
    S = DB.solver(G3);
    running = new Promise(res => {
      let chunk = 1 << 15;
      const tick = () => {
        const t0 = performance.now();
        const done = S.step(chunk);
        const dt = performance.now() - t0;
        chunk = clamp(Math.round(chunk * (16 / Math.max(1, dt))), 1 << 12, 1 << 21); // aim for ~16 ms per slice
        listeners.forEach(f => f(S.progress()));
        if (done) { V = S.V; res(V); } else setTimeout(tick, 0);
      };
      setTimeout(tick, 0);
    });
    return running;
  }
  return { start, onProgress: f => listeners.push(f), get V() { return V; }, busy: () => !!running && !V };
})();

// ---------- the learner: shared by the training demo and the playground ----------
const LEARN = { L: DB.table(G3), r: DB.rng(1), games: 0 };

// ---------- 1 · play a game ----------
(() => {
  const host = $('#play-board');
  if (!host) return;
  let g, opp = 'greedy', youFirst = true, busy = false, last = -1;
  const B = BOARD.make(host, G3, { onEdge: e => mine(e) });
  const you = () => (youFirst ? 0 : 1);
  const players = { random: DB.randomPlayer, greedy: DB.greedyPlayer };
  const r = DB.rng(Date.now() & 0xffff);
  function view() {
    // red is always you, teal them
    const flip = x => (x < 0 ? -1 : x === you() ? 0 : 1);
    B.render({ d: g.d, edgeBy: g.edgeBy.map(flip), owner: g.owner.map(flip), last, locked: busy || DB.over(g) || g.turn !== you() });
    const a = g.score[you()], b = g.score[1 - you()];
    let st = scoreHtml(a, b, 'you', NAMES[opp].replace('the ', ''));
    if (DB.over(g)) st += a > b ? ' · <b>you win!</b>' : ' · they win. Try again?';
    else st += g.turn === you() ? ' · your move' : ' · they are thinking…';
    $('#play-st').innerHTML = st;
    upMat();
  }
  let gen = 0; // a new game cancels the old one's pending moves
  async function theirs() {
    const my = gen;
    busy = true; view();
    while (!DB.over(g) && g.turn !== you()) { await wait(380); if (my !== gen) return; last = players[opp](G3, g.d, r); DB.play(g, last); view(); }
    busy = false; view();
    if (DB.over(g)) CH.notify('play', { opp, margin: g.score[you()] - g.score[1 - you()] });
  }
  function mine(e) { if (busy || g.turn !== you()) return; last = e; DB.play(g, e); view(); if (!DB.over(g) && g.turn !== you()) theirs(); else if (DB.over(g)) CH.notify('play', { opp, margin: g.score[you()] - g.score[1 - you()] }); }
  function fresh() { gen++; g = DB.newGame(G3); last = -1; busy = false; view(); if (!youFirst) theirs(); }
  $('#play-ctl').addEventListener('click', e => {
    const b = e.target.closest('button'); if (!b) return;
    if (b.dataset.opp) opp = b.dataset.opp;
    if (b.dataset.first) youFirst = b.dataset.first === 'you';
    $$('#play-ctl button[data-opp]').forEach(x => x.classList.toggle('on', x.dataset.opp === opp));
    $$('#play-ctl button[data-first]').forEach(x => x.classList.toggle('on', (x.dataset.first === 'you') === youFirst));
    fresh();
  });
  const upMat = matUpdater('play', () => {
    const d = [...g.d], s = DB.toMask(g.d);
    return `<div class="mt"><div class="mt-h">the position: one bit per line<span class="mt-s">24 bits = ${nfmt(s)}</span></div><table class="mt-t"><tr>${d.map((_, i) => `<th>${i}</th>`).join('')}</tr><tr>${d.map(v => `<td${v ? ' class="on1"' : ''}>${v}</td>`).join('')}</tr></table></div>` +
      mt('sides drawn, per box', [0, 1, 2].map(r => [0, 1, 2].map(c => DB.sidesOf(G3, g.d, r * 3 + c))), { d: 0, rows: ['row 1', 'row 2', 'row 3'], cols: ['col 1', 'col 2', 'col 3'] });
  });
  PYHOOKS.play = { inject: () => ({ D: [...g.d], BOXES: G3.boxEdges }) };
  fresh();
})();

// ---------- 2 · the greedy trap: three puzzles ----------
(() => {
  const host = $('#trap-board');
  if (!host) return;
  let i = 0, d, owner, me, them, last = -1, path = [], shown = false, done = false, S = null;
  const B = BOARD.make(host, G3, { onEdge: e => move(e) });
  const solved = new Set();
  function load(k) {
    i = k; const p = PUZZLES[i];
    d = new Uint8Array(G3.E); for (let e = 0; e < G3.E; e++) d[e] = (p.mask >>> e) & 1;
    owner = p.owner.slice(); me = p.me; them = p.them; last = -1; path = []; shown = false; done = false;
    S = DB.endgame(G3, DB.legalA(G3, d)); // 6 lines left: the exact answer is instant
    $$('#trap-ctl button[data-p]').forEach(b => b.classList.toggle('on', +b.dataset.p === i));
    $('#trap-setup').innerHTML = `<b>${p.title}.</b> ${p.setup} It's <span class="red">your</span> move, ${scoreHtml(me, them)}. Can you win?`;
    paint('');
  }
  // values of each move for you, as your final score if both play perfectly afterwards
  function finals() {
    const left = G3.NB - me - them, res = S.moves(d), out = {};
    for (const e of DB.legalA(G3, d)) {
      const k = DB.gainA(G3, d, e), dd = d.slice(); dd[e] = 1;
      const rest = dd.every(x => x) ? 0 : S.moves(dd).value; // for whoever moves next: you again if k > 0
      const q = k ? k + rest : -rest; // net for you from here
      out[e] = me + (left + q) / 2;
    }
    return { out, best: me + (left + res.value) / 2 };
  }
  function paint(msg) {
    const f = !done && shown ? finals() : null;
    const values = f ? Object.fromEntries(Object.entries(f.out).map(([e, v]) => [e, 2 * v - G3.NB])) : undefined; // your final margin
    B.render({ d, owner, edgeBy: undefined, last, locked: done, values, mark: f ? Object.keys(f.out).filter(e => f.out[e] === f.best).map(Number) : undefined });
    $('#trap-st').innerHTML = msg || (done ? '' : `${scoreHtml(me, them)} · your move${path.length ? ', again' : ''}`);
    upMat();
  }
  function move(e) {
    if (done) return;
    const k = DB.gainA(G3, d, e);
    d[e] = 1; last = e; path.push(e);
    G3.edgeBoxes[e].forEach(b => { if (DB.sidesOf(G3, d, b) === 4) owner[b] = 0; });
    me += k;
    if (k && !d.every(x => x)) return paint(`${scoreHtml(me, them)} · you took ${k === 1 ? 'a box' : k + ' boxes'}, so you move again`);
    // your turn is over: with perfect play from here, how does it end?
    done = true;
    const left = G3.NB - me - them, rest = d.every(x => x) ? 0 : S.moves(d).value; // the opponent's net from here
    const mine = me + (left - rest) / 2, theirs = G3.NB - mine;
    const win = mine > theirs;
    if (win) solved.add(i);
    paint(`${win ? '<b>✓ You win ' + mine + '–' + theirs + '.</b>' : '✗ With perfect play from here, it ends <b>' + mine + '–' + theirs + '</b> for them.'} ${win ? WHY[i] : 'Press <b>↺ try again</b>, or <b>show values</b> for a hint.'}`);
    CH.notify('trap', { solved: [...solved] });
  }
  const WHY = [
    'You gave them the two boxes with one line, so they had to open the long chain for you.',
    'You took one, then gave the last two back: now they must open the top chain.',
    'Four boxes handed back as two pairs, and the five-box chain is yours.',
  ];
  $('#trap-ctl').addEventListener('click', e => {
    const b = e.target.closest('button'); if (!b) return;
    if (b.dataset.p) load(+b.dataset.p);
    if (b.dataset.act === 'retry') load(i);
    if (b.dataset.act === 'show') { if (done) load(i); shown = !shown; $('#trap-ctl [data-act=show]').classList.toggle('on', shown); paint(''); }
  });
  const upMat = matUpdater('trap', () => {
    if (done) return '<p class="small">This puzzle is over: press ↺ try again to see the table.</p>';
    const f = finals(), rows = Object.keys(f.out).map(Number);
    return mt('your final score, per move', rows.map(e => [DB.gainA(G3, d, e), f.out[e], 9 - f.out[e]]), { d: 0, rows: rows.map(e => 'line ' + e), cols: ['boxes now', 'you', 'them'], note: 'both sides play perfectly after your move' });
  });
  $('#trap-ctl').innerHTML = PUZZLES.map((p, k) => `<button class="chip" data-p="${k}">${k + 1} · ${p.title}</button>`).join('') + '<button data-act="retry">↺ try again</button><button data-act="show">show values</button>';
  load(0);
})();

// ---------- 3 · perfect play: the oracle ----------
(() => {
  const host = $('#oracle-board');
  if (!host) return;
  let g = DB.newGame(G3), last = -1, hover = null;
  const B = BOARD.make(host, G3, { onEdge: e => { last = e; DB.play(g, e); paint(); }, onHover: e => { hover = e; upTex(); } });
  const bar = $('#oracle-bar'), btn = $('#oracle-solve');
  SOLVE.onProgress(p => { bar.style.width = (p * 100).toFixed(1) + '%'; $('#oracle-prog').textContent = `solving… ${(p * 100).toFixed(0)}% of 16,777,216 positions`; });
  btn.onclick = async () => {
    btn.disabled = true;
    const t0 = performance.now();
    await SOLVE.start();
    $('#oracle-prog').textContent = `solved: 16,777,216 positions in ${((performance.now() - t0) / 1000).toFixed(1)} s, 16 MB of answers`;
    paint();
  };
  function q(e) { const V = SOLVE.V, s = DB.toMask(g.d); return DB.qOf(G3, V, s, e); }
  function paint() {
    const V = SOLVE.V, s = DB.toMask(g.d);
    const values = V && !DB.over(g) ? Object.fromEntries(DB.legalA(G3, g.d).map(e => [e, q(e)])) : undefined;
    B.render({ d: g.d, edgeBy: g.edgeBy, owner: g.owner, last, values, locked: !V || DB.over(g) });
    const who = g.turn ? '<span class="teal">second player</span>' : '<span class="red">first player</span>';
    let st = scoreHtml(g.score[0], g.score[1], 'first', 'second');
    if (!V) st += ' · press <b>solve</b> to see every line\'s value';
    else if (DB.over(g)) st += ' · game over';
    else {
      st += ` · ${who} to move. With perfect play from here they finish <b>${V[s] > 0 ? V[s] + ' boxes ahead' : V[s] < 0 ? -V[s] + ' boxes behind' : 'level'}</b>.`;
      if (DB.isSacrifice(G3, V, s)) st += ' <b class="red">Taking a box here is a mistake!</b>';
    }
    $('#oracle-st').innerHTML = st;
    if (V) CH.notify('oracle', { sacrifice: !DB.over(g) && DB.isSacrifice(G3, V, s), s });
    upMat(); upTex();
  }
  $('#oracle-ctl').addEventListener('click', e => {
    const b = e.target.closest('button'); if (!b || !SOLVE.V) return;
    if (b.dataset.act === 'reset') { g = DB.newGame(G3); last = -1; }
    if (b.dataset.act === 'undo' && g.log.length) { const moves = g.log.slice(0, -1).map(m => m.e); g = DB.newGame(G3); moves.forEach(m => DB.play(g, m)); last = moves[moves.length - 1] ?? -1; }
    if (b.dataset.act === 'best' && !DB.over(g)) { last = DB.perfectPlayer(G3, SOLVE.V)(G3, g.d, Math.random); DB.play(g, last); }
    paint();
  });
  const upMat = matUpdater('oracle', () => {
    if (!SOLVE.V || DB.over(g)) return '<p class="small">Solve first (and leave some lines undrawn).</p>';
    const V = SOLVE.V, s = DB.toMask(g.d), l = DB.legalA(G3, g.d);
    return mt('every move from here', l.map(e => { const k = DB.gainA(G3, g.d, e); return [k, V[s | (1 << e)], q(e)]; }), { d: 0, rows: l.map(e => 'line ' + e), cols: ['k: boxes it completes', 'V(next)', 'value'], note: 'value = k + V(next) if k > 0 (you move again), else −V(next) (they move)' });
  });
  const upTex = mathUpdater('oracle', () => {
    const V = SOLVE.V;
    if (!V || DB.over(g)) return tex($('#oracle-tex'), 'V(s) = \\max_{e}\\begin{cases} k_e + V(s+e) & k_e > 0 \\\\ -V(s+e) & k_e = 0 \\end{cases}\\qquad V(\\text{full}) = 0');
    const s = DB.toMask(g.d), e = hover != null && !g.d[hover] ? hover : DB.legalA(G3, g.d).find(x => q(x) === V[s]);
    const k = DB.gainA(G3, g.d, e), nx = V[s | (1 << e)];
    tex($('#oracle-tex'), `\\text{line } ${e}:\\; ${k ? `k = ${k},\\; ${k} + V(s+e) = ${k} + (${nx}) = ${k + nx}` : `k = 0,\\; -V(s+e) = -(${nx}) = ${-nx}`} \\qquad V(s) = \\max_e(\\dots) = ${V[s]}`);
  });
  PYHOOKS.oracle = { inject: () => ({ BOXES2: G2.boxEdges }) };
  paint();
})();

// ---------- 4 · learning from its own games (the signature) ----------
const TRAIN = (() => {
  const cv = $('#train-cv');
  if (!cv) return null;
  const { L } = LEARN;
  let running = false, eps = 0.1, t0 = 0, spent = 0, first = null, lastTrace = null;
  const pts = []; // {games, optimal, sac, wins}
  const marks = []; for (let p = 2; p <= 7; p += 1 / 3) marks.push(Math.round(10 ** p)); // 100 … 10M, 3 per decade
  let nextMark = 0;
  const btn = $('#train-go');

  // grade the table: 100 games each seat against the greedy player, every move checked against the solver
  function grade() {
    const V = SOLVE.V, r = DB.rng(99);
    let n = 0, ok = 0, sn = 0, sok = 0, wins = 0;
    const watch = (G, d, rr) => { const e = L.player(G, d, rr), s = DB.toMask(d), good = DB.qOf(G3, V, s, e) === V[s]; n++; ok += good; if (DB.isSacrifice(G3, V, s)) { sn++; sok += good; } return e; };
    for (let i = 0; i < 100; i++) { wins += DB.match(G3, watch, DB.greedyPlayer, r).margin > 0; wins += DB.match(G3, DB.greedyPlayer, watch, r).margin < 0; }
    return { games: LEARN.games, optimal: ok / n, sac: sn ? sok / sn : 0, sn, wins: wins / 200 };
  }
  function step() {
    if (!running) return;
    const V = SOLVE.V, start = performance.now();
    while (performance.now() - start < 14) {
      for (let k = 0; k < 50; k++) {
        const tr = L.selfPlay(LEARN.r, eps);
        LEARN.games++; lastTrace = tr;
        if (!first) for (const m of tr) if (m.e === m.greedy && !DB.gainM(G3, m.s, m.e) && DB.isSacrifice(G3, V, m.s) && DB.qOf(G3, V, m.s, m.e) === V[m.s]) { first = { game: LEARN.games, trace: tr, at: tr.indexOf(m) }; showFirst(); break; }
        if (LEARN.games >= marks[nextMark]) { pts.push(grade()); nextMark++; break; }
      }
      if (nextMark >= marks.length) { pause(); $('#train-st2').textContent = '10 million games: that\'s where we stop. Press ↺ to start over.'; break; }
    }
    spent += performance.now() - start;
    paint();
    setTimeout(step, 0);
  }
  async function go() {
    if (running) return pause();
    if (nextMark >= marks.length) return;
    if (!SOLVE.V) { btn.disabled = true; $('#train-st2').textContent = 'solving the board first, to grade the table…'; await SOLVE.start(); btn.disabled = false; $('#train-st2').textContent = ''; }
    running = true; btn.textContent = '⏸ pause'; btn.classList.add('on');
    if (!pts.length) pts.push(grade());
    step();
  }
  function pause() { running = false; btn.textContent = '▶ train'; btn.classList.remove('on'); paint(); }
  function reset() { pause(); L.reset(); LEARN.games = 0; pts.length = 0; nextMark = 0; spent = 0; first = null; $('#train-first').hidden = true; $('#train-st2').textContent = ''; paint(); }
  btn.onclick = go;
  $('#train-reset').onclick = reset;
  $('#train-eps').oninput = e => { eps = +e.target.value; $('#train-eps-v').textContent = eps.toFixed(2); };

  // ---- the chart: three curves against games played (log scale) ----
  const M = { l: 40, r: 12, t: 12, b: 34 };
  let W = 640, H = 260;
  window.addEventListener('resize', () => paint());
  function paint() {
    W = Math.max(280, Math.min(640, cv.parentElement.clientWidth || 640)); H = Math.round(W < 480 ? W * 0.62 : 260);
    cv.style.width = W + 'px';
    const ctx = setup(cv, W, H);
    const x = g => M.l + (Math.log10(Math.max(100, g)) - 2) / 5 * (W - M.l - M.r), y = v => H - M.b - v * (H - M.t - M.b);
    ctx.font = '11px JetBrains Mono, monospace'; ctx.fillStyle = MUTED; ctx.strokeStyle = 'rgba(0,0,0,0.12)'; ctx.lineWidth = 1;
    for (const v of [0, 0.25, 0.5, 0.75, 1]) { ctx.beginPath(); ctx.moveTo(M.l, y(v)); ctx.lineTo(W - M.r, y(v)); ctx.stroke(); ctx.textAlign = 'right'; ctx.fillText((v * 100) + '%', M.l - 6, y(v) + 4); }
    ctx.textAlign = 'center';
    for (let p = 2; p <= 7; p++) { ctx.textAlign = p === 7 ? 'right' : 'center'; ctx.fillText(['100', '1K', '10K', '100K', '1M', '10M'][p - 2], x(10 ** p) + (p === 7 ? 4 : 0), H - M.b + 16); }
    ctx.textAlign = 'center';
    ctx.fillText('games played against itself', (M.l + W - M.r) / 2, H - 4);
    const series = [['optimal', MUTED, 'moves the solver agrees with'], ['wins', FG, 'games won against greedy'], ['sac', RED, 'sacrifices it gets right']];
    for (const [k, c] of series) {
      ctx.strokeStyle = c; ctx.lineWidth = k === 'sac' ? 2.5 : 1.6; ctx.beginPath();
      pts.forEach((p, i) => { const X = x(p.games), Y = y(p[k]); i ? ctx.lineTo(X, Y) : ctx.moveTo(X, Y); }); ctx.stroke();
      ctx.fillStyle = c; pts.forEach(p => { ctx.beginPath(); ctx.arc(x(p.games), y(p[k]), k === 'sac' ? 3 : 2, 0, 7); ctx.fill(); });
    }
    if (first) { const X = x(first.game); ctx.strokeStyle = RED; ctx.setLineDash([3, 3]); ctx.beginPath(); ctx.moveTo(X, M.t); ctx.lineTo(X, H - M.b); ctx.stroke(); ctx.setLineDash([]); ctx.fillStyle = RED; ctx.textAlign = X > W - 140 ? 'right' : 'left'; ctx.fillText(' first "no"', X, M.t + 10); }
    $('#train-legend').innerHTML = series.map(([k, c, t]) => `<span><i style="background:${c}"></i>${t}${pts.length ? ' <b>' + pct(pts[pts.length - 1][k]) + '</b>' : ''}</span>`).join('');
    const st = L.stats();
    $('#train-st').innerHTML = `<b>${nfmt(LEARN.games)}</b> games · <b>${nfmt(st.visited)}</b> of 16,777,216 positions seen (${(100 * st.visited / 16777216).toFixed(1)}%) · ${(spent / 1000).toFixed(1)} s`;
    cv.setAttribute('aria-label', `training chart: after ${nfmt(LEARN.games)} games, ${pts.length ? pct(pts[pts.length - 1].sac) : '0%'} of sacrifices right`);
    upMat(); upTex();
    CH.notify('train', { games: LEARN.games, first, last: pts[pts.length - 1] });
  }

  // ---- the replay of the first game where it said no ----
  let rp = 0;
  const RB = BOARD.make($('#train-replay'), G3, { small: true });
  function showFirst() { $('#train-first').hidden = false; rp = first.at; replay(); }
  function replay() {
    const tr = first.trace, d = new Uint8Array(G3.E), owner = new Int8Array(G3.NB).fill(-1), edgeBy = new Int8Array(G3.E).fill(-1);
    let turn = 0;
    for (let i = 0; i < rp; i++) { const e = tr[i].e, k = DB.gainA(G3, d, e); d[e] = 1; edgeBy[e] = turn; G3.edgeBoxes[e].forEach(b => { if (DB.sidesOf(G3, d, b) === 4) owner[b] = turn; }); if (!k) turn ^= 1; }
    const m = tr[rp];
    const V = SOLVE.V, grabs = DB.legalA(G3, d).filter(e => DB.gainA(G3, d, e)), bestGrab = Math.max(...grabs.map(e => DB.qOf(G3, LEARN.L.T, m.s, e))), bestGrabExact = Math.max(...grabs.map(e => DB.qOf(G3, V, m.s, e)));
    RB.render({ d, owner, edgeBy, mark: [m.e], locked: true, values: Object.fromEntries(DB.legalA(G3, d).map(e => [e, DB.qOf(G3, LEARN.L.T, m.s, e)])) });
    const sac = rp === first.at;
    $('#train-rp').innerHTML = `Game ${nfmt(first.game)}, move ${rp + 1} of ${tr.length}. ` + (sac
      ? `A box is right there: its table says taking it is worth <b>${sgn(bestGrab)}</b>, the ringed line <b>${sgn(m.after)}</b>, so it refuses the box. That's right: by the solver, the best grab is worth <b>${sgn(bestGrabExact)}</b> and the refusal <b>${sgn(V[m.s])}</b>. (Its numbers are still rough; only which move is best has to be right.)`
      : `It plays the ringed line. The numbers on the other lines are what its table says each move is worth.`);
  }
  $('#train-first').addEventListener('click', e => { const b = e.target.closest('button'); if (!b || !first) return; rp = clamp(rp + (+b.dataset.d), 0, first.trace.length - 1); if (b.dataset.d === '0') rp = first.at; replay(); });

  // ---- drawers ----
  const upMat = matUpdater('train', () => {
    if (!lastTrace || !SOLVE.V) return '<p class="small">Press ▶ train first.</p>';
    const V = SOLVE.V;
    return mt(`its latest game against itself (game ${nfmt(LEARN.games)}), move by move`, lastTrace.map(m => [m.before, m.after, V[m.s]]), { d: 0, rows: lastTrace.map((m, i) => `move ${i + 1}`), cols: ['T before', 'T after', 'exact V'], note: 'T after = the best one-move lookahead; the solver\'s V is what T is chasing' });
  });
  const upTex = mathUpdater('train', () => tex($('#train-tex'), `T(s) \\leftarrow \\max_e \\begin{cases} k_e + T(s+e) & k_e > 0 \\\\ -T(s+e) & k_e = 0 \\end{cases} \\qquad \\text{then play the best } e \\text{ (or, with chance } \\varepsilon = ${eps.toFixed(2)}, \\text{ a random one)}`));
  PYHOOKS.train = { inject: () => ({ BOXES2: G2.boxEdges, EPS: eps, GAMES: 30000 }) };
  paint();
  return { reset };
})();

// ---------- 5 · the network we tried (measured offline) ----------
(() => {
  const host = $('#net-chart');
  if (!host) return;
  // _ref/measure.txt and _ref/compare.mjs: positions from beginner (greedy vs greedy) games, graded by the solver
  const rows = NET_RESULTS;
  const bar = (v, c) => `<div class="hbar"><span><i style="width:${(v * 100).toFixed(1)}%;background:${c}"></i></span><b>${(v * 100).toFixed(0)}%</b></div>`;
  host.innerHTML = `<table class="nettab"><tr><th></th><th>moves the solver agrees with</th><th>sacrifices it gets right</th></tr>${rows.map(r => `<tr><td>${r.label}<div class="small">${r.note}</div></td><td>${bar(r.optimal, MUTED)}</td><td>${bar(r.sac, RED)}</td></tr>`).join('')}</table>`;
})();

// ---------- 6 · the playground ----------
(() => {
  const host = $('#arena-board');
  if (!host) return;
  let size = 3, opp = 'search', youFirst = true, g, busy = false, last = -1, hints = false, B, think = '';
  const r = DB.rng(Date.now() & 0xffff);
  let search = DB.searchPlayer();
  const OPP3 = ['table', 'perfect', 'search', 'greedy'], OPP4 = ['search', 'greedy'];
  const you = () => (youFirst ? 0 : 1);
  const G = () => (size === 3 ? G3 : G4);
  function player() {
    if (opp === 'greedy') return DB.greedyPlayer;
    if (opp === 'search') return search;
    if (opp === 'perfect') return DB.perfectPlayer(G3, SOLVE.V);
    return LEARN.L.player;
  }
  function controls() {
    const list = size === 3 ? OPP3 : OPP4;
    if (!list.includes(opp)) opp = 'search';
    $('#arena-opp').innerHTML = '<span class="lbl">against</span>' + list.map(o => `<button class="chip${o === opp ? ' on' : ''}" data-opp="${o}">${NAMES[o].replace('the ', '')}</button>`).join('');
    $$('#arena-ctl button[data-size]').forEach(b => b.classList.toggle('on', +b.dataset.size === size));
    $$('#arena-ctl button[data-first]').forEach(b => b.classList.toggle('on', (b.dataset.first === 'you') === youFirst));
    $('#arena-hint').hidden = size !== 3;
  }
  function view() {
    const flip = x => (x < 0 ? -1 : x === you() ? 0 : 1), Gx = G();
    let values;
    if (hints && size === 3 && SOLVE.V && !DB.over(g) && g.turn === you()) { const s = DB.toMask(g.d); values = Object.fromEntries(DB.legalA(G3, g.d).map(e => [e, DB.qOf(G3, SOLVE.V, s, e)])); }
    B.render({ d: g.d, edgeBy: g.edgeBy.map(flip), owner: g.owner.map(flip), last, values, locked: busy || DB.over(g) || g.turn !== you() });
    const a = g.score[you()], b = g.score[1 - you()];
    let st = scoreHtml(a, b, 'you', NAMES[opp].replace('the ', ''));
    if (DB.over(g)) st += a > b ? ' · <b>you win!</b>' : a === b ? ' · a draw' : ' · they win.';
    else st += g.turn === you() ? ' · your move' : ' · thinking…';
    $('#arena-st').innerHTML = st + (think ? `<div class="small">${think}</div>` : '');
    upMat();
    if (DB.over(g)) CH.notify('arena', { size, opp, margin: a - b });
  }
  let gen = 0; // a new game (or new settings) cancels the old one's pending moves
  async function theirs() {
    const my = gen;
    busy = true; view();
    const p = player();
    while (!DB.over(g) && g.turn !== you()) {
      await wait(300);
      if (my !== gen) return;
      const t0 = performance.now(), before = search.stats.calls;
      last = p(G(), g.d, r);
      if (opp === 'search' && search.stats.calls > before) think = `counting to the end: ${nfmt(search.memo())} positions remembered, ${(performance.now() - t0).toFixed(0)} ms`;
      DB.play(g, last); view();
    }
    busy = false; view();
  }
  function mine(e) { if (busy || g.turn !== you()) return; last = e; DB.play(g, e); view(); if (!DB.over(g) && g.turn !== you()) theirs(); }
  async function fresh() {
    const my = ++gen;
    busy = false;
    if (size === 3 && opp === 'perfect' && !SOLVE.V) { $('#arena-st').textContent = 'solving the board first…'; await SOLVE.start(); if (my !== gen) return; }
    B = BOARD.make(host, G(), { onEdge: mine });
    g = DB.newGame(G()); last = -1; busy = false; think = ''; search = DB.searchPlayer();
    controls(); view();
    if (size === 3 && opp === 'table' && !LEARN.games) $('#arena-st').innerHTML += '<div class="small">Your table hasn\'t trained yet: it knows nothing (every position is worth 0 to it). Train it above first.</div>';
    if (!youFirst) theirs();
  }
  $('#arena-ctl').addEventListener('click', e => {
    const b = e.target.closest('button'); if (!b) return;
    if (b.dataset.size) size = +b.dataset.size;
    if (b.dataset.opp) opp = b.dataset.opp;
    if (b.dataset.first) youFirst = b.dataset.first === 'you';
    if (b.dataset.act === 'hint') { hints = !hints; b.classList.toggle('on', hints); if (hints && !SOLVE.V) SOLVE.start().then(view); return view(); }
    fresh();
  });
  const upMat = matUpdater('arena', () => {
    const Gx = G(), d = g.d, l = DB.legalA(Gx, d);
    const safe = l.filter(e => !DB.gainA(Gx, d, e) && !DB.givesA(Gx, d, e)), take = l.filter(e => DB.gainA(Gx, d, e));
    return mt('what the search player sees now', [[l.length, take.length, safe.length]], { d: 0, cols: ['lines left', 'take a box', 'safe lines'], note: safe.length ? 'safe lines left: it takes boxes, then plays a safe line (no counting yet)' : 'no safe line left: the endgame. It counts every way the game can end.' });
  });
  fresh();
})();
