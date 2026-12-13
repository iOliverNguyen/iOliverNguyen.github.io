// board.js: an SVG dots-and-boxes board. Tap or click between two dots to draw; keyboard: Tab to an edge, Enter.
// BOARD.make(host, G, {onEdge, onHover, small}) -> {render(view), svg}
// view: {d: drawn edges (Uint8Array), edgeBy: who drew each (−1/0/1), owner: per box (−1/0/1),
//        values: {edge: number} shown on undrawn edges (red = good for the mover, teal = bad),
//        mark: [edges] to ring, last: edge drawn last, live: edges that can be clicked (default: all undrawn)}
// Player 0 is red ("you", or the first player), player 1 is teal.
const BOARD = (() => {
  const CELL = 64, PAD = 16;
  function make(host, G, opts = {}) {
    const W = G.n * CELL + 2 * PAD, H = G.m * CELL + 2 * PAD;
    const svg = document.createElementNS(NS, 'svg');
    svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
    svg.setAttribute('class', 'board' + (opts.small ? ' small' : ''));
    svg.setAttribute('role', 'group');
    svg.setAttribute('aria-label', `${G.m} by ${G.n} dots and boxes board`);
    const el = (tag, attrs, parent = svg) => { const x = document.createElementNS(NS, tag); for (const k in attrs) x.setAttribute(k, attrs[k]); parent.appendChild(x); return x; };
    const xy = (r, c) => [PAD + c * CELL, PAD + r * CELL];
    const ends = e => { const g = G.edges[e]; const [x1, y1] = xy(g.r, g.c); return g.dir === 'h' ? [x1, y1, x1 + CELL, y1] : [x1, y1, x1, y1 + CELL]; };
    const boxes = G.boxEdges.map((_, b) => { const r = Math.floor(b / G.n), c = b % G.n, [x, y] = xy(r, c); return el('rect', { x: x + 3, y: y + 3, width: CELL - 6, height: CELL - 6, rx: 4, class: 'bx' }); });
    const lines = [], hits = [], labels = [];
    for (let e = 0; e < G.E; e++) {
      const [x1, y1, x2, y2] = ends(e);
      lines.push(el('line', { x1, y1, x2, y2, class: 'ed' }));
      labels.push(el('text', { x: (x1 + x2) / 2 + (y1 === y2 ? 0 : 0), y: (y1 + y2) / 2 + (y1 === y2 ? -6 : 4), class: 'ev', 'text-anchor': 'middle' }));
      const h = el('line', { x1, y1, x2, y2, class: 'hit', tabindex: 0, role: 'button' });
      h.addEventListener('click', () => { if (h.classList.contains('on') && opts.onEdge) opts.onEdge(e); });
      h.addEventListener('keydown', ev => { if ((ev.key === 'Enter' || ev.key === ' ') && h.classList.contains('on') && opts.onEdge) { ev.preventDefault(); opts.onEdge(e); } });
      h.addEventListener('pointerenter', () => opts.onHover && opts.onHover(e));
      h.addEventListener('pointerleave', () => opts.onHover && opts.onHover(null));
      h.addEventListener('focus', () => opts.onHover && opts.onHover(e));
      h.addEventListener('blur', () => opts.onHover && opts.onHover(null));
      hits.push(h);
    }
    for (let r = 0; r <= G.m; r++) for (let c = 0; c <= G.n; c++) { const [x, y] = xy(r, c); el('circle', { cx: x, cy: y, r: 4, class: 'dot' }); }
    host.innerHTML = ''; host.appendChild(svg);

    function render(v) {
      const vals = v.values || {}, mx = Math.max(1, ...Object.values(vals).map(Math.abs));
      for (let b = 0; b < G.NB; b++) boxes[b].setAttribute('class', 'bx' + (v.owner && v.owner[b] >= 0 ? ' p' + v.owner[b] : ''));
      for (let e = 0; e < G.E; e++) {
        const drawn = !!v.d[e], live = !drawn && (!v.live || v.live.includes(e)) && !v.locked;
        const by = v.edgeBy ? v.edgeBy[e] : -1;
        let cls = 'ed' + (drawn ? ' on' + (by >= 0 ? ' by' + by : '') : '') + (e === v.last ? ' last' : '') + (v.mark && v.mark.includes(e) ? ' mark' : '');
        const val = vals[e];
        lines[e].removeAttribute('style');
        if (!drawn && val !== undefined) {
          const t = clamp(val / mx, -1, 1), a = (0.25 + Math.abs(t) * 0.75).toFixed(2);
          lines[e].setAttribute('style', `stroke:${t >= 0 ? `rgba(204,42,65,${a})` : `rgba(86,124,119,${a})`}`);
          cls += ' valued';
        }
        lines[e].setAttribute('class', cls);
        labels[e].textContent = !drawn && val !== undefined ? (val > 0 ? '+' : val < 0 ? '−' : '') + Math.abs(val) : '';
        hits[e].setAttribute('class', 'hit' + (live ? ' on' : ''));
        hits[e].setAttribute('tabindex', live ? 0 : -1);
        const g = G.edges[e];
        hits[e].setAttribute('aria-label', `${g.dir === 'h' ? 'horizontal' : 'vertical'} line, row ${g.r + 1}, column ${g.c + 1}${val !== undefined && !drawn ? ', value ' + val : ''}`);
      }
    }
    return { render, svg };
  }
  return { make };
})();
