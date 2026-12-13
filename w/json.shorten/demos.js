// Shortening a JSON log line: every demo on the page. They all call the port in shorten.js (SJ).
// Uses the globals from /lib/ia/figure.js ($, $$, esc, setup, evtPos, clamp, RED, TEAL, FG, MUTED); defines none.

(() => {
  const BS = '\\';
  const nb = n => n.toLocaleString('en-US') + ' B';
  const enc = s => SJ.bytes(s);
  const txt = b => SJ.text(b instanceof Uint8Array ? b : Uint8Array.from(b));
  // escaped text with the cut markers in red
  const marked = s => esc(s).replace(/ …\d+ more… |&quot;_&quot;:&quot;\d+ more…&quot;|&quot;…?\d+ more…&quot;/g, m => `<span class="mk">${m}</span>`);

  // ---------- tiny Go highlighter for the static code blocks ----------
  function highlightGo() {
    const KW = /^(func|for|if|else|return|switch|case|default|range|var|const|type|struct|break|continue|go|defer|package|import|map|chan)$/;
    for (const code of $$('pre.go code')) {
      const src = code.textContent;
      const re = /(\/\/[^\n]*)|("(?:\\.|[^"\\\n])*"|`[^`]*`|'(?:\\.|[^'\\])')|\b(\d+)\b|\b([A-Za-z_]\w*)\b/g;
      let out = '', last = 0, m;
      while ((m = re.exec(src))) {
        out += esc(src.slice(last, m.index));
        if (m[1]) out += `<span class="t-c">${esc(m[1])}</span>`;
        else if (m[2]) out += `<span class="t-s">${esc(m[2])}</span>`;
        else if (m[3]) out += `<span class="t-n">${m[3]}</span>`;
        else out += KW.test(m[4]) ? `<span class="t-k">${m[4]}</span>` : esc(m[4]);
        last = re.lastIndex;
      }
      code.innerHTML = out + esc(src.slice(last));
    }
  }

  // ---------- Demo 1: cutting a string ----------
  function demoString() {
    const root = $('#d-str');
    if (!root) return;
    const SRC = '"Alice Nguy' + BS + 'u1ec5n bought a mug at Hàng Bạc 📦, said ' + BS + '"đẹp quá!' + BS + '" ' +
      BS + BS + ' table 7 ' + BS + 'ud83d' + BS + 'ude0b then left a 5' + BS + 'u2b50 review"';
    const b = enc(SRC), c0 = 1, c1 = b.length - 1;
    // tokens: one per rune or escape (a surrogate pair is one token), with its byte span [a, z)
    const toks = [];
    for (let i = c0; i < c1;) {
      let z, kind;
      if (b[i] === 92) {
        if (b[i + 1] === 117) {
          z = i + 6; kind = 'esc';
          const hi = parseInt(txt(b.subarray(i + 2, i + 6)), 16);
          if (hi >= 0xD800 && hi <= 0xDBFF && b[z] === 92 && b[z + 1] === 117) { z += 6; kind = 'pair'; }
        } else { z = i + 2; kind = 'esc'; }
      } else {
        const n = b[i] < 0x80 ? 1 : b[i] < 0xE0 ? 2 : b[i] < 0xF0 ? 3 : 4;
        z = i + n; kind = n > 1 ? 'rune' : 'ascii';
      }
      const raw = txt(b.subarray(i, z));
      toks.push({ a: i, z, kind, raw, title: kind === 'esc' || kind === 'pair' ? `${raw} = ${JSON.parse('"' + raw + '"')}` : '' });
      i = z;
    }
    const box = $('#s-bytes');
    box.innerHTML = `<span class="sj-q">"</span>` + toks.map((t, k) => {
      const label = t.raw === ' ' ? '␣' : t.raw;
      const ticks = Array.from({ length: t.z - t.a }, (_, j) => `<i data-b="${t.a + j}"></i>`).join('');
      return `<span class="sj-tok ${t.kind}" data-k="${k}"${t.title ? ` title="${esc(t.title)}"` : ''}><span class="tx">${esc(label)}</span><span class="tk">${ticks}</span></span>`;
    }).join('') + `<span class="sj-q">"</span>`;
    const chips = $$('.sj-tok', box), ticks = $$('.sj-tok i', box);
    const sl = $('#s-bud'), out = $('#s-out');
    sl.max = b.length;

    const WHY = { escape: 'an escape', rune: 'a UTF-8 rune', surrogate: 'a surrogate pair' };
    // what a cut at exactly half would produce, judged the way a log backend would
    function verdict(bytes) {
      let str;
      try { str = new TextDecoder('utf-8', { fatal: true }).decode(bytes); } catch (e) { return '✗ invalid UTF-8: the split rune shows as �'; }
      let v;
      try { v = JSON.parse(str); } catch (e) { return '✗ invalid JSON: the line no longer parses'; }
      if (/[\uD800-\uDBFF](?![\uDC00-\uDFFF])|(?<![\uD800-\uDBFF])[\uDC00-\uDFFF]/.test(v)) return '✗ valid JSON, but a lone surrogate: the emoji shows as �';
      return '✓ fine';
    }

    function draw() {
      const budget = +sl.value;
      sl.nextElementSibling.textContent = nb(budget);
      const trace = [], r = new SJ.Renderer(b, trace);
      r.render(0, b.length, budget);
      const o = Uint8Array.from(r.out), t = trace[0];
      for (const el of ticks) el.className = '';
      const fits = !t;
      const none = t && t.none;
      chips.forEach((el, k) => {
        const tk = toks[k];
        let st = 'kept';
        if (!fits) st = none || (tk.a >= t.headEnd && tk.z <= t.tailStart) ? 'gone' : 'kept';
        el.className = `sj-tok ${tk.kind} ${st}`;
      });
      const markAt = (pos, cls) => { const el = ticks[pos - c0]; if (el) el.classList.add(cls); };
      const notes = [];
      if (t && !none) {
        markAt(t.headEnd, 'r'); markAt(t.tailStart, 'r');
        for (const [naive, real, side] of [[t.naiveHead, t.headEnd, 'head'], [t.naiveTail, t.tailStart, 'tail']]) {
          if (naive === real) continue;
          markAt(naive, 'n');
          const why = r.whySplit(c0, c1, naive);
          const tk = toks.findIndex(x => x.a < naive && naive < x.z);
          if (tk >= 0) chips[tk].classList.add('split');
          const raw = tk >= 0 ? toks[tk].raw : '';
          notes.push(`The ${side} cut at byte ${naive} would split ${WHY[why] || 'a token'}, <code>${esc(raw)}</code>: moved ${side === 'head' ? 'back' : 'forward'} ${Math.abs(naive - real)} byte${Math.abs(naive - real) > 1 ? 's' : ''}.`);
        }
      }
      let html = `<div class="sj-line">${marked(txt(o))}</div><div class="sj-meta">${nb(o.length)} of ${nb(budget)}` +
        (fits ? ' · fits: copied as is' : none ? ' · no room for a head or a tail' : ` · kept ${t.headEnd - c0} + ${c1 - t.tailStart} bytes, removed ${t.tailStart - t.headEnd}`) + '</div>';
      if (notes.length) {
        const naive = Array.from(b.subarray(0, t.naiveHead)).concat(Array.from(enc(` …${t.naiveTail - t.naiveHead} more… `)), Array.from(b.subarray(t.naiveTail)));
        html += `<div class="sj-note">${notes.join(' ')} A naive cut gives: <b>${verdict(Uint8Array.from(naive))}</b></div>`;
      } else if (t && !none) html += `<div class="sj-note">Both halves end on a boundary: no nudge needed.</div>`;
      out.innerHTML = html;
    }
    sl.addEventListener('input', draw);
    $$('button[data-b]', root).forEach(btn => btn.addEventListener('click', () => { sl.value = btn.dataset.b; draw(); }));
    $('#s-reset').addEventListener('click', () => { sl.value = 84; draw(); });
    draw();
  }

  // ---------- Demo 2: keeping both ends ----------
  function demoArray() {
    const root = $('#d-arr');
    if (!root) return;
    const EVENTS = [
      { type: 'open', at: '09:41:03' },
      { type: 'view', sku: 'MUG-001', note: 'large size, matte finish, gift wrap, ship with the order' },
      'checkout started by Alice Nguyen from Đà Nẵng: 7 items, 84.50 USD',
      { type: 'cart', items: [{ sku: 'MUG-001', qty: 2, price: 1250 }, { sku: 'TEE-L-07', qty: 1, price: 1900, note: 'size L' }, { sku: 'PEN-3PK', qty: 3, price: 450 }, { sku: 'NOTE-A5', qty: 4, price: 600 }, { sku: 'BAG-TOTE', qty: 2, price: 850 }], total: 8450 },
      42,
      { type: 'promo', code: 'WINTER27', ok: false, reason: 'code expired on 2026-02-01, try a newer one' },
      { type: 'address', line1: '12 Hàng Bạc', ward: 'Hàng Đào', district: 'Hoàn Kiếm', city: 'Hà Nội', phone: '(+84) 90 000 0000', note: 'ring twice, the bell is broken' },
      'ok',
      { type: 'pay', amount: 8450, currency: 'USD', method: 'card', result: 'declined', detail: 'the issuer declined the charge: card expired (code 54)' },
      { type: 'close', at: '09:41:09' },
    ];
    const REVIEWS = [
      'Cốc đẹp quá! The matte mug arrived in two days, wrapped in kraft paper with a handwritten note from the shop in Hàng Bạc. Coffee stays warm for ages and the handle fits my hand. Will buy the set of four for the office next month, maybe the teal one too.',
      'Áo vừa vặn, vải mát. The T-shirt runs a little large, so I swapped L for M and the exchange took one message and three days. Colours did not fade after five washes. Printed collar label instead of a tag, which I love. Giao hàng nhanh, đóng gói cẩn thận.',
      'Notebook A5, dotted, 120 pages: the paper takes fountain pen ink with no bleed and only a little ghosting. The cover is soft-touch and picks up fingerprints. Lies flat when open. Bought with the gel pens 3-pack, which skip a bit on the first line, then write smoothly.',
      'Desk lamp: warm light, three brightness steps, USB-C. Đèn rất đẹp nhưng hơi nặng. The base is heavy enough that it never tips, the arm holds any angle, and the switch is quiet. Shipped to Đà Nẵng in four days. Only wish: a longer cable, 1.2 m is short for my desk.',
    ];
    // presets: [data, default budget]
    const SETS = {
      mixed: [EVENTS, 260],
      ids: [Array.from({ length: 16 }, (_, i) => `ord-${10281 + i * 7}`), 160],
      blobs: [REVIEWS, 650],
    };
    const sl = $('#a-bud'), rows = $('#a-rows'), rst = $('#a-reset');
    let b, kidsSrc, maxSize, def;
    function pick(name) {
      const [data, budget] = SETS[name];
      b = enc(JSON.stringify(data)); def = budget;
      kidsSrc = new SJ.Renderer(b).children(0, b.length).kids;
      maxSize = Math.max(...kidsSrc.map(k => k.size));
      sl.max = b.length; sl.value = def; rst.textContent = `↺ ${def} bytes`;
      $$('#a-sets button').forEach(x => x.classList.toggle('on', x.dataset.s === name));
      draw();
    }
    const preview = k => { const s = txt(b.subarray(k.start, k.end)); return s.length > 34 ? s.slice(0, 33) + '…' : s; };

    function draw() {
      const budget = +sl.value;
      sl.nextElementSibling.textContent = nb(budget);
      const trace = [], r = new SJ.Renderer(b, trace);
      r.render(0, b.length, budget);
      const o = Uint8Array.from(r.out);
      const t = trace.find(x => x.kind === 'container' && x.start === 0);
      const n = kidsSrc.length;
      let html = '';
      const rowOf = (k, i, st, used, pickNo, side) => {
        const w = 100 * k.size / maxSize, f = 100 * k.floor / maxSize, u = 100 * (used || 0) / maxSize;
        const badge = pickNo ? `<span class="pk ${side}" title="picked ${pickNo}${pickNo === 1 ? 'st' : pickNo === 2 ? 'nd' : pickNo === 3 ? 'rd' : 'th'}, from the ${side}">${pickNo}</span>` : '<span class="pk none"></span>';
        const sz = st === 'gone' ? `<s>${nb(k.size)}</s>` : used < k.size ? `${nb(k.size)} → <b>${nb(used)}</b>` : nb(k.size);
        return `<div class="sj-row ${st}">${badge}<code class="nm">${esc(preview(k))}</code>` +
          `<span class="bar"><span class="full" style="width:${w}%"></span><span class="use" style="width:${u}%"></span><span class="fl" style="left:${f}%"></span></span><span class="sz">${sz}</span></div>`;
      };
      if (!t) {
        kidsSrc.forEach((k, i) => { html += rowOf(k, i, 'kept', k.size, 0, ''); });
      } else {
        const keptIdx = [...Array(t.h).keys()].concat(Array.from({ length: t.t }, (_, j) => n - t.t + j));
        kidsSrc.forEach((k, i) => {
          if (i === t.h && t.dropped > 0) html += `<div class="sj-row marker"><span class="pk none"></span><code class="nm mk">"${t.dropped} more…"</code><span class="bar"></span><span class="sz">${nb(markerBytes(t.dropped))}</span></div>`;
          const ki = keptIdx.indexOf(i);
          if (ki < 0) { html += rowOf(k, i, 'gone', 0, 0, ''); return; }
          const pickNo = t.order.indexOf(i) + 1;
          html += rowOf(k, i, 'kept', t.used[ki], pickNo, i < t.h ? 'head' : 'tail');
        });
      }
      rows.innerHTML = html;
      const s = $('#a-stats');
      s.innerHTML = !t ? `<span>fits: <b>${nb(b.length)}</b> copied as is</span>` :
        `<span>kept <b>${t.h}</b> from the head, <b>${t.t}</b> from the tail</span><span>dropped <b>${t.dropped}</b></span><span>water level <b>${nb(t.cap)}</b></span><span>output <b>${nb(o.length)}</b> of ${nb(budget)}</span>`;
      $('#a-out').innerHTML = marked(txt(o));
    }
    const markerBytes = d => enc(`"${d} more…"`).length;
    sl.addEventListener('input', draw);
    rst.addEventListener('click', () => { sl.value = def; draw(); });
    $$('#a-sets button').forEach(btn => btn.addEventListener('click', () => pick(btn.dataset.s)));
    pick('mixed');
  }

  // ---------- Demo 3: water-filling ----------
  function demoWaterfill() {
    const root = $('#d-wf');
    if (!root) return;
    // presets: [sizes, default budget]
    const SETS = { mixed: [[24, 70, 150, 260, 410, 640], 900], giant: [[30, 60, 90, 120, 160, 900], 800] };
    const cv = $('#w-cv'), sl = $('#w-bud');
    const H = 260, PAD_T = 26, PAD_B = 30;
    let ctx, W, kids, lo, hi, maxS, def;
    const sum = c => kids.reduce((a, k) => a + Math.min(k.size, Math.max(k.floor, c)), 0);
    function pick(name) {
      const [sizes, budget] = SETS[name];
      kids = sizes.map(size => ({ size, floor: Math.min(size, SJ.MIN_CAP) }));
      lo = kids.reduce((a, k) => a + k.floor, 0); hi = kids.reduce((a, k) => a + k.size, 0);
      maxS = Math.max(...sizes); def = budget;
      sl.min = lo; sl.max = hi; sl.value = def;
      $$('#w-sets button').forEach(x => x.classList.toggle('on', x.dataset.s === name));
      draw();
    }
    const yOf = v => H - PAD_B - (H - PAD_T - PAD_B) * v / maxS;
    function size() { W = Math.max(280, Math.round(cv.clientWidth || 600)); ctx = setup(cv, W, H); }

    function draw() {
      const budget = +sl.value;
      sl.nextElementSibling.textContent = nb(budget);
      const { alloc, cap } = SJ.waterfill(kids, budget);
      ctx.clearRect(0, 0, W, H);
      ctx.fillStyle = '#fff'; ctx.fillRect(0, 0, W, H);
      const n = kids.length, slot = (W - 24) / n, bw = Math.min(64, slot * 0.62);
      kids.forEach((k, i) => {
        const x = 12 + slot * i + (slot - bw) / 2;
        const yTop = yOf(k.size), yA = yOf(alloc[i]), y0 = yOf(0), yF = yOf(k.floor);
        // the part that is cut: hatched
        if (alloc[i] < k.size) {
          ctx.save(); ctx.beginPath(); ctx.rect(x, yTop, bw, yA - yTop); ctx.clip();
          ctx.strokeStyle = 'rgba(86,124,119,0.45)'; ctx.lineWidth = 1;
          for (let d = -bw; d < (yA - yTop) + bw; d += 6) { ctx.beginPath(); ctx.moveTo(x, yTop + d); ctx.lineTo(x + bw, yTop + d - bw); ctx.stroke(); }
          ctx.restore();
        }
        // what it keeps
        ctx.fillStyle = 'rgba(204,42,65,0.28)'; ctx.fillRect(x, yA, bw, y0 - yA);
        ctx.fillStyle = RED; ctx.fillRect(x, yA, bw, 2);
        // outline = full size
        ctx.strokeStyle = FG; ctx.lineWidth = 1.2; ctx.strokeRect(x + 0.5, yTop + 0.5, bw - 1, y0 - yTop - 1);
        // floor tick
        ctx.strokeStyle = TEAL; ctx.lineWidth = 3; ctx.beginPath(); ctx.moveTo(x - 4, yF); ctx.lineTo(x + 8, yF); ctx.stroke();
        // labels
        ctx.fillStyle = MUTED; ctx.font = '12px "JetBrains Mono", monospace'; ctx.textAlign = 'center';
        ctx.fillText(nb(k.size), x + bw / 2, H - 10);
        ctx.fillStyle = FG; ctx.font = '600 12px "JetBrains Mono", monospace';
        const ly = Math.max(PAD_T - 6, yA - 6);
        if (alloc[i] < k.size) ctx.fillText(String(alloc[i]), x + bw / 2, Math.min(y0 - 6, yA + 16));
        else ctx.fillText('✓', x + bw / 2, ly);
      });
      // the water line
      const yc = yOf(cap);
      ctx.strokeStyle = RED; ctx.lineWidth = 1.5; ctx.setLineDash([6, 4]);
      ctx.beginPath(); ctx.moveTo(4, yc); ctx.lineTo(W - 4, yc); ctx.stroke(); ctx.setLineDash([]);
      const label = cap >= maxS ? 'everything fits' : `cap c = ${cap} B`;
      ctx.font = '600 12px "JetBrains Mono", monospace'; ctx.textAlign = 'left';
      const tw = ctx.measureText(label).width, lx = 8, ly = Math.max(14, yc - 6);
      ctx.fillStyle = '#fff'; ctx.fillRect(lx - 3, ly - 12, tw + 6, 16);
      ctx.fillStyle = RED; ctx.fillText(label, lx, ly);
      const total = alloc.reduce((a, v) => a + v, 0);
      $('#w-stats').innerHTML = `<span>Σ kept <b>${nb(total)}</b> ≤ budget ${nb(budget)}</span><span>cut <b>${kids.filter((k, i) => alloc[i] < k.size).length}</b> of ${n}</span><span>floors Σ ${nb(lo)} · sizes Σ ${nb(hi)}</span>`;
    }
    let drag = false;
    const fromY = e => {
      const [, y] = evtPos(cv, e);
      const c = Math.round(clamp((H - PAD_B - y) * maxS / (H - PAD_T - PAD_B), 0, maxS));
      sl.value = clamp(sum(c), lo, hi); draw();
    };
    cv.addEventListener('pointerdown', e => { drag = true; cv.setPointerCapture(e.pointerId); fromY(e); });
    cv.addEventListener('pointermove', e => { if (drag) fromY(e); });
    cv.addEventListener('pointerup', () => { drag = false; });
    cv.addEventListener('keydown', e => {
      const d = e.key === 'ArrowUp' || e.key === 'ArrowRight' ? 10 : e.key === 'ArrowDown' || e.key === 'ArrowLeft' ? -10 : 0;
      if (!d) return;
      e.preventDefault(); sl.value = clamp(+sl.value + d, lo, hi); draw();
    });
    sl.addEventListener('input', draw);
    $('#w-reset').addEventListener('click', () => { sl.value = def; draw(); });
    $$('#w-sets button').forEach(btn => btn.addEventListener('click', () => pick(btn.dataset.s)));
    size(); pick('mixed');
    let rt; window.addEventListener('resize', () => { clearTimeout(rt); rt = setTimeout(() => { size(); draw(); }, 80); });
  }

  // ---------- sample log lines (all made up) ----------
  const STACK = 'goroutine 112 [running]:\nshop/checkout.(*Service).Pay(0xc000412000, {0x1a2b3c0, 0xc0004e2a50}, 0xc0001f4d80)\n\t/app/checkout/pay.go:212 +0x3c5\nshop/checkout.(*Service).Checkout(0xc000412000, {0x1a2b3c0, 0xc0004e2a50}, {0xc00028e0f0, 0x9})\n\t/app/checkout/checkout.go:88 +0x21e\nshop/api.(*Handler).PostCheckout(0xc0001b6a80, {0x1a29f60, 0xc0004c61c0}, 0xc000176500)\n\t/app/api/checkout.go:41 +0x1b4\nnet/http.HandlerFunc.ServeHTTP(0xc0004b8c60, {0x1a29f60, 0xc0004c61c0}, 0xc000176500)\n\t/usr/local/go/src/net/http/server.go:2220 +0x29\nnet/http.(*ServeMux).ServeHTTP(0xc0000d3a40, {0x1a29f60, 0xc0004c61c0}, 0xc000176500)\n\t/usr/local/go/src/net/http/server.go:2747 +0x1c5';
  const CHECKOUT = {
    level: 'error', ts: 1796630400.123, caller: 'checkout/pay.go:212',
    msg: 'checkout failed: payment declined for order ord-10293',
    trace_id: '7f3a9c2e5b1d4f6081a2c3d4e5f60718', span_id: '81a2c3d4e5f60718', request_id: 'req-8c41a2f0',
    user_id: 'u-1029', order_id: 'ord-10293', attempt: 3,
    sql: "SELECT o.id, o.status, o.total, i.sku, i.qty, i.price FROM orders o JOIN order_items i ON i.order_id = o.id WHERE o.user_id = $1 AND o.created_at > now() - interval '30 days' ORDER BY o.created_at DESC LIMIT 50",
    error: 'payment declined: card expired (code 54)',
    error_stack: STACK,
    cart: { items: [{ sku: 'MUG-001', name: 'Café mug, matte', qty: 2, price: 1250 }, { sku: 'TEE-L-07', name: 'T-shirt, size L', qty: 1, price: 1900, note: 'size L' }, { sku: 'PEN-3PK', name: 'Gel pens, 3-pack', qty: 3, price: 450 }, { sku: 'NOTE-A5', name: 'Notebook A5', qty: 4, price: 600 }, { sku: 'BAG-TOTE', name: 'Canvas tote', qty: 2, price: 850 }, { sku: 'LAMP-DESK', name: 'Desk lamp', qty: 1, price: 2900 }], subtotal: 8450, shipping: 500, currency: 'USD' },
    headers: { 'content-type': 'application/json', 'user-agent': 'ShopApp/4.12.0 (iPhone; iOS 18.1)', 'accept-language': 'vi-VN,vi;q=0.9,en;q=0.8', 'x-forwarded-for': '203.0.113.42', 'x-request-start': '1796630399981' },
    response: '{"error":{"code":"card_declined","decline_code":"expired_card","message":"Your card has expired. Please use a different card or contact your bank.","param":"payment_method","type":"card_error"},"request_log_url":"https://payments.example.com/logs/req_0000000000"}',
  };
  const QUERY = {
    level: 'warn', ts: 1796630412.5, caller: 'store/orders.go:301', msg: 'slow query', elapsed_ms: 2412, rows: 50,
    sql: 'SELECT o.id, o.status, o.total, o.created_at, c.name, c.email, a.line1, a.city, i.sku, i.qty, i.price, p.name AS product, p.category FROM orders o JOIN customers c ON c.id = o.customer_id JOIN addresses a ON a.id = o.address_id JOIN order_items i ON i.order_id = o.id JOIN products p ON p.sku = i.sku WHERE o.created_at BETWEEN $1 AND $2 AND o.status IN (\'paid\', \'shipped\', \'refunded\') AND (c.city = $3 OR a.city = $3) AND p.category = ANY($4) ORDER BY o.created_at DESC, o.id DESC LIMIT 50 OFFSET 1200',
    args: ['2026-11-01', '2026-12-01', 'Hà Nội', ['mugs', 'shirts', 'pens', 'notebooks', 'bags']],
    plan: 'Limit  (cost=48211.33..48211.46 rows=50 width=212)\n  ->  Sort  (cost=48208.33..48231.70 rows=9348 width=212)\n        Sort Key: o.created_at DESC, o.id DESC\n        ->  Hash Join  (cost=1822.11..47859.02 rows=9348 width=212)\n              Hash Cond: (i.sku = p.sku)\n              ->  Nested Loop  (cost=1.13..45822.81 rows=12811 width=180)\n                    ->  Index Scan using orders_created_at_idx on orders o  (cost=0.43..18233.10 rows=6120 width=64)',
  };
  const SEARCH = {
    level: 'info', ts: 1796630440.7, caller: 'api/middleware.go:58', method: 'GET',
    path: '/api/v2/products/search?q=c%E1%BB%91c%20g%E1%BB%91m&category=mugs&category=notebooks&color=teal&color=matte-black&price_min=500&price_max=3000&ship_to=H%C3%A0%20N%E1%BB%99i&sort=popular&page=3&per_page=48&utm_source=newsletter&utm_medium=email&utm_campaign=winter-sale-2026&ref=home-banner',
    status_code: 200, elapsed_ms: 38, request_id: 'req-9b17c4e2', user_id: 'u-1029',
    query: { q: 'cốc gốm', category: ['mugs', 'notebooks'], color: ['teal', 'matte-black'], price: [500, 3000], ship_to: 'Hà Nội', sort: 'popular', page: 3, per_page: 48 },
    result_ids: ['MUG-001', 'MUG-014', 'MUG-022', 'NOTE-A5', 'NOTE-A6', 'MUG-031', 'NOTE-B5', 'MUG-040'],
  };
  const EVENTS = {
    level: 'info', ts: 1796630420.01, caller: 'session/replay.go:77', msg: 'session replay', request_id: 'req-55e0',
    events: Array.from({ length: 24 }, (_, i) => ({ seq: i + 1, type: ['open', 'view', 'scroll', 'tap', 'type', 'close'][i % 6], at: `09:41:${String(3 + i).padStart(2, '0')}`, target: ['#menu', '#mug-001', '#cart', '#pay'][i % 4] })),
  };
  const EMOJI = '{"level":"info","ts":1796630430.2,"msg":"review posted","user_id":"u-77","review":"C' + BS + 'u1ed1c ' + BS + 'u0111' + BS + 'u1eb9p qu' + BS + 'u00e1! ' + BS + 'ud83d' + BS + 'ude0b ' + BS + '"best shop in H' + BS + 'u00e0 N' + BS + 'u1ed9i' + BS + '" ' + BS + 'ud83d' + BS + 'udce6' + BS + 'ud83d' + BS + 'udce6' + BS + 'ud83d' + BS + 'udce6 Giao hàng nhanh, đóng gói cẩn thận, áo vừa vặn, nhân viên dễ thương ' + BS + 'ud83d' + BS + 'udc4d' + BS + 'ud83d' + BS + 'udc4d path C:' + BS + BS + 'photos' + BS + BS + 'mug.jpg ' + BS + 'u2b50' + BS + 'u2b50' + BS + 'u2b50' + BS + 'u2b50' + BS + 'u2b50 Will come back with Alice Nguyen and the whole team next week, maybe twice ' + BS + 'ud83d' + BS + 'ude02"}';
  const BAD = '{"level":"error","msg":"half a line from somewhere","cart":{"items":[{"sku":"MUG-001","qty":2},{"sku":"TEE-L-07"' + ',"note":"' + 'x'.repeat(600) + '"';

  // ---------- Demo 4: field priorities ----------
  function demoTop() {
    const root = $('#d-top');
    if (!root) return;
    // presets: [line, default base]
    const SETS = { checkout: [CHECKOUT, 1400], query: [QUERY, 400], path: [SEARCH, 500] };
    const sl = $('#t-bud'), ext = $('#t-ext');
    let b, def;
    function pick(name) {
      const [line, base] = SETS[name];
      b = enc(JSON.stringify(line) + '\n'); def = base;
      sl.max = b.length; sl.value = def; ext.checked = true;
      $$('#t-sets button').forEach(x => x.classList.toggle('on', x.dataset.s === name));
      draw();
    }
    const TIER = ['p0', 'p1', 'p2'];
    function draw() {
      const base = +sl.value, total = ext.checked ? base * 4 : base;
      sl.nextElementSibling.textContent = nb(base);
      const trace = [];
      const res = SJ.shortenTo(b, { base, total }, trace);
      const o = res.out;
      const top = trace.find(x => x.kind === 'top');
      const lim = Math.max(base, SJ.MIN_LIMIT);
      // the members as the input lists them
      const r0 = new SJ.Renderer(b), members = [];
      r0.eachChild(0, b.length - 1, c => members.push(c));
      const maxSize = Math.max(...members.map(c => c.size));
      const byStart = new Map((top ? top.members : []).map(c => [c.start, c]));
      let untieredKids = null;
      if (top && top.untiered) {
        const tc = trace.find(x => x.kind === 'container' && x.start === 0);
        if (tc) {
          const keptIdx = [...Array(tc.h).keys()].concat(Array.from({ length: tc.t }, (_, j) => tc.kids.length - tc.t + j));
          untieredKids = new Map(keptIdx.map((ki, j) => [tc.kids[ki].start, tc.used[j]]));
        }
      }
      let html = '';
      const demoted = [];
      for (const m of members) {
        const key = txt(b.subarray(m.key0 + 1, m.key1 - 1));
        if (SJ.fieldTier(key, 0) === SJ.P0 && SJ.fieldTier(key, m.end - m.start) !== SJ.P0) demoted.push(key);
        const t = byStart.get(m.start);
        let role, used;
        if (!top) { role = SJ.EXT_KEYS.has(key) ? 'ext' : TIER[SJ.fieldTier(key, m.end - m.start)]; used = m.size; }
        else {
          role = t.role === 'ext' ? 'ext' : t.role === 'p0' ? 'p0' : t.role === 'reserved' ? 'rs' : TIER[t.tier];
          used = untieredKids ? untieredKids.get(m.start) : t.kept ? t.out : undefined;
        }
        const label = { p0: 'P0', rs: 'small', p1: 'P1', p2: 'P2', ext: 'ext' }[role];
        const st = used === undefined ? 'gone' : 'kept';
        const w = 100 * m.size / maxSize, u = 100 * (used || 0) / maxSize;
        const sz = st === 'gone' ? `<s>${nb(m.size)}</s> dropped` : used < m.size ? `${nb(m.size)} → <b>${nb(used)}</b>` : `${nb(m.size)} whole`;
        html += `<div class="sj-row ${st}"><span class="sj-tier ${role}">${label}</span><code class="nm">${esc(key)}</code>` +
          `<span class="bar"><span class="full" style="width:${w}%"></span><span class="use ${role}" style="width:${u}%"></span></span><span class="sz">${sz}</span></div>`;
      }
      $('#t-rows').innerHTML = html;
      let status;
      if (!top) status = `The line is ${nb(b.length)}: it fits${b.length > lim ? ' because only the extended members are over the base' : ''}, so it is written unchanged.`;
      else if (top.untiered) status = `Even P0, the small members and the extended floors don't fit in ${nb(lim)}: the top level is rendered like any other object, without priorities.`;
      else {
        const name = SJ.TIER_NAMES[top.pick];
        const whole = top.pick === SJ.P2 ? 'P0, the small members and P1 fit whole' : 'P2 is gone; P0 and the small members fit whole';
        status = `Shrinking <b>${name}</b>. ${whole}.` + (top.dropped ? ` <b>${top.dropped}</b> member${top.dropped > 1 ? 's' : ''} dropped into one marker.` : '') +
          ` Base ${nb(lim)}, total ${nb(Math.max(total, lim))}: the extended members may take the line past the base, the rest must fit in it.`;
      }
      if (demoted.length) status += ` <code>${esc(demoted.join(', '))}</code> is a P0 key, but its value is over ${SJ.P0_MAX} bytes: demoted to P2.`;
      status += `<br>Output <b>${nb(o.length)}</b> (newline included) · ${SJ.valid(o) ? '✓ valid JSON' : '✗ invalid JSON'}`;
      $('#t-status').innerHTML = status;
      $('#t-out').innerHTML = marked(txt(o));
    }
    sl.addEventListener('input', draw);
    ext.addEventListener('change', draw);
    $('#t-reset').addEventListener('click', () => { sl.value = def; ext.checked = true; draw(); });
    $$('#t-sets button').forEach(btn => btn.addEventListener('click', () => pick(btn.dataset.s)));
    pick('checkout');
  }

  // ---------- Demo 5: playground ----------
  function demoPlay() {
    const root = $('#d-play');
    if (!root) return;
    const SAMPLES = { checkout: JSON.stringify(CHECKOUT), query: JSON.stringify(QUERY), events: JSON.stringify(EVENTS), emoji: EMOJI, bad: BAD };
    const ta = $('#p-in'), sl = $('#p-bud'), ext = $('#p-ext');
    let cur = 'checkout';
    function pick(name) {
      cur = name; ta.value = SAMPLES[name];
      $$('#p-samples button').forEach(x => x.classList.toggle('on', x.dataset.s === name));
      run();
    }
    function run() {
      const base = +sl.value, total = ext.checked ? base * 4 : base;
      sl.nextElementSibling.textContent = nb(base);
      const line = ta.value.replace(/\s+$/, '') + '\n';
      const b = enc(line);
      const res = SJ.shortenTo(b, { base, total });
      const o = res.out, lim = Math.max(base, SJ.MIN_LIMIT), tot = Math.max(total, lim);
      const ok = v => v ? '<b class="ok">✓</b>' : '<b class="no">✗</b>';
      const unchanged = o === b;
      const isValid = SJ.valid(o), prefixed = txt(o.subarray(0, 16)) === '{"_shorten":"1",';
      // the contract: never over total, and never over base when the line has no extended member
      const cap = isValid && SJ.extValueBytes(b) > 0 ? tot : lim;
      $('#p-stats').innerHTML = res.extra
        ? `<span>${ok(false)} shortening failed: the original line goes out as is, after one error line</span>`
        : `<span>in <b>${nb(b.length)}</b></span><span>out <b>${nb(o.length)}</b> ≤ ${nb(cap)} ${ok(o.length <= cap)}</span>` +
          (cap > lim && !unchanged ? `<span>without extended values ${nb(o.length - SJ.extValueBytes(o))} ≤ ${nb(lim)} ${ok(o.length - SJ.extValueBytes(o) <= lim)}</span>` : '') +
          `<span>valid JSON ${ok(isValid)}</span>` +
          (unchanged ? `<span>fits: unchanged ${ok(true)}</span>` : `<span>starts with {"_shorten":"1", ${ok(prefixed)}</span>`);
      const ex = $('#p-extra');
      ex.hidden = !res.extra;
      ex.textContent = res.extra || '';
      $('#p-out').innerHTML = marked(txt(o));
    }
    $$('#p-samples button').forEach(btn => btn.addEventListener('click', () => pick(btn.dataset.s)));
    let t;
    ta.addEventListener('input', () => { clearTimeout(t); t = setTimeout(run, 60); });
    sl.addEventListener('input', run);
    ext.addEventListener('change', run);
    $('#p-reset').addEventListener('click', () => { sl.value = 900; ext.checked = true; pick('checkout'); });
    pick(cur);
  }

  function go() {
    highlightGo();
    demoString();
    demoArray();
    demoWaterfill();
    demoTop();
    demoPlay();
  }
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', go); else go();
})();
