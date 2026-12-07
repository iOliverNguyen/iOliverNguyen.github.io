// Sections 1–2: an 8-byte model you can drag, and a float you can flip bit by bit.
(() => {
  // ---------- 1. the 8-byte model ----------
  const cv = $('#line-cv'), bytesBox = $('#line-bytes'), out = $('#line-out');
  if (!cv) return;
  // made-up points: frog length (cm) -> jump (m)
  const PTS = [[1.5, 0.6], [2.5, 1.5], [3.5, 1.7], [5, 2.6], [6.5, 3.1], [8, 4.1], [9, 4.3]];
  const W0 = 0.48, B0 = 0.3;
  const W = 360, H = 240, X0 = 0, X1 = 10, Y0 = 0, Y1 = 5;
  const px = x => 34 + (x - X0) / (X1 - X0) * (W - 44), py = y => H - 26 - (y - Y0) / (Y1 - Y0) * (H - 40);
  const uy = p => Y0 + (H - 26 - p) / (H - 40) * (Y1 - Y0);
  const buf = new DataView(new ArrayBuffer(8));
  let w = W0, b = B0, drag = null;
  const ctx = setup(cv, W, H);
  const HX = [1, 9]; // handle x positions

  function draw() {
    ctx.clearRect(0, 0, W, H);
    ctx.fillStyle = '#fff'; ctx.fillRect(0, 0, W, H);
    ctx.strokeStyle = 'rgba(34,39,42,0.12)'; ctx.lineWidth = 1; ctx.beginPath();
    for (let x = 0; x <= 10; x += 2) { ctx.moveTo(px(x), py(0)); ctx.lineTo(px(x), py(5)); }
    for (let y = 0; y <= 5; y++) { ctx.moveTo(px(0), py(y)); ctx.lineTo(px(10), py(y)); }
    ctx.stroke();
    ctx.fillStyle = MUTED; ctx.font = '11px JetBrains Mono, monospace'; ctx.textAlign = 'center';
    for (let x = 0; x <= 10; x += 2) ctx.fillText(x, px(x), H - 10);
    ctx.textAlign = 'right';
    for (let y = 0; y <= 5; y++) ctx.fillText(y, 28, py(y) + 4);
    ctx.textAlign = 'left'; ctx.fillText('frog length (cm) →', px(5.6), H - 30);
    ctx.save(); ctx.translate(12, py(4.6)); ctx.fillText('jump (m)', 0, 0); ctx.restore();
    // points and their errors
    for (const [x, y] of PTS) {
      ctx.strokeStyle = 'rgba(86,124,119,0.6)'; ctx.setLineDash([2, 2]); ctx.beginPath(); ctx.moveTo(px(x), py(y)); ctx.lineTo(px(x), py(w * x + b)); ctx.stroke(); ctx.setLineDash([]);
      ctx.fillStyle = TEAL; ctx.beginPath(); ctx.arc(px(x), py(y), 4, 0, 7); ctx.fill();
    }
    ctx.save(); ctx.beginPath(); ctx.rect(px(0), py(5), px(10) - px(0), py(0) - py(5)); ctx.clip();
    ctx.strokeStyle = RED; ctx.lineWidth = 2.2; ctx.beginPath(); ctx.moveTo(px(0), py(b)); ctx.lineTo(px(10), py(w * 10 + b)); ctx.stroke();
    ctx.restore();
    for (const hx of HX) {
      ctx.fillStyle = '#fff'; ctx.strokeStyle = RED; ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(px(hx), py(w * hx + b), 7, 0, 7); ctx.fill(); ctx.stroke();
    }
  }
  function paintBytes(skip) {
    buf.setFloat32(0, w, true); buf.setFloat32(4, b, true);
    $$('input', bytesBox).forEach((inp, i) => { if (i !== skip) { inp.value = hex2(buf.getUint8(i)); inp.classList.remove('bad'); } });
    const mse = PTS.reduce((s, [x, y]) => s + (w * x + b - y) ** 2, 0) / PTS.length;
    out.innerHTML = `w = <b>${fmt(Math.fround(w), 4)}</b> · b = <b>${fmt(Math.fround(b), 4)}</b> · a 5 cm frog jumps <b>${fmt(w * 5 + b, 2)} m</b> · average squared error ${fmt(mse, 3)}`;
    upMat(); upTex();
    CH.notify('line', { w: buf.getFloat32(0, true), bytes: [...new Uint8Array(buf.buffer)] });
  }
  bytesBox.innerHTML = ['w', 'b'].map((n, k) => `<span class="bgroup"><span class="blabel">${n} · 4 bytes</span>${[0, 1, 2, 3].map(i => `<input class="byte" maxlength="2" spellcheck="false" autocomplete="off" aria-label="${n} byte ${i}" data-i="${k * 4 + i}">`).join('')}</span>`).join('');
  $$('input', bytesBox).forEach(inp => inp.addEventListener('input', () => {
    const i = +inp.dataset.i, v = inp.value.trim();
    if (!/^[0-9a-fA-F]{2}$/.test(v)) { inp.classList.toggle('bad', v.length === 2); return; }
    inp.classList.remove('bad');
    buf.setUint8(i, parseInt(v, 16));
    const nw = buf.getFloat32(0, true), nb = buf.getFloat32(4, true);
    w = nw; b = nb; draw(); paintBytes(i);
  }));
  function hit(e) {
    const [x, y] = evtPos(cv, e);
    let best = null, bd = 18;
    HX.forEach((hx, k) => { const d = Math.hypot(x - px(hx), y - py(w * hx + b)); if (d < bd) { bd = d; best = k; } });
    return best;
  }
  function move(e) {
    if (drag === null) { cv.style.cursor = hit(e) !== null ? 'grab' : 'default'; return; }
    e.preventDefault();
    const [, yy] = evtPos(cv, e), y = clamp(uy(yy), -1, 7);
    const other = HX[1 - drag], oy = w * other + b, hx = HX[drag];
    w = (y - oy) / (hx - other); b = oy - w * other;
    draw(); paintBytes();
  }
  cv.addEventListener('pointerdown', e => { drag = hit(e); if (drag !== null) { cv.setPointerCapture(e.pointerId); move(e); } });
  cv.addEventListener('pointermove', move);
  cv.addEventListener('pointerup', () => { drag = null; });
  cv.addEventListener('keydown', e => {
    const k = { ArrowUp: [0, 0.05], ArrowDown: [0, -0.05], ArrowRight: [0.02, 0], ArrowLeft: [-0.02, 0] }[e.key];
    if (!k) return;
    e.preventDefault(); w += k[0]; b += k[1]; draw(); paintBytes();
  });
  $('#line-reset').onclick = () => { w = W0; b = B0; draw(); paintBytes(); };
  $('#line-save').onclick = () => {
    buf.setFloat32(0, w, true); buf.setFloat32(4, b, true);
    const a = document.createElement('a');
    a.href = URL.createObjectURL(new Blob([new Uint8Array(buf.buffer.slice(0))], { type: 'application/octet-stream' }));
    a.download = 'frog-jump.model'; a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  };
  const upMat = matUpdater('line', () => {
    const bs = [...new Uint8Array(buf.buffer)];
    return meq([mt('w', [[Math.fround(w)]], { d: 4 }), mt('b', [[Math.fround(b)]], { d: 4 })]) +
      `<div class="mt"><div class="mt-h">the file<span class="mt-s">8 bytes</span></div><table class="mt-t"><tr>${bs.map((_, i) => `<th>${i}</th>`).join('')}</tr><tr>${bs.map(v => `<td>${hex2(v)}</td>`).join('')}</tr></table></div>`;
  });
  const upTex = mathUpdater('line', () => tex($('#line-tex'), `\\hat y = \\underbrace{${num(Math.fround(w), 4)}}_{w}\\cdot x + \\underbrace{${num(Math.fround(b), 4)}}_{b} \\qquad \\hat y(5) = ${num(w * 5 + b, 3)}\\text{ m}`));
  PYHOOKS.line = {
    inject: () => { buf.setFloat32(0, w, true); buf.setFloat32(4, b, true); return { HEX: [...new Uint8Array(buf.buffer)].map(hex2).join('') }; },
    apply: ex => {
      if (typeof ex.w !== 'number' || typeof ex.b !== 'number') return 'export needs numbers "w" and "b"';
      w = ex.w; b = ex.b; draw(); paintBytes(); return 'line updated ↑';
    },
  };
  draw(); paintBytes();
})();

// ---------- 2. a float, bit by bit ----------
var float = (() => {
  const host = $('#fl-bits');
  if (!host) return { set() {} };
  const FMT = {
    f32: { e: 8, m: 23, bias: 127 },
    f16: { e: 5, m: 10, bias: 15 },
    bf16: { e: 8, m: 7, bias: 127 },
  };
  let fmtId = 'f32', bits = [], asked = 0.48;
  const f32 = new Float32Array(1), u32 = new Uint32Array(f32.buffer);

  function encode(x) { // -> bit array, sign first
    const F = FMT[fmtId], n = 1 + F.e + F.m;
    if (fmtId === 'f32' || fmtId === 'bf16') {
      f32[0] = fmtId === 'bf16' ? MI.quant.toBF16(x) : x;
      const u = u32[0] >>> (fmtId === 'bf16' ? 16 : 0);
      return Array.from({ length: n }, (_, i) => (u >>> (n - 1 - i)) & 1);
    }
    // f16 from the rounded value
    const v = MI.quant.toF16(x), s = v < 0 || Object.is(v, -0) ? 1 : 0, a = Math.abs(v);
    let E, M;
    if (a === 0) { E = 0; M = 0; } else if (!isFinite(a)) { E = 31; M = isNaN(a) ? 1 : 0; } else {
      const e = Math.floor(Math.log2(a));
      if (e < -14) { E = 0; M = Math.round(a / Math.pow(2, -24)); } else { E = e + 15; M = Math.round((a / Math.pow(2, e) - 1) * 1024); if (M === 1024) { M = 0; E++; } }
    }
    const u = (s << 15) | (E << 10) | M;
    return Array.from({ length: 16 }, (_, i) => (u >>> (15 - i)) & 1);
  }
  function decode() {
    const F = FMT[fmtId], s = bits[0];
    let E = 0, M = 0;
    for (let i = 1; i <= F.e; i++) E = E * 2 + bits[i];
    for (let i = 1 + F.e; i < bits.length; i++) M = M * 2 + bits[i];
    const top = (1 << F.e) - 1;
    let v, kind = 'normal';
    if (E === top) { v = M ? NaN : Infinity; kind = M ? 'NaN' : 'infinity'; }
    else if (E === 0) { v = M * Math.pow(2, 1 - F.bias - F.m); kind = M ? 'subnormal' : 'zero'; }
    else v = (1 + M / Math.pow(2, F.m)) * Math.pow(2, E - F.bias);
    return { s, E, M, v: s ? -v : v, kind, F };
  }
  function paint() {
    const F = FMT[fmtId], d = decode();
    host.innerHTML = bits.map((b, i) => {
      const part = i === 0 ? 'sgn' : i <= F.e ? 'exp' : 'man';
      return `<button class="bit ${part}${b ? ' one' : ''}" data-i="${i}" aria-label="bit ${i}, ${part}, ${b}">${b}</button>`;
    }).join('');
    $('#fl-parts').innerHTML = `<span class="sgn">sign 1</span><span class="exp">exponent ${F.e}</span><span class="man">fraction ${F.m}</span><span class="small">${bits.length} bits = ${bits.length / 8} bytes</span>`;
    const err = d.v - asked;
    $('#fl-out').innerHTML = `stored value <b>${isFinite(d.v) ? +d.v.toPrecision(10) : d.v}</b> · you asked for ${asked} · ${d.kind === 'normal' ? `off by ${err === 0 ? 'nothing' : (+err.toPrecision(3)).toString()}` : d.kind}`;
    upTex();
    CH.notify('float', { x: asked, v: d.v });
  }
  function set(x) { asked = x; bits = encode(x); $('#fl-in').value = +(+x).toPrecision(9); paint(); }
  host.addEventListener('click', e => {
    const b = e.target.closest('.bit'); if (!b) return;
    bits[+b.dataset.i] ^= 1; const d = decode(); asked = d.v; $('#fl-in').value = isFinite(d.v) ? +d.v.toPrecision(9) : d.v; paint();
  });
  $('#fl-in').addEventListener('change', () => { const v = parseFloat($('#fl-in').value); if (!isNaN(v)) set(v); });
  $$('#fl-fmt button').forEach(bt => bt.onclick = () => { $$('#fl-fmt button').forEach(x => x.classList.toggle('on', x === bt)); fmtId = bt.dataset.f; set(asked); });
  $$('#fl-pick button').forEach(bt => bt.onclick = () => set(bt.dataset.v === 'w' ? Math.fround(0.48) : parseFloat(bt.dataset.v)));
  const upTex = mathUpdater('float', () => {
    const d = decode(), F = d.F;
    if (d.kind !== 'normal') { tex($('#fl-tex'), `\\text{${d.kind}: exponent bits all ${d.E ? 'ones' : 'zeros'}}`); return; }
    tex($('#fl-tex'), `(-1)^{${d.s}} \\times 2^{${d.E} - ${F.bias}} \\times \\left(1 + \\frac{${d.M}}{2^{${F.m}}}\\right) = ${+d.v.toPrecision(10)}`);
  });
  PYHOOKS.float = { inject: () => ({ x: asked }) };
  return { set };
})();

float.set(Math.fround(0.48));
