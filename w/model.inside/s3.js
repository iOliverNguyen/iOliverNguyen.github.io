// Sections 3–4: the frog-namer's file, byte by byte, and its tensors by name.
const TENSOR_ABOUT = [
  [/^wte\.weight$/, 'Token embeddings: one row of numbers per token. The end mark, the 8 emoji and every character each get a row, and that row is all the model knows about the token when it starts.', 'embeddings'],
  [/^wpe\.weight$/, 'Position embeddings: one row per position in the name (0, 1, 2, …), added to the token\'s row so the model knows where a letter sits.', 'embeddings'],
  [/ln_[12f]\.weight$/, 'Layer norm scale: after each vector is rescaled to mean 0 and spread 1, these numbers stretch each of its entries back.', 'the block'],
  [/ln_[12f]\.bias$/, 'Layer norm shift: added after the rescale.', 'the block'],
  [/attn\.c_attn\.weight$/, 'Queries, keys and values for every head, fused into one matrix: one multiply turns a 64-number vector into 3 × 64 numbers, which are then cut into heads.', 'attention'],
  [/attn\.c_attn\.bias$/, 'Bias added to the queries, keys and values.', 'attention'],
  [/attn\.c_proj\.weight$/, 'Mixes what all the heads found back into one 64-number vector, which is added to the running sum (the residual stream).', 'attention'],
  [/attn\.c_proj\.bias$/, 'Bias added after mixing the heads.', 'attention'],
  [/mlp\.c_fc\.weight$/, 'The MLP\'s first layer: widens each 64-number vector to 256, before GELU bends it.', 'the block'],
  [/mlp\.c_fc\.bias$/, 'Bias of the MLP\'s first layer.', 'the block'],
  [/mlp\.c_proj\.weight$/, 'The MLP\'s second layer: squeezes 256 back to 64, added to the running sum.', 'the block'],
  [/mlp\.c_proj\.bias$/, 'Bias of the MLP\'s second layer.', 'the block'],
  [/^lm_head\.weight$/, 'The output head: turns the final 64 numbers into one score per token, which softmax makes into next-letter probabilities.', 'softmax and the loss'],
  [/^lm_head\.bias$/, 'One bias per token in the output scores: a baseline for how common each letter is.', 'softmax and the loss'],
];
const about = name => (TENSOR_ABOUT.find(([re]) => re.test(name)) || [null, '', ''])[1];

// tensor table of the active tiny model: [{name, shape, n, start, end}] with file offsets
function frogTensors() {
  const h = MI.st.parseBytes(APP.S.file.subarray(0, Math.min(APP.S.file.length, 1 << 20)), APP.S.file.length);
  return h;
}

(() => {
  const bar = $('#file-bar');
  if (!bar) return;
  let H = null, sel = 'header';

  function paint() {
    H = frogTensors();
    const f = APP.S.file, total = f.length;
    const segs = [{ id: 'len', label: '8 bytes', a: 0, b: 8 }, { id: 'header', label: 'header', a: 8, b: H.dataStart }]
      .concat(H.tensors.map(t => ({ id: t.name, label: t.name, a: H.dataStart + t.start, b: H.dataStart + t.end })));
    bar.innerHTML = segs.map(s => `<button class="seg seg-${s.id === 'len' ? 'len' : s.id === 'header' ? 'hdr' : 't'}${s.id === sel ? ' sel' : ''}" data-id="${esc(s.id)}" style="flex-grow:${(s.b - s.a) / total}" title="${esc(s.label)} · ${nfmt(s.b - s.a)} bytes" aria-label="${esc(s.label)}, ${nfmt(s.b - s.a)} bytes"></button>`).join('');
    $('#file-sum').innerHTML = `<b>${nfmt(total)}</b> bytes = <span class="k">8</span> (header length) + <span class="k">${nfmt(H.headerLen)}</span> (header) + <span class="k">${nfmt(H.dataBytes)}</span> (numbers: ${nfmt(H.dataBytes / 4)} × 4 bytes)`;
    show();
  }
  function hexRows(f, a, b, hl) {
    let h = '';
    for (let r = a - (a % 16); r < b; r += 16) {
      let hx = '', asc = '';
      for (let i = r; i < r + 16; i++) {
        if (i >= f.length) { hx += '   '; continue; }
        const on = i >= hl[0] && i < hl[1];
        const ch = f[i] >= 32 && f[i] < 127 ? String.fromCharCode(f[i]) : '·';
        hx += `<span${on ? ' class="on"' : ''}>${hex2(f[i])}</span> `;
        asc += on ? `<span class="on">${esc(ch)}</span>` : esc(ch);
      }
      h += `<div><span class="off">${r.toString(16).padStart(6, '0')}</span>  ${hx} ${asc}</div>`;
    }
    return h;
  }
  function show() {
    const f = APP.S.file;
    $$('.seg', bar).forEach(b => b.classList.toggle('sel', b.dataset.id === sel));
    let info = '', hex = '', json = '';
    const dv = new DataView(f.buffer, f.byteOffset, f.byteLength);
    if (sel === 'len') {
      info = `The first 8 bytes are one number: how long the header is. Read as a little-endian 64-bit integer, <code>${[...f.subarray(0, 8)].map(hex2).join(' ')}</code> is <b>${nfmt(H.headerLen)}</b>.`;
      hex = hexRows(f, 0, 32, [0, 8]);
    } else if (sel === 'header') {
      info = `The header is plain text: JSON listing every tensor's <b>name</b>, number type (<code>dtype</code>), <b>shape</b> and where its bytes start and end. The <code>__metadata__</code> entry holds what the program needs to know: the vocabulary, the config, the emoji.`;
      hex = hexRows(f, 8, 8 + 96, [8, H.dataStart]);
      json = prettyHeader(new TextDecoder().decode(f.subarray(8, H.dataStart)));
    } else {
      const t = H.tensors.find(x => x.name === sel), a = H.dataStart + t.start;
      const vals = Array.from({ length: Math.min(8, t.elements) }, (_, i) => dv.getFloat32(a + 4 * i, true));
      info = `<b>${esc(t.name)}</b> · ${t.dtype} · shape [${t.shape.join(', ')}] · ${nfmt(t.elements)} numbers · bytes ${nfmt(a)} to ${nfmt(H.dataStart + t.end)}<br>Every 4 bytes are one number: <span class="vals">${vals.map(v => fmt(v, 4)).join(', ')}, …</span>`;
      hex = hexRows(f, a, a + 48, [a, a + 48]);
    }
    $('#file-info').innerHTML = info;
    $('#file-hex').innerHTML = hex;
    $('#file-json').innerHTML = json;
    $('#file-json').hidden = !json;
    upPy();
  }
  function prettyHeader(text) {
    let j;
    try { j = JSON.parse(text); } catch (e) { return esc(text); }
    const lines = ['{'];
    for (const [k, v] of Object.entries(j)) {
      if (k === '__metadata__') {
        lines.push(`  <span class="jk">"__metadata__"</span>: {`);
        for (const [mk, mv] of Object.entries(v)) lines.push(`    <span class="jk">"${esc(mk)}"</span>: <span class="js">${esc(JSON.stringify(mv).slice(0, 90))}${JSON.stringify(mv).length > 90 ? '…' : ''}</span>,`);
        lines.push('  },');
      } else lines.push(`  <span class="jt" data-id="${esc(k)}"><span class="jk">"${esc(k)}"</span>: {"dtype": "${v.dtype}", "shape": [${v.shape}], "data_offsets": [${v.data_offsets}]},</span>`);
    }
    lines.push('}');
    return lines.join('\n');
  }
  bar.addEventListener('click', e => { const s = e.target.closest('.seg'); if (s) { sel = s.dataset.id; show(); } });
  $('#file-json').addEventListener('click', e => { const s = e.target.closest('.jt'); if (s) { sel = s.dataset.id; show(); } });

  // open your own file from tiny.gpt
  const pick = $('#file-pick'), msg = $('#file-msg');
  pick.addEventListener('change', async () => {
    const file = pick.files[0];
    if (!file) return;
    msg.textContent = '';
    try {
      if (file.size > 64 << 20) throw new Error('this file is ' + fmtBytes(file.size) + '; the frog-namer is about 430 KB. To look inside big models, use the X-ray further down.');
      APP.setFrom(new Uint8Array(await file.arrayBuffer()), 'yours', file.name);
      msg.textContent = 'loaded ' + file.name + ' · every demo below now uses your model';
    } catch (e) {
      msg.textContent = 'Could not open it as a tiny.gpt model: ' + e.message.replace(/^loadModel: /, '');
    }
    pick.value = '';
  });
  $('#file-default').onclick = () => { APP.loadPretrained(); msg.textContent = 'back to the pretrained model'; };

  const upPy = () => {};
  PYHOOKS.file = { inject: () => ({ FILE_B64: TG.st.toB64(APP.S.file) }) };
  APP.onChange(paint);
})();

// ---------- 4. tensors by name: treemap + heat strip ----------
(() => {
  const cv = $('#tm-cv');
  if (!cv) return;
  let rects = [], sel = 'wte.weight', hover = null, W = 0;
  const HGT = 250;
  function layout() {
    const S = APP.S, groups = [{ key: 'embeddings', items: [] }];
    for (let l = 0; l < S.cfg.L; l++) groups.push({ key: 'layer ' + l, items: [] });
    groups.push({ key: 'output', items: [] });
    for (const { name, shape } of S.layout) {
      const n = shape.reduce((a, b) => a * b, 1), m = name.match(/^h\.(\d+)\./);
      const g = m ? groups[1 + +m[1]] : /^(wte|wpe)/.test(name) ? groups[0] : groups[groups.length - 1];
      g.items.push({ name, shape, w: n, role: MI.anatomy.roleOf(name) });
    }
    groups.forEach(g => { g.w = g.items.reduce((s, it) => s + it.w, 0); });
    const out = [];
    for (const g of treemap(groups, 0, 16, W, HGT - 16)) {
      out.push({ group: true, key: g.key, x: g.x, y: g.y, w2: g.w2, h2: g.h2 });
      for (const t of treemap(g.items, g.x + 2, g.y + 14, g.w2 - 4, g.h2 - 16)) out.push(t);
    }
    return out;
  }
  function draw() {
    W = cv.parentElement.clientWidth || 600;
    const ctx = setup(cv, W, HGT);
    rects = layout();
    ctx.clearRect(0, 0, W, HGT);
    ctx.font = '11px JetBrains Mono, monospace';
    for (const r of rects) {
      if (r.group) {
        ctx.strokeStyle = FG; ctx.lineWidth = 1.5; ctx.strokeRect(r.x + 0.5, r.y + 0.5, r.w2 - 1, r.h2 - 1);
        ctx.fillStyle = MUTED;
        const lab = ctx.measureText(r.key).width + 8 <= r.w2 ? r.key : ctx.measureText(r.key[0]).width + 8 <= r.w2 ? r.key.replace(/^layer /, 'L').slice(0, Math.max(1, Math.floor((r.w2 - 8) / 7))) : '';
        if (lab) ctx.fillText(lab, r.x + 4, r.y + 11);
        continue;
      }
      const look = ROLE[r.role] || ROLE.other;
      ctx.fillStyle = look.fill; ctx.fillRect(r.x + 1, r.y + 1, r.w2 - 2, r.h2 - 2);
      if (look.hatch) { ctx.fillStyle = hatch(ctx); ctx.fillRect(r.x + 1, r.y + 1, r.w2 - 2, r.h2 - 2); }
      if (r.name === sel || r.name === hover) { ctx.strokeStyle = RED; ctx.lineWidth = r.name === sel ? 2.5 : 1.5; ctx.strokeRect(r.x + 1.5, r.y + 1.5, r.w2 - 3, r.h2 - 3); }
      const short = r.name.replace(/^h\.\d+\./, '').replace(/\.weight$/, '').replace(/\.bias$/, ' b');
      if (r.w2 > ctx.measureText(short).width + 8 && r.h2 > 16) { ctx.fillStyle = look.text; ctx.fillText(short, r.x + 5, r.y + 14); }
    }
    cv.setAttribute('aria-label', 'Treemap of the model\'s ' + APP.S.layout.length + ' tensors, area by number count. Selected: ' + sel);
  }
  const at = e => { const [x, y] = evtPos(cv, e); return rects.find(r => !r.group && x >= r.x && x < r.x + r.w2 && y >= r.y && y < r.y + r.h2); };
  cv.addEventListener('pointermove', e => { const r = at(e); const h = r ? r.name : null; if (h !== hover) { hover = h; draw(); } cv.title = r ? `${r.name} [${r.shape.join(' × ')}] · ${nfmt(r.w)} numbers` : ''; });
  cv.addEventListener('pointerleave', () => { hover = null; draw(); });
  cv.addEventListener('click', e => { const r = at(e); if (r) { sel = r.name; draw(); strip(); } });
  cv.addEventListener('keydown', e => {
    const names = APP.S.layout.map(t => t.name), i = names.indexOf(sel);
    if (e.key === 'ArrowRight' || e.key === 'ArrowDown') sel = names[(i + 1) % names.length];
    else if (e.key === 'ArrowLeft' || e.key === 'ArrowUp') sel = names[(i - 1 + names.length) % names.length];
    else return;
    e.preventDefault(); draw(); strip();
  });

  function strip() {
    const S = APP.S, t = S.layout.find(x => x.name === sel), a = S.P[sel];
    const rows = t.shape.length === 2 ? t.shape[0] : 1, cols = t.shape.length === 2 ? t.shape[1] : t.shape[0];
    let mx = 1e-9;
    for (const v of a) mx = Math.max(mx, Math.abs(v));
    const hc = $('#tm-strip'), maxW = hc.parentElement.clientWidth - (sel === 'wte.weight' ? 28 : 0) || 600;
    const cell = Math.max(1, Math.min(10, Math.floor(maxW / cols), Math.floor(360 / rows) || 1));
    const w = cols * cell, h = rows * cell;
    const ctx = setup(hc, w, h), img = ctx.createImageData(cols, rows);
    for (let i = 0; i < a.length; i++) { const c = heatRGB(a[i], mx); img.data.set([c[0], c[1], c[2], 255], i * 4); }
    const off = document.createElement('canvas'); off.width = cols; off.height = rows; off.getContext('2d').putImageData(img, 0, 0);
    ctx.imageSmoothingEnabled = false; ctx.drawImage(off, 0, 0, w, h);
    hc.style.width = w + 'px';
    $('#tm-rowlab').innerHTML = sel === 'wte.weight' ? S.vocab.itos.map(s => `<div style="height:${cell}px;line-height:${cell}px">${s === ' ' ? '␣' : esc(s)}</div>`).join('') : '';
    $('#tm-rowlab').style.fontSize = Math.min(11, cell) + 'px';
    $('#tm-info').innerHTML = `<b>${esc(sel)}</b> · shape [${t.shape.join(' × ')}] · ${nfmt(a.length)} numbers · largest |value| ${fmt(mx, 3)}<br>${about(sel)}`;
    hc.setAttribute('aria-label', `${sel}: ${rows} rows by ${cols} columns, red positive, teal negative`);
    upMat();
  }
  const upMat = matUpdater('tensor', () => {
    const S = APP.S, t = S.layout.find(x => x.name === sel), a = S.P[sel];
    const rows = t.shape.length === 2 ? t.shape[0] : 1, cols = t.shape.length === 2 ? t.shape[1] : t.shape[0];
    const R = Math.min(rows, 8), C = Math.min(cols, 10);
    const m = Array.from({ length: R }, (_, i) => Array.from({ length: C }, (_, j) => a[i * cols + j]));
    const rl = sel === 'wte.weight' ? S.vocab.itos.slice(0, R).map(s => s === ' ' ? '␣' : esc(s)) : Array.from({ length: R }, (_, i) => i);
    return mt(esc(sel), m, { rows: rl, cols: Array.from({ length: C }, (_, j) => j), d: 3, of: rows, note: cols > C ? `first ${C} of ${cols} columns shown` : '' });
  });
  APP.onChange(() => { draw(); strip(); });
  window.addEventListener('resize', () => { if (APP.S.P) { draw(); strip(); } });
  $('#tm-legend').innerHTML = roleLegend(['embed', 'pos', 'attn', 'mlp', 'norm', 'head']);
})();
