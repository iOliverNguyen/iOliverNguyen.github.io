// Sections 8–10: the X-ray (any .safetensors / .gguf, header only, local), the size-and-speed calculator,
// and the comparison table. Bundled headers come from headers.js (fetched from the real files).
const XR = (() => {
  const models = {}; // id -> {id, label, parsed, an, kind: 'bundled'|'frog'|'file', note, headerB64?}

  function bundled(id) {
    if (models[id]) return models[id];
    const m = MI.BUNDLED.find(x => x.id === id);
    if (!m) return null;
    const parsed = {
      format: m.format, fileSize: m.fileSize, metadata: m.metadata, shards: m.shards, warnings: [],
      tensors: m.tensors.map(([name, dtype, shape, bytes, sh]) => ({ name, dtype, shape, bytes, elements: shape.reduce((a, b) => a * b, 1), shard: m.shards ? m.shards[sh] : null })),
    };
    return (models[id] = { id, label: m.label, parsed, an: MI.anatomy.analyze(parsed), kind: 'bundled', note: `header fetched from <a href="${esc(m.source)}" target="_blank" rel="noopener">${esc(m.source.replace('https://', ''))}</a> on ${m.fetched}` });
  }
  function frog() {
    const f = APP.S.file, parsed = MI.st.parseBytes(f, f.length);
    const n = Number(new DataView(f.buffer, f.byteOffset).getBigUint64(0, true));
    return (models.frog = { id: 'frog', label: APP.S.kind === 'yours' ? 'your frog-namer' : 'the frog-namer', parsed, an: MI.anatomy.analyze(parsed), kind: 'frog', note: 'the tiny model from the start of this page', headerB64: TG.st.toB64(f.subarray(0, 8 + n)) });
  }
  const get = id => (id === 'frog' ? frog() : models[id] || bundled(id));

  // ---------- reading dropped files ----------
  async function sniff(file) {
    const b = new Uint8Array(await file.slice(0, 8).arrayBuffer());
    const s = String.fromCharCode(...b.subarray(0, 4));
    if (s === 'GGUF') return 'gguf';
    if (b[0] === 0x50 && b[1] === 0x4b) return 'zip';
    if (b[0] === 0x80 && b[1] >= 2 && b[1] <= 5) return 'pickle';
    if (/\.safetensors$/i.test(file.name)) return 'safetensors';
    if (b.length === 8 && b[0] !== 0x7b) return 'safetensors'; // starts with a length, not "{"
    return 'unknown';
  }
  async function open(files) {
    files = [...files];
    const index = files.find(f => /\.index\.json$/i.test(f.name));
    const config = files.find(f => /(^|\/)config\.json$/i.test(f.name));
    const rest = files.filter(f => f !== index && f !== config && !/\.json$/i.test(f.name));
    if (!rest.length) throw new Error(index ? 'that is the index of a sharded model: drop it together with the .safetensors shards' : 'no model file in what you dropped');
    let cfg = null;
    if (config) { try { cfg = JSON.parse(await config.text()); } catch (e) { cfg = null; } }
    const kinds = await Promise.all(rest.map(sniff));
    if (kinds.includes('pickle') || kinds.includes('zip')) throw new Error('this looks like a PyTorch pickle (.bin / .pt / .ckpt). Loading a pickle can run code hidden inside it, which is why .safetensors exists, so this page does not open them');
    if (kinds.includes('unknown')) throw new Error(`"${rest[kinds.indexOf('unknown')].name}" is neither a .safetensors nor a .gguf file`);
    let parsed, label;
    if (kinds[0] === 'gguf') {
      if (rest.length > 1) throw new Error('drop one .gguf file at a time');
      parsed = await MI.gguf.readHeader(rest[0]);
      label = parsed.metadata['general.name'] || rest[0].name;
    } else {
      const parts = [];
      for (const f of rest.sort((a, b) => a.name.localeCompare(b.name))) {
        const p = await MI.st.readHeader(f); p.file = f.name; parts.push(p);
      }
      parsed = parts.length > 1 || index ? MI.st.mergeShards(parts, index ? MI.st.parseIndex(await index.text()) : null) : parts[0];
      label = rest.length > 1 ? rest[0].name.replace(/-0+1-of-\d+/, '') + ` (${rest.length} shards)` : rest[0].name;
    }
    const m = { id: 'file', label, parsed, an: MI.anatomy.analyze(parsed, cfg), kind: 'file', note: 'your file, read on your machine (header only)' };
    if (parsed.format === 'safetensors' && rest.length === 1) {
      const f = rest[0], n = parsed.headerLen;
      if (n < 4 << 20) m.headerB64 = TG.st.toB64(new Uint8Array(await f.slice(0, 8 + n).arrayBuffer()));
    }
    models.file = m;
    return m;
  }
  return { get, open, models };
})();

(() => {
  const root = $('#xray');
  if (!root) return;
  let A = 'gpt2', B = 'frog', trueScale = true, sel = null, rectsA = [], rectsB = [];
  const chips = $('#xr-chips'), drop = $('#xr-drop'), pick = $('#xr-pick'), msg = $('#xr-msg');

  const options = () => [['frog', 'frog-namer']].concat(MI.BUNDLED.map(m => [m.id, m.label])).concat(XR.models.file ? [['file', 'your file']] : []);
  function paintChips() {
    chips.innerHTML = options().map(([id, l]) => `<button class="chip${id === A ? ' on' : ''}" data-id="${id}">${esc(l)}</button>`).join('');
    $('#xr-vs').innerHTML = `<option value="">nothing</option>` + options().map(([id, l]) => `<option value="${id}"${id === B ? ' selected' : ''}>${esc(l)}</option>`).join('');
  }
  chips.addEventListener('click', e => { const b = e.target.closest('button'); if (b) { msg.className = 'xr-msg'; msg.textContent = ''; A = b.dataset.id; if (A === B) B = A === 'frog' ? 'gpt2' : 'frog'; sel = null; render(); } });
  $('#xr-vs').addEventListener('change', e => { B = e.target.value || null; render(); });
  $('#xr-scale').addEventListener('click', () => { trueScale = !trueScale; render(); });

  // drag and drop + picker
  ['dragenter', 'dragover'].forEach(t => drop.addEventListener(t, e => { e.preventDefault(); drop.classList.add('over'); }));
  ['dragleave', 'drop'].forEach(t => drop.addEventListener(t, e => { e.preventDefault(); drop.classList.remove('over'); }));
  drop.addEventListener('drop', e => load(e.dataTransfer.files));
  pick.addEventListener('change', () => { load(pick.files); pick.value = ''; });
  async function load(files) {
    if (!files || !files.length) return;
    msg.className = 'xr-msg'; msg.textContent = 'reading the header…';
    const t0 = performance.now();
    try {
      const m = await XR.open(files);
      A = 'file'; B = B === 'file' ? 'frog' : B; sel = null;
      msg.textContent = `read ${fmtBytes(m.parsed.headerLen || 0)} of header from a ${fmtBytes(m.parsed.fileSize)} file in ${((performance.now() - t0) / 1000).toFixed(2)} s · nothing was uploaded`;
      render();
    } catch (e) {
      msg.className = 'xr-msg err';
      msg.textContent = 'Could not read it: ' + (e.message || e);
    }
  }

  // ---------- the treemap ----------
  function groupsOf(an) {
    const g = [{ key: 'embeddings', items: an.outside.before }];
    for (const l of an.layerGroups) g.push({ key: 'layer ' + l.index, items: l.tensors });
    g.push({ key: 'output', items: an.outside.after });
    return g.map(x => ({ key: x.key, items: x.items.map(t => ({ t, w: Math.max(t.elements, 1) })), w: x.items.reduce((s, t) => s + Math.max(t.elements, 1), 0) })).filter(x => x.w > 0);
  }
  function drawMap(cv, m, W, H, rectsOut) {
    const ctx = setup(cv, W, H);
    ctx.clearRect(0, 0, W, H);
    const out = [];
    const small = W < 90 || H < 60;
    for (const g of treemap(groupsOf(m.an), 0, 0, W, H)) {
      const pad = small || g.w2 < 30 || g.h2 < 30 ? 0 : 1, lab = !small && g.w2 > 60 && g.h2 > 34;
      for (const r of treemap(g.items, g.x + pad, g.y + pad + (lab ? 12 : 0), g.w2 - 2 * pad, g.h2 - 2 * pad - (lab ? 12 : 0))) {
        const look = ROLE[r.t.role] || ROLE.other;
        ctx.fillStyle = look.fill; ctx.fillRect(r.x, r.y, Math.max(r.w2 - 0.6, 0.6), Math.max(r.h2 - 0.6, 0.6));
        if (look.hatch) { ctx.fillStyle = hatch(ctx); ctx.fillRect(r.x, r.y, r.w2, r.h2); }
        if (sel && r.t.name === sel) { ctx.strokeStyle = RED; ctx.lineWidth = 2; ctx.strokeRect(r.x + 1, r.y + 1, r.w2 - 2, r.h2 - 2); }
        out.push(r);
      }
      ctx.strokeStyle = FG; ctx.lineWidth = small ? 0.6 : 1.2; ctx.strokeRect(g.x + 0.5, g.y + 0.5, g.w2 - 1, g.h2 - 1);
      if (lab) { ctx.fillStyle = MUTED; ctx.font = '10.5px JetBrains Mono, monospace'; ctx.fillText(g.key, g.x + 4, g.y + 10); }
    }
    rectsOut.length = 0; rectsOut.push(...out);
    cv.setAttribute('aria-label', `${m.label}: treemap of ${m.an.tensors.length} tensors, area by number count`);
  }
  function hoverOn(cv, rects) {
    const tip = $('#xr-tip');
    cv.onpointermove = e => {
      const [x, y] = evtPos(cv, e), r = rects.find(q => x >= q.x && x < q.x + q.w2 && y >= q.y && y < q.y + q.h2);
      if (!r) { tip.hidden = true; return; }
      const t = r.t, box = root.getBoundingClientRect();
      tip.hidden = false;
      tip.innerHTML = `<b>${esc(t.name)}</b><br>${esc(t.dtype)} · [${t.shape.join(' × ')}] · ${fmtCount(t.elements)} numbers · ${fmtBytes(t.bytes)}${t.buffer ? '<br><i>a buffer, not a learned weight</i>' : ''}${t.shard ? '<br>in ' + esc(t.shard) : ''}`;
      tip.style.left = clamp(e.clientX - box.left + 12, 0, box.width - 240) + 'px';
      tip.style.top = (e.clientY - box.top + 14) + 'px';
    };
    cv.onpointerleave = () => { tip.hidden = true; };
    cv.onclick = e => { const [x, y] = evtPos(cv, e), r = rects.find(q => x >= q.x && x < q.x + q.w2 && y >= q.y && y < q.y + q.h2); if (r) { sel = r.t.name; render(); } };
  }

  function summary(m) {
    const a = m.an, bits = [];
    bits.push(`<b>${esc(m.label)}</b>`);
    if (a.family !== 'unknown') bits.push(esc(a.family));
    if (a.layers) bits.push(`${a.layers} layers`);
    if (a.width) bits.push(`width ${nfmt(a.width)}`);
    if (a.heads) bits.push(`${a.heads} heads${a.kvHeads && a.kvHeads !== a.heads ? ` (${a.kvHeads} for keys/values)` : ''}`);
    if (a.vocab) bits.push(`vocab ${nfmt(a.vocab)}`);
    if (a.ctx) bits.push(`context ${nfmt(a.ctx)}`);
    bits.push(`<b class="red">${fmtCount(a.params)} params</b>`);
    if (a.experts) bits.push(`${a.experts.count || '?'} experts${a.experts.used ? `, ${a.experts.used} used per token (${fmtCount(a.activeParams)} active)` : ''}`);
    bits.push(`${fmtBytes(a.fileSize)} ${Object.keys(a.dtypes).length === 1 ? 'all ' + Object.keys(a.dtypes)[0] : 'in ' + Object.entries(a.dtypes).sort((x, y) => y[1] - x[1]).map(([k]) => k).join(' / ')}`);
    bits.push(a.tied ? 'output head tied to the embeddings' : 'separate output head');
    return bits.join(' · ');
  }
  function layerStrip(m) {
    const L = m.an.layerGroups;
    if (!L.length) return '';
    const mx = Math.max(...L.map(l => l.params));
    const roles = ['attn', 'mlp', 'router', 'norm'];
    return `<div class="lstrip" role="img" aria-label="${L.length} layers, all with the same parts">${L.map(l => `<div class="lbar" title="layer ${l.index}: ${l.tensors.length} tensors, ${fmtCount(l.params)} numbers">${roles.filter(r => l.roles[r]).map(r => `<i style="height:${(l.roles[r] / mx * 100).toFixed(2)}%;background:${ROLE[r].fill}"></i>`).join('')}</div>`).join('')}</div>
      <div class="small">${L.length} layers, each with the same ${L[0].tensors.length} tensors: ${[...new Set(L[0].tensors.map(t => t.name.replace(/^.*?\.\d+\./, '')))].slice(0, 12).map(n => `<code>${esc(n)}</code>`).join(' ')}${L[0].tensors.length > 12 ? ' …' : ''}</div>`;
  }
  function metaTable(m) {
    const md = m.parsed.metadata || {}, rows = [];
    for (const [k, v] of Object.entries(md)) {
      let s;
      if (v && v.array) s = `${nfmt(v.count)} items: ${v.head.slice(0, 6).map(x => JSON.stringify(x)).join(', ')}, …`;
      else s = typeof v === 'string' ? v : JSON.stringify(v);
      if (s.length > 160) s = s.slice(0, 150) + '…';
      rows.push(`<tr><td>${esc(k)}</td><td>${esc(s)}</td></tr>`);
    }
    return rows.length ? `<details class="panel"><summary>metadata · ${rows.length} entries</summary><div class="tablewrap"><table class="meta">${rows.join('')}</table></div></details>` : '';
  }
  // rows that line up: layer numbers replaced by N, so h.0.attn.c_attn.weight and h.11.attn.c_attn.weight are one row
  function alignTable(a, b) {
    const norm = n => n.replace(/(^|\.)(h|layers|blk|layer|block|blocks)\.\d+\./, '$1$2.N.');
    const tally = m => { const t = new Map(); for (const x of m.an.tensors) { const k = norm(x.name); if (!t.has(k)) t.set(k, { shape: x.shape, n: 0, role: x.role }); t.get(k).n++; } return t; };
    const ta = tally(a), tb = tally(b);
    const RANK = { embed: 0, pos: 1, norm: 3, attn: 4, router: 5, mlp: 6, buffer: 7, other: 8, head: 9 };
    const rank = k => { const v = ta.get(k) || tb.get(k); return (/\.N\./.test(k) ? 2 : /^(ln_f|norm|model\.norm|output_norm)/.test(k) ? 8.5 : 0) * 10 + (RANK[v.role] ?? 8); };
    const keys = [...new Set([...ta.keys(), ...tb.keys()])].sort((x, y) => rank(x) - rank(y) || x.localeCompare(y));
    const shared = keys.filter(k => ta.has(k) && tb.has(k)).length;
    const cell = v => (v ? `[${v.shape.join(' × ')}]${v.n > 1 ? ` <span class="small">× ${v.n}</span>` : ''}` : '<span class="small">·</span>');
    const rows = keys.slice(0, 60).map(k => `<tr class="${ta.has(k) && tb.has(k) ? 'match' : ''}"><td><code>${esc(k)}</code></td><td>${cell(ta.get(k))}</td><td>${cell(tb.get(k))}</td></tr>`).join('');
    const fam = shared * 2 >= keys.length;
    const lead = fam ? `<b>${shared} of ${keys.length}</b> tensor names match (layer numbers replaced by N): the same program, at a different size.`
      : `<b>${shared} of ${keys.length}</b> tensor names match: ${esc(a.label)} and ${esc(b.label)} are built by different programs, so their tensors have different names and splits.`;
    return `<p class="note">${lead}</p><details class="panel"${fam ? ' open' : ''}><summary>tensor names side by side</summary><div class="tablewrap"><table class="align"><tr><th>tensor</th><th>${esc(a.label)}</th><th>${esc(b.label)}</th></tr>${rows}</table></div>${keys.length > 60 ? `<p class="small">first 60 of ${keys.length} names shown</p>` : ''}</details>`;
  }
  // a sentence computed from the two models, shown only when true
  function scaleLine(a, b) {
    const [s, l] = a.an.params <= b.an.params ? [a, b] : [b, a];
    // prefer a tensor everyone has heard of (embeddings, positions, head) over one deep inside a layer
    const cands = l.an.tensors.filter(t => !t.buffer && t.elements >= s.an.params).sort((x, y) => (x.layer != null) - (y.layer != null) || x.elements - y.elements);
    const bigger = cands[0];
    const ratio = l.an.params / s.an.params;
    let line = `${esc(l.label)} has <b>${ratio >= 10 ? nfmt(ratio) : ratio.toFixed(1)}×</b> as many numbers as ${esc(s.label)}.`;
    if (bigger && ratio > 2) line += ` All of ${esc(s.label)} (${fmtCount(s.an.params)} numbers) is smaller than ${esc(l.label)}'s <code>${esc(bigger.name)}</code> alone (${fmtCount(bigger.elements)}).`;
    return line;
  }

  function render() {
    paintChips();
    const a = XR.get(A), b = B ? XR.get(B) : null;
    if (!a) return;
    $('#xr-sum').innerHTML = summary(a) + `<div class="small">${a.note}</div>`;
    const warn = a.an.warnings.concat(a.an.other.length ? [`${a.an.other.length} tensors with names this page doesn't recognise: ${a.an.other.slice(0, 4).join(', ')}${a.an.other.length > 4 ? '…' : ''}`] : []);
    $('#xr-warn').innerHTML = warn.map(w => `<div>⚠ ${esc(w)}</div>`).join('');
    const box = $('#xr-maps'), W = box.clientWidth || 600, H = Math.round(clamp(W * 0.48, 220, 380));
    const roles = [...new Set(a.an.tensors.map(t => t.role).concat(b ? b.an.tensors.map(t => t.role) : []))];
    $('#xr-legend').innerHTML = roleLegend(['embed', 'pos', 'attn', 'mlp', 'router', 'norm', 'head', 'buffer', 'other'].filter(r => roles.includes(r)));
    if (!b) {
      $('#xr-a-lab').textContent = a.label; $('#xr-b-wrap').hidden = true;
      drawMap($('#xr-a'), a, W, H, rectsA);
    } else {
      $('#xr-b-wrap').hidden = false;
      const [big, small, cvBig, cvSmall, rBig, rSmall] = a.an.params >= b.an.params ? [a, b, $('#xr-a'), $('#xr-b'), rectsA, rectsB] : [b, a, $('#xr-b'), $('#xr-a'), rectsB, rectsA];
      const k = trueScale ? Math.sqrt(small.an.params / big.an.params) : 1;
      // true scale: the bigger model fills the box and the smaller one is drawn at its real relative area
      drawMap(cvBig, big, W, H, rBig);
      drawMap(cvSmall, small, Math.max(2, W * k), Math.max(2, H * k), rSmall);
      $('#xr-a-lab').textContent = a.label; $('#xr-b-lab').textContent = b.label;
      $('#xr-scale').textContent = trueScale ? '⤢ draw both the same size' : '⤡ back to true scale';
      $('#xr-line').innerHTML = scaleLine(a, b) + (trueScale && k < 0.05 ? ` At true scale, ${esc(small.label)} is the speck under its name.` : '');
      $('#xr-align').innerHTML = alignTable(a, b);
    }
    $('#xr-strip').innerHTML = layerStrip(a);
    $('#xr-meta').innerHTML = metaTable(a);
    hoverOn($('#xr-a'), rectsA); hoverOn($('#xr-b'), rectsB);
    $('#xr-b-wrap').style.display = b ? '' : 'none';
    $('#xr-align-wrap').hidden = !b;
    $('#xr-line').hidden = !b;
    upMat(); upTex();
    if (A !== 'file' && (B || '') !== 'file') history.replaceState(null, '', `#xray=${A}${B ? '&vs=' + B : ''}`);
    CALC.refresh();
    CH.notify('xray', { A, model: a, sel: sel ? a.an.tensors.find(t => t.name === sel) : null });
  }
  const upMat = matUpdater('xray', () => {
    const a = XR.get(A), ts = a.an.tensors.slice(0, 200);
    return `<div class="tablewrap"><table class="ttab"><tr><th>tensor</th><th>dtype</th><th>shape</th><th>numbers</th><th>bytes</th></tr>${ts.map(t => `<tr${t.name === sel ? ' class="sel"' : ''}><td><code>${esc(t.name)}</code></td><td>${esc(t.dtype)}</td><td>[${t.shape.join(', ')}]</td><td>${nfmt(t.elements)}</td><td>${t.bytes == null ? '?' : nfmt(t.bytes)}</td></tr>`).join('')}</table></div>${a.an.tensors.length > 200 ? `<p class="small">first 200 of ${nfmt(a.an.tensors.length)} tensors</p>` : ''}`;
  });
  const upTex = mathUpdater('xray', () => {
    const a = XR.get(A).an, d = a.width, V = a.vocab, T = a.ctx, L = a.layers;
    if (a.family === 'GPT-2 style' && d && V && T && L) {
      const perLayer = 12 * d * d + 13 * d, head = a.tied ? 0 : d * V + V, total = V * d + T * d + L * perLayer + 2 * d + head;
      tex($('#xr-tex'), `\\underbrace{${nfmt(V)} \\cdot ${d}}_{\\text{wte}} + \\underbrace{${nfmt(T)} \\cdot ${d}}_{\\text{wpe}} + ${L} \\cdot \\underbrace{(12 \\cdot ${d}^2 + 13 \\cdot ${d})}_{\\text{one layer}} + \\underbrace{2 \\cdot ${d}}_{\\text{ln\\_f}}${head ? ` + \\underbrace{${d} \\cdot ${V} + ${V}}_{\\text{lm\\_head}}` : ''} = ${nfmt(total)}${total === a.params ? '\\ \\checkmark' : `\\ (\\text{file: } ${nfmt(a.params)})`}`);
    } else tex($('#xr-tex'), `\\text{params} = \\sum_{\\text{tensors}} \\prod \\text{shape} = ${nfmt(a.params)} \\qquad \\text{bytes} = \\sum \\text{params} \\times \\text{bytes per number} = ${nfmt(a.bytes)}`);
  });
  PYHOOKS.xray = { inject: () => ({ HEADER_B64: XR.get(A).headerB64 || null, LABEL: XR.get(A).label }) };

  // first paint: from the URL if it names known models
  const hp = new URLSearchParams(location.hash.slice(1));
  const known = id => id === 'frog' || MI.BUNDLED.some(m => m.id === id);
  if (known(hp.get('xray'))) A = hp.get('xray');
  if (hp.has('vs')) B = known(hp.get('vs')) && hp.get('vs') !== A ? hp.get('vs') : null;
  APP.onChange(() => { delete XR.models.frog; render(); });
  window.addEventListener('resize', () => { if (APP.S.P) render(); });
  window.XRAY = { current: () => XR.get(A), other: () => (B ? XR.get(B) : null) };
})();

// ---------- 9. will it run on my machine? ----------
const CALC = (() => {
  // Peak memory bandwidth from spec sheets (real decoding gets maybe 50–80% of it).
  // Apple: newsroom announcements (M1 2020-11-10: 68.25 GB/s LPDDR4X-4266 × 128-bit; M1 Pro/Max 2021-10-18: 200/400 GB/s;
  //        M4 Max 2024-10-30: 546 GB/s). NVIDIA: product spec pages (RTX 3060 12 GB: 360 GB/s; RTX 4090: 1008 GB/s;
  //        H100 SXM5: 3.35 TB/s). Desktop DDR5-5600 dual channel: 2 channels × 8 bytes × 5600 MT/s = 89.6 GB/s (computed).
  const HW = [
    { id: 'm1', label: 'MacBook Air M1 · 8 GB', mem: 8, bw: 68 },
    { id: 'ddr5', label: 'desktop PC, DDR5-5600 · 32 GB', mem: 32, bw: 90 },
    { id: 'm1pro', label: 'MacBook Pro M1 Pro · 16 GB', mem: 16, bw: 200 },
    { id: 'm1max', label: 'Mac with M1 Max · 64 GB', mem: 64, bw: 400 },
    { id: 'm4max', label: 'Mac with M4 Max · 128 GB', mem: 128, bw: 546 },
    { id: 'rtx3060', label: 'NVIDIA RTX 3060 · 12 GB', mem: 12, bw: 360 },
    { id: 'rtx4090', label: 'NVIDIA RTX 4090 · 24 GB', mem: 24, bw: 1008 },
    { id: 'h100', label: 'NVIDIA H100 SXM · 80 GB', mem: 80, bw: 3350 },
  ];
  const FMT = [
    { id: 'file', label: 'as stored in the file' },
    { id: 'f16', label: 'f16 / bf16 (16 bits)', bpw: 16 },
    { id: 'q8', label: '8-bit (Q8_0, 8.5 bits)', bpw: 8.5 },
    { id: 'q4', label: '4-bit (Q4_0, 4.5 bits)', bpw: 4.5 },
  ];
  const root = $('#calc');
  if (!root) return { refresh() {} };
  let mem = 16, bw = 200, picked = null, last = [];
  $('#calc-hw').innerHTML = HW.map(h => `<option value="${h.id}"${h.id === 'm1pro' ? ' selected' : ''}>${h.label} · ${h.bw} GB/s</option>`).join('') + '<option value="custom">my own numbers…</option>';
  $('#calc-fmt').innerHTML = FMT.map(f => `<option value="${f.id}">${f.label}</option>`).join('');
  $('#calc-hw').addEventListener('change', e => { const h = HW.find(x => x.id === e.target.value); if (h) { mem = h.mem; bw = h.bw; $('#calc-mem').value = mem; $('#calc-bw').value = bw; } paint(); });
  $('#calc-mem').addEventListener('input', e => { mem = +e.target.value || 0; $('#calc-hw').value = 'custom'; paint(); });
  $('#calc-bw').addEventListener('input', e => { bw = +e.target.value || 0; $('#calc-hw').value = 'custom'; paint(); });
  $('#calc-fmt').addEventListener('change', paint);
  $('#calc-mem').value = mem; $('#calc-bw').value = bw;
  $('#calc-out').addEventListener('click', e => { const b = e.target.closest('.rowpick'); if (b) { picked = picked === b.dataset.id ? null : b.dataset.id; paint(); } });

  function rows() {
    const list = [['frog', XR.get('frog')]].concat(MI.BUNDLED.filter(m => m.id !== 'llama-3.1-8b-q4').map(m => [m.id, XR.get(m.id)]));
    const cur = window.XRAY && window.XRAY.current();
    if (cur && !list.some(([id]) => id === cur.id)) list.push([cur.id, cur]);
    return list;
  }
  function paint() {
    const f = FMT.find(x => x.id === $('#calc-fmt').value) || FMT[0];
    const cur = window.XRAY && window.XRAY.current();
    last = [];
    let h = `<tr><th>model</th><th>weights</th><th>fits in ${mem} GB?</th><th>tokens/s, at most</th></tr>`;
    for (const [id, m] of rows()) {
      const a = m.an, bytes = f.bpw ? a.params * f.bpw / 8 : a.bytes;
      const active = a.activeParams || a.params, perTok = bytes * active / a.params;
      const fits = bytes < mem * 1e9 * 0.75 ? 'yes' : bytes < mem * 1e9 ? 'barely' : 'no';
      const tps = bw * 1e9 / perTok;
      last.push({ id, label: m.label, params: a.params, fits, tps });
      h += `<tr class="${cur && id === cur.id ? 'sel' : ''}${id === picked ? ' picked' : ''}"><td><button class="rowpick" data-id="${id}" aria-pressed="${id === picked}">${esc(m.label)}</button>${a.activeParams ? ' <span class="small">(' + fmtCount(a.activeParams) + ' active)</span>' : ''}</td><td>${fmtBytes(bytes)}</td><td class="${fits === 'no' ? 'no' : ''}">${fits}</td><td>${fits === 'no' ? '<span class="small">doesn\'t fit</span>' : tps > 1e5 ? nfmt(Math.round(tps / 1000)) + 'K' : nfmt(Math.round(tps))}</td></tr>`;
    }
    $('#calc-out').innerHTML = `<div class="tablewrap"><table class="calc">${h}</table></div>`;
    upTex();
    CH.notify('calc', { picked, rows: last, mem, bw });
  }
  const upTex = mathUpdater('calc', () => {
    const m = (window.XRAY && window.XRAY.current()) || XR.get('gpt2'), a = m.an;
    const f = FMT.find(x => x.id === $('#calc-fmt').value) || FMT[0], bpw = f.bpw || a.bytes * 8 / a.params;
    const perTok = (a.activeParams || a.params) * bpw / 8;
    tex($('#calc-tex'), `\\text{size} = \\underbrace{${fmtCount(a.params).replace(/([KMBT])/, '\\text{$1}')}}_{\\text{params}} \\times \\frac{${+bpw.toFixed(2)}}{8} = ${fmtBytes(a.params * bpw / 8).replace(' ', '\\text{ ') + '}'} \\qquad \\frac{\\text{tokens}}{\\text{s}} \\le \\frac{${bw}\\text{ GB/s}}{${fmtBytes(perTok).replace(' ', '\\text{ ') + '}'}\\text{ per token}} = ${nfmt(Math.round(bw * 1e9 / perTok))}`);
  });
  return { refresh: paint };
})();

// ---------- 10. the comparison table ----------
function bigTable() {
  const host = $('#big-table');
  if (!host) return;
  const cols = [XR.get('frog'), XR.get('gpt2'), XR.get('llama-3.1-8b'), XR.get('qwen3-30b-a3b-q4')];
  const q4 = XR.get('llama-3.1-8b-q4');
  const row = (k, f) => `<tr><td>${k}</td>${cols.map(m => `<td>${f(m.an, m)}</td>`).join('')}</tr>`;
  host.innerHTML = `<div class="tablewrap"><table class="cmp"><tr><th></th>${cols.map(m => `<th>${esc(m.label.replace(/ · Q4_K_M/, '').replace(' (mixture of experts)', ''))}</th>`).join('')}</tr>
    ${row('layers', a => a.layers)}
    ${row('width', a => nfmt(a.width))}
    ${row('vocabulary', a => nfmt(a.vocab) + '<br><span class="small">' + (a.vocab < 100 ? 'characters' : 'subword tokens') + '</span>')}
    ${row('tensors in the file', a => nfmt(a.tensors.length))}
    ${row('parameters', a => '<b>' + fmtCount(a.params) + '</b>' + (a.activeParams ? `<br><span class="small">${fmtCount(a.activeParams)} used per token</span>` : ''))}
    ${row('at 16 bits', a => fmtBytes(a.params * 2))}
    ${row('at ~4.9 bits (Q4_K_M)', a => fmtBytes(a.params * (q4.an.bytes * 8 / q4.an.params) / 8))}
    ${row('output head', a => (a.tied ? 'shares the embeddings' : 'its own tensor'))}
    ${row('tokenizer lives', (_a, m) => (m.parsed.format === 'gguf' ? 'inside the file' : m.id === 'frog' ? 'in <code>__metadata__</code>' : 'next door, in <code>tokenizer.json</code>'))}
  </table></div><p class="small">Q4_K_M's bits per weight measured from the real Llama 3.1 8B file: ${(q4.an.bytes * 8 / q4.an.params).toFixed(2)}. It mixes 4- and 6-bit blocks and keeps a few small tensors in f32.</p>`;
}
