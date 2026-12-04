// share.js: the share card of DESIGN §7.1. A generated name becomes a link whose hash carries only
// [name, emoji, step, wallMs, gpuMs] (base64url JSON), never the reader's list or any other text.
// decode() treats the hash as hostile: anything malformed gives null, numbers are clamped, an emoji that isn't
// one of the 8 prompt emoji is dropped. Cards are built with createElement + textContent only.
// Pure apart from card(doc, ...), which takes the document as an argument (Node tests pass a fake one).
(function (TG) {
  'use strict';

  const PREFIX = 'share=';
  const MAX_HASH = 2048, MAX_NAME = 48, MAX_STEP = 1000000, MAX_MS = 24 * 3600 * 1000;
  const FALLBACK_EMOJI = ['🐕', '🐦', '🐟', '🐸', '🐍', '🌳', '🌸', '🌾'];
  const emojiList = () => (TG.DATA && TG.DATA.types ? TG.DATA.types.map((t) => t.emoji) : FALLBACK_EMOJI);
  // control characters and bidi overrides: never in a shared name
  const BAD = /[\p{Cc}‪-‮⁦-⁩]/u;

  function cleanName(s) {
    if (typeof s !== 'string') return null;
    const n = s.normalize('NFC');
    if (!n.trim() || BAD.test(n) || [...n].length > MAX_NAME) return null;
    return n;
  }
  const clampInt = (v, hi) => (typeof v === 'number' && isFinite(v) ? Math.min(hi, Math.max(0, Math.round(v))) : null);

  function toB64url(s) {
    const bytes = new TextEncoder().encode(s);
    let bin = '';
    for (const b of bytes) bin += String.fromCharCode(b);
    return btoa(bin).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '');
  }
  function fromB64url(s) {
    if (!/^[A-Za-z0-9_-]+$/.test(s)) return null;
    let b = s.replace(/-/g, '+').replace(/_/g, '/');
    while (b.length % 4) b += '=';
    const bin = atob(b), bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    return new TextDecoder('utf-8', { fatal: true }).decode(bytes);
  }

  // {name, emoji, step, wallMs, gpuMs} -> '#share=…', or null if decode() would refuse the name
  function encode(c) {
    const name = cleanName(c && c.name);
    if (!name) return null;
    const emoji = emojiList().includes(c.emoji) ? c.emoji : '';
    return '#' + PREFIX + toB64url(JSON.stringify([name, emoji, clampInt(c.step, MAX_STEP) || 0, clampInt(c.wallMs, MAX_MS), clampInt(c.gpuMs, MAX_MS)]));
  }

  // '#share=…' (the # optional) -> {name, emoji, step, wallMs, gpuMs} or null. Never throws.
  function decode(hash) {
    try {
      if (typeof hash !== 'string' || hash.length > MAX_HASH) return null;
      const h = hash.charAt(0) === '#' ? hash.slice(1) : hash;
      if (!h.startsWith(PREFIX)) return null;
      const json = fromB64url(h.slice(PREFIX.length));
      if (json == null) return null;
      const a = JSON.parse(json);
      if (!Array.isArray(a) || a.length !== 5) return null;
      const name = cleanName(a[0]);
      if (!name) return null;
      const step = clampInt(a[2], MAX_STEP), wallMs = clampInt(a[3], MAX_MS);
      let gpuMs = clampInt(a[4], MAX_MS);
      if (gpuMs != null && wallMs != null && gpuMs > wallMs) gpuMs = wallMs; // GPU work happens within the wall time
      return {
        name,
        emoji: typeof a[1] === 'string' && emojiList().includes(a[1]) ? a[1] : '',
        step: step == null ? 0 : step,
        wallMs,
        gpuMs,
      };
    } catch (e) {
      return null;
    }
  }

  // 106662 -> '107K'
  const paramLabel = (n) => (n >= 1000 ? Math.round(n / 1000) + 'K' : String(n));
  let mainParams;
  // a decoded card's model size: a name with one of the 8 emoji was made by the 8-type model (its size is fixed by
  // data.js and TG.MAIN); a name without one came from a playground model, whose size the link doesn't carry
  function sharedParams(c) {
    if (!c || !c.emoji || !emojiList().includes(c.emoji)) return null;
    if (mainParams === undefined) {
      mainParams = null;
      if (TG.DATA && TG.buildVocab && TG.layout) {
        const D = TG.DATA;
        const vocab = TG.buildVocab({ types: D.types.map((t) => t.emoji), names: D.train.concat(D.val).map((r) => r[1]) });
        mainParams = TG.layout(TG.cfgFor(vocab)).reduce((s, t) => s + t.shape.reduce((a, b) => a * b, 1), 0);
      }
    }
    return mainParams;
  }

  const int = (n) => Math.round(n).toLocaleString('en-US');
  // the card's three lines of text; opts.params: the size of the model that made the name, if known
  function lines(c, opts) {
    const params = opts && opts.params;
    // one decimal under 10 s, so a short run's wall time never reads as less than its GPU time
    const secs = c.wallMs != null ? (c.wallMs < 9950 ? (c.wallMs / 1000).toFixed(1) : String(Math.round(c.wallMs / 1000))) + ' s' : null;
    const by = 'invented by a ' + (params ? paramLabel(params) + '-parameter' : 'tiny') + ' GPT trained in my browser' + (secs ? ' in ' + secs : '');
    const detail = ['step ' + int(c.step)];
    if (secs) detail.push(secs + ' of training');
    if (c.gpuMs != null) detail.push((c.gpuMs / 1000).toFixed(1) + ' s of GPU work');
    return { title: (c.emoji ? c.emoji + ' ' : '') + c.name, by, detail: detail.join(' · ') };
  }

  // a <div class="sharecard"> with the three lines, all via textContent
  function card(doc, c, opts) {
    const L = lines(c, opts);
    const root = doc.createElement('div'); root.className = 'sharecard';
    const t = doc.createElement('div'); t.className = 'sc-title'; t.textContent = L.title;
    const b = doc.createElement('div'); b.className = 'sc-by'; b.textContent = L.by;
    const d = doc.createElement('div'); d.className = 'sc-detail'; d.textContent = L.detail;
    root.appendChild(t); root.appendChild(b); root.appendChild(d);
    return root;
  }

  // the page URL without query or hash, plus the share hash
  function link(c, href) {
    const h = encode(c);
    return h ? String(href).split('#')[0].split('?')[0] + h : null;
  }

  // Fill box (an element) with the card for c, the link, and Copy link / close buttons. opts.note: one line under the
  // link. The card is exactly the one the recipient will see: decoded from the link, with the size the link implies.
  function panel(box, c, opts) {
    const doc = box.ownerDocument;
    const url = link(c, doc.defaultView.location.href);
    box.textContent = '';
    box.hidden = false;
    const close = doc.createElement('button'); close.type = 'button'; close.className = 'chip'; close.textContent = '×';
    close.setAttribute('aria-label', 'close the share card');
    close.onclick = () => { box.hidden = true; box.textContent = ''; };
    const shown = url && decode(url.slice(url.indexOf('#')));
    const head = doc.createElement('div'); head.className = 'sb-h';
    const lab = doc.createElement('span'); lab.textContent = shown ? 'share this name: the card they will see' : 'share this name';
    head.append(lab, close);
    if (!shown) {
      const p = doc.createElement('p'); p.className = 'small sb-note';
      p.textContent = "This name can't be shared: a link holds a name of 1 to " + MAX_NAME + ' characters, with no control characters.';
      box.append(head, p);
      return;
    }
    const row = doc.createElement('div'); row.className = 'sb-link';
    const input = doc.createElement('input'); input.type = 'text'; input.readOnly = true; input.value = url;
    input.setAttribute('aria-label', 'link to this card');
    input.onfocus = () => input.select();
    const copy = doc.createElement('button'); copy.type = 'button'; copy.className = 'primary'; copy.textContent = 'Copy link';
    const said = doc.createElement('span'); said.className = 'small'; said.setAttribute('aria-live', 'polite');
    const fallback = () => { input.focus(); input.select(); said.textContent = 'selected: press ⌘C or Ctrl+C to copy'; };
    copy.onclick = () => {
      const cb = doc.defaultView.navigator.clipboard;
      if (cb && cb.writeText) cb.writeText(url).then(() => { said.textContent = 'copied'; }, fallback);
      else fallback();
    };
    row.append(input, copy, said);
    const note = doc.createElement('p'); note.className = 'small sb-note';
    note.textContent = opts && opts.note ? opts.note : 'The link carries only this name, its emoji, the step and the two times.';
    box.append(head, card(doc, shown, { params: sharedParams(shown) }), row, note);
  }

  TG.share = { encode, decode, lines, card, link, paramLabel, sharedParams, panel, MAX_NAME };

  // ---- a shared card in the URL: shown near the top, as text; anything else in the hash is ignored ----
  if (typeof document === 'undefined') return;
  function showShared() {
    const el = document.getElementById('shared');
    if (!el) return;
    const c = decode(location.hash);
    el.textContent = '';
    el.hidden = !c;
    if (!c) return;
    const p = document.createElement('p'); p.className = 'sh-lead';
    p.textContent = 'Someone sent you a name their tiny GPT made up:';
    const go = document.createElement('button'); go.type = 'button'; go.textContent = document.documentElement.classList.contains('nogpu') ? 'see how it learns ↓' : 'raise your own ↓'; // no training without WebGPU (DESIGN §6.4)
    go.onclick = () => { const n = document.getElementById('nursery'); if (n) n.scrollIntoView({ block: 'start' }); };
    const close = document.createElement('button'); close.type = 'button'; close.className = 'chip'; close.textContent = '×';
    close.setAttribute('aria-label', 'close');
    close.onclick = () => { el.hidden = true; el.textContent = ''; };
    const btns = document.createElement('div'); btns.className = 'btns'; btns.append(go, close);
    el.append(p, card(document, c, { params: sharedParams(c) }), btns);
  }
  document.addEventListener('DOMContentLoaded', showShared);
  addEventListener('hashchange', showShared);
})(globalThis.TG = globalThis.TG || {});
