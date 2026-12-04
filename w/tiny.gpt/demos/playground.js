// demos/playground.js: §13, train it on anything. The reader pastes a list, one name per line, with optional
// "emoji name" prefixes; the page builds a vocabulary just for that list and trains the same GPT on it.
// TG.parseList, TG.parseSummary and TG.playgroundSetup are pure (tested in Node: _tests/playground.test.mjs).
// The demo below them needs the DOM, ui.js (TG.ui.labRun), state.js and share.js.
(function (TG) {
  'use strict';

  // DESIGN §7 row 13: T up to 48 (a name of up to 46 tokens plus its start and end), at most 128 tokens,
  // at most 8 prompt emoji, and (Review Focus 3) at most 20,000 names; fewer than 20 is too few to train on.
  const PG = { MAX_T: 48, MAX_NAME: 46, MAX_V: 128, MAX_TYPES: 8, MAX_ITEMS: 20000, MIN_ITEMS: 20, MAX_VAL: 1000, SEED: 1 };
  // the main run sees each of its ~9,000 names about 14 times in 4,000 steps; a pasted list gets about 15 passes,
  // but never fewer than 200 steps (two checkpoints past the 100-step warm-up) or more than 3,000 (a phone should
  // finish in about a minute at T = 48), in whole checkpoints of 100. A small list still passes its best by the end,
  // so the demo also keeps the checkpoint with the lowest validation loss (labRun keepBest).
  PG.PASSES = 15; PG.MIN_STEPS = 200; PG.MAX_STEPS = 3000;
  PG.stepsFor = (nTrain) => Math.min(PG.MAX_STEPS, Math.max(PG.MIN_STEPS, Math.ceil(nTrain * PG.PASSES / TG.HP.batch / 100) * 100));
  // the rule in words, for the UI (built from the same constants, so it can't drift from stepsFor)
  PG.stepsText = () => 'about ' + PG.PASSES + ' passes over your list, at least ' + PG.MIN_STEPS.toLocaleString('en-US') +
    ' and at most ' + PG.MAX_STEPS.toLocaleString('en-US');

  // a leading emoji (with skin tone, VS16 or ZWJ parts, or a flag) followed by whitespace
  const CTRL = /[\p{Cc}\u202A-\u202E\u2066-\u2069]/gu;
  const EMO = /^(\p{Extended_Pictographic}(?:️|\p{Emoji_Modifier}|‍\p{Extended_Pictographic}️?)*|\p{Regional_Indicator}{2})\s+/u;

  // text -> {types, items: [typeIdx|null, name][], dropped: counts of lines, rareChars: the characters cut to keep
  // the vocabulary at 128}. Lines are NFC-normalised, lowercased (unless lowercase is false), whitespace-collapsed
  // and trimmed. The list is an emoji list when at least half its non-empty lines start with "emoji space"; then
  // lines without one are dropped (noType). Every kept name encodes with TG.encodeRow under its own vocabulary.
  function parseList(text, opts) {
    const lowercase = !(opts && opts.lowercase === false);
    const dropped = { empty: 0, dup: 0, tooLong: 0, overTypes: 0, overVocab: 0, overMax: 0, noType: 0, reserved: 0 };
    let src = String(text == null ? '' : text);
    if (src.charCodeAt(0) === 0xfeff) src = src.slice(1);
    const raw = src.split(/\r\n|\n|\r/);
    if (raw.length > 1 && raw[raw.length - 1] === '') raw.pop(); // the newline at the very end

    const lines = [];
    let withEmoji = 0;
    for (const line of raw) {
      let s = lowercase ? line.toLowerCase() : line;
      // control characters and bidi overrides go (a shared name may not contain them), then whitespace collapses
      s = s.normalize('NFC').replace(CTRL, '').replace(/\s+/g, ' ').trim();
      if (!s) { dropped.empty++; continue; }
      const m = EMO.exec(s);
      if (m) withEmoji++;
      lines.push(m ? { s, e: m[1], rest: s.slice(m[0].length) } : { s, e: null });
    }
    const typed = withEmoji > 0 && withEmoji * 2 >= lines.length;

    let types = [];
    const typeOf = new Map(), seen = new Set();
    let cands = [];
    for (const l of lines) {
      let ti = null, name = l.s;
      if (typed) {
        if (!l.e) { dropped.noType++; continue; }
        ti = typeOf.get(l.e);
        if (ti === undefined) {
          if (types.length >= PG.MAX_TYPES) { dropped.overTypes++; continue; }
          ti = types.length; types.push(l.e); typeOf.set(l.e, ti);
        }
        name = l.rest;
      }
      if (name.indexOf('.') >= 0) { dropped.reserved++; continue; }
      let n = 0;
      for (const _ of name) if (++n > PG.MAX_NAME) break; // eslint-disable-line no-unused-vars
      if (n > PG.MAX_NAME) { dropped.tooLong++; continue; }
      const key = (ti == null ? '' : ti) + '\u0001' + name;
      if (seen.has(key)) { dropped.dup++; continue; }
      seen.add(key);
      cands.push([ti, name]);
    }
    // a prompt emoji inside a name would collide with its start token
    if (types.length) {
      cands = cands.filter((c) => {
        for (const t of types) if (c[1].indexOf(t) >= 0) { dropped.reserved++; return false; }
        return true;
      });
    }
    if (cands.length > PG.MAX_ITEMS) { dropped.overMax = cands.length - PG.MAX_ITEMS; cands.length = PG.MAX_ITEMS; }

    // the vocabulary: ".", the emoji, then the characters; keep the commonest that fit in 128
    const freq = new Map();
    for (const c of cands) for (const ch of c[1]) freq.set(ch, (freq.get(ch) || 0) + 1);
    const budget = PG.MAX_V - 1 - types.length;
    let rareChars = [];
    if (freq.size > budget) {
      const order = [...freq.keys()].sort((a, b) => freq.get(b) - freq.get(a) || a.codePointAt(0) - b.codePointAt(0));
      rareChars = order.slice(budget).reverse(); // rarest first
      const rare = new Set(rareChars);
      cands = cands.filter((c) => {
        for (const ch of c[1]) if (rare.has(ch)) { dropped.overVocab++; return false; }
        return true;
      });
    }

    // types whose names were all dropped leave the vocabulary
    if (types.length) {
      const used = new Set(cands.map((c) => c[0]));
      const remap = new Map();
      const kept = types.filter((_, i) => used.has(i));
      types.forEach((t, i) => { if (used.has(i)) remap.set(i, kept.indexOf(t)); });
      types = kept;
      cands = cands.map((c) => [remap.get(c[0]), c[1]]);
    }
    return { types, items: cands, dropped, rareChars };
  }

  const plural = (n, one, many) => n.toLocaleString('en-US') + ' ' + (n === 1 ? one : many);
  // the friendly count of what was kept and dropped: {ok (enough to train), text, detail (the dropped part)}
  function parseSummary(p) {
    const d = p.dropped, parts = [];
    if (d.empty) parts.push(plural(d.empty, 'empty line', 'empty lines'));
    if (d.dup) parts.push(plural(d.dup, 'duplicate', 'duplicates'));
    if (d.tooLong) parts.push(plural(d.tooLong, 'name', 'names') + ' longer than ' + PG.MAX_NAME + ' characters');
    if (d.noType) parts.push(plural(d.noType, 'line', 'lines') + ' without an emoji in front');
    if (d.overTypes) parts.push(plural(d.overTypes, 'name', 'names') + ' with a ninth or later emoji (8 at most)');
    if (d.reserved) parts.push(plural(d.reserved, 'name', 'names') + ' with a "." or a prompt emoji inside');
    if (d.overVocab) {
      const show = p.rareChars.slice(0, 6).map((c) => '"' + c + '"').join(' ');
      parts.push(plural(d.overVocab, 'name', 'names') + ' with rare characters (' + show + (p.rareChars.length > 6 ? ' …' : '') + '), to keep the vocabulary at ' + PG.MAX_V + ' tokens');
    }
    if (d.overMax) parts.push(plural(d.overMax, 'name', 'names') + ' past the first ' + PG.MAX_ITEMS.toLocaleString('en-US'));
    const detail = parts.length ? 'Dropped ' + parts.join(', ') + '.' : '';
    const n = p.items.length;
    if (n < PG.MIN_ITEMS) return { ok: false, text: 'Paste at least ' + PG.MIN_ITEMS + ' names (one per line). I kept ' + n.toLocaleString('en-US') + '.', detail };
    const kept = 'Kept ' + plural(n, 'name', 'names') + (p.types.length ? ' in ' + plural(p.types.length, 'type', 'types') + ' (' + p.types.join(' ') + ')' : '') + '.';
    return { ok: true, text: detail ? kept + ' ' + detail : kept, detail };
  }

  // the parsed list -> the lab setup TG.ui.labRun takes: {vocab, cfg, train, val, steps, hp, seed}. Shuffled with a
  // fixed seed, about 10% held out for validation (2 to 1,000 names); T is the longest row (start, name, end).
  function playgroundSetup(p) {
    const items = p.items.map((r) => [r[0], r[1]]), r = TG.rng(PG.SEED);
    for (let i = items.length - 1; i > 0; i--) { const j = Math.floor(r() * (i + 1)); const t = items[i]; items[i] = items[j]; items[j] = t; }
    const nVal = Math.min(PG.MAX_VAL, Math.max(2, Math.round(items.length * 0.1)));
    const val = items.slice(0, nVal), train = items.slice(nVal);
    const vocab = TG.buildVocab({ types: p.types, names: items.map((x) => x[1]) });
    let longest = 1;
    for (const x of items) { const n = [...x[1]].length; if (n > longest) longest = n; }
    const cfg = TG.cfgFor(vocab, Object.assign({}, TG.MAIN, { T: Math.min(PG.MAX_T, longest + 2) }));
    const steps = PG.stepsFor(train.length);
    return { vocab, cfg, train, val, steps, hp: Object.assign({}, TG.HP, { steps }), seed: PG.SEED };
  }

  // The starting list (DESIGN §7 row 13), in the pure part so Node tests can pin it: common English names of fruit,
  // vegetables, and herbs and spices, three types. My own list of everyday words, not taken from any source.
  PG.EXAMPLE = [
    '🍎 apple', '🍎 apricot', '🍎 avocado', '🍎 banana', '🍎 blackberry', '🍎 blackcurrant', '🍎 blueberry',
    '🍎 boysenberry', '🍎 breadfruit', '🍎 cantaloupe', '🍎 carambola', '🍎 cherry', '🍎 cherimoya', '🍎 clementine',
    '🍎 cloudberry', '🍎 coconut', '🍎 cranberry', '🍎 damson', '🍎 date', '🍎 dragon fruit', '🍎 durian', '🍎 elderberry',
    '🍎 feijoa', '🍎 fig', '🍎 gooseberry', '🍎 grape', '🍎 grapefruit', '🍎 guava', '🍎 honeydew melon', '🍎 huckleberry',
    '🍎 jackfruit', '🍎 jabuticaba', '🍎 jujube', '🍎 kiwi', '🍎 kumquat', '🍎 lemon', '🍎 lime', '🍎 lingonberry',
    '🍎 loganberry', '🍎 longan', '🍎 loquat', '🍎 lychee', '🍎 mandarin orange', '🍎 mango', '🍎 mangosteen',
    '🍎 marionberry', '🍎 medlar', '🍎 mulberry', '🍎 nectarine', '🍎 olive', '🍎 orange', '🍎 papaya', '🍎 passion fruit',
    '🍎 peach', '🍎 pear', '🍎 persimmon', '🍎 pineapple', '🍎 plantain', '🍎 plum', '🍎 pomegranate', '🍎 pomelo',
    '🍎 prickly pear', '🍎 quince', '🍎 rambutan', '🍎 raspberry', '🍎 redcurrant', '🍎 salak', '🍎 satsuma', '🍎 soursop',
    '🍎 star apple', '🍎 strawberry', '🍎 sugar apple', '🍎 tamarillo', '🍎 tamarind', '🍎 tangerine', '🍎 ugli fruit',
    '🍎 watermelon', '🍎 white currant', '🍎 yuzu', '🍎 acerola', '🍎 ackee', '🍎 bilberry', '🍎 blood orange',
    '🍎 buddha\'s hand', '🍎 cape gooseberry', '🍎 custard apple', '🍎 finger lime', '🍎 galia melon', '🍎 horned melon',
    '🍎 key lime', '🍎 miracle fruit', '🍎 sapodilla', '🍎 sea buckthorn', '🍎 wax apple', '🍎 rose apple', '🍎 marula',
    '🍎 pawpaw', '🍎 bael', '🍎 santol', '🍎 crab apple', '🍎 sloe', '🍎 rowan berry', '🍎 june plum', '🥕 artichoke',
    '🥕 arugula', '🥕 asparagus', '🥕 aubergine', '🥕 bamboo shoot', '🥕 beetroot', '🥕 bell pepper', '🥕 bok choy',
    '🥕 broccoli', '🥕 broccolini', '🥕 brussels sprout', '🥕 butternut squash', '🥕 cabbage', '🥕 carrot', '🥕 cassava',
    '🥕 cauliflower', '🥕 celeriac', '🥕 celery', '🥕 chard', '🥕 chayote', '🥕 chicory', '🥕 chinese cabbage',
    '🥕 collard greens', '🥕 corn', '🥕 courgette', '🥕 cucumber', '🥕 daikon', '🥕 endive', '🥕 fennel', '🥕 green bean',
    '🥕 jerusalem artichoke', '🥕 jicama', '🥕 kale', '🥕 kohlrabi', '🥕 leek', '🥕 lettuce', '🥕 lotus root',
    '🥕 mustard greens', '🥕 napa cabbage', '🥕 okra', '🥕 onion', '🥕 parsnip', '🥕 pea', '🥕 potato', '🥕 pumpkin',
    '🥕 radicchio', '🥕 radish', '🥕 red cabbage', '🥕 red onion', '🥕 rhubarb', '🥕 romaine lettuce', '🥕 rutabaga',
    '🥕 salsify', '🥕 savoy cabbage', '🥕 scallion', '🥕 shallot', '🥕 snow pea', '🥕 spinach', '🥕 spring onion',
    '🥕 sugar snap pea', '🥕 sweet potato', '🥕 taro', '🥕 tomatillo', '🥕 tomato', '🥕 turnip', '🥕 water chestnut',
    '🥕 watercress', '🥕 yam', '🥕 zucchini', '🥕 acorn squash', '🥕 spaghetti squash', '🥕 delicata squash',
    '🥕 kabocha squash', '🥕 bitter melon', '🥕 winter melon', '🥕 luffa', '🥕 edamame', '🥕 broad bean', '🥕 runner bean',
    '🥕 lima bean', '🥕 black-eyed pea', '🥕 chickpea', '🥕 lentil', '🥕 bean sprouts', '🥕 iceberg lettuce',
    '🥕 butter lettuce', '🥕 frisee', '🥕 mizuna', '🥕 tatsoi', '🥕 choy sum', '🥕 gai lan', '🥕 water spinach',
    '🥕 sweet corn', '🥕 purple potato', '🥕 new potato', '🥕 cherry tomato', '🥕 plum tomato', '🥕 celtuce', '🥕 samphire',
    '🥕 fiddlehead fern', '🥕 garlic scape', '🥕 sunchoke', '🥕 horseradish', '🥕 wasabi', '🥕 white onion',
    '🥕 yellow squash', '🥕 red lettuce', '🥕 baby spinach', '🥕 flat bean', '🥕 pak choi', '🌿 basil', '🌿 bay leaf',
    '🌿 black pepper', '🌿 caraway', '🌿 cardamom', '🌿 cayenne pepper', '🌿 chervil', '🌿 chili flakes', '🌿 chives',
    '🌿 cilantro', '🌿 cinnamon', '🌿 cloves', '🌿 coriander seed', '🌿 cumin', '🌿 curry leaf', '🌿 dill', '🌿 fennel seed',
    '🌿 fenugreek', '🌿 galangal', '🌿 garam masala', '🌿 ginger', '🌿 holy basil', '🌿 juniper berry',
    '🌿 makrut lime leaf', '🌿 lavender', '🌿 lemon balm', '🌿 lemongrass', '🌿 lovage', '🌿 mace', '🌿 marjoram', '🌿 mint',
    '🌿 mustard seed', '🌿 nigella seed', '🌿 nutmeg', '🌿 oregano', '🌿 paprika', '🌿 parsley', '🌿 peppermint',
    '🌿 perilla', '🌿 pink peppercorn', '🌿 poppy seed', '🌿 rosemary', '🌿 saffron', '🌿 sage', '🌿 summer savory',
    '🌿 sesame seed', '🌿 sorrel', '🌿 spearmint', '🌿 star anise', '🌿 sumac', '🌿 tarragon', '🌿 thai basil', '🌿 thyme',
    '🌿 turmeric', '🌿 vanilla', '🌿 white pepper', '🌿 allspice', '🌿 anise', '🌿 annatto', '🌿 asafoetida', '🌿 borage',
    '🌿 celery seed', '🌿 chamomile', '🌿 culantro', '🌿 epazote', '🌿 fish mint', '🌿 grains of paradise', '🌿 hyssop',
    '🌿 lemon thyme', '🌿 lemon verbena', '🌿 long pepper', '🌿 rice paddy herb', '🌿 sichuan pepper', '🌿 smoked paprika',
    '🌿 wild garlic', '🌿 za\'atar', '🌿 winter savory', '🌿 black cardamom', '🌿 green peppercorn', '🌿 dried chili',
    '🌿 garlic powder', '🌿 onion powder', '🌿 curry powder', '🌿 five spice', '🌿 ras el hanout', '🌿 herbes de provence',
    '🌿 mustard powder', '🌿 sweet paprika',
  ].join('\n');

  TG.PG = PG;
  TG.parseList = parseList;
  TG.parseSummary = parseSummary;
  TG.playgroundSetup = playgroundSetup;
})(globalThis.TG = globalThis.TG || {});

// ---- the demo ----
(function (TG) {
  'use strict';
  if (typeof document === 'undefined' || !TG.ui) return;
  const { $, $$, RED, FG, MUTED, fgA, int, setup, tex, mathUpdater } = TG.ui;
  const root = $('#playground');
  if (!root) return;
  const PG = TG.PG;

  // the second example: 50 Vietnamese dishes in three types
  const DISHES = [
    '🍜 phở bò', '🍜 phở gà', '🍜 phở cuốn', '🍜 bún chả', '🍜 bún bò huế', '🍜 bún riêu', '🍜 bún thịt nướng',
    '🍜 bún mọc', '🍜 bún cá', '🍜 bún đậu mắm tôm', '🍜 bún ốc', '🍜 bún mắm', '🍜 bún măng vịt', '🍜 mì quảng',
    '🍜 cao lầu', '🍜 hủ tiếu', '🍜 hủ tiếu nam vang', '🍜 bánh canh cua', '🍜 miến gà', '🍜 miến lươn', '🍜 canh chua cá',
    '🍚 cơm tấm', '🍚 cơm gà', '🍚 cơm chiên dương châu', '🍚 cơm hến', '🍚 cơm cháy', '🍚 cơm niêu', '🍚 cơm lam',
    '🍚 xôi gấc', '🍚 xôi xéo', '🍚 xôi lạc', '🍚 xôi mặn', '🍚 cháo gà', '🍚 cháo lòng', '🍚 cháo vịt', '🍚 cháo sườn',
    '🍮 chè ba màu', '🍮 chè chuối', '🍮 chè đậu xanh', '🍮 chè đậu đen', '🍮 chè bưởi', '🍮 chè thái',
    '🍮 chè trôi nước', '🍮 chè khúc bạch', '🍮 chè bắp', '🍮 chè hạt sen', '🍮 bánh flan', '🍮 sữa chua nếp cẩm',
    '🍮 tào phớ', '🍮 chè sương sa hạt lựu',
  ].join('\n');

  const text = $('#pg-text'), lower = $('#pg-lower'), countEl = $('#pg-count');
  const namesEl = $('#pg-names'), btnGen = $('#pg-gen'), btnSave = $('#pg-save'), saveStatus = $('#pg-savestatus');
  const shareEl = $('#pg-share');
  const NARROW = !!(globalThis.matchMedia && matchMedia('(max-width: 600px)').matches);
  const cv = $('#pg-cv'), W = NARROW ? 400 : 640, Hh = 220, ctx = setup(cv, W, Hh);

  let parsed = null, summary = null, parsedFor = null;  // the latest parse and the text + toggle it was made from
  let H = null, run = null;      // the live run's history, and its setup {vocab, cfg, train, ...}
  let pending = null;            // the setup handed to labRun, until its run begins
  let model = null;              // the finished run: {P, vocab, cfg, steps, valLoss, wallMs, gpuMs}
  let shown = null;              // the names in the cards: {step, names: string[][], times: {wallMs, gpuMs} | null}
  // every name of the list (train and held out), keyed by type, for the "in your list" badge
  const listSet = (st) => st.set || (st.set = new Set(st.train.concat(st.val).map((r) => (r[0] == null ? '' : r[0]) + '\u0001' + r[1])));
  const nParams = (cfg) => TG.layout(cfg).reduce((s, t) => s + t.shape.reduce((a, b) => a * b, 1), 0);

  // ---- parsing: debounced while typing, so a 200,000-line paste never freezes the textarea ----
  let parseTimer = null;
  const key = () => text.value.length + ':' + lower.checked + ':' + text.value;
  function parseNow() {
    clearTimeout(parseTimer); parseTimer = null;
    const k = key();
    if (k === parsedFor) return;
    parsedFor = k;
    parsed = TG.parseList(text.value, { lowercase: lower.checked });
    summary = TG.parseSummary(parsed);
    paintCount();
    lab.refresh();
    if (!H) { paintNumbers(); mathUp(); }
  }
  function parseSoon() {
    clearTimeout(parseTimer);
    countEl.textContent = 'reading your list…';
    parseTimer = setTimeout(parseNow, text.value.length > 200000 ? 600 : 250);
  }
  function paintCount() {
    countEl.textContent = '';
    countEl.classList.toggle('warn', !summary.ok);
    const main = document.createElement('div');
    main.textContent = summary.ok ? summary.text : summary.text + (summary.detail ? ' ' + summary.detail : '');
    countEl.appendChild(main);
    if (summary.ok) {
      const st = TG.playgroundSetup(parsed);
      const d = document.createElement('div'); d.className = 'small';
      d.textContent = 'vocabulary ' + st.vocab.V + ' tokens · T ' + st.cfg.T + ' · ' + int(nParams(st.cfg)) + ' weights · ' +
        int(st.train.length) + ' to train on, ' + int(st.val.length) + ' held out · ' + int(st.steps) + ' steps';
      d.title = 'steps: ' + PG.stepsText();
      countEl.appendChild(d);
    }
  }
  text.addEventListener('input', parseSoon);
  lower.addEventListener('change', parseNow);
  $('#pg-example').addEventListener('click', () => { text.value = PG.EXAMPLE; parseNow(); });
  $('#pg-dishes').addEventListener('click', () => { text.value = DISHES; parseNow(); });
  $('#pg-clear').addEventListener('click', () => { text.value = ''; parseNow(); text.focus(); });

  // ---- the chart ----
  function draw() {
    const c = ctx, l = 34, r = 16, t = 10, b = 20, w = W - l - r, h = Hh - t - b;
    const steps = H ? H.meta.steps : PG.MIN_STEPS, V = run ? run.cfg.V : 40;
    const Y1 = Math.max(4, Math.ceil(Math.log(V) + 0.5)), X = (s) => l + s / steps * w;
    const Y = (v) => t + (1 - Math.min(Y1, Math.max(0, v)) / Y1) * h;
    c.clearRect(0, 0, W, Hh);
    c.fillStyle = '#fff'; c.fillRect(0, 0, W, Hh);
    c.font = '10.5px JetBrains Mono, monospace'; c.textBaseline = 'middle';
    for (let v = 0; v <= Y1; v++) {
      c.strokeStyle = fgA(0.08); c.lineWidth = 1; c.beginPath(); c.moveTo(l, Y(v)); c.lineTo(W - r, Y(v)); c.stroke();
      c.fillStyle = MUTED; c.textAlign = 'right'; c.fillText(String(v), l - 6, Y(v));
    }
    c.textAlign = 'center'; c.textBaseline = 'top';
    for (const s of [0, steps / 2, steps]) c.fillText(int(s), X(s), Hh - b + 5);
    c.textAlign = 'left'; c.fillText('loss', l + 4, t);
    if (!H) return;
    c.strokeStyle = FG; c.globalAlpha = 0.7; c.lineWidth = 1.3; c.beginPath();
    H.losses.forEach((v, i) => { const x = X(i * 10 + 10), y = Y(v); i ? c.lineTo(x, y) : c.moveTo(x, y); });
    c.stroke(); c.globalAlpha = 1;
    const cps = H.checkpoints.filter((k) => k.valLoss != null);
    c.strokeStyle = RED; c.fillStyle = RED; c.lineWidth = 2; c.beginPath();
    cps.forEach((k, i) => { const x = X(k.step), y = Y(k.valLoss); i ? c.lineTo(x, y) : c.moveTo(x, y); });
    c.stroke();
    for (const k of cps) { c.beginPath(); c.arc(X(k.step), Y(k.valLoss), 2.2, 0, 2 * Math.PI); c.fill(); }
    // the kept checkpoint (lowest validation loss): a ring
    if (model) { c.lineWidth = 1.5; c.beginPath(); c.arc(X(model.steps), Y(model.valLoss), 5.5, 0, 2 * Math.PI); c.stroke(); }
  }

  // ---- the names: one card per type (one card for a list without emoji), each name a share button ----
  function renderNames() {
    namesEl.textContent = '';
    if (!shown || !run) return;
    const types = run.vocab.types, trainSet = listSet(run);
    shown.names.forEach((list, ti) => {
      const card = document.createElement('div'); card.className = 'ncard';
      const h = document.createElement('div'); h.className = 'ncard-h';
      h.textContent = (types.length ? types[ti] + ' · ' : 'your list · ') + 'step ' + int(shown.step);
      const ul = document.createElement('ul');
      for (const name of list) {
        const li = document.createElement('li');
        // only a New! name gets a share card ("invented by"): a copied line wasn't invented
        const copied = !!name && trainSet.has((types.length ? ti : '') + '\u0001' + name);
        const s = document.createElement(name && shown.times && !copied ? 'button' : 'span');
        s.textContent = name || '(empty)';
        if (s.tagName === 'BUTTON') {
          s.type = 'button'; s.className = 'nmlink'; s.title = 'share this name';
          s.onclick = () => share(name);
        }
        li.appendChild(s);
        if (name) {
          const b = document.createElement('span'); b.className = 'badge ' + (copied ? 'isreal' : 'isnew');
          b.textContent = copied ? 'in your list' : 'New!';
          b.title = copied ? 'one of the names in your list' : 'not in your list: the model made it up';
          li.appendChild(b);
        }
        ul.appendChild(li);
      }
      card.append(h, ul);
      namesEl.appendChild(card);
    });
  }
  // the link never carries the playground's emoji or list: only the name, the step and the two times
  function share(name) {
    if (!shown || !shown.times || !run) return;
    TG.share.panel(shareEl, { name, emoji: '', step: shown.step, wallMs: shown.times.wallMs, gpuMs: shown.times.gpuMs },
      { note: "The link carries only this name, the step and the two times: not your list, its emoji or the model's size (" + int(nParams(run.cfg)) + ' weights), so the card just says "a tiny GPT".' });
  }

  // ---- after training: Generate and Download ----
  let genSeed = 1;
  btnGen.addEventListener('click', () => {
    if (!model) return;
    const r = TG.rng(1000003 * genSeed++ + 7), nT = Math.max(1, model.vocab.nTypes), k = model.vocab.nTypes ? 5 : 10;
    const names = [];
    for (let t = 0; t < nT; t++) {
      const l = [];
      for (let i = 0; i < k; i++) l.push(TG.sample(model.P, model.cfg, model.vocab, model.vocab.nTypes ? t : null, { temp: 0.8, r }));
      names.push(l);
    }
    shown = { step: model.steps, names, times: { wallMs: model.wallMs, gpuMs: model.gpuMs } };
    renderNames();
  });
  btnSave.addEventListener('click', () => {
    if (!model) return;
    let file;
    try {
      file = TG.modelFile(new Date(), { kind: 'playground', params: model.P, vocab: model.vocab, cfg: model.cfg,
        info: { seed: String(PG.SEED), steps: String(model.steps), val_loss: model.valLoss.toFixed(4), trained_on: 'playground' } });
    } catch (e) {
      saveStatus.textContent = "This model can't be saved: " + e.message + '.';
      return;
    }
    const url = URL.createObjectURL(new Blob([file.bytes], { type: 'application/octet-stream' }));
    const a = document.createElement('a');
    a.href = url; a.download = file.name; a.hidden = true;
    document.body.appendChild(a); a.click(); a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
    saveStatus.textContent = 'saved ' + file.name + ' · ' + (file.bytes.length / 1024).toFixed(0) + ' KB · F32 · trained_on "playground"';
  });
  function afterRun(on) {
    btnGen.disabled = !on; btnSave.disabled = !on;
    if (!on) saveStatus.textContent = '';
  }

  // ---- ▦ Numbers: the vocabulary and the config (tokens are your text: built with textContent) ----
  const matBox = $('details[data-mat="playground"]');
  function paintNumbers() {
    if (!matBox.open) return;
    const box = $('.pgmats', matBox);
    box.textContent = '';
    const st = run || (summary && summary.ok ? TG.playgroundSetup(parsed) : null);
    if (!st) { const p = document.createElement('p'); p.className = 'small'; p.textContent = 'Paste at least 20 names to see the vocabulary.'; box.appendChild(p); return; }
    const v = st.vocab, c = st.cfg;
    const p1 = document.createElement('p'); p1.className = 'small';
    p1.textContent = (run ? 'The model being trained' : 'Your list as it stands') + ': ' + v.V + ' tokens. Id 0 is the end token "."' +
      (v.nTypes ? ', ids 1 to ' + v.nTypes + ' are your emoji' : ' (it is also the start, since your list has no emoji)') + ', and the rest are the characters, in code point order:';
    const toks = document.createElement('div'); toks.className = 'pgvocab';
    v.itos.forEach((s, i) => {
      const t = document.createElement('span'); t.className = 'pgtok' + (i <= v.nTypes ? ' special' : '');
      const id = document.createElement('small'); id.textContent = String(i);
      const ch = document.createElement('span'); ch.textContent = s === ' ' ? '␣' : s;
      t.append(id, ch); toks.appendChild(t);
    });
    const p2 = document.createElement('p'); p2.className = 'small';
    p2.textContent = 'config: V ' + c.V + ', T ' + c.T + ', d ' + c.d + ', L ' + c.L + ', H ' + c.H + ' · ' + int(nParams(c)) + ' weights · ' +
      int(st.train.length) + ' training names, ' + int(st.val.length) + ' held out · ' + int(st.steps) + ' steps of ' + st.hp.batch +
      ' names, learning rate up to ' + st.hp.lr + ' (the nursery\'s settings; steps: ' + PG.stepsText() + ')';
    box.append(p1, toks, p2);
  }
  matBox.addEventListener('toggle', paintNumbers);

  // ---- ∑ Math: the weight count for this list ----
  const mathUp = mathUpdater('playground', () => {
    const st = run || (summary && summary.ok ? TG.playgroundSetup(parsed) : null);
    if (!st) { tex($('#pg-tex'), '\\text{paste at least 20 names}'); return; }
    const { V, T, d, L } = st.cfg;
    tex($('#pg-tex'), `N = ${V}\\cdot ${d} + ${T}\\cdot ${d} + ${L}\\,(12\\cdot ${d}^2 + 13\\cdot ${d}) + 2\\cdot ${d} + ${d}\\cdot ${V} + ${V} = ${int(nParams(st.cfg)).replace(/,/g, '{,}')}`);
  });

  // ---- training: the shared lab runner (one run on the page at a time; never touches the reader's model) ----
  const lab = TG.ui.labRun({
    root, owner: 'playground', preflight: true, keepBest: true,
    noGpuText: "The playground needs WebGPU to train on your list (recent Chrome, Edge, Safari on iOS 26+), and a recording of someone else's list wouldn't mean much. Your browser can still check a list: paste one to see what it would keep.",
    ready: () => !!(summary && summary.ok),
    notReadyText: () => (summary ? summary.text : 'paste a list first'),
    setup() {
      parseNow();
      pending = summary.ok ? TG.playgroundSetup(parsed) : null;
      return pending;
    },
    el: { train: $('#pg-train'), reset: $('#pg-reset'), status: $('#pg-status'), notice: $('#pg-notice'), pace: $$('[data-pace]', root) },
    view: {
      idle() { H = null; run = null; model = null; shown = null; afterRun(false); shareEl.hidden = true; shareEl.textContent = ''; draw(); renderNames(); paintNumbers(); mathUp(); },
      begin(h) {
        H = h;
        run = pending; // the setup this run trains on, whatever the textarea says now
        draw(); paintNumbers(); mathUp();
      },
      checkpoint(rec, h) {
        const i = h.checkpoints.length - 1;
        shown = { step: rec.step, names: rec.names, times: h.times ? h.times[i] : null };
        draw(); renderNames();
      },
      progress() { draw(); },
      done(h, params) {
        // early stopping: Generate, Download and the share card use the checkpoint with the lowest validation loss
        let i = h.checkpoints.length - 1;
        const b = h.best;
        if (b) { const j = h.checkpoints.findIndex((c) => c.step === b.step); if (j >= 0) i = j; }
        const cp = h.checkpoints[i], t = h.times[i];
        model = {
          P: b && i < h.checkpoints.length - 1 ? b.P : params, vocab: run.vocab, cfg: run.cfg, steps: cp.step, valLoss: cp.valLoss,
          wallMs: t.wallMs, gpuMs: t.gpuMs,
        };
        shown = { step: cp.step, names: cp.names, times: t };
        afterRun(true); draw(); renderNames();
      },
      statusExtra(h) {
        if (!h.meta.done) return [];
        const out = ['trained in ' + Math.round(h.meta.wallMs / 1000) + ' s', (h.meta.gpuMs / 1000).toFixed(1) + ' s of GPU work'];
        if (model && model.steps < h.meta.steps) out.push('kept step ' + int(model.steps) + ', the lowest val loss');
        return out;
      },
    },
  });

  // ---- 🐍 Python: the kept model's weights; NumPy samples names and checks the page's first-letter probabilities ----
  PYHOOKS.playground = {
    prelude: TG.ui.W_PRELUDE,
    inject() {
      if (!model) return { message: H ? 'The model is still training: run this again when it is done.' : lab.gpuOk === false ? 'This code samples names from the model your list trains, and training needs WebGPU, which this browser does not have.' : 'Press Train in the playground first: this code samples names from the model your list trains.' };
      const nT = model.vocab.nTypes, start = nT ? 1 : 0;
      const byType = [];
      for (let t = 0; t < Math.max(1, nT); t++) byType.push([]);
      for (const r of run.train.concat(run.val)) byType[nT ? r[0] : 0].push(r[1]);
      return {
        W: TG.ui.pyWeights(model.P, model.cfg), vocab: model.vocab.itos.slice(), types: model.vocab.types.slice(),
        cfg: { V: model.cfg.V, T: model.cfg.T, d: model.cfg.d, L: model.cfg.L, H: model.cfg.H }, step: model.steps,
        js_probs: Array.from(TG.nextProbs(model.P, model.cfg, [start], 0.8)), names_by_type: byType,
      };
    },
  };

  text.value = PG.EXAMPLE;
  parseNow();
  draw();
})(globalThis.TG = globalThis.TG || {});
