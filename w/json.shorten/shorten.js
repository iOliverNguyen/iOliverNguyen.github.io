// A JavaScript port of the JSON log-line shortener described on this page (a Go package in the original).
// It works on UTF-8 bytes, like the Go code: budgets, sizes and the "N more…" counts are all bytes.
// Every demo on the page calls this same code. The only global is SJ (figure.js owns $, clamp, esc, …).
//
// Differences from the Go version, none of which change the output:
//   - a container keeps all its children in memory (Go keeps only the first and last budget/2+1, since no
//     render can keep more);
//   - an optional `trace` array records each decision, so the demos can draw them.

const SJ = (() => {
  const enc = new TextEncoder();
  const dec = new TextDecoder('utf-8', { fatal: true });
  const B = s => Array.from(enc.encode(s));

  const MIN_CAP = 64;      // children smaller than this are never shrunk: kept whole or dropped
  const MEMO_MIN = 256;    // containers at least this big have their end offset memoized
  const P0_MAX = 256;      // a P0 value longer than this falls to P2
  const SAMPLE = 4000;     // the error line's sample and stack, after JSON escaping
  const PREFIX = B('{"_shorten":"1"');
  const VALUE_KEY = B('"_value":');
  const MORE_Q = B(' more…"');
  const CUT_SIZE = 2 ** 40; // the size of a value an earlier shortening cut: larger than any budget
  const PICK_RATIO = 32, RANK_ENTRY = MIN_CAP + 1; // rank r is kept at cap c when the floors and commas before it, plus RANK_ENTRY, are at most 32·c
  // the widest drop-all container, `{"_":"N more…"}` with a 10-digit N
  const DROP_ALL_MAX = B('{"_":"').length + 10 + B(' more…"}').length;
  // the smallest limit the output provably fits in: prefix, `,"_value":`, the widest drop-all container, `}\n`
  const MIN_LIMIT = PREFIX.length + 1 + VALUE_KEY.length + DROP_ALL_MAX + 2;

  // extended keys may grow the line from base to total; the rest is tiered
  const EXT_KEYS = new Set(['sql', 'req_body', 'events', 'msg']);
  const P0 = 0, P1 = 1, P2 = 2, NUM_TIERS = 3;
  const TIER_NAMES = ['P0', 'P1', 'P2'];
  const P0_KEYS = new Set(['level', 'ts', 'caller', 'callerFunc', 'caller_site', 'service', 'env', 'version', 'logger',
    'trace_id', 'span_id', 'dd.trace_id', 'dd.span_id', 'raw_trace_id', 'raw_span_id', 'stacktrace_id',
    'request_id', 'business_id', 'ss_id', 'session', 'status_code', 'method', 'path', 'rpc', 'layer',
    'elapsed_ms', 'rows', 'cutoff']);
  const P1_KEYS = new Set(['error', 'stacktrace']);
  const P1_PREFIXES = ['error_'], P1_SUFFIXES = ['_stack', '_error'];

  function fieldTier(key, valueLen) {
    if (P0_KEYS.has(key) && valueLen <= P0_MAX) return P0;
    if (P1_KEYS.has(key)) return P1;
    if (P1_PREFIXES.some(p => key.startsWith(p))) return P1;
    if (P1_SUFFIXES.some(p => key.endsWith(p))) return P1;
    return P2;
  }

  const clampLimits = lim => {
    const base = Math.max(lim.base, MIN_LIMIT);
    return { base, total: Math.max(lim.total, base) };
  };
  const limitsOf = lim => clampLimits(typeof lim === 'number' ? { base: lim, total: lim } : lim);

  const digits = n => String(n).length;
  const isDelim = c => c === 44 || c === 58 || c === 125 || c === 93 || c === 32 || c === 10 || c === 9 || c === 13;
  const runeStart = b => (b & 0xC0) !== 0x80;
  const isDigit = c => c >= 48 && c <= 57;

  function markerCost(isObj, n, kept) {
    if (n === 0) return 0;
    let size = 1 + digits(n) + MORE_Q.length;  // "N more…"
    if (isObj) size += 4;                        // "_":
    if (kept > 0) size++;                        // its comma
    return size;
  }

  // the largest cap c with Σ clamp(c, floor_i, size_i) <= avail, plus one byte each to children cut at c
  function waterfill(kept, avail) {
    const sum = c => kept.reduce((t, k) => t + Math.min(k.size, Math.max(k.floor, c)), 0);
    let hi = 0;
    for (const k of kept) hi = Math.max(hi, k.size);
    let lo = 0;
    if (sum(hi) > avail) {
      while (lo + 1 < hi) {
        const mid = Math.floor((lo + hi) / 2);
        if (sum(mid) <= avail) lo = mid; else hi = mid;
      }
    } else lo = hi;
    let extra = avail - sum(lo);
    const alloc = kept.map(k => {
      let a = Math.min(k.size, Math.max(k.floor, lo));
      if (extra > 0 && a === lo && lo < k.size) { a++; extra--; }
      return a;
    });
    return { alloc, cap: lo };
  }

  // rank r among n alternates between the ends: the first child, the last, the second, …
  const rankIndex = (r, n) => (r % 2 === 0 ? r / 2 : n - 1 - (r >> 1));

  // fill chooses which children to keep (the first k ranks) and their budgets, by rank. For a cap c, the
  // kept ranks are those whose floors plus commas sum to at most PICK_RATIO·c, each budgeted clamp(c, floor,
  // size); it takes the largest c whose cost (budgets, commas, the drop-all marker) fits avail.
  function fill(l, more, commas, markerUB, markerAll, avail) {
    const n = l.length;
    let total = commas(n) + markerAll;
    for (const c of l) total += c.size;
    if (total <= avail) return { k: n, alloc: Array.from({ length: n }, (_, r) => l[rankIndex(r, n)].size), cap: Infinity, all: true };
    const floors = [], sizes = [], pf = [0];
    let r = 0;
    for (; r < n; r++) {
      const c = l[rankIndex(r, n)];
      const next = pf[r] + c.floor + commas(r + 1) - commas(r);
      if (next + markerUB > avail) break;
      floors.push(c.floor); sizes.push(c.size); pf.push(next);
    }
    // a cap whose threshold reaches the first rank not listed (or one an earlier shortening dropped) does not fit
    const over = r < n || more ? pf[r] + RANK_ENTRY : CUT_SIZE;
    const keep = c => { // k(c): the ranks whose threshold pf[r] + RANK_ENTRY is at most PICK_RATIO·c
      let lo = 0, hi = pf.length;
      while (lo < hi) { const m = (lo + hi) >> 1; if (pf[m] < PICK_RATIO * c - RANK_ENTRY + 1) lo = m + 1; else hi = m; }
      return Math.min(lo, pf.length - 1);
    };
    const cost = c => {
      if (PICK_RATIO * c >= over) return avail + 1;
      const k = keep(c);
      let t = commas(k) + markerUB;
      for (let r = 0; r < k; r++) t += Math.min(sizes[r], Math.max(floors[r], c));
      return t;
    };
    let hi = Math.floor((pf[pf.length - 1] + RANK_ENTRY + PICK_RATIO - 1) / PICK_RATIO);
    for (const sz of sizes) hi = Math.max(hi, sz);
    hi = Math.min(hi, Math.floor((over - 1) / PICK_RATIO));
    let lo = 0;
    if (cost(hi) <= avail) lo = hi;
    else while (lo + 1 < hi) { const mid = Math.floor((lo + hi) / 2); if (cost(mid) <= avail) lo = mid; else hi = mid; }
    const k = keep(lo);
    let extra = avail - cost(lo);
    const alloc = [];
    for (let r = 0; r < k; r++) {
      let a = Math.min(sizes[r], Math.max(floors[r], lo));
      if (extra > 0 && a === lo && lo < sizes[r]) { a++; extra--; }
      alloc.push(a);
    }
    return { k, alloc, cap: lo, all: false };
  }

  // the first k ranks in input order (the head, then the tail), with their budgets
  function keptInOrder(l, k, byRank) {
    const h = (k + 1) >> 1, t = k >> 1, kept = [], alloc = [];
    for (let i = 0; i < h; i++) { kept.push(l[i]); alloc.push(byRank[2 * i]); }
    for (let j = t - 1; j >= 0; j--) { kept.push(l[l.length - 1 - j]); alloc.push(byRank[2 * j + 1]); }
    return { kept, alloc };
  }

  class Renderer {
    constructor(s, trace) {
      this.s = s; this.out = []; this.memo = new Map(); this.first = -1; this.reshorten = false; this.markers = []; this.trace = trace;
    }
    push(bytes) { for (const b of bytes) this.out.push(b); }
    copy(a, b) { for (let i = a; i < b; i++) this.out.push(this.s[i]); }
    more(before, n, after) { this.push(B(before + n + after)); }
    marker(isObj, n) { if (isObj) this.push(B('"_":')); this.more('"', n, ' more…"'); }
    key(c) { return dec.decode(this.s.subarray(c.key0 + 1, c.key1 - 1)); }

    // ---------- scanning ----------
    skipWS(i) {
      const s = this.s;
      while (i < s.length && (s[i] === 32 || s[i] === 10 || s[i] === 9 || s[i] === 13)) i++;
      return i;
    }
    oddBackslashes(c0, i) {
      let n = 0;
      for (; i >= c0 && this.s[i] === 92; i--) n++;
      return n % 2 === 1;
    }
    skipString(i) {
      const s = this.s;
      if (s[i] !== 34) throw new Error('shortenjson: expected string');
      for (let j = i + 1; ; j++) {
        j = s.indexOf(34, j);
        if (j < 0) throw new Error('shortenjson: unterminated string');
        if (!this.oddBackslashes(i + 1, j - 1)) return j + 1;
      }
    }
    skip(i) {
      const s = this.s;
      if (s[i] === 123 || s[i] === 91) {
        if (this.memo.has(i)) return this.memo.get(i);
      } else if (s[i] !== 34) {
        let j = i;
        while (j < s.length && !isDelim(s[j])) j++;
        return j;
      }
      const stack = [];
      for (let j = i; j < s.length;) {
        const c = s[j];
        if (c === 34) j = this.skipString(j);
        else if (c === 123 || c === 91) { stack.push(j); j++; }
        else if (c === 125 || c === 93) {
          const open = stack.pop(); j++;
          if (j - open >= MEMO_MIN) this.memo.set(open, j);
        } else j++;
        if (stack.length === 0) return j;
      }
      throw new Error('shortenjson: unterminated value');
    }
    eachChild(start, end, fn) {
      const s = this.s;
      let i = this.skipWS(start + 1);
      if (this.first >= 0 && start === this.skipWS(0)) i = this.first;
      while (i < end - 1) {
        const c = { key0: 0, key1: 0, start: 0, end: 0 };
        if (s[start] === 123) {
          c.key0 = i; c.key1 = this.skipString(i);
          i = this.skipWS(c.key1);
          if (s[i] !== 58) throw new Error("shortenjson: expected ':'");
          i = this.skipWS(i + 1);
        }
        c.start = i; c.end = this.skip(i);
        c.cut = this.reshorten && this.hasMarker(c.start, c.end);
        c.keyLen = c.key1 === c.key0 ? 0 : c.key1 - c.key0 + 1; // key and colon
        c.valueLen = c.cut ? CUT_SIZE : c.end - c.start;
        c.size = c.keyLen + c.valueLen;
        // floor: a value under MIN_CAP is never shrunk; a longer string keeps MIN_CAP bytes; a longer
        // container keeps room for its widest drop-all form
        c.container = s[c.start] === 123 || s[c.start] === 91;
        c.floor = c.keyLen + (c.valueLen < MIN_CAP ? c.valueLen : c.container ? DROP_ALL_MAX : MIN_CAP);
        fn(c);
        i = this.skipWS(c.end);
        if (s[i] === 44) i = this.skipWS(i + 1);
      }
    }
    // the children; when re-shortening, an earlier marker is not listed but counted in folded
    children(start, end) {
      const isObj = this.s[start] === 123, l = [];
      let folded = 0;
      this.eachChild(start, end, c => {
        if (this.reshorten && this.isMarker(isObj, c)) { folded = Math.min(folded + this.markerValue(c), 999999999); return; }
        l.push(c);
      });
      return { kids: l, folded };
    }
    // whether s[start:end] holds an earlier shortening's "more…"
    hasMarker(start, end) {
      const m = this.markers;
      let lo = 0, hi = m.length;
      while (lo < hi) { const mid = (lo + hi) >> 1; if (m[mid] < start) lo = mid + 1; else hi = mid; }
      return lo < m.length && m[lo] < end;
    }

    // ---------- rendering ----------
    render(start, end, budget) {
      const s = this.s;
      if (end - start <= budget && !(this.reshorten && this.hasMarker(start, end))) this.copy(start, end);
      else if (s[start] === 34) this.renderString(start, end, budget);
      else if (s[start] === 123 || s[start] === 91) {
        this.out.push(s[start]);
        this.renderInner(start, end, budget - 2);
        this.out.push(s[end - 1]);
      } else this.more('"…', end - start, ' more…"'); // a number too long for its budget
    }

    // head and tail around ` …N more… `; an earlier cut's marker counts as the bytes it hid
    renderString(start, end, budget) {
      const c0 = start + 1, c1 = end - 1;
      let m0 = c1, m1 = c1, hidden = -1;
      if (this.reshorten) [m0, m1, hidden] = this.priorCut(c0, c1);
      const tr = this.trace && { kind: 'string', start, end, budget };
      const done = o => { if (tr) this.trace.push(Object.assign(tr, o)); };
      if (hidden >= 0) {
        const n = c1 - c0 - (m1 - m0) + hidden;
        const keep = budget - 15 - digits(n);
        if (keep <= 0) { this.more('"…', n, ' more…"'); return done({ keep, none: true }); }
        // a new cut point inside the hidden bytes moves to the old one, as it would in the original
        let headEnd = Math.min(c0 + keep - (keep >> 1), m0), tailStart = Math.max(c1 - (keep >> 1), m1);
        while (!this.isTokenStart(c0, c1, headEnd)) headEnd--;
        while (!this.isTokenStart(c0, c1, tailStart)) tailStart++;
        this.copy(start, headEnd);
        this.more(' …', tailStart - headEnd - (m1 - m0) + hidden, ' more… ');
        this.copy(tailStart, end);
        return done({ keep, headEnd, tailStart });
      }
      const n = c1 - c0;
      const keep = budget - 15 - digits(n); // quotes, ` …` and ` more… ` without the digits, the digits
      if (keep <= 0) { this.more('"…', n, ' more…"'); return done({ keep, none: true }); }
      const cp = this.cutPoints(c0, c1, keep);
      this.copy(start, cp.headEnd);
      this.more(' …', cp.tailStart - cp.headEnd, ' more… ');
      this.copy(cp.tailStart, end);
      done(Object.assign({ keep }, cp));
    }
    cutPoints(c0, c1, keep) {
      const naiveHead = c0 + keep - (keep >> 1), naiveTail = c1 - (keep >> 1);
      let headEnd = naiveHead, tailStart = naiveTail;
      while (!this.isTokenStart(c0, c1, headEnd)) headEnd--;
      while (!this.isTokenStart(c0, c1, tailStart)) tailStart++;
      return { naiveHead, naiveTail, headEnd, tailStart };
    }
    // the first ` …N more… ` in string content [c0, c1): [m0, m1, N], or N = -1
    priorCut(c0, c1) {
      const s = this.s, pre = B(' …'), post = B(' more… ');
      const at = (i, p) => p.every((b, k) => s[i + k] === b);
      // a string cut to nothing: `…N more…`
      const ell = B('…'), sfx = B(' more…');
      if (c1 - c0 > ell.length + sfx.length && at(c0, ell) && at(c1 - sfx.length, sfx)) {
        const v = dec.decode(s.subarray(c0 + ell.length, c1 - sfx.length));
        if (/^\d+$/.test(v)) return [c0, c1, +v];
      }
      for (let k = c0; k + post.length <= c1; k++) {
        if (!at(k, post)) continue;
        let j = k;
        while (j > c0 && j > k - 10 && isDigit(s[j - 1])) j--;
        if (j < k && j - pre.length >= c0 && at(j - pre.length, pre)) {
          return [j - pre.length, k + post.length, +dec.decode(s.subarray(j, k))];
        }
      }
      return [c1, c1, -1];
    }

    // whether i, inside string content [c0, c1], splits no UTF-8 rune, escape or escaped surrogate pair
    isTokenStart(c0, c1, i) { return this.whySplit(c0, c1, i) === ''; }
    whySplit(c0, c1, i) {
      const s = this.s;
      if (i <= c0 || i >= c1) return '';
      if (!runeStart(s[i])) return 'rune';
      if (this.oddBackslashes(c0, i - 1)) return 'escape';
      for (let k = 1; k <= 4 && i - k - 1 >= c0; k++) {
        if (s[i - k] === 117 && this.oddBackslashes(c0, i - k - 1)) return 'escape';
      }
      return this.splitsSurrogatePair(c0, c1, i) ? 'surrogate' : '';
    }
    splitsSurrogatePair(c0, c1, i) {
      if (i - 6 < c0 || i + 6 > c1 || !this.oddBackslashes(c0, i - 6)) return false;
      const hi = this.unicodeEscape(i - 6), lo = this.unicodeEscape(i);
      return hi >= 0xD800 && hi <= 0xDBFF && lo >= 0xDC00 && lo <= 0xDFFF;
    }
    unicodeEscape(i) {
      const s = this.s;
      if (s[i] !== 92 || s[i + 1] !== 117) return -1;
      let v = 0;
      for (let k = i + 2; k < i + 6; k++) {
        let c = s[k];
        if (c >= 48 && c <= 57) c -= 48;
        else if (c >= 97 && c <= 102) c -= 87;
        else if (c >= 65 && c <= 70) c -= 55;
        else return -1;
        v = (v << 4) | c;
      }
      return v;
    }

    // the children of a container, without its brackets, in at most budget bytes
    renderInner(start, end, budget) {
      const isObj = this.s[start] === 123;
      const { kids, folded } = this.children(start, end);
      const commas = k => Math.max(k - 1, 0);
      const f = fill(kids, folded > 0, commas, markerCost(isObj, kids.length + folded, 1), markerCost(isObj, folded, kids.length), budget);
      const { kept, alloc } = keptInOrder(kids, f.k, f.alloc);
      const h = (f.k + 1) >> 1, t = f.k - h;
      const dropped = kids.length - f.k + folded;
      const tr = this.trace && { kind: 'container', start, end, budget, isObj, kids, order: Array.from({ length: f.k }, (_, r) => rankIndex(r, kids.length)), h, t, dropped, alloc, cap: f.cap, used: [] };

      const inner0 = this.out.length;
      const sep = () => { if (this.out.length > inner0) this.out.push(44); };
      kept.forEach((c, i) => {
        if (i === h && dropped > 0) { sep(); this.marker(isObj, dropped); }
        sep();
        const n0 = this.out.length; // unlike the top level, a child gets no bytes its siblings leave unused
        if (c.keyLen) { this.copy(c.key0, c.key1); this.out.push(58); }
        this.render(c.start, c.end, alloc[i] - c.keyLen);
        if (tr) tr.used.push(this.out.length - n0);
      });
      if (h === kept.length && dropped > 0) { sep(); this.marker(isObj, dropped); }
      if (tr) this.trace.push(tr);
    }

    // the top-level members: tiered within budget, extended members water-filled into total
    renderTop(start, end, budget, total) {
      let avail = budget + 1; // every member is charged a comma; the first needs none
      const reserve = Math.floor(budget / 8);
      const fixed = [], ext = [], tiers = [[], [], []], costs = [0, 0, 0], all = [];
      let fixedCost = 0, extCost = 0, reserved = 0, folded = 0, reserveFull = false;
      this.eachChild(start, end, c => {
        const key = this.key(c);
        c.name = key; c.role = ''; all.push(c);
        if (key === '_') { folded = Math.min(folded + this.foldedCount(c), 999999999); c.role = 'folded'; return; }
        if (EXT_KEYS.has(key)) { ext.push(c); extCost += c.floor + 1; c.role = 'ext'; return; }
        const t = fieldTier(key, c.valueLen), cost = c.size + 1;
        c.tier = t;
        if (t === P0) c.role = 'p0';
        else if (c.size < MIN_CAP && !reserveFull && reserved + cost <= reserve) { reserved += cost; c.role = 'reserved'; }
        else {
          reserveFull = reserveFull || c.size < MIN_CAP;
          tiers[t].push(c); costs[t] += cost; c.role = 'tier';
          return;
        }
        fixed.push(c); fixedCost += cost;
      });

      avail -= extCost; // the extended members' floors are reserved in budget
      let pick = -1, base = 0, later = 0;
      for (let i = P2; i >= P1 && fixedCost <= avail; i--) {
        base = fixedCost; later = folded;
        for (let j = P1; j < NUM_TIERS; j++) {
          if (j < i) base += costs[j];
          else if (j > i) later += tiers[j].length;
        }
        if (base + markerCost(true, later + tiers[i].length, 1) <= avail) { pick = i; break; }
      }
      const tr = this.trace && { kind: 'top', budget, total, reserve, reserved, fixedCost, extCost, costs, members: all, pick, untiered: pick < 0 };
      if (pick < 0) {
        if (tr) this.trace.push(tr);
        this.renderInner(start, end, budget);
        return;
      }

      const l = tiers[pick];
      const f = fill(l, pick === P2 && folded > 0, k => k, markerCost(true, later + l.length, 1), markerCost(true, later, 1), avail - base);
      const { kept: shrunk, alloc } = keptInOrder(l, f.k, f.alloc);
      const cap = f.cap;
      const dropped = later + l.length - f.k;

      // the extended members share total less everything else's allotment
      let used = base + shrunk.length + markerCost(true, dropped, 1);
      for (const a of alloc) used += a;
      const ew = waterfill(ext, total + 1 - used - ext.length);

      const members = fixed.map(c => ({ c, budget: c.size, ext: 0 }));
      for (let j = P1; j < pick; j++) for (const c of tiers[j]) members.push({ c, budget: c.size, ext: 0 });
      shrunk.forEach((c, i) => members.push({ c, budget: alloc[i], ext: 0 }));
      ext.forEach((c, i) => members.push({ c, budget: ew.alloc[i], ext: 1 }));
      members.sort((a, b) => a.c.start - b.c.start);

      // unused bytes carry to the next member of the same kind only: the extended room stays theirs
      const inner0 = this.out.length, carry = [0, 0];
      for (const m of members) {
        if (this.out.length > inner0) this.out.push(44);
        const n0 = this.out.length, b = m.budget + carry[m.ext];
        this.copy(m.c.key0, m.c.key1); this.out.push(58);
        this.render(m.c.start, m.c.end, b - m.c.keyLen);
        carry[m.ext] = b - (this.out.length - n0);
        m.c.out = this.out.length - n0;
        m.c.kept = true;
      }
      if (dropped > 0) {
        if (this.out.length > inner0) this.out.push(44);
        this.marker(true, dropped);
      }
      if (tr) { Object.assign(tr, { dropped, cap, extCap: ew.cap, shrunk, base }); this.trace.push(tr); }
    }

    markerValue(c) {
      let v;
      try { v = dec.decode(this.s.subarray(c.start, c.end)); } catch (e) { return 0; }
      const m = /^"(\d+) more…"$/.exec(v);
      if (m) { const n = +m[1]; if (n > 0 && n < 1e9) return n; }
      return 0;
    }
    foldedCount(c) { return this.markerValue(c) || 1; }
    isMarker(isObj, c) { return (!isObj || this.key(c) === '_') && this.markerValue(c) > 0; }
  }

  // the total length of the top-level object's extended values; 0 if s is not an object
  function extValueBytes(s) {
    const p = new Renderer(s);
    const start = p.skipWS(0);
    if (start === s.length || s[start] !== 123) return 0;
    let n = 0;
    p.eachChild(start, p.skip(start), c => { if (EXT_KEYS.has(p.key(c))) n += c.end - c.start; });
    return n;
  }

  // shortenJSON renders s (valid JSON bytes) within lim. It throws on malformed input.
  function shortenJSON(s, lim, trace) {
    lim = limitsOf(lim);
    const pre = PREFIX.concat([44]);
    if (s.length <= lim.base && !pre.every((b, i) => s[i] === b)) return s;
    const p = new Renderer(s, trace);
    const start = p.skipWS(0), end = p.skip(start);
    if (p.skipWS(end) !== s.length) throw new Error('shortenjson: trailing data after the top-level value');
    if (pre.every((b, i) => s[start + i] === b)) { // already shortened
      p.first = p.skipWS(start + pre.length);
      p.reshorten = true;
      const more = B('more…');
      for (let i = s.indexOf(more[0]); i >= 0 && i < s.length; i = s.indexOf(more[0], i + 1)) {
        if (more.every((b, k) => s[i + k] === b)) p.markers.push(i);
      }
    }
    const nl = s[s.length - 1] === 10 ? 1 : 0;
    const overhead = PREFIX.length + 2 + nl;
    const budget = lim.base - overhead;
    p.push(pre);
    if (s[start] === 123) {
      const n0 = p.out.length;
      p.renderTop(start, end, budget, lim.total - overhead);
      if (p.out.length === n0) p.out.pop(); // an empty object: drop the comma
    } else {
      p.push(VALUE_KEY);
      p.render(start, end, budget - VALUE_KEY.length);
    }
    p.out.push(125);
    if (nl) p.out.push(10);
    return Uint8Array.from(p.out);
  }

  function valid(bytes) {
    try { JSON.parse(dec.decode(bytes)); return true; } catch (e) { return false; }
  }

  // the JSON-escaped length of a string, without quotes
  const encodedLen = str => enc.encode(JSON.stringify(str)).length - 2;
  function cutUTF8(b, n) {
    if (b.length <= n) return b;
    while (n > 0 && !runeStart(b[n])) n--;
    return b.subarray(0, n);
  }
  function cutEncoded(b, n) {
    let m = n;
    for (let r = 0; r < 4; r++) {
      const c = cutUTF8(b, m), e = encodedLen(dec.decode(c));
      if (e <= n) return c;
      m = Math.min(m - 1, Math.floor(c.length * n / e));
    }
    return cutUTF8(b, Math.floor(n / 6));
  }
  function errorLog(s, msg) {
    let sample;
    try { sample = dec.decode(cutEncoded(s, SAMPLE)); } catch (e) { sample = ''; }
    const sampled = enc.encode(sample).length;
    if (s.length > sampled) sample += ` …${s.length - sampled} more…`;
    return JSON.stringify({ level: 'error', ts: +(Date.now() / 1000).toFixed(3), msg, stacktrace: '(the stack, at most 4000 bytes)', original_length: s.length, sample });
  }

  // shortenTo: the public entry, ShortenJSONTo in Go. lim is a number (base = total) or { base, total }.
  // Returns { out, extra }: the line to write, and an extra error line (or '').
  function shortenTo(s, lim, trace) {
    lim = limitsOf(lim);
    // an already-shortened line stands for its original, so it is always rendered again
    const reshorten = PREFIX.length < s.length && PREFIX.every((b, i) => s[i] === b) && s[PREFIX.length] === 44;
    if (s.length <= lim.base && !reshorten) return { out: s, extra: '' };
    try {
      if (!valid(s)) return { out: s, extra: errorLog(s, '❌ log shorten: original log is invalid json') };
      if (!reshorten && s.length <= lim.total && s.length - extValueBytes(s) <= lim.base) return { out: s, extra: '' };
      const out = shortenJSON(s, lim, trace);
      if (!valid(out)) return { out: s, extra: errorLog(s, '❌ log shorten: produced invalid json') };
      return { out, extra: '' };
    } catch (e) {
      return { out: s, extra: errorLog(s, '❌ log shorten panic: ' + e.message) };
    }
  }

  return {
    shortenTo, shortenJSON, waterfill, fill, rankIndex, PICK_RATIO, fieldTier, markerCost, valid, extValueBytes, Renderer,
    MIN_CAP, MIN_LIMIT, P0_MAX, TIER_NAMES, EXT_KEYS, P0, P1, P2,
    bytes: s => enc.encode(s), text: b => new TextDecoder().decode(b),
  };
})();

if (typeof module !== 'undefined') module.exports = SJ;
