// Style judge: add-0.1 smoothed character-trigram naive Bayes over '^^'+name+'$'.
// Standalone (no DOM, no TG.DATA). Mirrors judge() in _ref/ref.py.
(function (TG) {
  var ALPHA = 0.1;

  function grams(name) {
    var c = Array.from('^^' + name + '$'), out = [];
    for (var i = 0; i + 3 <= c.length; i++) out.push(c[i] + c[i + 1] + c[i + 2]);
    return out;
  }

  // namesByType[i] = training names of type i
  function build(namesByType) {
    var counts = namesByType.map(function (names) {
      var m = new Map();
      names.forEach(function (n) { grams(n).forEach(function (g) { m.set(g, (m.get(g) || 0) + 1); }); });
      return m;
    });
    var vocab = new Set();
    counts.forEach(function (m) { m.forEach(function (_, g) { vocab.add(g); }); });
    var nv = vocab.size;
    // precomputed per-type log tables: logp[g] for seen trigrams, logUnseen otherwise
    var tables = counts.map(function (m) {
      var tot = 0, logp = new Map();
      m.forEach(function (c) { tot += c; });
      var denom = tot + ALPHA * nv;
      m.forEach(function (c, g) { logp.set(g, Math.log((c + ALPHA) / denom)); });
      return { logp: logp, unseen: Math.log(ALPHA / denom) };
    });

    function classify(name) {
      var gs = grams(name), best = -Infinity, bi = 0;
      for (var e = 0; e < tables.length; e++) {
        var t = tables[e], s = 0;
        for (var k = 0; k < gs.length; k++) {
          var v = t.logp.get(gs[k]);
          s += v === undefined ? t.unseen : v;
        }
        if (s > best) { best = s; bi = e; }
      }
      return bi;
    }

    // samples[i] = generated names for prompted type i
    function styleMatch(samples) {
      var perType = samples.map(function (list, i) {
        var n = 0, ok = 0;
        list.forEach(function (name) {
          if (!name) return;
          n++;
          if (classify(name) === i) ok++;
        });
        return n ? ok / n : 0;
      });
      var overall = perType.length ? perType.reduce(function (a, b) { return a + b; }, 0) / perType.length : 0;
      return { perType: perType, overall: overall };
    }

    return { classify: classify, styleMatch: styleMatch };
  }

  TG.judge = { build: build };
})(globalThis.TG = globalThis.TG || {});
