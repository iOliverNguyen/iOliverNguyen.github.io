// kit.js: tiny seeded-random helpers. No DOM, no page state.
(function (TG) {
  // mulberry32: returns a function giving floats in [0, 1)
  TG.rng = function (seed) {
    let a = seed >>> 0;
    return function () {
      a = (a + 0x6d2b79f5) >>> 0;
      let t = a;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  };

  // standard normal via Box-Muller
  TG.gauss = function (r) {
    const u = 1 - r(); // (0, 1]
    const v = r();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
  };

  // integer in [0, n)
  TG.randInt = function (r, n) {
    return Math.floor(r() * n);
  };
})(globalThis.TG = globalThis.TG || {});
