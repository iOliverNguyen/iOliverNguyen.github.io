// init.js: load the model, fill the model chips and the comparison table, typeset static math.
(() => {
  $$('.mchip').forEach(modelChip);
  try {
    APP.loadPretrained();
  } catch (e) {
    $$('.mchip').forEach(h => { h.innerHTML = `<span class="err">could not load the model: ${esc(e.message)}</span>`; });
    console.warn(e);
  }
  bigTable();
  const go = () => window.renderMathInElement && window.renderMathInElement(document.body, {
    delimiters: [{ left: '$$', right: '$$', display: true }, { left: '\\(', right: '\\)', display: false }],
    ignoredTags: ['script', 'noscript', 'style', 'textarea', 'pre', 'code'], throwOnError: false,
  });
  go();
  fitMathSoon();
})();
