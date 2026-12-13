// init.js: typeset the static math once the page has loaded.
(() => {
  const go = () => window.renderMathInElement && window.renderMathInElement(document.body, {
    delimiters: [{ left: '$$', right: '$$', display: true }, { left: '\\(', right: '\\)', display: false }],
    ignoredTags: ['script', 'noscript', 'style', 'textarea', 'pre', 'code'], throwOnError: false,
  });
  go();
  fitMathSoon();
})();
