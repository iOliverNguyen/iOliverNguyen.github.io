// demos/download.js: §14, "Download your model". Saves the active model (pretrained or yours) as
// tiny-gpt-<kind>.safetensors, F32, DESIGN §7.3, written by TG.modelFile (state.js). Works from file:// and
// without WebGPU (then only the pretrained model exists). The ▦ drawer shows the file's header.
(function (TG) {
  'use strict';
  const { $, int, esc, modelChip, matUpdater } = TG.ui;
  const root = $('#download');
  if (!root) return;
  const btn = $('#dl-save'), statusEl = $('#dl-status');
  modelChip($('#dl-model'));

  const kb = (n) => (n / 1024).toFixed(0) + ' KB';
  const headerOf = (bytes) => {
    const n = Number(new DataView(bytes.buffer, bytes.byteOffset).getBigUint64(0, true));
    return { n, json: JSON.parse(new TextDecoder().decode(bytes.subarray(8, 8 + n))) };
  };

  let file = null, err = null; // the active model's file, rebuilt on every model change
  function build() {
    try { file = TG.modelFile(); err = null; } catch (e) { file = null; err = e; }
  }
  function paint(saved) {
    btn.disabled = !file;
    if (!file) {
      statusEl.textContent = "This model can't be saved: " + (err ? err.message : 'no model loaded') + '.';
      statusEl.classList.add('warn');
      return;
    }
    statusEl.classList.remove('warn');
    const md = headerOf(file.bytes).json.__metadata__;
    statusEl.textContent = (saved ? 'saved ' : '') + file.name + ' · ' + kb(file.bytes.length) + ' · F32 · ' +
      int(+md.steps) + ' steps, seed ' + md.seed + ', val loss ' + md.val_loss;
  }

  btn.addEventListener('click', () => {
    build();
    if (!file) { paint(); return; }
    const url = URL.createObjectURL(new Blob([file.bytes], { type: 'application/octet-stream' }));
    const a = document.createElement('a');
    a.href = url; a.download = file.name; a.hidden = true;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000); // after the browser has started the download
    paint(true);
  });

  // ---- ▦ Numbers: the header of the file you'd get ----
  const matUp = matUpdater('download', () => {
    if (!file) return '<p class="small">No file to show.</p>';
    const { n, json } = headerOf(file.bytes);
    const names = Object.keys(json).filter((k) => k !== '__metadata__');
    let h = `<p class="small">The first 8 bytes say the header is ${int(n)} bytes of JSON. Then come ${names.length} tensors, ` +
      `${int(file.bytes.length - 8 - n)} bytes of raw little-endian float32 numbers, in this order:</p>`;
    h += '<div class="tablewrap"><table class="ovtable dlhead"><tr><th>tensor</th><th>dtype</th><th>shape</th><th>bytes, after the header</th></tr>';
    for (const k of names) {
      const e = json[k];
      h += `<tr><td><code>${esc(k)}</code></td><td>${e.dtype}</td><td>[${e.shape.join(', ')}]</td><td>${int(e.data_offsets[0])} … ${int(e.data_offsets[1])}</td></tr>`;
    }
    h += '</table></div><p class="small">And <code>__metadata__</code>, all strings:</p><div class="tablewrap"><table class="ovtable dlhead">';
    for (const [k, v] of Object.entries(json.__metadata__)) {
      const s = v.length > 90 ? v.slice(0, 90) + '…' : v;
      h += `<tr><td><code>${esc(k)}</code></td><td>${esc(s)}</td></tr>`;
    }
    return h + '</table></div>';
  });

  TG.onModel(() => { build(); paint(); matUp(); });
  build(); paint();
})(globalThis.TG = globalThis.TG || {});
