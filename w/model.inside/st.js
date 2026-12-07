// st.js: header-only .safetensors reader for the X-ray. Works on a File/Blob via slice(), never reads tensor data.
// Unlike tiny.gpt's TG.st (which decodes tiny models fully), this accepts every dtype and copies nothing.
// Classic script: attaches to the global MI, runs in the browser and in node vm.
(function (MI) {
  // bytes per element for every dtype the safetensors format defines
  const DTYPE = {
    F64: 8, F32: 4, F16: 2, BF16: 2, F8_E4M3: 1, F8_E5M2: 1, F8_E8M0: 1, F6_E2M3: 0.75, F6_E3M2: 0.75, F4: 0.5,
    I64: 8, I32: 4, I16: 2, I8: 1, U64: 8, U32: 4, U16: 2, U8: 1, BOOL: 1, C64: 8,
  };
  const MAX_HEADER = 100 * 1024 * 1024; // the format's own limit

  const prod = (s) => s.reduce((a, b) => a * b, 1);

  class FormatError extends Error {}

  // Parse the JSON header text (already split off). fileSize lets us check the data section's length.
  function parseHeader(json, headerLen, fileSize) {
    let h;
    try { h = JSON.parse(json); } catch (e) { throw new FormatError('the header is not valid JSON (' + e.message + '): this may not be a .safetensors file'); }
    if (!h || typeof h !== 'object' || Array.isArray(h)) throw new FormatError('the header should be a JSON object of tensors');
    const metadata = h.__metadata__ || {};
    const tensors = [], warnings = [];
    for (const name of Object.keys(h)) {
      if (name === '__metadata__') continue;
      const t = h[name];
      if (!t || !Array.isArray(t.shape) || !Array.isArray(t.data_offsets) || typeof t.dtype !== 'string')
        throw new FormatError('tensor "' + name + '" is missing dtype, shape or data_offsets');
      const [start, end] = t.data_offsets, n = prod(t.shape), size = DTYPE[t.dtype];
      if (size === undefined) warnings.push('tensor "' + name + '" has an unknown dtype ' + t.dtype);
      else if (Math.ceil(n * size) !== end - start)
        throw new FormatError('tensor "' + name + '" should take ' + Math.ceil(n * size) + ' bytes (' + t.dtype + ' × [' + t.shape + ']) but its offsets span ' + (end - start));
      tensors.push({ name, dtype: t.dtype, shape: t.shape.slice(), elements: n, bytes: end - start, start, end });
    }
    // offsets must tile the data section with no gaps or overlaps
    const byStart = tensors.slice().sort((a, b) => a.start - b.start);
    let at = 0;
    for (const t of byStart) {
      if (t.start !== at) throw new FormatError('tensor "' + t.name + '" starts at byte ' + t.start + ' of the data, expected ' + at + ' (gap or overlap)');
      at = t.end;
    }
    const dataStart = 8 + headerLen;
    if (fileSize != null && dataStart + at !== fileSize) {
      if (dataStart + at > fileSize) throw new FormatError('the header describes ' + at + ' bytes of data but the file ends after ' + (fileSize - dataStart) + ': is the file truncated?');
      warnings.push((fileSize - dataStart - at) + ' extra bytes after the last tensor');
    }
    return { format: 'safetensors', headerLen, dataStart, dataBytes: at, fileSize: fileSize == null ? dataStart + at : fileSize, metadata, tensors, warnings };
  }

  // bytes: Uint8Array holding at least the first 8 + N bytes of the file
  function parseBytes(bytes, fileSize) {
    if (bytes.length < 8) throw new FormatError('the file is shorter than 8 bytes');
    const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    const n = Number(dv.getBigUint64(0, true));
    if (n > MAX_HEADER) throw new FormatError('the first 8 bytes say the header is ' + n + ' bytes long, over the 100 MB limit: this is probably not a .safetensors file');
    if (bytes.length < 8 + n) throw new FormatError('the file ends inside its header');
    const json = new TextDecoder().decode(bytes.subarray(8, 8 + n));
    return parseHeader(json, n, fileSize);
  }

  async function sliceBytes(blob, a, b) { return new Uint8Array(await blob.slice(a, b).arrayBuffer()); }

  // Read only the header of a File/Blob: 8 bytes, then N bytes. Returns the same shape as parseBytes.
  async function readHeader(blob) {
    if (blob.size < 8) throw new FormatError('the file is shorter than 8 bytes');
    const first = await sliceBytes(blob, 0, 8);
    const n = Number(new DataView(first.buffer).getBigUint64(0, true));
    if (n > MAX_HEADER) throw new FormatError('the first 8 bytes say the header is ' + n + ' bytes long, over the 100 MB limit: this is probably not a .safetensors file');
    if (8 + n > blob.size) throw new FormatError('the file ends inside its header: is it truncated?');
    const json = new TextDecoder().decode(await sliceBytes(blob, 8, 8 + n));
    return parseHeader(json, n, blob.size);
  }

  // Sharded models: model.safetensors.index.json maps tensor name -> shard file name.
  function parseIndex(json) {
    let j;
    try { j = JSON.parse(json); } catch (e) { throw new FormatError('the index file is not valid JSON'); }
    if (!j || typeof j.weight_map !== 'object') throw new FormatError('the index file has no weight_map');
    return { weightMap: j.weight_map, metadata: j.metadata || {} };
  }

  // Merge several parsed shards (each with .file) into one model; index is optional.
  function mergeShards(parsed, index) {
    const tensors = [], warnings = [];
    let fileSize = 0;
    for (const p of parsed) {
      fileSize += p.fileSize;
      for (const t of p.tensors) tensors.push(Object.assign({ shard: p.file }, t));
      warnings.push(...p.warnings.map((w) => p.file + ': ' + w));
    }
    if (index) {
      const have = new Set(tensors.map((t) => t.name));
      const missing = Object.keys(index.weightMap).filter((n) => !have.has(n));
      const shards = [...new Set(missing.map((n) => index.weightMap[n]))];
      if (missing.length) warnings.push(missing.length + ' tensors are in shards you did not drop: ' + shards.join(', '));
    }
    return { format: 'safetensors', shards: parsed.map((p) => p.file), fileSize, metadata: parsed[0] ? parsed[0].metadata : {}, tensors, warnings };
  }

  // Gate for a whole file a reader opens to RUN (Demo 3), before tiny.gpt's decoder sees it: that decoder trusts offsets,
  // stores tensors by name in a plain object and knows only F32/F16/I32. Throws a FormatError naming the problem.
  const RUNNABLE = { F32: 1, F16: 1, I32: 1 };
  const UNSAFE_NAME = new Set(['__proto__', 'constructor', 'prototype']);
  function checkRunnable(bytes) {
    const h = parseBytes(bytes, bytes.length);   // offsets tile the data section and fit inside the file
    for (const t of h.tensors) {
      if (UNSAFE_NAME.has(t.name)) throw new FormatError('it has a tensor named "' + t.name + '", which is not a tensor name a model would use');
      if (!RUNNABLE[t.dtype]) throw new FormatError('tensor "' + t.name + '" is stored as ' + t.dtype + ', and tiny.gpt models use F32 or F16. Was this file saved by tiny.gpt? (The X-ray below can read any .safetensors file.)');
    }
    return h;
  }

  MI.st = { DTYPE, parseBytes, readHeader, parseIndex, mergeShards, checkRunnable, FormatError };
})(globalThis.MI = globalThis.MI || {});
