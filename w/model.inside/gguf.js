// gguf.js: header-only GGUF reader for the X-ray (llama.cpp / Ollama / LM Studio files).
// Reads the file incrementally through growing slice() windows; never reads tensor data.
// Block and type sizes: ggml.h enum + sizeof(block_*) from ggml-common.h, llama.cpp master 01d5774 (compiled and printed).
(function (MI) {
  // id: [name, elements per block, bytes per block]
  const GGML = {
    0: ['F32', 1, 4], 1: ['F16', 1, 2], 2: ['Q4_0', 32, 18], 3: ['Q4_1', 32, 20], 6: ['Q5_0', 32, 22], 7: ['Q5_1', 32, 24],
    8: ['Q8_0', 32, 34], 9: ['Q8_1', 32, 36], 10: ['Q2_K', 256, 84], 11: ['Q3_K', 256, 110], 12: ['Q4_K', 256, 144],
    13: ['Q5_K', 256, 176], 14: ['Q6_K', 256, 210], 15: ['Q8_K', 256, 292], 16: ['IQ2_XXS', 256, 66], 17: ['IQ2_XS', 256, 74],
    18: ['IQ3_XXS', 256, 98], 19: ['IQ1_S', 256, 50], 20: ['IQ4_NL', 32, 18], 21: ['IQ3_S', 256, 110], 22: ['IQ2_S', 256, 82],
    23: ['IQ4_XS', 256, 136], 24: ['I8', 1, 1], 25: ['I16', 1, 2], 26: ['I32', 1, 4], 27: ['I64', 1, 8], 28: ['F64', 1, 8],
    29: ['IQ1_M', 256, 56], 30: ['BF16', 1, 2], 34: ['TQ1_0', 256, 54], 35: ['TQ2_0', 256, 66], 39: ['MXFP4', 32, 17],
    40: ['NVFP4', 64, 36], 41: ['Q1_0', 128, 18], 42: ['Q2_0', 64, 18], 43: ['F8_E4M3', 1, 1],
  };
  const ARRAY_KEEP = 8; // big arrays (a tokenizer's 150K tokens) keep only their first few items

  class FormatError extends Error {}

  // A cursor over a Blob that fetches more bytes on demand, doubling its window.
  function cursor(blob) {
    let buf = new Uint8Array(0), dv = new DataView(buf.buffer), base = 0, pos = 0, win = 1 << 20;
    async function need(n) {
      if (pos + n <= base + buf.length) return;
      if (pos + n > blob.size) throw new FormatError('the file ends inside its header: is it truncated?');
      while (win < pos + n - base) win *= 2;
      // keep the unread tail, read a fresh window from pos
      base = pos;
      buf = new Uint8Array(await blob.slice(base, Math.min(blob.size, base + Math.max(win, n))).arrayBuffer());
      dv = new DataView(buf.buffer);
      if (buf.length < n) throw new FormatError('the file ends inside its header');
      win = Math.min(win * 2, 64 << 20);
    }
    const o = () => pos - base;
    return {
      get pos() { return pos; },
      async u8() { await need(1); const v = dv.getUint8(o()); pos += 1; return v; },
      async i8() { await need(1); const v = dv.getInt8(o()); pos += 1; return v; },
      async u16() { await need(2); const v = dv.getUint16(o(), true); pos += 2; return v; },
      async i16() { await need(2); const v = dv.getInt16(o(), true); pos += 2; return v; },
      async u32() { await need(4); const v = dv.getUint32(o(), true); pos += 4; return v; },
      async i32() { await need(4); const v = dv.getInt32(o(), true); pos += 4; return v; },
      async f32() { await need(4); const v = dv.getFloat32(o(), true); pos += 4; return v; },
      async f64() { await need(8); const v = dv.getFloat64(o(), true); pos += 8; return v; },
      async u64() { await need(8); const v = dv.getBigUint64(o(), true); pos += 8; return v; },
      async i64() { await need(8); const v = dv.getBigInt64(o(), true); pos += 8; return v; },
      async str() {
        const n = Number(await this.u64());
        if (n > 1 << 26) throw new FormatError('a string in the header claims ' + n + ' bytes: the file looks corrupt');
        await need(n);
        const s = new TextDecoder().decode(buf.subarray(o(), o() + n));
        pos += n;
        return s;
      },
    };
  }

  const big = (b) => (b <= BigInt(Number.MAX_SAFE_INTEGER) ? Number(b) : b.toString());

  async function value(c, type, depth) {
    switch (type) {
      case 0: return c.u8(); case 1: return c.i8(); case 2: return c.u16(); case 3: return c.i16();
      case 4: return c.u32(); case 5: return c.i32(); case 6: return c.f32(); case 7: return (await c.u8()) !== 0;
      case 8: return c.str(); case 10: return big(await c.u64()); case 11: return big(await c.i64()); case 12: return c.f64();
      case 9: {
        if (depth > 3) throw new FormatError('arrays nested too deeply: the file looks corrupt');
        const t = await c.u32(), n = Number(await c.u64());
        const items = [];
        for (let i = 0; i < n; i++) { const v = await value(c, t, depth + 1); if (i < ARRAY_KEEP) items.push(v); }
        return n <= ARRAY_KEEP ? items : { array: true, count: n, head: items };
      }
      default: throw new FormatError('unknown metadata value type ' + type + ': the file looks corrupt or uses a newer GGUF');
    }
  }

  async function readHeader(blob) {
    const c = cursor(blob);
    if (blob.size < 24) throw new FormatError('the file is too short to be a GGUF');
    const magic = String.fromCharCode(await c.u8(), await c.u8(), await c.u8(), await c.u8());
    if (magic !== 'GGUF') throw new FormatError('the file does not start with "GGUF" (it starts with "' + magic.replace(/[^\x20-\x7e]/g, '?') + '")');
    const version = await c.u32();
    if (version !== 2 && version !== 3) throw new FormatError('GGUF version ' + version + ' is not supported (only 2 and 3)');
    const nT = Number(await c.u64()), nKV = Number(await c.u64());
    if (nT > 1e6 || nKV > 1e6) throw new FormatError('the header claims ' + nT + ' tensors and ' + nKV + ' metadata entries: the file looks corrupt');
    const metadata = {};
    for (let i = 0; i < nKV; i++) {
      const key = await c.str(), type = await c.u32();
      metadata[key] = await value(c, type, 0);
    }
    const tensors = [], warnings = [];
    for (let i = 0; i < nT; i++) {
      const name = await c.str(), nd = await c.u32();
      if (nd > 8) throw new FormatError('tensor "' + name + '" claims ' + nd + ' dimensions: the file looks corrupt');
      const ne = [];
      for (let k = 0; k < nd; k++) ne.push(Number(await c.u64()));
      const typeId = await c.u32(), offset = Number(await c.u64());
      const tt = GGML[typeId], elements = ne.reduce((a, b) => a * b, 1);
      let bytes = null, dtype = 'type ' + typeId;
      if (tt) {
        dtype = tt[0];
        if (ne[0] % tt[1] !== 0) warnings.push('tensor "' + name + '": row length ' + ne[0] + ' is not a multiple of the ' + dtype + ' block size ' + tt[1]);
        bytes = (elements / tt[1]) * tt[2];
      } else warnings.push('tensor "' + name + '" uses unknown type ' + typeId + ', so its size is not counted');
      // ggml lists dims innermost first (ne[0] = row length); show them row-major like PyTorch: [rows, cols]
      tensors.push({ name, dtype, typeId, shape: ne.slice().reverse(), elements, bytes, offset });
    }
    const align = Number(metadata['general.alignment'] || 32);
    const dataStart = Math.ceil(c.pos / align) * align;
    // check offsets against each other and the file size
    const sorted = tensors.filter((t) => t.bytes != null).sort((a, b) => a.offset - b.offset);
    let dataBytes = 0;
    for (const t of sorted) dataBytes = Math.max(dataBytes, t.offset + t.bytes);
    if (dataStart + dataBytes > blob.size)
      throw new FormatError('the header describes ' + (dataStart + dataBytes) + ' bytes but the file has ' + blob.size + ': is it truncated, or one part of a split GGUF?');
    return { format: 'gguf', version, headerLen: c.pos, dataStart, dataBytes, fileSize: blob.size, metadata, tensors, warnings };
  }

  MI.gguf = { GGML, readHeader, FormatError };
})(globalThis.MI = globalThis.MI || {});
