// safetensors reader/writer (F32, F16, I32). No DOM, no page state: loaded standalone.
(function (TG) {
  'use strict';
  var SIZE = { F32: 4, F16: 2, I32: 4 };
  var f32 = new Float32Array(1), u32 = new Uint32Array(f32.buffer);

  function f16ToF32(h) {
    var s = (h & 0x8000) ? -1 : 1, e = (h >> 10) & 31, m = h & 1023;
    if (e === 0) return s * m * Math.pow(2, -24);
    if (e === 31) return m ? NaN : s * Infinity;
    return s * (1 + m / 1024) * Math.pow(2, e - 15);
  }

  // float32 -> half bits, round-to-nearest-even
  function f32ToF16(x) {
    f32[0] = x;
    var b = u32[0], sign = (b >>> 16) & 0x8000, e = (b >>> 23) & 255, m = b & 0x7fffff;
    if (e === 255) return sign | 0x7c00 | (m ? 0x200 : 0);
    var he = e - 127 + 15;
    if (he >= 31) return sign | 0x7c00;
    if (he <= 0) {
      if (he < -10) return sign;
      m |= 0x800000;
      var shift = 14 - he, half = 1 << (shift - 1), r = m >>> shift, rem = m & ((1 << shift) - 1);
      if (rem > half || (rem === half && (r & 1))) r++;
      return sign | r;
    }
    var r2 = m >>> 13, rem2 = m & 0x1fff;
    var out = (he << 10) | r2;
    if (rem2 > 0x1000 || (rem2 === 0x1000 && (out & 1))) out++; // carry may bump exponent / to inf: correct
    return sign | out;
  }

  function prod(shape) { var n = 1; for (var i = 0; i < shape.length; i++) n *= shape[i]; return n; }

  function encode(tensors, metadata, opts) {
    var wantF16 = !!(opts && opts.dtype === 'F16');
    var names = Object.keys(tensors), header = {}, parts = [], off = 0;
    names.forEach(function (name) {
      var t = tensors[name], isInt = Object.prototype.toString.call(t.data) === '[object Int32Array]'; // realm-safe
      var dtype = isInt ? 'I32' : (wantF16 ? 'F16' : 'F32');
      var n = t.data.length, bytes = new Uint8Array(n * SIZE[dtype]);
      var dv = new DataView(bytes.buffer);
      for (var i = 0; i < n; i++) {
        if (dtype === 'F16') dv.setUint16(i * 2, f32ToF16(t.data[i]), true);
        else if (dtype === 'I32') dv.setInt32(i * 4, t.data[i], true);
        else dv.setFloat32(i * 4, t.data[i], true);
      }
      header[name] = { dtype: dtype, shape: Array.prototype.slice.call(t.shape), data_offsets: [off, off + bytes.length] };
      off += bytes.length;
      parts.push(bytes);
    });
    header.__metadata__ = metadata || {};
    var json = JSON.stringify(header);
    while (json.length % 8) json += ' ';
    var hb = new TextEncoder().encode(json); // ASCII padding keeps length multiple of 8
    var pad = (8 - (hb.length % 8)) % 8;
    var jb = new Uint8Array(hb.length + pad); jb.fill(32); jb.set(hb);
    var out = new Uint8Array(8 + jb.length + off);
    new DataView(out.buffer).setBigUint64(0, BigInt(jb.length), true);
    out.set(jb, 8);
    var p = 8 + jb.length;
    parts.forEach(function (b) { out.set(b, p); p += b.length; });
    return out;
  }

  function decode(bytes) {
    if (bytes.length < 8) throw new Error('safetensors: file is shorter than 8 bytes');
    var dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    var n = Number(dv.getBigUint64(0, true));
    if (n > bytes.length - 8) throw new Error('safetensors: header length ' + n + ' runs past the end of the file (' + bytes.length + ' bytes)');
    var header;
    try { header = JSON.parse(new TextDecoder().decode(bytes.subarray(8, 8 + n))); }
    catch (e) { throw new Error('safetensors: header is invalid JSON (' + e.message + ')'); }
    if (!header || typeof header !== 'object' || Array.isArray(header)) throw new Error('safetensors: header is not a JSON object');
    var base = 8 + n, dataLen = bytes.length - base, tensors = {}, metadata = {};
    Object.keys(header).forEach(function (name) {
      var e = header[name];
      if (name === '__metadata__') { metadata = e || {}; return; }
      if (!e || typeof e !== 'object') throw new Error('safetensors: tensor "' + name + '" has a malformed entry');
      if (!SIZE[e.dtype]) throw new Error('safetensors: tensor "' + name + '" has unknown dtype "' + e.dtype + '"');
      if (!Array.isArray(e.shape)) throw new Error('safetensors: tensor "' + name + '" has no shape');
      var o = e.data_offsets;
      if (!Array.isArray(o) || o.length !== 2 || !(o[0] >= 0) || !(o[1] >= o[0]) || o[1] > dataLen)
        throw new Error('safetensors: tensor "' + name + '" data_offsets ' + JSON.stringify(o) + ' are outside the data section (' + dataLen + ' bytes)');
      var count = prod(e.shape);
      if (o[1] - o[0] !== count * SIZE[e.dtype])
        throw new Error('safetensors: tensor "' + name + '" byte length ' + (o[1] - o[0]) + ' does not match shape [' + e.shape + '] x ' + e.dtype + ' (' + count * SIZE[e.dtype] + ')');
      var d = new DataView(bytes.buffer, bytes.byteOffset + base + o[0], o[1] - o[0]); // alignment-safe reads
      var data;
      if (e.dtype === 'I32') { data = new Int32Array(count); for (var i = 0; i < count; i++) data[i] = d.getInt32(i * 4, true); }
      else if (e.dtype === 'F32') { data = new Float32Array(count); for (var j = 0; j < count; j++) data[j] = d.getFloat32(j * 4, true); }
      else { data = new Float32Array(count); for (var k = 0; k < count; k++) data[k] = f16ToF32(d.getUint16(k * 2, true)); }
      tensors[name] = { shape: e.shape.slice(), dtype: e.dtype === 'F16' ? 'F32' : e.dtype, data: data };
    });
    return { tensors: tensors, metadata: metadata };
  }

  function toB64(bytes) {
    var s = '';
    for (var i = 0; i < bytes.length; i += 8192) s += String.fromCharCode.apply(null, bytes.subarray(i, i + 8192));
    return btoa(s);
  }
  function fromB64(str) {
    var s = atob(str), out = new Uint8Array(s.length);
    for (var i = 0; i < s.length; i++) out[i] = s.charCodeAt(i);
    return out;
  }

  TG.st = { encode: encode, decode: decode, toB64: toB64, fromB64: fromB64 };
})(globalThis.TG = globalThis.TG || {});
