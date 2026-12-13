// WebGL2 renderer for the "paper sheet": a grid mesh whose vertex positions the app sets each frame,
// shaded like paper (fibres, grid lines, crease lines, answer tint) and lit from derivatives, plus
// data points (shaded discs), lines (axes, cube) and a translucent slicing plane.

const SHEET_VS = `#version 300 es
in vec3 aPos; in vec2 aUV; in float aOut; in vec4 aCrease;
uniform mat4 uMVP;
out vec3 vPos; out vec2 vUV; out float vOut; out vec4 vCrease;
void main() { vPos = aPos; vUV = aUV; vOut = aOut; vCrease = aCrease; gl_Position = uMVP * vec4(aPos, 1.0); }`;

const SHEET_FS = `#version 300 es
precision highp float;
in vec3 vPos; in vec2 vUV; in float vOut; in vec4 vCrease;
uniform vec3 uLight, uEye; uniform float uPaint; uniform vec4 uCreaseOn;
out vec4 frag;
float hash(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
float noise(vec2 p) {
  vec2 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f);
  return mix(mix(hash(i), hash(i + vec2(1, 0)), f.x), mix(hash(i + vec2(0, 1)), hash(i + vec2(1, 1)), f.x), f.y);
}
// anti-aliased line where v == 0, about w pixels wide
float line0(float v, float w) { float d = fwidth(v); return 1.0 - smoothstep(w * d, (w + 1.0) * d, abs(v)); }
float grid(vec2 uv, float s, float w) {
  vec2 g = abs(fract(uv / s - 0.5) - 0.5) * s, d = fwidth(uv);
  vec2 l = 1.0 - smoothstep(d * w, d * (w + 1.0), g);
  return max(l.x, l.y);
}
void main() {
  vec3 n = normalize(cross(dFdx(vPos), dFdy(vPos)));
  vec3 V = normalize(uEye - vPos);
  if (dot(n, V) < 0.0) n = -n;
  vec3 col = gl_FrontFacing ? vec3(0.972, 0.952, 0.918) : vec3(0.900, 0.912, 0.920);
  col *= 0.965 + 0.06 * (0.6 * noise(vUV * 38.0) + 0.4 * noise(vUV * 170.0));
  vec3 red = vec3(0.80, 0.165, 0.255), teal = vec3(0.337, 0.486, 0.467);
  col = mix(col, mix(teal, red, smoothstep(-0.6, 0.6, vOut)), 0.26 * uPaint);
  col = mix(col, vec3(0.50, 0.45, 0.42), 0.22 * grid(vUV, 0.25, 0.5) + 0.38 * grid(vUV, 1.0, 0.9));
  float c = 0.0;
  for (int i = 0; i < 4; i++) c = max(c, uCreaseOn[i] * line0(vCrease[i], 0.9));
  col = mix(col, vec3(0.20, 0.22, 0.24), 0.7 * c);
  col = mix(col, vec3(0.13, 0.15, 0.16), uPaint * line0(vOut, 1.4));
  vec3 L = normalize(uLight), H = normalize(L + V);
  float diff = 0.5 + 0.5 * dot(n, L), fill = max(dot(n, normalize(vec3(-0.5, 0.4, 0.6))), 0.0);
  float spec = pow(max(dot(n, H), 0.0), 48.0) * 0.10;
  frag = vec4(col * (0.50 + 0.48 * diff * diff + 0.10 * fill) + spec, 1.0);
}`;

const PT_VS = `#version 300 es
in vec3 aPos; in float aLab;
uniform mat4 uMVP; uniform float uSize;
out float vLab;
void main() { vLab = aLab; gl_Position = uMVP * vec4(aPos, 1.0); gl_Position.z -= 0.004 * gl_Position.w; gl_PointSize = uSize; }`;
const PT_FS = `#version 300 es
precision highp float;
in float vLab; out vec4 frag;
void main() {
  vec2 q = gl_PointCoord * 2.0 - 1.0; float r = dot(q, q);
  if (r > 1.0) discard;
  vec3 c = mix(vec3(0.337, 0.486, 0.467), vec3(0.80, 0.165, 0.255), vLab);
  c *= 0.78 + 0.38 * sqrt(1.0 - r) - 0.2 * q.y;
  c = mix(c, vec3(0.13, 0.15, 0.16), smoothstep(0.62, 0.8, r));
  frag = vec4(c, 1.0);
}`;

const FLAT_VS = `#version 300 es
in vec3 aPos; uniform mat4 uMVP;
void main() { gl_Position = uMVP * vec4(aPos, 1.0); }`;
const FLAT_FS = `#version 300 es
precision highp float; uniform vec4 uColor; out vec4 frag;
void main() { frag = uColor; }`;

// ---- tiny column-major mat4 helpers ----
const M4 = {
  persp(fovy, asp, n, f) {
    const t = 1 / Math.tan(fovy / 2), m = new Float32Array(16);
    m[0] = t / asp; m[5] = t; m[10] = (f + n) / (n - f); m[11] = -1; m[14] = 2 * f * n / (n - f);
    return m;
  },
  look(e, c, u) {
    const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    const cr = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
    const nr = a => { const l = Math.hypot(...a); return a.map(x => x / l); };
    const z = nr(sub(e, c)), x = nr(cr(u, z)), y = cr(z, x), d = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    return new Float32Array([x[0], y[0], z[0], 0, x[1], y[1], z[1], 0, x[2], y[2], z[2], 0, -d(x, e), -d(y, e), -d(z, e), 1]);
  },
  mul(a, b) {
    const m = new Float32Array(16);
    for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) {
      let s = 0; for (let k = 0; k < 4; k++) s += a[k * 4 + j] * b[i * 4 + k];
      m[i * 4 + j] = s;
    }
    return m;
  },
};

class SheetView {
  constructor(canvas, N) {
    const gl = canvas.getContext('webgl2', { antialias: true, alpha: false });
    if (!gl) throw new Error('WebGL2 is not available in this browser');
    this.gl = gl; this.canvas = canvas; this.N = N;
    const prog = (vs, fs) => {
      const p = gl.createProgram();
      for (const [type, src] of [[gl.VERTEX_SHADER, vs], [gl.FRAGMENT_SHADER, fs]]) {
        const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s);
        if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
        gl.attachShader(p, s);
      }
      gl.linkProgram(p);
      if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
      const u = {}, n = gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS);
      for (let i = 0; i < n; i++) { const nm = gl.getActiveUniform(p, i).name; u[nm] = gl.getUniformLocation(p, nm); }
      return { p, u, a: nm => gl.getAttribLocation(p, nm) };
    };
    this.sheet = prog(SHEET_VS, SHEET_FS); this.pts = prog(PT_VS, PT_FS); this.flat = prog(FLAT_VS, FLAT_FS);
    const NV = N * N;
    this.NV = NV;
    // sheet buffers
    this.vao = gl.createVertexArray(); gl.bindVertexArray(this.vao);
    const buf = (loc, size, data, usage) => {
      const b = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, b); gl.bufferData(gl.ARRAY_BUFFER, data, usage);
      gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc, size, gl.FLOAT, false, 0, 0); return b;
    };
    const S = this.sheet;
    this.bPos = buf(S.a('aPos'), 3, new Float32Array(NV * 3), gl.DYNAMIC_DRAW);
    this.uv = new Float32Array(NV * 2);
    buf(S.a('aUV'), 2, this.uv, gl.STATIC_DRAW); this.bUV = gl.getParameter(gl.ARRAY_BUFFER_BINDING);
    this.bOut = buf(S.a('aOut'), 1, new Float32Array(NV), gl.DYNAMIC_DRAW);
    this.bCrease = buf(S.a('aCrease'), 4, new Float32Array(NV * 4), gl.DYNAMIC_DRAW);
    const idx = new Uint32Array((N - 1) * (N - 1) * 6);
    let k = 0;
    for (let j = 0; j < N - 1; j++) for (let i = 0; i < N - 1; i++) {
      const a = j * N + i, b = a + 1, c = a + N, d = c + 1;
      idx.set([a, b, d, a, d, c], k); k += 6;
    }
    this.nIdx = k;
    const ib = gl.createBuffer(); gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ib); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, idx, gl.STATIC_DRAW);
    // points
    this.pvao = gl.createVertexArray(); gl.bindVertexArray(this.pvao);
    this.bPts = buf(this.pts.a('aPos'), 3, new Float32Array(3), gl.DYNAMIC_DRAW);
    this.bLab = buf(this.pts.a('aLab'), 1, new Float32Array(1), gl.DYNAMIC_DRAW);
    this.nPts = 0;
    // flat geometry (lines, plane)
    this.fvao = gl.createVertexArray(); gl.bindVertexArray(this.fvao);
    this.bFlat = buf(this.flat.a('aPos'), 3, new Float32Array(3), gl.DYNAMIC_DRAW);
    gl.bindVertexArray(null);
    this.cam = { yaw: -2.2, pitch: 0.62, dist: 6 };
  }
  setUV(uv) { const gl = this.gl; gl.bindBuffer(gl.ARRAY_BUFFER, this.bUV); gl.bufferData(gl.ARRAY_BUFFER, uv, gl.STATIC_DRAW); }
  setSheet(pos) { const gl = this.gl; gl.bindBuffer(gl.ARRAY_BUFFER, this.bPos); gl.bufferData(gl.ARRAY_BUFFER, pos, gl.DYNAMIC_DRAW); }
  setAttrs(out, crease) {
    const gl = this.gl;
    gl.bindBuffer(gl.ARRAY_BUFFER, this.bOut); gl.bufferData(gl.ARRAY_BUFFER, out, gl.DYNAMIC_DRAW);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.bCrease); gl.bufferData(gl.ARRAY_BUFFER, crease, gl.DYNAMIC_DRAW);
  }
  setPoints(pos, lab) {
    const gl = this.gl; this.nPts = lab.length;
    gl.bindBuffer(gl.ARRAY_BUFFER, this.bPts); gl.bufferData(gl.ARRAY_BUFFER, pos, gl.DYNAMIC_DRAW);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.bLab); gl.bufferData(gl.ARRAY_BUFFER, lab, gl.DYNAMIC_DRAW);
  }
  eye() {
    const { yaw, pitch, dist } = this.cam;
    return [dist * Math.cos(pitch) * Math.cos(yaw), dist * Math.cos(pitch) * Math.sin(yaw), dist * Math.sin(pitch)];
  }
  // opts: {paint, creaseOn[4], lines: [{pts: Float32Array (pairs), color: [r,g,b,a]}], plane: {pts (6 verts), color}}
  draw(opts) {
    const gl = this.gl, cv = this.canvas;
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const w = Math.round(cv.clientWidth * dpr), h = Math.round(cv.clientHeight * dpr);
    if (cv.width !== w || cv.height !== h) { cv.width = w; cv.height = h; }
    gl.viewport(0, 0, w, h);
    gl.clearColor(0.949, 0.941, 0.933, 1); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.enable(gl.DEPTH_TEST); gl.depthFunc(gl.LEQUAL); gl.disable(gl.CULL_FACE);
    const e = this.eye();
    const mvp = M4.mul(M4.persp(0.62, w / h, 0.1, 50), M4.look(e, [0, 0, 0], [0, 0, 1]));
    // sheet
    const S = this.sheet; gl.useProgram(S.p); gl.bindVertexArray(this.vao);
    gl.uniformMatrix4fv(S.u.uMVP, false, mvp);
    gl.uniform3f(S.u.uLight, 0.5, -0.8, 1.6); gl.uniform3f(S.u.uEye, ...e);
    gl.uniform1f(S.u.uPaint, opts.paint); gl.uniform4fv(S.u.uCreaseOn, opts.creaseOn);
    gl.drawElements(gl.TRIANGLES, this.nIdx, gl.UNSIGNED_INT, 0);
    // points
    if (this.nPts) {
      const P = this.pts; gl.useProgram(P.p); gl.bindVertexArray(this.pvao);
      gl.uniformMatrix4fv(P.u.uMVP, false, mvp); gl.uniform1f(P.u.uSize, 7.5 * dpr);
      gl.drawArrays(gl.POINTS, 0, this.nPts);
    }
    // lines, then the translucent plane on top
    const F = this.flat; gl.useProgram(F.p); gl.bindVertexArray(this.fvao);
    gl.uniformMatrix4fv(F.u.uMVP, false, mvp);
    gl.enable(gl.BLEND); gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    for (const L of opts.lines || []) {
      if (L.color[3] <= 0.01) continue;
      gl.bindBuffer(gl.ARRAY_BUFFER, this.bFlat); gl.bufferData(gl.ARRAY_BUFFER, L.pts, gl.DYNAMIC_DRAW);
      gl.uniform4fv(F.u.uColor, L.color); gl.drawArrays(gl.LINES, 0, L.pts.length / 3);
    }
    if (opts.plane && opts.plane.color[3] > 0.01) {
      gl.depthMask(false);
      gl.bindBuffer(gl.ARRAY_BUFFER, this.bFlat); gl.bufferData(gl.ARRAY_BUFFER, opts.plane.pts, gl.DYNAMIC_DRAW);
      gl.uniform4fv(F.u.uColor, opts.plane.color); gl.drawArrays(gl.TRIANGLES, 0, 6);
      gl.uniform4fv(F.u.uColor, [0.13, 0.15, 0.16, opts.plane.color[3] * 2.2]);
      gl.bufferData(gl.ARRAY_BUFFER, opts.plane.edge, gl.DYNAMIC_DRAW); gl.drawArrays(gl.LINES, 0, 8);
      gl.depthMask(true);
    }
    gl.disable(gl.BLEND);
  }
}
