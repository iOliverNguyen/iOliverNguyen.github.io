// Shared workshop runtime: the Python prelude, the step driver and the probe runner. Each workshop bundle
// (content/w/nn.workshop, content/w/folds.workshop) adds its challenges to CHALLENGES and PROBES.
// Each step: title, goal, explain (html), math (html with KaTeX), starter, hints[], solution,
//            tests (python, uses T.check / T.note), viz (python, sets VIZ = [panels]), cases[], watch[], failures[]
// Never use a backtick or "${" inside these strings.
const R = String.raw;

// ---------------------------------------------------------------- shared python
const PRELUDE = R`
import numpy as np, json, math

def make_data(kind, n=200, noise=0.1, seed=0):
    """2-D toy datasets in [-1, 1]^2. Returns X (n, 2), y (n,) of 0/1 floats."""
    r = np.random.default_rng(seed)
    y = (np.arange(n) % 2).astype(float)
    if kind == "blobs":
        c = np.where(y[:, None] == 1, [0.45, 0.4], [-0.45, -0.4])
        X = c + r.normal(0, 0.16 + noise * 0.3, (n, 2))
    elif kind == "xor":
        s = np.array([[1, 1], [-1, -1], [1, -1], [-1, 1]])[np.arange(n) % 4]
        X = s * 0.5 + r.normal(0, 0.12 + noise * 0.3, (n, 2))
        y = (s[:, 0] * s[:, 1] < 0).astype(float)
    elif kind == "circle":
        rad = np.where(y == 1, np.sqrt(r.random(n)) * 0.4, 0.62 + r.random(n) * 0.33)
        a = r.random(n) * 2 * np.pi
        X = np.stack([rad * np.cos(a), rad * np.sin(a)], 1) + r.normal(0, noise * 0.18, (n, 2))
    elif kind == "spiral":
        m = n // 2
        t = np.tile(np.arange(m) / m, 2)
        y = np.repeat([0.0, 1.0], m)
        rad = 0.08 + 0.84 * t
        a = t * 3 * np.pi + y * np.pi
        X = np.stack([rad * np.cos(a), rad * np.sin(a)], 1) + r.normal(0, noise * 0.1, (n, 2))
    else:
        raise ValueError(kind)
    return np.clip(X, -0.98, 0.98), y

TARGETS = {
    "sine": lambda x: 0.8 * np.sin(1.6 * x),
    "bump": lambda x: np.exp(-x ** 2),
    "step": lambda x: (x > 0.5).astype(float),
    "abs": lambda x: np.abs(x) / 2 - 0.5,
}

def make_curve(kind, n=61, noise=0.0, seed=0):
    """1-D regression data on [-3, 3]. Returns x (n,), y (n,)."""
    r = np.random.default_rng(seed)
    x = np.linspace(-3, 3, n) if noise == 0 else np.sort(r.uniform(-3, 3, n))
    return x, TARGETS[kind](x) + r.normal(0, noise, n)

GRID_RES = 60
_g = np.linspace(-1, 1, GRID_RES)
GRID = np.stack(np.meshgrid(_g, _g[::-1]), -1).reshape(-1, 2)   # rows top -> bottom, for heatmaps

XOR_HAND = {"W1": np.array([[6.0, -6.0], [-6.0, 6.0]]), "b1": np.array([-3.0, -3.0]),
            "W2": np.array([8.0, 8.0]), "b2": -4.0}

def log_loss(p, y):
    """reference mean binary cross-entropy (given helper)"""
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))

def num_grad(f, x, eps=1e-5):
    """numerical gradient of the scalar f() w.r.t. array x (x is wiggled in place, then restored)"""
    g = np.zeros(x.shape)
    for i in np.ndindex(x.shape):
        old = x[i]
        x[i] = old + eps; a = f()
        x[i] = old - eps; c = f()
        x[i] = old
        g[i] = (a - c) / (2 * eps)
    return g

def rel_err(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.max(np.abs(a - b) / np.maximum(1e-8, np.abs(a) + np.abs(b))))

def diagnose(mine, ref, N):
    """explain the most common gradient bugs from the ratio between your gradient and the true one"""
    mine, ref = np.asarray(mine, float).ravel(), np.asarray(ref, float).ravel()
    if mine.shape != ref.shape:
        return " (shapes differ: %s vs %s)" % (mine.shape, ref.shape)
    d = float(ref @ ref)
    if d < 1e-20:
        return ""
    k = float(mine @ ref) / d
    if abs(k - N) < 0.05 * N: return ". It's exactly N = %d times too big: divide by N (use the mean, not the sum)." % N
    if abs(k + 1) < 0.05: return ". Right size, wrong sign: use (p - y), not (y - p)."
    if abs(k - 1 / N) < 0.05 / N: return ". It's N times too small: did you divide by N twice?"
    if abs(k - 2) < 0.1: return ". Exactly 2x too big: is a factor 2 counted twice?"
    if abs(k - 0.5) < 0.05: return ". Exactly 2x too small: did you forget the 2 from the square?"
    return ""

def need(v, what):
    if v is None:
        raise AssertionError(what + " returned None. Did you forget to 'return' the result?")
    return v

def acc(p, y):
    return float(np.mean((np.asarray(p) >= 0.5) == (y == 1)))

def pts(X, y):
    return np.column_stack([X, y])

class _Tests:
    def __init__(self):
        self.results = []
    def check(self, name, fn):
        try:
            r = fn()
            ok, detail = r if isinstance(r, tuple) else (r, "")
            ok = bool(ok)
        except Exception as e:
            ok, detail = False, _explain(e)
        self.results.append({"name": name, "ok": ok, "detail": str(detail)})
        return ok
    def note(self, name, detail=""):
        self.results.append({"name": name, "ok": None, "detail": str(detail)})

def _explain(e):
    import traceback
    fr = [f for f in traceback.extract_tb(e.__traceback__) if f.filename.startswith("<")]
    where = ""
    if fr:
        f = fr[-1]
        if f.filename == "<your code>":
            lines = _USER.splitlines()
            src = lines[f.lineno - 1].strip() if 0 < f.lineno <= len(lines) else ""
            where = "  [your code, line %d: %s]" % (f.lineno, src)
        elif f.filename.startswith("<step"):
            where = "  [in %s]" % f.filename.strip("<>")
    msg = str(e) or type(e).__name__
    return "%s: %s%s" % (type(e).__name__, msg, where)

# ---------------------------------------------------------------- folding helpers (the "Fold the paper" challenge)
_pp = np.linspace(-1, 1, 161)
PAPER = np.stack(np.meshgrid(_pp, _pp[::-1]), -1).reshape(-1, 2)   # the sheet [-1, 1]^2: 161 x 161 points, rows top -> bottom
PAPER_RES = 161

def line_through(p, q):
    """the straight line through points p and q, as (n, c): n . x = c on the line.
    n is a unit vector pointing to the LEFT of the direction p -> q, so n . x > c on the left side."""
    p, q = np.asarray(p, float), np.asarray(q, float)
    d = q - p
    n = np.array([-d[1], d[0]]) / np.hypot(d[0], d[1])
    return n, float(n @ p)

def in_poly(P, poly):
    """bool array: which rows of P (N, 2) are inside the polygon (a list of corners)"""
    P, poly = np.asarray(P, float), np.asarray(poly, float)
    x, y = P[:, 0], P[:, 1]
    inside = np.zeros(len(P), bool)
    for (xi, yi), (xj, yj) in zip(poly, np.roll(poly, 1, axis=0)):
        crosses = (yi > y) != (yj > y)
        with np.errstate(divide="ignore", invalid="ignore"):
            xs = (xj - xi) * (y - yi) / (yj - yi) + xi
        inside ^= crosses & (x < xs)
    return inside

def iou(a, b):
    """overlap of two bool masks: |a and b| / |a or b| (1.0 = identical)"""
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    return float((a & b).sum() / max(1, (a | b).sum()))

GOALS = {
    "diamond": [(0.7, 0.0), (0.0, 0.7), (-0.7, 0.0), (0.0, -0.7)],
    "square": [(0.55, 0.55), (-0.55, 0.55), (-0.55, -0.55), (0.55, -0.55)],
    "star": [tuple((0.88 if k % 2 == 0 else 0.36) * np.array([np.cos(k * np.pi / 8), np.sin(k * np.pi / 8)])) for k in range(16)],
}

def paper_lines(f, n=11, steps=48):
    """the sheet's grid lines (n each way across [-1, 1]) after the map f: a list of (steps + 1, 2) arrays"""
    t = np.linspace(-1, 1, steps + 1)
    out = []
    for v in np.linspace(-1, 1, n):
        out.append(np.asarray(f(np.column_stack([t, np.full_like(t, v)]))))
        out.append(np.asarray(f(np.column_stack([np.full_like(t, v), t]))))
    return out

def tent_net(k):
    """a hand-built ReLU network: k layers of 4 neurons, each folding x and y in half (t -> 1 - 2|t|)"""
    net = [(np.array([[1.0, 0], [-1, 0], [0, 1], [0, -1]]), np.zeros(4))]
    for _ in range(k - 1):
        net.append((np.array([[-2.0, -2, 0, 0], [2, 2, 0, 0], [0, 0, -2, -2], [0, 0, 2, 2]]), np.array([1.0, -1, 1, -1])))
    return net

def random_relu_net(widths, seed=0):
    """random ReLU layers [(W, b), ...] on 2-D inputs, with biases spread so the creases cross the sheet"""
    r = np.random.default_rng(seed)
    net, n_in = [], 2
    for w in widths:
        net.append((r.normal(0, np.sqrt(2 / n_in), (w, n_in)), r.uniform(-0.7, 0.7, w)))
        n_in = w
    return net

def train_net(X, y, sizes, act_name="tanh", steps=1200, lr=0.05, seed=0):
    """given helper: train a small network with Adam on all points; stops as soon as every point is right.
    Returns (net, accuracy). net = [(W, b), ...]; hidden layers use act_name, the output is a sigmoid."""
    r = np.random.default_rng(seed)
    f = np.tanh if act_name == "tanh" else (lambda z: np.maximum(0, z))
    df = (lambda a: 1 - a ** 2) if act_name == "tanh" else (lambda a: (a > 0).astype(float))
    net = [(r.normal(0, np.sqrt((2 if act_name == "relu" else 1) / i), (o, i)) * 1.2, np.full(o, 0.1 if act_name == "relu" else 0.0))
           for i, o in zip(sizes[:-1], sizes[1:])]
    m = [[np.zeros_like(W), np.zeros_like(b)] for W, b in net]
    v = [[np.zeros_like(W), np.zeros_like(b)] for W, b in net]
    a = 0.0
    for t in range(1, steps + 1):
        A = [X]
        for W, b in net[:-1]:
            A.append(f(A[-1] @ W.T + b))
        W, b = net[-1]
        p = 1 / (1 + np.exp(-np.clip(A[-1] @ W.T + b, -30, 30)))[:, 0]
        a = float(np.mean((p >= 0.5) == (y == 1)))
        if a == 1.0:
            break
        delta = (p - y)[:, None] / len(y)
        for l in reversed(range(len(net))):
            W, b = net[l]
            g = [delta.T @ A[l], delta.sum(0)]
            if l > 0:
                delta = (delta @ W) * df(A[l])
            for k, (P, G) in enumerate(zip(net[l], g)):
                m[l][k] = 0.9 * m[l][k] + 0.1 * G
                v[l][k] = 0.999 * v[l][k] + 0.001 * G * G
                P -= lr * (m[l][k] / (1 - 0.9 ** t)) / (np.sqrt(v[l][k] / (1 - 0.999 ** t)) + 1e-8)
    return net, a

def net_output(X, net, act_name="tanh"):
    """probabilities from a network made by train_net"""
    f = np.tanh if act_name == "tanh" else (lambda z: np.maximum(0, z))
    A = X
    for W, b in net[:-1]:
        A = f(A @ W.T + b)
    W, b = net[-1]
    return 1 / (1 + np.exp(-np.clip(A @ W.T + b, -30, 30)))[:, 0]

def plane(title, ext=1.15, center=(0.0, 0.0), **kw):
    """a 'plane' picture panel: lines, points, arrows, an image and zero-contours over a square view"""
    d = {"type": "plane", "title": title, "ext": ext, "center": list(center)}
    d.update(kw)
    return d

T = _Tests()
VIZ = []
`;

// runs inside a fresh namespace that already holds _PRIOR, _USER, _TESTS, _VIZ, CASE
const DRIVER = R`
import sys, io, contextlib, json
_res = {"error": None, "tests": [], "viz": None, "vizerr": None, "prior": []}
with contextlib.redirect_stdout(io.StringIO()):
    for _i, _src in _PRIOR:
        try:
            exec(compile(_src, "<step %d>" % _i, "exec"), globals())
        except Exception as _e:
            _res["prior"].append("step %d: %s: %s" % (_i, type(_e).__name__, _e))
_ok = True
try:
    exec(compile(_USER, "<your code>", "exec"), globals())
except SyntaxError as _e:
    _ok = False
    _res["error"] = "SyntaxError: %s  [your code, line %s: %s]" % (_e.msg, _e.lineno, (_e.text or "").strip())
except Exception as _e:
    _ok = False
    _res["error"] = _explain(_e)
if _ok:
    try:
        exec(compile(_TESTS, "<tests>", "exec"), globals())
    except Exception as _e:
        T.results.append({"name": "the tests could not finish", "ok": False, "detail": _explain(_e)})
    _res["tests"] = T.results
    try:
        exec(compile(_VIZ, "<viz>", "exec"), globals())
        _res["viz"] = VIZ
    except Exception as _e:
        _res["vizerr"] = _explain(_e)
if _ok and globals().get("_PROBE"):
    _res["values"] = _probe(_PROBE, _PROBE_FN)
def _jd(o):
    if hasattr(o, "tolist"): return o.tolist()
    return str(o)
_OUT = json.dumps(_res, default=_jd)
`;

// "inside your function": run a tiny probe call, capture the function's inputs, locals and return value
const PROBE_PY = R`
import sys, copy, io, contextlib
_SHOWN = []

def show(name, value, rows=None, cols=None):
    """probe helper: display a value as a matrix table (optional row / column labels)"""
    _SHOWN.append((name, value, rows, cols))

def _isnum(x):
    return isinstance(x, (int, float, np.integer, np.floating)) and not isinstance(x, (bool, np.bool_))

def _cut(n, keep, head):
    return list(range(n)) if n <= keep else list(range(head)) + list(range(n - (keep - head - 1), n))

def _items(name, v, out, group, rows=None, cols=None):
    if len(out) >= 40: return
    if isinstance(v, str):
        out.append({"g": group, "name": name, "text": v}); return
    if _isnum(v):
        out.append({"g": group, "name": name, "scalar": float(v)}); return
    if v is None:
        out.append({"g": group, "name": name, "none": True}); return
    if isinstance(v, dict):
        for k, x in v.items(): _items('%s["%s"]' % (name, k), x, out, group)
        return
    if isinstance(v, (list, tuple)):
        if len(v) and all(_isnum(x) for x in v):
            v = np.array(v, float)
        else:
            for i, x in enumerate(v[:6]): _items("%s[%d]" % (name, i), x, out, group)
            if len(v) > 6: out.append({"g": group, "name": name, "more": len(v) - 6})
            return
    if isinstance(v, np.ndarray) and v.dtype.kind in "biuf":
        a = v.astype(float)
        if a.ndim == 0:
            out.append({"g": group, "name": name, "scalar": float(a)}); return
        if a.ndim > 2:
            out.append({"g": group, "name": name, "shape": list(a.shape), "toobig": True}); return
        fin = a[np.isfinite(a)]
        it = {"g": group, "name": name, "shape": list(a.shape), "absmax": float(np.max(np.abs(fin))) if fin.size else 0.0}
        if a.ndim == 1:
            c = _cut(a.shape[0], 10, 6); it["cols"] = c; it["data"] = [[None if not np.isfinite(a[j]) else float(a[j]) for j in c]]
        else:
            r, c = _cut(a.shape[0], 8, 5), _cut(a.shape[1], 8, 5)
            it["rows"] = r; it["cols"] = c
            it["data"] = [[None if not np.isfinite(a[i, j]) else float(a[i, j]) for j in c] for i in r]
        if rows: it["rlabels"] = [str(rows[i]) for i in it.get("rows", [0])] if a.ndim == 2 else None
        if cols: it["clabels"] = [str(cols[j]) for j in it["cols"]]
        out.append(it)

def _snap(v):
    try: return copy.deepcopy(v)
    except Exception: return v

def _probe(src, fname):
    cap = {}
    def prof(frame, event, arg):
        co = frame.f_code
        if co.co_name != fname or co.co_filename != "<your code>": return
        if event == "call" and "args" not in cap:
            cap["frame"] = frame
            names = co.co_varnames[:co.co_argcount]
            cap["args"] = [(n, frame.f_locals[n]) for n in names]
            cap["argsnap"] = [(n, _snap(frame.f_locals[n])) for n in names]
        elif event == "return" and frame is cap.get("frame") and "locals" not in cap:
            cap["locals"] = dict(frame.f_locals); cap["ret"] = arg; cap["line"] = frame.f_lineno
    err = None
    with contextlib.redirect_stdout(io.StringIO()):
        sys.setprofile(prof if fname else None)
        try:
            exec(compile(src, "<probe>", "exec"), globals())
        except Exception as e:
            err = _explain(e)
        finally:
            sys.setprofile(None)
    out = []
    for name, v, rows, cols in _SHOWN: _items(name, v, out, "show", rows, cols)
    if "args" in cap:
        orig = dict(cap["args"])
        for n, v in cap["argsnap"]: _items(n, v, out, "in")
        loc = cap.get("locals", {})
        for n, v in loc.items():
            if n.startswith("_") or callable(v) or (n in orig and v is orig[n]): continue
            _items(n, v, out, "local")
        if "locals" in cap and err is None:
            ret = cap["ret"]
            alias = [n for n, v in loc.items() if v is ret and ret is not None and not _isnum(ret)]
            if alias: out.append({"g": "ret", "name": "return", "alias": alias[0]})
            elif isinstance(ret, tuple):
                for i, x in enumerate(ret):
                    al = [n for n, v in loc.items() if v is x and not _isnum(x)]
                    if al: out.append({"g": "ret", "name": "return[%d]" % i, "alias": al[0]})
                    else: _items("return[%d]" % i, x, out, "ret")
            else: _items("return", ret, out, "ret")
    elif fname and err is None:
        err = "%s() was never called from your code" % fname
    return {"items": out, "error": err}

def _shown_json():
    out = []
    for name, v, rows, cols in _SHOWN: _items(name, v, out, "show", rows, cols)
    return json.dumps({"items": out, "error": None}, default=lambda o: str(o))
`;

// filled by each workshop bundle's challenges.js
const CHALLENGES = [];
const PROBES = {};
