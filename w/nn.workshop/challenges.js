// The neural network workshop's challenges: XOR, a curve, a deep spiral. Loaded after /lib/ia/workshop/core.js.
// Never use a backtick or "${" inside these strings.

const WS = {
  name: 'neural network workshop',
  hook: '<p class="hook">Reading about neural networks is one thing. Writing one, line by line, and watching your own code learn is another. Pick a challenge below. Each one breaks the job into small steps: you read a short explanation and the math, fill in a few lines of Python, press run, and the checker tells you exactly what\'s right, what\'s wrong, and why. Then you <em>see</em> your code at work.</p>'
    + '<p class="small">New to the ideas? Read <a href="../neural.network/">Neural networks, one neuron at a time</a> first. It has the intuition; this is where you build. Want to fold the paper instead? That\'s its own workshop now: <a href="../folds.workshop/">Fold the paper</a>.</p>',
  moved: { fold: '../folds.workshop/' },   // old links: ../nn.workshop/#/fold
};

// ================================================================ challenge 1: XOR
const XOR = {
  id: 'xor', title: 'XOR from scratch', level: 'beginner', time: '45–60 min', icon: '✕',
  tagline: 'Build a two-layer network that solves the problem a single neuron famously cannot.',
  goal: R`Classify points into <span class="red">red</span> and <span class="teal">teal</span> where opposite corners share a color (the XOR pattern). By the end, a network <em>you wrote</em> (every forward and backward line of it) learns to separate them with 95%+ accuracy.`,
  build: [
    'a sigmoid activation and a single neuron',
    'the cross-entropy loss and its gradient, verified numerically',
    'a training loop, and proof that one neuron fails on XOR',
    'a hidden layer, backpropagation, and a network that succeeds',
  ],
  learn: ['how a neuron draws a straight line', 'why we need a loss and how its gradient is derived', 'how to check gradients numerically (the #1 debugging tool)', 'what a hidden layer buys you, and how training can get stuck'],
  prereq: 'Basic Python. NumPy helps but every step shows the functions you need. No calculus required: the math is given and explained.',
  steps: [
    // ---- 1
    {
      title: 'The squash: sigmoid',
      goal: R`Write <code>sigmoid(z)</code> that maps any number into (0, 1), works on whole NumPy arrays, and never overflows.`,
      explain: R`<p>Every neuron ends with an <strong>activation function</strong>. We'll use the sigmoid: big positive inputs give ~1, big negative inputs give ~0, and 0 gives exactly 0.5. Its output reads naturally as "how sure is it a yes".</p>
        <p>Your function will be called on single numbers <em>and</em> on arrays of thousands of values at once, so use NumPy operations (<code>np.exp</code>), not Python's <code>math.exp</code>.</p>`,
      math: R`$$\sigma(z) = \frac{1}{1 + e^{-z}}, \qquad \sigma(0) = \tfrac12, \qquad \sigma(-z) = 1 - \sigma(z)$$
        <p>For \(z = -1000\), \(e^{-z} = e^{1000}\) is far beyond the largest float (\(\approx 10^{308}\)) and overflows. The answer we want is just 0, so clip \(z\) to a safe range like \([-500, 500]\) first: the result is identical to 200 decimal places.</p>`,
      starter: R`import numpy as np

def sigmoid(z):
    # TODO: return 1 / (1 + e^(-z)), element-wise.
    # It must work for a number AND for a NumPy array.
    ...
`,
      hints: [
        R`<code>np.exp(x)</code> computes \(e^x\) for every element of an array. Arithmetic like <code>1 / (1 + a)</code> also works element-wise on arrays.`,
        R`The core line is <code>return 1 / (1 + np.exp(-z))</code>. That passes everything except the overflow test.`,
        R`Before the exp, add <code>z = np.clip(z, -500, 500)</code>. Clipping changes nothing you could measure but keeps <code>np.exp</code> finite.`,
      ],
      solution: R`import numpy as np

def sigmoid(z):
    z = np.clip(z, -500, 500)       # e^500 is fine, e^1000 overflows
    return 1 / (1 + np.exp(-z))
`,
      tests: R`
def t():
    r = need(sigmoid(0.0), "sigmoid(0)")
    return abs(float(r) - 0.5) < 1e-9, "sigmoid(0) = %s" % r
T.check("sigmoid(0) = 0.5", t)
def t():
    z = np.array([-2.0, 0.0, 2.0])
    r = np.asarray(need(sigmoid(z), "sigmoid(array)"), float)
    if r.shape != (3,): return False, "expected shape (3,), got %s. Use NumPy so it works element-wise." % (r.shape,)
    e = 1 / (1 + np.exp(-z))
    return np.allclose(r, e), "got %s, expected %s" % (np.round(r, 4), np.round(e, 4))
T.check("works element-wise on arrays", t)
def t():
    r = np.asarray(sigmoid(np.array([3.0, -3.0])), float)
    return abs(r[0] + r[1] - 1) < 1e-9, "sigma(3) + sigma(-3) = %.6f (should be 1)" % (r[0] + r[1])
T.check("symmetric: sigma(-z) = 1 - sigma(z)", t)
def t():
    with np.errstate(all="raise"):
        r = np.asarray(sigmoid(np.array([-1000.0, 1000.0])), float)
    return np.all(np.isfinite(r)) and r[0] < 1e-12 and r[1] > 1 - 1e-12, "sigma(-1000), sigma(1000) = %s" % r
T.check("no overflow for huge inputs (z = -1000, 1000)", t)
`,
      viz: R`
lo, hi = {"wide": (-8, 8), "zoom": (-1, 1)}[CASE]
zs = np.linspace(lo, hi, 200)
series = [{"name": "reference", "ys": 1 / (1 + np.exp(-zs)), "color": "gray", "dash": True}]
try:
    series.append({"name": "yours", "ys": np.asarray(sigmoid(zs), float), "color": "red"})
except Exception as e:
    pass
VIZ = [{"type": "lines", "title": "your sigmoid (red) vs. the reference (dashed)", "xlabel": "z", "ylabel": "sigma(z)", "xs": zs, "series": series}]
`,
      cases: [{ id: 'wide', label: 'z from −8 to 8' }, { id: 'zoom', label: 'zoom: −1 to 1' }],
      watch: [
        'The curve passes through (0, 0.5) and flattens out at 0 and 1.',
        'Zoom in: near 0 the sigmoid is almost a straight line with slope 1/4. Far away it is almost flat, which is why very large |z| learns slowly later.',
      ],
      failures: [
        { symptom: '"returned None"', cause: 'The function computes but never returns.', fix: 'End with <code>return ...</code>.' },
        { symptom: 'TypeError: only size-1 arrays…', cause: 'Used <code>math.exp</code>, which only takes one number.', fix: 'Use <code>np.exp</code>.' },
        { symptom: 'FloatingPointError: overflow', cause: '<code>np.exp(1000)</code> is larger than any float.', fix: 'Clip z first: <code>np.clip(z, -500, 500)</code>.' },
        { symptom: 'Curve is mirrored', cause: 'Used <code>np.exp(z)</code> instead of <code>np.exp(-z)</code>.', fix: 'Mind the minus sign.' },
      ],
    },
    // ---- 2
    {
      title: 'One neuron',
      goal: R`Write <code>neuron(X, w, b)</code>: for a whole batch of points at once, compute the weighted sum plus bias and squash it.`,
      explain: R`<p>A neuron takes inputs \(x_1, x_2\), multiplies each by a <strong>weight</strong>, adds a <strong>bias</strong>, and applies the sigmoid. We feed it a matrix <code>X</code> with one point per row (shape <code>(N, 2)</code>) and want one probability per point (shape <code>(N,)</code>).</p>
        <p>The matrix product <code>X @ w</code> computes all N weighted sums in one go, far faster than a Python loop. This is exactly why neural networks run on matrix hardware.</p>`,
      math: R`$$z_n = w_1x_{n,1} + w_2x_{n,2} + b$$
        <p>or, for all \(N\) points at once,</p>
        $$\mathbf z = X\mathbf w + b, \qquad \mathbf p = \sigma(\mathbf z)$$
        <p>Shapes: \(X\) is \(N\times2\), \(\mathbf w\) is \(2\), so \(X\mathbf w\) is \(N\). Adding the number \(b\) adds it to every entry ("broadcasting"). The 50/50 boundary is where \(z = 0\): a straight line, perpendicular to \(\mathbf w\).</p>`,
      starter: R`def neuron(X, w, b):
    """X: (N, 2) points, w: (2,) weights, b: a number  ->  (N,) probabilities"""
    # TODO 1: z = weighted sum + bias for every row of X at once   (shape (N,))
    # TODO 2: return sigmoid(z)        (your sigmoid from step 1 is available)
    ...
`,
      hints: [
        R`<code>X @ w</code> is the matrix-vector product: row n of the result is <code>X[n, 0]*w[0] + X[n, 1]*w[1]</code>.`,
        R`<code>z = X @ w + b</code> then <code>return sigmoid(z)</code>.`,
      ],
      solution: R`def neuron(X, w, b):
    z = X @ w + b
    return sigmoid(z)
`,
      tests: R`
X = np.array([[0.5, -1.0], [1.0, 2.0], [-0.3, 0.1], [0.0, 0.0], [2.0, 1.0]])
w = np.array([1.5, -0.7]); b = 0.2
def t():
    p = np.asarray(need(neuron(X, w, b), "neuron"), float)
    if p.shape == (5, 2): return False, "got shape (5, 2): looks like X * w (element-wise). Use X @ w to sum each row."
    if p.shape == (5, 1): return False, "got shape (5, 1): make w a flat array of shape (2,), not a column."
    return p.shape == (5,), "shape %s, expected (5,)" % (p.shape,)
T.check("one probability per point: shape (N,)", t)
def t():
    p = np.asarray(neuron(X, w, b), float)
    e = 1 / (1 + np.exp(-(X @ w + b)))
    if np.allclose(p, 1 / (1 + np.exp(-(X @ w)))): return False, "matches the answer without the bias: did you forget + b?"
    return np.allclose(p, e), "got %s, expected %s" % (np.round(p, 4), np.round(e, 4))
T.check("correct values", t)
def t():
    p = np.asarray(neuron(X, np.zeros(2), 0.0), float)
    return np.allclose(p, 0.5), "with all-zero weights the neuron has no opinion: everything 0.5. Got %s" % np.round(p, 3)
T.check("zero weights -> 0.5 everywhere", t)
`,
      viz: R`
Xd, yd = make_data("blobs", 120, 0.1, 1)
w, b = {"good": (np.array([3.0, 2.5]), 0.0), "tilted": (np.array([-4.0, 4.0]), 1.0), "zero": (np.zeros(2), 0.0), "sharp": (np.array([30.0, 25.0]), 0.0)}[CASE]
VIZ = [{"type": "boundary", "title": "neuron(X, w=%s, b=%s)" % (w.tolist(), b), "res": GRID_RES,
        "grid": neuron(GRID, w, b), "points": pts(Xd, yd), "line": [w[0], w[1], b],
        "caption": "accuracy on these points: %.0f%%" % (100 * acc(neuron(Xd, w, b), yd))}]
`,
      cases: [{ id: 'good', label: 'w = (3, 2.5), b = 0' }, { id: 'tilted', label: 'w = (−4, 4), b = 1' }, { id: 'zero', label: 'w = (0, 0)' }, { id: 'sharp', label: 'w × 10 (sharper)' }],
      watch: [
        'The dashed line is where z = 0. Red side: the weight vector points toward it.',
        'Compare "w = (3, 2.5)" with "w × 10": same line, but the transition becomes a hard edge. Bigger weights mean more confidence, not a different boundary.',
        'All-zero weights: the background is flat 50%. A neuron with no weights has no opinion.',
      ],
      failures: [
        { symptom: 'shape (N, 2)', cause: '<code>X * w</code> multiplies element-wise but doesn\'t sum across inputs.', fix: '<code>X @ w</code>.' },
        { symptom: 'values off by a constant', cause: 'Forgot the bias.', fix: '<code>+ b</code>.' },
        { symptom: 'NameError: sigmoid', cause: 'Step 1 isn\'t available.', fix: 'It is if step 1 ran; the workshop includes earlier steps automatically.' },
      ],
    },
    // ---- 3
    {
      title: 'Measuring wrongness: the loss',
      goal: R`Write <code>bce(p, y)</code>: the mean binary cross-entropy between predictions and labels, safe even when a prediction is exactly 0 or 1.`,
      explain: R`<p>To improve, the network needs a single number that says how wrong it is: the <strong>loss</strong>. For yes/no problems the standard is <strong>cross-entropy</strong>. If the truth is 1 and you said \(p\), you pay \(-\log p\): almost nothing when \(p \approx 1\), a lot when you were confidently wrong.</p>
        <p>We average over all examples, so the number doesn't depend on how many points there are.</p>`,
      math: R`$$\mathrm{bce}(\mathbf p, \mathbf y) = -\frac1N\sum_{n=1}^N \Big[y_n\log p_n + (1-y_n)\log(1-p_n)\Big]$$
        <p>Only one of the two terms is active for each example (\(y_n\) is 0 or 1). \(\log 0 = -\infty\), so clip \(p\) into \([10^{-7}, 1-10^{-7}]\) first: a confidently wrong guess then costs about 16 instead of infinity.</p>`,
      starter: R`def bce(p, y):
    """mean binary cross-entropy. p: predicted probabilities (N,), y: true labels 0/1 (N,)"""
    # TODO 1: clip p into [1e-7, 1 - 1e-7] so log(0) can't happen
    # TODO 2: per-example loss = -(y * log(p) + (1 - y) * log(1 - p))
    # TODO 3: return the MEAN over all examples (a single number)
    ...
`,
      hints: [
        R`<code>np.clip(p, 1e-7, 1 - 1e-7)</code> and <code>np.log</code> both work element-wise.`,
        R`<code>losses = -(y * np.log(p) + (1 - y) * np.log(1 - p))</code>, then <code>return np.mean(losses)</code>.`,
      ],
      solution: R`def bce(p, y):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return np.mean(-(y * np.log(p) + (1 - y) * np.log(1 - p)))
`,
      tests: R`
def t():
    r = float(need(bce(np.array([0.5]), np.array([1.0])), "bce"))
    return abs(r - np.log(2)) < 1e-6, "bce(0.5, 1) = %.5f, expected ln 2 = 0.69315" % r
T.check("a coin-flip guess costs ln 2 = 0.693", t)
def t():
    r = float(bce(np.array([0.9, 0.1]), np.array([1.0, 0.0])))
    if r < 0: return False, "got %.4f: a loss can't be negative. Check the minus sign." % r
    return abs(r - 0.1053605) < 1e-5, "got %.5f, expected 0.10536" % r
T.check("good guesses -> small loss (0.105)", t)
def t():
    r = float(bce(np.full(10, 0.5), np.ones(10)))
    if abs(r - 10 * np.log(2)) < 1e-4: return False, "got %.3f = 10 x ln 2: you summed instead of averaging." % r
    return abs(r - np.log(2)) < 1e-6, "got %.4f" % r
T.check("averages, doesn't sum", t)
def t():
    with np.errstate(all="ignore"):
        r = float(bce(np.array([0.0, 1.0]), np.array([1.0, 0.0])))
    return np.isfinite(r) and r > 10, "confidently wrong (p = 0 when y = 1) gives %s; should be large but finite (~16)" % r
T.check("p = 0 or 1 doesn't produce inf / nan", t)
`,
      viz: R`
ps = np.linspace(0.001, 0.999, 300)
y1 = [float(bce(np.array([p]), np.array([1.0]))) for p in ps]
y0 = [float(bce(np.array([p]), np.array([0.0]))) for p in ps]
VIZ = [{"type": "lines", "title": "your bce for one example", "xlabel": "prediction p", "ylabel": "loss", "xs": ps, "ylim": [0, 5],
        "series": [{"name": "true label 1", "ys": y1, "color": "red"}, {"name": "true label 0", "ys": y0, "color": "teal"}]}]
if CASE == "batch":
    Xd, yd = make_data("blobs", 120, 0.1, 1)
    ws = np.linspace(-1, 6, 60)
    VIZ.append({"type": "lines", "title": "loss of the whole dataset as one weight changes", "xlabel": "w (both weights)", "ylabel": "bce", "xs": ws,
                "series": [{"name": "loss", "ys": [float(bce(neuron(Xd, np.array([w, w]), 0.0), yd)) for w in ws], "color": "red"}]})
`,
      cases: [{ id: 'one', label: 'one example' }, { id: 'batch', label: '+ whole dataset vs. a weight' }],
      watch: [
        'Each curve is 0 at the right answer and shoots up toward the wrong one: confident mistakes are punished hardest.',
        'The two curves cross at p = 0.5 with loss 0.693.',
        'With the whole dataset: the loss is a smooth valley as a weight changes. Training will be "roll down this valley".',
      ],
      failures: [
        { symptom: 'negative loss', cause: 'Lost the leading minus sign.', fix: 'Logs of probabilities are negative; negate them.' },
        { symptom: '10x too big', cause: '<code>np.sum</code> instead of <code>np.mean</code>.', fix: 'Average, so the loss doesn\'t grow with N.' },
        { symptom: 'inf or nan', cause: '<code>log(0)</code>.', fix: 'Clip p before the log.' },
      ],
    },
    // ---- 4
    {
      title: 'Which way is downhill? The gradient',
      goal: R`Write <code>neuron_grad(X, y, w, b)</code> returning how the loss changes with each weight and the bias, and pass a numerical gradient check.`,
      explain: R`<p>Training means changing <code>w</code> and <code>b</code> to make the loss smaller. The <strong>gradient</strong> tells us, for each knob, how much the loss goes up if we nudge it up a tiny bit. Then we step the other way.</p>
        <p>For a sigmoid neuron with cross-entropy, calculus gives a wonderfully simple answer: the "error" of each example is just \(p - y\) (guess minus truth), and each weight's gradient is the error times the input that weight multiplies.</p>
        <p><strong>How we test it:</strong> the checker also computes the gradient the dumb way, by wiggling each weight by ±0.00001 and measuring the loss. If your formula is right, the two agree to ~6 digits. This <em>gradient check</em> is the most useful debugging tool in deep learning.</p>`,
      math: R`$$\frac{\partial L}{\partial z_n} = \frac{p_n - y_n}{N}$$
        $$\frac{\partial L}{\partial \mathbf w} = X^\top \frac{\mathbf p - \mathbf y}{N}, \qquad \frac{\partial L}{\partial b} = \sum_n \frac{p_n - y_n}{N}$$
        <p>Why \(p - y\)? The loss's slope w.r.t. \(p\) is \(-\frac yp + \frac{1-y}{1-p}\); the sigmoid's slope is \(p(1-p)\); multiplied (chain rule) everything cancels to \(p - y\).</p>`,
      starter: R`def neuron_grad(X, y, w, b):
    """gradient of bce(neuron(X, w, b), y) w.r.t. w (shape (2,)) and b (a number)"""
    p = neuron(X, w, b)
    N = len(y)
    # TODO 1: dz = (p - y) / N          the error of each example, (N,)
    # TODO 2: dw = X.T @ dz             (2,)
    # TODO 3: db = sum of dz            a number
    ...
    return dw, db
`,
      hints: [
        R`<code>X.T</code> is the transpose (shape <code>(2, N)</code>), so <code>X.T @ dz</code> sums "error × input" over all examples for each weight.`,
        R`<code>dz = (p - y) / N</code>, <code>dw = X.T @ dz</code>, <code>db = np.sum(dz)</code>.`,
      ],
      solution: R`def neuron_grad(X, y, w, b):
    p = neuron(X, w, b)
    dz = (p - y) / len(y)
    return X.T @ dz, np.sum(dz)
`,
      tests: R`
_r = np.random.default_rng(1)
Xg = _r.normal(size=(20, 2)); yg = (_r.random(20) > 0.5).astype(float); wg = _r.normal(size=2); bg = 0.3
_ref_loss = lambda: log_loss(neuron(Xg, wg, bg), yg)
_nw = num_grad(_ref_loss, wg)
_nb = (log_loss(neuron(Xg, wg, bg + 1e-5), yg) - log_loss(neuron(Xg, wg, bg - 1e-5), yg)) / 2e-5
_out = need(neuron_grad(Xg, yg, wg.copy(), bg), "neuron_grad")
def t():
    dw, db = _out
    dw = np.asarray(dw, float)
    if dw.shape != (2,): return False, "dw has shape %s, expected (2,)" % (dw.shape,)
    ok = np.ndim(db) == 0
    return ok, "dw (2,), db a number" if ok else "db should be a single number, got shape %s" % (np.shape(db),)
T.check("shapes: dw is (2,), db is a number", t)
def t():
    e = rel_err(_out[0], _nw)
    return e < 1e-4, "relative error %.1e. yours %s vs numerical %s%s" % (e, np.round(np.asarray(_out[0], float), 5), np.round(_nw, 5), diagnose(_out[0], _nw, 20))
T.check("dw matches the numerical gradient", t)
def t():
    e = rel_err(_out[1], _nb)
    return e < 1e-4, "relative error %.1e. yours %.5f vs numerical %.5f%s" % (e, float(_out[1]), _nb, diagnose(_out[1], _nb, 20))
T.check("db matches the numerical gradient", t)
`,
      viz: R`
if CASE == "random":
    Xc, yc, wc, bc = Xg, yg, wg, bg
else:
    Xc, yc = make_data("blobs", 120, 0.1, 1)
    wc, bc = (np.array([-2.0, 1.0]), 0.5) if CASE == "bad" else (np.array([6.0, 5.0]), 0.0)
dw, db = neuron_grad(Xc, yc, wc.copy(), bc)
nw = num_grad(lambda: log_loss(neuron(Xc, wc, bc), yc), wc.copy())
nb = (log_loss(neuron(Xc, wc, bc + 1e-5), yc) - log_loss(neuron(Xc, wc, bc - 1e-5), yc)) / 2e-5
rows = [["w1", float(dw[0]), float(nw[0])], ["w2", float(dw[1]), float(nw[1])], ["b", float(db), float(nb)]]
VIZ = [{"type": "table", "title": "gradient check", "columns": ["knob", "yours", "numerical", "rel. error"],
        "rows": [[k, "%+.6f" % a, "%+.6f" % c, "%.1e" % rel_err(a, c)] for k, a, c in rows], "ok": [rel_err(a, c) < 1e-4 for k, a, c in rows]}]
if CASE != "random":
    VIZ.append({"type": "boundary", "title": "the neuron, and which way the gradient pushes", "res": GRID_RES, "grid": neuron(GRID, wc, bc),
                "points": pts(Xc, yc), "line": [wc[0], wc[1], bc], "arrow": [-float(dw[0]), -float(dw[1])],
                "caption": "the arrow is minus dw: the direction the weights will move. loss = %.3f" % log_loss(neuron(Xc, wc, bc), yc)})
`,
      cases: [{ id: 'random', label: 'random data' }, { id: 'bad', label: 'blobs, bad weights' }, { id: 'good', label: 'blobs, good weights' }],
      watch: [
        'Bad weights: big gradients, the arrow points toward the weights that would fix the boundary.',
        'Good weights: gradients become tiny. Near the bottom of the valley there\'s little left to fix.',
        'A relative error of 1e-7 is a pass; 1e-2 means a real bug, even if numbers "look close".',
      ],
      failures: [
        { symptom: 'exactly N× too big', cause: 'Forgot to divide by N (the loss is a mean).', fix: '<code>(p - y) / N</code>.' },
        { symptom: 'right size, wrong sign', cause: 'Used <code>y - p</code>.', fix: 'Gradient of the loss is <code>p - y</code>.' },
        { symptom: 'shape (N,) for dw', cause: 'Element-wise product without summing.', fix: '<code>X.T @ dz</code> sums over examples.' },
      ],
    },
    // ---- 5
    {
      title: 'Training one neuron',
      goal: R`Write <code>train_neuron(X, y, lr, steps)</code>: gradient descent from zero weights, recording the loss each step. Then watch it succeed on blobs and fail on XOR.`,
      explain: R`<p>Training is a loop: measure the loss, get the gradient, take a small step downhill, repeat. The <strong>learning rate</strong> <code>lr</code> sets the step size.</p>
        <p>This one neuron is a complete machine-learning model: <em>logistic regression</em>. It will learn blobs perfectly. On XOR it will fail no matter how long it trains. That failure is the reason hidden layers exist.</p>`,
      math: R`$$\mathbf w \leftarrow \mathbf w - \eta\,\frac{\partial L}{\partial \mathbf w}, \qquad b \leftarrow b - \eta\,\frac{\partial L}{\partial b}$$
        <p>Starting at \(\mathbf w = 0\) means "no opinion" (loss = \(\ln 2 \approx 0.693\)). For a single neuron the loss is a single smooth bowl, so gradient descent always finds the bottom.</p>`,
      starter: R`def train_neuron(X, y, lr=1.0, steps=300):
    w, b = np.zeros(2), 0.0
    history = []
    for step in range(steps):
        # TODO 1: append the current loss bce(neuron(X, w, b), y) to history
        # TODO 2: dw, db = neuron_grad(X, y, w, b)
        # TODO 3: step downhill: w = w - lr * dw  (and the same for b)
        pass
    return w, b, history
`,
      hints: [
        R`Three lines inside the loop, in that order. All the functions exist from earlier steps.`,
        R`<code>history.append(bce(neuron(X, w, b), y))</code>, <code>dw, db = neuron_grad(X, y, w, b)</code>, <code>w = w - lr * dw</code>, <code>b = b - lr * db</code>.`,
      ],
      solution: R`def train_neuron(X, y, lr=1.0, steps=300):
    w, b = np.zeros(2), 0.0
    history = []
    for step in range(steps):
        history.append(bce(neuron(X, w, b), y))
        dw, db = neuron_grad(X, y, w, b)
        w = w - lr * dw
        b = b - lr * db
    return w, b, history
`,
      tests: R`
Xb, yb = make_data("blobs", 160, 0.1, 2)
_wb, _bb, _hb = need(train_neuron(Xb, yb, 1.0, 300), "train_neuron")
def t():
    return len(_hb) == 300, "history has %d entries, expected one per step (300)" % len(_hb)
T.check("records the loss every step", t)
def t():
    h = np.asarray(_hb, float)
    if h[-1] > h[0]: return False, "loss went UP from %.3f to %.3f: are you stepping uphill (+ instead of -)?" % (h[0], h[-1])
    if abs(h[-1] - h[0]) < 1e-6: return False, "loss stayed at %.3f: the weights never change. Did you update w and b?" % h[0]
    return h[-1] < 0.5 * h[0], "loss %.3f -> %.3f" % (h[0], h[-1])
T.check("the loss goes down", t)
def t():
    a = acc(neuron(Xb, _wb, _bb), yb)
    return a >= 0.95, "accuracy on blobs: %.0f%%" % (100 * a)
T.check("learns blobs: accuracy >= 95%", t)
Xx, yx = make_data("xor", 200, 0.1, 0)
_wx, _bx, _hx = train_neuron(Xx, yx, 1.0, 300)
T.note("on XOR it can't: accuracy %.0f%%" % (100 * acc(neuron(Xx, _wx, _bx), yx)), "Expected. No straight line separates the XOR corners; step 6 fixes it with a hidden layer.")
`,
      viz: R`
kind, lr = {"blobs": ("blobs", 1.0), "xor": ("xor", 1.0), "circle": ("circle", 1.0), "slow": ("blobs", 0.02), "fast": ("blobs", 50.0)}[CASE]
Xc, yc = make_data(kind, 160 if kind == "blobs" else 200, 0.1, 2 if kind == "blobs" else 0)
w, b, h = train_neuron(Xc, yc, lr, 300)
VIZ = [{"type": "boundary", "title": "after 300 steps (lr = %s)" % lr, "res": GRID_RES, "grid": neuron(GRID, w, b), "points": pts(Xc, yc), "line": [w[0], w[1], b],
        "caption": "accuracy %.0f%%" % (100 * acc(neuron(Xc, w, b), yc))},
       {"type": "lines", "title": "loss during training", "xlabel": "step", "ylabel": "loss", "xs": list(range(len(h))), "ylim": [0, 0.8],
        "series": [{"name": "loss", "ys": h, "color": "red"}]}]
`,
      cases: [{ id: 'blobs', label: 'blobs' }, { id: 'xor', label: 'XOR' }, { id: 'circle', label: 'circle' }, { id: 'slow', label: 'blobs, lr = 0.02' }, { id: 'fast', label: 'blobs, lr = 50' }],
      watch: [
        'Blobs: the loss drops fast, then flattens as the boundary settles.',
        'XOR and circle: the loss barely moves below 0.69 and the line ends up somewhere useless. One neuron can only cut the plane in two with a straight line.',
        'lr = 0.02 crawls. lr = 50 is fine here (one neuron\'s loss is a simple bowl), but in bigger networks huge steps blow up.',
      ],
      failures: [
        { symptom: 'loss goes up', cause: 'Stepping uphill (<code>+ lr * dw</code>).', fix: 'Subtract the gradient.' },
        { symptom: 'loss is flat', cause: 'Computed gradients but didn\'t assign the new w/b.', fix: '<code>w = w - lr * dw</code>, not just <code>w - lr * dw</code>.' },
        { symptom: 'history empty or too long', cause: 'Appending outside the loop, or twice.', fix: 'One append per step.' },
      ],
    },
    // ---- 6
    {
      title: 'A hidden layer: forward pass',
      goal: R`Write <code>forward(X, P)</code> for a 2 → hidden → 1 network, returning the output probabilities and the hidden activations.`,
      explain: R`<p>Put several neurons side by side (the <strong>hidden layer</strong>), each reading the same 2 inputs and drawing its own line. Then one output neuron reads <em>their</em> outputs. Combining lines lets the network carve shapes a single line can't.</p>
        <p>The parameters live in a dictionary <code>P</code>: <code>W1</code> has one row of 2 weights per hidden neuron, <code>b1</code> one bias each, <code>W2</code> one weight per hidden neuron into the output, and <code>b2</code> the output bias. <code>init_params</code> (given) fills them with random numbers.</p>`,
      math: R`$$H = \sigma\big(XW_1^\top + \mathbf b_1\big) \;\in \mathbb R^{N\times k}, \qquad \mathbf p = \sigma\big(H\mathbf w_2 + b_2\big) \;\in \mathbb R^{N}$$
        <p>Column \(j\) of \(H\) is hidden neuron \(j\)'s output for every point. The hand-wired XOR solution: \(h_1 = \sigma(6x_1 - 6x_2 - 3)\), \(h_2 = \sigma(-6x_1 + 6x_2 - 3)\), \(p = \sigma(8h_1 + 8h_2 - 4)\): "red if \(h_1\) or \(h_2\)".</p>`,
      starter: R`def init_params(n_hidden, seed=0):
    """given: random starting weights for a 2 -> n_hidden -> 1 network"""
    rng = np.random.default_rng(seed)
    return {"W1": rng.normal(0, 1, (n_hidden, 2)), "b1": np.zeros(n_hidden),
            "W2": rng.normal(0, 1, n_hidden), "b2": 0.0}

def forward(X, P):
    """returns p: (N,) output probabilities, H: (N, n_hidden) hidden activations"""
    # TODO 1: H = sigmoid(X @ W1.T + b1)       -> (N, n_hidden)
    # TODO 2: p = sigmoid(H @ W2 + b2)         -> (N,)
    ...
    return p, H
`,
      hints: [
        R`<code>P["W1"]</code> has shape <code>(k, 2)</code>; <code>X @ P["W1"].T</code> gives <code>(N, k)</code>, one column per hidden neuron. Adding <code>P["b1"]</code> (shape <code>(k,)</code>) broadcasts across rows.`,
        R`<code>H = sigmoid(X @ P["W1"].T + P["b1"])</code> and <code>p = sigmoid(H @ P["W2"] + P["b2"])</code>.`,
      ],
      solution: R`def init_params(n_hidden, seed=0):
    rng = np.random.default_rng(seed)
    return {"W1": rng.normal(0, 1, (n_hidden, 2)), "b1": np.zeros(n_hidden),
            "W2": rng.normal(0, 1, n_hidden), "b2": 0.0}

def forward(X, P):
    H = sigmoid(X @ P["W1"].T + P["b1"])
    p = sigmoid(H @ P["W2"] + P["b2"])
    return p, H
`,
      tests: R`
Xf = np.array([[0.5, -0.5], [-0.5, 0.5], [0.5, 0.5], [-0.5, -0.5], [0.1, 0.9]])
Pr = init_params(3, seed=4)
_o = need(forward(Xf, Pr), "forward")
def t():
    p, H = _o
    p, H = np.asarray(p, float), np.asarray(H, float)
    if H.shape == (3, 5) or H.shape == (5, 2): return False, "H has shape %s: check the transpose, X @ W1.T should be (N, k) = (5, 3)" % (H.shape,)
    return p.shape == (5,) and H.shape == (5, 3), "p %s (want (5,)), H %s (want (5, 3))" % (p.shape, H.shape)
T.check("shapes: p is (N,), H is (N, n_hidden)", t)
def t():
    Hr = 1 / (1 + np.exp(-(Xf @ Pr["W1"].T + Pr["b1"]))); pr = 1 / (1 + np.exp(-(Hr @ Pr["W2"] + Pr["b2"])))
    p, H = _o
    if not np.allclose(H, Hr): return False, "hidden activations differ from the reference"
    return np.allclose(p, pr), "p = %s, expected %s" % (np.round(np.asarray(p, float), 4), np.round(pr, 4))
T.check("correct values", t)
def t():
    Xx, yx = make_data("xor", 200, 0.1, 0)
    a = acc(forward(Xx, XOR_HAND)[0], yx)
    return a >= 0.97, "the hand-wired XOR weights score %.0f%% with your forward" % (100 * a)
T.check("with hand-wired weights it solves XOR", t)
`,
      viz: R`
Xx, yx = make_data("xor", 200, 0.1, 0)
if CASE == "hand": P = XOR_HAND
elif CASE == "off": P = dict(XOR_HAND, W2=np.array([8.0, 0.0]))
else: P = init_params(3, seed=0)
pg, Hg = forward(GRID, P)
VIZ = [{"type": "boundary", "title": "network output", "res": GRID_RES, "grid": pg, "points": pts(Xx, yx),
        "hidden": [{"title": "h%d" % (j + 1), "grid": Hg[:, j]} for j in range(Hg.shape[1])],
        "caption": "accuracy %.0f%%" % (100 * acc(forward(Xx, P)[0], yx))}]
`,
      cases: [{ id: 'hand', label: 'hand-wired XOR' }, { id: 'off', label: 'h₂ switched off' }, { id: 'random', label: 'random init (3 hidden)' }],
      watch: [
        'Hand-wired: h1 lights up bottom-right, h2 top-left; the output is red where either is on.',
        'Switch h2 off: the output collapses to a single line again. Each hidden neuron contributes one line.',
        'Random init: a random function. Training (step 8) will turn this into the hand-wired shape on its own.',
      ],
      failures: [
        { symptom: 'H has shape (k, N) or (N, 2)', cause: 'Missing or extra transpose.', fix: '<code>X @ P["W1"].T</code>.' },
        { symptom: 'output is all 0.5', cause: 'Used <code>X</code> instead of <code>H</code> in the output layer, or forgot W2.', fix: 'The output reads the hidden layer.' },
      ],
    },
    // ---- 7
    {
      title: 'Backpropagation',
      goal: R`Write <code>backward(X, y, P, p, H)</code> returning the gradient of the loss for every parameter, and pass the gradient check for all four.`,
      explain: R`<p>Same idea as step 4, one layer deeper. The output layer's gradient is exactly the single-neuron formula with \(H\) as its input. Then we pass the blame back: each hidden neuron is blamed in proportion to its outgoing weight, times the slope of its sigmoid (\(h(1-h)\)). From there the first layer is again "error × input".</p>
        <p>This backward walk, reusing what we already computed, is <strong>backpropagation</strong>. It gives every gradient for about the cost of one more forward pass.</p>`,
      math: R`$$\boldsymbol\delta_2 = \frac{\mathbf p - \mathbf y}{N}, \qquad \frac{\partial L}{\partial \mathbf w_2} = H^\top\boldsymbol\delta_2, \qquad \frac{\partial L}{\partial b_2} = \textstyle\sum_n \delta_{2,n}$$
        $$\Delta_1 = \big(\boldsymbol\delta_2\,\mathbf w_2^\top\big) \odot H \odot (1 - H)$$
        $$\frac{\partial L}{\partial W_1} = \Delta_1^\top X, \qquad \frac{\partial L}{\partial \mathbf b_1} = \textstyle\sum_n \Delta_{1,n}$$
        <p>\(\boldsymbol\delta_2\mathbf w_2^\top\) is an outer product \((N\times k)\): example \(n\)'s error times each hidden neuron's outgoing weight. \(\odot\) is element-wise.</p>`,
      starter: R`def backward(X, y, P, p, H):
    """gradients of bce(p, y) for every parameter; same keys and shapes as P"""
    N = len(y)
    d2 = (p - y) / N                 # blame at the output's weighted sum, (N,)
    # TODO 1: dW2 = H.T @ d2   ;   db2 = sum of d2
    # TODO 2: blame on each hidden output:  dH = np.outer(d2, P["W2"])     (N, k)
    # TODO 3: back through the sigmoid:     dZ1 = dH * H * (1 - H)
    # TODO 4: dW1 = dZ1.T @ X   ;   db1 = dZ1.sum(axis=0)
    ...
    return {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2}
`,
      hints: [
        R`Shapes guide everything: <code>dW1</code> must be <code>(k, 2)</code> like <code>W1</code>. <code>dZ1.T</code> is <code>(k, N)</code> and <code>X</code> is <code>(N, 2)</code>, so <code>dZ1.T @ X</code> is <code>(k, 2)</code>.`,
        R`Forgetting <code>H * (1 - H)</code> is the classic bug: the gradient check for W1/b1 fails while W2/b2 pass.`,
        R`<code>dW2 = H.T @ d2</code>, <code>db2 = np.sum(d2)</code>, <code>dZ1 = np.outer(d2, P["W2"]) * H * (1 - H)</code>, <code>dW1 = dZ1.T @ X</code>, <code>db1 = dZ1.sum(axis=0)</code>.`,
      ],
      solution: R`def backward(X, y, P, p, H):
    N = len(y)
    d2 = (p - y) / N
    dW2 = H.T @ d2
    db2 = np.sum(d2)
    dZ1 = np.outer(d2, P["W2"]) * H * (1 - H)
    dW1 = dZ1.T @ X
    db1 = dZ1.sum(axis=0)
    return {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2}
`,
      tests: R`
def gradcheck(k, seed):
    r = np.random.default_rng(seed)
    X = r.normal(size=(15, 2)); y = (r.random(15) > 0.5).astype(float)
    P = init_params(k, seed)
    P["b1"] = r.normal(size=k); P["b2"] = 0.4
    p, H = forward(X, P)
    g = need(backward(X, y, P, p, H), "backward")
    loss = lambda: log_loss(forward(X, P)[0], y)
    out = {}
    for key in ["W1", "b1", "W2"]:
        out[key] = (g.get(key), num_grad(loss, P[key]))
    b0 = P["b2"]
    P["b2"] = b0 + 1e-5; a = loss(); P["b2"] = b0 - 1e-5; c = loss(); P["b2"] = b0
    out["b2"] = (g.get("b2"), (a - c) / 2e-5)
    return out
_gc = gradcheck(3, 5)
for _key in ["W2", "b2", "W1", "b1"]:
    def t(key=_key):
        mine, num = _gc[key]
        if mine is None: return False, "missing key '%s' in the returned dict" % key
        mine = np.asarray(mine, float)
        if mine.shape != np.shape(num): return False, "d%s has shape %s, expected %s" % (key, mine.shape, np.shape(num))
        e = rel_err(mine, num)
        hint = ""
        if e >= 1e-4 and key in ("W1", "b1") and rel_err(_gc["W2"][0], _gc["W2"][1]) < 1e-4:
            hint = " (output layer is right, so the bug is in the hidden part: H * (1 - H)?)"
        return e < 1e-4, "relative error %.1e%s%s" % (e, diagnose(mine, num, 15), hint)
    T.check("d%s matches the numerical gradient" % _key, t)
`,
      viz: R`
k, seed = {"small": (2, 1), "wide": (6, 2), "xor": (2, 0)}[CASE]
if CASE == "xor":
    Xc, yc = make_data("xor", 40, 0.1, 0); P = {kk: (np.array(v, float) if np.ndim(v) else v) for kk, v in XOR_HAND.items()}
    P["W1"] = P["W1"] * 0.3
else:
    r = np.random.default_rng(seed); Xc = r.normal(size=(15, 2)); yc = (r.random(15) > 0.5).astype(float); P = init_params(k, seed)
p, H = forward(Xc, P)
g = backward(Xc, yc, P, p, H)
loss = lambda: log_loss(forward(Xc, P)[0], yc)
rows, oks = [], []
for key in ["W2", "b2", "W1", "b1"]:
    if key == "b2":
        b0 = P["b2"]; P["b2"] = b0 + 1e-5; a = loss(); P["b2"] = b0 - 1e-5; c = loss(); P["b2"] = b0; num = (a - c) / 2e-5
    else:
        num = num_grad(loss, P[key])
    e = rel_err(g[key], num)
    rows.append(["d" + key, str(np.shape(num)), "%.2e" % float(np.mean(np.abs(num))), "%.1e" % e]); oks.append(e < 1e-4)
VIZ = [{"type": "table", "title": "gradient check, layer by layer (%d hidden neurons)" % (P["W1"].shape[0]), "columns": ["gradient", "shape", "mean |size|", "rel. error"], "rows": rows, "ok": oks}]
`,
      cases: [{ id: 'small', label: '2 hidden neurons' }, { id: 'wide', label: '6 hidden neurons' }, { id: 'xor', label: 'XOR data' }],
      watch: [
        'Check the output layer (W2, b2) first: it\'s the step-4 formula with H as input. If those pass and W1/b1 fail, the bug is in the passing-back part.',
        'Mean gradient size: hidden-layer gradients are usually smaller, because every sigmoid multiplies the blame by at most 0.25.',
      ],
      failures: [
        { symptom: 'W2/b2 pass, W1/b1 fail', cause: 'Missing the sigmoid slope <code>H * (1 - H)</code>.', fix: 'Multiply dH by it element-wise.' },
        { symptom: 'dW1 shape (2, k)', cause: '<code>X.T @ dZ1</code> instead of <code>dZ1.T @ X</code>.', fix: 'Match W1\'s shape (k, 2).' },
        { symptom: 'all off by N', cause: 'd2 not divided by N.', fix: 'The loss is a mean.' },
      ],
    },
    // ---- 8
    {
      title: 'Train it: solve XOR',
      goal: R`Write <code>train(X, y, n_hidden, lr, steps, seed)</code> combining forward, loss, backward and updates. Reach 95%+ accuracy on XOR.`,
      explain: R`<p>Everything is in place. The loop is the same as step 5, with your two-layer forward and backward. After a few thousand steps the hidden neurons discover the two lines on their own.</p>
        <p>Then experiment: neural network training isn't guaranteed. With only 2 hidden neurons it sometimes gets stuck in a <em>local minimum</em>; with all weights starting at zero every hidden neuron stays identical forever (the <em>symmetry</em> problem); with a huge learning rate it overshoots.</p>`,
      math: R`$$\theta \leftarrow \theta - \eta\,\frac{\partial L}{\partial \theta} \quad\text{for every } \theta \in \{W_1, \mathbf b_1, \mathbf w_2, b_2\}$$
        <p>Why random initialization? If two hidden neurons start identical, they get identical gradients (same inputs, same outgoing weight), so they stay identical. Randomness breaks the tie.</p>`,
      starter: R`def train(X, y, n_hidden=3, lr=2.0, steps=3000, seed=0):
    P = init_params(n_hidden, seed)
    history = []
    for step in range(steps):
        # TODO 1: p, H = forward(X, P)
        # TODO 2: history.append(bce(p, y))
        # TODO 3: grads = backward(X, y, P, p, H)
        # TODO 4: for each key k in P: P[k] = P[k] - lr * grads[k]
        pass
    return P, history
`,
      hints: [
        R`Loop over the parameter names: <code>for k in P: P[k] = P[k] - lr * grads[k]</code>.`,
        R`Put the four TODO lines inside the loop in order: forward, record loss, backward, update.`,
      ],
      solution: R`def train(X, y, n_hidden=3, lr=2.0, steps=3000, seed=0):
    P = init_params(n_hidden, seed)
    history = []
    for step in range(steps):
        p, H = forward(X, P)
        history.append(bce(p, y))
        grads = backward(X, y, P, p, H)
        for k in P:
            P[k] = P[k] - lr * grads[k]
    return P, history
`,
      tests: R`
Xx, yx = make_data("xor", 200, 0.1, 0)
_P, _h = need(train(Xx, yx), "train")
def t():
    h = np.asarray(_h, float)
    if len(h) != 3000: return False, "history has %d entries, expected 3000" % len(h)
    return h[-1] < 0.5 * h[0], "loss %.3f -> %.3f" % (h[0], h[-1])
T.check("the loss goes down", t)
def t():
    a = acc(forward(Xx, _P)[0], yx)
    return a >= 0.95, "accuracy on XOR: %.0f%%" % (100 * a)
T.check("solves XOR: accuracy >= 95%", t)
`,
      viz: R`
cfg = {"xor": ("xor", 3, 2.0, 0), "two": ("xor", 2, 2.0, 14), "circle": ("circle", 4, 2.0, 0), "zero": ("xor", 3, 2.0, 0), "huge": ("xor", 3, 60.0, 0)}[CASE]
Xc, yc = make_data(cfg[0], 200, 0.1, 0)
if CASE == "xor":
    Pc, hc = _P, _h
elif CASE == "zero":
    _orig = init_params
    init_params = lambda n, seed=0: {k: np.zeros(np.shape(v)) for k, v in _orig(n, seed).items()}
    try:
        Pc, hc = train(Xc, yc, cfg[1], cfg[2], 3000, cfg[3])
    finally:
        init_params = _orig
else:
    Pc, hc = train(Xc, yc, cfg[1], cfg[2], 3000, cfg[3])
pg, Hg = forward(GRID, Pc)
VIZ = [{"type": "boundary", "title": "%s, %d hidden, lr %s%s" % (cfg[0], cfg[1], cfg[2], ", all weights start at 0" if CASE == "zero" else ""), "res": GRID_RES, "grid": pg, "points": pts(Xc, yc),
        "hidden": [{"title": "h%d" % (j + 1), "grid": Hg[:, j]} for j in range(Hg.shape[1])],
        "caption": "accuracy %.0f%%" % (100 * acc(forward(Xc, Pc)[0], yc))},
       {"type": "lines", "title": "loss during training", "xlabel": "step", "ylabel": "loss", "xs": list(range(0, len(hc), 10)), "ylim": [0, 1],
        "series": [{"name": "loss", "ys": list(np.asarray(hc, float)[::10]), "color": "red"}]}]
`,
      cases: [{ id: 'xor', label: 'XOR, 3 hidden' }, { id: 'two', label: 'XOR, 2 hidden (seed 14)' }, { id: 'circle', label: 'circle, 4 hidden' }, { id: 'zero', label: 'all-zero init' }, { id: 'huge', label: 'lr = 60' }],
      watch: [
        'The loss often sits on a plateau for a while, then drops suddenly: the hidden neurons are "deciding" which lines to become.',
        '2 hidden neurons usually work, but about 1 seed in 8 gets stuck in a local minimum (seed 14 ends at ~72%). With 3 neurons that almost never happens: extra neurons make the landscape friendlier.',
        'All-zero init: every hidden box is identical. Symmetry never breaks, so it behaves like one neuron.',
        'lr = 60: every step overshoots, the hidden neurons saturate, and it never learns (stuck at 50%, loss climbing).',
      ],
      failures: [
        { symptom: 'loss flat at 0.693', cause: 'Updating a copy, not P itself; or forward/backward from a prior step falls back to the reference.', fix: 'Assign back into <code>P[k]</code>.' },
        { symptom: 'stuck at 50–75%', cause: 'Local minimum or too few neurons.', fix: 'Try another seed or more hidden neurons.' },
        { symptom: 'nan loss', cause: 'Learning rate far too large.', fix: 'Lower lr.' },
      ],
    },
  ],
};

// ================================================================ challenge 2: curve fitting
const CURVE = {
  id: 'curve', title: 'Fit a curve', level: 'beginner+', time: '35–45 min', icon: '∿',
  tagline: 'Regression with one hidden layer: build a curve out of tanh "bumps", then meet overfitting.',
  goal: R`Given points from an unknown 1-D function, train a network that draws the curve through them. Then, with noisy data, see why a perfect fit on the training points can be a bad model.`,
  build: ['a one-hidden-layer model whose output is a sum of tanh curves', 'mean squared error and its gradients', 'a training loop that fits a wave, a bump and a step', 'a train/test split that exposes overfitting'],
  learn: ['how neurons combine into arbitrary shapes (universal approximation)', 'regression vs classification losses', 'how capacity (number of neurons) trades off against generalization'],
  prereq: 'Basic Python and NumPy. Doing the XOR challenge first helps but is not required.',
  steps: [
    {
      title: 'A model made of bumps',
      goal: R`Write <code>predict(x, P)</code>: k hidden tanh neurons on a 1-D input, combined by output weights.`,
      explain: R`<p>Each hidden neuron computes \(\tanh(w x + b)\): a smooth step from −1 to 1, centred at \(x = -b/w\), steepness \(w\). The output multiplies each step by a weight \(v\) and adds them up, plus a constant \(c\).</p>
        <p>Two opposite steps make a bump; many bumps make any shape. The parameters live in <code>P</code> with arrays <code>w, b, v</code> (one entry per neuron) and a number <code>c</code>.</p>`,
      math: R`$$\hat y(x) = c + \sum_{i=1}^{k} v_i \tanh(w_i x + b_i)$$
        <p>For all \(N\) inputs at once:</p>
        $$Z = \mathbf x\,\mathbf w^\top + \mathbf b \in \mathbb R^{N\times k}, \qquad \hat{\mathbf y} = \tanh(Z)\,\mathbf v + c$$`,
      starter: R`import numpy as np

def predict(x, P):
    """x: (N,) inputs -> (N,) outputs. P: w, b, v arrays of shape (k,), c a number"""
    # TODO 1: every neuron at every x:  Z = np.outer(x, P["w"]) + P["b"]     (N, k)
    # TODO 2: H = np.tanh(Z)
    # TODO 3: return H @ P["v"] + P["c"]
    ...
`,
      hints: [R`<code>np.outer(x, w)</code> builds the \(N\times k\) table of \(x_n w_i\). Adding <code>P["b"]</code> broadcasts across rows.`, R`Three lines: <code>Z = np.outer(x, P["w"]) + P["b"]</code>, <code>H = np.tanh(Z)</code>, <code>return H @ P["v"] + P["c"]</code>.`],
      solution: R`import numpy as np

def predict(x, P):
    H = np.tanh(np.outer(x, P["w"]) + P["b"])
    return H @ P["v"] + P["c"]
`,
      tests: R`
Pt = {"w": np.array([1.0, -2.0, 0.5]), "b": np.array([0.0, 1.0, -1.0]), "v": np.array([0.5, 0.3, -1.0]), "c": 0.2}
xt = np.linspace(-2, 2, 7)
_y = need(predict(xt, Pt), "predict")
def t():
    return np.shape(_y) == (7,), "shape %s, expected (7,)" % (np.shape(_y),)
T.check("one output per input", t)
def t():
    e = np.tanh(np.outer(xt, Pt["w"]) + Pt["b"]) @ Pt["v"] + Pt["c"]
    return np.allclose(_y, e), "got %s, expected %s" % (np.round(np.asarray(_y, float), 4), np.round(e, 4))
T.check("correct values", t)
def t():
    y1 = predict(np.array([0.0]), {"w": np.array([5.0]), "b": np.array([0.0]), "v": np.array([2.0]), "c": 1.0})
    return np.allclose(y1, [1.0]), "a single neuron at its centre gives c: got %s" % y1
T.check("one neuron: tanh is 0 at its centre", t)
`,
      viz: R`
P = {"one": {"w": [2.0], "b": [-1.0], "v": [0.8], "c": 0.0},
     "bump": {"w": [3.0, 3.0], "b": [3.0, -3.0], "v": [0.5, -0.5], "c": 0.0},
     "stairs": {"w": [6.0, 6.0, 6.0], "b": [12.0, 0.0, -12.0], "v": [0.25, 0.25, 0.25], "c": 0.0},
     "random": None}[CASE]
if P is None:
    r = np.random.default_rng(3); P = {"w": r.normal(0, 1.5, 6), "b": r.normal(0, 2, 6), "v": r.normal(0, 0.5, 6), "c": 0.0}
P = {k: (np.asarray(v, float) if k != "c" else v) for k, v in P.items()}
xs = np.linspace(-3, 3, 241)
series = [{"name": "neuron %d" % (i + 1), "ys": predict(xs, {"w": P["w"][i:i+1], "b": P["b"][i:i+1], "v": P["v"][i:i+1], "c": 0.0}), "color": "teal", "width": 1.2} for i in range(len(P["w"]))]
series.append({"name": "sum", "ys": predict(xs, P), "color": "red", "width": 3})
VIZ = [{"type": "lines", "title": "each neuron's contribution (teal) and their sum (red)", "xlabel": "x", "ylabel": "y", "xs": xs, "ylim": [-1.5, 1.5], "series": series}]
`,
      cases: [{ id: 'one', label: '1 neuron' }, { id: 'bump', label: '2 → a bump' }, { id: 'stairs', label: '3 → stairs' }, { id: 'random', label: '6 random' }],
      watch: ['Two opposite steps (same w, opposite v) cancel far away and leave a bump in the middle.', 'Steep w makes sharp steps: that\'s how the network approximates jumps.'],
      failures: [
        { symptom: 'shape (N, k)', cause: 'Returned H or forgot to combine with v.', fix: '<code>H @ P["v"]</code>.' },
        { symptom: 'ValueError: shapes not aligned', cause: '<code>x * w</code> on arrays of different lengths.', fix: 'Use <code>np.outer</code>.' },
      ],
    },
    {
      title: 'Mean squared error',
      goal: R`Write <code>mse(yhat, y)</code>, the average squared difference.`,
      explain: R`<p>For regression (predicting numbers) the usual loss is the <strong>mean squared error</strong>: square each miss so positive and negative errors don't cancel and big misses count a lot more, then average.</p>`,
      math: R`$$\mathrm{mse}(\hat{\mathbf y}, \mathbf y) = \frac1N\sum_n(\hat y_n - y_n)^2$$`,
      starter: R`def mse(yhat, y):
    # TODO: mean of the squared differences
    ...
`,
      hints: [R`<code>return np.mean((yhat - y) ** 2)</code>`],
      solution: R`def mse(yhat, y):
    return np.mean((yhat - y) ** 2)
`,
      tests: R`
def t():
    r = float(need(mse(np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0, 5.0])), "mse"))
    if abs(r - 4.0) < 1e-9: return False, "got 4.0: that's the sum. Average it."
    if abs(r - 2 / 3) < 1e-9: return False, "got 0.667: you forgot to square the error."
    return abs(r - 4 / 3) < 1e-9, "got %.4f, expected 1.3333" % r
T.check("mse([1,2,3], [1,2,5]) = 4/3", t)
def t():
    r = float(mse(np.zeros(5), np.zeros(5)))
    return abs(r) < 1e-12, "mse = %s" % r if abs(r) < 1e-12 else "perfect predictions should give 0, got %s" % r
T.check("perfect -> 0", t)
def t():
    a = float(mse(np.array([1.0]), np.array([0.0]))); b = float(mse(np.array([-1.0]), np.array([0.0])))
    return a == b and a > 0, "both cost %s" % a if a == b and a > 0 else "+1 and -1 errors should cost the same: %s vs %s" % (a, b)
T.check("misses above and below cost the same", t)
`,
      viz: R`
x, y = make_curve("sine")
model = {"zero": np.zeros_like(x), "line": 0.3 * x, "close": 0.75 * np.sin(1.6 * x + 0.1)}[CASE]
VIZ = [{"type": "lines", "title": "mse = %.4f" % float(mse(model, y)), "xlabel": "x", "ylabel": "y", "xs": x, "ylim": [-1.5, 1.5],
        "series": [{"name": "target", "ys": y, "color": "gray", "dash": True}, {"name": "prediction", "ys": model, "color": "red"}],
        "residuals": True}]
`,
      cases: [{ id: 'zero', label: 'predict 0' }, { id: 'line', label: 'a line' }, { id: 'close', label: 'almost right' }],
      watch: ['The vertical gaps are the errors; mse averages their squares.'],
      failures: [{ symptom: 'too big by N', cause: 'Summed.', fix: '<code>np.mean</code>.' }, { symptom: 'can be negative', cause: 'Didn\'t square.', fix: '<code>** 2</code>.' }],
    },
    {
      title: 'Gradients for every knob',
      goal: R`Complete <code>grads(x, y, P)</code> for w, b, v and c, and pass the gradient check.`,
      explain: R`<p>Same backprop pattern as classification, with two changes: the output has no squash (so the output error is just \(2(\hat y - y)/N\)), and the hidden activation is tanh, whose slope is \(1 - \tanh^2\).</p>`,
      math: R`$$e_n = \tfrac{2}{N}(\hat y_n - y_n), \quad \frac{\partial L}{\partial \mathbf v} = H^\top\mathbf e, \quad \frac{\partial L}{\partial c} = \textstyle\sum_n e_n$$
        $$D = (\mathbf e\,\mathbf v^\top)\odot(1 - H^2), \quad \frac{\partial L}{\partial \mathbf w} = D^\top\mathbf x, \quad \frac{\partial L}{\partial \mathbf b} = \textstyle\sum_n D_n$$`,
      starter: R`def grads(x, y, P):
    H = np.tanh(np.outer(x, P["w"]) + P["b"])      # (N, k)
    yhat = H @ P["v"] + P["c"]
    e = 2 * (yhat - y) / len(y)                       # dLoss / dyhat, (N,)
    # TODO 1: dv = H.T @ e        dc = sum of e
    # TODO 2: D = np.outer(e, P["v"]) * (1 - H ** 2)     blame through tanh, (N, k)
    # TODO 3: dw = D.T @ x        db = D.sum(axis=0)
    ...
    return {"w": dw, "b": db, "v": dv, "c": dc}
`,
      hints: [R`The slope of tanh is <code>1 - H**2</code>, using the tanh output you already have.`, R`<code>dv = H.T @ e</code>, <code>dc = np.sum(e)</code>, <code>D = np.outer(e, P["v"]) * (1 - H ** 2)</code>, <code>dw = D.T @ x</code>, <code>db = D.sum(axis=0)</code>.`],
      solution: R`def grads(x, y, P):
    H = np.tanh(np.outer(x, P["w"]) + P["b"])
    yhat = H @ P["v"] + P["c"]
    e = 2 * (yhat - y) / len(y)
    D = np.outer(e, P["v"]) * (1 - H ** 2)
    return {"w": D.T @ x, "b": D.sum(axis=0), "v": H.T @ e, "c": np.sum(e)}
`,
      tests: R`
r = np.random.default_rng(2)
xg = r.uniform(-3, 3, 12); yg = np.sin(xg)
Pg = {"w": r.normal(0, 1, 4), "b": r.normal(0, 1, 4), "v": r.normal(0, 1, 4), "c": 0.3}
_g = need(grads(xg, yg, Pg), "grads")
loss = lambda: float(np.mean((predict(xg, Pg) - yg) ** 2))
for _key in ["v", "c", "w", "b"]:
    if _key == "c":
        c0 = Pg["c"]; Pg["c"] = c0 + 1e-5; a = loss(); Pg["c"] = c0 - 1e-5; cc = loss(); Pg["c"] = c0; _num = (a - cc) / 2e-5
    else:
        _num = num_grad(loss, Pg[_key])
    def t(key=_key, num=_num):
        mine = _g.get(key)
        if mine is None: return False, "missing key '%s'" % key
        e = rel_err(mine, num)
        return e < 1e-4, "relative error %.1e%s" % (e, diagnose(mine, num, 12))
    T.check("d%s matches the numerical gradient" % _key, t)
`,
      viz: R`
k = {"k2": 2, "k6": 6}[CASE]
r = np.random.default_rng(k); xg2 = r.uniform(-3, 3, 20); yg2 = np.sin(xg2)
P2 = {"w": r.normal(0, 1, k), "b": r.normal(0, 1, k), "v": r.normal(0, 1, k), "c": 0.1}
g2 = grads(xg2, yg2, P2)
loss2 = lambda: float(np.mean((predict(xg2, P2) - yg2) ** 2))
rows, oks = [], []
for key in ["v", "c", "w", "b"]:
    if key == "c":
        c0 = P2["c"]; P2["c"] = c0 + 1e-5; a = loss2(); P2["c"] = c0 - 1e-5; cc = loss2(); P2["c"] = c0; num = (a - cc) / 2e-5
    else:
        num = num_grad(loss2, P2[key])
    e = rel_err(g2[key], num); rows.append(["d" + key, np.array2string(np.atleast_1d(np.round(np.asarray(g2[key], float), 4))), "%.1e" % e]); oks.append(e < 1e-4)
VIZ = [{"type": "table", "title": "gradient check with %d neurons" % k, "columns": ["gradient", "yours", "rel. error"], "rows": rows, "ok": oks}]
`,
      cases: [{ id: 'k2', label: '2 neurons' }, { id: 'k6', label: '6 neurons' }],
      watch: ['dv and dc are the "output layer" and almost always right first; w and b need the tanh slope.'],
      failures: [{ symptom: 'w, b wrong but v, c right', cause: 'Forgot <code>(1 - H**2)</code>.', fix: 'Multiply by the tanh slope.' }, { symptom: '2× too small', cause: 'Lost the 2 from the square.', fix: '<code>e = 2 * (yhat - y) / N</code>.' }],
    },
    {
      title: 'Fit!',
      goal: R`Write the training loop <code>fit(x, y, n_hidden, lr, steps, seed)</code> and fit a wave with error below 0.01.`,
      explain: R`<p>Random starting bumps, then thousands of small downhill steps. Watch the individual neurons slide and stretch into place.</p>`,
      math: R`$$\theta \leftarrow \theta - \eta\,\frac{\partial\,\mathrm{mse}}{\partial\theta}, \qquad \theta \in \{\mathbf w, \mathbf b, \mathbf v, c\}$$`,
      starter: R`def fit(x, y, n_hidden=6, lr=0.05, steps=4000, seed=0):
    rng = np.random.default_rng(seed)
    P = {"w": rng.normal(0, 1.5, n_hidden), "b": rng.normal(0, 2, n_hidden),
         "v": rng.normal(0, 0.5, n_hidden), "c": 0.0}
    history = []
    for step in range(steps):
        # TODO 1: append mse(predict(x, P), y) to history
        # TODO 2: g = grads(x, y, P)
        # TODO 3: update every parameter in P
        pass
    return P, history
`,
      hints: [R`<code>for k in P: P[k] = P[k] - lr * g[k]</code>`],
      solution: R`def fit(x, y, n_hidden=6, lr=0.05, steps=4000, seed=0):
    rng = np.random.default_rng(seed)
    P = {"w": rng.normal(0, 1.5, n_hidden), "b": rng.normal(0, 2, n_hidden),
         "v": rng.normal(0, 0.5, n_hidden), "c": 0.0}
    history = []
    for step in range(steps):
        history.append(mse(predict(x, P), y))
        g = grads(x, y, P)
        for k in P:
            P[k] = P[k] - lr * g[k]
    return P, history
`,
      tests: R`
xs_, ys_ = make_curve("sine")
_P, _h = need(fit(xs_, ys_), "fit")
def t():
    h = np.asarray(_h, float)
    return len(h) == 4000 and h[-1] < h[0], "loss %.4f -> %.4f over %d steps" % (h[0], h[-1], len(h))
T.check("the error goes down", t)
def t():
    e = float(np.mean((predict(xs_, _P) - ys_) ** 2))
    return e < 0.01, "final error on the wave: %.4f (need < 0.01)" % e
T.check("fits the wave: error < 0.01", t)
_P1, _ = fit(xs_, ys_, n_hidden=1)
T.note("with 1 neuron the error is %.3f" % float(np.mean((predict(xs_, _P1) - ys_) ** 2)), "One bump can't make a wave. Capacity matters.")
`,
      viz: R`
kind, k, lr = {"sine": ("sine", 6, 0.05), "sine1": ("sine", 1, 0.05), "bump": ("bump", 6, 0.05), "step": ("step", 6, 0.05), "abs": ("abs", 6, 0.05), "fast": ("sine", 6, 0.6)}[CASE]
x, y = make_curve(kind)
with np.errstate(all="ignore"):
    P, h = (_P, _h) if CASE == "sine" else fit(x, y, k, lr)
xs = np.linspace(-3, 3, 241)
series = [{"name": "neuron %d" % (i + 1), "ys": P["v"][i] * np.tanh(P["w"][i] * xs + P["b"][i]), "color": "teal", "width": 1} for i in range(len(P["w"]))]
series.append({"name": "fit", "ys": predict(xs, P), "color": "red", "width": 3})
h = np.asarray(h, float)
title = "%s with %d neurons: error %.4f" % (kind, k, h[-1]) if np.isfinite(h[-1]) else "lr = %s: diverged, the error blew up to nan" % lr
VIZ = [{"type": "lines", "title": title, "xlabel": "x", "ylabel": "y", "xs": xs, "ylim": [-1.6, 1.6],
        "series": series, "points": [[float(a), float(b)] for a, b in zip(x, y)]},
       {"type": "lines", "title": "error during training (log scale)", "xlabel": "step", "ylabel": "mse", "xs": list(range(0, len(h), 20)), "logy": True,
        "series": [{"name": "mse", "ys": list(h[::20]), "color": "red"}]}]
`,
      cases: [{ id: 'sine', label: 'wave, 6 neurons' }, { id: 'sine1', label: 'wave, 1 neuron' }, { id: 'bump', label: 'bump' }, { id: 'step', label: 'step' }, { id: 'abs', label: 'valley' }, { id: 'fast', label: 'wave, lr = 0.6' }],
      watch: ['The error curve (log scale) shows long plateaus and sudden drops, just like XOR.', 'Step: the network can only approximate the jump with a steep tanh; the error stays above zero.', 'lr = 0.6: too big. The steps overshoot, grow, and the parameters blow up to nan (the chart says so).'],
      failures: [{ symptom: 'error flat', cause: 'Parameters not reassigned.', fix: '<code>P[k] = P[k] - lr * g[k]</code>.' }, { symptom: 'nan', cause: 'Learning rate too big.', fix: 'Lower lr.' }],
    },
    {
      title: 'Too good to be true: overfitting',
      goal: R`Write <code>split(x, y, test_frac, seed)</code> to hold out test points, then compare train vs test error as the network grows.`,
      explain: R`<p>Real data is noisy. A big enough network can pass through every training point, noise included, and draw a wild curve between them. The training error says "perfect"; new data says otherwise. That's <strong>overfitting</strong>.</p>
        <p>The fix starts with honesty: hide some points (the <em>test set</em>) during training and measure on them. You'll write the split; the experiment that trains 6 network sizes is given.</p>`,
      math: R`$$\text{train error} = \mathrm{mse}\big(\hat y(\mathbf x_\text{train}), \mathbf y_\text{train}\big)$$
        $$\text{test error} = \mathrm{mse}\big(\hat y(\mathbf x_\text{test}), \mathbf y_\text{test}\big)$$
        <p>As training continues, train error keeps falling. Test error falls too, then levels off or climbs: the network has started fitting the noise. The gap between the two measures how much it memorized, and stopping where test error is lowest is called <em>early stopping</em>.</p>`,
      starter: R`def split(x, y, test_frac=0.3, seed=0):
    """shuffle, then hold out test_frac of the points"""
    idx = np.random.default_rng(seed).permutation(len(x))
    n_test = int(round(len(x) * test_frac))
    # TODO: the first n_test shuffled indices are the test set, the rest are training
    ...
    return x_tr, y_tr, x_te, y_te
`,
      hints: [R`<code>te, tr = idx[:n_test], idx[n_test:]</code>, then index: <code>x[tr], y[tr], x[te], y[te]</code>.`],
      solution: R`def split(x, y, test_frac=0.3, seed=0):
    idx = np.random.default_rng(seed).permutation(len(x))
    n_test = int(round(len(x) * test_frac))
    te, tr = idx[:n_test], idx[n_test:]
    return x[tr], y[tr], x[te], y[te]
`,
      tests: R`
xa = np.arange(20.0); ya = xa * 10
_s = need(split(xa, ya, 0.3, 1), "split")
def t():
    xtr, ytr, xte, yte = _s
    return len(xte) == 6 and len(xtr) == 14, "sizes: %d train, %d test (expected 14, 6)" % (len(xtr), len(xte))
T.check("30% of 20 points -> 6 test, 14 train", t)
def t():
    xtr, ytr, xte, yte = _s
    if set(xtr) & set(xte): return False, "some points are in both sets: the test is no longer honest"
    ok = sorted(list(xtr) + list(xte)) == list(xa)
    return ok, "" if ok else "every point should appear exactly once"
T.check("no overlap, nothing lost", t)
def t():
    xtr, ytr, xte, yte = _s
    return np.allclose(ytr, xtr * 10) and np.allclose(yte, xte * 10), "x and y got separated: use the same indices for both"
T.check("x and y stay paired", t)
def t():
    a = split(xa, ya, 0.3, 1)[2]; b = split(xa, ya, 0.3, 1)[2]
    ok = np.array_equal(a, b)
    return ok, "" if ok else "the same seed should give the same split"
T.check("reproducible with a seed", t)
`,
      viz: R`
x, y = make_curve("sine", n=14, noise=0.3, seed=2)
xtr, ytr, xte, yte = split(x, y, 0.3, 0)
xs = np.linspace(-3, 3, 241)
err = lambda P, a, b: float(np.mean((predict(a, P) - b) ** 2))
pts_tr = [[float(a), float(b), "teal"] for a, b in zip(xtr, ytr)]
pts_te = [[float(a), float(b), "red"] for a, b in zip(xte, yte)]
if CASE == "size":
    sizes = [1, 2, 4, 8, 16, 32]
    tr_err, te_err, models = [], [], {}
    for k in sizes:
        P, _ = fit(xtr, ytr, n_hidden=k, lr=0.6 / k, steps=6000, seed=1)   # bigger nets need smaller steps
        models[k] = P; tr_err.append(err(P, xtr, ytr)); te_err.append(err(P, xte, yte))
    VIZ = [{"type": "bars", "title": "error by network size (noise level = 0.09)", "labels": [str(k) for k in sizes], "xlabel": "hidden neurons",
            "series": [{"name": "train", "values": tr_err, "color": "teal"}, {"name": "test", "values": te_err, "color": "red"}]},
           {"type": "lines", "title": "2 neurons (underfits) vs 32 neurons", "xlabel": "x", "ylabel": "y", "xs": xs, "ylim": [-1.8, 1.8],
            "series": [{"name": "truth", "ys": 0.8 * np.sin(1.6 * xs), "color": "gray", "dash": True},
                       {"name": "2 neurons", "ys": predict(xs, models[2]), "color": "blue"},
                       {"name": "32 neurons", "ys": predict(xs, models[32]), "color": "red"}],
            "points": pts_tr + pts_te}]
else:
    k, lr = 32, 0.6 / 32
    rng = np.random.default_rng(1)
    P = {"w": rng.normal(0, 1.5, k), "b": rng.normal(0, 2, k), "v": rng.normal(0, 0.5, k), "c": 0.0}
    steps_at, tr_h, te_h, best = [], [], [], (1e9, 0, None)
    for s in range(20001):
        if s % 200 == 0:
            a, b = err(P, xtr, ytr), err(P, xte, yte)
            steps_at.append(s); tr_h.append(a); te_h.append(b)
            if b < best[0]: best = (b, s, {kk: np.copy(v) for kk, v in P.items()})
        g = grads(xtr, ytr, P)
        for kk in P: P[kk] = P[kk] - lr * g[kk]
    VIZ = [{"type": "lines", "title": "32 neurons: error during training (log scale)", "xlabel": "step", "ylabel": "mse", "xs": steps_at[1:], "logy": True,
            "series": [{"name": "train", "ys": tr_h[1:], "color": "teal"}, {"name": "test", "ys": te_h[1:], "color": "red"}],
            "vline": best[1], "caption": "test error is lowest at step %d (%.3f) and ends at %.3f, while train error keeps falling to %.3f" % (best[1], best[0], te_h[-1], tr_h[-1])},
           {"type": "lines", "title": "stopped early vs trained to the end", "xlabel": "x", "ylabel": "y", "xs": xs, "ylim": [-1.8, 1.8],
            "series": [{"name": "truth", "ys": 0.8 * np.sin(1.6 * xs), "color": "gray", "dash": True},
                       {"name": "step %d (best test)" % best[1], "ys": predict(xs, best[2]), "color": "blue"},
                       {"name": "step 20000", "ys": predict(xs, P), "color": "red"}],
            "points": pts_tr + pts_te}]
`,
      cases: [{ id: 'size', label: 'vary the size' }, { id: 'time', label: 'vary training time (32 neurons)' }],
      watch: ['By size: 1–2 neurons underfit (both errors high). From 4 neurons up, training error drops far below the noise level (0.09) while test error stays about 5× higher: that gap is memorized noise.',
        'Over time: train error (teal) falls forever; test error (red) bottoms out, then climbs. The vertical line marks the best moment to stop: <em>early stopping</em>.',
        'In the fits, teal dots are training points, red are held-out test points. The late model bends toward teal noise and away from the red points.'],
      failures: [{ symptom: 'test error suspiciously low', cause: 'Test points leaked into training.', fix: 'Disjoint index sets.' }, { symptom: 'pairs scrambled', cause: 'Shuffled x and y separately.', fix: 'Index both with the same idx.' }],
    },
  ],
};

// ================================================================ challenge 3: go deep
const DEEP = {
  id: 'deep', title: 'Go deep: a spiral', level: 'intermediate', time: '45–60 min', icon: '꩜',
  tagline: 'Any depth, any activation, mini-batches. Learn why initialization and activation choice make or break deep nets.',
  goal: R`Generalize to networks of any depth, find out why naive initialization makes deep networks dead on arrival, and train a 2-hidden-layer ReLU network to untangle two interleaved spirals.`,
  build: ['tanh / ReLU / sigmoid with derivatives', 'scaled ("Xavier / He") initialization', 'forward and backward passes for any number of layers', 'mini-batch stochastic gradient descent'],
  learn: ['vanishing and exploding signals', 'vanishing gradients with sigmoid', 'why SGD uses mini-batches', 'how depth bends decision boundaries'],
  prereq: 'Comfortable with NumPy. The XOR challenge (or the article) first is recommended.',
  steps: [
    {
      title: 'Activations and their slopes',
      goal: R`Write <code>act(name)</code> returning a pair <code>(f, df)</code> for "tanh" and "relu" (sigmoid is given).`,
      explain: R`<p>Deep networks need an activation (forward) and its derivative (backward). We return both as functions of \(z\). ReLU, \(\max(0, z)\), is the modern default; tanh is smooth and zero-centred.</p>`,
      math: R`$$\tanh'(z) = 1 - \tanh^2 z, \qquad \sigma'(z) = \sigma(z)\big(1-\sigma(z)\big)$$
        $$\mathrm{ReLU}(z) = \max(0, z), \qquad \mathrm{ReLU}'(z) = \begin{cases}1 & z > 0\\ 0 & z \le 0\end{cases}$$`,
      starter: R`import numpy as np

def act(name):
    """returns (f, df): the activation and its derivative, both functions of z"""
    if name == "sigmoid":
        f = lambda z: 1 / (1 + np.exp(-np.clip(z, -500, 500)))
        return f, lambda z: f(z) * (1 - f(z))
    if name == "tanh":
        # TODO: return (np.tanh, derivative of tanh)
        ...
    if name == "relu":
        # TODO: return (max(0, z), 1 where z > 0 else 0) as element-wise functions
        ...
    raise ValueError(name)
`,
      hints: [R`<code>np.maximum(0, z)</code> is element-wise max. <code>(z > 0).astype(float)</code> gives 1.0/0.0.`, R`<code>return np.tanh, lambda z: 1 - np.tanh(z) ** 2</code> and <code>return lambda z: np.maximum(0, z), lambda z: (z > 0).astype(float)</code>.`],
      solution: R`import numpy as np

def act(name):
    if name == "sigmoid":
        f = lambda z: 1 / (1 + np.exp(-np.clip(z, -500, 500)))
        return f, lambda z: f(z) * (1 - f(z))
    if name == "tanh":
        return np.tanh, lambda z: 1 - np.tanh(z) ** 2
    if name == "relu":
        return lambda z: np.maximum(0, z), lambda z: (z > 0).astype(float)
    raise ValueError(name)
`,
      tests: R`
zt = np.array([-2.0, -0.5, 0.3, 1.7])
for _n in ["tanh", "relu", "sigmoid"]:
    def t(n=_n):
        pair = need(act(n), "act('%s')" % n)
        f, df = pair
        num = (f(zt + 1e-6) - f(zt - 1e-6)) / 2e-6
        ok = np.allclose(df(zt), num, atol=1e-5)
        return ok, "df %s vs numerical %s" % (np.round(df(zt), 4), np.round(num, 4))
    T.check("%s: derivative matches the slope" % _n, t)
def t():
    f, _ = act("relu")
    r = f(zt)
    return np.allclose(r, [0, 0, 0.3, 1.7]), "relu(%s) = %s" % (zt, r)
T.check("relu zeroes the negatives", t)
`,
      viz: R`
f, df = act(CASE)
zs = np.linspace(-4, 4, 201)
VIZ = [{"type": "lines", "title": CASE, "xlabel": "z", "ylabel": "", "xs": zs, "ylim": [-1.5, 2.5],
        "series": [{"name": CASE, "ys": f(zs), "color": "red", "width": 2.5}, {"name": "slope", "ys": df(zs), "color": "teal", "dash": True}]}]
`,
      cases: [{ id: 'tanh', label: 'tanh' }, { id: 'relu', label: 'ReLU' }, { id: 'sigmoid', label: 'sigmoid' }],
      watch: ['Sigmoid\'s slope never exceeds 0.25. Multiply ten of those together and the gradient is ~1e-6: step 4 shows it.', 'ReLU\'s slope is exactly 1 for positive inputs: gradients pass through undiminished.'],
      failures: [{ symptom: 'relu slope wrong at negatives', cause: 'Returned z for negatives.', fix: '<code>np.maximum(0, z)</code>.' }],
    },
    {
      title: 'Initialization that survives depth',
      goal: R`Write <code>init_net(sizes, act_name, seed)</code> with weights scaled by \(\sqrt{1/n_\text{in}}\) (or \(\sqrt{2/n_\text{in}}\) for ReLU).`,
      explain: R`<p>A network is a list of layers <code>[(W, b), ...]</code>, with <code>W</code> of shape <code>(n_out, n_in)</code>. If weights are too big, signals grow at every layer and activations saturate; too small, they fade to zero. Either way a deep network can't learn.</p>
        <p>Scaling the random weights by \(1/\sqrt{n_\text{in}}\) keeps the signal's size roughly constant from layer to layer ("Xavier"). ReLU zeroes half its inputs, so it needs \(\sqrt{2/n_\text{in}}\) ("He").</p>`,
      math: R`$$W_{ij} \sim \mathcal N\!\Big(0, \frac{g}{n_\text{in}}\Big), \qquad \mathbf b = 0$$
        <p>with \(g = 1\) for tanh and sigmoid, \(g = 2\) for ReLU.</p>
        <p>Why: \(z_i = \sum_j W_{ij}a_j\) sums \(n_\text{in}\) random terms, so its variance is \(n_\text{in}\cdot\mathrm{Var}(W)\cdot\mathrm{Var}(a)\). Choosing \(\mathrm{Var}(W) = 1/n_\text{in}\) makes that factor 1.</p>`,
      starter: R`def init_net(sizes, act_name="tanh", seed=0):
    """sizes like [2, 16, 16, 1] -> list of (W, b) with W of shape (n_out, n_in)"""
    rng = np.random.default_rng(seed)
    layers = []
    for n_in, n_out in zip(sizes[:-1], sizes[1:]):
        # TODO 1: scale = sqrt(1 / n_in), or sqrt(2 / n_in) if act_name == "relu"
        # TODO 2: W = rng.normal(0, scale, (n_out, n_in)),  b = np.zeros(n_out)
        # TODO 3: layers.append((W, b))
        ...
    return layers
`,
      hints: [R`<code>scale = np.sqrt((2 if act_name == "relu" else 1) / n_in)</code>`],
      solution: R`def init_net(sizes, act_name="tanh", seed=0):
    rng = np.random.default_rng(seed)
    layers = []
    for n_in, n_out in zip(sizes[:-1], sizes[1:]):
        scale = np.sqrt((2 if act_name == "relu" else 1) / n_in)
        layers.append((rng.normal(0, scale, (n_out, n_in)), np.zeros(n_out)))
    return layers
`,
      tests: R`
_n = need(init_net([2, 400, 300, 1], "tanh", 0), "init_net")
def t():
    shapes = [(np.shape(W), np.shape(b)) for W, b in _n]
    return shapes == [((400, 2), (400,)), ((300, 400), (300,)), ((1, 300), (1,))], "shapes %s" % shapes
T.check("layer shapes: W is (n_out, n_in)", t)
def t():
    s = float(np.std(_n[1][0])); e = np.sqrt(1 / 400)
    if abs(s - 1) < 0.1: return False, "std of W is %.3f: that's unscaled N(0, 1). Multiply by sqrt(1/n_in)." % s
    return abs(s - e) / e < 0.1, "std of the 400 -> 300 weights: %.4f, expected %.4f" % (s, e)
T.check("tanh: std = sqrt(1 / n_in)", t)
def t():
    s = float(np.std(init_net([2, 400, 300, 1], "relu", 0)[1][0])); e = np.sqrt(2 / 400)
    return abs(s - e) / e < 0.1, "relu std %.4f, expected %.4f" % (s, e)
T.check("relu: std = sqrt(2 / n_in)", t)
def t():
    ok = all(np.all(b == 0) for _, b in _n)
    return ok, "" if ok else "biases should start at zero"
T.check("biases start at zero", t)
`,
      viz: R`
name = CASE
f, _ = act(name)
X = np.random.default_rng(0).normal(size=(500, 64))
depth = 10
def run(layers):
    a, out = X, []
    for W, b in layers:
        a = f(a @ W.T + b); out.append(float(np.std(a)))
    return out
r = np.random.default_rng(1)
yours = run(init_net([64] * (depth + 1), name, 0))
big = run([(r.normal(0, 1, (64, 64)), np.zeros(64)) for _ in range(depth)])
small = run([(r.normal(0, 0.05, (64, 64)), np.zeros(64)) for _ in range(depth)])
VIZ = [{"type": "bars", "title": "spread (std) of activations at each of 10 layers, %s" % name, "labels": [str(i + 1) for i in range(depth)], "xlabel": "layer",
        "series": [{"name": "N(0, 1)", "values": big, "color": "gray"}, {"name": "yours (scaled)", "values": yours, "color": "red"}, {"name": "N(0, 0.05)", "values": small, "color": "blue"}]}]
`,
      cases: [{ id: 'tanh', label: 'tanh' }, { id: 'relu', label: 'ReLU' }],
      watch: ['Gray (unscaled): tanh activations saturate at ±1 (std ≈ 1, all slopes ≈ 0); ReLU explodes.', 'Blue (too small): the signal dies within a few layers.', 'Red (yours): stays in a healthy range through all 10 layers. Steady for ReLU; for tanh it shrinks slowly, but nowhere near as fast as blue.'],
      failures: [{ symptom: 'std ≈ 1', cause: 'Forgot to scale.', fix: '<code>rng.normal(0, scale, ...)</code>.' }, { symptom: 'shape (n_in, n_out)', cause: 'Swapped dimensions.', fix: 'W is (n_out, n_in).' }],
    },
    {
      title: 'Forward through any depth',
      goal: R`Write <code>forward(X, net, act_name)</code> returning all activations and pre-activations, with a sigmoid on the last layer.`,
      explain: R`<p>Loop over layers: weighted sum \(Z = A W^\top + b\), then activation. Keep every \(A\) and \(Z\): backward needs them. The last layer uses a sigmoid so the output is a probability, shape <code>(N, 1)</code>.</p>`,
      math: R`$$A^{(0)} = X, \qquad Z^{(\ell)} = A^{(\ell-1)}W^{(\ell)\top} + \mathbf b^{(\ell)}$$
        $$A^{(\ell)} = \begin{cases} f(Z^{(\ell)}) & \ell < L \\ \sigma(Z^{(L)}) & \ell = L\end{cases}$$`,
      starter: R`def forward(X, net, act_name="tanh"):
    """returns (A, Z): A = [X, A1, ..., A_L] (len(net) + 1 arrays), Z = [Z1, ..., Z_L]"""
    f, _ = act(act_name)
    sigmoid, _ = act("sigmoid")
    A, Z = [X], []
    for i, (W, b) in enumerate(net):
        z = A[-1] @ W.T + b
        Z.append(z)
        # TODO: append f(z) for hidden layers, sigmoid(z) for the last one (i == len(net) - 1)
        ...
    return A, Z
`,
      hints: [R`<code>A.append(sigmoid(z) if i == len(net) - 1 else f(z))</code>`],
      solution: R`def forward(X, net, act_name="tanh"):
    f, _ = act(act_name)
    sigmoid, _ = act("sigmoid")
    A, Z = [X], []
    for i, (W, b) in enumerate(net):
        z = A[-1] @ W.T + b
        Z.append(z)
        A.append(sigmoid(z) if i == len(net) - 1 else f(z))
    return A, Z
`,
      tests: R`
netf = init_net([2, 5, 4, 1], "tanh", 3)
Xf = np.random.default_rng(0).normal(size=(7, 2))
_A, _Z = need(forward(Xf, netf, "tanh"), "forward")
def t():
    return len(_A) == 4 and len(_Z) == 3, "len(A) = %d (want 4), len(Z) = %d (want 3)" % (len(_A), len(_Z))
T.check("one activation per layer, plus the input", t)
def t():
    return [np.shape(a) for a in _A] == [(7, 2), (7, 5), (7, 4), (7, 1)], "shapes %s" % [np.shape(a) for a in _A]
T.check("shapes", t)
def t():
    a = Xf
    for i, (W, b) in enumerate(netf):
        z = a @ W.T + b; a = 1 / (1 + np.exp(-z)) if i == 2 else np.tanh(z)
    if np.all((np.asarray(_A[-1]) >= -1) & (np.asarray(_A[-1]) <= 1)) and np.any(np.asarray(_A[-1]) < 0): return False, "the output has negative values: use the sigmoid on the last layer"
    return np.allclose(_A[-1], a), "output %s, expected %s" % (np.round(np.ravel(_A[-1]), 4), np.round(np.ravel(a), 4))
T.check("output is a sigmoid probability, values correct", t)
`,
      viz: R`
depth = {"d1": 1, "d3": 3, "d6": 6}[CASE]
for name in ["tanh"]:
    net = init_net([2] + [16] * depth + [1], name, 2)
    net = [(W * 2.5, b) for W, b in net]   # exaggerate the weights so the random function is visible
    A, _ = forward(GRID, net, name)
VIZ = [{"type": "boundary", "title": "a random %d-hidden-layer tanh network" % depth, "res": GRID_RES, "grid": A[-1][:, 0], "points": [],
        "caption": "no training: just the shape a random network of this depth computes"}]
`,
      cases: [{ id: 'd1', label: '1 hidden layer' }, { id: 'd3', label: '3 hidden layers' }, { id: 'd6', label: '6 hidden layers' }],
      watch: ['Deeper random networks already draw more intricate, folded boundaries. Depth composes bends.'],
      failures: [{ symptom: 'output not in (0, 1)', cause: 'Used f on the last layer.', fix: 'Sigmoid on the output.' }, { symptom: 'len(A) wrong', cause: 'Appending twice or not at all.', fix: 'One append per layer.' }],
    },
    {
      title: 'Backward through any depth',
      goal: R`Write <code>backward(A, Z, y, net, act_name)</code> returning <code>[(dW, db), ...]</code> for every layer, and pass the gradient check.`,
      explain: R`<p>Start with the output blame \((p - y)/N\). For each layer from last to first: its weight gradient is "blame × the input it saw" (\(\delta^\top A^{(\ell-1)}\)); then pass the blame back through the weights and the activation's slope.</p>`,
      math: R`$$\delta^{(L)} = \frac{\mathbf p - \mathbf y}{N}, \qquad \frac{\partial L}{\partial W^{(\ell)}} = \delta^{(\ell)\top}A^{(\ell-1)}, \quad \frac{\partial L}{\partial \mathbf b^{(\ell)}} = \textstyle\sum_n\delta^{(\ell)}_n$$
        $$\delta^{(\ell-1)} = \big(\delta^{(\ell)}W^{(\ell)}\big)\odot f'\big(Z^{(\ell-1)}\big)$$`,
      starter: R`def backward(A, Z, y, net, act_name="tanh"):
    """gradients [(dW, db), ...] of log-loss(A[-1][:, 0], y), one pair per layer"""
    _, df = act(act_name)
    N = len(y)
    delta = (A[-1][:, 0] - y)[:, None] / N           # (N, 1)
    grads = [None] * len(net)
    for l in reversed(range(len(net))):
        W, b = net[l]
        # TODO 1: grads[l] = (delta.T @ A[l], delta.sum(axis=0))
        # TODO 2: if l > 0: delta = (delta @ W) * df(Z[l - 1])
        ...
    return grads
`,
      hints: [R`Note the indexing: layer <code>l</code> reads <code>A[l]</code> (its input) and produced <code>Z[l]</code>. The previous layer's pre-activation is <code>Z[l - 1]</code>.`, R`Compute <code>grads[l]</code> <em>before</em> overwriting <code>delta</code>.`],
      solution: R`def backward(A, Z, y, net, act_name="tanh"):
    _, df = act(act_name)
    N = len(y)
    delta = (A[-1][:, 0] - y)[:, None] / N
    grads = [None] * len(net)
    for l in reversed(range(len(net))):
        W, b = net[l]
        grads[l] = (delta.T @ A[l], delta.sum(axis=0))
        if l > 0:
            delta = (delta @ W) * df(Z[l - 1])
    return grads
`,
      tests: R`
def _check(name, sizes, seed):
    r = np.random.default_rng(seed)
    X = r.normal(size=(12, 2)); y = (r.random(12) > 0.5).astype(float)
    net = init_net(sizes, name, seed)
    net = [(W, r.normal(0, 0.3, b.shape)) for W, b in net]
    A, Z = forward(X, net, name)
    g = need(backward(A, Z, y, net, name), "backward")
    loss = lambda: log_loss(forward(X, net, name)[0][-1][:, 0], y)
    worst, where, per = 0.0, "", []
    for l, (W, b) in enumerate(net):
        el = 0.0
        for nm, arr, mine in [("W", W, g[l][0]), ("b", b, g[l][1])]:
            e = rel_err(mine, num_grad(loss, arr))
            el = max(el, e)
            if e > worst: worst, where = e, "layer %d d%s" % (l + 1, nm)
        per.append(el)
    tip = ""
    if worst >= 1e-4 and per[-1] < 1e-4:
        tip = ". The last layer is right, so the bug is in passing the blame back: delta = (delta @ W) * df(Z[l - 1])"
    elif worst >= 1e-4:
        tip = ". Even the last layer is off: check the starting delta and grads[l] = (delta.T @ A[l], ...)"
    return worst < 1e-4, "worst relative error %.1e (%s)%s" % (worst, where, tip)
T.check("tanh, 2 hidden layers", lambda: _check("tanh", [2, 5, 4, 1], 1))
T.check("relu, 3 hidden layers", lambda: _check("relu", [2, 6, 5, 4, 1], 2))
T.check("sigmoid, 1 hidden layer", lambda: _check("sigmoid", [2, 3, 1], 3))
`,
      viz: R`
name = CASE
r = np.random.default_rng(0)
X, y = make_data("spiral", 200, 0.1, 0)
net = init_net([2] + [16] * 6 + [1], name, 0)
A, Z = forward(X, net, name)
g = backward(A, Z, y, net, name)
mags = [float(np.mean(np.abs(dW))) for dW, _ in g]
VIZ = [{"type": "bars", "title": "average |dW| per layer, 6 hidden layers, %s" % name, "labels": [str(i + 1) for i in range(len(mags))], "xlabel": "layer (1 = closest to the input)", "logy": True,
        "series": [{"name": "|dW|", "values": mags, "color": "red"}]}]
`,
      cases: [{ id: 'tanh', label: 'tanh' }, { id: 'relu', label: 'ReLU' }, { id: 'sigmoid', label: 'sigmoid' }],
      watch: ['Sigmoid: the first layer\'s gradients are tens of thousands of times smaller than the last layer\'s (note the log scale). That\'s the <strong>vanishing gradient</strong> problem that stalled deep learning for years: early layers barely learn.', 'tanh and ReLU keep gradient sizes within a small factor across all layers.'],
      failures: [{ symptom: 'last layer right, others wrong', cause: 'Wrong Z index or missing df.', fix: '<code>df(Z[l - 1])</code>.' }, { symptom: 'all layers wrong', cause: 'Overwrote delta before computing grads[l].', fix: 'Gradients first, then pass back.' }],
    },
    {
      title: 'Mini-batch SGD: untangle the spiral',
      goal: R`Write <code>train(X, y, sizes, act_name, lr, epochs, batch, seed)</code> with shuffled mini-batches. Reach 95% on circle (tanh) and 90% on the spiral (ReLU).`,
      explain: R`<p>Instead of computing the gradient on all points per step, take a random <strong>mini-batch</strong> (here 32 points), step, and move on. One pass over the data is an <em>epoch</em>. Many cheap, noisy steps beat few exact ones, and the noise helps escape bad spots.</p>`,
      math: R`$$\text{for each batch } \mathcal B: \quad \theta \leftarrow \theta - \eta\,\nabla_\theta\,\frac{1}{|\mathcal B|}\sum_{n\in\mathcal B}\ell_n$$`,
      starter: R`def train(X, y, sizes, act_name="tanh", lr=0.5, epochs=300, batch=32, seed=0):
    rng = np.random.default_rng(seed)
    net = init_net(sizes, act_name, seed)
    history = []
    for epoch in range(epochs):
        order = rng.permutation(len(X))
        for s in range(0, len(X), batch):
            idx = order[s:s + batch]
            # TODO 1: A, Z = forward on X[idx]
            # TODO 2: grads = backward(A, Z, y[idx], net, act_name)
            # TODO 3: for each layer l: W -= lr * dW, b -= lr * db   (in place)
            ...
        A, _ = forward(X, net, act_name)
        history.append(log_loss(A[-1][:, 0], y))   # full-data loss once per epoch
    return net, history
`,
      hints: [R`In-place updates work because W and b are arrays: <code>for (W, b), (dW, db) in zip(net, grads): W -= lr * dW; b -= lr * db</code>.`],
      solution: R`def train(X, y, sizes, act_name="tanh", lr=0.5, epochs=300, batch=32, seed=0):
    rng = np.random.default_rng(seed)
    net = init_net(sizes, act_name, seed)
    history = []
    for epoch in range(epochs):
        order = rng.permutation(len(X))
        for s in range(0, len(X), batch):
            idx = order[s:s + batch]
            A, Z = forward(X[idx], net, act_name)
            grads = backward(A, Z, y[idx], net, act_name)
            for (W, b), (dW, db) in zip(net, grads):
                W -= lr * dW
                b -= lr * db
        A, _ = forward(X, net, act_name)
        history.append(log_loss(A[-1][:, 0], y))
    return net, history
`,
      tests: R`
_cache = {}
def run(kind, sizes, name="tanh", lr=0.5, epochs=300):
    key = (kind, tuple(sizes), name, lr, epochs)
    if key not in _cache:
        X, y = make_data(kind, 200, 0.1, 0)
        net, h = train(X, y, sizes, name, lr, epochs, 32, 0)
        _cache[key] = (X, y, net, h)
    return _cache[key]
def t():
    X, y, net, h = run("circle", [2, 8, 1])
    return acc(forward(X, net)[0][-1][:, 0], y) >= 0.95, "circle accuracy %.0f%%" % (100 * acc(forward(X, net)[0][-1][:, 0], y))
T.check("circle, [2, 8, 1]: accuracy >= 95%", t)
def t():
    X, y, net, h = run("spiral", [2, 16, 16, 1], "relu", 0.2, 300)
    a = acc(forward(X, net, "relu")[0][-1][:, 0], y)
    return a >= 0.9, "spiral accuracy %.0f%%" % (100 * a)
T.check("spiral, [2, 16, 16, 1] with ReLU: accuracy >= 90%", t)
`,
      viz: R`
cfg = {"circle": ("circle", [2, 8, 1], "tanh", 0.5, 300), "spiral": ("spiral", [2, 16, 16, 1], "relu", 0.2, 300), "wide": ("spiral", [2, 128, 1], "relu", 0.2, 300),
       "deep": ("spiral", [2, 16, 16, 16, 16, 1], "relu", 0.1, 300), "tanh": ("spiral", [2, 16, 16, 1], "tanh", 0.5, 300),
       "sigdeep": ("spiral", [2, 16, 16, 16, 16, 1], "sigmoid", 0.5, 300)}[CASE]
X, y, net, h = run(cfg[0], cfg[1], cfg[2], cfg[3], cfg[4])
A, _ = forward(GRID, net, cfg[2])
VIZ = [{"type": "boundary", "title": "%s, sizes %s, %s" % (cfg[0], cfg[1], cfg[2]), "res": GRID_RES, "grid": A[-1][:, 0], "points": pts(X, y),
        "caption": "accuracy %.0f%%" % (100 * acc(forward(X, net, cfg[2])[0][-1][:, 0], y))},
       {"type": "lines", "title": "loss per epoch", "xlabel": "epoch", "ylabel": "loss", "xs": list(range(len(h))), "ylim": [0, 0.8], "series": [{"name": "loss", "ys": h, "color": "red"}]}]
`,
      cases: [{ id: 'circle', label: 'circle (tanh)' }, { id: 'spiral', label: 'spiral: ReLU 16×16' }, { id: 'wide', label: 'spiral: 1 layer of 128' }, { id: 'deep', label: 'spiral: ReLU, 4 layers' }, { id: 'tanh', label: 'spiral: tanh 16×16' }, { id: 'sigdeep', label: 'spiral: sigmoid, 4 layers' }],
      watch: ['Two ReLU layers of 16 untangle the spiral. One layer of 128 has more neurons and more weights, yet stalls far lower: depth helps more than width here, because each layer folds the plane again.',
        'ReLU boundaries are made of straight segments: each ReLU neuron contributes a crease.',
        'Same architecture with tanh learns much more slowly in 300 epochs; with 4 sigmoid layers it doesn\'t learn at all (vanishing gradients, as step 4 predicted).'],
      failures: [{ symptom: 'loss doesn\'t move', cause: 'Updates applied to copies (e.g. <code>W = W - ...</code> creates a new array not stored in net).', fix: 'Update in place with <code>-=</code>.' }, { symptom: 'IndexError', cause: 'Using the whole y with a batch of X.', fix: '<code>y[idx]</code>.' }],
    },
  ],
};

CHALLENGES.push(XOR, CURVE, DEEP);

// ---------------------------------------------------------------- probes: tiny calls whose values are shown as tables
// fn: the function to look inside (its inputs, every local variable at return, its return value); code: python
Object.assign(PROBES, {
  xor: [
    { fn: 'sigmoid', note: 'sigmoid on 5 numbers, including two extremes', code: R`sigmoid(np.array([-1000.0, -2.0, 0.0, 2.0, 1000.0]))` },
    { fn: 'neuron', note: 'neuron on 4 points, w = (3, 2.5), b = 0', code: R`X = np.array([[0.5, 0.5], [-0.5, -0.5], [0.5, -0.5], [-0.2, 0.1]])
neuron(X, np.array([3.0, 2.5]), 0.0)` },
    { fn: 'bce', note: '4 predictions vs. 4 labels (one confidently wrong, one exactly 1)', code: R`bce(np.array([0.9, 0.2, 0.99, 1.0]), np.array([1.0, 0.0, 0.0, 1.0]))` },
    { fn: 'neuron_grad', note: 'gradient on 4 points with w = (1, −1), b = 0.5', code: R`X = np.array([[0.5, 0.5], [-0.5, -0.5], [0.5, -0.5], [-0.2, 0.1]])
y = np.array([1.0, 0.0, 1.0, 0.0])
neuron_grad(X, y, np.array([1.0, -1.0]), 0.5)` },
    { fn: 'train_neuron', note: 'values at the end of training on 6 blob points, 30 steps', code: R`X, y = make_data("blobs", 6, 0.1, 1)
train_neuron(X, y, lr=1.0, steps=30)` },
    { fn: 'forward', note: 'forward on the 4 corners with the hand-wired XOR weights', code: R`X = np.array([[0.5, 0.5], [-0.5, -0.5], [0.5, -0.5], [-0.5, 0.5]])
forward(X, XOR_HAND)` },
    { fn: 'backward', note: 'backward on 4 points, 2 hidden neurons (W1 scaled down so nothing is saturated)', code: R`X = np.array([[0.5, 0.5], [-0.5, -0.5], [0.5, -0.5], [-0.5, 0.5]])
y = np.array([0.0, 0.0, 1.0, 1.0])
P = dict(XOR_HAND, W1=XOR_HAND["W1"] * 0.3)
p, H = forward(X, P)
backward(X, y, P, p, H)` },
    { fn: 'train', note: 'values at the end of training on 8 XOR points, 3 hidden, 300 steps', code: R`X, y = make_data("xor", 8, 0.1, 0)
train(X, y, n_hidden=3, lr=2.0, steps=300)` },
  ],
  curve: [
    { fn: 'predict', note: '5 inputs, 3 hidden neurons', code: R`P = {"w": np.array([1.0, 2.0, -1.0]), "b": np.array([0.0, -1.0, 0.5]), "v": np.array([1.0, 0.5, -1.0]), "c": 0.1}
predict(np.linspace(-2, 2, 5), P)` },
    { fn: 'mse', note: '4 predictions vs. 4 targets', code: R`mse(np.array([0.5, 1.0, -0.2, 0.0]), np.array([0.4, 1.5, -0.2, 1.0]))` },
    { fn: 'grads', note: '5 points of the wave, 3 hidden neurons', code: R`x = np.linspace(-2, 2, 5)
y = 0.8 * np.sin(1.6 * x)
P = {"w": np.array([1.0, 2.0, -1.0]), "b": np.array([0.0, -1.0, 0.5]), "v": np.array([1.0, 0.5, -1.0]), "c": 0.1}
grads(x, y, P)` },
    { fn: 'fit', note: 'values at the end of fitting 9 wave points, 3 neurons, 300 steps', code: R`x, y = make_curve("sine", 9)
fit(x, y, n_hidden=3, lr=0.05, steps=300)` },
    { fn: 'split', note: 'splitting 10 points, 30% test', code: R`x = np.linspace(-3, 3, 10)
split(x, x ** 2, test_frac=0.3)` },
  ],
  deep: [
    { fn: '', note: 'each activation and its slope on 5 inputs', code: R`z = np.array([-3.0, -1.0, 0.0, 1.0, 3.0])
for nm in ["sigmoid", "tanh", "relu"]:
    f, df = act(nm)
    show(nm, np.stack([z, f(z), df(z)]), rows=["z", nm + "(z)", "slope"], cols=[""] * 5)` },
    { fn: 'init_net', note: 'a [2, 4, 3, 1] tanh network', code: R`init_net([2, 4, 3, 1], "tanh", seed=0)` },
    { fn: 'forward', note: '4 points through a [2, 3, 3, 1] tanh network', code: R`X = np.array([[0.5, 0.5], [-0.5, -0.5], [0.5, -0.5], [-0.5, 0.5]])
forward(X, init_net([2, 3, 3, 1], "tanh", 0), "tanh")` },
    { fn: 'backward', note: '4 points, [2, 3, 3, 1] tanh network', code: R`X = np.array([[0.5, 0.5], [-0.5, -0.5], [0.5, -0.5], [-0.5, 0.5]])
y = np.array([0.0, 0.0, 1.0, 1.0])
net = init_net([2, 3, 3, 1], "tanh", 0)
A, Z = forward(X, net, "tanh")
backward(A, Z, y, net, "tanh")` },
    { fn: 'train', note: 'values at the end of 5 epochs on 16 spiral points, [2, 4, 4, 1] ReLU, batches of 8', code: R`X, y = make_data("spiral", 16, 0.1, 0)
train(X, y, [2, 4, 4, 1], "relu", lr=0.2, epochs=5, batch=8)` },
  ],
});
for (const ch of [XOR, CURVE, DEEP]) ch.steps.forEach((s, i) => { s.probe = PROBES[ch.id][i]; });
