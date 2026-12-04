// The "Fold the paper" workshop: a network as a machine that moves, bends and folds the sheet the data lives on.
// Companion to the article ../neural.folds/. Loaded after /lib/ia/workshop/core.js (uses R, CHALLENGES, PROBES).
// Never use a backtick or "${" inside these strings.

const WS = {
  name: 'fold the paper workshop',
  hook: '<p class="hook">In <a href="../neural.folds/">Folding space</a> we watched a network stretch, bend and fold the paper the data is printed on. Now you write those moves yourself, in Python, one small step at a time: the matrix that warps the sheet, the bend, the fold, and the one straight cut. Then you use them to cut a star out of the paper, count the flat pieces a network makes, and find how many neurons it takes to untangle a ring.</p>'
    + '<p class="small">Read <a href="../neural.folds/">Folding space</a> first: it has the pictures, this is where you build them. Never written a network before? Start with the <a href="../nn.workshop/">neural network workshop</a>.</p>',
};

const FOLD = {
  id: 'fold', title: 'Fold the paper', level: 'beginner+', time: '45–60 min', icon: '✂',
  tagline: 'See a network as something that moves the paper. Warp it, bend it, fold it, then cut a star out with one straight cut.',
  goal: R`Build every move a layer makes on the plane: the matrix that warps it, the activation that bends it, and the ReLU fold. Then fold and cut a star with one straight cut, count the flat pieces a network makes, and find out how many neurons it takes to pull the middle out of a ring.`,
  build: ['a layer as a map that moves every point at once', 'tanh, ReLU and the fold |z| = relu(z) + relu(−z)', 'a fold as one ReLU plus a skip connection', 'fold-and-cut: a network that cuts out any polygon', 'a counter for the flat pieces of a ReLU network', 'an experiment: the smallest width that untangles a ring'],
  learn: ['why a matrix alone can never curve a boundary', 'where ReLU creases the paper', 'why depth multiplies what one cut can do', 'why hidden layers are often wider than their input'],
  prereq: 'Comfortable with NumPy arrays and @. The article "Folding space" is the visual companion.',
  steps: [
    // ------------------------------------------------------------------ 1
    {
      title: 'A matrix moves the paper',
      goal: R`Write <code>transform(X, W, b)</code>: move every point (each row of <code>X</code>) with the matrix <code>W</code> and the shift <code>b</code>.`,
      explain: R`<p>A layer with two neurons gives every point two new numbers: \(\mathbf{x}' = W\mathbf{x} + \mathbf{b}\). Do that for <em>every</em> point of the sheet at once and you have moved the sheet. With the points as rows of <code>X</code>, one matrix multiply does them all.</p>
        <p>The first column of \(W\) is where the step "one to the right" lands, the second column where "one up" lands. Everything else follows. Straight lines stay straight, and every square of the grid becomes the same parallelogram, \(|\det W|\) times its old area.</p>`,
      math: R`$$X' = X\,W^\top + \mathbf{b}, \qquad \text{area} \times |\det W|, \quad \det W = w_{11}w_{22} - w_{12}w_{21}$$`,
      starter: R`import numpy as np

def transform(X, W, b):
    """move every point: X is (N, 2), one point per row; W is (2, 2); b is (2,). Returns (N, 2)."""
    # TODO: one matrix multiply moves all the rows at once (careful: W acts on each point as W @ x)
    ...
`,
      hints: [R`For one point, <code>W @ x</code>. For all rows at once, multiply by the transpose: <code>X @ W.T</code>, then add <code>b</code> (broadcasting adds it to every row).`],
      solution: R`import numpy as np

def transform(X, W, b):
    return X @ W.T + b
`,
      tests: R`
Wt = np.array([[1.0, 2.0], [0.5, -1.0]]); bt = np.array([0.3, -0.2])
Xt = np.array([[1.0, 0.0], [0.0, 1.0], [0.5, -0.5], [-1.0, 2.0]])
_o = need(transform(Xt, Wt, bt), "transform")
def t():
    return np.shape(_o) == (4, 2), "shape %s, want (4, 2)" % (np.shape(_o),)
T.check("one moved point per input point: shape (N, 2)", t)
def t():
    want = np.array([Wt @ x + bt for x in Xt])
    if np.allclose(_o, Xt @ Wt + bt): return False, "you used X @ W: that applies W's transpose. Use X @ W.T"
    return np.allclose(_o, want), "got %s, want %s" % (np.round(_o, 3).tolist(), np.round(want, 3).tolist())
T.check("each row becomes W @ x + b", t)
def t():
    sq = transform(np.array([[0.0, 0], [1, 0], [1, 1], [0, 1]]), Wt, bt)
    x, y = sq[:, 0], sq[:, 1]
    area = 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
    return np.isclose(area, abs(np.linalg.det(Wt))), "the unit square's new area is %.3f, |det W| = %.3f" % (area, abs(np.linalg.det(Wt)))
T.check("a square of paper becomes |det W| times bigger", t)
`,
      viz: R`
W, b = {"rotate": ([[0.87, -0.5], [0.5, 0.87]], [0, 0]), "shear": ([[1, 0.8], [0, 1]], [0, 0]),
        "flip": ([[-1, 0], [0, 1]], [0.2, 0]), "flatten": ([[1, 0.5], [0.5, 0.25]], [0, 0])}[CASE]
W, b = np.array(W, float), np.array(b, float)
X, y = make_data("spiral", 120, 0.1, 0)
move = lambda P: transform(P, W, b)
lines = [{"pts": l, "color": "#d8d2cc", "width": 0.8} for l in paper_lines(lambda P: P)]
lines += [{"pts": l, "color": "fg", "width": 0.9, "alpha": 0.55} for l in paper_lines(move)]
arrows = [[b.tolist(), (b + W[:, 0]).tolist()], [b.tolist(), (b + W[:, 1]).tolist()]]
d = np.linalg.det(W)
VIZ = [plane("the sheet after transform (grey: before)", ext=1.9, lines=lines, points=pts(move(X), y), arrows=arrows,
             caption="det W = %.2f%s" % (d, ": flattened onto a line, nothing can pull these points apart again" if abs(d) < 1e-6 else ": flipped over" if d < 0 else ""))]
`,
      cases: [{ id: 'rotate', label: 'rotate' }, { id: 'shear', label: 'shear' }, { id: 'flip', label: 'flip' }, { id: 'flatten', label: 'flatten' }],
      watch: ['The two arrows are the columns of W: where "one step right" and "one step up" land.', 'Whatever W you pick, the red and teal spirals stay tangled. A matrix tilts and stretches, but a straight cut after it is still a straight cut before it.', '<b>flatten</b>: det W = 0. The whole sheet collapses onto a line, and two different points can land on the same spot.'],
      failures: [{ symptom: 'wrong values but right shape', cause: 'X @ W instead of X @ W.T.', fix: 'Each row needs W @ x, which is <code>X @ W.T</code>.' }],
    },
    // ------------------------------------------------------------------ 2
    {
      title: 'Bend it: tanh, ReLU and the fold',
      goal: R`Write <code>bend(Z, kind)</code> for <code>"tanh"</code>, <code>"relu"</code> and <code>"fold"</code>, applied to every coordinate.`,
      explain: R`<p>After the matrix, each neuron passes its number through an activation, coordinate by coordinate. On the sheet: <b>tanh</b> squeezes everything into the square (−1, 1)², and straight lines become curves. <b>ReLU</b> sets negative coordinates to 0: every part of the sheet that crosses an axis is <em>pressed flat</em> onto it, leaving a crease. And two ReLUs, \(\operatorname{relu}(z) + \operatorname{relu}(-z) = |z|\), <b>fold</b> the sheet so the negative half lands exactly on the positive half.</p>`,
      math: R`$$\operatorname{relu}(z) = \max(0, z), \qquad |z| = \operatorname{relu}(z) + \operatorname{relu}(-z)$$`,
      starter: R`def relu(z):
    return np.maximum(0, z)

def bend(Z, kind):
    """bend every coordinate of Z: kind is "tanh", "relu" or "fold" (|z| built from two ReLUs)"""
    if kind == "tanh":
        # TODO
        ...
    if kind == "relu":
        # TODO
        ...
    if kind == "fold":
        # TODO: |z| = relu(z) + relu(-z): two ReLU neurons (use relu, not np.abs)
        ...
    raise ValueError(kind)
`,
      hints: [R`Each case is one line: <code>return np.tanh(Z)</code>, <code>return relu(Z)</code>, <code>return relu(Z) + relu(-Z)</code>. NumPy applies them to every element.`],
      solution: R`def relu(z):
    return np.maximum(0, z)

def bend(Z, kind):
    if kind == "tanh":
        return np.tanh(Z)
    if kind == "relu":
        return relu(Z)
    if kind == "fold":
        return relu(Z) + relu(-Z)
    raise ValueError(kind)
`,
      tests: R`
Zt = np.array([[-2.0, 0.5], [1.5, -0.3], [0.0, 3.0]])
for _k, _want in [("tanh", np.tanh(Zt)), ("relu", np.maximum(0, Zt)), ("fold", np.abs(Zt))]:
    def t(k=_k, want=_want):
        try:
            got = bend(Zt, k)
        except ValueError:
            return False, "bend(Z, '%s') reached the end of the function: fill in the %s branch with a return" % (k, k)
        got = need(got, "bend(Z, '%s')" % k)
        if np.shape(got) != Zt.shape: return False, "shape %s, want %s: bend works on every coordinate" % (np.shape(got), Zt.shape)
        return np.allclose(got, want), "got %s, want %s" % (np.round(got, 3).tolist(), np.round(want, 3).tolist())
    T.check("%s on every coordinate" % _k, t)
def t():
    f = bend(Zt, "fold")
    return np.all(f >= 0) and np.allclose(f, bend(-Zt, "fold")), "a fold maps z and -z to the same place"
T.check("fold: z and -z land on the same spot", t)
`,
      viz: R`
W, b = np.array([[1.1, -0.6], [0.5, 0.9]]), np.array([0.3, -0.2])
X, y = make_data("spiral", 120, 0.1, 0)
lin = lambda P: transform(P, W, b)
bent = lambda P: bend(transform(P, W, b), CASE)
axes = [{"pts": [[-3, 0], [3, 0]], "color": "red", "width": 1.6, "dash": True}, {"pts": [[0, -3], [0, 3]], "color": "red", "width": 1.6, "dash": True}]
VIZ = [plane("after W x + b (red dashed: where it creases)", ext=1.9, lines=[{"pts": l, "color": "fg", "width": 0.8, "alpha": 0.5} for l in paper_lines(lin)] + (axes if CASE != "tanh" else []), points=pts(lin(X), y)),
       plane("after %s" % CASE, ext=1.9 if CASE != "tanh" else 1.15, lines=[{"pts": l, "color": "fg", "width": 0.8, "alpha": 0.5} for l in paper_lines(bent)], points=pts(bent(X), y),
             caption={"tanh": "squeezed into the square (-1, 1)^2; straight lines are now curved",
                      "relu": "everything below or left of the axes is pressed flat onto them",
                      "fold": "the negative halves are folded onto the positive ones: overlapping paper"}[CASE])]
`,
      cases: [{ id: 'relu', label: 'ReLU' }, { id: 'tanh', label: 'tanh' }, { id: 'fold', label: 'fold |z|' }],
      watch: ['ReLU: the red dashed lines on the left are exactly where the paper creases on the right. One straight crease per neuron.', 'fold: the left and right of the sheet now lie on top of each other. That is the move the next step turns into a real paper fold.'],
      failures: [{ symptom: 'fold gives negative values', cause: 'relu(z) - relu(-z) is just z.', fix: 'Add them: <code>relu(Z) + relu(-Z)</code>.' }],
    },
    // ------------------------------------------------------------------ 3
    {
      title: 'A fold is one ReLU',
      goal: R`Write <code>fold(X, n, c)</code>: fold the sheet along the line \(\mathbf{n}\cdot\mathbf{x} = c\). Points on the side where \(\mathbf{n}\cdot\mathbf{x} \ge c\) stay; the others are mirrored over the line.`,
      explain: R`<p>Measure each point's signed distance to the line, \(d = \mathbf{n}\cdot\mathbf{x} - c\) (n is a unit vector). Points with \(d \ge 0\) stay put. A point with \(d < 0\) must jump to the other side: move it by \(-2d\) along \(\mathbf n\).</p>
        <p>"Move by \(-2d\) only when \(d\) is negative" is exactly \(2\,\operatorname{relu}(-d)\). So a fold is <b>one ReLU neuron</b>, plus a <b>skip connection</b> that adds the input back. ResNets and Transformers are built from blocks of that same shape.</p>`,
      math: R`$$d = \mathbf{n}\cdot\mathbf{x} - c, \qquad \mathbf{x}' = \mathbf{x} + 2\,\operatorname{relu}(-d)\,\mathbf{n}$$`,
      starter: R`def fold(X, n, c):
    """fold the sheet along the line n . x = c (n: unit vector of shape (2,)).
    Rows of X with n . x >= c stay; the others are mirrored over the line. Returns (N, 2)."""
    d = X @ n - c                       # signed distance of every point to the line, (N,)
    # TODO: points with d < 0 move by -2 * d along n; the others don't move. One relu does it.
    #       (relu(-d) has shape (N,): use [:, None] to multiply it with the row vector n)
    ...
`,
      hints: [R`<code>X + 2 * relu(-d)[:, None] * n</code>`, R`If the kept side moved instead, the sign is flipped: it's <code>relu(-d)</code>, not <code>relu(d)</code>.`],
      solution: R`def fold(X, n, c):
    d = X @ n - c
    return X + 2 * relu(-d)[:, None] * n
`,
      tests: R`
nt, ct = np.array([1.0, 0.0]), 0.2
Xt = np.array([[0.5, 0.3], [-0.4, 0.1], [0.2, -0.9], [-1.0, 0.5]])
_f = need(fold(Xt, nt, ct), "fold")
def t():
    return np.shape(_f) == (4, 2), "shape %s, want (4, 2)" % (np.shape(_f),)
T.check("shape (N, 2)", t)
def t():
    keep = Xt @ nt >= ct
    if not np.allclose(_f[keep], Xt[keep]): return False, "points on the kept side moved: did you use relu(d) instead of relu(-d)?"
    return True, ""
T.check("the kept side doesn't move", t)
def t():
    want = np.array([[0.5, 0.3], [0.8, 0.1], [0.2, -0.9], [1.4, 0.5]])
    return np.allclose(_f, want), "got %s, want %s" % (np.round(_f, 3).tolist(), want.tolist())
T.check("the other side is mirrored over x = 0.2", t)
def t():
    n2, c2 = line_through((0.0, -1.0), (1.0, 1.0))
    r = np.random.default_rng(0).uniform(-1, 1, (50, 2))
    once = fold(r, n2, c2)
    d0, d1 = np.abs(r @ n2 - c2), np.abs(once @ n2 - c2)
    return np.allclose(d0, d1) and np.allclose(fold(once, n2, c2), once), "distance to the line kept: %s, folding again changes nothing: %s" % (np.allclose(d0, d1), np.allclose(fold(once, n2, c2), once))
T.check("a slanted fold keeps distances, and folding twice = once", t)
`,
      viz: R`
FOLDSETS = {"1": [line_through((0, 1), (0, -1))],
            "2": [line_through((0, 1), (0, -1)), line_through((-1, 0), (1, 0))],
            "3": [line_through((0, 1), (0, -1)), line_through((-1, 0), (1, 0)), line_through((1, 1), (0, 0))],
            "4": [line_through((0, 1), (0, -1)), line_through((-1, 0), (1, 0)), line_through((1, 1), (0, 0)), line_through((np.cos(np.pi / 8), np.sin(np.pi / 8)), (0, 0))]}
folds = FOLDSETS[CASE]
r = np.linspace(-1, 1, 900)
S = np.stack(np.meshgrid(r, r), -1).reshape(-1, 2)
for n, c in folds:
    S = fold(S, n, c)
lo, hi = S.min(0), S.max(0)
ctr, half = (lo + hi) / 2, max(hi - lo) / 2 * 1.15 + 0.02
res = 240
H, _, _ = np.histogram2d(S[:, 1], S[:, 0], bins=res, range=[[ctr[1] - half, ctr[1] + half], [ctr[0] - half, ctr[0] + half]])
per = (900 / 2) ** 2 * (2 * half / res) ** 2           # samples per pixel for one layer of paper
Hp = np.pad(H, 1, mode="edge")                        # smooth 3x3 so the sampling grid doesn't show
H = np.where(H > 0, sum(Hp[1 + i:1 + i + res, 1 + j:1 + j + res] for i in (-1, 0, 1) for j in (-1, 0, 1)) / 9, 0)
layers = H[::-1] / per
VIZ = [plane("the folded sheet: darker = more layers", ext=half, center=ctr.tolist(),
             image={"values": layers.ravel(), "res": res, "kind": "layers", "ext": [ctr[0] - half, ctr[0] + half, ctr[1] - half, ctr[1] + half]},
             caption="%d fold%s: up to %d layers of paper on top of each other" % (len(folds), "s" if len(folds) > 1 else "", 2 ** len(folds)))]
`,
      cases: [{ id: '1', label: '1 fold' }, { id: '2', label: '2 folds' }, { id: '3', label: '3 folds' }, { id: '4', label: '4 folds' }],
      watch: ['Every fold halves the area and doubles the layers: 4 folds stack 16 layers of paper into a thin wedge.', 'Nothing is stretched: a fold keeps distances, it only mirrors.'],
      failures: [{ symptom: 'the kept side moved', cause: 'relu(d) instead of relu(-d).', fix: 'Only points with d < 0 move.' }, { symptom: 'broadcast error', cause: 'Multiplying an (N,) array by the (2,) vector n.', fix: '<code>relu(-d)[:, None] * n</code> gives (N, 2).' }],
    },
    // ------------------------------------------------------------------ 4
    {
      title: 'Fold, then one straight cut',
      goal: R`Write <code>cut_shape(P, folds, cut)</code>: fold the points with every <code>(n, c)</code> in <code>folds</code> in order, then keep the ones on the positive side of the cut <code>(w, c0)</code>.`,
      explain: R`<p>This is the paper-snowflake trick, and it's a neural network: each fold is a layer, and the cut is the output neuron, one straight line. After the folds, many layers of paper lie under the scissors, so <em>one</em> straight cut makes many edges at once. Unfold, and you get a shape.</p>
        <p>The given <code>line_through(p, q)</code> turns two points into a line <code>(n, c)</code>, with n pointing to the <b>left</b> of the direction p → q. For a fold, the left side stays; for the cut, the left side is the piece you keep.</p>`,
      math: R`$$\mathbf{x} \xrightarrow{\text{fold}_1} \cdots \xrightarrow{\text{fold}_k} \mathbf{x}_k, \qquad \text{keep} \iff \mathbf{w}\cdot\mathbf{x}_k - c_0 > 0$$`,
      starter: R`def cut_shape(P, folds, cut):
    """fold the points P (N, 2) with each (n, c) in folds, in order, then cut once along cut = (w, c0).
    Returns a bool array (N,): True for the points that end up in the kept piece (w . x - c0 > 0)."""
    X = P
    # TODO 1: apply every fold in order:  for n, c in folds: X = fold(X, n, c)
    # TODO 2: return the bool mask of the kept side
    ...
`,
      hints: [R`<code>w, c0 = cut</code>, then <code>return X @ w - c0 > 0</code>.`],
      solution: R`def cut_shape(P, folds, cut):
    X = P
    for n, c in folds:
        X = fold(X, n, c)
    w, c0 = cut
    return X @ w - c0 > 0
`,
      tests: R`
def t():
    k = need(cut_shape(PAPER, [], line_through((0, -1), (0, 1))), "cut_shape")
    k = np.asarray(k)
    if k.dtype != bool: return False, "return a bool array (X @ w - c0 > 0), got dtype %s" % k.dtype
    return np.array_equal(k, PAPER[:, 0] < 0), "no folds: one cut keeps a half (the left of an upward line)"
T.check("no folds: one cut keeps a half", t)
def t():
    folds = [line_through((0, -1), (0, 1)), line_through((-1, 0), (1, 0))]
    k = cut_shape(PAPER, folds, line_through((0, 0.7), (-0.7, 0)))
    s = iou(k, in_poly(PAPER, GOALS["diamond"]))
    return s > 0.97, "2 folds + 1 cut vs the diamond: %.0f%% match" % (100 * s)
T.check("two folds and one cut make the diamond", t)
`,
      viz: R`
SOLVED = {
    "diamond": ([line_through((0, -1), (0, 1)), line_through((-1, 0), (1, 0))], line_through((0, 0.7), (-0.7, 0))),
    "square": ([line_through((0, -1), (0, 1)), line_through((-1, 0), (1, 0)), line_through((0, 0), (-1, 1))], line_through((-0.55, 1), (-0.55, -0.2))),
    "star": ([line_through((0, 1), (0, -1)), line_through((-1, 0), (1, 0)), line_through((1, 1), (0, 0)), line_through((np.cos(np.pi / 8), np.sin(np.pi / 8)), (0, 0))],
             line_through((0.88, 0), (0.36 * np.cos(np.pi / 8), 0.36 * np.sin(np.pi / 8)))),
}
def unfolded(folds, cut, goal=None, title=""):
    X, fields = PAPER, []
    for n, c in folds:
        fields.append(X @ n - c)
        X = fold(X, n, c)
    w, c0 = cut
    s = X @ w - c0
    k = cut_shape(PAPER, folds, cut)
    match = iou(k, in_poly(PAPER, GOALS[goal])) if goal else None
    box = [-1, 1, -1, 1]
    return plane(title, ext=1.08, image={"values": s, "res": PAPER_RES, "kind": "sign", "ext": box},
                 contours=[{"values": f, "res": PAPER_RES, "ext": box, "color": "#22272a", "alpha": 0.3, "width": 1} for f in fields] +
                          [{"values": s, "res": PAPER_RES, "ext": box, "color": "fg", "width": 1.8}],
                 poly=GOALS[goal] if goal else None, frame=True,
                 caption="%d folds, 1 cut%s" % (len(folds), (": %.0f%% match with the goal" % (100 * match)) if goal else ""))
folds, cut = SOLVED[CASE]
VIZ = [unfolded(folds, cut, CASE, "unfolded: kept piece red, creases grey, the cut dark")]
`,
      cases: [{ id: 'diamond', label: 'diamond' }, { id: 'square', label: 'square' }, { id: 'star', label: 'star' }],
      watch: ['The dark outline is the one cut, seen on every layer of paper at once: 2 folds turn 1 cut into 4 edges, 4 folds into 16.', 'Grey lines are the creases: one per fold on the first layer, then mirrored copies on the next ones.'],
      failures: [{ symptom: 'only one fold seems applied', cause: 'Folding P every time instead of the running X.', fix: '<code>X = fold(X, n, c)</code> inside the loop.' }],
    },
    // ------------------------------------------------------------------ 5
    {
      title: 'Puzzle: cut out a star',
      goal: R`Choose folds and one cut so the unfolded piece matches the goal: first the <b>diamond</b>, then the 8-pointed <b>star</b>. Set <code>DIAMOND = (folds, cut)</code> and <code>STAR = (folds, cut)</code>.`,
      explain: R`<p>There's no formula to fill in: think like paper. Each fold should stack copies of the shape's edges on top of each other, so the cut only has to make <em>one</em> of them. A shape with 4 identical sides needs 2 folds; 16 identical edges need 4.</p>
        <p>Remember: <code>line_through(p, q)</code> keeps the <b>left</b> side of p → q (for folds and for the cut). Look at the pictures: the red piece is what you keep, the dashed outline is the goal.</p>`,
      math: R`<p>The fold-and-cut theorem (Demaine, Demaine and Lubiw; Bern, Demaine, Eppstein and Hayes, 1998–99): <b>every</b> shape with straight sides can be cut out of a folded sheet with one straight cut.</p>`,
      starter: R`# Fold and cut the sheet [-1, 1]^2 into each goal shape (GOALS["diamond"], GOALS["star"]).
# A fold or a cut is a line: line_through(p, q). The LEFT side of p -> q stays (or is kept, for the cut).

DIAMOND = (
    [line_through((0, -1), (0, 1)),      # fold 1: vertical; the left half stays, the right half folds over it
     ...],                               # TODO: fold 2
    ...,                                 # TODO: the cut, one straight line through two corners of the goal
)

STAR = (
    [...],     # TODO: 4 folds (halves, quarters, eighths, then a sixteenth: a line at 22.5 degrees)
    ...,       # TODO: the cut, from a tip (radius 0.88) to a valley (radius 0.36)
)
`,
      hints: [R`Diamond: after the vertical fold, fold horizontally: <code>line_through((-1, 0), (1, 0))</code> keeps the top-left quarter. The goal's edge there runs from (−0.7, 0) to (0, 0.7). The piece to keep is near the centre, so pick the direction that puts the centre on the left.`,
        R`Star, folds: <code>line_through((0, 1), (0, -1))</code>, <code>line_through((-1, 0), (1, 0))</code>, <code>line_through((1, 1), (0, 0))</code>, <code>line_through((np.cos(np.pi / 8), np.sin(np.pi / 8)), (0, 0))</code> leave the wedge between 0° and 22.5°.`,
        R`Star, cut: from the tip <code>(0.88, 0)</code> to the valley <code>(0.36 * np.cos(np.pi / 8), 0.36 * np.sin(np.pi / 8))</code>.`],
      solution: R`DIAMOND = (
    [line_through((0, -1), (0, 1)), line_through((-1, 0), (1, 0))],
    line_through((0, 0.7), (-0.7, 0)),
)

STAR = (
    [line_through((0, 1), (0, -1)), line_through((-1, 0), (1, 0)), line_through((1, 1), (0, 0)),
     line_through((np.cos(np.pi / 8), np.sin(np.pi / 8)), (0, 0))],
    line_through((0.88, 0), (0.36 * np.cos(np.pi / 8), 0.36 * np.sin(np.pi / 8))),
)
`,
      tests: R`
def _score(name):
    sol = globals().get(name.upper())
    if sol is None: raise AssertionError("define %s = (folds, cut)" % name.upper())
    folds, cut = sol
    folds = list(folds)
    for f in folds + [cut]:
        if f is Ellipsis or (isinstance(f, (list, tuple)) and any(x is Ellipsis for x in f)):
            raise AssertionError("there's still a ... to replace in %s" % name.upper())
    k = cut_shape(PAPER, folds, cut)
    g = in_poly(PAPER, GOALS[name])
    s, inv = iou(k, g), iou(~k, g)
    tip = ""
    if inv > s: tip = ". You kept the outside: swap the cut's two points so the centre is on the left"
    elif s < 0.95: tip = ". Look at the picture: which edges of the goal are still missing? Each missing copy needs one more fold"
    return s >= 0.95, "match %.0f%% (need 95%%) with %d folds%s" % (100 * s, len(folds), tip)
T.check("the diamond (match >= 95%)", lambda: _score("diamond"))
T.check("the star (match >= 95%)", lambda: _score("star"))
`,
      viz: R`
folds, cut = {"diamond": DIAMOND, "star": STAR}[CASE]
folds = list(folds)
X, fields = PAPER, []
for n, c in folds:
    fields.append(X @ n - c)
    X = fold(X, n, c)
w, c0 = cut
s = X @ w - c0
box = [-1, 1, -1, 1]
m = iou(s > 0, in_poly(PAPER, GOALS[CASE]))
VIZ = [plane("your %s: kept piece red, goal dashed" % CASE, ext=1.08, image={"values": s, "res": PAPER_RES, "kind": "sign", "ext": box},
             contours=[{"values": f, "res": PAPER_RES, "ext": box, "color": "#22272a", "alpha": 0.3, "width": 1} for f in fields] + [{"values": s, "res": PAPER_RES, "ext": box, "color": "fg", "width": 1.8}],
             poly=GOALS[CASE], frame=True, caption="%d folds, 1 cut: %.0f%% match" % (len(folds), 100 * m))]
`,
      cases: [{ id: 'diamond', label: 'diamond' }, { id: 'star', label: 'star' }],
      watch: ['4 folds, 4 neurons, 1 cut: 16 straight edges. A single layer would need one neuron per edge, 16 of them.', 'Want to hold it? The article\'s snowflake demo prints the crease pattern for these folds: fold real paper, cut once, unfold.'],
      failures: [{ symptom: 'match is low but the shape looks inverted', cause: 'The cut keeps the outside.', fix: 'Swap the two points of the cut.' }, { symptom: 'a quarter or half of the star', cause: 'A fold keeps the wrong side, so copies don\'t line up.', fix: 'Flip that fold\'s two points.' }],
    },
    // ------------------------------------------------------------------ 6
    {
      title: 'Count the pieces: wide vs deep',
      goal: R`Write <code>count_pieces(P, net)</code>: how many flat pieces a ReLU network cuts the sheet into. Two points are on the same piece exactly when the same neurons are on.`,
      explain: R`<p>On each piece of the sheet, a ReLU network is just one plain matrix: the same neurons are on, and nothing bends. The creases between pieces are where some neuron switches. So "how many on/off patterns appear on the sheet" counts the pieces, a measure of how much the network can express.</p>
        <p>One layer of \(B\) neurons draws \(B\) straight lines, which make at most \(1 + B + \binom{B}{2}\) pieces. Folding layers (like <code>tent_net(k)</code>, 4 neurons per layer that fold x and y in half) make \(4^k\).</p>`,
      math: R`$$\text{piece}(\mathbf x) = \big(\,[z^{(1)}_1 > 0], \ldots, [z^{(L)}_{n} > 0]\,\big), \qquad 1 + B + \tbinom{B}{2} \;\text{vs}\; 4^{k}$$`,
      starter: R`def count_pieces(P, net):
    """number of flat pieces of the ReLU network net = [(W, b), ...] over the points P (N, 2)"""
    A, on = P, []
    for W, b in net:
        Z = A @ W.T + b
        # TODO 1: record which neurons are on: on.append(Z > 0)
        # TODO 2: A = relu(Z) feeds the next layer
        ...
    # TODO 3: put the on/off columns side by side (np.hstack) and count the distinct rows (np.unique(..., axis=0))
    ...
`,
      hints: [R`<code>patterns = np.hstack(on)</code> is <code>(N, total neurons)</code>; <code>len(np.unique(patterns, axis=0))</code> counts the different rows.`],
      solution: R`def count_pieces(P, net):
    A, on = P, []
    for W, b in net:
        Z = A @ W.T + b
        on.append(Z > 0)
        A = relu(Z)
    return len(np.unique(np.hstack(on), axis=0))
`,
      tests: R`
_g = np.linspace(-1, 1, 201) + 1.3e-4      # nudged so no point sits exactly on a crease
PG = np.stack(np.meshgrid(_g, _g), -1).reshape(-1, 2)
def t():
    n = need(count_pieces(PG, [(np.array([[1.0, 0.0]]), np.array([0.0]))]), "count_pieces")
    return n == 2, "one neuron, one crease: %s pieces (want 2)" % n
T.check("one neuron cuts the sheet in two", t)
def t():
    W = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]); b = np.array([0.0, 0.0, -0.5])
    n = count_pieces(PG, [(W, b)])
    return n == 7, "three lines in general position: %s pieces (want 7)" % n
T.check("three lines make 7 pieces", t)
def t():
    got = [count_pieces(PG, tent_net(k)) for k in (1, 2, 3)]
    return got == [4, 16, 64], "tent_net(1..3): %s (want [4, 16, 64]: the ReLUs of later layers count too)" % got
T.check("folding layers: 4, 16, 64 pieces", t)
`,
      viz: R`
_g = np.linspace(-1, 1, 161) + 1.3e-4
PG = np.stack(np.meshgrid(_g, _g[::-1]), -1).reshape(-1, 2)
def region_panel(net, title):
    A, on, zs = PG, [], []
    for W, b in net:
        Z = A @ W.T + b
        on.append(Z > 0); zs += [Z[:, j] for j in range(Z.shape[1])]
        A = np.maximum(0, Z)
    _, ids = np.unique(np.hstack(on), axis=0, return_inverse=True)
    box = [-1, 1, -1, 1]
    return plane(title, ext=1.0, image={"values": np.ravel(ids), "res": 161, "kind": "regions", "ext": box},
                 contours=[{"values": z, "res": 161, "ext": box, "color": "#22272a", "alpha": 0.75, "width": 1} for z in zs],
                 caption="%d pieces" % count_pieces(PG, net))
if CASE == "bars":
    B = [4, 8, 12, 16]
    VIZ = [{"type": "bars", "title": "pieces from the same number of neurons", "labels": [str(b) for b in B], "xlabel": "neurons", "logy": True,
            "series": [{"name": "1 wide layer (random)", "values": [count_pieces(PG, random_relu_net([b], 1)) for b in B], "color": "teal"},
                       {"name": "1 layer: the most possible", "values": [1 + b + b * (b - 1) // 2 for b in B], "color": "gray"},
                       {"name": "folding layers (tent_net)", "values": [count_pieces(PG, tent_net(b // 4)) for b in B], "color": "red"}]}]
else:
    VIZ = [region_panel(random_relu_net([12], 1), "wide: 1 layer of 12 (random)"), region_panel(tent_net(3), "deep: 3 folding layers of 4")]
`,
      cases: [{ id: 'maps', label: '12 neurons, two ways' }, { id: 'bars', label: 'pieces vs neurons' }],
      watch: ['Same 12 neurons: the wide layer makes straight lines that cross; the folding layers make a regular checkerboard of 64 pieces.', 'With 4 or 8 neurons, wide wins. With 16, folding wins 256 to at most 137, and every 4 more neurons multiply it by 4.'],
      failures: [{ symptom: 'counts too low for tent_net', cause: 'Only the last layer\'s on/off pattern was recorded.', fix: 'Append <code>Z > 0</code> for every layer, then hstack.' }],
    },
    // ------------------------------------------------------------------ 7
    {
      title: 'Experiment: how wide to untangle a ring?',
      goal: R`Write <code>smallest_width(X, y, layers, act_name)</code>: the fewest neurons per layer that let a network separate every point, using the given <code>train_net</code>.`,
      explain: R`<p>Red dots in the middle, a teal ring around them. With 2 neurons per layer, the sheet stays a flat plane, and the matrix and tanh can stretch and bend it but never tear it or pass it through itself. So the ring stays wrapped around the middle, and no straight cut can get the middle out, however many layers you stack. With 3 neurons, the middle can be lifted out of the plane.</p>
        <p>Don't take that on faith: measure it. Train networks of growing width and stop at the first one that gets every point right. The given <code>train_net(X, y, sizes, act_name)</code> returns <code>(net, accuracy)</code>.</p>`,
      math: R`$$w^\ast = \min\{\,w : \text{a } [2, \underbrace{w, \ldots, w}_{\text{layers}}, 1] \text{ network reaches } 100\%\,\}$$`,
      starter: R`def smallest_width(X, y, layers=1, act_name="tanh", widths=(1, 2, 3, 4, 5)):
    """the fewest neurons per hidden layer that separate every point, or None if none of the widths do"""
    for w in widths:
        sizes = [2] + [w] * layers + [1]
        # TODO: net, accuracy = train_net(X, y, sizes, act_name); return w as soon as accuracy == 1.0
        ...
    return None
`,
      hints: [R`<code>net, a = train_net(X, y, sizes, act_name)</code>, then <code>if a == 1.0: return w</code>.`],
      solution: R`def smallest_width(X, y, layers=1, act_name="tanh", widths=(1, 2, 3, 4, 5)):
    for w in widths:
        sizes = [2] + [w] * layers + [1]
        net, a = train_net(X, y, sizes, act_name)
        if a == 1.0:
            return w
    return None
`,
      tests: R`
def t():
    X, y = make_data("blobs", 200, 0.1, 0)
    w = need(smallest_width(X, y, 1), "smallest_width")
    return w == 1, "two blobs: width %s (want 1: one straight cut is enough)" % w
T.check("two blobs need 1 neuron", t)
Xr, yr = make_data("circle", 200, 0.1, 0)
def t():
    w = smallest_width(Xr, yr, 1)
    return w == 3, "the ring, 1 tanh layer: width %s (want 3)" % w
T.check("the ring needs 3 neurons", t)
def t():
    w = smallest_width(Xr, yr, 2)
    return w == 3, "the ring, 2 tanh layers: width %s (want 3: depth can't replace the third dimension)" % w
T.check("2 layers of 2 still can't do it", t)
`,
      viz: R`
layers = {"1": 1, "2": 2}[CASE]
X, y = make_data("circle", 200, 0.1, 0)
panels = []
for w in (1, 2, 3):
    net, a = train_net(X, y, [2] + [w] * layers + [1], "tanh")
    panels.append({"type": "boundary", "title": "%d layer%s of %d neuron%s" % (layers, "s" if layers > 1 else "", w, "s" if w > 1 else ""), "res": GRID_RES,
                   "grid": net_output(GRID, net, "tanh"), "points": pts(X, y), "caption": "%.0f%% right%s" % (100 * a, " ✓" if a == 1 else "")})
panels.append({"type": "table", "title": "your smallest_width", "columns": ["data", "layers", "width"],
               "rows": [["circle", str(layers), str(smallest_width(X, y, layers))], ["blobs", "1", str(smallest_width(*make_data("blobs", 200, 0.1, 0), 1))]]})
VIZ = panels
`,
      cases: [{ id: '1', label: '1 layer' }, { id: '2', label: '2 layers' }],
      watch: ['Width 2 gets close (around 90%) by squeezing the paper, never to 100%: some teal dots always end up on the red side.', 'Width 3: the middle is lifted out of the plane, and one flat cut takes it off. That\'s Demo 3 of the article, now measured by your own experiment.', 'This is a big reason real hidden layers are often wider than their input.'],
      failures: [{ symptom: 'always returns 1', cause: 'Returning w without checking the accuracy.', fix: 'Return only when accuracy == 1.0.' }],
    },
  ],
};

CHALLENGES.push(FOLD);
PROBES.fold = [
  { fn: 'transform', note: '4 points through a rotation by 30° and a shift', code: R`W = np.array([[0.87, -0.5], [0.5, 0.87]])
transform(np.array([[1.0, 0.0], [0.0, 1.0], [0.5, 0.5], [-1.0, 0.2]]), W, np.array([0.1, 0.0]))` },
  { fn: 'bend', note: 'ReLU on 3 points', code: R`bend(np.array([[-2.0, 0.5], [1.5, -0.3], [0.0, 3.0]]), "relu")` },
  { fn: 'fold', note: '4 points folded along the line x = 0.2', code: R`fold(np.array([[0.5, 0.3], [-0.4, 0.1], [0.2, -0.9], [-1.0, 0.5]]), np.array([1.0, 0.0]), 0.2)` },
  { fn: 'cut_shape', note: '5 points, the diamond folds (vertical, then horizontal) and its cut', code: R`folds = [line_through((0, -1), (0, 1)), line_through((-1, 0), (1, 0))]
cut_shape(np.array([[0.1, 0.1], [0.6, 0.6], [-0.3, -0.2], [0.0, 0.9], [-0.5, 0.1]]), folds, line_through((0, 0.7), (-0.7, 0)))` },
  { fn: '', note: 'your two puzzles as numbers: each fold and the cut is a line (n, c)', code: R`for nm, (folds, cut) in [("DIAMOND", DIAMOND), ("STAR", STAR)]:
    show(nm + " folds", np.array([[n[0], n[1], c] for n, c in folds]), cols=["n1", "n2", "c"])
    show(nm + " cut", np.array([cut[0][0], cut[0][1], cut[1]]), cols=["w1", "w2", "c0"])` },
  { fn: 'count_pieces', note: '6 points, two folding layers', code: R`count_pieces(np.array([[0.1, 0.2], [0.6, 0.3], [-0.3, -0.7], [0.9, -0.1], [-0.55, 0.45], [0.3, 0.8]]), tent_net(2))` },
  { fn: 'smallest_width', note: '40 points of two blobs, 1 layer', code: R`X, y = make_data("blobs", 40, 0.1, 0)
smallest_width(X, y, 1)` },
];
FOLD.steps.forEach((s, i) => { s.probe = PROBES.fold[i]; });
