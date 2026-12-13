// Function reference for the workshop: NumPy / Python / given helpers (DOCS), the functions learners write (API),
// and which entries each step needs (STEP_DOCS). Examples run in the browser ("▶ try") after the earlier steps' code.
// Never use a backtick or "${" inside these strings.
const DR = String.raw;
const NP = 'https://numpy.org/doc/stable/reference/generated/';
const PYD = 'https://docs.python.org/3/';

const DOCS = {
  // ------------------------------------------------------------------ NumPy
  'np.array': { kind: 'numpy', name: 'np.array', sig: 'np.array(list)', url: NP + 'numpy.array.html',
    desc: 'Make an array from a list, or a matrix from a list of lists. Arrays support fast element-wise math on all their values at once.',
    ex: DR`a = np.array([1.0, 2.0, 3.0])
M = np.array([[1, 2], [3, 4]])
print(a * 2)
print(M.shape)` },
  'elementwise': { kind: 'numpy', name: '+ − * / ** (element-wise)', sig: 'a + b    a * b    a ** 2    1 / (1 + a)', url: 'https://numpy.org/doc/stable/user/basics.html',
    desc: 'Arithmetic between two arrays of the same shape works element by element. With a plain number, it applies to every element. <strong>* is not matrix multiplication</strong>; that is <code>@</code>.',
    ex: DR`a = np.array([1.0, 2.0, 3.0])
b = np.array([10.0, 20.0, 30.0])
print(a + b, a * b, a ** 2, 1 / (1 + a))` },
  'broadcast': { kind: 'numpy', name: 'broadcasting', sig: 'M + v      # M: (N, k), v: (k,)', url: 'https://numpy.org/doc/stable/user/basics.broadcasting.html',
    desc: 'When shapes differ, NumPy stretches the smaller one. Adding a <code>(k,)</code> vector to an <code>(N, k)</code> matrix adds it to <em>every row</em>: that is how one bias per neuron is added for every example. A number is added to every element.',
    ex: DR`M = np.zeros((3, 2))          # 3 examples, 2 neurons
b = np.array([0.5, -1.0])       # one bias per neuron
print(M + b)` },
  'matmul': { kind: 'numpy', name: '@ (matrix multiply)', sig: 'A @ B', url: NP + 'numpy.matmul.html',
    desc: 'Matrix product. Inner sizes must match: <code>(N, k) @ (k, m) → (N, m)</code>. With a vector: <code>(N, k) @ (k,) → (N,)</code>, one weighted sum per row. Two vectors give their dot product (a single number).',
    ex: DR`X = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])   # (3, 2)
w = np.array([0.5, -1.0])                               # (2,)
print(X @ w)                                            # one sum per row: (3,)
print(np.array([1.0, 2.0]) @ np.array([3.0, 4.0]))      # dot product` },
  '.T': { kind: 'numpy', name: '.T (transpose)', sig: 'A.T', url: NP + 'numpy.ndarray.T.html',
    desc: 'Swaps rows and columns: <code>(N, k)</code> becomes <code>(k, N)</code>. In gradients, <code>X.T @ errors</code> sums "error × input" over all examples for each weight.',
    ex: DR`X = np.array([[1, 2], [3, 4], [5, 6]])
print(X.shape, X.T.shape)
print(X.T)` },
  '.shape': { kind: 'numpy', name: '.shape', sig: 'a.shape', url: NP + 'numpy.ndarray.shape.html',
    desc: 'The size along each dimension, as a tuple. <strong>The #1 debugging tool</strong>: when something is wrong, print the shapes. A vector is <code>(N,)</code>, a column is <code>(N, 1)</code>, and they behave differently.',
    ex: DR`print(np.zeros(5).shape, np.zeros((5, 1)).shape, np.zeros((5, 3)).shape)` },
  'np.exp': { kind: 'numpy', name: 'np.exp', sig: 'np.exp(a)', url: NP + 'numpy.exp.html',
    desc: '\\(e^a\\) for every element. Overflows (gives <code>inf</code> with a warning) above about 709.',
    ex: DR`print(np.exp(np.array([0.0, 1.0, -1.0])))` },
  'np.log': { kind: 'numpy', name: 'np.log', sig: 'np.log(a)', url: NP + 'numpy.log.html',
    desc: 'Natural logarithm, element-wise. <code>np.log(0)</code> is <code>-inf</code>, so clip probabilities away from 0 first.',
    ex: DR`print(np.log(np.array([1.0, np.e, 0.5])))` },
  'np.tanh': { kind: 'numpy', name: 'np.tanh', sig: 'np.tanh(a)', url: NP + 'numpy.tanh.html',
    desc: 'Hyperbolic tangent, element-wise: an S-curve from −1 to 1. Its slope is <code>1 - np.tanh(a) ** 2</code>.',
    ex: DR`z = np.array([-2.0, 0.0, 2.0])
print(np.tanh(z), 1 - np.tanh(z) ** 2)` },
  'np.sqrt': { kind: 'numpy', name: 'np.sqrt', sig: 'np.sqrt(a)', url: NP + 'numpy.sqrt.html',
    desc: 'Square root (works on numbers and arrays).', ex: DR`print(np.sqrt(1 / 400), np.sqrt(np.array([4.0, 9.0])))` },
  'np.clip': { kind: 'numpy', name: 'np.clip', sig: 'np.clip(a, low, high)', url: NP + 'numpy.clip.html',
    desc: 'Limit every value to the range [low, high]. Used to keep <code>np.exp</code> from overflowing and <code>np.log</code> away from 0.',
    ex: DR`print(np.clip(np.array([-1000.0, 0.3, 1000.0]), -500, 500))
print(np.clip(np.array([0.0, 0.5, 1.0]), 1e-7, 1 - 1e-7))` },
  'np.mean': { kind: 'numpy', name: 'np.mean', sig: 'np.mean(a)    np.mean(a, axis=0)', url: NP + 'numpy.mean.html',
    desc: 'Average of all elements (a single number), or along one axis. Losses are means so they don\'t grow with the number of examples.',
    ex: DR`a = np.array([1.0, 2.0, 3.0, 6.0])
print(np.mean(a), np.mean((a - 1) ** 2))` },
  'np.sum': { kind: 'numpy', name: 'np.sum / .sum(axis=0)', sig: 'np.sum(a)    A.sum(axis=0)', url: NP + 'numpy.sum.html',
    desc: 'Sum of all elements, or along an axis. <code>axis=0</code> sums <em>down the rows</em> (over examples), leaving one value per column: exactly what a bias gradient needs.',
    ex: DR`A = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
print(np.sum(A), A.sum(axis=0), A.sum(axis=1))` },
  'np.outer': { kind: 'numpy', name: 'np.outer', sig: 'np.outer(a, b)', url: NP + 'numpy.outer.html',
    desc: 'The table of all products: entry <code>[i, j]</code> is <code>a[i] * b[j]</code>; shape <code>(len(a), len(b))</code>. Use it to evaluate every neuron at every input, or to spread each example\'s error over every hidden neuron.',
    ex: DR`x = np.array([1.0, 2.0, 3.0])    # 3 inputs
w = np.array([10.0, -1.0])        # 2 neurons
print(np.outer(x, w))             # shape (3, 2)` },
  'np.maximum': { kind: 'numpy', name: 'np.maximum', sig: 'np.maximum(a, b)', url: NP + 'numpy.maximum.html',
    desc: 'Element-wise maximum. <code>np.maximum(0, z)</code> is ReLU. Careful: <code>np.max(z)</code> is different, it returns the single largest value.',
    ex: DR`z = np.array([-2.0, 0.5, 3.0])
print(np.maximum(0, z), np.max(z))` },
  'astype': { kind: 'numpy', name: 'comparisons & .astype(float)', sig: '(z > 0).astype(float)', url: NP + 'numpy.ndarray.astype.html',
    desc: 'Comparisons give arrays of True/False; <code>.astype(float)</code> turns them into 1.0/0.0 (e.g. the slope of ReLU).',
    ex: DR`z = np.array([-2.0, 0.0, 3.0])
print(z > 0, (z > 0).astype(float))` },
  'np.zeros': { kind: 'numpy', name: 'np.zeros', sig: 'np.zeros(n)    np.zeros((rows, cols))', url: NP + 'numpy.zeros.html',
    desc: 'An array filled with 0.0. Note the double parentheses for a matrix: the shape is one tuple.',
    ex: DR`print(np.zeros(3), np.zeros((2, 3)).shape)` },
  'rng': { kind: 'numpy', name: 'np.random.default_rng', sig: 'rng = np.random.default_rng(seed)\nrng.normal(mean, std, shape)    rng.permutation(n)', url: 'https://numpy.org/doc/stable/reference/random/generator.html',
    desc: 'A random number generator. The same seed gives the same numbers every time (reproducible experiments). <code>normal</code> draws bell-curve numbers; <code>permutation(n)</code> shuffles <code>0..n-1</code>.',
    ex: DR`rng = np.random.default_rng(0)
print(rng.normal(0, 1, (2, 3)).round(2))
print(rng.permutation(6))` },
  'indexing': { kind: 'numpy', name: 'indexing & slicing', sig: 'a[i]   a[s:e]   a[idx]   A[:, 0]   a[:, None]', url: 'https://numpy.org/doc/stable/user/basics.indexing.html',
    desc: '<code>a[s:e]</code> takes a range; <code>a[idx]</code> with an array of indices picks those elements (use the <em>same</em> idx for X and y to keep pairs together); <code>A[:, 0]</code> is the first column as a vector; <code>a[:, None]</code> turns a vector <code>(N,)</code> into a column <code>(N, 1)</code>.',
    ex: DR`a = np.array([10, 11, 12, 13, 14])
idx = np.array([4, 0, 2])
A = np.array([[1, 2], [3, 4]])
print(a[1:3], a[idx], a[-1], A[:, 0], a[:, None].shape)` },

  // ------------------------------------------------------------------ Python
  'range': { kind: 'python', name: 'for … in range', sig: 'for step in range(n):', url: PYD + 'library/stdtypes.html#range',
    desc: 'Repeat a block n times with step = 0, 1, …, n−1. <code>range(0, n, k)</code> counts in steps of k (useful for mini-batches).',
    ex: DR`for s in range(0, 10, 4):
    print(s)` },
  'append': { kind: 'python', name: 'list.append', sig: 'history = []\nhistory.append(value)', url: PYD + 'tutorial/datastructures.html',
    desc: 'Add an item to the end of a list. Used to record the loss at each step.',
    ex: DR`history = []
for step in range(3):
    history.append(step * 0.5)
print(history, len(history))` },
  'len': { kind: 'python', name: 'len', sig: 'len(x)', url: PYD + 'library/functions.html#len',
    desc: 'Number of items; for an array, the size of its first dimension (the number of examples N).',
    ex: DR`print(len(np.zeros((7, 2))), len([1, 2, 3]))` },
  'tuple': { kind: 'python', name: 'returning several values', sig: 'return a, b\na, b = f()', url: PYD + 'tutorial/datastructures.html#tuples-and-sequences',
    desc: 'A function can return several values separated by commas; unpack them with the same pattern on the left.',
    ex: DR`def min_max(v):
    return np.min(v), np.max(v)
lo, hi = min_max(np.array([3.0, -1.0, 7.0]))
print(lo, hi)` },
  'dict': { kind: 'python', name: 'dictionaries', sig: 'P["W1"]    for k in P:    P[k] = ...', url: PYD + 'tutorial/datastructures.html#dictionaries',
    desc: 'Parameters live in a dict keyed by name. <code>for k in P</code> loops over the keys, so one loop can update every parameter. <code>g.get("key")</code> returns None instead of failing if a key is missing.',
    ex: DR`P = {"w": np.array([1.0, 2.0]), "b": 0.5}
g = {"w": np.array([0.1, 0.1]), "b": 1.0}
for k in P:
    P[k] = P[k] - 0.5 * g[k]
print(P)` },
  'zip': { kind: 'python', name: 'zip', sig: 'for a, b in zip(xs, ys):', url: PYD + 'library/functions.html#zip',
    desc: 'Walk two (or more) lists side by side. <code>zip(sizes[:-1], sizes[1:])</code> gives consecutive pairs (n_in, n_out).',
    ex: DR`sizes = [2, 16, 16, 1]
print(list(zip(sizes[:-1], sizes[1:])))` },
  'enumerate': { kind: 'python', name: 'enumerate', sig: 'for i, item in enumerate(items):', url: PYD + 'library/functions.html#enumerate',
    desc: 'Loop with the index too. Handy to know when you\'re at the last layer: <code>i == len(net) - 1</code>.',
    ex: DR`for i, name in enumerate(["in", "hidden", "out"]):
    print(i, name)` },
  'reversed': { kind: 'python', name: 'reversed(range(…))', sig: 'for l in reversed(range(n)):', url: PYD + 'library/functions.html#reversed',
    desc: 'Count down: n−1, …, 1, 0. Backpropagation walks the layers from last to first.',
    ex: DR`print(list(reversed(range(4))))` },
  'lambda': { kind: 'python', name: 'lambda', sig: 'f = lambda z: z * 2', url: PYD + 'tutorial/controlflow.html#lambda-expressions',
    desc: 'A tiny unnamed function in one expression. Good for returning a function and its derivative as a pair.',
    ex: DR`f, df = (lambda z: z ** 2), (lambda z: 2 * z)
print(f(3.0), df(3.0))` },
  'ifexpr': { kind: 'python', name: 'x if cond else y', sig: 'value = a if condition else b', url: PYD + 'reference/expressions.html#conditional-expressions',
    desc: 'Choose between two values in one expression.',
    ex: DR`act_name = "relu"
print(2 if act_name == "relu" else 1)` },
  'inplace': { kind: 'python', name: 'W -= … vs W = W - …', sig: 'W -= lr * dW      # changes the array itself\nW = W - lr * dW   # makes a new array', url: 'https://numpy.org/doc/stable/reference/generated/numpy.subtract.html',
    desc: '<code>-=</code> modifies the existing array in place, so every place holding it (like a list of layers) sees the change. <code>W = W - …</code> creates a new array and only rebinds the local name: the network stored elsewhere is <em>not</em> updated.',
    ex: DR`net = [(np.ones(2), np.zeros(2))]
for W, b in net:
    W = W - 0.5        # new array: net unchanged
print(net[0][0])
for W, b in net:
    W -= 0.5           # in place: net changes
print(net[0][0])` },

  // ------------------------------------------------------------------ given helpers (from the workshop)
  'make_data': { kind: 'given', name: 'make_data', sig: 'X, y = make_data(kind, n=200, noise=0.1, seed=0)', url: '',
    desc: '2-D toy datasets inside [−1, 1]²: <code>"blobs"</code>, <code>"xor"</code>, <code>"circle"</code>, <code>"spiral"</code>. X is <code>(n, 2)</code>, y holds 0.0/1.0 labels.',
    ex: DR`X, y = make_data("xor", 8)
print(X.round(2))
print(y)` },
  'make_curve': { kind: 'given', name: 'make_curve', sig: 'x, y = make_curve(kind, n=61, noise=0.0, seed=0)', url: '',
    desc: '1-D regression data on [−3, 3]: <code>"sine"</code>, <code>"bump"</code>, <code>"step"</code>, <code>"abs"</code>. With noise > 0, x is random and sorted.',
    ex: DR`x, y = make_curve("sine", n=5)
print(x, y.round(3))` },
  'log_loss': { kind: 'given', name: 'log_loss', sig: 'log_loss(p, y)', url: '',
    desc: 'Reference mean binary cross-entropy (with clipping), returned as a float. Use it for the loss history in the deep challenge.',
    ex: DR`print(log_loss(np.array([0.9, 0.2]), np.array([1.0, 0.0])))` },
  'acc': { kind: 'given', name: 'acc', sig: 'acc(p, y)', url: '',
    desc: 'Accuracy: the fraction of predictions on the right side of 0.5.',
    ex: DR`print(acc(np.array([0.9, 0.4, 0.6]), np.array([1.0, 0.0, 0.0])))` },
  'np.unique': { kind: 'numpy', name: 'np.unique', sig: 'np.unique(a)    np.unique(M, axis=0)', url: NP + 'numpy.unique.html',
    desc: 'The distinct values of an array, sorted. With <code>axis=0</code>, the distinct <em>rows</em> of a matrix: <code>len(np.unique(M, axis=0))</code> counts how many different rows there are.',
    ex: DR`M = np.array([[1, 0], [0, 1], [1, 0], [1, 1]])
print(np.unique(M, axis=0))
print(len(np.unique(M, axis=0)), "different rows")` },
  'np.hstack': { kind: 'numpy', name: 'np.hstack', sig: 'np.hstack([A, B, ...])', url: NP + 'numpy.hstack.html',
    desc: 'Put arrays side by side (same number of rows): <code>(N, a)</code> and <code>(N, b)</code> become <code>(N, a + b)</code>.',
    ex: DR`A = np.array([[1, 2], [3, 4]])
B = np.array([[5], [6]])
print(np.hstack([A, B]))` },
  'line_through': { kind: 'given', name: 'line_through', sig: 'n, c = line_through(p, q)', url: '',
    desc: 'The straight line through points p and q, as <code>(n, c)</code>: <code>n · x = c</code> on the line. n is a unit vector pointing to the <b>left</b> of the direction p → q, so <code>n · x > c</code> on the left side. Used for folds (the left side stays) and for the cut (the left side is kept).',
    ex: DR`n, c = line_through((0, -1), (0, 1))     # the vertical line x = 0, going up
print(n, c)                                # n points left: (-1, 0)
print(np.array([-0.5, 0.3]) @ n > c)        # a point on the left: True` },
  'in_poly': { kind: 'given', name: 'in_poly', sig: 'in_poly(P, poly)', url: '',
    desc: 'A bool array: which rows of <code>P (N, 2)</code> are inside the polygon (a list of corners).',
    ex: DR`P = np.array([[0.0, 0.0], [0.9, 0.9]])
print(in_poly(P, GOALS["diamond"]))` },
  'iou': { kind: 'given', name: 'iou', sig: 'iou(a, b)', url: '',
    desc: 'How much two bool masks agree: the size of their overlap divided by the size of their union. 1.0 means identical.',
    ex: DR`a = np.array([True, True, False, False])
b = np.array([True, False, False, True])
print(iou(a, b))` },
  'GOALS': { kind: 'given', name: 'GOALS, PAPER', sig: 'GOALS["diamond"]   GOALS["square"]   GOALS["star"]   PAPER', url: '',
    desc: '<code>GOALS</code>: the goal shapes, each a list of corners inside the sheet [−1, 1]². <code>PAPER</code>: the sheet as a <code>(161 × 161, 2)</code> grid of points, rows from top to bottom.',
    ex: DR`print(len(GOALS["star"]), "corners")
print(PAPER.shape, in_poly(PAPER, GOALS["star"]).mean().round(3), "of the sheet is inside the star")` },
  'tent_net': { kind: 'given', name: 'tent_net, random_relu_net', sig: 'tent_net(k)    random_relu_net(widths, seed=0)', url: '',
    desc: 'ReLU networks as <code>[(W, b), ...]</code> on 2-D inputs. <code>tent_net(k)</code>: k hand-built layers of 4 neurons, each folding x and y in half. <code>random_relu_net([12])</code>: random layers of the given widths.',
    ex: DR`for W, b in tent_net(2):
    print(W.shape, b)` },
  'train_net': { kind: 'given', name: 'train_net, net_output', sig: 'net, accuracy = train_net(X, y, sizes, act_name="tanh")\np = net_output(X, net, act_name)', url: '',
    desc: 'Trains a small network (Adam, all points at once) and stops as soon as every point is right. Returns the network and its accuracy (1.0 = every point right). <code>net_output</code> gives its probabilities.',
    ex: DR`X, y = make_data("circle", 200)
net, a = train_net(X, y, [2, 3, 1])
print("accuracy", a)` },
  'show': { kind: 'given', name: 'show', sig: 'show(name, value, rows=None, cols=None)', url: '',
    desc: 'Draws a number, array, list or dict of arrays as matrix tables under the output, shaded by sign and size. Optional <code>rows</code> / <code>cols</code> label the rows and columns. Works in reference examples and the playground.',
    ex: DR`X, y = make_data("xor", 4)
W = np.array([[6.0, -6.0], [-6.0, 6.0]])
show("X", X, cols=["x1", "x2"])
show("X @ W.T", X @ W.T, cols=["h1", "h2"])` },
};

// functions the learner writes: API[challenge][step number] = [{name, sig, returns, desc, ex}]
const API = {
  xor: {
    1: [{ name: 'sigmoid', sig: 'sigmoid(z)', returns: 'same shape as z, values in (0, 1)', desc: 'The squash \\(\\sigma(z) = 1/(1+e^{-z})\\), element-wise, overflow-safe.', ex: DR`print(sigmoid(np.array([-2.0, 0.0, 2.0])))` }],
    2: [{ name: 'neuron', sig: 'neuron(X, w, b)', returns: 'p: (N,) probabilities', desc: 'One neuron on a batch: <code>sigmoid(X @ w + b)</code>. X is <code>(N, 2)</code>, w is <code>(2,)</code>, b a number.', ex: DR`X = np.array([[0.5, 0.5], [-0.5, -0.5]])
print(neuron(X, np.array([3.0, 3.0]), 0.0))` }],
    3: [{ name: 'bce', sig: 'bce(p, y)', returns: 'a single number', desc: 'Mean binary cross-entropy between predictions p and labels y, safe for p = 0 or 1.', ex: DR`print(bce(np.array([0.9, 0.1]), np.array([1.0, 0.0])))` }],
    4: [{ name: 'neuron_grad', sig: 'neuron_grad(X, y, w, b)', returns: '(dw: (2,), db: number)', desc: 'Gradient of <code>bce(neuron(X, w, b), y)</code> with respect to w and b.', ex: DR`X, y = make_data("blobs", 20)
dw, db = neuron_grad(X, y, np.zeros(2), 0.0)
print(dw, db)` }],
    5: [{ name: 'train_neuron', sig: 'train_neuron(X, y, lr=1.0, steps=300)', returns: '(w, b, history)', desc: 'Gradient descent for one neuron from zero weights; history is the loss at every step.', ex: DR`X, y = make_data("blobs", 100)
w, b, h = train_neuron(X, y, steps=50)
print(w.round(2), round(b, 2), round(h[0], 3), "->", round(h[-1], 3))` }],
    6: [{ name: 'init_params', sig: 'init_params(n_hidden, seed=0)', returns: 'P: dict with W1 (k, 2), b1 (k,), W2 (k,), b2 number', desc: '(Given in the starter.) Random starting weights for a 2 → k → 1 network.', ex: DR`P = init_params(3)
print({k: np.shape(v) for k, v in P.items()})` },
        { name: 'forward', sig: 'forward(X, P)', returns: '(p: (N,), H: (N, k))', desc: 'The two-layer forward pass: hidden activations H, then output probabilities p.', ex: DR`X, y = make_data("xor", 4)
p, H = forward(X, XOR_HAND)
print(p.round(3))
print(H.round(3))` }],
    7: [{ name: 'backward', sig: 'backward(X, y, P, p, H)', returns: 'dict of gradients, same keys and shapes as P', desc: 'Backpropagation for the two-layer network.', ex: DR`X, y = make_data("xor", 8)
P = init_params(2)
p, H = forward(X, P)
g = backward(X, y, P, p, H)
print({k: np.shape(v) for k, v in g.items()})` }],
    8: [{ name: 'train', sig: 'train(X, y, n_hidden=3, lr=2.0, steps=3000, seed=0)', returns: '(P, history)', desc: 'Full training loop: forward, loss, backward, update.', ex: DR`X, y = make_data("xor", 200)
P, h = train(X, y, steps=1000)
print(round(h[-1], 3), acc(forward(X, P)[0], y))` }],
  },
  curve: {
    1: [{ name: 'predict', sig: 'predict(x, P)', returns: '(N,) outputs', desc: 'c + Σ v·tanh(w·x + b) for every input. P has w, b, v arrays (one per neuron) and c.', ex: DR`P = {"w": np.array([3.0, 3.0]), "b": np.array([3.0, -3.0]), "v": np.array([0.5, -0.5]), "c": 0.0}
print(predict(np.array([-2.0, 0.0, 2.0]), P).round(3))` }],
    2: [{ name: 'mse', sig: 'mse(yhat, y)', returns: 'a single number', desc: 'Mean squared error.', ex: DR`print(mse(np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0, 5.0])))` }],
    3: [{ name: 'grads', sig: 'grads(x, y, P)', returns: 'dict with w, b, v, c', desc: 'Gradient of <code>mse(predict(x, P), y)</code> for every parameter.', ex: DR`x, y = make_curve("sine", 10)
P = {"w": np.ones(2), "b": np.zeros(2), "v": np.ones(2), "c": 0.0}
print({k: np.round(v, 3) for k, v in grads(x, y, P).items()})` }],
    4: [{ name: 'fit', sig: 'fit(x, y, n_hidden=6, lr=0.05, steps=4000, seed=0)', returns: '(P, history)', desc: 'Train the curve model with gradient descent.', ex: DR`x, y = make_curve("bump")
P, h = fit(x, y, steps=500)
print(round(h[0], 4), "->", round(h[-1], 4))` }],
    5: [{ name: 'split', sig: 'split(x, y, test_frac=0.3, seed=0)', returns: '(x_tr, y_tr, x_te, y_te)', desc: 'Shuffle and hold out a test set.', ex: DR`xtr, ytr, xte, yte = split(np.arange(10.0), np.arange(10.0) * 10)
print(xtr, xte)` }],
  },
  fold: {
    1: [{ name: 'transform', sig: 'transform(X, W, b)', returns: '(N, 2): every point moved', desc: 'Move every point (row of X) with the matrix W and shift b: <code>X @ W.T + b</code>.', ex: DR`W = np.array([[0.0, -1.0], [1.0, 0.0]])     # a quarter turn
print(transform(np.array([[1.0, 0.0], [0.0, 1.0]]), W, np.zeros(2)))` }],
    2: [{ name: 'bend', sig: 'bend(Z, kind)', returns: 'same shape as Z', desc: 'Bend every coordinate: "tanh", "relu", or "fold" (|z| from two ReLUs).', ex: DR`print(bend(np.array([[-1.0, 2.0]]), "fold"))` },
        { name: 'relu', sig: 'relu(z)', returns: 'same shape as z', desc: '<code>np.maximum(0, z)</code>, element-wise.', ex: DR`print(relu(np.array([-1.0, 0.5])))` }],
    3: [{ name: 'fold', sig: 'fold(X, n, c)', returns: '(N, 2): the folded points', desc: 'Fold along the line n · x = c: points with n · x ≥ c stay, the others are mirrored over the line.', ex: DR`n, c = line_through((0, 1), (0, -1))      # keep the right half
print(fold(np.array([[-0.5, 0.2], [0.3, 0.1]]), n, c))` }],
    4: [{ name: 'cut_shape', sig: 'cut_shape(P, folds, cut)', returns: '(N,) bool: the kept piece', desc: 'Apply every fold <code>(n, c)</code> in order, then keep the points with <code>w · x − c0 > 0</code>.', ex: DR`folds = [line_through((0, -1), (0, 1)), line_through((-1, 0), (1, 0))]
k = cut_shape(PAPER, folds, line_through((0, 0.7), (-0.7, 0)))
print(k.mean().round(3), "of the sheet is kept")` }],
    5: [{ name: 'DIAMOND, STAR', sig: 'DIAMOND = (folds, cut)', returns: 'your puzzle answers', desc: 'Each is a pair: a list of folds and one cut, all made with <code>line_through</code>.', ex: DR`folds, cut = DIAMOND
print(len(folds), "folds")` }],
    6: [{ name: 'count_pieces', sig: 'count_pieces(P, net)', returns: 'an int', desc: 'How many different on/off patterns of the ReLU network appear over the points P: its number of flat pieces.', ex: DR`g = np.linspace(-1, 1, 101) + 1e-4
P = np.stack(np.meshgrid(g, g), -1).reshape(-1, 2)
print(count_pieces(P, tent_net(2)))` }],
    7: [{ name: 'smallest_width', sig: 'smallest_width(X, y, layers=1, act_name="tanh", widths=(1, 2, 3, 4, 5))', returns: 'an int, or None', desc: 'The fewest neurons per hidden layer for which <code>train_net</code> gets every point right.', ex: DR`X, y = make_data("blobs", 100)
print(smallest_width(X, y, 1))` }],
  },
  deep: {
    1: [{ name: 'act', sig: 'act(name)', returns: '(f, df): two functions of z', desc: 'The activation ("tanh", "relu", "sigmoid") and its derivative.', ex: DR`f, df = act("relu")
z = np.array([-1.0, 2.0])
print(f(z), df(z))` }],
    2: [{ name: 'init_net', sig: 'init_net(sizes, act_name="tanh", seed=0)', returns: 'list of (W, b) per layer; W is (n_out, n_in)', desc: 'Scaled random weights, zero biases.', ex: DR`net = init_net([2, 4, 1])
print([(W.shape, b.shape) for W, b in net])` }],
    3: [{ name: 'forward', sig: 'forward(X, net, act_name="tanh")', returns: '(A, Z): lists of activations [X, A1, …] and pre-activations [Z1, …]', desc: 'Forward pass through any depth; the last layer is a sigmoid with shape (N, 1).', ex: DR`X, y = make_data("circle", 5)
A, Z = forward(X, init_net([2, 4, 1]))
print([a.shape for a in A], A[-1][:, 0].round(3))` }],
    4: [{ name: 'backward', sig: 'backward(A, Z, y, net, act_name="tanh")', returns: 'list of (dW, db) per layer', desc: 'Backpropagation through any depth.', ex: DR`X, y = make_data("circle", 8)
net = init_net([2, 4, 1])
A, Z = forward(X, net)
print([(dW.shape, db.shape) for dW, db in backward(A, Z, y, net)])` }],
    5: [{ name: 'train', sig: 'train(X, y, sizes, act_name="tanh", lr=0.5, epochs=300, batch=32, seed=0)', returns: '(net, history)', desc: 'Mini-batch SGD.', ex: DR`X, y = make_data("circle", 200)
net, h = train(X, y, [2, 8, 1], epochs=50)
print(round(h[0], 3), "->", round(h[-1], 3))` }],
  },
};

// which reference entries each step needs (besides the learner's own earlier functions)
const STEP_DOCS = {
  xor: [
    ['np.exp', 'np.clip', 'elementwise', 'np.array'],
    ['matmul', 'broadcast', '.shape', 'make_data'],
    ['np.clip', 'np.log', 'np.mean', 'elementwise'],
    ['.T', 'matmul', 'np.sum', 'len', 'tuple'],
    ['np.zeros', 'range', 'append', 'tuple', 'make_data', 'acc'],
    ['matmul', '.T', 'broadcast', 'dict', '.shape'],
    ['np.outer', '.T', 'matmul', 'np.sum', 'elementwise', '.shape'],
    ['dict', 'range', 'append', 'acc'],
  ],
  curve: [
    ['np.outer', 'np.tanh', 'broadcast', 'matmul', 'make_curve'],
    ['np.mean', 'elementwise'],
    ['np.outer', '.T', 'matmul', 'np.sum', 'elementwise'],
    ['dict', 'range', 'append', 'rng'],
    ['rng', 'indexing', 'tuple'],
  ],
  fold: [
    ['matmul', '.T', 'broadcast', 'make_data'],
    ['np.tanh', 'np.maximum', 'elementwise'],
    ['matmul', 'indexing', 'broadcast', 'line_through'],
    ['range', 'line_through', 'in_poly', 'iou', 'GOALS'],
    ['line_through', 'GOALS', 'tuple'],
    ['matmul', 'np.maximum', 'np.hstack', 'np.unique', 'append', 'tent_net'],
    ['range', 'train_net', 'make_data', 'tuple'],
  ],
  deep: [
    ['np.tanh', 'np.maximum', 'astype', 'lambda', 'tuple'],
    ['np.sqrt', 'rng', 'np.zeros', 'zip', 'ifexpr', 'append'],
    ['matmul', '.T', 'broadcast', 'enumerate', 'ifexpr', 'indexing'],
    ['reversed', '.T', 'matmul', 'np.sum', 'indexing', 'elementwise'],
    ['rng', 'indexing', 'range', 'zip', 'inplace', 'log_loss', 'acc', 'make_data'],
  ],
};

if (typeof module !== 'undefined') module.exports = { DOCS, API, STEP_DOCS };
