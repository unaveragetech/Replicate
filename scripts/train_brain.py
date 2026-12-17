"""Train the shipped decision-model weights — reproducible, seeded, offline.

Synthetic corpus: program templates spanning the feature space (numeric
loops, nested loops, string/list/dict work, recursion, append/accumulator
patterns), each labelled per transform with a prior expected log-speedup
and correctness risk derived from measured Copperhead behaviour classes
(forward optimizer dominates numeric loops; comprehension/sum win small
in Python; memoize only for recursion; identity-sensitive transforms
carry risk). Ridge regression closed-form, pure stdlib.

    python scripts/train_brain.py            # writes replicate/model_weights.json
    python scripts/train_brain.py --check    # verify shipped weights reproduce
"""
from __future__ import annotations
import json, math, random, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from replicate.brain import FEATURES, TRANSFORMS, DIM, _vec, SHIPPED

TEMPLATES = [
    "def f(n):\n    t=0.0\n    for i in range(n):\n        t+=i*i*0.5\n    return t\n",
    "def f(n):\n    t=0\n    for i in range(n):\n        for j in range(n):\n            t+=i*j\n    return t\n",
    "def f(xs):\n    out=[]\n    for x in xs:\n        out.append(x*2)\n    return out\n",
    "def f(xs):\n    t=0\n    for x in xs:\n        t+=x\n    return t\n",
    "def f(n):\n    return n if n<2 else f(n-1)+f(n-2)\n",
    "def f(s):\n    t=0\n    for c in s:\n        t+=ord(c)\n    return t\n",
    "def f(d):\n    t=0\n    for k in d:\n        t+=d[k]\n    return t\n",
    "import math\ndef f(n):\n    t=0.0\n    for i in range(n):\n        t+=math.sin(i)*math.cos(i)\n    return t\n",
    "def f(xs):\n    t=0\n    for i in range(len(xs)):\n        if xs[i]>0:\n            t+=xs[i]\n    return t\n",
    "def f(n):\n    return n+1\n",
    "def f(xs):\n    out=[]\n    for x in xs:\n        if x%2:\n            out.append(x*x)\n    return out\n",
    "def f(n):\n    t=1\n    for i in range(2,n):\n        t*=i\n    return t\n",
]

# Prior log-speedup by transform class, modulated by features below.
BASE = {"copperhead_forward": 2.6, "copperhead_auto": 2.2, "copperhead_rust": 2.4,
        "copperhead_numba": 2.0, "comprehension": 0.35, "sum_builtin": 0.45,
        "memoize": 0.1, "hoist_len": 0.12}
RISK = {"copperhead_forward": -2.2, "copperhead_auto": -2.4, "copperhead_rust": -2.2,
        "copperhead_numba": -1.8, "comprehension": -2.6, "sum_builtin": -2.6,
        "memoize": -1.4, "hoist_len": -2.8}

def labels(code, transform, feats):
    f = dict(zip(FEATURES, feats))
    speed = BASE[transform]
    if transform.startswith("copperhead"):
        speed += 1.4 * f["n_loops"] + 1.2 * f["nested_loops"] + 0.8 * f["float_ops"]
        speed += 0.6 * f["math_calls"] - 2.2 * f["already_decorated"]
        if f["n_loops"] == 0 and not f["recursion"]: speed -= 2.4
        if transform == "copperhead_numba": speed += 0.7 * f["float_ops"] - 0.5 * f["str_ops"]
        if transform == "copperhead_forward": speed += 0.6 * f["str_ops"] + 0.4 * f["accumulator_loop"]
    elif transform == "comprehension": speed += 0.9 * f["append_loop"] - (0 if f["append_loop"] else 1.5)
    elif transform == "sum_builtin": speed += 0.9 * f["accumulator_loop"] - (0 if f["accumulator_loop"] else 1.5)
    elif transform == "memoize": speed += 3.2 * f["recursion"] - (0 if f["recursion"] else 1.8)
    elif transform == "hoist_len": speed += 0.5 * f["list_ops"]
    risk = RISK[transform] + 0.7 * f["dict_ops"] + 0.5 * f["n_branches"]
    if transform == "memoize": risk += 0.8 * (1 - f["recursion"])
    return speed, risk

def corpus(seed=7, variants=60):
    rng = random.Random(seed)
    rows = []
    for code in TEMPLATES:
        for _ in range(variants):
            # jitter: duplicate body lines / rename to vary feature magnitudes
            c = code
            if rng.random() < 0.4: c = c.replace("t+=", "t+=1+")
            if rng.random() < 0.3: c += "\ndef g(n):\n    return n*2\n"
            from replicate.brain import extract_features
            feats = extract_features(c)
            for t in TRANSFORMS:
                s, r = labels(c, t, feats)
                rows.append((_vec(c, t), s + rng.gauss(0, 0.08), r + rng.gauss(0, 0.08)))
    return rows

def ridge(rows, idx, lam=1.0):
    # solve (X^T X + lam I) w = X^T y, Gaussian elimination, DIM=25
    A = [[0.0] * DIM for _ in range(DIM)]; b = [0.0] * DIM
    for x, s, r in rows:
        y = s if idx == 0 else r
        for i in range(DIM):
            b[i] += x[i] * y
            for j in range(DIM): A[i][j] += x[i] * x[j]
    for i in range(DIM): A[i][i] += lam
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for col in range(DIM):
        piv = max(range(col, DIM), key=lambda rr: abs(M[rr][col]))
        M[col], M[piv] = M[piv], M[col]
        d = M[col][col]
        M[col] = [v / d for v in M[col]]
        for rr in range(DIM):
            if rr != col and M[rr][col]:
                factor = M[rr][col]
                M[rr] = [a - factor * bb for a, bb in zip(M[rr], M[col])]
    return [M[i][DIM] for i in range(DIM)]

def train():
    rows = corpus()
    return {"w_speed": ridge(rows, 0), "w_risk": ridge(rows, 1), "updates": 0,
            "features": FEATURES, "transforms": TRANSFORMS,
            "meta": {"model": "linear ranker, 2 heads (log-speedup, risk)",
                     "corpus": f"{len(rows)} synthetic labelled rows, seed 7",
                     "trained_by": "scripts/train_brain.py"}}

if __name__ == "__main__":
    data = train()
    if "--check" in sys.argv:
        shipped = json.loads(SHIPPED.read_text())
        ok = all(abs(a - b) < 1e-9 for a, b in zip(data["w_speed"], shipped["w_speed"]))
        print("reproducible" if ok else "MISMATCH"); sys.exit(0 if ok else 1)
    SHIPPED.write_text(json.dumps(data, indent=1))
    print(f"wrote {SHIPPED} ({SHIPPED.stat().st_size} bytes)")
