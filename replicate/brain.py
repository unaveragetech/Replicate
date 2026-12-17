"""The brain: a tiny trained decision model shipped inside the package.

No LLM, no download, no network. A linear ranker over AST/profile
features predicts, per transform candidate, expected log-speedup and
correctness risk. Inference is a dot product — microseconds, pure
stdlib (numpy used opportunistically if present, never required).

Weights ship in ``model_weights.json`` next to this file, trained by
``scripts/train_brain.py`` on a synthetic benchmark corpus (reproducible,
seeded). At runtime the model learns online: every loop outcome
(accepted/rejected, measured speedup) SGD-updates a user-local copy in
``~/.cache/replicate/model.json`` (or ``$REPLICATE_MODEL``), so the
shipped weights are the prior and your machine's history is the posterior.
"""
from __future__ import annotations
import ast, json, math, os, time
from pathlib import Path

FEATURES = [
    "bias", "n_functions", "n_loops", "nested_loops", "n_branches",
    "float_ops", "int_ops", "str_ops", "list_ops", "dict_ops",
    "math_calls", "recursion", "append_loop", "accumulator_loop",
    "already_decorated", "code_lines", "avg_loop_body",
    # per-transform one-hot is appended at score time
]
TRANSFORMS = ["copperhead_forward", "copperhead_auto", "copperhead_rust",
              "copperhead_numba", "comprehension", "sum_builtin",
              "memoize", "hoist_len"]
DIM = len(FEATURES) + len(TRANSFORMS)
SHIPPED = Path(__file__).with_name("model_weights.json")

def extract_features(code: str) -> list[float]:
    try: tree = ast.parse(code)
    except SyntaxError: return [0.0] * len(FEATURES)
    fns = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
    loops = [n for n in ast.walk(tree) if isinstance(n, (ast.For, ast.While))]
    nested = 0
    for lp in loops:
        if any(isinstance(n, (ast.For, ast.While)) for n in ast.walk(lp) if n is not lp):
            nested += 1
    def count(pred): return sum(1 for n in ast.walk(tree) if pred(n))
    floats = count(lambda n: isinstance(n, ast.Constant) and isinstance(n.value, float))
    divs = count(lambda n: isinstance(n, ast.BinOp) and isinstance(n.op, ast.Div))
    append_loop = 1.0 if ".append(" in code and loops else 0.0
    accum = 1.0 if any(isinstance(n, ast.AugAssign) for n in ast.walk(tree)) and loops else 0.0
    recursion = 1.0 if any(
        any(isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == fn.name
            for n in ast.walk(fn)) for fn in fns) else 0.0
    vals = {
        "bias": 1.0,
        "n_functions": min(len(fns), 8) / 8,
        "n_loops": min(len(loops), 10) / 10,
        "nested_loops": min(nested, 5) / 5,
        "n_branches": min(count(lambda n: isinstance(n, ast.If)), 10) / 10,
        "float_ops": min(floats + divs, 20) / 20,
        "int_ops": min(count(lambda n: isinstance(n, ast.BinOp)), 30) / 30,
        "str_ops": min(code.count("+") if ("'" in code or '"' in code) else 0, 10) / 10,
        "list_ops": min(count(lambda n: isinstance(n, (ast.List, ast.ListComp, ast.Subscript))), 20) / 20,
        "dict_ops": min(count(lambda n: isinstance(n, (ast.Dict, ast.DictComp))), 10) / 10,
        "math_calls": min(code.count("math."), 10) / 10,
        "recursion": recursion,
        "append_loop": append_loop,
        "accumulator_loop": accum,
        "already_decorated": 1.0 if any(fn.decorator_list for fn in fns) else 0.0,
        "code_lines": min(len(code.splitlines()), 200) / 200,
        "avg_loop_body": min((sum(len(lp.body) for lp in loops) / len(loops)) if loops else 0, 20) / 20,
    }
    return [vals[k] for k in FEATURES]

def _vec(code: str, transform: str) -> list[float]:
    v = extract_features(code)
    v += [1.0 if t == transform else 0.0 for t in TRANSFORMS]
    return v

def _dot(w, x):
    try:
        import numpy as np
        return float(np.dot(np.asarray(w, dtype=float), np.asarray(x, dtype=float)))
    except Exception:
        return sum(a * b for a, b in zip(w, x))

class DecisionModel:
    """Two linear heads: expected log-speedup, correctness risk (logit)."""
    def __init__(self, weights=None, path=None):
        self.path = Path(path) if path else self._user_path()
        data = weights or self._load()
        self.w_speed = list(data["w_speed"]); self.w_risk = list(data["w_risk"])
        self.updates = int(data.get("updates", 0))
        self.meta = data.get("meta", {})
    @staticmethod
    def _user_path():
        env = os.environ.get("REPLICATE_MODEL")
        if env: return Path(env)
        return Path.home() / ".cache" / "replicate" / "model.json"
    def _load(self):
        if self.path.exists():
            try:
                d = json.loads(self.path.read_text())
                if len(d.get("w_speed", [])) == DIM: return d
            except Exception: pass
        return json.loads(SHIPPED.read_text())
    def predict(self, code: str, transform: str) -> dict:
        x = _vec(code, transform)
        log_speed = _dot(self.w_speed, x)
        risk = 1.0 / (1.0 + math.exp(-max(-30, min(30, _dot(self.w_risk, x)))))
        return {"expected_speedup": math.exp(max(-2, min(6, log_speed))),
                "log_speedup": log_speed, "risk": risk,
                "score": log_speed - 2.0 * risk}
    def rank(self, code: str, candidates) -> list:
        scored = [(self.predict(code, c.transform), c) for c in candidates]
        scored.sort(key=lambda t: t[0]["score"], reverse=True)
        return scored
    def learn(self, code: str, transform: str, *, accepted: bool,
              measured_speedup: float | None = None, lr: float = 0.05):
        """Online SGD from one loop outcome; persists the user-local copy."""
        x = _vec(code, transform)
        if measured_speedup and measured_speedup > 0:
            target = math.log(min(measured_speedup, 1000))
            pred = _dot(self.w_speed, x)
            err = max(-3, min(3, target - pred))
            self.w_speed = [w + lr * err * xi for w, xi in zip(self.w_speed, x)]
        # risk head: accepted & correct -> risk label 0, rejected -> 1
        label = 0.0 if accepted else 1.0
        p = 1.0 / (1.0 + math.exp(-max(-30, min(30, _dot(self.w_risk, x)))))
        self.w_risk = [w + lr * (label - p) * xi for w, xi in zip(self.w_risk, x)]
        self.updates += 1
        self.save()
    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps({
            "w_speed": self.w_speed, "w_risk": self.w_risk,
            "updates": self.updates, "meta": self.meta,
            "features": FEATURES, "transforms": TRANSFORMS}, indent=1))
    def info(self):
        return {"weights": str(self.path), "shipped_prior": str(SHIPPED),
                "online_updates": self.updates, "dim": DIM, "meta": self.meta}
