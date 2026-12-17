"""Sandboxed differential verification + benchmark tournament.

Original and candidate run in a fresh subprocess (timeouts, CPU/memory
rlimits, scrubbed env, temp cwd). The harness, generated per run:

1. imports both modules, reads ``__replicate_cases__`` / ``__replicate_tests__``
2. differential check per case: deep-copied args, compare return value,
   exact type, and post-call argument mutation state
3. runs target tests against the candidate
4. benchmarks: original CPython, candidate CPython, and candidate hot
   functions re-wrapped with Copperhead engines rust/numba/auto
   (skipped when the candidate already carries a Copperhead decorator —
   then candidate-as-is *is* the Copperhead entry)

Results come back as one JSON line. Nothing the candidate does can touch
the parent process; worst case it times out and is rejected.
"""
from __future__ import annotations
import json, os, subprocess, sys, tempfile, textwrap
from dataclasses import dataclass, field
from pathlib import Path

HARNESS = r'''
import copy, importlib.util, json, math, sys, time, traceback

def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

def canon(v):
    if isinstance(v, float):
        if math.isnan(v): return ("nan", math.copysign(1, v))
        return ("float", v, math.copysign(1, v) if v == 0 else 0)
    if isinstance(v, (list, tuple)): return (type(v).__name__, [canon(x) for x in v])
    if isinstance(v, dict): return ("dict", [(canon(k), canon(x)) for k, x in v.items()])
    if isinstance(v, (set, frozenset)): return ("set", sorted(repr(canon(x)) for x in v))
    return (type(v).__name__, v if isinstance(v, (int, str, bool, type(None))) else repr(v))

def bench(fn, cases, reps):
    best = None
    for _ in range(reps):
        t0 = time.perf_counter()
        for args in cases:
            fn(*copy.deepcopy(args))
        dt = time.perf_counter() - t0
        best = dt if best is None else min(best, dt)
    return best

def main():
    orig = load("orig", sys.argv[1]); cand = load("cand", sys.argv[2])
    cases_map = getattr(orig, "__replicate_cases__", {})
    tests = getattr(orig, "__replicate_tests__", [])
    out = {"differential": [], "tests": [], "bench": {}, "errors": []}
    for fname, cases in cases_map.items():
        fo, fc = getattr(orig, fname), getattr(cand, fname)
        for args in cases:
            a1, a2 = copy.deepcopy(args), copy.deepcopy(args)
            try: r1, e1 = fo(*a1), None
            except Exception as ex: r1, e1 = None, type(ex).__name__
            try: r2, e2 = fc(*a2), None
            except Exception as ex: r2, e2 = None, type(ex).__name__
            ok = (e1 == e2 and canon(r1) == canon(r2) and canon(a1) == canon(a2)
                  and type(r1) is type(r2))
            out["differential"].append({"fn": fname, "ok": ok,
                "orig": repr(r1)[:200], "cand": repr(r2)[:200],
                "orig_exc": e1, "cand_exc": e2,
                "mutation_match": canon(a1) == canon(a2)})
    for t in tests:
        try:
            exec(t, vars(cand)); out["tests"].append({"test": t, "ok": True})
        except Exception as ex:
            out["tests"].append({"test": t, "ok": False, "error": f"{type(ex).__name__}: {ex}"})
    # benchmark tournament per hot function, summed over cases
    totals = {}
    for fname, cases in cases_map.items():
        if not cases: continue
        entries = {"original_python": getattr(orig, fname),
                   "candidate": getattr(cand, fname)}
        src = open(sys.argv[2]).read()
        if "copperhead" not in src:
            try:
                import copperhead as cp
                for eng in ("rust", "numba", "auto"):
                    try: entries[f"candidate+copperhead_{eng}"] = cp.jit(engine=eng, warn=False)(getattr(cand, fname))
                    except Exception: pass
            except Exception as ex:
                out["errors"].append(f"copperhead unavailable: {ex}")
        for name, fn in entries.items():
            try:
                for _ in range(3): fn(*copy.deepcopy(cases[-1]))  # warmup: compile + admission
                totals[name] = totals.get(name, 0) + bench(fn, cases, reps=5)
            except Exception as ex:
                out["errors"].append(f"bench {name}/{fname}: {type(ex).__name__}: {ex}")
    out["bench"] = totals
    print("REPLICATE_JSON:" + json.dumps(out))

try: main()
except Exception:
    print("REPLICATE_JSON:" + json.dumps({"fatal": traceback.format_exc()[-2000:]}))
'''

@dataclass
class SandboxResult:
    ok: bool
    differential_ok: bool = False
    tests_ok: bool = False
    bench: dict = field(default_factory=dict)
    speedup: float | None = None
    best_engine: str | None = None
    detail: dict = field(default_factory=dict)
    error: str | None = None

def _limits(cpu_s=30, mem_mb=3072):
    def apply():
        import resource
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_s, cpu_s + 2))
        resource.setrlimit(resource.RLIMIT_AS, (mem_mb * 1024 * 1024,) * 2)
        resource.setrlimit(resource.RLIMIT_FSIZE, (10 * 1024 * 1024,) * 2)
    return apply

def evaluate(original_src: str, candidate_src: str, timeout: float = 60) -> SandboxResult:
    with tempfile.TemporaryDirectory(prefix="replicate-") as td:
        td = Path(td)
        (td / "orig.py").write_text(original_src)
        (td / "cand.py").write_text(candidate_src)
        (td / "harness.py").write_text(HARNESS)
        cargo_bin = str(Path.home() / ".cargo" / "bin")
        env = {"PATH": cargo_bin + os.pathsep + os.environ.get("PATH", ""),
               "PYTHONHASHSEED": "0", "HOME": str(Path.home()), "TMPDIR": str(td)}
        # toolchain locations only; no keys/tokens ever enter the sandbox
        for k in ("RUSTC", "CARGO_HOME", "RUSTUP_HOME"):
            if os.environ.get(k): env[k] = os.environ[k]
        # pass through nothing else: no keys, no tokens in the sandbox
        try:
            p = subprocess.run([sys.executable, str(td / "harness.py"),
                                str(td / "orig.py"), str(td / "cand.py")],
                               capture_output=True, text=True, timeout=timeout,
                               cwd=td, env=env,
                               preexec_fn=_limits() if os.name == "posix" else None)
        except subprocess.TimeoutExpired:
            return SandboxResult(False, error=f"sandbox timeout after {timeout}s")
        line = next((l for l in p.stdout.splitlines() if l.startswith("REPLICATE_JSON:")), None)
        if not line:
            return SandboxResult(False, error=f"harness produced no result: {p.stderr[-500:]}")
        data = json.loads(line[len("REPLICATE_JSON:"):])
        if "fatal" in data:
            return SandboxResult(False, detail=data, error=data["fatal"][-500:])
        diff_ok = bool(data["differential"]) and all(d["ok"] for d in data["differential"])
        tests_ok = all(t["ok"] for t in data["tests"])
        bench = data.get("bench", {})
        speedup = best = None
        if bench.get("original_python") and bench.get("candidate"):
            speedup = bench["original_python"] / bench["candidate"]
            best = min(bench, key=bench.get)
        return SandboxResult(diff_ok and tests_ok, diff_ok, tests_ok, bench,
                             speedup, best, data)
