"""Round-0 Gas Giant evidence: differential-verify Copperhead twins of
llama.cpp-shaped kernels vs pure-Python reference, then benchmark.
Writes benchmarks JSON. Honest numbers: declines/losses reported as-is.
"""
import json, math, random, statistics, sys, time
sys.path.insert(0, ".")
from replicate import gg_kernels as K

random.seed(1337)
def bench(fn, *args, reps=7):
    fn(*args)  # warm (compile/admission)
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter(); fn(*args); ts.append(time.perf_counter() - t0)
    return statistics.median(ts)

def max_err(a, b): return max(abs(x - y) for x, y in zip(a, b))

def main(out="gas-giant-benchmarks.json"):
    n = 4096
    x = [random.gauss(0, 1) for _ in range(n)]
    w = [random.gauss(1, 0.1) for _ in range(n)]
    scales = [random.random() * 0.1 for _ in range(n // 32)]
    quants = [random.randint(-127, 127) for _ in range(n)]
    cases = {
        "rmsnorm": (lambda f: f(x, w, 1e-5), K.rmsnorm_ref),
        "softmax": (lambda f: f(x), K.softmax_ref),
        "dequant_q8_0": (lambda f: f(scales, quants), K.dequant_q8_0_ref),
        "silu": (lambda f: f(x), K.silu_ref),
    }
    # reference call shapes differ for rmsnorm (eps positional in both) — ok
    twins = K.copperhead_kernels()
    results = {}
    for name, (call, ref) in cases.items():
        ref_out = call(ref); cand_out = call(twins[name])
        err = max_err(ref_out, cand_out)
        t_ref = bench(lambda: call(ref))
        t_cand = bench(lambda: call(twins[name]))
        results[name] = {"n": n, "max_abs_err": err,
                         "ref_ms": t_ref * 1e3, "copperhead_ms": t_cand * 1e3,
                         "speedup": t_ref / t_cand,
                         "correct": err < 1e-9}
        print(f"{name:14s} err={err:.3e} ref={t_ref*1e3:8.2f}ms "
              f"copperhead={t_cand*1e3:8.2f}ms speedup={t_ref/t_cand:6.2f}x")
    json.dump(results, open(out, "w"), indent=1)
    print("wrote", out)

if __name__ == "__main__":
    main(*sys.argv[1:])
