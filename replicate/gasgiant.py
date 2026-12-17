"""Project Gas Giant: Replicate as the control loop for a llama.cpp fork.

Goal: Copperhead speeds up everything possible within llama.cpp, under
the same rule as the Copperhead loop — exact semantics or a loud
decline, never silently wrong, measured wins only.

This module is the loop machinery, independent of any particular
checkout: a candidate catalogue ranked by a small online-learning
decision model, a keep/revert gate (correctness vs upstream first,
benchmark second), a JSONL ledger, and a bundle builder that packages
each round exactly like the Copperhead bundles (source snapshot/diff,
tests, benchmarks, SHA-256 manifest) for the accredited external
expert loop.

Nothing here downloads anything. The tiny test model is generated
locally with random weights (see ``synthetic_model_spec``); a real
model is never required to verify kernels or measure tok/s.
"""
from __future__ import annotations
import hashlib, json, math, time, zipfile
from dataclasses import dataclass, field, asdict
from pathlib import Path

# ---------------------------------------------------------------- candidates
@dataclass
class Candidate:
    id: str
    area: str            # ggml-cpu | quant | sampling | tokenizer | kv | python-tooling | build
    title: str
    mechanism: str       # how Copperhead / the loop is meant to help
    expected_gain: float # prior, fraction of end-to-end time (0..1)
    risk: float          # prior correctness risk 0..1
    effort: float        # relative effort 0..1
    verify: str          # how correctness vs upstream is proven

CATALOGUE = [
    Candidate("py-gguf-quant", "python-tooling",
        "Copperhead-accelerate gguf-py quantization/dequantization helpers",
        "@cp.jit forward/auto on pure-Python quantize/dequantize loops in conversion tooling",
        0.30, 0.15, 0.25, "bit-exact vs reference implementation on random blocks"),
    Candidate("py-tokenizer-bpe", "python-tooling",
        "Copperhead-accelerate BPE merge / pre-tokenizer loops in conversion scripts",
        "@cp.jit on merge-rank loops; string workloads are Copperhead's strongest result",
        0.20, 0.20, 0.30, "identical token ids vs reference on corpus samples"),
    Candidate("rust-rmsnorm", "ggml-cpu",
        "Copperhead forward-optimizer Rust kernel for RMSNorm (f32)",
        "export optimized Rust, FFI into ggml CPU backend behind env flag",
        0.05, 0.25, 0.55, "tolerance-exact vs upstream ggml op on random tensors"),
    Candidate("rust-softmax", "ggml-cpu",
        "Copperhead Rust kernel for softmax / soft-max attention rows",
        "forward-optimizer Rust with exp approximation only if tolerance allows",
        0.05, 0.35, 0.55, "max-abs-error bound vs upstream; logits tolerance gate"),
    Candidate("rust-rope", "ggml-cpu",
        "Copperhead Rust kernel for RoPE rotation",
        "forward-optimizer Rust, fused sin/cos pairs",
        0.03, 0.25, 0.50, "tolerance-exact vs upstream on random positions"),
    Candidate("rust-dequant-q4", "quant",
        "Copperhead Rust dequantize Q4_0/Q8_0 blocks",
        "generated Rust unpack+scale, compare vs ggml vec_dot path",
        0.10, 0.30, 0.65, "bit-exact dequantized values vs upstream"),
    Candidate("sampling-topk", "sampling",
        "Fused top-k/top-p/min-p sampling kernel",
        "single-pass partial selection instead of full sort where upstream sorts",
        0.02, 0.30, 0.45, "identical sampled ids under fixed seed vs upstream"),
    Candidate("kv-cache-layout", "kv",
        "KV-cache layout / copy elision audit",
        "profile first; only change if copies show in profile",
        0.04, 0.40, 0.70, "identical logits vs upstream, same seed/prompt"),
    Candidate("build-flags", "build",
        "Build-flag sweep (march, LTO, thread count) as measured baseline hygiene",
        "no code change; establishes honest baseline configuration",
        0.05, 0.05, 0.15, "identical output; tok/s table"),
    Candidate("thread-scheduling", "ggml-cpu",
        "Thread-pool / work-stealing audit for small matmuls (decode)",
        "profile decode at batch=1; tune chunking thresholds",
        0.06, 0.35, 0.60, "identical logits; decode tok/s"),
]

# ---------------------------------------------------------------- decision model
class GasGiantBrain:
    """Tiny online bandit over candidate areas. Prior from the catalogue,
    posterior from ledger outcomes. One dot product, no download."""
    def __init__(self, ledger_path=None):
        self.ledger_path = Path(ledger_path) if ledger_path else \
            Path.home() / ".cache" / "replicate" / "gas-giant-ledger.jsonl"
        self.area_gain = {}   # area -> [sum_gain, n]
        self.area_fail = {}   # area -> failures
        self._replay()
    def _replay(self):
        if not self.ledger_path.exists(): return
        for line in self.ledger_path.read_text().splitlines():
            try: rec = json.loads(line)
            except Exception: continue
            self._observe(rec, persist=False)
    def _observe(self, rec, persist=True):
        area = rec.get("area", "?")
        gain = rec.get("measured_gain")
        if gain is not None:
            s, n = self.area_gain.get(area, [0.0, 0])
            self.area_gain[area] = [s + gain, n + 1]
        if rec.get("decision") == "revert":
            self.area_fail[area] = self.area_fail.get(area, 0) + 1
        if persist:
            self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
            with self.ledger_path.open("a") as f:
                f.write(json.dumps(rec) + "\n")
    def score(self, c: Candidate) -> float:
        s, n = self.area_gain.get(c.area, [0.0, 0])
        posterior = (s + 2 * c.expected_gain) / (n + 2)     # prior = 2 pseudo-obs
        fail_rate = self.area_fail.get(c.area, 0) / (n + 1)
        return posterior * (1 - c.risk) * (1 - 0.5 * fail_rate) / (0.2 + c.effort)
    def rank(self, candidates=CATALOGUE):
        return sorted(((self.score(c), c) for c in candidates),
                      key=lambda t: t[0], reverse=True)
    def record(self, candidate: Candidate, *, decision: str,
               measured_gain=None, note=""):
        rec = {"ts": time.time(), "candidate": candidate.id, "area": candidate.area,
               "decision": decision, "measured_gain": measured_gain, "note": note}
        self._observe(rec, persist=True)
        return rec

# ---------------------------------------------------------------- gate
def decide(*, correctness_ok: bool, baseline_tok_s: float, candidate_tok_s: float,
           min_gain: float = 0.01) -> dict:
    """Keep/revert gate. Correctness is a hard veto; then measured gain."""
    if not correctness_ok:
        return {"decision": "revert", "reason": "correctness vs upstream failed",
                "measured_gain": None}
    if baseline_tok_s <= 0 or candidate_tok_s <= 0:
        return {"decision": "revert", "reason": "missing benchmark", "measured_gain": None}
    gain = candidate_tok_s / baseline_tok_s - 1.0
    if gain >= min_gain:
        return {"decision": "keep", "reason": f"verified +{gain*100:.1f}% tok/s",
                "measured_gain": gain}
    return {"decision": "revert",
            "reason": f"gain {gain*100:+.1f}% below {min_gain*100:.0f}% threshold",
            "measured_gain": gain}

def compare_logits(reference, candidate, *, atol=1e-4, rtol=1e-3) -> dict:
    """Tolerance gate for logits/outputs vs upstream."""
    if len(reference) != len(candidate):
        return {"ok": False, "reason": "length mismatch", "max_abs_err": None}
    max_err = 0.0; argmax_ref = argmax_cand = 0
    for i, (a, b) in enumerate(zip(reference, candidate)):
        max_err = max(max_err, abs(a - b))
        if a > reference[argmax_ref]: argmax_ref = i
        if b > candidate[argmax_cand]: argmax_cand = i
        if abs(a - b) > atol + rtol * abs(a):
            return {"ok": False, "reason": f"index {i}: {a} vs {b}",
                    "max_abs_err": max_err, "argmax_match": argmax_ref == argmax_cand}
    return {"ok": True, "reason": "within tolerance", "max_abs_err": max_err,
            "argmax_match": argmax_ref == argmax_cand}

def parse_llama_bench(text: str) -> list[dict]:
    """Parse llama-bench JSON output (list of test rows) if present."""
    try:
        data = json.loads(text)
    except Exception:
        return []
    rows = data if isinstance(data, list) else data.get("results", [])
    out = []
    for r in rows:
        if isinstance(r, dict) and "avg_ts" in r:
            out.append({"model": r.get("model_filename"), "n_prompt": r.get("n_prompt"),
                        "n_gen": r.get("n_gen"), "tok_s": r["avg_ts"],
                        "stddev": r.get("stddev_ts")})
    return out

# ---------------------------------------------------------------- synthetic model
def synthetic_model_spec() -> dict:
    """Tiny random-weight model spec: generated locally, never downloaded.
    Random weights verify kernels/throughput; they say nothing about quality."""
    return {"arch": "llama", "n_layer": 4, "n_embd": 256, "n_head": 8,
            "n_head_kv": 8, "n_ff": 512, "n_vocab": 1024, "n_ctx": 512,
            "dtype": "f16", "seed": 1337,
            "note": "generate GGUF locally via gguf-py writer; no download"}

# ---------------------------------------------------------------- bundle
EXPERT_PROMPT = """Project Gas Giant round {round} attached — full bundle.
Goal: Copperhead speeds up everything possible within llama.cpp (fork of
ggml-org/llama.cpp), Replicate decision-model loop driving candidates.
Independently verify: manifest hashes; build the fork branch CPU Release;
run the included tests; check correctness-vs-upstream evidence (logits/
kernel tolerance); rerun benchmarks on the locally generated tiny model
(no download); rerun prior rounds' harnesses unchanged; write new
adversarial tests for the changed paths; full breakdown with counts,
reproducers, root causes, and next candidates ranked by expected gain.
Honest numbers only — a revert with evidence beats a fake speedup."""

def build_bundle(out_zip, *, round_no: int, include: list, benchmarks: dict,
                 notes: str = "") -> dict:
    """Package a round like the Copperhead bundles: files + benchmarks +
    notes + SHA-256 manifest + expert prompt. Returns manifest dict."""
    out_zip = Path(out_zip); out_zip.parent.mkdir(parents=True, exist_ok=True)
    manifest = {"project": "gas-giant", "round": round_no, "ts": time.time(),
                "files": {}}
    with zipfile.ZipFile(out_zip, "w", zipfile.ZIP_DEFLATED) as z:
        for item in include:
            p = Path(item)
            if p.is_dir():
                files = [f for f in sorted(p.rglob("*")) if f.is_file()
                         and ".git" not in f.parts and "build" not in f.parts]
            elif p.exists():
                files = [p]
            else:
                continue
            for f in files:
                arc = str(f.relative_to(p.parent)) if p.is_dir() else f.name
                data = f.read_bytes()
                z.writestr(arc, data)
                manifest["files"][arc] = {
                    "sha256": hashlib.sha256(data).hexdigest(), "size": len(data)}
        bench = json.dumps(benchmarks, indent=1).encode()
        z.writestr("benchmarks.json", bench)
        manifest["files"]["benchmarks.json"] = {
            "sha256": hashlib.sha256(bench).hexdigest(), "size": len(bench)}
        prompt = EXPERT_PROMPT.format(round=round_no).encode()
        z.writestr("EXPERT-PROMPT.txt", prompt)
        if notes:
            z.writestr("NOTES.md", notes.encode())
        z.writestr("MANIFEST.json", json.dumps(manifest, indent=1))
    manifest["bundle"] = str(out_zip)
    manifest["bundle_sha256"] = hashlib.sha256(out_zip.read_bytes()).hexdigest()
    manifest["bundle_size"] = out_zip.stat().st_size
    return manifest
