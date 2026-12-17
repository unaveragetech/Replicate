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
    gain_kind: str = "end_to_end_tok_s"  # gains of different kinds never mix
    status: str = "candidate"            # candidate | audit-only

# Expert order (round-0 Revise): honest baseline first, then real C++
# hot paths, FFI kernels only where fusion can beat ggml, Python tooling
# last and audit-only where NumPy already vectorizes the work.
CATALOGUE = [
    Candidate("build-flags", "build",
        "Build-flag sweep (march, LTO, thread count) as measured baseline hygiene",
        "no code change; establishes honest baseline configuration",
        0.05, 0.05, 0.15, "identical output; tok/s table"),
    Candidate("sampling-topk", "sampling",
        "Fused top-k/top-p/min-p sampling kernel",
        "single-pass partial selection instead of full sort where upstream sorts",
        0.04, 0.30, 0.35, "identical sampled ids under fixed seed vs upstream"),
    Candidate("thread-scheduling", "ggml-cpu",
        "Thread-pool / work-stealing audit for small matmuls (decode)",
        "profile decode at batch=1; tune chunking thresholds",
        0.04, 0.35, 0.55, "identical logits; decode tok/s"),
    Candidate("kv-cache-layout", "kv",
        "KV-cache layout / copy elision audit",
        "profile first; only change if copies show in profile",
        0.03, 0.40, 0.65, "identical logits vs upstream, same seed/prompt"),
    Candidate("rust-dequant-q4", "quant",
        "Copperhead Rust dequantize Q4_0/Q8_0 blocks via FFI (no Python lists)",
        "generated Rust unpack+scale linked into ggml, compare vs vec_dot path",
        0.03, 0.30, 0.65, "bit-exact dequantized values vs upstream"),
    Candidate("rust-rmsnorm", "ggml-cpu",
        "Copperhead forward-optimizer Rust kernel for RMSNorm (f32) via FFI",
        "export optimized Rust, FFI into ggml CPU backend behind env flag",
        0.02, 0.25, 0.55, "tolerance-exact vs upstream ggml op on random tensors"),
    Candidate("rust-rope", "ggml-cpu",
        "Copperhead Rust kernel for RoPE rotation via FFI",
        "forward-optimizer Rust, fused sin/cos pairs",
        0.015, 0.25, 0.50, "tolerance-exact vs upstream on random positions"),
    Candidate("rust-softmax", "ggml-cpu",
        "Copperhead Rust kernel for softmax / soft-max attention rows via FFI",
        "forward-optimizer Rust; exp approximation only if tolerance allows",
        0.01, 0.35, 0.55, "max-abs-error bound vs upstream; logits tolerance gate"),
    Candidate("py-tokenizer-bpe", "python-tooling",
        "Audit BPE merge loops vs existing implementation before any Copperhead work",
        "only if profile shows pure-Python merge loops not already vectorized/cached",
        0.008, 0.20, 0.35, "identical token ids vs reference on corpus samples",
        gain_kind="tooling_wall_time", status="audit-only"),
    Candidate("py-gguf-quant-audit", "python-tooling",
        "Audit gguf-py quantize/dequantize vs NumPy; Copperhead only on proven gaps",
        "gguf-py is NumPy-vectorized; list kernels measured slower (see REJECTED)",
        0.005, 0.15, 0.30, "bit-exact vs NumPy reference on random blocks",
        gain_kind="tooling_wall_time", status="audit-only"),
]

# Rejected honestly (round 0 evidence): Python-list kernels lose to
# NumPy/ggml; conversion overhead dominates. Not candidates.
REJECTED = [
    {"id": "list-rmsnorm", "reason": "Copperhead list kernel 0.64-0.98x vs pure Python at n=4096; NumPy/ggml far faster"},
    {"id": "list-softmax", "reason": "list conversion overhead; ggml row softmax is SIMD C++"},
    {"id": "list-silu", "reason": "list kernel measured loss; NumPy vectorized"},
    {"id": "list-dequant-q8", "reason": "list kernel measured loss vs NumPy dequant"},
    {"id": "list-quantize-vs-numpy", "reason": "3.14x vs pure Python but gguf-py already NumPy; no claim vs NumPy"},
    {"id": "bpe-pair-count-dict", "reason": "declined (untyped dict), 0.88x; needs typed rewrite + profile first"},
]

# ---------------------------------------------------------------- validation
def _is_number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)

def _finite_number(v):
    return _is_number(v) and math.isfinite(float(v))

# ---------------------------------------------------------------- decision model
class GasGiantBrain:
    """Tiny online bandit over candidate areas. Prior from the catalogue,
    posterior from ledger outcomes. One dot product, no download.

    Attempts are tracked explicitly and fail_rate is bounded to [0, 1]
    even if the ledger is corrupt. Gains are kept separate by kind
    (end-to-end tok/s vs tooling wall time vs kernel speedup): a tooling
    win must never inflate a tok/s prior."""
    def __init__(self, ledger_path=None):
        self.ledger_path = Path(ledger_path) if ledger_path else \
            Path.home() / ".cache" / "replicate" / "gas-giant-ledger.jsonl"
        self.area_gain = {}     # (area, gain_kind) -> [sum_gain, n]
        self.area_fail = {}     # area -> failures
        self.area_attempts = {} # area -> attempts (bounded denominator)
        self._seen_lines = set()
        self._replay()
    def _valid_record(self, rec):
        if not isinstance(rec, dict): return False
        if rec.get("decision") not in ("keep", "revert"): return False
        if not isinstance(rec.get("area"), str) or not rec["area"]: return False
        gain = rec.get("measured_gain")
        if gain is not None and not _finite_number(gain): return False
        kind = rec.get("gain_kind", "end_to_end_tok_s")
        if not isinstance(kind, str) or not kind: return False
        return True
    def _replay(self):
        if not self.ledger_path.exists(): return
        for line in self.ledger_path.read_text(errors="replace").splitlines():
            line = line.strip()
            if not line or line in self._seen_lines: continue  # duplicates once
            self._seen_lines.add(line)
            try: rec = json.loads(line)
            except Exception: continue
            if self._valid_record(rec):
                self._observe(rec, persist=False)
    def _observe(self, rec, persist=True):
        if not self._valid_record(rec):
            raise ValueError(f"invalid ledger record: {rec!r}")
        area = rec["area"]; kind = rec.get("gain_kind", "end_to_end_tok_s")
        self.area_attempts[area] = self.area_attempts.get(area, 0) + 1
        gain = rec.get("measured_gain")
        if gain is not None:
            key = (area, kind)
            s_, n = self.area_gain.get(key, [0.0, 0])
            self.area_gain[key] = [s_ + float(gain), n + 1]
        if rec["decision"] == "revert":
            self.area_fail[area] = self.area_fail.get(area, 0) + 1
        if persist:
            self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
            line = json.dumps(rec, allow_nan=False)
            with self.ledger_path.open("a") as f:
                f.write(line + "\n")
            self._seen_lines.add(line)
    def fail_rate(self, area) -> float:
        attempts = self.area_attempts.get(area, 0)
        if attempts <= 0: return 0.0
        return min(1.0, max(0.0, self.area_fail.get(area, 0) / attempts))
    def score(self, c: Candidate) -> float:
        s_, n = self.area_gain.get((c.area, c.gain_kind), [0.0, 0])
        posterior = (s_ + 2 * c.expected_gain) / (n + 2)   # prior = 2 pseudo-obs
        return posterior * (1 - c.risk) * (1 - 0.5 * self.fail_rate(c.area)) / (0.2 + c.effort)
    def rank(self, candidates=CATALOGUE):
        return sorted(((self.score(c), c) for c in candidates),
                      key=lambda t: t[0], reverse=True)
    def record(self, candidate: Candidate, *, decision: str,
               measured_gain=None, note=""):
        rec = {"ts": time.time(), "candidate": candidate.id, "area": candidate.area,
               "decision": decision, "measured_gain": measured_gain,
               "gain_kind": candidate.gain_kind, "note": note}
        self._observe(rec, persist=True)
        return rec

# ---------------------------------------------------------------- gate
def decide(*, correctness_ok, baseline_tok_s, candidate_tok_s,
           min_gain: float = 0.01, noise_margin: float = 0.0,
           baseline_workload=None, candidate_workload=None,
           baseline_stddev=None, candidate_stddev=None) -> dict:
    """Keep/revert gate. Correctness is a hard veto; then measured gain
    on an identical workload, above threshold + noise margin.

    Strict validation: correctness must be a genuine bool, throughputs
    finite positive numbers, thresholds finite and sane. Anything else
    reverts — a malformed measurement is not evidence."""
    def revert(reason, gain=None):
        return {"decision": "revert", "reason": reason, "measured_gain": gain}
    if type(correctness_ok) is not bool:
        return revert("correctness_ok is not a genuine bool")
    if not correctness_ok:
        return revert("correctness vs upstream failed")
    for name, v in (("baseline_tok_s", baseline_tok_s),
                    ("candidate_tok_s", candidate_tok_s)):
        if not _finite_number(v) or float(v) <= 0:
            return revert(f"{name} is not a finite positive number")
    if not _finite_number(min_gain) or not (0.0 <= float(min_gain) <= 1.0):
        return revert("min_gain must be finite and within [0, 1]")
    if not _finite_number(noise_margin) or not (0.0 <= float(noise_margin) <= 1.0):
        return revert("noise_margin must be finite and within [0, 1]")
    if (baseline_workload is None) != (candidate_workload is None):
        return revert("workload missing for one side; identical workload unproven")
    if baseline_workload is not None and baseline_workload != candidate_workload:
        return revert("workloads differ; tok/s not comparable")
    noise = float(noise_margin)
    for name, sd, mean in (("baseline_stddev", baseline_stddev, baseline_tok_s),
                           ("candidate_stddev", candidate_stddev, candidate_tok_s)):
        if sd is not None:
            if not _finite_number(sd) or float(sd) < 0:
                return revert(f"{name} is not a finite non-negative number")
            noise += float(sd) / float(mean)  # relative noise, both sides
    gain = float(candidate_tok_s) / float(baseline_tok_s) - 1.0
    required = float(min_gain) + noise
    if gain >= required:
        return {"decision": "keep",
                "reason": f"verified +{gain*100:.1f}% tok/s (required {required*100:.1f}%)",
                "measured_gain": gain}
    return revert(f"gain {gain*100:+.1f}% below required {required*100:.1f}% "
                  f"(threshold {float(min_gain)*100:.1f}% + noise {noise*100:.1f}%)", gain)

def _flatten_logits(v, shape=None):
    """Flatten nested lists/tuples; return (flat, shape) or raise ValueError."""
    if isinstance(v, (list, tuple)):
        if len(v) == 0:
            raise ValueError("empty logits")
        child_shapes, flat = [], []
        for item in v:
            f, sh = _flatten_logits(item)
            flat.extend(f); child_shapes.append(sh)
        if any(sh != child_shapes[0] for sh in child_shapes):
            raise ValueError("ragged logits shape")
        return flat, (len(v),) + child_shapes[0]
    if not _finite_number(v):
        raise ValueError(f"logit is not a finite number: {v!r}")
    return [float(v)], ()

def compare_logits(reference, candidate, *, atol=1e-4, rtol=1e-3,
                   require_argmax=True) -> dict:
    """Tolerance gate for logits/outputs vs upstream.

    Rejects empty, ragged, shape-mismatched, non-numeric, bool, NaN and
    inf logits on either side, and invalid tolerances. Argmax policy:
    first-max index must match (default), because a flipped argmax is a
    different generated token even inside tolerance; pass
    require_argmax=False only for near-tie analysis, never for the gate."""
    def fail(reason, **kw):
        return {"ok": False, "reason": reason, "max_abs_err": kw.get("max_abs_err"),
                "argmax_match": kw.get("argmax_match")}
    for name, tol in (("atol", atol), ("rtol", rtol)):
        if not _finite_number(tol) or float(tol) < 0:
            return fail(f"{name} must be a finite non-negative number")
    if type(require_argmax) is not bool:
        return fail("require_argmax is not a genuine bool")
    try:
        ref, ref_shape = _flatten_logits(reference)
        cand, cand_shape = _flatten_logits(candidate)
    except (ValueError, TypeError) as e:
        return fail(str(e))
    if ref_shape != cand_shape:
        return fail(f"shape mismatch {ref_shape} vs {cand_shape}")
    argmax_ref = max(range(len(ref)), key=lambda i: ref[i])
    argmax_cand = max(range(len(cand)), key=lambda i: cand[i])
    argmax_match = argmax_ref == argmax_cand
    max_err = 0.0
    for i, (a, b) in enumerate(zip(ref, cand)):
        err = abs(a - b); max_err = max(max_err, err)
        if err > float(atol) + float(rtol) * abs(a):
            return fail(f"index {i}: {a} vs {b}", max_abs_err=max_err,
                        argmax_match=argmax_match)
    if require_argmax and not argmax_match:
        return fail(f"argmax mismatch {argmax_ref} vs {argmax_cand} "
                    f"(within tolerance but different token)",
                    max_abs_err=max_err, argmax_match=False)
    return {"ok": True, "reason": "within tolerance", "max_abs_err": max_err,
            "argmax_match": argmax_match, "shape": ref_shape}

def parse_llama_bench(text) -> list[dict]:
    """Parse llama-bench JSON output. Robust to null/NaN/missing fields
    and duplicate rows: invalid rows are dropped, first duplicate wins."""
    if not isinstance(text, str) or not text.strip():
        return []
    try:
        data = json.loads(text)
    except Exception:
        return []
    if isinstance(data, list):
        rows = data
    elif isinstance(data, dict) and isinstance(data.get("results"), list):
        rows = data["results"]
    else:
        return []
    out, seen = [], set()
    for r in rows:
        if not isinstance(r, dict):
            continue
        tok_s = r.get("avg_ts")
        if not _finite_number(tok_s) or float(tok_s) <= 0:
            continue
        n_prompt, n_gen = r.get("n_prompt"), r.get("n_gen")
        if n_prompt is None and n_gen is None:
            continue
        for v in (n_prompt, n_gen):
            if v is not None and (not _is_number(v) or float(v) < 0
                                  or float(v) != int(float(v))):
                break
        else:
            model = r.get("model_filename")
            if model is not None and not isinstance(model, str):
                continue
            stddev = r.get("stddev_ts")
            if stddev is not None and (not _finite_number(stddev) or float(stddev) < 0):
                stddev = None
            key = (model, n_prompt, n_gen, r.get("n_threads"), r.get("type_k"),
                   r.get("type_v"))
            if key in seen:
                continue
            seen.add(key)
            out.append({"model": model, "n_prompt": n_prompt, "n_gen": n_gen,
                        "tok_s": float(tok_s),
                        "stddev": float(stddev) if stddev is not None else None})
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

_BUNDLE_EXCLUDE_DIRS = {".git", "build", ".venv", "__pycache__",
                        ".pytest_cache", ".replicate"}

def build_bundle(out_zip, *, round_no: int, include: list, benchmarks: dict,
                 notes: str = "") -> dict:
    """Package a round like the Copperhead bundles: files + benchmarks +
    notes + SHA-256 manifest + expert prompt. Returns manifest dict.

    Strict: missing include paths and duplicate archive names raise
    (never silently skipped); benchmarks must be strict JSON (no NaN).
    The manifest hashes every file in the zip except MANIFEST.json
    itself, which cannot hash itself; the bundle SHA-256 is returned
    and printed by the CLI for out-of-band verification."""
    if type(round_no) is not int or round_no < 0:
        raise ValueError("round_no must be a non-negative int")
    if not isinstance(benchmarks, dict):
        raise ValueError("benchmarks must be a dict")
    if not isinstance(notes, str):
        raise ValueError("notes must be a string")
    bench = json.dumps(benchmarks, indent=1, allow_nan=False).encode()
    out_zip = Path(out_zip); out_zip.parent.mkdir(parents=True, exist_ok=True)
    entries = {}  # arc -> bytes, duplicate detection
    def add(arc, data):
        if arc in entries:
            raise ValueError(f"duplicate bundle entry: {arc}")
        entries[arc] = data
    for item in include:
        p = Path(item)
        if not p.exists():
            raise FileNotFoundError(f"bundle include missing: {p}")
        if p.is_dir():
            files = [f for f in sorted(p.rglob("*")) if f.is_file()
                     and not (_BUNDLE_EXCLUDE_DIRS & set(f.parts))
                     and f.suffix != ".pyc" and f.resolve() != out_zip.resolve()]
            for f in files:
                add(str(f.relative_to(p.parent)), f.read_bytes())
        else:
            add(p.name, p.read_bytes())
    add("benchmarks.json", bench)
    add("EXPERT-PROMPT.txt", EXPERT_PROMPT.format(round=round_no).encode())
    if notes:
        add("NOTES.md", notes.encode())
    manifest = {"project": "gas-giant", "round": round_no, "ts": time.time(),
                "files": {arc: {"sha256": hashlib.sha256(data).hexdigest(),
                                "size": len(data)}
                          for arc, data in sorted(entries.items())},
                "manifest_note": "covers every zip entry except MANIFEST.json itself"}
    with zipfile.ZipFile(out_zip, "w", zipfile.ZIP_DEFLATED) as z:
        for arc, data in sorted(entries.items()):
            z.writestr(arc, data)
        z.writestr("MANIFEST.json", json.dumps(manifest, indent=1, allow_nan=False))
    manifest["bundle"] = str(out_zip)
    manifest["bundle_sha256"] = hashlib.sha256(out_zip.read_bytes()).hexdigest()
    manifest["bundle_size"] = out_zip.stat().st_size
    return manifest

def default_bundle_include(root=".") -> list:
    """All source, all tests, scripts and docs — a round bundle must
    never ship without the full test suite."""
    root = Path(root)
    names = ["replicate", "tests", "scripts", "demo", "GAS-GIANT.md",
             "README.md", "pyproject.toml"]
    return [str(root / n) for n in names if (root / n).exists()]
