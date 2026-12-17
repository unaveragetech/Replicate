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
import hashlib, json, math, os, time, zipfile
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
    if not _is_number(v):
        return False
    try:
        return math.isfinite(float(v))
    except (OverflowError, ValueError):
        return False  # huge ints are not finite floats; never crash

def _canonical(v):
    """Type-tagged canonical form: 1, 1.0 and True are distinct, dict
    key order is irrelevant, huge ints / NaN / inf are rejected."""
    if v is None or isinstance(v, (str, bool)):
        return [type(v).__name__, v]
    if isinstance(v, int):
        if abs(v) > 2**63:
            raise ValueError("integer out of canonical range")
        return ["int", v]
    if isinstance(v, float):
        if not math.isfinite(v):
            raise ValueError("non-finite float")
        return ["float", repr(v)]
    if isinstance(v, (list, tuple)):
        return ["list", [_canonical(x) for x in v]]
    if isinstance(v, dict):
        items = []
        for k, val in v.items():
            if not isinstance(k, str) or not k:
                raise ValueError("descriptor keys must be non-empty strings")
            items.append([k, _canonical(val)])
        return ["dict", sorted(items)]
    raise ValueError(f"unsupported descriptor value type {type(v).__name__}")

def _workload_fingerprint(w):
    if not isinstance(w, dict) or not w:
        raise ValueError("workload descriptor must be a non-empty dict")
    return json.dumps(_canonical(w), sort_keys=True, separators=(",", ":"))

# ---------------------------------------------------------------- decision model
class GasGiantBrain:
    """Tiny online bandit over candidate areas. Prior from the catalogue,
    posterior from ledger outcomes. One dot product, no download.

    Attempts/failures/gains are keyed by (area, gain_kind): a tooling
    outcome must never move a tok/s prior, in either direction. The
    failure penalty is additive, so it is monotonic even when the
    posterior gain is negative (a multiplicative penalty would reward
    failures there). Ledger lines are deduplicated canonically (key
    order / spacing / 1 vs 1.0 do not create new evidence) and appends
    are single O_APPEND writes with fsync."""
    MAX_GAIN = 100.0  # fraction; beyond this is corrupt, not evidence
    def __init__(self, ledger_path=None):
        self.ledger_path = Path(ledger_path) if ledger_path else \
            Path.home() / ".cache" / "replicate" / "gas-giant-ledger.jsonl"
        self.area_gain = {}     # (area, gain_kind) -> [sum_gain, n]
        self.area_fail = {}     # (area, gain_kind) -> failures
        self.area_attempts = {} # (area, gain_kind) -> attempts
        self._seen = set()      # canonical ledger records
        self._replay()
    def _valid_record(self, rec):
        if not isinstance(rec, dict): return False
        if rec.get("decision") not in ("keep", "revert"): return False
        if not isinstance(rec.get("area"), str) or not rec["area"]: return False
        gain = rec.get("measured_gain")
        if gain is not None and (not _finite_number(gain)
                                 or abs(float(gain)) > self.MAX_GAIN):
            return False
        kind = rec.get("gain_kind", "end_to_end_tok_s")
        if not isinstance(kind, str) or not kind: return False
        note = rec.get("note", "")
        if not isinstance(note, str): return False
        cand = rec.get("candidate")
        if cand is not None and (not isinstance(cand, str) or not cand):
            return False
        ts = rec.get("ts")
        if ts is not None and not _finite_number(ts): return False
        return True
    @staticmethod
    def _canonical_record(rec):
        norm = dict(rec)
        if norm.get("measured_gain") is not None:
            norm["measured_gain"] = float(norm["measured_gain"])
        if norm.get("ts") is not None:
            norm["ts"] = float(norm["ts"])
        norm.setdefault("gain_kind", "end_to_end_tok_s")
        norm.setdefault("note", "")
        return json.dumps(norm, sort_keys=True, separators=(",", ":"),
                          allow_nan=False)
    def _replay(self):
        if not self.ledger_path.exists(): return
        for line in self.ledger_path.read_text(errors="replace").splitlines():
            line = line.strip()
            if not line: continue
            try: rec = json.loads(line)
            except Exception: continue
            if not self._valid_record(rec): continue
            try: canon = self._canonical_record(rec)
            except Exception: continue
            if canon in self._seen: continue
            self._seen.add(canon)
            self._observe(rec, persist=False)
    def _observe(self, rec, persist=True):
        if not self._valid_record(rec):
            raise ValueError(f"invalid ledger record: {rec!r}")
        canon = self._canonical_record(rec)
        if persist and canon in self._seen:
            return False  # duplicate evidence counts once, even live
        area = rec["area"]; kind = rec.get("gain_kind", "end_to_end_tok_s")
        key = (area, kind)
        self.area_attempts[key] = self.area_attempts.get(key, 0) + 1
        gain = rec.get("measured_gain")
        if gain is not None:
            s_, n = self.area_gain.get(key, [0.0, 0])
            total = s_ + float(gain)
            if not math.isfinite(total):
                raise ValueError("derived gain sum is not finite")
            self.area_gain[key] = [total, n + 1]
        if rec["decision"] == "revert":
            self.area_fail[key] = self.area_fail.get(key, 0) + 1
        self._seen.add(canon)
        if persist:
            self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
            data = (canon + "\n").encode()
            fd = os.open(self.ledger_path,
                         os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
            try:
                written = os.write(fd, data)  # one append write
                if written != len(data):
                    raise OSError("short ledger write")
                os.fsync(fd)
            finally:
                os.close(fd)
        return True
    def fail_rate(self, area, gain_kind="end_to_end_tok_s") -> float:
        key = (area, gain_kind)
        attempts = self.area_attempts.get(key, 0)
        if attempts <= 0: return 0.0
        return min(1.0, max(0.0, self.area_fail.get(key, 0) / attempts))
    def score(self, c: Candidate) -> float:
        if not (_finite_number(c.expected_gain) and _finite_number(c.risk)
                and _finite_number(c.effort)):
            raise ValueError(f"candidate {c.id} has non-finite priors")
        s_, n = self.area_gain.get((c.area, c.gain_kind), [0.0, 0])
        posterior = (s_ + 2 * float(c.expected_gain)) / (n + 2)
        if not math.isfinite(posterior):
            raise ValueError("derived posterior gain is not finite")
        denom = 0.2 + float(c.effort)
        # Additive failure penalty: strictly decreasing in fail_rate for
        # positive, zero and negative posteriors alike.
        return (posterior * (1 - float(c.risk)) / denom
                - 0.05 * self.fail_rate(c.area, c.gain_kind) / denom)
    def rank(self, candidates=CATALOGUE):
        return sorted(((self.score(c), c) for c in candidates),
                      key=lambda t: t[0], reverse=True)
    def record(self, candidate: Candidate, *, decision: str,
               measured_gain=None, note=""):
        if not isinstance(note, str):
            raise ValueError("note must be a string")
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

    Workload descriptors are REQUIRED on both sides (non-empty dicts,
    canonically identical): tok/s without a proven identical workload
    is not evidence. Derived quantities (gain ratio, relative noise,
    required threshold) must be finite — overflow reverts, never keeps.
    Huge ints and other malformed measurements revert, never crash."""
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
    try:
        base_fp = _workload_fingerprint(baseline_workload)
        cand_fp = _workload_fingerprint(candidate_workload)
    except (ValueError, TypeError) as e:
        return revert(f"workload descriptor required/invalid: {e}")
    if base_fp != cand_fp:
        return revert("workloads differ; tok/s not comparable")
    noise = float(noise_margin)
    for name, sd, mean in (("baseline_stddev", baseline_stddev, baseline_tok_s),
                           ("candidate_stddev", candidate_stddev, candidate_tok_s)):
        if sd is not None:
            if not _finite_number(sd) or float(sd) < 0:
                return revert(f"{name} is not a finite non-negative number")
            rel = float(sd) / float(mean)
            if not math.isfinite(rel):
                return revert(f"{name} derived relative noise is not finite")
            noise += rel
            if not math.isfinite(noise):
                return revert("derived noise margin is not finite")
    gain = float(candidate_tok_s) / float(baseline_tok_s) - 1.0
    if not math.isfinite(gain):
        return revert("derived gain is not finite (overflow)")
    required = float(min_gain) + noise
    if not math.isfinite(required):
        return revert("derived required gain is not finite", gain)
    if gain >= required:
        return {"decision": "keep",
                "reason": f"verified +{gain*100:.1f}% tok/s (required {required*100:.1f}%)",
                "measured_gain": gain}
    return revert(f"gain {gain*100:+.1f}% below required {required*100:.1f}% "
                  f"(threshold {float(min_gain)*100:.1f}% + noise {noise*100:.1f}%)", gain)

def _flatten_logits(v):
    """Flatten nested lists/tuples; return (flat, shape) or raise ValueError.
    A bare scalar is not logits — at least one axis is required."""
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

    Rejects scalar, empty, ragged, shape-mismatched, non-numeric, bool,
    NaN, inf and huge-int logits on either side, and invalid tolerances.
    Argmax is PER ROW (last axis): every position's first-max index must
    match, because a flipped argmax at any position is a different
    generated token even inside tolerance and even if the global argmax
    is unchanged. Derived errors must be finite."""
    def fail(reason, **kw):
        return {"ok": False, "reason": reason, "max_abs_err": kw.get("max_abs_err"),
                "argmax_match": kw.get("argmax_match"),
                "argmax_rows": kw.get("argmax_rows")}
    for name, tol in (("atol", atol), ("rtol", rtol)):
        if not _finite_number(tol) or float(tol) < 0:
            return fail(f"{name} must be a finite non-negative number")
    if type(require_argmax) is not bool:
        return fail("require_argmax is not a genuine bool")
    try:
        ref, ref_shape = _flatten_logits(reference)
        cand, cand_shape = _flatten_logits(candidate)
    except (ValueError, TypeError, RecursionError) as e:
        return fail(str(e) or "invalid logits")
    if ref_shape == () or cand_shape == ():
        return fail("scalar logits are not a distribution")
    if ref_shape != cand_shape:
        return fail(f"shape mismatch {ref_shape} vs {cand_shape}")
    row_len = ref_shape[-1]
    argmax_rows = []
    for r in range(len(ref) // row_len):
        ref_row = ref[r * row_len:(r + 1) * row_len]
        cand_row = cand[r * row_len:(r + 1) * row_len]
        argmax_rows.append((max(range(row_len), key=lambda i: ref_row[i]),
                            max(range(row_len), key=lambda i: cand_row[i])))
    argmax_match = all(a == b for a, b in argmax_rows)
    max_err = 0.0
    for i, (a, b) in enumerate(zip(ref, cand)):
        err = abs(a - b)
        if not math.isfinite(err):
            return fail(f"index {i}: derived error is not finite (overflow)",
                        argmax_match=argmax_match, argmax_rows=argmax_rows)
        max_err = max(max_err, err)
        bound = float(atol) + float(rtol) * abs(a)
        # bound may overflow to inf only when it mathematically exceeds
        # every finite err, so the comparison stays sound.
        if err > bound:
            return fail(f"index {i}: {a} vs {b}", max_abs_err=max_err,
                        argmax_match=argmax_match, argmax_rows=argmax_rows)
    if require_argmax and not argmax_match:
        bad = next(i for i, (a, b) in enumerate(argmax_rows) if a != b)
        return fail(f"argmax mismatch in row {bad}: "
                    f"{argmax_rows[bad][0]} vs {argmax_rows[bad][1]} "
                    f"(within tolerance but different token)",
                    max_abs_err=max_err, argmax_match=False,
                    argmax_rows=argmax_rows)
    return {"ok": True, "reason": "within tolerance", "max_abs_err": max_err,
            "argmax_match": argmax_match, "argmax_rows": argmax_rows,
            "shape": ref_shape}

# llama-bench workload identity: every field that changes what the
# tok/s number means. Rows differing in any of these are different
# workloads, never duplicates of each other.
_BENCH_INT_FIELDS = ("n_prompt", "n_gen", "n_batch", "n_ubatch",
                     "n_threads", "n_threads_batch", "n_ctx", "n_gpu_layers")
_BENCH_STR_FIELDS = ("model_filename", "model_type", "type_k", "type_v",
                     "backend", "flash_attn")

def parse_llama_bench(text) -> list[dict]:
    """Parse llama-bench JSON output.

    Strict and crash-free: malformed rows (null/NaN/inf/huge-int/string
    tok/s, bool or non-integer counts, wrong-typed fingerprint fields,
    NaN/invalid stddev) are dropped, never repaired silently and never
    raising. The workload fingerprint covers batch/ubatch, threads,
    KV types and model identity; duplicates are exact-fingerprint
    duplicates only, first wins. Each row carries its full workload
    descriptor for the gate."""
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
        if r.get("n_prompt") is None and r.get("n_gen") is None:
            continue
        workload, valid = {}, True
        for f in _BENCH_INT_FIELDS:
            v = r.get(f)
            if v is None:
                continue
            if type(v) is not int or v < 0 or v > 2**63:
                valid = False; break
            workload[f] = v
        if not valid:
            continue
        for f in _BENCH_STR_FIELDS:
            v = r.get(f)
            if v is None:
                continue
            if not isinstance(v, str):
                valid = False; break
            workload[f] = v
        if not valid:
            continue
        stddev = r.get("stddev_ts")
        if stddev is not None and (not _finite_number(stddev)
                                   or float(stddev) < 0):
            continue  # NaN/invalid stddev: row is not evidence
        try:
            fp = _workload_fingerprint(workload) if workload else None
        except (ValueError, TypeError):
            continue
        if fp is None or fp in seen:
            continue
        seen.add(fp)
        out.append({"model": workload.get("model_filename"),
                    "n_prompt": workload.get("n_prompt"),
                    "n_gen": workload.get("n_gen"),
                    "n_batch": workload.get("n_batch"),
                    "n_ubatch": workload.get("n_ubatch"),
                    "n_threads": workload.get("n_threads"),
                    "type_k": workload.get("type_k"),
                    "type_v": workload.get("type_v"),
                    "workload": workload,
                    "tok_s": float(tok_s),
                    "stddev": float(stddev) if stddev is not None else None})
    return out

# ---------------------------------------------------------------- synthetic model
def synthetic_model_spec() -> dict:
    """Tiny random-weight model spec: generated locally, never downloaded.
    Random weights verify kernels/throughput; they say nothing about quality."""
    return {"arch": "llama", "n_layer": 4, "n_embd": 256, "n_head": 8,
            "n_head_kv": 8, "n_ff": 512, "n_vocab": 1024, "n_ctx": 512,
            "dtype": "f32", "seed": 1337,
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

_BUNDLE_RESERVED = {"manifest.json", "benchmarks.json", "expert-prompt.txt",
                    "notes.md"}

def build_bundle(out_zip, *, round_no: int, include: list, benchmarks: dict,
                 notes: str = "", require_tests: bool = True) -> dict:
    """Package a round like the Copperhead bundles: files + benchmarks +
    notes + SHA-256 manifest + expert prompt. Returns manifest dict.

    Strict: missing include paths, duplicate archive names, reserved
    names (a second MANIFEST.json anywhere) and — by default — a bundle
    with no test files all raise (never silently skipped); benchmarks
    must be strict JSON (no NaN).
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
    if type(require_tests) is not bool:
        raise ValueError("require_tests must be a bool")
    entries = {}  # arc -> bytes, duplicate detection
    def add(arc, data, generated=False):
        if not generated and Path(arc).name.lower() in _BUNDLE_RESERVED:
            raise ValueError(f"reserved bundle entry name: {arc}")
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
    if require_tests and not any(
            Path(a).name.startswith("test_") and a.endswith(".py")
            for a in entries):
        raise ValueError("bundle contains no test files (test_*.py); "
                         "a round bundle must ship its tests")
    add("benchmarks.json", bench, generated=True)
    add("EXPERT-PROMPT.txt", EXPERT_PROMPT.format(round=round_no).encode(),
        generated=True)
    if notes:
        add("NOTES.md", notes.encode(), generated=True)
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
