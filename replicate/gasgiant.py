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
import hashlib, json, math, os, sqlite3, struct, time, uuid, zipfile
from dataclasses import dataclass, field, asdict
from pathlib import Path


# ---------------------------------------------------------------- validation
# One shared admissible domain: candidate priors, gate, brain, ledger
# and ExperimentRecord all validate against these same bounds, so a
# value admitted by one path can never be corrupt evidence in another.
MAX_PLAUSIBLE_GAIN = 10.0    # +1000% tok/s; beyond is corrupt, not evidence
MIN_PLAUSIBLE_GAIN = -1.0    # exclusive: positive tok/s ratio gain > -1
MAX_TOK_S = 1e9
GAIN_KINDS = ("end_to_end_tok_s", "tooling_wall_time")
DECISIONS = ("keep", "revert")

def _is_number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)

def _finite_number(v):
    if not _is_number(v):
        return False
    try:
        return math.isfinite(float(v))
    except (OverflowError, ValueError):
        return False  # huge ints are not finite floats; never crash

def _valid_gain(v):
    return _finite_number(v) and MIN_PLAUSIBLE_GAIN < float(v) <= MAX_PLAUSIBLE_GAIN

def _valid_unit(v):
    return _finite_number(v) and 0.0 <= float(v) <= 1.0

def validate_candidate_fields(*, expected_gain, risk, effort,
                              gain_kind="end_to_end_tok_s", status="candidate"):
    """Shared admissible domain for candidate priors. Raises ValueError."""
    if not _valid_gain(expected_gain):
        raise ValueError(f"expected_gain {expected_gain!r} outside "
                         f"({MIN_PLAUSIBLE_GAIN}, {MAX_PLAUSIBLE_GAIN}]")
    if not _valid_unit(risk):
        raise ValueError(f"risk {risk!r} outside [0, 1]")
    if not _valid_unit(effort):
        raise ValueError(f"effort {effort!r} outside [0, 1]")
    if gain_kind not in GAIN_KINDS:
        raise ValueError(f"gain_kind {gain_kind!r} not in {GAIN_KINDS}")
    if status not in ("candidate", "audit-only"):
        raise ValueError(f"status {status!r} invalid")

def validate_decision_gain(decision, measured_gain):
    """Shared admissible domain for an outcome. Keep requires a
    measured, positive, plausible gain — never None, never absurd."""
    if decision not in DECISIONS:
        raise ValueError(f"decision {decision!r} not in {DECISIONS}")
    if measured_gain is not None and not _valid_gain(measured_gain):
        raise ValueError(f"measured_gain {measured_gain!r} outside "
                         f"({MIN_PLAUSIBLE_GAIN}, {MAX_PLAUSIBLE_GAIN}]")
    if decision == "keep":
        if measured_gain is None:
            raise ValueError("keep requires a measured gain")
        if float(measured_gain) <= 0:
            raise ValueError("keep requires a positive measured gain")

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
    def __post_init__(self):
        for f in ("id", "area", "title", "mechanism", "verify"):
            v = getattr(self, f)
            if not isinstance(v, str) or not v:
                raise ValueError(f"candidate {f} must be a non-empty string")
        validate_candidate_fields(expected_gain=self.expected_gain,
                                  risk=self.risk, effort=self.effort,
                                  gain_kind=self.gain_kind, status=self.status)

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

# ---------------------------------------------------------------- canonical form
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

def _descriptor_fingerprint(d, what):
    if not isinstance(d, dict) or not d:
        raise ValueError(f"{what} descriptor must be a non-empty dict")
    canon = json.dumps(_canonical(d), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canon.encode()).hexdigest()

def _workload_fingerprint(w):
    return _descriptor_fingerprint(w, "workload")

def workload_fingerprint(workload) -> str:
    """SHA-256 of the canonical workload descriptor (what was run:
    model, prompt, shape, seed...). Treatment never enters it."""
    return _descriptor_fingerprint(workload, "workload")

def treatment_fingerprint(treatment) -> str:
    """SHA-256 of the canonical treatment descriptor (what was changed:
    candidate, build flags, kernel...). Workload never enters it, so
    baseline/candidate share a workload fingerprint and differ here."""
    return _descriptor_fingerprint(treatment, "treatment")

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
    MAX_GAIN = MAX_PLAUSIBLE_GAIN  # shared admissible domain
    def __init__(self, ledger_path=None):
        self.ledger_path = Path(ledger_path) if ledger_path else \
            Path.home() / ".cache" / "replicate" / "gas-giant-ledger.jsonl"
        self.area_gain = {}     # (area, gain_kind) -> [sum_gain, n]
        self.area_fail = {}     # (area, gain_kind) -> failures
        self.area_attempts = {} # (area, gain_kind) -> attempts
        self._seen = set()      # canonical ledger records
        self._attempt_ids = {}  # attempt_id -> canonical record
        self._sqlite = self.ledger_path.suffix in (".db", ".sqlite", ".sqlite3")
        self._replay()
    def _valid_record(self, rec):
        if not isinstance(rec, dict): return False
        try:
            validate_decision_gain(rec.get("decision"), rec.get("measured_gain"))
        except ValueError:
            return False
        if not isinstance(rec.get("area"), str) or not rec["area"]: return False
        kind = rec.get("gain_kind", "end_to_end_tok_s")
        if kind not in GAIN_KINDS: return False
        note = rec.get("note", "")
        if not isinstance(note, str): return False
        cand = rec.get("candidate")
        if cand is not None and (not isinstance(cand, str) or not cand):
            return False
        ts = rec.get("ts")
        if ts is not None and (not _finite_number(ts) or float(ts) < 0):
            return False
        aid = rec.get("attempt_id")
        if aid is not None and (not isinstance(aid, str) or not aid
                                or len(aid) > 128):
            return False
        effort = rec.get("effort")
        if effort is not None and not _valid_unit(effort): return False
        # Optional canonical-experiment payloads must validate too:
        # a record the ledger accepts must be a valid ExperimentRecord.
        if any(k in rec for k in ("workload", "treatment", "logits",
                                  "timing_samples")):
            try:
                ExperimentRecord.from_dict(rec)
            except Exception:
                return False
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
        if self._sqlite:
            if not self.ledger_path.exists(): return
            for rec in ExperimentLedger(self.ledger_path).records():
                if not self._valid_record(rec): continue
                try: canon = self._canonical_record(rec)
                except Exception: continue
                if canon in self._seen: continue
                self._seen.add(canon)
                if rec.get("attempt_id"):
                    self._attempt_ids[rec["attempt_id"]] = canon
                self._apply(rec)
            return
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
            if rec.get("attempt_id"):
                if rec["attempt_id"] in self._attempt_ids: continue
                self._attempt_ids[rec["attempt_id"]] = canon
            self._apply(rec)
    def _apply(self, rec):
        """Update the model from a validated, committed record only."""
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

    def _observe(self, rec, persist=True):
        if not self._valid_record(rec):
            raise ValueError(f"invalid ledger record: {rec!r}")
        canon = self._canonical_record(rec)
        aid = rec.get("attempt_id")
        if aid is not None and aid in self._attempt_ids:
            if self._attempt_ids[aid] == canon:
                return False  # exact replay of a committed attempt
            raise ValueError(f"attempt_id {aid!r} already committed "
                             "with a different record")
        if canon in self._seen:
            return False  # duplicate evidence counts once, even live
        if persist:
            # Commit first; the model updates only from committed,
            # validated records. A failed write changes nothing.
            if self._sqlite:
                ExperimentLedger(self.ledger_path).append(rec)
            else:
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
        self._seen.add(canon)
        if aid is not None:
            self._attempt_ids[aid] = canon
        self._apply(rec)
        return True

    def export_jsonl(self, path) -> int:
        """Export committed records as canonical JSONL. Returns count."""
        if self._sqlite:
            return ExperimentLedger(self.ledger_path).export_jsonl(path)
        lines = []
        if self.ledger_path.exists():
            seen = set()
            for line in self.ledger_path.read_text(errors="replace").splitlines():
                line = line.strip()
                if not line: continue
                try: rec = json.loads(line)
                except Exception: continue
                if not self._valid_record(rec): continue
                canon = self._canonical_record(rec)
                if canon in seen: continue
                seen.add(canon); lines.append(canon)
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text("".join(l + "\n" for l in lines))
        return len(lines)

    def fail_rate(self, area, gain_kind="end_to_end_tok_s") -> float:
        key = (area, gain_kind)
        attempts = self.area_attempts.get(key, 0)
        if attempts <= 0: return 0.0
        return min(1.0, max(0.0, self.area_fail.get(key, 0) / attempts))
    def score(self, c: Candidate) -> float:
        validate_candidate_fields(expected_gain=c.expected_gain, risk=c.risk,
                                  effort=c.effort, gain_kind=c.gain_kind,
                                  status=c.status)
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
               measured_gain=None, note="", attempt_id=None,
               workload=None, treatment=None, logits=None,
               timing_samples=None):
        if not isinstance(note, str):
            raise ValueError("note must be a string")
        validate_candidate_fields(expected_gain=candidate.expected_gain,
                                  risk=candidate.risk, effort=candidate.effort,
                                  gain_kind=candidate.gain_kind,
                                  status=candidate.status)
        rec = {"ts": time.time(), "candidate": candidate.id, "area": candidate.area,
               "decision": decision, "measured_gain": measured_gain,
               "gain_kind": candidate.gain_kind, "note": note,
               "effort": float(candidate.effort),
               "attempt_id": attempt_id or uuid.uuid4().hex}
        if workload is not None: rec["workload"] = workload
        if treatment is not None: rec["treatment"] = treatment
        if logits is not None: rec["logits"] = logits
        if timing_samples is not None: rec["timing_samples"] = timing_samples
        if workload is not None:
            rec["workload_fingerprint"] = workload_fingerprint(workload)
        if treatment is not None:
            rec["treatment_fingerprint"] = treatment_fingerprint(treatment)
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
        if not _finite_number(v) or float(v) <= 0 or float(v) > MAX_TOK_S:
            return revert(f"{name} is not a finite positive plausible number")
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
    if not _valid_gain(gain):
        return revert(f"derived gain {gain:+.1%} outside plausible bounds "
                      f"({MIN_PLAUSIBLE_GAIN:.0%}, {MAX_PLAUSIBLE_GAIN:.0%}]")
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
# workloads, never duplicates of each other. The full original record
# is preserved on each parsed row ("record"); nothing is silently
# dropped from evidence.
_BENCH_INT_FIELDS = ("n_prompt", "n_gen", "n_batch", "n_ubatch",
                     "n_threads", "n_threads_batch", "n_ctx", "n_gpu_layers",
                     "n_depth", "seed", "reps", "n_reps")
_BENCH_STR_FIELDS = ("model_filename", "model_type", "model_sha256",
                     "model_sha", "type_k", "type_v", "backend")
_BENCH_BOOL_FIELDS = ("flash_attn", "use_mmap", "mmap", "use_mlock",
                      "no_kv_offload", "split_mode_none")
# int fields that must be positive when present (zero = no work / invalid)
_BENCH_POSITIVE = {"n_batch", "n_ubatch", "n_threads", "n_threads_batch",
                   "n_ctx", "reps", "n_reps"}

def _reject_duplicate_keys(pairs):
    obj = {}
    for k, v in pairs:
        if k in obj:
            raise ValueError(f"duplicate JSON key {k!r}")
        obj[k] = v
    return obj

class _NonFinite:
    """Sentinel for NaN/Infinity literals: poisons only its own row."""
    def __repr__(self): return "NonFinite"
_NONFINITE = _NonFinite()

def _reject_constant(name):
    return _NONFINITE

def _contains_nonfinite(v):
    if v is _NONFINITE: return True
    if isinstance(v, dict): return any(_contains_nonfinite(x) for x in v.values())
    if isinstance(v, list): return any(_contains_nonfinite(x) for x in v)
    return False

def parse_llama_bench(text) -> list[dict]:
    """Parse llama-bench JSON output.

    Strict and crash-free: duplicate JSON keys and NaN/Infinity
    constants reject the whole input; malformed rows (null/huge-int/
    string tok/s, bool or non-integer counts, wrong-typed fields,
    flash_attn/use_mmap not genuine bools, zero total work
    n_prompt+n_gen==0, invalid stddev/samples) are dropped, never
    repaired silently and never raising. The workload fingerprint
    covers model identity incl. SHA, seed, n_depth, mmap, reps,
    batch/ubatch, threads and KV types; duplicates are exact-
    fingerprint duplicates only, first wins. Each row preserves the
    full original record plus extracted fields and raw samples."""
    if not isinstance(text, str) or not text.strip():
        return []
    try:
        data = json.loads(text, object_pairs_hook=_reject_duplicate_keys,
                          parse_constant=_reject_constant)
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
        if not isinstance(r, dict) or _contains_nonfinite(r):
            continue
        tok_s = r.get("avg_ts")
        if not _finite_number(tok_s) or float(tok_s) <= 0 or float(tok_s) > MAX_TOK_S:
            continue
        # zero work is not a benchmark
        n_prompt, n_gen = r.get("n_prompt"), r.get("n_gen")
        if n_prompt is None and n_gen is None:
            continue
        workload, valid = {}, True
        for f in _BENCH_INT_FIELDS:
            v = r.get(f)
            if v is None:
                continue
            if type(v) is not int or v > 2**63 or v < -2**63:
                valid = False; break
            if f == "seed":
                pass  # seeds may be negative (-1 = random upstream)
            elif f in _BENCH_POSITIVE:
                if v <= 0: valid = False; break
            elif v < 0:
                valid = False; break
            workload[f] = v
        if not valid:
            continue
        if (workload.get("n_prompt", 0) + workload.get("n_gen", 0)) <= 0:
            continue  # zero-work row
        for f in _BENCH_STR_FIELDS:
            v = r.get(f)
            if v is None:
                continue
            if not isinstance(v, str) or not v:
                valid = False; break
            if f in ("model_sha256", "model_sha") and (
                    len(v) != 64 or any(c not in "0123456789abcdefABCDEF"
                                        for c in v)):
                valid = False; break
            workload[f] = v.lower() if f.startswith("model_sha") else v
        if not valid:
            continue
        for f in _BENCH_BOOL_FIELDS:
            v = r.get(f)
            if v is None:
                continue
            if type(v) is not bool:
                valid = False; break
            workload[f] = v
        if not valid:
            continue
        stddev = r.get("stddev_ts")
        if stddev is not None and (not _finite_number(stddev)
                                   or float(stddev) < 0):
            continue
        samples = r.get("samples_ts")
        if samples is not None:
            if (not isinstance(samples, list) or not samples
                    or any(not _finite_number(v) or float(v) <= 0
                           or float(v) > MAX_TOK_S for v in samples)):
                continue
            samples = [float(v) for v in samples]
        try:
            fp = _workload_fingerprint(workload) if workload else None
        except (ValueError, TypeError):
            continue
        if fp is None or fp in seen:
            continue
        seen.add(fp)
        out.append({"model": workload.get("model_filename"),
                    "model_sha256": workload.get("model_sha256")
                                    or workload.get("model_sha"),
                    "seed": workload.get("seed"),
                    "n_depth": workload.get("n_depth"),
                    "use_mmap": workload.get("use_mmap", workload.get("mmap")),
                    "flash_attn": workload.get("flash_attn"),
                    "reps": workload.get("reps", workload.get("n_reps")),
                    "n_prompt": workload.get("n_prompt"),
                    "n_gen": workload.get("n_gen"),
                    "n_batch": workload.get("n_batch"),
                    "n_ubatch": workload.get("n_ubatch"),
                    "n_threads": workload.get("n_threads"),
                    "type_k": workload.get("type_k"),
                    "type_v": workload.get("type_v"),
                    "workload": workload,
                    "workload_fingerprint": fp,
                    "tok_s": float(tok_s),
                    "stddev": float(stddev) if stddev is not None else None,
                    "samples_ts": samples,
                    "timing_samples": ({"candidate": samples}
                                       if samples is not None else None),
                    "record": dict(r)})
    return out

# ---------------------------------------------------------------- experiment record
_LOGITS_DTYPES = {"f16": ("e", 2), "f32": ("f", 4), "f64": ("d", 8)}

def _validate_logits_metadata(meta):
    """Strict logits metadata: shape/dtype/byte-order/hashes/argmax rows
    must be internally consistent. Returns normalized copy."""
    if not isinstance(meta, dict) or not meta:
        raise ValueError("logits metadata must be a non-empty dict")
    shape = meta.get("shape")
    if (not isinstance(shape, (list, tuple)) or len(shape) < 1
            or any(type(d) is not int or d <= 0 or d > 2**31 for d in shape)):
        raise ValueError(f"logits shape invalid: {shape!r}")
    shape = [int(d) for d in shape]
    dtype = meta.get("dtype", "f32")
    if dtype not in _LOGITS_DTYPES:
        raise ValueError(f"logits dtype {dtype!r} not in {sorted(_LOGITS_DTYPES)}")
    order = meta.get("byte_order", "little")
    if order not in ("little", "big"):
        raise ValueError(f"logits byte_order {order!r} invalid")
    count = math.prod(shape)
    if count > 2**31:
        raise ValueError("logits element count absurd")
    nbytes = count * _LOGITS_DTYPES[dtype][1]
    for k in ("reference_nbytes", "candidate_nbytes"):
        if k in meta and meta[k] != nbytes:
            raise ValueError(f"{k} {meta[k]!r} != shape*dtype bytes {nbytes}")
    for k in ("reference_sha256", "candidate_sha256"):
        v = meta.get(k)
        if v is not None and (not isinstance(v, str) or len(v) != 64
                              or any(c not in "0123456789abcdef" for c in v)):
            raise ValueError(f"{k} must be lowercase sha256 hex")
    rows = meta.get("argmax_rows")
    row_len, n_rows = shape[-1], count // shape[-1]
    if rows is not None:
        if not isinstance(rows, (list, tuple)) or len(rows) != n_rows:
            raise ValueError(f"argmax_rows must have {n_rows} rows")
        norm_rows = []
        for r in rows:
            if (not isinstance(r, (list, tuple)) or len(r) != 2
                    or any(type(i) is not int or not 0 <= i < row_len for i in r)):
                raise ValueError(f"argmax row invalid: {r!r}")
            norm_rows.append([int(r[0]), int(r[1])])
        rows = norm_rows
    ok = meta.get("ok")
    if ok is not None and type(ok) is not bool:
        raise ValueError("logits ok must be a genuine bool")
    if ok and rows is not None and any(a != b for a, b in rows):
        raise ValueError("logits ok=True but argmax rows disagree")
    err = meta.get("max_abs_err")
    if err is not None and (not _finite_number(err) or float(err) < 0):
        raise ValueError("max_abs_err must be finite non-negative")
    out = dict(meta)
    out.update({"shape": shape, "dtype": dtype, "byte_order": order,
                "nbytes": nbytes})
    if rows is not None: out["argmax_rows"] = rows
    return out

def compare_logits_binary(reference: bytes, candidate: bytes, *, shape,
                          dtype="f32", byte_order="little",
                          atol=1e-4, rtol=1e-3, require_argmax=True) -> dict:
    """Binary logits gate: exact byte-length validation, reshape by
    declared shape/dtype, finite check, per-row (last axis) argmax.
    Returns metadata suitable for ExperimentRecord.logits."""
    def fail(reason):
        return {"ok": False, "reason": reason, "shape": shape, "dtype": dtype,
                "byte_order": byte_order}
    if type(require_argmax) is not bool:
        return fail("require_argmax is not a genuine bool")
    for name, tol in (("atol", atol), ("rtol", rtol)):
        if not _finite_number(tol) or float(tol) < 0:
            return fail(f"{name} must be a finite non-negative number")
    try:
        meta = _validate_logits_metadata({"shape": shape, "dtype": dtype,
                                          "byte_order": byte_order})
    except ValueError as e:
        return fail(str(e))
    for name, blob in (("reference", reference), ("candidate", candidate)):
        if not isinstance(blob, (bytes, bytearray, memoryview)):
            return fail(f"{name} logits must be bytes, not {type(blob).__name__}")
        if len(blob) != meta["nbytes"]:
            return fail(f"{name} logits {len(blob)} bytes != declared "
                        f"{meta['nbytes']} (shape {meta['shape']} {dtype})")
    fmt_char, _ = _LOGITS_DTYPES[dtype]
    prefix = "<" if byte_order == "little" else ">"
    count = meta["nbytes"] // _LOGITS_DTYPES[dtype][1]
    ref = struct.unpack(f"{prefix}{count}{fmt_char}", bytes(reference))
    cand = struct.unpack(f"{prefix}{count}{fmt_char}", bytes(candidate))
    if any(not math.isfinite(v) for v in ref + cand):
        return fail("non-finite logit in binary payload")
    row_len = meta["shape"][-1]
    argmax_rows = []
    for r in range(count // row_len):
        rr = ref[r * row_len:(r + 1) * row_len]
        cr = cand[r * row_len:(r + 1) * row_len]
        argmax_rows.append([max(range(row_len), key=lambda i: rr[i]),
                            max(range(row_len), key=lambda i: cr[i])])
    max_err = 0.0
    for i, (a, b) in enumerate(zip(ref, cand)):
        err = abs(a - b)
        if not math.isfinite(err):
            return fail(f"index {i}: derived error not finite")
        max_err = max(max_err, err)
        if err > float(atol) + float(rtol) * abs(a):
            return {**fail(f"index {i}: {a} vs {b}"), "max_abs_err": max_err,
                    "argmax_rows": argmax_rows,
                    "reference_sha256": hashlib.sha256(bytes(reference)).hexdigest(),
                    "candidate_sha256": hashlib.sha256(bytes(candidate)).hexdigest(),
                    "reference_nbytes": len(reference),
                    "candidate_nbytes": len(candidate)}
    argmax_match = all(a == b for a, b in argmax_rows)
    ok = argmax_match or not require_argmax
    return {"ok": ok,
            "reason": "within tolerance" if ok else "per-row argmax mismatch",
            "shape": meta["shape"], "dtype": dtype, "byte_order": byte_order,
            "nbytes": meta["nbytes"], "max_abs_err": max_err,
            "argmax_match": argmax_match, "argmax_rows": argmax_rows,
            "reference_sha256": hashlib.sha256(bytes(reference)).hexdigest(),
            "candidate_sha256": hashlib.sha256(bytes(candidate)).hexdigest(),
            "reference_nbytes": len(reference),
            "candidate_nbytes": len(candidate)}

def _validate_timing_samples(samples):
    """Raw timing samples, grouped by arm, preserved exactly (order and
    values). Summaries are derived, never stored in place of raw data."""
    if not isinstance(samples, dict) or not samples:
        raise ValueError("timing_samples must be a non-empty dict of groups")
    out = {}
    for group, vals in samples.items():
        if not isinstance(group, str) or not group:
            raise ValueError("timing sample group names must be non-empty strings")
        if not isinstance(vals, (list, tuple)) or not vals:
            raise ValueError(f"timing_samples[{group!r}] must be a non-empty list")
        norm = []
        for v in vals:
            if not _finite_number(v) or float(v) <= 0:
                raise ValueError(f"timing sample not finite positive: {v!r}")
            norm.append(float(v))
        out[group] = norm
    return out

@dataclass
class ExperimentRecord:
    """Canonical record of one experiment attempt.

    Unique attempt_id; workload and treatment fingerprinted separately;
    logits carried as validated shape/dtype metadata; raw timing
    samples preserved grouped by arm. Strict validation uses the same
    admissible domain as candidate priors, the gate and the brain."""
    candidate: str
    area: str
    decision: str
    measured_gain: float | None = None
    gain_kind: str = "end_to_end_tok_s"
    effort: float | None = None
    workload: dict | None = None
    treatment: dict | None = None
    logits: dict | None = None
    timing_samples: dict | None = None
    note: str = ""
    attempt_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    ts: float = field(default_factory=time.time)

    def __post_init__(self):
        self.validate()

    def validate(self):
        if not isinstance(self.attempt_id, str) or not self.attempt_id \
                or len(self.attempt_id) > 128:
            raise ValueError("attempt_id must be a non-empty string <=128 chars")
        for f in ("candidate", "area"):
            v = getattr(self, f)
            if not isinstance(v, str) or not v:
                raise ValueError(f"{f} must be a non-empty string")
        validate_decision_gain(self.decision, self.measured_gain)
        if self.gain_kind not in GAIN_KINDS:
            raise ValueError(f"gain_kind {self.gain_kind!r} invalid")
        if self.effort is not None and not _valid_unit(self.effort):
            raise ValueError(f"effort {self.effort!r} outside [0, 1]")
        if not isinstance(self.note, str):
            raise ValueError("note must be a string")
        if not _finite_number(self.ts) or float(self.ts) < 0:
            raise ValueError("ts must be finite non-negative")
        if self.workload is not None:
            workload_fingerprint(self.workload)  # raises if invalid
        if self.treatment is not None:
            treatment_fingerprint(self.treatment)
        if self.logits is not None:
            self.logits = _validate_logits_metadata(self.logits)
        if self.timing_samples is not None:
            self.timing_samples = _validate_timing_samples(self.timing_samples)
        return self

    @property
    def workload_fingerprint(self):
        return workload_fingerprint(self.workload) if self.workload else None

    @property
    def treatment_fingerprint(self):
        return treatment_fingerprint(self.treatment) if self.treatment else None

    def to_dict(self) -> dict:
        self.validate()
        d = {"attempt_id": self.attempt_id, "ts": float(self.ts),
             "candidate": self.candidate, "area": self.area,
             "decision": self.decision,
             "measured_gain": (float(self.measured_gain)
                               if self.measured_gain is not None else None),
             "gain_kind": self.gain_kind, "note": self.note}
        if self.effort is not None: d["effort"] = float(self.effort)
        if self.workload is not None:
            d["workload"] = self.workload
            d["workload_fingerprint"] = self.workload_fingerprint
        if self.treatment is not None:
            d["treatment"] = self.treatment
            d["treatment_fingerprint"] = self.treatment_fingerprint
        if self.logits is not None: d["logits"] = self.logits
        if self.timing_samples is not None:
            d["timing_samples"] = self.timing_samples
        return d

    def canonical_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True,
                          separators=(",", ":"), allow_nan=False)

    @classmethod
    def from_dict(cls, d) -> "ExperimentRecord":
        if not isinstance(d, dict):
            raise ValueError("experiment record must be a dict")
        known = {"attempt_id", "ts", "candidate", "area", "decision",
                 "measured_gain", "gain_kind", "effort", "workload",
                 "treatment", "logits", "timing_samples", "note",
                 "workload_fingerprint", "treatment_fingerprint"}
        unknown = set(d) - known
        if unknown:
            raise ValueError(f"unknown experiment record fields: {sorted(unknown)}")
        rec = cls(candidate=d.get("candidate"), area=d.get("area"),
                  decision=d.get("decision"),
                  measured_gain=d.get("measured_gain"),
                  gain_kind=d.get("gain_kind", "end_to_end_tok_s"),
                  effort=d.get("effort"), workload=d.get("workload"),
                  treatment=d.get("treatment"), logits=d.get("logits"),
                  timing_samples=d.get("timing_samples"),
                  note=d.get("note", ""),
                  attempt_id=d.get("attempt_id") or uuid.uuid4().hex,
                  ts=d.get("ts") if d.get("ts") is not None else time.time())
        # Declared fingerprints must match recomputed ones.
        for key, actual in (("workload_fingerprint", rec.workload_fingerprint),
                            ("treatment_fingerprint", rec.treatment_fingerprint)):
            if key in d and d[key] != actual:
                raise ValueError(f"{key} mismatch: declared {d[key]!r} "
                                 f"!= recomputed {actual!r}")
        return rec

class ExperimentLedger:
    """Transactional SQLite ledger: unique attempt IDs, validated
    records only, commit before any model update, JSONL export."""
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as con:
            con.execute("""CREATE TABLE IF NOT EXISTS experiment_records (
                attempt_id TEXT PRIMARY KEY,
                canonical_json TEXT NOT NULL,
                workload_fingerprint TEXT,
                treatment_fingerprint TEXT,
                decision TEXT NOT NULL,
                area TEXT NOT NULL,
                gain_kind TEXT NOT NULL,
                measured_gain REAL,
                ts REAL NOT NULL)""")

    def _connect(self):
        con = sqlite3.connect(self.path, timeout=30.0)
        con.execute("PRAGMA journal_mode=WAL")
        con.execute("PRAGMA synchronous=FULL")
        return con

    def append(self, record) -> bool:
        """Validate + commit one record. Exact replay returns False;
        same attempt_id with different content raises. Nothing is
        committed for an invalid record."""
        rec = record if isinstance(record, ExperimentRecord) \
            else ExperimentRecord.from_dict(record)
        canon = rec.canonical_json()
        with self._connect() as con:
            row = con.execute("SELECT canonical_json FROM experiment_records "
                              "WHERE attempt_id=?", (rec.attempt_id,)).fetchone()
            if row is not None:
                if row[0] == canon:
                    return False
                raise ValueError(f"attempt_id {rec.attempt_id!r} already "
                                 "committed with a different record")
            try:
                con.execute("INSERT INTO experiment_records VALUES "
                            "(?,?,?,?,?,?,?,?,?)",
                            (rec.attempt_id, canon, rec.workload_fingerprint,
                             rec.treatment_fingerprint, rec.decision, rec.area,
                             rec.gain_kind,
                             float(rec.measured_gain)
                             if rec.measured_gain is not None else None,
                             float(rec.ts)))
                con.commit()
            except sqlite3.IntegrityError as e:
                con.rollback()
                raise ValueError(f"attempt_id {rec.attempt_id!r} conflict") from e
        return True

    def records(self) -> list[dict]:
        with self._connect() as con:
            rows = con.execute("SELECT canonical_json FROM experiment_records "
                               "ORDER BY ts, attempt_id").fetchall()
        return [json.loads(r[0]) for r in rows]

    def __len__(self):
        with self._connect() as con:
            return con.execute("SELECT COUNT(*) FROM experiment_records").fetchone()[0]

    def export_jsonl(self, path) -> int:
        recs = self.records()
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            for rec in recs:
                f.write(json.dumps(rec, sort_keys=True, separators=(",", ":"),
                                   allow_nan=False) + "\n")
        return len(recs)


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
    seen_folded = {}  # casefolded arc -> arc (case collisions corrupt
    # checkouts on case-insensitive filesystems; reject them)
    def add(arc, data, generated=False):
        if not generated and Path(arc).name.lower() in _BUNDLE_RESERVED:
            raise ValueError(f"reserved bundle entry name: {arc}")
        if arc in entries:
            raise ValueError(f"duplicate bundle entry: {arc}")
        folded = arc.casefold()
        if folded in seen_folded:
            raise ValueError(f"case-colliding bundle entries: "
                             f"{seen_folded[folded]!r} vs {arc!r}")
        seen_folded[folded] = arc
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
    test_entries = [a for a in entries
                    if Path(a).name.startswith("test_") and a.endswith(".py")]
    for a in test_entries:
        if not entries[a].strip():
            raise ValueError(f"empty test file in bundle: {a}")
    if require_tests and not test_entries:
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
    if not (root / "tests").is_dir():
        raise FileNotFoundError(
            f"tests directory missing under {root}: a round bundle "
            "must ship its tests, never silently omit them")
    if not any((root / "tests").glob("test_*.py")):
        raise FileNotFoundError(f"no test_*.py files under {root}/tests")
    names = ["replicate", "tests", "scripts", "demo", "GAS-GIANT.md",
             "README.md", "pyproject.toml"]
    return [str(root / n) for n in names if (root / n).exists()]
