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
import base64, hashlib, json, math, os, sqlite3, struct, tempfile, time, uuid, zipfile
from decimal import Decimal, InvalidOperation
from dataclasses import dataclass, field, replace
from enum import Enum
from pathlib import Path
from types import MappingProxyType


# ---------------------------------------------------------------- validation
# One shared admissible domain: candidate priors, gate, brain, ledger
# and ExperimentRecord all validate against these same bounds, so a
# value admitted by one path can never be corrupt evidence in another.
MAX_PLAUSIBLE_GAIN = 10.0    # +1000% tok/s; beyond is corrupt, not evidence
MIN_PLAUSIBLE_GAIN = -1.0    # exclusive: positive tok/s ratio gain > -1
MAX_TOK_S = 1e9
GAIN_KINDS = ("end_to_end_tok_s", "tooling_wall_time")
DECISIONS = ("keep", "revert")

# Fixed, versioned verification policy. Tolerances/thresholds are NOT
# candidate-controlled: a draft stating different values is rejected,
# and the policy fingerprint is part of every evidence fingerprint.
# Immutable (MappingProxyType): mutating the policy in-process to
# loosen tolerances is impossible; assignment raises TypeError.
VERIFICATION_POLICY = MappingProxyType({
    "version": "gas-giant-verification/6",
    "atol": 1e-4, "rtol": 1e-3, "require_argmax": True,
    "min_gain": 0.01, "noise_margin": 0.0,
    "min_samples_per_arm": 3,
    "require_bench_rows": True, "require_model_sha256": True,
    "require_measurement_ids": True,
    "require_treatment_build_identity": True,
    "require_original_bench_artifacts": True,
})
def verification_policy_fingerprint() -> str:
    canon = json.dumps(_canonical(VERIFICATION_POLICY), sort_keys=True,
                       separators=(",", ":"))
    return hashlib.sha256(canon.encode()).hexdigest()

def _is_number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)

def _finite_number(v):
    if not _is_number(v):
        return False
    try:
        return math.isfinite(float(v))
    except (OverflowError, ValueError):
        return False  # huge ints are not finite floats; never crash

def _within_tolerance(a, b, atol, rtol):
    """|a-b| <= atol + rtol*|a| computed in Decimal: float bound
    overflow to inf can never silently admit a huge error, and huge
    finite tolerances stay exact rather than becoming inf."""
    try:
        err = abs(Decimal(a) - Decimal(b))
        bound = Decimal(atol) + Decimal(rtol) * abs(Decimal(a))
        return err <= bound, err
    except (InvalidOperation, ValueError, OverflowError):
        return False, None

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
def _canonical(v, _depth=0, _seen=None, _budget=None):
    """Type-tagged canonical form: 1, 1.0 and True are distinct, dict
    key order is irrelevant, huge ints / NaN / inf are rejected.
    Recursive/cyclic and absurdly deep descriptors fail closed with
    ValueError, never RecursionError."""
    if _seen is None: _seen = set()
    if _budget is None: _budget = [10000]
    _budget[0] -= 1
    if _budget[0] < 0:
        raise ValueError("descriptor too large")
    if _depth > 32:
        raise ValueError("descriptor nested too deeply")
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
    if isinstance(v, (list, tuple, dict, MappingProxyType)):
        oid = id(v)
        if oid in _seen:
            raise ValueError("recursive descriptor")
        _seen.add(oid)
        try:
            if isinstance(v, (list, tuple)):
                return ["list", [_canonical(x, _depth + 1, _seen, _budget)
                                 for x in v]]
            items = []
            for k, val in v.items():
                if not isinstance(k, str) or not k:
                    raise ValueError("descriptor keys must be non-empty strings")
                items.append([k, _canonical(val, _depth + 1, _seen, _budget)])
            return ["dict", sorted(items)]
        finally:
            _seen.discard(oid)
    raise ValueError(f"unsupported descriptor value type {type(v).__name__}")

def _freeze(v, _depth=0, _seen=None):
    """Deep-freeze evidence/descriptors so fingerprints cannot move
    after verification. Cycles/depth fail closed."""
    if _seen is None: _seen = set()
    if _depth > 32:
        raise ValueError("descriptor nested too deeply")
    if isinstance(v, (dict, MappingProxyType)):
        oid = id(v)
        if oid in _seen: raise ValueError("recursive descriptor")
        _seen.add(oid)
        try:
            return MappingProxyType({k: _freeze(val, _depth + 1, _seen)
                                     for k, val in v.items()})
        finally: _seen.discard(oid)
    if isinstance(v, (list, tuple)):
        oid = id(v)
        if oid in _seen: raise ValueError("recursive descriptor")
        _seen.add(oid)
        try:
            return tuple(_freeze(x, _depth + 1, _seen) for x in v)
        finally: _seen.discard(oid)
    return v

def _thaw(v):
    if isinstance(v, (dict, MappingProxyType)):
        return {k: _thaw(val) for k, val in v.items()}
    if isinstance(v, tuple):
        return [_thaw(x) for x in v]
    return v

def _same_path(a, b) -> bool:
    pa, pb = Path(a), Path(b)
    try:
        if pa.exists() and pb.exists() and os.path.samefile(pa, pb):
            return True
    except OSError:
        pass
    return pa.resolve() == pb.resolve()

def _reject_overwrite(dest, sources, what="export"):
    """An export/bundle must never overwrite its own input/database."""
    for src in sources:
        if src is not None and _same_path(dest, src):
            raise ValueError(f"{what} would overwrite its input: {dest}")

def _atomic_write(path, data: bytes):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".",
                               suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data); f.flush(); os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        try: os.unlink(tmp)
        except OSError: pass
        raise

def _descriptor_fingerprint(d, what):
    if not isinstance(d, (dict, MappingProxyType)) or not d:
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
    """Tiny online bandit over candidate areas. Prior from catalogue,
    posterior only from *verified, committed* experiments.

    Pipeline (explicit states, no asserted outcomes):
        ExperimentDraft --ExperimentVerifier--> VerifiedExperiment
        --ExperimentLedger (SQLite)--> committed --learn--> brain
    A draft carries evidence only (raw logits + timing samples); it has
    no decision/gain fields, so a contradictory keep cannot be stated.
    The verifier derives decision and gain from the evidence. Legacy
    JSONL ledgers are read for committed verified records only;
    unverified legacy lines never teach the brain. Retry of the same
    attempt is idempotent even if the retry timestamp differs."""
    MAX_GAIN = MAX_PLAUSIBLE_GAIN
    def __init__(self, ledger_path=None):
        given = Path(ledger_path) if ledger_path else \
            Path.home() / ".cache" / "replicate" / "gas-giant-ledger.db"
        self.ledger_path = given
        # Learning is SQLite-only. A legacy .jsonl path is a label: the
        # authoritative ledger is its .db sidecar, and the JSONL file
        # itself is never read (flipping "state" in serialized JSONL
        # teaches nothing).
        self._sqlite_path = given if given.suffix in (".db", ".sqlite", ".sqlite3") \
            else Path(str(given) + ".db")
        self._sqlite = True
        self.area_gain = {}
        self.area_fail = {}
        self.area_correctness_fail = {}
        self.area_attempts = {}
        self._attempts = {}  # attempt_id -> identity_json (ts/state-free)
        self._evidence_seen = set()       # evidence fingerprints learned
        self._measurement_seen = {}       # measurement_id -> evidence fp
        self._replay()

    def _ledger(self):
        return ExperimentLedger(self._sqlite_path)

    # -- replay: only records read back from SQLite (raw logits
    # recomputed from the artifact store) teach
    def _replay(self):
        if not self._sqlite_path.exists(): return
        for rec in self._ledger().records():
            self._learn_committed(rec, replay=True)

    def _learn_committed(self, rec, replay=False):
        if not isinstance(rec, VerifiedExperiment):
            raise ValueError("brain learns only from VerifiedExperiment")
        if rec.state is not ExperimentState.COMMITTED:
            raise ValueError("brain learns only from committed experiments; "
                             f"got state {rec.state.value!r}")
        rec.validate()  # re-derive decision/gain from evidence
        identity = rec.identity_json()
        prior = self._attempts.get(rec.attempt_id)
        if prior is not None:
            if prior == identity:
                return False  # retry (any ts) counts once
            raise ValueError(f"attempt_id {rec.attempt_id!r} already "
                             "committed with different evidence")
        # global measurement identity: identical evidence under a new
        # attempt ID learns once; a measurement ID reused for
        # different evidence is corrupt and rejected
        mids = [m for arm in ("baseline", "candidate")
                for m in _measurement_ids_of(
                    _thaw(rec.bench_rows).get(arm)
                    if isinstance(rec.bench_rows, (dict, MappingProxyType))
                    else {})]
        if rec.evidence_fingerprint in self._evidence_seen:
            return False
        for m in mids:
            seen_fp = self._measurement_seen.get(m)
            if seen_fp is not None and seen_fp != rec.evidence_fingerprint:
                raise ValueError(f"measurement_id {m!r} already used for "
                                 "different evidence (global reuse)")
        if mids and all(m in self._measurement_seen for m in mids):
            return False  # same measurements, already learned
        key = (rec.area, rec.gain_kind)
        # compute before mutating, so a bad record changes nothing
        gain_entry = None
        if rec.measured_gain is not None:
            s_, n = self.area_gain.get(key, [0.0, 0])
            total = s_ + float(rec.measured_gain)
            if not math.isfinite(total):
                raise ValueError("derived gain sum is not finite")
            gain_entry = [total, n + 1]
        self._attempts[rec.attempt_id] = identity
        self._evidence_seen.add(rec.evidence_fingerprint)
        for m in mids:
            self._measurement_seen[m] = rec.evidence_fingerprint
        self.area_attempts[key] = self.area_attempts.get(key, 0) + 1
        if gain_entry is not None:
            self.area_gain[key] = gain_entry
        if rec.decision == "revert":
            self.area_fail[key] = self.area_fail.get(key, 0) + 1
        if not rec.correctness_ok:
            self.area_correctness_fail[key] = \
                self.area_correctness_fail.get(key, 0) + 1
        return True

    def learn(self, attempt_id) -> bool:
        """Learn ONLY by committed attempt ID, read back from the
        SQLite ledger (raw logits recomputed from artifacts). Passing
        a record object/dict — e.g. a serialized verified record with
        its state flipped to "committed" — is rejected: if it is not
        in the ledger, it does not teach."""
        if not isinstance(attempt_id, str) or not attempt_id:
            raise ValueError("brain learns only by committed attempt ID "
                             "read back from the SQLite ledger; record "
                             "objects and serialized state are not accepted")
        rec = self._ledger().get(attempt_id)
        if rec is None:
            raise ValueError(f"attempt_id {attempt_id!r} is not committed "
                             "in the SQLite ledger")
        return self._learn_committed(rec)

    def submit(self, draft) -> "VerifiedExperiment":
        """Draft -> verify -> commit to SQLite -> read back by attempt
        ID (recomputing raw logits) -> learn from the read-back record.
        Retry of the same attempt/evidence is idempotent."""
        if not isinstance(draft, ExperimentDraft):
            raise ValueError("submit requires an ExperimentDraft carrying "
                             "evidence; asserted decision/gain is not accepted")
        verified = ExperimentVerifier().verify(draft)
        committed = self._ledger().append(verified)
        read_back = self._ledger().get(committed.attempt_id)
        if read_back is None or read_back.identity_json() != committed.identity_json():
            raise ValueError("committed record failed read-back verification")
        self._learn_committed(read_back)
        return read_back

    def record(self, item, **kw):
        """Pipeline entry point: an ExperimentDraft (verify, commit,
        read back, learn), a committed attempt ID (read back, learn),
        or a VerifiedExperiment whose attempt ID + identity must match
        the ledger row (the ledger copy is what learns)."""
        if kw:
            raise ValueError("asserted outcomes are not accepted "
                             f"({sorted(kw)}); submit an ExperimentDraft "
                             "carrying logits + timing-sample evidence")
        if isinstance(item, ExperimentDraft):
            return self.submit(item)
        if isinstance(item, str):
            self.learn(item)
            return self._ledger().get(item)
        if isinstance(item, VerifiedExperiment):
            read_back = self._ledger().get(item.attempt_id)
            if read_back is None:
                raise ValueError(f"attempt_id {item.attempt_id!r} is not "
                                 "committed in the SQLite ledger; "
                                 "serialized state does not teach")
            if read_back.identity_json() != item.identity_json():
                raise ValueError("record identity does not match the "
                                 "committed ledger row")
            self._learn_committed(read_back)
            return read_back
        raise ValueError("record requires an ExperimentDraft or a committed "
                         "attempt ID")

    def export_jsonl(self, path) -> int:
        """Export committed records (with raw-logits artifacts embedded
        base64) from SQLite. Never overwrites the ledger/label."""
        dest = Path(path)
        sources = [self.ledger_path, self._sqlite_path,
                   Path(str(self._sqlite_path) + "-wal"),
                   Path(str(self._sqlite_path) + "-shm"),
                   Path(str(self._sqlite_path) + "-journal")]
        _reject_overwrite(dest, sources, "export_jsonl")
        return self._ledger().export_jsonl(dest)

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
        return (posterior * (1 - float(c.risk)) / denom
                - 0.05 * self.fail_rate(c.area, c.gain_kind) / denom)
    def rank(self, candidates=CATALOGUE):
        return sorted(((self.score(c), c) for c in candidates),
                      key=lambda t: t[0], reverse=True)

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
    if gain > 0 and gain >= required:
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
        within, err_dec = _within_tolerance(a, b, float(atol), float(rtol))
        if err_dec is None or err_dec > Decimal("1.7976931348623157e308"):
            return fail(f"index {i}: derived error is not finite (overflow)",
                        argmax_match=argmax_match, argmax_rows=argmax_rows)
        err = float(err_dec)
        if not math.isfinite(err):
            return fail(f"index {i}: derived error is not finite (overflow)",
                        argmax_match=argmax_match, argmax_rows=argmax_rows)
        max_err = max(max_err, err)
        if not within:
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
# Workload = what was run. Treatment = what was changed/built: build
# commit/number/type, backend(s), cpu/gpu info are TREATMENT identity,
# so baseline vs candidate builds differ there while sharing one
# workload fingerprint (ExperimentPlan separation, round 6).
_BENCH_INT_FIELDS = ("n_prompt", "n_gen", "n_batch", "n_ubatch",
                     "n_threads", "n_threads_batch", "n_ctx", "n_gpu_layers",
                     "n_depth", "seed", "reps", "n_reps", "n_parallel",
                     "poll", "model_size", "model_n_params", "n_cpu_moe",
                     "main_gpu", "fit_target", "fit_min_ctx")
_BENCH_STR_FIELDS = ("model_filename", "model_type", "model_sha256",
                     "model_sha", "type_k", "type_v",
                     "cpu_mask", "numa", "rpc", "split_mode", "load_mode",
                     "lazy_mode")
_BENCH_BOOL_FIELDS = ("use_mmap", "mmap", "use_mlock", "cpu_strict",
                      "no_kv_offload", "split_mode_none", "embeddings",
                      "no_op_offload", "no_host", "repack")
_BENCH_TREATMENT_INT = ("build_number",)
_BENCH_TREATMENT_STR = ("build_commit", "build_type", "backend",
                        "cpu_info", "gpu_info", "executable_sha256")
# alias -> canonical; contradictory aliases poison the row
_BENCH_ALIASES = {"tok_s": "avg_ts", "samples": "samples_ts",
                  "threads": "n_threads", "model": "model_filename",
                  "sha256": "model_sha256", "ctx": "n_ctx",
                  "batch": "n_batch", "ubatch": "n_ubatch"}
# int fields that must be positive when present (zero = no work / invalid)
_BENCH_POSITIVE = {"n_batch", "n_ubatch", "n_threads", "n_threads_batch",
                   "n_ctx", "reps", "n_reps", "n_parallel"}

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

def _json_value_ok(v, depth=0):
    """Any field, known or unknown: non-finite floats (incl. 1e999),
    absurd ints and absurd nesting poison the row."""
    if depth > 16: return False
    if v is _NONFINITE: return False
    if isinstance(v, float): return math.isfinite(v)
    if isinstance(v, int) and not isinstance(v, bool):
        return abs(v) <= 2**63
    if isinstance(v, dict):
        return all(isinstance(k, str) and _json_value_ok(x, depth + 1)
                   for k, x in v.items())
    if isinstance(v, list):
        return all(_json_value_ok(x, depth + 1) for x in v)
    return v is None or isinstance(v, (str, bool))

def _mean(vals): return sum(vals) / len(vals)
def _pstdev(vals):
    m = _mean(vals)
    return math.sqrt(sum((v - m) ** 2 for v in vals) / len(vals))
def _sstdev(vals):
    if len(vals) < 2: return 0.0
    m = _mean(vals)
    return math.sqrt(sum((v - m) ** 2 for v in vals) / (len(vals) - 1))

def parse_llama_bench(text) -> list[dict]:
    """Parse llama-bench JSON output.

    Strict and crash-free. Repeated measurements of the same workload
    are GROUPED (samples concatenated, reps summed, tok/s re-derived),
    never silently deduplicated or first-wins. Contradictions reject
    the row: avg_ts vs mean(samples_ts), stddev_ts vs samples,
    reps vs len(samples_ts), reps vs n_reps, model_sha vs
    model_sha256, use_mmap vs mmap. Non-finite values anywhere —
    including unknown fields — poison their row. Duplicate JSON keys
    reject the input; NaN/Infinity literals poison only their row.
    The workload fingerprint covers model identity incl. SHA, seed,
    n_depth, mmap, batch/ubatch, threads and KV types (reps/samples
    are measurements, not workload). Full original records preserved."""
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
    # duplicate measurement IDs: same measurement counted twice is
    # corrupt evidence; every row carrying a duplicated ID is dropped
    _mid_keys = ("measurement_id", "measurement_uuid", "run_id")
    _mid_seen, _mid_dup = {}, set()
    for r in rows:
        if isinstance(r, dict):
            for k in _mid_keys:
                v = r.get(k)
                if isinstance(v, (str, int)) and not isinstance(v, bool):
                    key = (k, str(v))
                    if key in _mid_seen: _mid_dup.add(key)
                    _mid_seen[key] = True
    groups, order = {}, []
    for r in rows:
        if isinstance(r, dict) and any(
                (k, str(r.get(k))) in _mid_dup for k in _mid_keys
                if isinstance(r.get(k), (str, int))
                and not isinstance(r.get(k), bool)):
            continue
        if not isinstance(r, dict) or not _json_value_ok(r):
            continue
        tok_s = r.get("avg_ts")
        if not _finite_number(tok_s) or float(tok_s) <= 0 or float(tok_s) > MAX_TOK_S:
            continue
        if r.get("n_prompt") is None and r.get("n_gen") is None:
            continue
        # contradictory aliases
        if (r.get("model_sha") is not None and r.get("model_sha256") is not None
                and str(r["model_sha"]).lower() != str(r["model_sha256"]).lower()):
            continue
        if (r.get("reps") is not None and r.get("n_reps") is not None
                and r["reps"] != r["n_reps"]):
            continue
        if (r.get("use_mmap") is not None and r.get("mmap") is not None
                and r["use_mmap"] is not r["mmap"]):
            continue
        # generic aliases: same value ok, contradiction poisons row
        _alias_bad = False
        for _alias, _canon in _BENCH_ALIASES.items():
            if r.get(_alias) is not None:
                if r.get(_canon) is not None and r[_alias] != r[_canon]:
                    _alias_bad = True; break
                r = {**r, _canon: r[_alias]}
        if _alias_bad:
            continue
        tok_s = r.get("avg_ts")
        workload, valid = {}, True
        for f in _BENCH_INT_FIELDS:
            if f in ("reps", "n_reps"):
                continue  # measurement count, not workload identity
            v = r.get(f)
            if v is None: continue
            if type(v) is not int or v > 2**63 or v < -2**63:
                valid = False; break
            if f == "seed":
                pass
            elif f in _BENCH_POSITIVE:
                if v <= 0: valid = False; break
            elif v < 0:
                valid = False; break
            workload[f] = v
        if not valid: continue
        if (workload.get("n_prompt", 0) + workload.get("n_gen", 0)) <= 0:
            continue
        for f in _BENCH_STR_FIELDS:
            v = r.get(f)
            if v is None: continue
            if f == "cpu_mask" and type(v) is int and v >= 0:
                workload[f] = str(v); continue
            if f == "cpu_mask" and isinstance(v, str):
                try:
                    workload[f] = str(int(v, 0)); continue
                except ValueError:
                    valid = False; break
            if not isinstance(v, str) or not v:
                valid = False; break
            if f in ("model_sha256", "model_sha") and (
                    len(v) != 64 or any(c not in "0123456789abcdefABCDEF"
                                        for c in v)):
                valid = False; break
            workload[f] = v.lower() if f.startswith("model_sha") else v
        if not valid: continue
        # canonical hash alias: sha and sha256 are one identity
        if "model_sha" in workload:
            workload["model_sha256"] = workload.pop("model_sha")
        for f in _BENCH_BOOL_FIELDS:
            v = r.get(f)
            if v is None: continue
            if type(v) is not bool:
                valid = False; break
            workload[f] = v
        if not valid: continue
        if "mmap" in workload:
            workload["use_mmap"] = workload.pop("mmap")
        if r.get("flash_attn") is not None:
            v = r["flash_attn"]
            if type(v) is bool:
                workload["flash_attn"] = v
            elif type(v) is int and 0 <= v <= 2:
                workload["flash_attn"] = v
            else:
                continue
        treatment = {}
        for f in _BENCH_TREATMENT_INT:
            v = r.get(f)
            if v is not None:
                if type(v) is not int or v < 0: valid = False; break
                treatment[f] = v
        if not valid: continue
        for f in _BENCH_TREATMENT_STR:
            v = r.get(f)
            if v is not None:
                if not isinstance(v, str) or not v: valid = False; break
                if f == "executable_sha256" and (len(v) != 64 or any(
                        c not in "0123456789abcdefABCDEF" for c in v)):
                    valid = False; break
                treatment[f] = v.lower() if f == "executable_sha256" else v
        if not valid: continue
        if r.get("backends") is not None:
            v = r["backends"]
            if (not isinstance(v, list) or not v
                    or any(not isinstance(x, str) or not x for x in v)):
                continue
            treatment["backends"] = list(v)
        reps = r.get("reps", r.get("n_reps"))
        if reps is not None and (type(reps) is not int or reps <= 0
                                 or reps > 100000):
            continue
        stddev = r.get("stddev_ts")
        if stddev is not None and (not _finite_number(stddev)
                                   or float(stddev) < 0
                                   or float(stddev) > MAX_TOK_S):
            continue
        samples = r.get("samples_ts")
        if samples is not None:
            if (not isinstance(samples, list) or not samples
                    or len(samples) > 100000
                    or any(not _finite_number(v) or float(v) <= 0
                           or float(v) > MAX_TOK_S for v in samples)):
                continue
            samples = [float(v) for v in samples]
            if reps is not None and reps != len(samples):
                continue  # contradictory reps vs samples
            mean = _mean(samples)
            if abs(float(tok_s) - mean) > max(0.01, 0.001 * mean):
                continue  # contradictory avg vs samples
            if stddev is not None:
                tol = max(0.01, 0.01 * max(_pstdev(samples), _sstdev(samples)))
                if min(abs(float(stddev) - _pstdev(samples)),
                       abs(float(stddev) - _sstdev(samples))) > tol:
                    continue  # contradictory stddev vs samples
            reps = len(samples)
        # samples_ns / avg_ns / stddev_ns: malformed or contradictory
        # nanosecond evidence poisons the row (ts = 1e9*tokens/ns)
        sns = r.get("samples_ns")
        ntok = workload.get("n_prompt", 0) + workload.get("n_gen", 0)
        if sns is not None:
            if (not isinstance(sns, list) or not sns or len(sns) > 100000
                    or any(type(v) is not int or v <= 0 for v in sns)):
                continue
            if reps is not None and reps != len(sns):
                continue
            derived_ts = [1e9 * ntok / v for v in sns]
            if samples is not None:
                if len(samples) != len(derived_ts) or any(
                        abs(a - b) > max(0.01, 0.001 * b)
                        for a, b in zip(samples, derived_ts)):
                    continue
            else:
                samples = derived_ts; reps = len(sns)
                if abs(float(tok_s) - _mean(samples)) > max(
                        0.01, 0.001 * _mean(samples)):
                    continue
        for _nf, _vals in (("avg_ns", sns), ("stddev_ns", sns)):
            v = r.get(_nf)
            if v is not None:
                if type(v) is not int or v < 0 or (_nf == "avg_ns" and v == 0):
                    valid = False; break
                if _vals:
                    expect = _mean(_vals) if _nf == "avg_ns" else _pstdev(_vals)
                    if abs(v - expect) > max(1.0, 0.01 * max(expect, 1.0)):
                        # population vs sample stdev both accepted upstream
                        if _nf != "stddev_ns" or abs(
                                v - _sstdev(_vals)) > max(1.0, 0.01 * max(_sstdev(_vals), 1.0)):
                            valid = False; break
        if not valid: continue
        try:
            fp = _workload_fingerprint(workload) if workload else None
        except (ValueError, TypeError):
            continue
        if fp is None: continue
        try:
            tfp = treatment_fingerprint(treatment) if treatment else None
        except (ValueError, TypeError):
            continue
        mids = [str(r[k]) for k in _mid_keys
                if isinstance(r.get(k), (str, int))
                and not isinstance(r.get(k), bool)]
        entry = {"workload": workload, "treatment": treatment,
                 "treatment_fingerprint": tfp, "measurement_ids": mids,
                 "avg": float(tok_s),
                 "stddev": float(stddev) if stddev is not None else None,
                 "samples": samples, "reps": reps if reps is not None else 1,
                 "record": dict(r)}
        gkey = (fp, tfp)
        if gkey not in groups:
            groups[gkey] = []
            order.append(gkey)
        groups[gkey].append(entry)
    out = []
    for fp, tfp in order:
        entries = groups[(fp, tfp)]
        workload = entries[0]["workload"]
        treatment = entries[0]["treatment"]
        all_samples = [v for e in entries if e["samples"] for v in e["samples"]]
        have_all_samples = all(e["samples"] for e in entries)
        total_reps = sum(e["reps"] for e in entries)
        if total_reps > 100000 or len(entries) > 10000:
            continue  # aggregation beyond plausible bounds: not evidence
        if have_all_samples and all_samples:
            tok_s = _mean(all_samples)
            stddev = _pstdev(all_samples)
            samples = all_samples
        else:
            tok_s = sum(e["avg"] * e["reps"] for e in entries) / total_reps
            # partial samples are NOT the sample set: present honestly
            samples = None
            if len(entries) == 1:
                stddev = entries[0]["stddev"]
            elif all(e["stddev"] is not None for e in entries):
                var = sum(e["reps"] * (e["stddev"] ** 2
                                       + (e["avg"] - tok_s) ** 2)
                          for e in entries) / total_reps
                if not math.isfinite(var):
                    continue
                stddev = math.sqrt(var)
            else:
                stddev = None
        if (not math.isfinite(tok_s) or tok_s <= 0 or tok_s > MAX_TOK_S
                or (stddev is not None and (not math.isfinite(stddev)
                                            or stddev < 0
                                            or stddev > MAX_TOK_S))
                or (samples is not None and len(samples) != total_reps)):
            continue
        out.append({"model": workload.get("model_filename"),
                    "samples_complete": bool(have_all_samples),
                    "partial_samples_ts": (all_samples
                                           if not have_all_samples and all_samples
                                           else None),
                    "cpu_mask": workload.get("cpu_mask"),
                    "cpu_strict": workload.get("cpu_strict"),
                    "poll": workload.get("poll"),
                    "build_commit": treatment.get("build_commit"),
                    "treatment": treatment,
                    "treatment_fingerprint": tfp,
                    "measurement_ids": [m for e in entries
                                        for m in e["measurement_ids"]],
                    "declared_rows": len(entries),
                    "n_parallel": workload.get("n_parallel"),
                    "model_sha256": workload.get("model_sha256"),
                    "seed": workload.get("seed"),
                    "n_depth": workload.get("n_depth"),
                    "use_mmap": workload.get("use_mmap"),
                    "flash_attn": workload.get("flash_attn"),
                    "reps": total_reps,
                    "measurement_count": len(entries),
                    "n_prompt": workload.get("n_prompt"),
                    "n_gen": workload.get("n_gen"),
                    "n_batch": workload.get("n_batch"),
                    "n_ubatch": workload.get("n_ubatch"),
                    "n_threads": workload.get("n_threads"),
                    "type_k": workload.get("type_k"),
                    "type_v": workload.get("type_v"),
                    "workload": workload,
                    "workload_fingerprint": fp,
                    "tok_s": tok_s,
                    "stddev": stddev,
                    "samples_ts": samples,
                    "timing_samples": ({"candidate": samples}
                                       if samples is not None else None),
                    "record": entries[0]["record"],
                    "records": [e["record"] for e in entries]})
    return out

_LOGITS_DTYPES = {"f16": ("e", 2), "f32": ("f", 4), "f64": ("d", 8)}

# ---------------------------------------------------------------- experiment pipeline
# Explicit states: DRAFT (evidence only, no outcome) -> VERIFIED
# (independent verifier derived decision/gain from evidence) ->
# COMMITTED (in SQLite ledger) -> brain learns. No other path teaches.
class ExperimentState(str, Enum):
    DRAFT = "draft"
    VERIFIED = "verified"
    COMMITTED = "committed"

_VOCAB_KEYS = ("n_vocab", "vocab_size", "vocab", "n_vocab_size")
_VERIFIER_TOKEN = object()

def _validate_logits_metadata(meta, require_evidence=False):
    """Strict logits metadata. With require_evidence, a keep-grade
    record must carry ok, per-row argmax, hashes and exact sizes."""
    if not isinstance(meta, (dict, MappingProxyType)) or not meta:
        raise ValueError("logits metadata must be a non-empty dict")
    known = {"ok", "reason", "shape", "dtype", "byte_order", "nbytes",
             "max_abs_err", "argmax_match", "argmax_rows",
             "reference_sha256", "candidate_sha256",
             "reference_nbytes", "candidate_nbytes"}
    unknown = set(meta) - known
    if unknown:
        raise ValueError(f"unknown logits metadata fields: {sorted(unknown)}")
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
    if "nbytes" in meta and meta["nbytes"] != nbytes:
        raise ValueError(f"nbytes {meta['nbytes']!r} != shape*dtype bytes {nbytes}")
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
    argmax_match = meta.get("argmax_match")
    if argmax_match is not None:
        if type(argmax_match) is not bool:
            raise ValueError("argmax_match must be a genuine bool")
        if rows is not None and argmax_match != all(a == b for a, b in rows):
            raise ValueError("argmax_match contradicts argmax_rows")
    err = meta.get("max_abs_err")
    if err is not None and (not _finite_number(err) or float(err) < 0):
        raise ValueError("max_abs_err must be finite non-negative")
    if "reason" in meta and not isinstance(meta["reason"], str):
        raise ValueError("logits reason must be a string")
    if require_evidence:
        missing = [k for k in ("ok", "argmax_rows", "argmax_match",
                               "reference_sha256", "candidate_sha256",
                               "reference_nbytes", "candidate_nbytes")
                   if meta.get(k) is None]
        if "max_abs_err" not in meta:
            missing.append("max_abs_err")
        if missing:
            raise ValueError(f"logits evidence incomplete: missing {missing}")
    out = _thaw(meta)
    out.update({"shape": shape, "dtype": dtype, "byte_order": order,
                "nbytes": nbytes})
    if rows is not None: out["argmax_rows"] = rows
    return out


def _blob_bytes(blob, *, shape=None, dtype=None, byte_order=None):
    """Bytes from bytes/bytearray/memoryview, rejecting contradictions:
    a memoryview whose format/itemsize/shape/stride/readonly-ness
    disagrees with the declared dtype/shape is not raw logits bytes.
    Returns bytes or raises ValueError."""
    if isinstance(blob, (bytes, bytearray)):
        return bytes(blob)
    if isinstance(blob, memoryview):
        mv = blob
        fmt = mv.format or "B"
        if fmt not in ("B", "b"):
            raise ValueError(f"memoryview format {fmt!r} contradicts raw "
                             f"byte logits (dtype {dtype!r}); pass bytes")
        if mv.itemsize != 1:
            raise ValueError("memoryview itemsize contradicts byte logits")
        if not mv.c_contiguous:
            raise ValueError("non-contiguous memoryview is not raw logits")
        if mv.ndim not in (0, 1):
            raise ValueError(f"memoryview ndim {mv.ndim} contradicts "
                             f"declared shape {shape!r}")
        if mv.shape is not None and len(mv.shape) == 1 and shape is not None:
            count = math.prod(shape)
            elem = _LOGITS_DTYPES[dtype][1] if dtype in _LOGITS_DTYPES else 1
            if mv.shape[0] not in (count, count * elem):
                raise ValueError(f"memoryview shape {mv.shape} contradicts "
                                 f"declared shape {shape}")
        return mv.tobytes()
    raise ValueError(f"logits must be bytes, not {type(blob).__name__}")

def compare_logits_binary(reference: bytes, candidate: bytes, *, shape,
                          dtype="f32", byte_order="little",
                          atol=1e-4, rtol=1e-3, require_argmax=True) -> dict:
    """Binary logits gate: exact byte-length validation, reshape by
    declared shape/dtype, finite check, per-row (last axis) argmax.
    Returns complete evidence metadata for the verifier."""
    def fail(reason, **kw):
        return {"ok": False, "reason": reason, "shape": list(shape)
                if isinstance(shape, (list, tuple)) else shape,
                "dtype": dtype, "byte_order": byte_order, **kw}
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
    blobs = {}
    for name, blob in (("reference", reference), ("candidate", candidate)):
        try:
            blobs[name] = _blob_bytes(blob, shape=meta["shape"], dtype=dtype,
                                      byte_order=byte_order)
        except ValueError as e:
            return fail(f"{name} logits: {e}")
        if len(blobs[name]) != meta["nbytes"]:
            return fail(f"{name} logits {len(blobs[name])} bytes != declared "
                        f"{meta['nbytes']} (shape {meta['shape']} {dtype})")
    reference, candidate = blobs["reference"], blobs["candidate"]
    fmt_char, _ = _LOGITS_DTYPES[dtype]
    prefix = "<" if byte_order == "little" else ">"
    count = meta["nbytes"] // _LOGITS_DTYPES[dtype][1]
    ref = struct.unpack(f"{prefix}{count}{fmt_char}", bytes(reference))
    cand = struct.unpack(f"{prefix}{count}{fmt_char}", bytes(candidate))
    hashes = {"reference_sha256": hashlib.sha256(bytes(reference)).hexdigest(),
              "candidate_sha256": hashlib.sha256(bytes(candidate)).hexdigest(),
              "reference_nbytes": len(reference),
              "candidate_nbytes": len(candidate), "nbytes": meta["nbytes"]}
    row_len = meta["shape"][-1]
    argmax_rows = []
    for r in range(count // row_len):
        rr = ref[r * row_len:(r + 1) * row_len]
        cr = cand[r * row_len:(r + 1) * row_len]
        # NaN-safe first-max: comparisons with NaN are False, index 0 wins
        argmax_rows.append([max(range(row_len), key=lambda i: rr[i]),
                            max(range(row_len), key=lambda i: cr[i])])
    argmax_match = all(a == b for a, b in argmax_rows)
    if any(not math.isfinite(v) for v in ref + cand):
        return {**fail("non-finite logit in binary payload"),
                "max_abs_err": None, "argmax_match": argmax_match,
                "argmax_rows": argmax_rows, **hashes}
    max_err = 0.0
    for i, (a, b) in enumerate(zip(ref, cand)):
        within, err_dec = _within_tolerance(a, b, float(atol), float(rtol))
        if err_dec is None:
            return {**fail(f"index {i}: derived error not finite"),
                    "max_abs_err": None, "argmax_match": argmax_match,
                    "argmax_rows": argmax_rows, **hashes}
        err = float(err_dec) if err_dec <= Decimal("1.7976931348623157e308") else math.inf
        if not math.isfinite(err):
            return {**fail(f"index {i}: derived error not finite (overflow)"),
                    "max_abs_err": None, "argmax_match": argmax_match,
                    "argmax_rows": argmax_rows, **hashes}
        max_err = max(max_err, err)
        if not within:
            return {**fail(f"index {i}: {a} vs {b}"), "max_abs_err": max_err,
                    "argmax_match": argmax_match,
                    "argmax_rows": argmax_rows, **hashes}
    ok = argmax_match or not require_argmax
    return {"ok": ok,
            "reason": "within tolerance" if ok else "per-row argmax mismatch",
            "shape": meta["shape"], "dtype": dtype, "byte_order": byte_order,
            "max_abs_err": max_err, "argmax_match": argmax_match,
            "argmax_rows": argmax_rows, **hashes}

def _validate_timing_samples(samples, require_arms=False):
    """Raw timing samples grouped by arm, preserved exactly."""
    if not isinstance(samples, (dict, MappingProxyType)) or not samples:
        raise ValueError("timing_samples must be a non-empty dict of groups")
    if require_arms and set(samples) != {"baseline", "candidate"}:
        raise ValueError("timing_samples must have exactly baseline and "
                         f"candidate arms, got {sorted(samples)}")
    out = {}
    for group, vals in samples.items():
        if not isinstance(group, str) or not group:
            raise ValueError("timing sample group names must be non-empty strings")
        if not isinstance(vals, (list, tuple)) or not vals:
            raise ValueError(f"timing_samples[{group!r}] must be a non-empty list")
        norm = []
        for v in vals:
            if not _finite_number(v) or float(v) <= 0 or float(v) > MAX_TOK_S:
                raise ValueError(f"timing sample not finite positive plausible: {v!r}")
            norm.append(float(v))
        out[group] = norm
    return out

def _workload_vocab(workload):
    vals = [workload[k] for k in _VOCAB_KEYS if k in workload]
    if not vals:
        return None
    if any(type(v) is not int or v <= 0 for v in vals):
        raise ValueError("workload vocab must be a positive int")
    if len(set(vals)) != 1:
        raise ValueError("workload vocab aliases contradict each other")
    return vals[0]


# ---------------------------------------------------------------- experiment plan
TREATMENT_FIELDS = frozenset({
    "build_commit", "build_number", "build_type", "backend", "backends",
    "cpu_info", "gpu_info", "executable_sha256", "flags", "kernel",
    "baseline_build_commit", "candidate_build_commit",
    "baseline_executable_sha256", "candidate_executable_sha256"})
DEFAULT_PERMITTED_TREATMENT_FIELDS = tuple(sorted(TREATMENT_FIELDS))

@dataclass(frozen=True)
class ExperimentPlan:
    """Workload vs permitted-treatment separation, declared up front.

    The workload descriptor is what was run and must be identical on
    both arms. The treatment descriptor is what may differ (build
    commit, executable, flags, kernel...): baseline/candidate build
    commits differing is the treatment, never a workload difference.
    A plan naming a workload field as permitted treatment, or a
    treatment field inside the workload, is rejected."""
    workload: dict
    permitted_treatment_fields: tuple = DEFAULT_PERMITTED_TREATMENT_FIELDS
    baseline_treatment: dict = field(default_factory=dict)
    candidate_treatment: dict = field(default_factory=dict)
    def __post_init__(self):
        workload_fingerprint(self.workload)
        bad = TREATMENT_FIELDS & set(_thaw(self.workload))
        if bad:
            raise ValueError(f"treatment fields {sorted(bad)} inside "
                             "workload descriptor; build identity is "
                             "treatment, not workload")
        permitted = tuple(self.permitted_treatment_fields)
        if any(not isinstance(f, str) or not f for f in permitted):
            raise ValueError("permitted_treatment_fields must be strings")
        object.__setattr__(self, "permitted_treatment_fields", permitted)
        for name in ("baseline_treatment", "candidate_treatment"):
            t = _thaw(getattr(self, name)) or {}
            extra = set(t) - set(permitted)
            if extra:
                raise ValueError(f"{name} fields {sorted(extra)} not in "
                                 "permitted treatment descriptor")
            object.__setattr__(self, name, _freeze(t))
        object.__setattr__(self, "workload", _freeze(_thaw(self.workload)))
    def to_dict(self):
        return {"workload": _thaw(self.workload),
                "permitted_treatment_fields": list(self.permitted_treatment_fields),
                "baseline_treatment": _thaw(self.baseline_treatment),
                "candidate_treatment": _thaw(self.candidate_treatment)}
    @classmethod
    def from_dict(cls, d):
        if isinstance(d, cls): return d
        if not isinstance(d, (dict, MappingProxyType)):
            raise ValueError("plan must be an ExperimentPlan or dict")
        d = _thaw(d)
        unknown = set(d) - {"workload", "permitted_treatment_fields",
                            "baseline_treatment", "candidate_treatment"}
        if unknown or "workload" not in d:
            raise ValueError(f"plan descriptor invalid: {sorted(unknown)}")
        return cls(workload=d["workload"],
                   permitted_treatment_fields=tuple(
                       d.get("permitted_treatment_fields")
                       or DEFAULT_PERMITTED_TREATMENT_FIELDS),
                   baseline_treatment=d.get("baseline_treatment") or {},
                   candidate_treatment=d.get("candidate_treatment") or {})

def _arm_build_identity(treatment, arm):
    """(build_commit, executable_sha256) declared for one arm, flat
    (baseline_build_commit) or nested (baseline: {build_commit})."""
    t = _thaw(treatment)
    nested = t.get(arm) if isinstance(t.get(arm), dict) else {}
    commit = t.get(f"{arm}_build_commit", nested.get("build_commit"))
    exe = t.get(f"{arm}_executable_sha256", nested.get("executable_sha256"))
    return commit, exe

def _measurement_ids_of(row):
    row = _thaw(row) if isinstance(row, (dict, MappingProxyType)) else {}
    ids = []
    if isinstance(row.get("measurement_ids"), (list, tuple)):
        ids += [str(x) for x in row["measurement_ids"]
                if isinstance(x, (str, int)) and not isinstance(x, bool)]
    for k in ("measurement_id", "measurement_uuid", "run_id"):
        if isinstance(row.get(k), (str, int)) and not isinstance(row.get(k), bool):
            if str(row[k]) not in ids: ids.append(str(row[k]))
    return ids

def _bench_artifact_hashes(bench_rows):
    """Content addresses of original bench records, per arm."""
    out = {}
    if not isinstance(bench_rows, (dict, MappingProxyType)): return out
    for arm in ("baseline", "candidate"):
        row = _thaw(bench_rows.get(arm)) if isinstance(
            bench_rows.get(arm), (dict, MappingProxyType)) else {}
        recs = row.get("records") if isinstance(row.get("records"), list) else []
        hashes = []
        for rec in recs:
            canon = json.dumps(_canonical(rec), sort_keys=True,
                               separators=(",", ":"))
            hashes.append(hashlib.sha256(canon.encode()).hexdigest())
        out[arm] = hashes
    return out


def _bench_row_problems(row, arm, workload, samples, treatment=None, plan=None):
    """One arm's bench row: summary recomputed from the ORIGINAL
    llama-bench records (content-addressed artifacts). A summary that
    contradicts its originals, missing per-arm model hash, missing
    measurement IDs, or declared rows != actual records all fail."""
    if not isinstance(row, (dict, MappingProxyType)) or not row:
        return [f"{arm} bench row missing"]
    row = _thaw(row); problems = []
    rw = row.get("workload")
    if not isinstance(rw, dict) or not rw:
        return [f"{arm} bench row has no workload descriptor"]
    if TREATMENT_FIELDS & set(rw):
        problems.append(f"{arm} bench workload contains treatment fields "
                        f"{sorted(TREATMENT_FIELDS & set(rw))}")
    try:
        fp = workload_fingerprint(rw)
    except (ValueError, TypeError) as e:
        return [f"{arm} bench row workload invalid: {e}"]
    if row.get("workload_fingerprint") != fp:
        problems.append(f"{arm} bench row fingerprint mismatch")
    # per-arm model hash REQUIRED in row summary AND row workload,
    # and equal to the experiment workload hash
    for where, v in (("row", row.get("model_sha256")),
                     ("row workload", rw.get("model_sha256"))):
        if not isinstance(v, str) or len(v) != 64 or any(
                c not in "0123456789abcdefABCDEF" for c in v):
            problems.append(f"{arm} model_sha256 missing/invalid in {where}")
    hashes = {str(x).lower() for x in
              (rw.get("model_sha256"), row.get("model_sha256"),
               workload.get("model_sha256")) if x is not None}
    if len(hashes) != 1:
        problems.append(f"{arm} model hash disagreement {sorted(hashes)}")
    for f in ("n_prompt", "n_gen", "n_threads", "seed", "n_batch",
              "n_ubatch", "n_ctx", "type_k", "type_v", "cpu_mask",
              "cpu_strict", "poll", "n_parallel"):
        if f in workload and rw.get(f) != workload.get(f):
            problems.append(f"{arm} bench row {f}={rw.get(f)!r} != "
                            f"workload {workload.get(f)!r}")
        if f in ("n_prompt", "n_gen", "n_threads", "seed") and f not in rw:
            problems.append(f"{arm} bench row workload missing {f}")
    # measurement IDs required, unique within arm
    mids = _measurement_ids_of(row)
    if not mids:
        problems.append(f"{arm} measurement ID required")
    declared_ids = row.get("measurement_ids")
    if not isinstance(declared_ids, (list, tuple)) or not declared_ids:
        problems.append(f"{arm} measurement_ids list required")
    elif sorted(str(x) for x in declared_ids) != sorted(mids):
        problems.append(f"{arm} measurement_ids contradict measurement_id")
    if len(mids) != len(set(mids)):
        problems.append(f"{arm} duplicate measurement IDs")
    # original artifacts required; declared rows == actual records
    records = row.get("records")
    if not isinstance(records, list) or not records:
        problems.append(f"{arm} original bench records required "
                        "(content-addressed artifacts)")
        records = []
    for declared_key in ("declared_rows", "measurement_count"):
        if row.get(declared_key) is not None and \
                row.get(declared_key) != len(records):
            problems.append(f"{arm} declared {declared_key}="
                            f"{row.get(declared_key)!r} != actual "
                            f"{len(records)} records")
    if records and row.get("declared_rows") is None:
        problems.append(f"{arm} declared_rows required (= actual records)")
    # recompute performance from originals; summary cannot contradict
    if records:
        try:
            recomputed = parse_llama_bench(json.dumps(records))
        except Exception:
            recomputed = []
        if len(recomputed) != 1:
            problems.append(f"{arm} original records do not recompute to "
                            f"exactly one workload/treatment group "
                            f"({len(recomputed)})")
        else:
            rc = recomputed[0]
            if rc["workload_fingerprint"] != fp:
                problems.append(f"{arm} summary workload contradicts originals")
            if rc["samples_ts"] is None or \
                    [float(v) for v in rc["samples_ts"]] != list(samples):
                problems.append(f"{arm} summary samples contradict originals")
            if not math.isclose(rc["tok_s"], _mean(samples),
                                rel_tol=1e-9, abs_tol=1e-9):
                problems.append(f"{arm} performance contradicts originals")
            if rc["reps"] != len(samples):
                problems.append(f"{arm} original reps != sample count")
            if sorted(rc["measurement_ids"]) != sorted(mids):
                problems.append(f"{arm} measurement IDs contradict originals")
            rt = row.get("treatment") or {}
            if _thaw(rt) != rc["treatment"]:
                problems.append(f"{arm} summary treatment contradicts originals")
            if row.get("treatment_fingerprint") != rc["treatment_fingerprint"]:
                problems.append(f"{arm} treatment fingerprint contradicts originals")
    rs = row.get("samples_ts")
    if not isinstance(rs, list) or [float(v) for v in rs] != list(samples):
        problems.append(f"{arm} bench row samples do not match timing samples")
    if row.get("reps") != len(samples):
        problems.append(f"{arm} bench row reps != sample count")
    if row.get("samples_complete") is False:
        problems.append(f"{arm} bench row samples incomplete (partial)")
    tok = row.get("tok_s")
    if not _finite_number(tok) or not math.isclose(
            float(tok), _mean(samples), rel_tol=1e-9, abs_tol=1e-9):
        problems.append(f"{arm} bench row tok_s contradicts samples")
    sd = row.get("stddev")
    if sd is not None and (not _finite_number(sd) or not math.isclose(
            float(sd), _pstdev(samples), rel_tol=1e-6, abs_tol=1e-9)):
        problems.append(f"{arm} bench row stddev contradicts samples")
    # treatment build identity: row treatment must match declared arm
    if treatment is not None:
        commit, exe = _arm_build_identity(treatment, arm)
        rt = row.get("treatment") or {}
        if commit is not None and rt.get("build_commit") != commit:
            problems.append(f"{arm} bench build_commit != treatment identity")
        if exe is not None and str(rt.get("executable_sha256", "")).lower() != str(exe).lower():
            problems.append(f"{arm} bench executable_sha256 != treatment identity")
    if plan is not None:
        rt = row.get("treatment") or {}
        extra = set(rt) - set(plan.permitted_treatment_fields)
        if extra:
            problems.append(f"{arm} bench treatment fields {sorted(extra)} "
                            "not permitted by plan")
    return problems

def _evidence_problems(*, candidate, area, gain_kind, effort, workload,
                       treatment, timing_samples, bench_rows, plan=None):
    """Workload-evidence completeness. Any problem => revert with no
    performance reward (diagnostic gain only)."""
    problems = []
    w, t = _thaw(workload), _thaw(treatment)
    # candidate ID / area match treatment (and catalogue when known)
    if t.get("candidate") != candidate:
        problems.append(f"treatment candidate {t.get('candidate')!r} != "
                        f"candidate {candidate!r}")
    if t.get("area") != area:
        problems.append(f"treatment area {t.get('area')!r} != area {area!r}")
    known = {c.id: c for c in CATALOGUE}.get(candidate)
    if known is None:
        problems.append(f"unknown candidate {candidate!r} cannot keep")
    elif known.status == "audit-only":
        problems.append(f"audit-only candidate {candidate!r} cannot keep")
    if known is not None:
        if known.area != area:
            problems.append(f"area {area!r} != catalogue area {known.area!r} "
                            f"for {candidate!r}")
        if known.gain_kind != gain_kind:
            problems.append(f"gain_kind {gain_kind!r} != catalogue "
                            f"{known.gain_kind!r} for {candidate!r}")
        if effort is not None and float(effort) != float(known.effort):
            problems.append("effort contradicts catalogue candidate")
    if TREATMENT_FIELDS & set(w):
        problems.append(f"treatment fields {sorted(TREATMENT_FIELDS & set(w))} "
                        "inside workload descriptor")
    # treatment executable/build identity required per arm
    for arm in ("baseline", "candidate"):
        commit, exe = _arm_build_identity(t, arm)
        if not commit and not exe:
            problems.append(f"treatment {arm} executable/build identity required")
        if exe is not None and (not isinstance(exe, str) or len(exe) != 64
                                or any(c not in "0123456789abcdefABCDEF"
                                       for c in exe)):
            problems.append(f"treatment {arm} executable_sha256 invalid")
        if commit is not None and (not isinstance(commit, str) or not commit):
            problems.append(f"treatment {arm} build_commit invalid")
    if plan is not None:
        if workload_fingerprint(w) != workload_fingerprint(plan.workload):
            problems.append("workload does not match ExperimentPlan workload")
        for arm, pt in (("baseline", plan.baseline_treatment),
                        ("candidate", plan.candidate_treatment)):
            commit, exe = _arm_build_identity(t, arm)
            pcommit = _thaw(pt).get("build_commit")
            pexe = _thaw(pt).get("executable_sha256")
            if pcommit is not None and commit != pcommit:
                problems.append(f"treatment {arm} build_commit != plan")
            if pexe is not None and str(exe).lower() != str(pexe).lower():
                problems.append(f"treatment {arm} executable != plan")
    # workload completeness
    sha = w.get("model_sha256")
    if not isinstance(sha, str) or len(sha) != 64 or any(
            c not in "0123456789abcdefABCDEF" for c in sha):
        problems.append("workload model_sha256 missing/invalid")
    if not (isinstance(w.get("model"), str) and w.get("model")) and \
            not (isinstance(w.get("model_filename"), str)
                 and w.get("model_filename")):
        problems.append("workload model name missing")
    for f in ("seed", "n_threads", "n_prompt", "n_gen"):
        if type(w.get(f)) is not int:
            problems.append(f"workload {f} missing/not int")
    if type(w.get("n_threads")) is int and w["n_threads"] <= 0:
        problems.append("workload n_threads must be positive")
    if type(w.get("n_prompt")) is int and type(w.get("n_gen")) is int:
        if w["n_prompt"] < 0 or w["n_gen"] < 0 or \
                w["n_prompt"] + w["n_gen"] <= 0:
            problems.append("workload n_prompt/n_gen invalid")
    # min samples per arm (fixed policy)
    samples = _validate_timing_samples(timing_samples, require_arms=True)
    minimum = VERIFICATION_POLICY["min_samples_per_arm"]
    for arm in ("baseline", "candidate"):
        if len(samples[arm]) < minimum:
            problems.append(f"{arm} has {len(samples[arm])} samples < "
                            f"policy minimum {minimum}")
    # bench rows match each other + workload + samples
    if not isinstance(bench_rows, (dict, MappingProxyType)) or \
            set(bench_rows) != {"baseline", "candidate"}:
        problems.append("bench rows for both arms required")
    else:
        fps = []
        for arm in ("baseline", "candidate"):
            problems += _bench_row_problems(bench_rows[arm], arm, w,
                                            samples[arm], treatment=t,
                                            plan=plan)
            rw = _thaw(bench_rows[arm]).get("workload") \
                if isinstance(bench_rows[arm], (dict, MappingProxyType)) else None
            if isinstance(rw, dict) and rw:
                try: fps.append(workload_fingerprint(rw))
                except (ValueError, TypeError): pass
        if len(fps) == 2 and fps[0] != fps[1]:
            problems.append("baseline/candidate bench rows are different "
                            "workloads")
        mids = [m for arm in ("baseline", "candidate")
                for m in _measurement_ids_of(bench_rows[arm])]
        if len(mids) != len(set(mids)):
            problems.append("duplicate measurement ID across bench rows")
    return problems

def _derive_outcome(*, candidate, area, gain_kind, effort, workload,
                    treatment, logits, timing_samples, bench_rows, plan=None):
    """The one derivation, under the fixed verification policy.
    Correctness failure or incomplete evidence: measured_gain is None
    (excluded from performance reward); the observed gain is reported
    separately as diagnostic_gain and never teaches the brain."""
    meta = _validate_logits_metadata(logits, require_evidence=True)
    samples = _validate_timing_samples(timing_samples, require_arms=True)
    vocab = _workload_vocab(workload)
    vocab_ok = vocab is not None and vocab == meta["shape"][-1]
    argmax_ok = bool(meta["argmax_match"]) and all(
        a == b for a, b in meta["argmax_rows"])
    correctness_ok = bool(meta["ok"]) and argmax_ok and vocab_ok
    base, cand = samples["baseline"], samples["candidate"]
    stats = {"baseline_tok_s": _mean(base), "candidate_tok_s": _mean(cand),
             "baseline_stddev": _pstdev(base),
             "candidate_stddev": _pstdev(cand)}
    gain = stats["candidate_tok_s"] / stats["baseline_tok_s"] - 1.0
    diagnostic = gain if _valid_gain(gain) else None
    if not correctness_ok:
        if not vocab_ok:
            why = (f"workload vocab {vocab!r} != logits shape[-1] "
                   f"{meta['shape'][-1]}")
        elif not argmax_ok:
            why = "per-row argmax mismatch"
        else:
            why = f"logits evidence not ok: {meta.get('reason', '')}"
        return {"decision": "revert", "reason": f"correctness veto: {why}",
                "measured_gain": None, "diagnostic_gain": diagnostic,
                "correctness_ok": False, **stats}
    problems = _evidence_problems(
        candidate=candidate, area=area, gain_kind=gain_kind, effort=effort,
        workload=workload, treatment=treatment,
        timing_samples=timing_samples, bench_rows=bench_rows, plan=plan)
    if problems:
        return {"decision": "revert",
                "reason": "incomplete workload evidence: " + "; ".join(problems),
                "measured_gain": None, "diagnostic_gain": diagnostic,
                "correctness_ok": True, **stats}
    gate = decide(correctness_ok=True,
                  baseline_tok_s=stats["baseline_tok_s"],
                  candidate_tok_s=stats["candidate_tok_s"],
                  min_gain=VERIFICATION_POLICY["min_gain"],
                  noise_margin=VERIFICATION_POLICY["noise_margin"],
                  baseline_workload=_thaw(workload),
                  candidate_workload=_thaw(workload),
                  baseline_stddev=stats["baseline_stddev"],
                  candidate_stddev=stats["candidate_stddev"])
    return {**gate, "diagnostic_gain": None,
            "correctness_ok": True, **stats}

def _evidence_fingerprint(workload_fp, treatment_fp, logits, samples,
                          bench_rows, plan=None):
    payload = {"workload_fingerprint": workload_fp,
               "treatment_fingerprint": treatment_fp,
               "policy_fingerprint": verification_policy_fingerprint(),
               "logits": _thaw(logits), "timing_samples": _thaw(samples),
               "bench_rows": _thaw(bench_rows) if bench_rows else None,
               "bench_artifact_hashes": _bench_artifact_hashes(bench_rows),
               "plan": plan.to_dict() if plan is not None else None}
    canon = json.dumps(_canonical(payload), sort_keys=True,
                       separators=(",", ":"))
    return hashlib.sha256(canon.encode()).hexdigest()

@dataclass(frozen=True)
class ExperimentDraft:
    """Evidence only. Deliberately NO decision/measured_gain fields:
    an outcome cannot be asserted, only derived by the verifier."""
    candidate: str
    area: str
    attempt_id: str
    workload: dict
    treatment: dict
    reference_logits: bytes
    candidate_logits: bytes
    logits_shape: tuple
    timing_samples: dict
    bench_rows: dict | None = None
    plan: object = None
    effort: float | None = None
    gain_kind: str = "end_to_end_tok_s"
    note: str = ""
    logits_dtype: str = "f32"
    byte_order: str = "little"
    atol: float = 1e-4
    rtol: float = 1e-3
    min_gain: float = 0.01
    noise_margin: float = 0.0

    @property
    def state(self): return ExperimentState.DRAFT

    def __post_init__(self):
        if not isinstance(self.attempt_id, str) or not self.attempt_id \
                or len(self.attempt_id) > 128:
            raise ValueError("attempt_id is required (non-empty, <=128 chars) "
                             "and preserved through verify/commit")
        for f in ("candidate", "area"):
            v = getattr(self, f)
            if not isinstance(v, str) or not v:
                raise ValueError(f"{f} must be a non-empty string")
        if self.gain_kind not in GAIN_KINDS:
            raise ValueError(f"gain_kind {self.gain_kind!r} invalid")
        if self.effort is not None and not _valid_unit(self.effort):
            raise ValueError(f"effort {self.effort!r} outside [0, 1]")
        if not isinstance(self.note, str):
            raise ValueError("note must be a string")
        for name in ("atol", "rtol", "min_gain", "noise_margin"):
            v = getattr(self, name)
            if not _finite_number(v) or float(v) != VERIFICATION_POLICY[name]:
                raise ValueError(
                    f"{name}={v!r} rejected: verification policy "
                    f"{VERIFICATION_POLICY['version']} fixes {name}="
                    f"{VERIFICATION_POLICY[name]}; tolerances are not "
                    "candidate-controlled")
        workload_fingerprint(self.workload)
        treatment_fingerprint(self.treatment)
        if self.plan is not None:
            plan = ExperimentPlan.from_dict(self.plan)
            object.__setattr__(self, "plan", plan)
            if workload_fingerprint(self.workload) != \
                    workload_fingerprint(plan.workload):
                raise ValueError("draft workload does not match "
                                 "ExperimentPlan workload")
        _workload_vocab(self.workload)
        meta = _validate_logits_metadata(
            {"shape": list(self.logits_shape), "dtype": self.logits_dtype,
             "byte_order": self.byte_order})
        for name, blob in (("reference_logits", self.reference_logits),
                           ("candidate_logits", self.candidate_logits)):
            raw = _blob_bytes(blob, shape=meta["shape"],
                              dtype=self.logits_dtype,
                              byte_order=self.byte_order)
            if len(raw) != meta["nbytes"]:
                raise ValueError(f"{name} {len(raw)} bytes != declared "
                                 f"shape/dtype {meta['nbytes']} bytes")
            object.__setattr__(self, name, raw)
        object.__setattr__(self, "logits_shape", tuple(meta["shape"]))
        object.__setattr__(self, "workload", _freeze(_thaw(self.workload)))
        object.__setattr__(self, "treatment", _freeze(_thaw(self.treatment)))
        object.__setattr__(self, "timing_samples", _freeze(
            _validate_timing_samples(self.timing_samples, require_arms=True)))
        if self.bench_rows is not None:
            if not isinstance(self.bench_rows, (dict, MappingProxyType)):
                raise ValueError("bench_rows must be a dict of arms")
            # canonical-checkable + frozen; completeness judged by verifier
            _canonical(_thaw(self.bench_rows))
            object.__setattr__(self, "bench_rows",
                               _freeze(_thaw(self.bench_rows)))

    @classmethod
    def from_candidate(cls, candidate: Candidate, **kw):
        return cls(candidate=candidate.id, area=candidate.area,
                   effort=float(candidate.effort),
                   gain_kind=candidate.gain_kind, **kw)

    @property
    def workload_fingerprint(self):
        return workload_fingerprint(self.workload)
    @property
    def treatment_fingerprint(self):
        return treatment_fingerprint(self.treatment)

@dataclass(frozen=True)
class VerifiedExperiment:
    """Immutable verified/committed experiment. Constructible only by
    ExperimentVerifier (or re-derived from_dict); validation re-derives
    decision/gain from evidence, so contradictory keeps cannot exist.
    Fingerprints are computed once and the evidence is deep-frozen."""
    candidate: str
    area: str
    attempt_id: str
    workload: object
    treatment: object
    logits: object
    timing_samples: object
    decision: str
    measured_gain: float | None
    reason: str
    state: ExperimentState
    workload_fingerprint: str
    treatment_fingerprint: str
    evidence_fingerprint: str
    baseline_tok_s: float
    candidate_tok_s: float
    baseline_stddev: float
    candidate_stddev: float
    ts: float
    effort: float | None = None
    gain_kind: str = "end_to_end_tok_s"
    note: str = ""
    min_gain: float = VERIFICATION_POLICY["min_gain"]
    noise_margin: float = VERIFICATION_POLICY["noise_margin"]
    correctness_ok: bool = False
    diagnostic_gain: float | None = None
    bench_rows: object = None
    plan: object = None
    policy_version: str = VERIFICATION_POLICY["version"]
    policy_fingerprint: str = ""
    reference_logits_raw: bytes | None = field(default=None, repr=False)
    candidate_logits_raw: bytes | None = field(default=None, repr=False)
    _token: object = field(default=None, repr=False, compare=False)

    def __post_init__(self):
        if self._token is not _VERIFIER_TOKEN:
            raise ValueError("VerifiedExperiment is created only by "
                             "ExperimentVerifier.verify(draft) or "
                             "VerifiedExperiment.from_dict(record)")
        object.__setattr__(self, "workload", _freeze(_thaw(self.workload)))
        object.__setattr__(self, "treatment", _freeze(_thaw(self.treatment)))
        object.__setattr__(self, "logits", _freeze(_thaw(self.logits)))
        object.__setattr__(self, "timing_samples", _freeze(_thaw(
            _validate_timing_samples(self.timing_samples, require_arms=True))))
        if self.bench_rows is not None:
            _canonical(_thaw(self.bench_rows))
            object.__setattr__(self, "bench_rows",
                               _freeze(_thaw(self.bench_rows)))
        if self.plan is not None:
            object.__setattr__(self, "plan",
                               ExperimentPlan.from_dict(self.plan))
        for name in ("reference_logits_raw", "candidate_logits_raw"):
            raw = getattr(self, name)
            if raw is not None:
                object.__setattr__(self, name, _blob_bytes(raw))
        if isinstance(self.state, str):
            object.__setattr__(self, "state", ExperimentState(self.state))
        self.validate()

    def validate(self):
        if not isinstance(self.attempt_id, str) or not self.attempt_id \
                or len(self.attempt_id) > 128:
            raise ValueError("attempt_id is required and preserved")
        for f in ("candidate", "area"):
            v = getattr(self, f)
            if not isinstance(v, str) or not v:
                raise ValueError(f"{f} must be a non-empty string")
        if self.state not in (ExperimentState.VERIFIED,
                              ExperimentState.COMMITTED):
            raise ValueError(f"verified experiment state invalid: {self.state!r}")
        if self.gain_kind not in GAIN_KINDS:
            raise ValueError(f"gain_kind {self.gain_kind!r} invalid")
        if self.effort is not None and not _valid_unit(self.effort):
            raise ValueError(f"effort {self.effort!r} outside [0, 1]")
        if not isinstance(self.note, str) or not isinstance(self.reason, str):
            raise ValueError("note/reason must be strings")
        if not _finite_number(self.ts) or float(self.ts) < 0:
            raise ValueError("ts must be finite non-negative")
        validate_decision_gain(self.decision, self.measured_gain)
        wfp = workload_fingerprint(self.workload)
        tfp = treatment_fingerprint(self.treatment)
        if self.workload_fingerprint != wfp:
            raise ValueError("workload_fingerprint mismatch (immutable)")
        if self.treatment_fingerprint != tfp:
            raise ValueError("treatment_fingerprint mismatch (immutable)")
        if self.policy_version != VERIFICATION_POLICY["version"] or \
                self.policy_fingerprint != verification_policy_fingerprint():
            raise ValueError("verification policy version/fingerprint "
                             "mismatch (fixed policy, not candidate-set)")
        if float(self.min_gain) != VERIFICATION_POLICY["min_gain"] or \
                float(self.noise_margin) != VERIFICATION_POLICY["noise_margin"]:
            raise ValueError("min_gain/noise_margin contradict fixed policy")
        efp = _evidence_fingerprint(wfp, tfp, self.logits,
                                    self.timing_samples, self.bench_rows,
                                    plan=self.plan)
        if self.evidence_fingerprint != efp:
            raise ValueError("evidence_fingerprint mismatch (immutable)")
        derived = _derive_outcome(
            candidate=self.candidate, area=self.area,
            gain_kind=self.gain_kind, effort=self.effort,
            workload=self.workload, treatment=self.treatment,
            logits=self.logits, timing_samples=self.timing_samples,
            bench_rows=self.bench_rows, plan=self.plan)
        if derived["decision"] != self.decision:
            raise ValueError(f"decision {self.decision!r} contradicts "
                             f"evidence-derived {derived['decision']!r}")
        dg, mg = derived["measured_gain"], self.measured_gain
        if (dg is None) != (mg is None) or (
                dg is not None and not math.isclose(float(mg), dg,
                                                    rel_tol=1e-12, abs_tol=1e-15)):
            raise ValueError(f"measured_gain {mg!r} contradicts "
                             f"sample-derived {dg!r}")
        if derived["reason"] != self.reason:
            raise ValueError("reason contradicts evidence-derived reason")
        if type(self.correctness_ok) is not bool or \
                self.correctness_ok != derived["correctness_ok"]:
            raise ValueError("correctness_ok contradicts evidence")
        dd, md = derived["diagnostic_gain"], self.diagnostic_gain
        if (dd is None) != (md is None) or (
                dd is not None and not math.isclose(float(md), dd,
                                                    rel_tol=1e-12, abs_tol=1e-15)):
            raise ValueError("diagnostic_gain contradicts evidence")
        if self.measured_gain is not None and self.diagnostic_gain is not None:
            raise ValueError("measured and diagnostic gain are exclusive")
        if not self.correctness_ok and self.measured_gain is not None:
            raise ValueError("correctness failure has no performance reward")
        # raw logits, when present, recompute the summary exactly:
        # a substituted summary cannot validate against the artifacts
        if (self.reference_logits_raw is None) != \
                (self.candidate_logits_raw is None):
            raise ValueError("raw logits artifacts must come in pairs")
        if self.reference_logits_raw is not None:
            meta = _validate_logits_metadata(self.logits,
                                             require_evidence=True)
            recomputed = compare_logits_binary(
                self.reference_logits_raw, self.candidate_logits_raw,
                shape=meta["shape"], dtype=meta["dtype"],
                byte_order=meta["byte_order"],
                atol=VERIFICATION_POLICY["atol"],
                rtol=VERIFICATION_POLICY["rtol"], require_argmax=True)
            for k in ("ok", "reason", "shape", "dtype", "byte_order",
                      "nbytes", "max_abs_err", "argmax_match", "argmax_rows",
                      "reference_sha256", "candidate_sha256",
                      "reference_nbytes", "candidate_nbytes"):
                if recomputed.get(k) != meta.get(k):
                    raise ValueError(
                        f"logits summary {k} contradicts raw artifacts "
                        "(summary substitution rejected)")
        for k in ("baseline_tok_s", "candidate_tok_s",
                  "baseline_stddev", "candidate_stddev"):
            if not _finite_number(getattr(self, k)) or not math.isclose(
                    float(getattr(self, k)), derived[k],
                    rel_tol=1e-12, abs_tol=1e-15):
                raise ValueError(f"{k} contradicts timing samples")
        if self.decision == "keep":
            meta = _validate_logits_metadata(self.logits, require_evidence=True)
            if not meta["ok"] or not meta["argmax_match"] or any(
                    a != b for a, b in meta["argmax_rows"]):
                raise ValueError("keep requires ok logits with matching argmax")
            if _workload_vocab(self.workload) != meta["shape"][-1]:
                raise ValueError("keep requires workload vocab == logits shape[-1]")
        return self

    def _with_state(self, state):
        return replace(self, state=state)

    def _artifact_refs(self, include_raw=False):
        meta = _thaw(self.logits)
        refs = {}
        for arm, raw in (("reference", self.reference_logits_raw),
                         ("candidate", self.candidate_logits_raw)):
            ref = {"sha256": meta[f"{arm}_sha256"],
                   "nbytes": meta[f"{arm}_nbytes"]}
            if include_raw:
                if raw is None:
                    raise ValueError("raw logits artifact unavailable for "
                                     "self-contained export")
                ref["data_b64"] = base64.b64encode(raw).decode()
            refs[arm] = ref
        return refs

    def to_dict(self, include_raw=False) -> dict:
        return {"attempt_id": self.attempt_id, "ts": float(self.ts),
                "state": self.state.value, "candidate": self.candidate,
                "area": self.area, "decision": self.decision,
                "measured_gain": (float(self.measured_gain)
                                  if self.measured_gain is not None else None),
                "diagnostic_gain": (float(self.diagnostic_gain)
                                    if self.diagnostic_gain is not None else None),
                "correctness_ok": bool(self.correctness_ok),
                "reason": self.reason, "gain_kind": self.gain_kind,
                "effort": (float(self.effort) if self.effort is not None else None),
                "note": self.note, "min_gain": float(self.min_gain),
                "noise_margin": float(self.noise_margin),
                "policy_version": self.policy_version,
                "policy_fingerprint": self.policy_fingerprint,
                "workload": _thaw(self.workload),
                "treatment": _thaw(self.treatment),
                "workload_fingerprint": self.workload_fingerprint,
                "treatment_fingerprint": self.treatment_fingerprint,
                "evidence_fingerprint": self.evidence_fingerprint,
                "logits": _thaw(self.logits),
                "logits_artifacts": self._artifact_refs(include_raw),
                "bench_rows": _thaw(self.bench_rows) if self.bench_rows else None,
                "plan": self.plan.to_dict() if self.plan is not None else None,
                "bench_artifact_hashes": _bench_artifact_hashes(self.bench_rows),
                "timing_samples": _thaw(self.timing_samples),
                "baseline_tok_s": float(self.baseline_tok_s),
                "candidate_tok_s": float(self.candidate_tok_s),
                "baseline_stddev": float(self.baseline_stddev),
                "candidate_stddev": float(self.candidate_stddev)}

    def canonical_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True,
                          separators=(",", ":"), allow_nan=False)

    def identity_json(self) -> str:
        """Attempt identity: everything except ts/state, so a retry
        with a new timestamp is the same attempt."""
        d = self.to_dict(); d.pop("ts"); d.pop("state")
        return json.dumps(d, sort_keys=True, separators=(",", ":"),
                          allow_nan=False)

    @classmethod
    def from_dict(cls, d) -> "VerifiedExperiment":
        if not isinstance(d, dict):
            raise ValueError("experiment record must be a dict")
        required = {"attempt_id", "ts", "state", "candidate", "area",
                    "decision", "measured_gain", "diagnostic_gain",
                    "correctness_ok", "reason", "gain_kind",
                    "workload", "treatment", "workload_fingerprint",
                    "treatment_fingerprint", "evidence_fingerprint",
                    "logits", "logits_artifacts", "bench_rows",
                    "timing_samples", "baseline_tok_s",
                    "candidate_tok_s", "baseline_stddev",
                    "candidate_stddev", "min_gain", "noise_margin",
                    "policy_version", "policy_fingerprint"}
        missing = required - set(d)
        if missing:
            raise ValueError(f"experiment record missing {sorted(missing)}; "
                             "attempt_id and evidence are required, never invented")
        unknown = set(d) - required - {"effort", "note", "plan", "bench_artifact_hashes"}
        if unknown:
            raise ValueError(f"unknown experiment record fields: {sorted(unknown)}")
        if d["state"] not in ("verified", "committed"):
            raise ValueError(f"record state {d['state']!r} is not verified/committed")
        # artifact refs must agree with the logits summary; embedded
        # raw data (export form) is decoded and recomputed in validate
        refs = d["logits_artifacts"]
        if not isinstance(refs, dict) or set(refs) != {"reference", "candidate"}:
            raise ValueError("logits_artifacts must reference both arms")
        meta = d["logits"] if isinstance(d["logits"], dict) else {}
        raws = {}
        for arm in ("reference", "candidate"):
            ref = refs[arm]
            if not isinstance(ref, dict) or \
                    set(ref) - {"sha256", "nbytes", "data_b64"}:
                raise ValueError(f"logits artifact ref {arm} invalid")
            if ref.get("sha256") != meta.get(f"{arm}_sha256") or \
                    ref.get("nbytes") != meta.get(f"{arm}_nbytes"):
                raise ValueError(f"logits artifact ref {arm} contradicts summary")
            if "data_b64" in ref:
                try:
                    raw = base64.b64decode(ref["data_b64"], validate=True)
                except Exception as e:
                    raise ValueError(f"logits artifact {arm} bad base64") from e
                if hashlib.sha256(raw).hexdigest() != ref["sha256"] or \
                        len(raw) != ref["nbytes"]:
                    raise ValueError(f"logits artifact {arm} hash/size mismatch")
                raws[arm] = raw
        if d.get("bench_artifact_hashes") is not None and \
                d["bench_artifact_hashes"] != _bench_artifact_hashes(d["bench_rows"]):
            raise ValueError("bench artifact hashes contradict original records")
        if raws and set(raws) != {"reference", "candidate"}:
            raise ValueError("raw logits artifacts must come in pairs")
        return cls(candidate=d["candidate"], area=d["area"],
                   attempt_id=d["attempt_id"], workload=d["workload"],
                   treatment=d["treatment"], logits=d["logits"],
                   timing_samples=d["timing_samples"],
                   decision=d["decision"], measured_gain=d["measured_gain"],
                   reason=d["reason"], state=ExperimentState(d["state"]),
                   workload_fingerprint=d["workload_fingerprint"],
                   treatment_fingerprint=d["treatment_fingerprint"],
                   evidence_fingerprint=d["evidence_fingerprint"],
                   baseline_tok_s=d["baseline_tok_s"],
                   candidate_tok_s=d["candidate_tok_s"],
                   baseline_stddev=d["baseline_stddev"],
                   candidate_stddev=d["candidate_stddev"], ts=d["ts"],
                   effort=d.get("effort"), gain_kind=d["gain_kind"],
                   note=d.get("note", ""), min_gain=d["min_gain"],
                   noise_margin=d["noise_margin"],
                   correctness_ok=d["correctness_ok"],
                   diagnostic_gain=d["diagnostic_gain"],
                   bench_rows=d["bench_rows"], plan=d.get("plan"),
                   policy_version=d["policy_version"],
                   policy_fingerprint=d["policy_fingerprint"],
                   reference_logits_raw=raws.get("reference"),
                   candidate_logits_raw=raws.get("candidate"),
                   _token=_VERIFIER_TOKEN)

# Legacy name: a record IS a verified experiment now.
ExperimentRecord = VerifiedExperiment

class ExperimentVerifier:
    """Independent verifier under the fixed policy: derives
    decision/gain from draft evidence. The draft cannot state an
    outcome or loosen tolerances; the brain cannot learn until the
    verified result is committed to SQLite and read back."""
    def verify(self, draft: ExperimentDraft, *, ts=None) -> VerifiedExperiment:
        if not isinstance(draft, ExperimentDraft):
            raise ValueError("verifier requires an ExperimentDraft")
        logits = compare_logits_binary(
            draft.reference_logits, draft.candidate_logits,
            shape=list(draft.logits_shape), dtype=draft.logits_dtype,
            byte_order=draft.byte_order,
            atol=VERIFICATION_POLICY["atol"], rtol=VERIFICATION_POLICY["rtol"],
            require_argmax=True)
        derived = _derive_outcome(
            candidate=draft.candidate, area=draft.area,
            gain_kind=draft.gain_kind, effort=draft.effort,
            workload=draft.workload, treatment=draft.treatment,
            logits=logits, timing_samples=draft.timing_samples,
            bench_rows=draft.bench_rows, plan=draft.plan)
        wfp, tfp = draft.workload_fingerprint, draft.treatment_fingerprint
        return VerifiedExperiment(
            candidate=draft.candidate, area=draft.area,
            attempt_id=draft.attempt_id, workload=draft.workload,
            treatment=draft.treatment, logits=logits,
            timing_samples=draft.timing_samples,
            decision=derived["decision"],
            measured_gain=derived["measured_gain"], reason=derived["reason"],
            state=ExperimentState.VERIFIED, workload_fingerprint=wfp,
            treatment_fingerprint=tfp,
            evidence_fingerprint=_evidence_fingerprint(
                wfp, tfp, logits, draft.timing_samples, draft.bench_rows,
                plan=draft.plan),
            baseline_tok_s=derived["baseline_tok_s"],
            candidate_tok_s=derived["candidate_tok_s"],
            baseline_stddev=derived["baseline_stddev"],
            candidate_stddev=derived["candidate_stddev"],
            ts=float(ts) if ts is not None else time.time(),
            effort=draft.effort, gain_kind=draft.gain_kind, note=draft.note,
            correctness_ok=derived["correctness_ok"],
            diagnostic_gain=derived["diagnostic_gain"],
            bench_rows=draft.bench_rows, plan=draft.plan,
            policy_version=VERIFICATION_POLICY["version"],
            policy_fingerprint=verification_policy_fingerprint(),
            reference_logits_raw=draft.reference_logits,
            candidate_logits_raw=draft.candidate_logits,
            _token=_VERIFIER_TOKEN)

def verify_experiment(draft, *, ts=None) -> VerifiedExperiment:
    return ExperimentVerifier().verify(draft, ts=ts)

class ExperimentLedger:
    """Transactional SQLite ledger + content-addressed raw-logits
    artifact store. Commit stores artifacts and record atomically and
    recomputes the summary from raw bytes; replay/read-back recomputes
    again, so a substituted summary (or tampered artifact) cannot
    validate. A summary-only record commits only if its artifacts are
    already in the store and recompute to that summary."""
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
            cols = {r[1] for r in con.execute(
                "PRAGMA table_info(experiment_records)")}
            for col in ("state", "evidence_fingerprint"):
                if col not in cols:
                    con.execute(f"ALTER TABLE experiment_records "
                                f"ADD COLUMN {col} TEXT")
            con.execute("""CREATE TABLE IF NOT EXISTS logits_artifacts (
                sha256 TEXT PRIMARY KEY,
                nbytes INTEGER NOT NULL,
                data BLOB NOT NULL)""")
            con.execute("""CREATE TABLE IF NOT EXISTS bench_artifacts (
                sha256 TEXT PRIMARY KEY,
                canonical_json TEXT NOT NULL)""")
            con.execute("""CREATE TABLE IF NOT EXISTS measurement_ids (
                measurement_id TEXT PRIMARY KEY,
                evidence_fingerprint TEXT NOT NULL,
                attempt_id TEXT NOT NULL)""")
            con.commit()

    def _connect(self):
        con = sqlite3.connect(self.path, timeout=30.0)
        con.execute("PRAGMA journal_mode=WAL")
        con.execute("PRAGMA synchronous=FULL")
        return con

    def _load_artifacts(self, con, rec):
        """Fetch raw logits for rec from the store; verify hashes."""
        meta = _thaw(rec.logits); raws = {}
        for arm in ("reference", "candidate"):
            sha, nbytes = meta[f"{arm}_sha256"], meta[f"{arm}_nbytes"]
            row = con.execute("SELECT nbytes, data FROM logits_artifacts "
                              "WHERE sha256=?", (sha,)).fetchone()
            if row is None:
                raise ValueError(f"raw logits artifact {arm} {sha[:12]}... "
                                 "not in artifact store; summary-only "
                                 "evidence cannot commit or replay")
            if row[0] != nbytes or len(row[1]) != nbytes or \
                    hashlib.sha256(bytes(row[1])).hexdigest() != sha:
                raise ValueError(f"raw logits artifact {arm} corrupted "
                                 "(hash/size mismatch)")
            raws[arm] = bytes(row[1])
        return raws

    def _recompute(self, con, rec):
        """Record with raw artifacts attached; validate() recomputes
        the summary from them (substitution fails here). Bench
        originals are content-addressed in bench_artifacts and must
        be present and identical; performance recomputes from them
        in validate() via _bench_row_problems."""
        for arm, hashes in _bench_artifact_hashes(rec.bench_rows).items():
            row = _thaw(rec.bench_rows).get(arm) if isinstance(
                rec.bench_rows, (dict, MappingProxyType)) else {}
            for sha, record in zip(hashes, row.get("records") or []):
                stored = con.execute(
                    "SELECT canonical_json FROM bench_artifacts "
                    "WHERE sha256=?", (sha,)).fetchone()
                if stored is None:
                    raise ValueError(f"original bench artifact {arm} "
                                     f"{sha[:12]}... not in artifact store")
                if json.loads(stored[0]) != record:
                    raise ValueError(f"bench artifact {arm} corrupted "
                                     "(stored original != embedded record)")
        raws = self._load_artifacts(con, rec)
        full = replace(rec, reference_logits_raw=raws["reference"],
                       candidate_logits_raw=raws["candidate"])
        full.validate()
        return full

    def append(self, verified) -> VerifiedExperiment:
        if not isinstance(verified, VerifiedExperiment):
            raise ValueError("ledger accepts only VerifiedExperiment "
                             "(draft -> verifier -> ledger)")
        verified.validate()
        committed = verified._with_state(ExperimentState.COMMITTED)
        with self._connect() as con:
            con.execute("BEGIN IMMEDIATE")
            try:
                row = con.execute(
                    "SELECT attempt_id, canonical_json FROM experiment_records "
                    "WHERE attempt_id=?", (committed.attempt_id,)).fetchone()
                if row is not None:
                    existing = VerifiedExperiment.from_dict(json.loads(row[1]))
                    if row[0] != existing.attempt_id:
                        raise ValueError("SQLite PK != embedded attempt_id")
                    # identical evidence, new attempt ID: learn once,
                    # return the originally committed record
                    pass
                else:
                    dup = con.execute(
                        "SELECT attempt_id, canonical_json FROM "
                        "experiment_records WHERE evidence_fingerprint=?",
                        (committed.evidence_fingerprint,)).fetchone()
                    if dup is not None:
                        existing = VerifiedExperiment.from_dict(
                            json.loads(dup[1]))
                        if dup[0] != existing.attempt_id:
                            raise ValueError("SQLite PK != embedded attempt_id")
                        full = self._recompute(con, existing)
                        con.commit()
                        return full._with_state(ExperimentState.COMMITTED)
                    # measurement ID global reuse for different evidence
                    for arm in ("baseline", "candidate"):
                        for m in _measurement_ids_of(
                                _thaw(committed.bench_rows).get(arm)
                                if isinstance(committed.bench_rows,
                                              (dict, MappingProxyType))
                                else {}):
                            seen = con.execute(
                                "SELECT evidence_fingerprint FROM "
                                "measurement_ids WHERE measurement_id=?",
                                (m,)).fetchone()
                            if seen is not None and seen[0] != \
                                    committed.evidence_fingerprint:
                                raise ValueError(
                                    f"measurement_id {m!r} already used "
                                    "for different evidence (global reuse)")
                if row is not None:
                    if existing.identity_json() != committed.identity_json():
                        raise ValueError(
                            f"attempt_id {committed.attempt_id!r} already "
                            "committed with different evidence")
                    full = self._recompute(con, existing)
                    con.commit()
                    return full._with_state(ExperimentState.COMMITTED)
                # store raw artifacts (or require them already stored)
                if committed.reference_logits_raw is not None:
                    for raw in (committed.reference_logits_raw,
                                committed.candidate_logits_raw):
                        con.execute(
                            "INSERT OR IGNORE INTO logits_artifacts "
                            "(sha256, nbytes, data) VALUES (?,?,?)",
                            (hashlib.sha256(raw).hexdigest(), len(raw), raw))
                # store original bench artifacts content-addressed
                for arm, hashes in _bench_artifact_hashes(
                        committed.bench_rows).items():
                    brow = _thaw(committed.bench_rows).get(arm) or {}
                    for sha, record in zip(hashes, brow.get("records") or []):
                        con.execute(
                            "INSERT OR IGNORE INTO bench_artifacts "
                            "(sha256, canonical_json) VALUES (?,?)",
                            (sha, json.dumps(record, sort_keys=True)))
                # recompute from the store before the record lands
                full = self._recompute(con, committed)
                con.execute(
                    "INSERT INTO experiment_records (attempt_id, canonical_json,"
                    " workload_fingerprint, treatment_fingerprint, decision,"
                    " area, gain_kind, measured_gain, ts, state,"
                    " evidence_fingerprint) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                    (committed.attempt_id, committed.canonical_json(),
                     committed.workload_fingerprint,
                     committed.treatment_fingerprint, committed.decision,
                     committed.area, committed.gain_kind,
                     float(committed.measured_gain)
                     if committed.measured_gain is not None else None,
                     float(committed.ts), committed.state.value,
                     committed.evidence_fingerprint))
                for arm in ("baseline", "candidate"):
                    for m in _measurement_ids_of(
                            _thaw(committed.bench_rows).get(arm)
                            if isinstance(committed.bench_rows,
                                          (dict, MappingProxyType))
                            else {}):
                        con.execute(
                            "INSERT OR IGNORE INTO measurement_ids "
                            "(measurement_id, evidence_fingerprint, attempt_id) "
                            "VALUES (?,?,?)",
                            (m, committed.evidence_fingerprint,
                             committed.attempt_id))
                con.commit()
            except BaseException:
                con.rollback(); raise
        return full

    def get(self, attempt_id):
        """Read back one committed record by attempt ID, recomputing
        raw logits from the artifact store. None if absent."""
        if not isinstance(attempt_id, str) or not attempt_id:
            raise ValueError("attempt_id required")
        with self._connect() as con:
            row = con.execute("SELECT attempt_id, canonical_json, decision,"
                              " area, gain_kind, evidence_fingerprint FROM "
                              "experiment_records WHERE attempt_id=?",
                              (attempt_id,)).fetchone()
            if row is None:
                return None
            d = json.loads(row[1])
            if isinstance(d, dict) and d.get("attempt_id") != row[0]:
                raise ValueError("SQLite PK != embedded attempt_id")
            if isinstance(d, dict) and (
                    d.get("decision") != row[2] or d.get("area") != row[3]
                    or d.get("gain_kind") != row[4]
                    or d.get("evidence_fingerprint") != row[5]):
                raise ValueError("SQLite columns contradict embedded record")
            if not isinstance(d, dict) or d.get("state") not in (
                    "verified", "committed"):
                return None  # legacy unverified row never teaches
            rec = VerifiedExperiment.from_dict(d)
            return self._recompute(con, rec)._with_state(
                ExperimentState.COMMITTED)

    def records(self) -> list:
        """Committed records, each recomputed from raw artifacts."""
        with self._connect() as con:
            rows = con.execute("SELECT attempt_id, canonical_json FROM "
                               "experiment_records ORDER BY ts, attempt_id"
                               ).fetchall()
            out = []
            for pk, canon in rows:
                d = json.loads(canon)
                if isinstance(d, dict) and d.get("attempt_id") != pk:
                    raise ValueError("SQLite PK != embedded attempt_id")
                if not isinstance(d, dict) or d.get("state") not in (
                        "verified", "committed"):
                    continue
                rec = VerifiedExperiment.from_dict(d)
                out.append(self._recompute(con, rec)._with_state(
                    ExperimentState.COMMITTED))
            return out

    def __len__(self):
        return len(self.records())

    def export_jsonl(self, path) -> int:
        dest = Path(path)
        _reject_overwrite(dest, [self.path, Path(str(self.path) + "-wal"),
                                 Path(str(self.path) + "-shm"),
                                 Path(str(self.path) + "-journal")],
                          "export_jsonl")
        recs = self.records()
        _atomic_write(dest, "".join(
            json.dumps(r.to_dict(include_raw=True), sort_keys=True,
                       separators=(",", ":"), allow_nan=False) + "\n"
            for r in recs).encode())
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
    out_zip = Path(out_zip)
    if not isinstance(include, (list, tuple)) or not include:
        raise ValueError("bundle include must be a non-empty list of sources")
    for item in include:
        src = Path(item)
        if not src.exists():
            raise FileNotFoundError(f"bundle include missing: {src}")
        if _same_path(out_zip, src):
            raise ValueError(f"bundle output would overwrite its input: {src}")
        if src.is_dir():
            try:
                out_zip.resolve().relative_to(src.resolve())
                raise ValueError("bundle output is inside an included "
                                 f"source directory: {src}")
            except ValueError as e:
                if "inside an included" in str(e): raise
    out_zip.parent.mkdir(parents=True, exist_ok=True)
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
    seen_inodes = {}
    def read_input(f, arc):
        # hardlink/symlink identity: an input that IS the output file
        # (same inode, any name) or another included input is rejected
        try:
            st = f.stat()
        except OSError as e:
            raise FileNotFoundError(f"bundle include unreadable: {f}") from e
        ident = (st.st_dev, st.st_ino)
        if out_zip.exists():
            ost = out_zip.stat()
            if ident == (ost.st_dev, ost.st_ino):
                raise ValueError(f"bundle input {f} is the output file "
                                 "(hardlink/symlink identity)")
        if ident in seen_inodes:
            raise ValueError(f"duplicate bundle input identity: {f} is "
                             f"the same file as {seen_inodes[ident]}")
        seen_inodes[ident] = f
        data = f.read_bytes()
        st2 = f.stat()
        if (st2.st_dev, st2.st_ino, st2.st_size) != (ident[0], ident[1], len(data)):
            raise ValueError(f"bundle input changed while reading: {f}")
        add(arc, data)
    for item in include:
        p = Path(item)
        if not p.exists():
            raise FileNotFoundError(f"bundle include missing: {p}")
        if p.is_dir():
            files = [f for f in sorted(p.rglob("*")) if f.is_file()
                     and not (_BUNDLE_EXCLUDE_DIRS & set(f.parts))
                     and f.suffix != ".pyc"]
            for f in files:
                read_input(f, str(f.relative_to(p.parent)))
        else:
            read_input(p, p.name)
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
    fd, tmp = tempfile.mkstemp(dir=out_zip.parent,
                               prefix=out_zip.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as fh:
            with zipfile.ZipFile(fh, "w", zipfile.ZIP_DEFLATED) as z:
                for arc, data in sorted(entries.items()):
                    z.writestr(arc, data)
                z.writestr("MANIFEST.json",
                           json.dumps(manifest, indent=1, allow_nan=False))
            fh.flush(); os.fsync(fh.fileno())
        os.replace(tmp, out_zip)  # atomic publish
    except BaseException:
        try: os.unlink(tmp)
        except OSError: pass
        raise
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
    missing = [n for n in names if not (root / n).exists()]
    if missing:
        raise FileNotFoundError(
            f"bundle source missing under {root}: {missing}; a round "
            "bundle must ship its full source, never silently omit it")
    return [str(root / n) for n in names]
