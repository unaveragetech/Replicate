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
import base64, contextlib, fcntl, types, hashlib, json, math, os, sqlite3, struct, tempfile, threading, time, uuid, zipfile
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
    "version": "gas-giant-verification/15",
    "atol": 1e-4, "rtol": 1e-3, "require_argmax": True,
    "min_gain": 0.01, "noise_margin": 0.0,
    "min_samples_per_arm": 3,
    "require_bench_rows": True, "require_model_sha256": True,
    "require_measurement_ids": True,
    "require_treatment_build_identity": True,
    "require_original_bench_artifacts": True,
    "strict_all_original_records": True,
    "per_execution_measurement_identity": True,
    "plan_treatment_values_enforced": True,
    "learning_keyed_measurement_set": True,
    "valid_losses_reserve_measurements": True,
    "malformed_audit_no_ranking_penalty": True,
    "plan_flags_execution_evidence": True,
    "controlled_workload_fields_required": True,
    "per_execution_learning_credit": True,
    "evidence_identity_includes_candidate_fields": True,
    "malformed_vocab_audit_only": True,
    "plan_flat_treatment_enforced": True,
    "unplanned_treatment_contradiction_enforced": True,
    "corrupted_audit_record_raises": True,
    "historical_migration_learning_preserved": True,
    "historical_outcome_evidence_bound": True,
    "historical_assertion_no_reward": True,
    "alias_migration_identity_bound": True,
    "fresh_execution_performance_credit": True,
    "concurrent_commit_locking": True,
    "migration_complete_5_6_7_8_9": True,
    "transactional_learning_events": True,
    "durable_learning_cursor": True,
    "unified_brain_ledger_lock": True,
    "migrated_alias_identity": True,
    "samples_ns_fresh_credit": True,
    "noise_rejected_learning_failure": True,
    "historical_provenance_required": True,
    "execution_evidence_binding": True,
    "observed_treatment_flags_required": True,
    "prompt_identity_binding": True,
    "migration_round5_success_round6_audit": True,
    "atomic_schema_migration": True,
    "durable_schema_version": True,
    "version_independent_experiment_identity": True,
    "canonical_db_lock_identity": True,
    "export_lock_protection": True,
    "relational_corruption_strict": True,
    "prompt_token_hash_required": True,
    "correctness_artifact_identity_separate": True,
    "brain_learn_alias_truthful": True,
    "learning_attribution_persisted": True,
    "round6_audit_migration": True,
    "migration_path_independent_learning": True,
    "round6_audit_reservation": True,
    "genuine_migrated_retry_complete_identity": True,
    "correctness_measurement_identity": True,
    "token_list_consistency": True,
    "hardlinked_db_lock_identity": True,
    "schema_version_after_open_guard": True,
    "provenance_outcome_binding": True,
    "credited_identities_persisted": True,
    "baseline_prompt_identity_reservation": True,
    "per_execution_measurement_mapping": True,
    "token_representation_consistency": True,
    "empty_token_zero_phase": True,
    "provenance_supplement_binding": True,
    "attribution_policy_versioning": True,
    "round12_attribution_schema_migration": True,
    "supplement_identity_persisted": True,
    "fingerprint_no_silent_repair": True,
    "generated_token_identity": True,
    "deterministic_arm_token_sequences": True,
})
# Prior fixed policies, retained ONLY so an old ledger can be validated
# under the rules it was written with and then migrated (re-derived
# under the current policy) on replay. New drafts always use current.
_PRIOR_POLICIES = {
"gas-giant-verification/14": MappingProxyType({
    "version": "gas-giant-verification/14",
    "atol": 1e-4, "rtol": 1e-3, "require_argmax": True,
    "min_gain": 0.01, "noise_margin": 0.0,
    "min_samples_per_arm": 3,
    "require_bench_rows": True, "require_model_sha256": True,
    "require_measurement_ids": True,
    "require_treatment_build_identity": True,
    "require_original_bench_artifacts": True,
    "strict_all_original_records": True,
    "per_execution_measurement_identity": True,
    "plan_treatment_values_enforced": True,
    "learning_keyed_measurement_set": True,
    "valid_losses_reserve_measurements": True,
    "malformed_audit_no_ranking_penalty": True,
    "plan_flags_execution_evidence": True,
    "controlled_workload_fields_required": True,
    "per_execution_learning_credit": True,
    "evidence_identity_includes_candidate_fields": True,
    "malformed_vocab_audit_only": True,
    "plan_flat_treatment_enforced": True,
    "unplanned_treatment_contradiction_enforced": True,
    "corrupted_audit_record_raises": True,
    "historical_migration_learning_preserved": True,
    "historical_outcome_evidence_bound": True,
    "historical_assertion_no_reward": True,
    "alias_migration_identity_bound": True,
    "fresh_execution_performance_credit": True,
    "concurrent_commit_locking": True,
    "migration_complete_5_6_7_8_9": True,
    "transactional_learning_events": True,
    "durable_learning_cursor": True,
    "unified_brain_ledger_lock": True,
    "migrated_alias_identity": True,
    "samples_ns_fresh_credit": True,
    "noise_rejected_learning_failure": True,
    "historical_provenance_required": True,
    "execution_evidence_binding": True,
    "observed_treatment_flags_required": True,
    "prompt_identity_binding": True,
    "migration_round5_success_round6_audit": True,
    "atomic_schema_migration": True,
    "durable_schema_version": True,
    "version_independent_experiment_identity": True,
    "canonical_db_lock_identity": True,
    "export_lock_protection": True,
    "relational_corruption_strict": True,
    "prompt_token_hash_required": True,
    "correctness_artifact_identity_separate": True,
    "brain_learn_alias_truthful": True,
    "learning_attribution_persisted": True,
    "round6_audit_migration": True,
    "migration_path_independent_learning": True,
    "round6_audit_reservation": True,
    "genuine_migrated_retry_complete_identity": True,
    "correctness_measurement_identity": True,
    "token_list_consistency": True,
    "hardlinked_db_lock_identity": True,
    "schema_version_after_open_guard": True,
    "provenance_outcome_binding": True,
    "credited_identities_persisted": True,
    "baseline_prompt_identity_reservation": True,
    "per_execution_measurement_mapping": True,
    "token_representation_consistency": True,
    "empty_token_zero_phase": True,
    "provenance_supplement_binding": True,
    "attribution_policy_versioning": True,
    }),
    "gas-giant-verification/13": MappingProxyType({
    "version": "gas-giant-verification/13",
    "atol": 1e-4, "rtol": 1e-3, "require_argmax": True,
    "min_gain": 0.01, "noise_margin": 0.0,
    "min_samples_per_arm": 3,
    "require_bench_rows": True, "require_model_sha256": True,
    "require_measurement_ids": True,
    "require_treatment_build_identity": True,
    "require_original_bench_artifacts": True,
    "strict_all_original_records": True,
    "per_execution_measurement_identity": True,
    "plan_treatment_values_enforced": True,
    "learning_keyed_measurement_set": True,
    "valid_losses_reserve_measurements": True,
    "malformed_audit_no_ranking_penalty": True,
    "plan_flags_execution_evidence": True,
    "controlled_workload_fields_required": True,
    "per_execution_learning_credit": True,
    "evidence_identity_includes_candidate_fields": True,
    "malformed_vocab_audit_only": True,
    "plan_flat_treatment_enforced": True,
    "unplanned_treatment_contradiction_enforced": True,
    "corrupted_audit_record_raises": True,
    "historical_migration_learning_preserved": True,
    "historical_outcome_evidence_bound": True,
    "historical_assertion_no_reward": True,
    "alias_migration_identity_bound": True,
    "fresh_execution_performance_credit": True,
    "concurrent_commit_locking": True,
    "migration_complete_5_6_7_8_9": True,
    "transactional_learning_events": True,
    "durable_learning_cursor": True,
    "unified_brain_ledger_lock": True,
    "migrated_alias_identity": True,
    "samples_ns_fresh_credit": True,
    "noise_rejected_learning_failure": True,
    "historical_provenance_required": True,
    "execution_evidence_binding": True,
    "observed_treatment_flags_required": True,
    "prompt_identity_binding": True,
    "migration_round5_success_round6_audit": True,
    "atomic_schema_migration": True,
    "durable_schema_version": True,
    "version_independent_experiment_identity": True,
    "canonical_db_lock_identity": True,
    "export_lock_protection": True,
    "relational_corruption_strict": True,
    "prompt_token_hash_required": True,
    "correctness_artifact_identity_separate": True,
    "brain_learn_alias_truthful": True,
    "learning_attribution_persisted": True,
    "round6_audit_migration": True,
    "migration_path_independent_learning": True,
    "round6_audit_reservation": True,
    "genuine_migrated_retry_complete_identity": True,
    "correctness_measurement_identity": True,
    "token_list_consistency": True,
    "hardlinked_db_lock_identity": True,
    "schema_version_after_open_guard": True,
    "provenance_outcome_binding": True,
    "credited_identities_persisted": True,
    }),
    "gas-giant-verification/12": MappingProxyType({
        "version": "gas-giant-verification/12",
        "atol": 1e-4, "rtol": 1e-3, "require_argmax": True,
        "min_gain": 0.01, "noise_margin": 0.0,
        "min_samples_per_arm": 3,
        "require_bench_rows": True, "require_model_sha256": True,
        "require_measurement_ids": True,
        "require_treatment_build_identity": True,
        "require_original_bench_artifacts": True,
        "strict_all_original_records": True,
        "per_execution_measurement_identity": True,
        "plan_treatment_values_enforced": True,
        "learning_keyed_measurement_set": True,
        "valid_losses_reserve_measurements": True,
        "malformed_audit_no_ranking_penalty": True,
        "plan_flags_execution_evidence": True,
        "controlled_workload_fields_required": True,
        "per_execution_learning_credit": True,
        "evidence_identity_includes_candidate_fields": True,
        "malformed_vocab_audit_only": True,
        "plan_flat_treatment_enforced": True,
        "unplanned_treatment_contradiction_enforced": True,
        "corrupted_audit_record_raises": True,
        "historical_migration_learning_preserved": True,
        "historical_outcome_evidence_bound": True,
        "historical_assertion_no_reward": True,
        "alias_migration_identity_bound": True,
        "fresh_execution_performance_credit": True,
        "concurrent_commit_locking": True,
        "migration_complete_5_6_7_8_9": True,
        "transactional_learning_events": True,
        "durable_learning_cursor": True,
        "unified_brain_ledger_lock": True,
        "migrated_alias_identity": True,
        "samples_ns_fresh_credit": True,
        "noise_rejected_learning_failure": True,
        "historical_provenance_required": True,
        "execution_evidence_binding": True,
        "observed_treatment_flags_required": True,
        "prompt_identity_binding": True,
        "migration_round5_success_round6_audit": True,
        "atomic_schema_migration": True,
        "durable_schema_version": True,
        "version_independent_experiment_identity": True,
        "canonical_db_lock_identity": True,
        "export_lock_protection": True,
        "relational_corruption_strict": True,
        "prompt_token_hash_required": True,
        "correctness_artifact_identity_separate": True,
        "brain_learn_alias_truthful": True,
        "learning_attribution_persisted": True,
        "round6_audit_migration": True,
    }),
    "gas-giant-verification/11": MappingProxyType({
        "version": "gas-giant-verification/11",
        "atol": 1e-4, "rtol": 1e-3, "require_argmax": True,
        "min_gain": 0.01, "noise_margin": 0.0,
        "min_samples_per_arm": 3,
        "require_bench_rows": True, "require_model_sha256": True,
        "require_measurement_ids": True,
        "require_treatment_build_identity": True,
        "require_original_bench_artifacts": True,
        "strict_all_original_records": True,
        "per_execution_measurement_identity": True,
        "plan_treatment_values_enforced": True,
        "learning_keyed_measurement_set": True,
        "valid_losses_reserve_measurements": True,
        "malformed_audit_no_ranking_penalty": True,
        "plan_flags_execution_evidence": True,
        "controlled_workload_fields_required": True,
        "per_execution_learning_credit": True,
        "evidence_identity_includes_candidate_fields": True,
        "malformed_vocab_audit_only": True,
        "plan_flat_treatment_enforced": True,
        "unplanned_treatment_contradiction_enforced": True,
        "corrupted_audit_record_raises": True,
        "historical_migration_learning_preserved": True,
        "historical_outcome_evidence_bound": True,
        "historical_assertion_no_reward": True,
        "alias_migration_identity_bound": True,
        "fresh_execution_performance_credit": True,
        "concurrent_commit_locking": True,
        "migration_complete_5_6_7_8_9": True,
        "transactional_learning_events": True,
        "durable_learning_cursor": True,
        "unified_brain_ledger_lock": True,
        "migrated_alias_identity": True,
        "samples_ns_fresh_credit": True,
        "noise_rejected_learning_failure": True,
        "historical_provenance_required": True,
        "execution_evidence_binding": True,
        "observed_treatment_flags_required": True,
        "prompt_identity_binding": True,
        "migration_round5_success_round6_audit": True,
    }),
    "gas-giant-verification/10": MappingProxyType({
        "version": "gas-giant-verification/10",
        "atol": 1e-4, "rtol": 1e-3, "require_argmax": True,
        "min_gain": 0.01, "noise_margin": 0.0,
        "min_samples_per_arm": 3,
        "require_bench_rows": True, "require_model_sha256": True,
        "require_measurement_ids": True,
        "require_treatment_build_identity": True,
        "require_original_bench_artifacts": True,
        "strict_all_original_records": True,
        "per_execution_measurement_identity": True,
        "plan_treatment_values_enforced": True,
        "learning_keyed_measurement_set": True,
        "valid_losses_reserve_measurements": True,
        "malformed_audit_no_ranking_penalty": True,
        "plan_flags_execution_evidence": True,
        "controlled_workload_fields_required": True,
        "per_execution_learning_credit": True,
        "evidence_identity_includes_candidate_fields": True,
        "malformed_vocab_audit_only": True,
        "plan_flat_treatment_enforced": True,
        "unplanned_treatment_contradiction_enforced": True,
        "corrupted_audit_record_raises": True,
        "historical_migration_learning_preserved": True,
        "historical_outcome_evidence_bound": True,
        "historical_assertion_no_reward": True,
        "alias_migration_identity_bound": True,
        "fresh_execution_performance_credit": True,
        "concurrent_commit_locking": True,
        "migration_complete_5_6_7_8_9": True,
    }),
    "gas-giant-verification/9": MappingProxyType({
        "version": "gas-giant-verification/9",
        "atol": 1e-4, "rtol": 1e-3, "require_argmax": True,
        "min_gain": 0.01, "noise_margin": 0.0,
        "min_samples_per_arm": 3,
        "require_bench_rows": True, "require_model_sha256": True,
        "require_measurement_ids": True,
        "require_treatment_build_identity": True,
        "require_original_bench_artifacts": True,
        "strict_all_original_records": True,
        "per_execution_measurement_identity": True,
        "plan_treatment_values_enforced": True,
        "learning_keyed_measurement_set": True,
        "valid_losses_reserve_measurements": True,
        "malformed_audit_no_ranking_penalty": True,
        "plan_flags_execution_evidence": True,
        "controlled_workload_fields_required": True,
        "per_execution_learning_credit": True,
        "evidence_identity_includes_candidate_fields": True,
        "malformed_vocab_audit_only": True,
        "plan_flat_treatment_enforced": True,
        "unplanned_treatment_contradiction_enforced": True,
        "corrupted_audit_record_raises": True,
        "historical_migration_learning_preserved": True,
    }),
    "gas-giant-verification/8": MappingProxyType({
        "version": "gas-giant-verification/8",
        "atol": 1e-4, "rtol": 1e-3, "require_argmax": True,
        "min_gain": 0.01, "noise_margin": 0.0,
        "min_samples_per_arm": 3,
        "require_bench_rows": True, "require_model_sha256": True,
        "require_measurement_ids": True,
        "require_treatment_build_identity": True,
        "require_original_bench_artifacts": True,
        "strict_all_original_records": True,
        "per_execution_measurement_identity": True,
        "plan_treatment_values_enforced": True,
        "learning_keyed_measurement_set": True,
        "valid_losses_reserve_measurements": True,
        "malformed_audit_no_ranking_penalty": True,
        "plan_flags_execution_evidence": True,
        "controlled_workload_fields_required": True,
    }),
    "gas-giant-verification/7": MappingProxyType({
        "version": "gas-giant-verification/7",
        "atol": 1e-4, "rtol": 1e-3, "require_argmax": True,
        "min_gain": 0.01, "noise_margin": 0.0,
        "min_samples_per_arm": 3,
        "require_bench_rows": True, "require_model_sha256": True,
        "require_measurement_ids": True,
        "require_treatment_build_identity": True,
        "require_original_bench_artifacts": True,
        "strict_all_original_records": True,
        "per_execution_measurement_identity": True,
        "plan_treatment_values_enforced": True,
        "rejected_experiments_reserve_measurements": False,
    }),
    "gas-giant-verification/5": MappingProxyType({
        "version": "gas-giant-verification/5",
        "atol": 1e-4, "rtol": 1e-3, "require_argmax": True,
        "min_gain": 0.01, "noise_margin": 0.0,
        "min_samples_per_arm": 3,
        "require_bench_rows": True, "require_model_sha256": True,
    }),
    "gas-giant-verification/6": MappingProxyType({
        "version": "gas-giant-verification/6",
        "atol": 1e-4, "rtol": 1e-3, "require_argmax": True,
        "min_gain": 0.01, "noise_margin": 0.0,
        "min_samples_per_arm": 3,
        "require_bench_rows": True, "require_model_sha256": True,
        "require_measurement_ids": True,
        "require_treatment_build_identity": True,
        "require_original_bench_artifacts": True,
    }),
}
def _policy_for_version(version):
    if version == VERIFICATION_POLICY["version"]:
        return VERIFICATION_POLICY
    policy = _PRIOR_POLICIES.get(version)
    if policy is None:
        raise ValueError(f"unknown verification policy {version!r}")
    return policy
def _policy_is_current(policy):
    return policy["version"] == VERIFICATION_POLICY["version"]
def verification_policy_fingerprint(policy=None) -> str:
    policy = VERIFICATION_POLICY if policy is None else policy
    canon = json.dumps(_canonical(policy), sort_keys=True,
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
            raise ValueError(f"{what} would overwrite its input/lock: {dest}")

def _canonical_db_path(path):
    """Canonical DB identity: symlinks (file or parent) name the
    same database, so they must share one lock, one signature and
    one ledger. Resolving only the lock key left a symlinked DB
    with a second lock -- two writers, no serialization."""
    return Path(path).expanduser().resolve()

def _reject_export_dest(dest, sources, what="export"):
    """Export may never replace the DB, its WAL/SHM/journal, or
    any lock file: replacing a .lock destroys lock identity (the
    next opener locks a different inode and writers race)."""
    dest = Path(dest)
    if dest.name.endswith(".lock"):
        raise ValueError(f"{what} would replace a lock file: {dest}")
    lock_sources = []
    for src in sources:
        if src is not None:
            lock_sources.append(_unified_lock_path(src))
            lock_sources.append(Path(str(src) + ".lock"))
            lock_sources.append(Path(str(src) + ".brain.lock"))
            lock_sources.append(Path(str(src) + ".ledger.lock"))
    _reject_overwrite(dest, list(sources) + lock_sources, what)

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


_LOCK_REGISTRY = {}
_LOCK_GUARD = threading.Lock()
_LOCK_LOCAL = threading.local()

def _db_path_from_lock(path):
    text = str(path)
    for suffix in (".brain.lock", ".ledger.lock", ".lock"):
        if text.endswith(suffix):
            text = text[:-len(suffix)]
            break
    return _canonical_db_path(text)

def _unified_lock_path(path):
    """One lock for brain AND ledger on the same DB, with identity
    by inode: symlinked AND hardlinked DB paths name the same
    database and must share one lock. A hardlink resolves to a
    different pathname, so pathname-derived sidecars gave two
    writers two locks; the lock name is derived from the DB
    file's (device, inode) once it exists."""
    db = _db_path_from_lock(path)
    try:
        st = db.stat()
    except OSError:
        return Path(db.as_posix() + ".lock")
    return db.parent / f".gas-giant-{st.st_dev}-{st.st_ino}.lock"

@contextlib.contextmanager
def _file_lock(path):
    """Cross-process exclusive lock (flock), reentrant per thread,
    serializing a whole sync -> commit -> learn cycle across every
    brain and ledger object on the same DB (unified lock), however
    the DB is named -- real path, symlink, or hardlink. The DB
    file itself is also flocked: its inode is the one identity
    every name for it shares, including across directories and
    across the moment of first creation."""
    db = _db_path_from_lock(path)
    lock_path = _unified_lock_path(path)
    identities = {("path", str(lock_path.resolve())),
                  ("path", str(db.resolve()) + ".lock"),
                  ("db", str(db.resolve()))}
    try:
        st = db.stat()
        identities.add(("inode", st.st_dev, st.st_ino))
    except OSError:
        pass
    depths = getattr(_LOCK_LOCAL, "depths", None)
    if depths is None or getattr(_LOCK_LOCAL, "pid", None) != os.getpid():
        depths = {}
        _LOCK_LOCAL.depths = depths
        _LOCK_LOCAL.aliases = {}
        _LOCK_LOCAL.pid = os.getpid()
    aliases = _LOCK_LOCAL.aliases
    for key, held in list(aliases.items()):
        if depths.get(key) and held & identities:
            depths[key] += 1
            try: yield
            finally: depths[key] -= 1
            return
    inode_ids = [i for i in identities if i[0] == "inode"]
    key = inode_ids[0] if inode_ids else ("path", str(lock_path.resolve()))
    with _LOCK_GUARD:
        thread_lock = _LOCK_REGISTRY.setdefault(key, threading.Lock())
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    db.parent.mkdir(parents=True, exist_ok=True)
    with thread_lock:
        fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o644)
        db_fd = None
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            # Flock the DB inode itself (creating the empty file a
            # fresh SQLite DB starts as): hardlinks in other
            # directories share this lock even though their
            # sidecar lock names live elsewhere.
            db_fd = os.open(db, os.O_CREAT | os.O_RDWR, 0o644)
            fcntl.flock(db_fd, fcntl.LOCK_EX)
            try:
                st = os.fstat(db_fd)
                identities.add(("inode", st.st_dev, st.st_ino))
            except OSError:
                pass
            depths[key] = 1
            aliases[key] = set(identities)
            try: yield
            finally:
                depths[key] = 0
                aliases.pop(key, None)
        finally:
            if db_fd is not None:
                try: fcntl.flock(db_fd, fcntl.LOCK_UN)
                finally: os.close(db_fd)
            try: fcntl.flock(fd, fcntl.LOCK_UN)
            finally: os.close(fd)

def _core_experiment_identity(rec, *, migration=False) -> str:
    """Evidence identity excluding attempt/ts/state/note and all
    outcome/policy/historical annotations. Migration may rewrite
    annotations and outcome; it may never rewrite evidence. Two
    records with the same core are the same experiment (alias /
    retry / migrated canonical), whatever annotations they carry."""
    # Deep copy: migration normalization pops nested era fields
    # (logits stamps, samples_complete) and must never mutate the
    # caller's record dict.
    d = json.loads(json.dumps(
        rec.to_dict() if hasattr(rec, "to_dict") else dict(rec),
        allow_nan=False))
    for k in ("attempt_id", "ts", "state", "note", "decision",
              "measured_gain", "diagnostic_gain", "correctness_ok",
              "reason", "min_gain", "noise_margin", "policy_version",
              "policy_fingerprint", "evidence_fingerprint",
              "historical_policy_version", "historical_decision",
              "historical_measured_gain", "historical_diagnostic_gain",
              "historical_correctness_ok", "historical_reason",
              "historical_outcome_preserved"):
        d.pop(k, None)
    if migration:
        # Era-added declarations (plan, artifact hashes, stamped
        # correctness identity) may be absent in a genuine old
        # record; evidence itself may not differ.
        d.pop("plan", None)
        d.pop("bench_artifact_hashes", None)
        # Round-12 prompt_token_hash declaration + the workload
        # fingerprint derived from it: absent in era evidence,
        # present in a modern retry of the same experiment.
        d.pop("workload_fingerprint", None)
        if isinstance(d.get("workload"), dict):
            d["workload"].pop("prompt_token_hash", None)
            d["workload"].pop("prompt_tokens", None)
            for _gk in ("generated_tokens", "output_tokens",
                        "completion_tokens", "generated_token_hash",
                        "output_token_hash", "completion_token_hash"):
                d["workload"].pop(_gk, None)
        if isinstance(d.get("bench_rows"), dict):
            for _row in d["bench_rows"].values():
                if isinstance(_row, dict):
                    _row.pop("samples_complete", None)
                    _row.pop("workload_fingerprint", None)
                    for _gk in ("generated_tokens", "output_tokens",
                                "completion_tokens",
                                "generated_token_hash",
                                "output_token_hash",
                                "completion_token_hash"):
                        _row.pop(_gk, None)
                    if isinstance(_row.get("workload"), dict):
                        _row["workload"].pop("prompt_token_hash", None)
                        _row["workload"].pop("prompt_tokens", None)
                        for _gk in ("generated_tokens",
                                    "output_tokens",
                                    "completion_tokens",
                                    "generated_token_hash",
                                    "output_token_hash",
                                    "completion_token_hash"):
                            _row["workload"].pop(_gk, None)
                    for _rec in _row.get("records") or []:
                        if isinstance(_rec, dict):
                            _rec.pop("prompt_token_hash", None)
                            _rec.pop("prompt_tokens", None)
                            for _gk in ("generated_tokens",
                                        "output_tokens",
                                        "completion_tokens",
                                        "generated_token_hash",
                                        "output_token_hash",
                                        "completion_token_hash"):
                                _rec.pop(_gk, None)
                    if isinstance(_row.get("record"), dict):
                        _row["record"].pop("prompt_token_hash", None)
                        _row["record"].pop("prompt_tokens", None)
                        for _gk in ("generated_tokens",
                                    "output_tokens",
                                    "completion_tokens",
                                    "generated_token_hash",
                                    "output_token_hash",
                                    "completion_token_hash"):
                            _row["record"].pop(_gk, None)
        if isinstance(d.get("logits"), dict):
            for k in ("model_sha256", "seed", "prompt_sha256",
                      "prompt_id", "prompt_token_hash",
                      "workload_fingerprint",
                      "baseline_build_commit", "candidate_build_commit",
                      "baseline_executable_sha256",
                      "candidate_executable_sha256",
                      "correctness_identity"):
                d["logits"].pop(k, None)
    return json.dumps(d, sort_keys=True, separators=(",", ":"),
                      allow_nan=False)

def _version_independent_identity(rec) -> str:
    """Experiment identity independent of verification-policy
    version: evidence only, era-added declarations (plan, artifact
    hashes, correctness stamps, samples_complete) normalized away.
    A retry submitted under a newer policy resolves to the migrated
    canonical record; annotations/outcome/policy never move it."""
    return _core_experiment_identity(rec, migration=True)

def _record_dict(rec):
    return json.loads(json.dumps(
        rec.to_dict() if hasattr(rec, "to_dict") else dict(rec),
        allow_nan=False))

def _invariant_experiment_identity(rec) -> str:
    """Invariant evidence identity for a genuine migrated retry
    carrying COMPLETE modern identity declarations against an era
    record that could not carry them. Identity/completeness
    declarations (plan, artifact hashes, prompt-token hash,
    measurement IDs, correctness stamps/identity, bench summary
    derivations, build identity, vocab/controlled declarations)
    are normalized away here and checked separately in
    _era_declarations: absent-vs-complete resolves, explicit
    contradiction on both sides never does. Substantive evidence
    -- candidate declaration, workload, treatment substance,
    bench originals, timing samples, logits artifacts -- must
    match exactly."""
    d = _record_dict(rec)
    for k in ("attempt_id", "ts", "state", "note", "decision",
              "measured_gain", "diagnostic_gain", "correctness_ok",
              "reason", "min_gain", "noise_margin", "policy_version",
              "policy_fingerprint", "evidence_fingerprint",
              "historical_policy_version", "historical_decision",
              "historical_measured_gain", "historical_diagnostic_gain",
              "historical_correctness_ok", "historical_reason",
              "historical_outcome_preserved", "plan",
              "bench_artifact_hashes", "workload_fingerprint",
              "treatment_fingerprint", "logits_artifacts"):
        d.pop(k, None)
    w = d.get("workload")
    if isinstance(w, dict):
        for k in ("prompt_token_hash", "prompt_tokens", "n_vocab",
                  "vocab_size", "vocab", "n_vocab_size", "n_depth",
                  "use_mmap", "mmap", "flash_attn",
                  "generated_tokens", "output_tokens",
                  "completion_tokens", "generated_token_hash",
                  "output_token_hash", "completion_token_hash"):
            w.pop(k, None)
    t = d.get("treatment")
    if isinstance(t, dict):
        for arm in ("baseline", "candidate"):
            t.pop(f"{arm}_build_commit", None)
            t.pop(f"{arm}_executable_sha256", None)
            nested = t.get(arm)
            if isinstance(nested, dict):
                nested.pop("build_commit", None)
                nested.pop("executable_sha256", None)
                if not nested:
                    t.pop(arm, None)
    rows = d.get("bench_rows")
    if isinstance(rows, dict):
        for arm, row in list(rows.items()):
            if not isinstance(row, dict):
                continue
            records = row.get("records")
            if isinstance(records, list) and records:
                norm_records = []
                for rec_d in records:
                    if not isinstance(rec_d, dict):
                        norm_records.append(rec_d)
                        continue
                    body = dict(rec_d)
                    for k in (*_MEASUREMENT_ID_KEYS, "measurement_ids",
                              "prompt_token_hash", "prompt_tokens",
                              "generated_tokens", "output_tokens",
                              "completion_tokens",
                              "generated_token_hash",
                              "output_token_hash",
                              "completion_token_hash",
                              "build_commit", "executable_sha256",
                              "n_vocab", "vocab_size", "vocab",
                              "n_vocab_size", "n_depth", "use_mmap",
                              "mmap", "flash_attn"):
                        body.pop(k, None)
                    norm_records.append(body)
                rows[arm] = {"records": norm_records}
            else:
                # No originals in this era: summary samples are
                # the evidence; derivations/declarations are not.
                rows[arm] = {
                    k: row.get(k) for k in
                    ("samples_ts", "samples", "reps")
                    if row.get(k) is not None}
    logits = d.get("logits")
    if isinstance(logits, dict):
        for k in ("reason", "model_sha256", "seed", "prompt_sha256",
                  "prompt_id", "prompt_token_hash",
                  "workload_fingerprint", "baseline_build_commit",
                  "candidate_build_commit",
                  "baseline_executable_sha256",
                  "candidate_executable_sha256",
                  "correctness_identity"):
            logits.pop(k, None)
    return json.dumps(d, sort_keys=True, separators=(",", ":"),
                      allow_nan=False)

def _era_declarations(rec):
    """Explicit identity/completeness declarations a record
    carries. Absent-vs-complete is a genuine migrated retry;
    contradictory explicit declarations on both sides are
    different evidence."""
    d = _record_dict(rec)
    era = {}
    def put(key, value):
        if value is not None:
            era[key] = value
    if d.get("plan") is not None:
        plan = json.loads(json.dumps(d["plan"]))
        if isinstance(plan.get("workload"), dict):
            put("plan:generated_token_hash",
                _generated_token_identity(plan["workload"]))
            for k in ("prompt_token_hash", "prompt_tokens",
                      "n_vocab", "vocab_size", "vocab",
                      "n_vocab_size", "n_depth", "use_mmap",
                      "mmap", "flash_attn",
                      "generated_tokens", "output_tokens",
                      "completion_tokens", "generated_token_hash",
                      "output_token_hash", "completion_token_hash"):
                plan["workload"].pop(k, None)
        for arm in ("baseline_treatment", "candidate_treatment"):
            nested = plan.get(arm)
            if isinstance(nested, dict):
                for k in ("build_commit", "executable_sha256"):
                    put(f"plan:{arm}:{k}", nested.pop(k, None))
        era["plan"] = plan
    w = d.get("workload") or {}
    if isinstance(w, dict):
        _sha, _pid, _th = _prompt_identity(w)
        put("workload:prompt_token_hash", _th)
        put("workload:prompt_sha256", _sha)
        put("workload:prompt_id", _pid)
        put("workload:generated_token_hash",
            _generated_token_identity(w))
        for k in ("n_vocab", "vocab_size", "vocab", "n_vocab_size",
                  "n_depth", "use_mmap", "flash_attn"):
            put(f"workload:{k}", w.get(k))
    t = d.get("treatment") or {}
    if isinstance(t, dict):
        for arm in ("baseline", "candidate"):
            commit, exe = _arm_build_identity(t, arm)
            put(f"treatment:{arm}:build_commit", commit)
            put(f"treatment:{arm}:executable_sha256",
                str(exe).lower() if isinstance(exe, str) else exe)
    rows = d.get("bench_rows") or {}
    if isinstance(rows, dict):
        for arm, row in rows.items():
            if not isinstance(row, dict):
                continue
            for k in ("samples_complete", "declared_rows",
                      "measurement_count"):
                if k in row:
                    era[f"bench:{arm}:{k}"] = row[k]
            mids = _measurement_ids_of(row)
            if mids:
                era[f"bench:{arm}:measurement_ids"] = sorted(mids)
            put(f"bench:{arm}:generated_token_hash",
                _generated_token_identity(row))
            rw = row.get("workload") or {}
            if isinstance(rw, dict):
                _sha, _pid, _th = _prompt_identity(rw)
                put(f"bench:{arm}:prompt_token_hash", _th)
                put(f"bench:{arm}:workload:generated_token_hash",
                    _generated_token_identity(rw))
                for k in ("n_vocab", "n_depth", "use_mmap",
                          "flash_attn"):
                    put(f"bench:{arm}:workload:{k}", rw.get(k))
            records = row.get("records") or []
            # Per-execution ID->record mapping, in record order:
            # a sorted ID set cannot tell m-a on the fast record
            # from m-a swapped onto the slow one, and a migrated
            # retry with swapped IDs is different evidence.
            rec_mids, rec_hashes, rec_builds, rec_exes = [], [], [], []
            rec_gen = []
            for rec_d in records:
                if not isinstance(rec_d, dict):
                    rec_mids.append(None); rec_hashes.append(None)
                    rec_builds.append(None); rec_exes.append(None)
                    rec_gen.append(None)
                    continue
                rec_mids.append(_record_measurement_id(rec_d))
                _sha, _pid, _th = _prompt_identity(rec_d)
                rec_hashes.append(_th)
                rec_builds.append(rec_d.get("build_commit"))
                _exe = rec_d.get("executable_sha256")
                rec_exes.append(str(_exe).lower()
                                if isinstance(_exe, str) else _exe)
                rec_gen.append(_generated_token_identity(rec_d))
            if any(x is not None for x in rec_mids):
                era[f"bench:{arm}:record_measurement_ids"] = rec_mids
            if any(x is not None for x in rec_hashes):
                era[f"bench:{arm}:record_prompt_token_hashes"] = \
                    rec_hashes
            if any(x is not None for x in rec_builds):
                era[f"bench:{arm}:record_build_commits"] = rec_builds
            if any(x is not None for x in rec_exes):
                era[f"bench:{arm}:record_executable_sha256"] = rec_exes
            if any(x is not None for x in rec_gen):
                era[f"bench:{arm}:record_generated_token_hashes"] = \
                    rec_gen
    logits = d.get("logits") or {}
    if isinstance(logits, dict):
        for k in ("model_sha256", "seed", "prompt_sha256",
                  "prompt_id", "prompt_token_hash",
                  "baseline_build_commit", "candidate_build_commit",
                  "baseline_executable_sha256",
                  "candidate_executable_sha256"):
            put(f"logits:{k}", logits.get(k))
        ci = logits.get("correctness_identity")
        if isinstance(ci, dict):
            for k, v in ci.items():
                if k in ("workload_fingerprint",
                          "baseline_measurement_ids",
                          "candidate_measurement_ids"):
                    continue  # derived / era-added identity
                put(f"correctness_identity:{k}", v)
            for arm in ("baseline", "candidate"):
                mids = ci.get(f"{arm}_measurement_ids")
                if mids:
                    era[f"correctness_identity:{arm}_measurement_ids"] = \
                        sorted(str(x) for x in mids)
    return era

def _same_experiment(a, b) -> bool:
    """Same experiment across policy versions. Two native
    current-policy records must agree exactly. If either side is
    historical/prior-policy, invariant evidence must match and
    explicit era declarations must not contradict: a genuine
    migrated retry carrying complete modern identity resolves to
    the canonical record, while a corrected resubmission
    (samples_complete False -> True, a different plan, different
    measurement IDs, contradictory correctness stamps) is
    different evidence and must learn, never alias."""
    def _native_current(r):
        d = r.to_dict() if hasattr(r, "to_dict") else dict(r)
        return (d.get("policy_version") == VERIFICATION_POLICY["version"]
                and d.get("historical_policy_version") is None)
    if _native_current(a) and _native_current(b):
        return _core_experiment_identity(a) == _core_experiment_identity(b)
    if _invariant_experiment_identity(a) != \
            _invariant_experiment_identity(b):
        return False
    ea, eb = _era_declarations(a), _era_declarations(b)
    return all(ea[k] == eb[k] for k in set(ea) & set(eb))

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
        raw_sqlite = given if given.suffix in (".db", ".sqlite", ".sqlite3") \
            else Path(str(given) + ".db")
        # Canonical identity: symlinked DB/parent = same ledger,
        # same lock, same signature as the real path.
        self._sqlite_path = _canonical_db_path(raw_sqlite)
        self._sqlite = True
        self.area_gain = {}
        self.area_fail = {}
        self.area_correctness_fail = {}
        self.area_attempts = {}
        self._attempts = {}  # attempt_id -> identity_json (ts/state-free)
        self._evidence_seen = set()       # evidence fingerprints learned
        # Candidate executions already credited, by measurement
        # fingerprint: overlapping sets earn credit only for the
        # executions not seen before (per-execution credit).
        self._candidate_executions_credited = set()
        self._measurement_seen = {}       # measurement_id -> measurement fp
        self._ledger_signature = None
        self._learning_cursor = 0  # durable learning_events seq consumed
        self._attempt_core = {}    # attempt_id -> core evidence identity
        self._lock = threading.RLock()
        self._lock_depth = 0
        self._schema_ready = False
        with self._locked():
            self._replay()
        self._schema_ready = True

    def _ledger(self):
        # A schema version changed after this brain opened the DB
        # is corruption: constructing a fresh ledger would
        # otherwise "migrate" (launder) the tampered version back.
        if getattr(self, "_schema_ready", False) and \
                self._sqlite_path.exists():
            con = sqlite3.connect(self._sqlite_path, timeout=30.0)
            try:
                version = con.execute(
                    "PRAGMA user_version").fetchone()[0]
            finally:
                con.close()
            if version != ExperimentLedger.SCHEMA_VERSION:
                raise ValueError(
                    f"ledger schema version {version!r} changed "
                    f"after open (expected "
                    f"{ExperimentLedger.SCHEMA_VERSION}; relational "
                    "corruption, not a migration)")
        return ExperimentLedger(self._sqlite_path)

    @contextlib.contextmanager
    def _locked(self):
        """Serialize this brain (threads) and every brain/ledger
        user of the same DB (processes) for a full sync/commit/
        learn cycle, so live state always agrees with replay even
        under concurrent commits. Reentrant per instance."""
        if getattr(self, "_lock", None) is None:
            self._lock = threading.RLock()
            self._lock_depth = 0
        if getattr(self, "_sqlite_path", None) is None:
            yield
            return
        with self._lock:
            if self._lock_depth:
                self._lock_depth += 1
                try: yield
                finally: self._lock_depth -= 1
            else:
                with _file_lock(Path(str(self._sqlite_path)
                                     + ".brain.lock")):
                    self._lock_depth = 1
                    try: yield
                    finally: self._lock_depth = 0

    # -- replay: only records read back from SQLite (raw logits
    # recomputed from the artifact store) teach
    def _replay(self):
        self._sync_from_ledger(force=True)

    def _signature(self):
        # Content hash, not mtime/counts: an external commit, a
        # migration rewrite, or a tampered audit row must all be
        # visible to a live brain exactly as to a fresh replay.
        if not self._sqlite_path.exists():
            return None
        h = hashlib.sha256()
        for suffix in ("", "-wal"):
            path = Path(str(self._sqlite_path) + suffix)
            if path.exists():
                h.update(path.read_bytes())
            h.update(b"\0")
        return h.hexdigest()

    def _snapshot(self):
        import copy as _copy
        return _copy.deepcopy((
            self.area_gain, self.area_fail, self.area_correctness_fail,
            self.area_attempts, self._attempts, self._attempt_core,
            self._evidence_seen, self._candidate_executions_credited,
            self._measurement_seen, self._ledger_signature,
            self._learning_cursor))

    def _restore(self, snap):
        (self.area_gain, self.area_fail, self.area_correctness_fail,
         self.area_attempts, self._attempts, self._attempt_core,
         self._evidence_seen, self._candidate_executions_credited,
         self._measurement_seen, self._ledger_signature,
         self._learning_cursor) = snap

    def _remember(self, rec, identity):
        self._attempts[rec.attempt_id] = identity
        self._attempt_core[rec.attempt_id] = \
            _version_independent_identity(rec)

    def _sync_from_ledger(self, force=False):
        """Live state must agree with replay: records committed by
        another brain/ledger since this brain was created are learned
        in insertion order before any new learning or scoring.
        Transactional: learning events are durable rows committed
        in the same DB transaction as their record; this brain
        consumes them by cursor, advancing only after each event
        applies, and any failure restores the exact pre-sync state
        (no partial learning, cursor unmoved)."""
        if getattr(self, "_sqlite_path", None) is None or \
                not self._sqlite_path.exists():
            return
        signature = self._signature()
        if not force and signature == self._ledger_signature:
            return
        snap = self._snapshot()
        try:
            for _attempt in range(4):
                before = self._signature()
                recs, events = self._ledger()._records_and_events()
                by_id = {r.attempt_id: r for r in recs}
                # every known attempt must still name the same
                # evidence; annotation-only migration updates the
                # stored identity without relearning
                for rec in recs:
                    if rec.attempt_id in self._attempts:
                        self._learn_committed(rec, replay=True)
                for event in events:
                    if event["seq"] <= self._learning_cursor:
                        continue
                    rec = by_id.get(event["attempt_id"])
                    if rec is None:
                        raise ValueError(
                            "learning event names missing record "
                            f"{event['attempt_id']!r} (relational)")
                    self._learn_committed(rec, replay=True)
                    self._learning_cursor = event["seq"]
                after = self._signature()
                if after == before:
                    self._ledger_signature = after
                    return
            raise ValueError("ledger changed repeatedly during sync; "
                             "learning not applied")
        except BaseException:
            self._restore(snap)
            raise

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
            if self._attempt_core.get(rec.attempt_id) == \
                    _version_independent_identity(rec):
                # annotation-only change (migration): same evidence,
                # updated identity, never relearned
                self._remember(rec, identity)
                return False
            raise ValueError(f"attempt_id {rec.attempt_id!r} already "
                             "committed with different evidence")
        # Normalized measurement identity is separate from experiment
        # identity: a measurement (one original bench execution) may
        # be reused across experiments -- baseline reuse comparing
        # several candidates is legitimate -- iff the normalized ID
        # still names the identical original record. The same ID
        # naming a different record is corrupt. REJECTED experiments
        # (decision revert) reserve nothing: their measurement IDs
        # remain free for a later accepted experiment.
        measurements = _measurement_fingerprints(rec.bench_rows)
        correctness_bindings = _correctness_measurement_bindings(rec)
        prompt_bindings = _measurement_prompt_bindings(rec)
        # Attribution is the single shared computation: the ledger
        # persists exactly this in the durable learning event.
        attr, candidate_executions, _new = _learning_attribution(
            rec, self._candidate_executions_credited,
            self._evidence_seen)
        if attr["duplicate_evidence"]:
            self._remember(rec, identity)
            return False
        reserves = attr["reserves_measurements"]
        if reserves:
            for m, mfp in measurements.items():
                seen = self._measurement_seen.get(m)
                want = (mfp, correctness_bindings.get(m),
                        prompt_bindings.get(m))
                if seen is not None and (
                        seen[0] != want[0] or seen[1] != want[1]
                        or _prompt_bindings_conflict(seen[2], want[2])):
                    raise ValueError(
                        f"measurement_id {m!r} already used for a "
                        "different measurement record, conflicting "
                        "correctness artifact, or a different prompt "
                        "identity (global reuse; prompt reassignment "
                        "is not baseline reuse)")
        # compute before mutating, so a bad record changes nothing
        key = (rec.area, rec.gain_kind)
        gain_entry = None
        if attr["gain_weight"]:
            s_, n = self.area_gain.get(key, [0.0, 0.0])
            total = s_ + attr["gain"]
            if not math.isfinite(total):
                raise ValueError("derived gain sum is not finite")
            gain_entry = [total, n + attr["gain_weight"]]
        self._remember(rec, identity)
        self._evidence_seen.add(rec.evidence_fingerprint)
        if attr["consume_credit"]:
            self._candidate_executions_credited |= candidate_executions
        if reserves:
            for m, mfp in measurements.items():
                _seen = self._measurement_seen.get(m)
                _pfp = prompt_bindings.get(m)
                if _pfp is None and _seen is not None:
                    _pfp = _seen[2]  # supplemented binding persists
                self._measurement_seen[m] = (
                    mfp, correctness_bindings.get(m), _pfp)
        if attr["attempts"]:
            self.area_attempts[key] = \
                self.area_attempts.get(key, 0.0) + attr["attempts"]
        if gain_entry is not None:
            self.area_gain[key] = gain_entry
        if attr["failure"]:
            self.area_fail[key] = \
                self.area_fail.get(key, 0.0) + attr["failure"]
        if attr["correctness_failure"]:
            self.area_correctness_fail[key] = \
                self.area_correctness_fail.get(key, 0.0) + \
                attr["correctness_failure"]
        # Audit/unknown records are remembered with no ranking
        # effect and no credit consumed (attribution attempts=0);
        # a fully reused measurement set likewise learns nothing.
        return bool(attr["attempts"] or not attr["ranking_eligible"]
                    or attr["audit_only"])

    def _learn_locked(self, attempt_id) -> bool:
        """Learn ONLY by committed attempt ID, read back from the
        SQLite ledger (raw logits recomputed from artifacts). Passing
        a record object/dict — e.g. a serialized verified record with
        its state flipped to "committed" — is rejected: if it is not
        in the ledger, it does not teach."""
        if not isinstance(attempt_id, str) or not attempt_id:
            raise ValueError("brain learns only by committed attempt ID "
                             "read back from the SQLite ledger; record "
                             "objects and serialized state are not accepted")
        attempts_before = set(self._attempts)
        cursor_before = self._learning_cursor
        self._sync_from_ledger()
        rec = self._ledger().get(attempt_id)
        if rec is None:
            raise ValueError(f"attempt_id {attempt_id!r} is not committed "
                             "in the SQLite ledger")
        # Truthful alias semantics: an alias has no learning event
        # of its own. learn(alias) is True only if THIS call applied
        # the canonical record's learning (external commit synced
        # now); if the canonical attempt was already learned, it is
        # a no-op retry and returns False -- never a phantom learn.
        if rec.attempt_id in attempts_before:
            return False
        learned_now = rec.attempt_id in self._attempts and \
            rec.attempt_id not in attempts_before
        if not learned_now:
            self._learn_committed(rec)
            learned_now = rec.attempt_id in self._attempts
        return bool(learned_now or
                    self._learning_cursor != cursor_before and
                    rec.attempt_id not in attempts_before)

    def _submit_locked(self, draft) -> "VerifiedExperiment":
        """Draft -> verify -> commit to SQLite -> read back by attempt
        ID (recomputing raw logits) -> learn from the read-back record.
        Retry of the same attempt/evidence is idempotent."""
        if not isinstance(draft, ExperimentDraft):
            raise ValueError("submit requires an ExperimentDraft carrying "
                             "evidence; asserted decision/gain is not accepted")
        self._sync_from_ledger()
        verified = ExperimentVerifier().verify(draft)
        committed = self._ledger().append(verified)
        read_back = self._ledger().get(committed.attempt_id)
        if read_back is None or not _same_experiment(read_back, committed):
            raise ValueError("committed record failed read-back verification")
        # consume the durable learning event committed with the
        # record (cursor advances only on successful application)
        self._sync_from_ledger(force=True)
        return read_back

    def _record_locked(self, item, **kw):
        """Pipeline entry point: an ExperimentDraft (verify, commit,
        read back, learn), a committed attempt ID (read back, learn),
        or a VerifiedExperiment whose attempt ID + identity must match
        the ledger row (the ledger copy is what learns)."""
        if kw:
            raise ValueError("asserted outcomes are not accepted "
                             f"({sorted(kw)}); submit an ExperimentDraft "
                             "carrying logits + timing-sample evidence")
        if isinstance(item, ExperimentDraft):
            return self._submit_locked(item)
        if isinstance(item, str):
            self._learn_locked(item)
            return self._ledger().get(item)
        if isinstance(item, VerifiedExperiment):
            self._sync_from_ledger()
            read_back = self._ledger().get(item.attempt_id)
            if read_back is None:
                raise ValueError(f"attempt_id {item.attempt_id!r} is not "
                                 "committed in the SQLite ledger; "
                                 "serialized state does not teach")
            if not _same_experiment(read_back, item):
                raise ValueError("record identity does not match the "
                                 "committed ledger row")
            self._sync_from_ledger(force=True)
            return read_back
        raise ValueError("record requires an ExperimentDraft or a committed "
                         "attempt ID")

    def _export_jsonl_locked(self, path) -> int:
        """Export committed records (with raw-logits artifacts embedded
        base64) from SQLite. Never overwrites the ledger/label."""
        dest = Path(path)
        sources = [self.ledger_path, self._sqlite_path,
                   Path(str(self._sqlite_path) + "-wal"),
                   Path(str(self._sqlite_path) + "-shm"),
                   Path(str(self._sqlite_path) + "-journal")]
        _reject_export_dest(dest, sources, "export_jsonl")
        self._sync_from_ledger()
        return self._ledger().export_jsonl(dest)

    def _fail_rate_locked(self, area, gain_kind="end_to_end_tok_s",
                  _sync=True) -> float:
        if _sync:
            self._sync_from_ledger()
        key = (area, gain_kind)
        attempts = self.area_attempts.get(key, 0)
        if attempts <= 0: return 0.0
        return min(1.0, max(0.0, self.area_fail.get(key, 0) / attempts))
    def _score_locked(self, c: Candidate, _sync=True) -> float:
        if _sync:
            self._sync_from_ledger()
        validate_candidate_fields(expected_gain=c.expected_gain, risk=c.risk,
                                  effort=c.effort, gain_kind=c.gain_kind,
                                  status=c.status)
        s_, n = self.area_gain.get((c.area, c.gain_kind), [0.0, 0])
        posterior = (s_ + 2 * float(c.expected_gain)) / (n + 2)
        if not math.isfinite(posterior):
            raise ValueError("derived posterior gain is not finite")
        denom = 0.2 + float(c.effort)
        return (posterior * (1 - float(c.risk)) / denom
                - 0.05 * self._fail_rate_locked(c.area, c.gain_kind,
                                        _sync=False) / denom)
    def _rank_locked(self, candidates=CATALOGUE):
        self._sync_from_ledger()
        return sorted(((self._score_locked(c, _sync=False), c)
                       for c in candidates),
                      key=lambda t: t[0], reverse=True)

    # Public entry points hold the cross-process lock for the whole
    # cycle; the _*_locked bodies assume it is held.
    def _transactional(self, fn, *args, **kw):
        snap = self._snapshot()
        try:
            return fn(*args, **kw)
        except BaseException:
            # DB commit may have succeeded; brain state rolls back
            # to the durable cursor, so the committed learning
            # event is consumed exactly once by the next sync.
            self._restore(snap)
            raise
    def learn(self, attempt_id) -> bool:
        with self._locked():
            return self._transactional(self._learn_locked, attempt_id)
    def submit(self, draft) -> "VerifiedExperiment":
        with self._locked():
            return self._transactional(self._submit_locked, draft)
    def record(self, item, **kw):
        with self._locked():
            return self._transactional(self._record_locked, item, **kw)
    def export_jsonl(self, path) -> int:
        with self._locked():
            return self._export_jsonl_locked(path)
    def fail_rate(self, area, gain_kind="end_to_end_tok_s",
                  _sync=True) -> float:
        if not _sync:
            return self._fail_rate_locked(area, gain_kind, _sync=False)
        with self._locked():
            return self._fail_rate_locked(area, gain_kind, _sync=True)
    def score(self, c: Candidate, _sync=True) -> float:
        if not _sync:
            return self._score_locked(c, _sync=False)
        with self._locked():
            return self._score_locked(c, _sync=True)
    def rank(self, candidates=CATALOGUE):
        with self._locked():
            return self._rank_locked(candidates)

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
_BENCH_INT_FIELDS = ("n_prompt", "n_gen", "n_vocab", "n_batch", "n_ubatch",
                     "n_threads", "n_threads_batch", "n_ctx", "n_gpu_layers",
                     "n_depth", "seed", "reps", "n_reps", "n_parallel",
                     "poll", "model_size", "model_n_params", "n_cpu_moe",
                     "main_gpu", "fit_target", "fit_min_ctx")
_BENCH_STR_FIELDS = ("model_filename", "model_type", "model_sha256",
                     "model_sha", "prompt_sha256", "prompt_hash",
                     "prompt_token_hash", "prompt_id",
                     "generated_token_hash", "output_token_hash",
                     "completion_token_hash", "type_k", "type_v",
                     "cpu_mask", "numa", "rpc", "split_mode", "load_mode",
                     "lazy_mode")
_BENCH_BOOL_FIELDS = ("use_mmap", "mmap", "use_mlock", "cpu_strict",
                      "no_kv_offload", "split_mode_none", "embeddings",
                      "no_op_offload", "no_host", "repack")
_BENCH_TREATMENT_INT = ("build_number",)
_BENCH_TREATMENT_STR = ("build_commit", "build_type", "backend",
                        "cpu_info", "gpu_info", "executable_sha256", "kernel")
# alias -> canonical; contradictory aliases poison the row
_BENCH_ALIASES = {"tok_s": "avg_ts", "samples": "samples_ts",
                  "threads": "n_threads", "model": "model_filename",
                  "sha256": "model_sha256", "ctx": "n_ctx",
                  "batch": "n_batch", "ubatch": "n_ubatch"}
# int fields that must be positive when present (zero = no work / invalid)
_BENCH_POSITIVE = {"n_vocab", "n_batch", "n_ubatch", "n_threads", "n_threads_batch",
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

_MEASUREMENT_ID_KEYS = ("measurement_id", "measurement_uuid", "run_id")

def _normalized_measurement_id(v):
    """Normalized measurement identity, separate from experiment
    identity: 1, "1", " 001 " are one measurement; empty/blank,
    bool, float, list/dict are not identities at all (None)."""
    if type(v) is int:
        return str(v)
    if isinstance(v, str):
        t = v.strip()
        if not t:
            return None
        body = t[1:] if t[:1] in "+-" else t
        if body.isdigit():
            return str(int(t))
        return t
    return None

def _record_measurement_id(record):
    """The one normalized identity of an original bench execution.
    Every identity key present must agree after normalization;
    a malformed/empty identity value poisons the record (None with
    _record_measurement_id_bad distinguishing absent from malformed
    is unnecessary: keep-grade evidence requires an ID either way)."""
    if not isinstance(record, dict):
        return None
    found = set()
    for k in _MEASUREMENT_ID_KEYS:
        if k in record and record[k] is not None:
            nid = _normalized_measurement_id(record[k])
            if nid is None:
                return None
            found.add(nid)
    if "measurement_ids" in record and record["measurement_ids"] is not None:
        ids = record["measurement_ids"]
        if not isinstance(ids, (list, tuple)) or not ids:
            return None
        for x in ids:
            nid = _normalized_measurement_id(x)
            if nid is None:
                return None
            found.add(nid)
    return found.pop() if len(found) == 1 else None

def _measurement_id_malformed(record):
    """True if any identity field is present but malformed/empty/
    contradictory (vs simply absent)."""
    if not isinstance(record, dict):
        return True
    present = [k for k in _MEASUREMENT_ID_KEYS
               if k in record and record[k] is not None]
    if "measurement_ids" in record and record["measurement_ids"] is not None:
        present.append("measurement_ids")
    return bool(present) and _record_measurement_id(record) is None

def _mean(vals): return sum(vals) / len(vals)
def _pstdev(vals):
    m = _mean(vals)
    return math.sqrt(sum((v - m) ** 2 for v in vals) / len(vals))
def _sstdev(vals):
    if len(vals) < 2: return 0.0
    m = _mean(vals)
    return math.sqrt(sum((v - m) ** 2 for v in vals) / (len(vals) - 1))


_TOKEN_LIST_FIELDS = {"prompt_tokens": "n_prompt",
                      "generated_tokens": "n_gen",
                      "output_tokens": "n_gen",
                      "completion_tokens": "n_gen"}

def _is_sha256(v):
    return isinstance(v, str) and len(v) == 64 and all(
        c in "0123456789abcdefABCDEF" for c in v)

def _valid_fingerprint(v):
    """A stored/declared fingerprint: sha256 hex, never the
    all-zero sentinel (zero is missing evidence wearing a
    fingerprint's clothes, and is never silently repaired)."""
    return _is_sha256(v) and set(v) != {"0"}

def _token_list_hash(toks):
    return hashlib.sha256(json.dumps(
        list(toks), separators=(",", ":")).encode()).hexdigest()

_GENERATED_LIST_FIELDS = ("generated_tokens", "output_tokens",
                          "completion_tokens")
_GENERATED_HASH_FIELDS = ("generated_token_hash", "output_token_hash",
                          "completion_token_hash")

def _generated_token_identity(d):
    """Generated-token sequence identity declared by a descriptor:
    sha256 of the token list, from any list/hash alias. None when
    undeclared; "contradictory" when aliases disagree or a hash
    is malformed/zero. Deterministic arms must agree on this."""
    if not isinstance(d, (dict, MappingProxyType)):
        return None
    d = _thaw(d)
    found = set()
    for f in _GENERATED_LIST_FIELDS:
        toks = d.get(f)
        if toks is None:
            continue
        if not isinstance(toks, (list, tuple)) or any(
                type(x) is not int or x < 0 for x in toks):
            return "contradictory"
        found.add(_token_list_hash(toks))
    for f in _GENERATED_HASH_FIELDS:
        h = d.get(f)
        if h is None:
            continue
        if not _valid_fingerprint(h):
            return "contradictory"
        found.add(h.lower())
    if len(found) > 1:
        return "contradictory"
    return found.pop() if found else None

def _token_list_problems(d, context=None):
    """Token lists are evidence, not decoration: a prompt token
    list whose length contradicts n_prompt, or any token id at or
    beyond n_vocab, is contradictory evidence. Context (the
    experiment workload) supplies n_prompt/n_gen/n_vocab when the
    descriptor carrying the list does not declare them itself.

    Every representation of the same phase must agree exactly:
    prompt_tokens vs token_ids, generated/output/completion
    tokens among themselves, and any declared token hash vs the
    list it names. An empty list is valid evidence exactly when
    its phase count is zero (decode-only / prefill-only); empty
    against a positive or undeclared count contradicts."""
    problems = []
    if not isinstance(d, (dict, MappingProxyType)):
        return problems
    d = _thaw(d)
    ctx = _thaw(context) if isinstance(
        context, (dict, MappingProxyType)) else {}
    vocab = None
    for src in (d, ctx):
        vals = [src[k] for k in _VOCAB_KEYS if k in src]
        if vals:
            if any(type(v) is not int or v <= 0 for v in vals) or \
                    len(set(vals)) != 1:
                problems.append("token list vocab aliases contradict")
            else:
                vocab = vals[0]
            break
    fields = dict(_TOKEN_LIST_FIELDS)
    fields["token_ids"] = "n_prompt"  # bare token_ids = prompt evidence
    valid = {}
    for field_name, count_field in fields.items():
        toks = d.get(field_name)
        if toks is None:
            continue
        declared = d.get(count_field, ctx.get(count_field))
        if not isinstance(toks, (list, tuple)) or any(
                type(x) is not int or x < 0 for x in toks):
            problems.append(f"{field_name} is not a valid token id list")
            continue
        if not toks and declared != 0:
            problems.append(
                f"{field_name} is empty but {count_field}={declared!r} "
                "is not zero (empty token list only on a zero phase)")
            continue
        valid[field_name] = list(toks)
        if type(declared) is int and len(toks) != declared:
            problems.append(
                f"{field_name} length {len(toks)} contradicts "
                f"{count_field}={declared}")
        if vocab is not None and any(x >= vocab for x in toks):
            problems.append(
                f"{field_name} contains token id >= n_vocab={vocab}")
    # conflicting representations of one phase
    for phase, names in (("prompt", ("prompt_tokens", "token_ids")),
                         ("generated", ("generated_tokens",
                                        "output_tokens",
                                        "completion_tokens"))):
        present = [(n, valid[n]) for n in names if n in valid]
        if len(present) > 1 and any(
                toks != present[0][1] for _n, toks in present[1:]):
            problems.append(
                f"{phase} token representations contradict: "
                + ", ".join(n for n, _t in present)
                + " name different token lists")
    # declared token hashes must hash the list they name, be
    # well-formed non-zero sha256 even with no list attached, and
    # agree across every alias of the same phase: a malformed or
    # conflicting generated_token_hash is contradictory evidence,
    # never decoration to ignore.
    for phase, hash_fields, names in (
            ("prompt", ("prompt_token_hash",),
             ("prompt_tokens", "token_ids")),
            ("generated", _GENERATED_HASH_FIELDS,
             _GENERATED_LIST_FIELDS)):
        declared = []
        for hash_field in hash_fields:
            declared_hash = d.get(hash_field)
            if declared_hash is None:
                continue
            if not _valid_fingerprint(declared_hash):
                problems.append(
                    f"{hash_field} is not a valid sha256 token hash "
                    "(malformed/zero token hash)")
                continue
            declared.append((hash_field, declared_hash.lower()))
        if len({h for _f, h in declared}) > 1:
            problems.append(
                f"{phase} token hash aliases contradict: "
                + ", ".join(f for f, _h in declared)
                + " name different token sequences")
        for hash_field, declared_hash in declared:
            for n in names:
                if n in valid:
                    if declared_hash != _token_list_hash(valid[n]):
                        problems.append(
                            f"{hash_field} contradicts {n} token list")
                    break
    return problems

def parse_llama_bench(text, *, strict=False) -> list[dict]:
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
    # strict=True is the all-record verification mode: EVERY input
    # record must survive parsing and grouping. A malformed original
    # can never be silently discarded while the rest keeps.
    if not isinstance(text, str) or not text.strip():
        if strict:
            raise ValueError("bench records missing (strict all-record)")
        return []
    try:
        data = json.loads(text, object_pairs_hook=_reject_duplicate_keys,
                          parse_constant=_reject_constant)
    except Exception as e:
        if strict:
            raise ValueError(f"bench records unparseable (strict): {e}")
        return []
    if isinstance(data, list):
        rows = data
    elif isinstance(data, dict) and isinstance(data.get("results"), list) \
            and set(data) <= {"results"}:
        rows = data["results"]
    else:
        if strict:
            raise ValueError("bench records shape invalid (strict)")
        return []
    if strict and not rows:
        raise ValueError("bench records empty (strict all-record)")
    # duplicate measurement IDs: same measurement counted twice is
    # corrupt evidence; every row carrying a duplicated ID is dropped
    _mid_seen, _mid_dup = {}, set()
    for r in rows:
        if isinstance(r, dict):
            nid = _record_measurement_id(r)
            if nid is not None:
                if nid in _mid_seen: _mid_dup.add(nid)
                _mid_seen[nid] = True
    groups, order = {}, []
    for r in rows:
        if isinstance(r, dict) and _record_measurement_id(r) in _mid_dup:
            continue
        if isinstance(r, dict) and _measurement_id_malformed(r):
            continue  # empty/malformed/contradictory identity poisons row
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
            if f in ("model_sha256", "model_sha", "prompt_sha256",
                     "prompt_hash", "prompt_token_hash",
                     "generated_token_hash", "output_token_hash",
                     "completion_token_hash") and \
                    not _valid_fingerprint(v):
                valid = False; break
            workload[f] = v.lower() if f.startswith(
                ("model_sha", "prompt_sha", "prompt_hash",
                 "prompt_token_hash", "generated_token_hash",
                 "output_token_hash", "completion_token_hash")) else v
        if not valid: continue
        # canonical hash alias: sha and sha256 are one identity
        if "model_sha" in workload:
            workload["model_sha256"] = workload.pop("model_sha")
        if "prompt_hash" in workload:
            if "prompt_sha256" in workload and \
                    workload["prompt_hash"] != workload["prompt_sha256"]:
                continue
            workload["prompt_sha256"] = workload.pop("prompt_hash")
        if _token_list_problems(r, workload):
            continue  # token list contradicts n_prompt/n_gen/n_vocab
        if r.get("prompt_tokens") is not None:
            _toks = r["prompt_tokens"]
            if not isinstance(_toks, list) or any(
                    type(x) is not int or x < 0 for x in _toks):
                continue
            _th = hashlib.sha256(json.dumps(
                _toks, separators=(",", ":")).encode()).hexdigest()
            if "prompt_token_hash" in workload and \
                    workload["prompt_token_hash"] != _th:
                continue
            workload["prompt_token_hash"] = _th
        _gen_id = _generated_token_identity(r)
        if _gen_id == "contradictory":
            continue
        if _gen_id is not None:
            for _hf in _GENERATED_HASH_FIELDS:
                workload.pop(_hf, None)
            workload["generated_token_hash"] = _gen_id
        if r.get("prompt") is not None:
            if not isinstance(r["prompt"], str) or not r["prompt"]:
                continue
            _ph = hashlib.sha256(r["prompt"].encode()).hexdigest()
            if "prompt_sha256" in workload and \
                    workload["prompt_sha256"] != _ph:
                continue
            workload["prompt_sha256"] = _ph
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
        if r.get("flags") is not None:
            v = r["flags"]
            if isinstance(v, str):
                if not v: continue
                treatment["flags"] = v
            elif (isinstance(v, list) and v
                    and all(isinstance(x, str) and x for x in v)):
                treatment["flags"] = list(v)
            else:
                continue
        if r.get("backends") is not None:
            v = r["backends"]
            if (not isinstance(v, list) or not v
                    or any(not isinstance(x, str) or not x for x in v)):
                continue
            treatment["backends"] = list(v)
        # samples_complete: a declaration, not decoration. Non-bool
        # poisons; False means the samples present are partial even
        # if a list is attached; True with no samples at all (checked
        # below, after ns derivation) is a contradiction.
        declared_complete = r.get("samples_complete")
        if declared_complete is not None and type(declared_complete) is not bool:
            continue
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
            if any(not math.isfinite(v) or v <= 0 or v > MAX_TOK_S
                   for v in derived_ts):
                continue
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
                if stddev is not None:
                    tol = max(0.01, 0.01 * max(_pstdev(samples),
                                               _sstdev(samples)))
                    if min(abs(float(stddev) - _pstdev(samples)),
                           abs(float(stddev) - _sstdev(samples))) > tol:
                        continue  # stddev_ts contradicts samples_ns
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
                elif _nf == "avg_ns":
                    # no samples_ns: avg_ns must still agree with avg_ts
                    implied_ts = 1e9 * ntok / v
                    if (not math.isfinite(implied_ts)
                            or implied_ts > MAX_TOK_S
                            or abs(float(tok_s) - implied_ts)
                            > max(0.01, 0.001 * implied_ts)):
                        valid = False; break
                else:
                    # stddev_ns alone: convert through avg_ns (declared
                    # or implied by avg_ts) and check vs stddev_ts;
                    # with no stddev_ts it must at least be plausible
                    avg_ns = r.get("avg_ns")
                    if type(avg_ns) is not int or avg_ns <= 0:
                        avg_ns = 1e9 * ntok / float(tok_s)
                    implied_sd_ts = float(tok_s) * v / avg_ns
                    if not math.isfinite(implied_sd_ts) \
                            or implied_sd_ts > MAX_TOK_S:
                        valid = False; break
                    if stddev is not None and abs(
                            float(stddev) - implied_sd_ts) > max(
                            0.01, 0.05 * max(implied_sd_ts, float(stddev))):
                        valid = False; break
        if not valid: continue
        if declared_complete is True and samples is None:
            continue  # claims complete samples, carries none
        try:
            fp = _workload_fingerprint(workload) if workload else None
        except (ValueError, TypeError):
            continue
        if fp is None: continue
        try:
            tfp = treatment_fingerprint(treatment) if treatment else None
        except (ValueError, TypeError):
            continue
        nid = _record_measurement_id(r)
        mids = [nid] if nid is not None else []
        entry = {"workload": workload, "treatment": treatment,
                 "treatment_fingerprint": tfp, "measurement_ids": mids,
                 "avg": float(tok_s),
                 "stddev": float(stddev) if stddev is not None else None,
                 "samples": samples, "reps": reps if reps is not None else 1,
                 "complete": bool(samples) and declared_complete is not False,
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
        have_all_samples = all(e["complete"] for e in entries)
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
    if strict:
        accounted = sum(g["declared_rows"] for g in out)
        if accounted != len(rows):
            raise ValueError(
                f"strict all-record verification: {accounted} of "
                f"{len(rows)} original records survived parsing; a "
                "malformed original cannot be discarded")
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
             "reference_nbytes", "candidate_nbytes",
             "model_sha256", "seed", "prompt_sha256", "prompt_id",
             "prompt_token_hash", "correctness_identity",
             "workload_fingerprint", "baseline_build_commit",
             "candidate_build_commit", "baseline_executable_sha256",
             "candidate_executable_sha256"}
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
    ci = meta.get("correctness_identity")
    if ci is not None and not isinstance(ci, (dict, MappingProxyType)):
        raise ValueError("correctness_identity must be a dict "
                         "(separate correctness artifact identity)")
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

_LOGITS_COVERAGE_KEYS = ("logits_coverage_rows", "n_logits_rows",
                         "expected_logits_rows", "coverage_rows",
                         "logits_rows")

def _logits_coverage_required(workload):
    vals = [workload[k] for k in _LOGITS_COVERAGE_KEYS if k in workload]
    if not vals:
        return None
    if any(type(v) is not int or v <= 0 for v in vals):
        raise ValueError("logits coverage rows must be a positive int")
    if len(set(vals)) != 1:
        raise ValueError("logits coverage aliases contradict each other")
    return vals[0]

def _validate_treatment_value(field_name, v):
    if field_name in ("build_commit", "baseline_build_commit",
                      "candidate_build_commit", "build_type", "backend",
                      "cpu_info", "gpu_info", "kernel"):
        if not isinstance(v, str) or not v:
            raise ValueError(f"treatment {field_name} must be a non-empty string")
    elif field_name in ("executable_sha256", "baseline_executable_sha256",
                        "candidate_executable_sha256"):
        if not isinstance(v, str) or len(v) != 64 or any(
                c not in "0123456789abcdefABCDEF" for c in v):
            raise ValueError(f"treatment {field_name} must be sha256 hex")
    elif field_name == "build_number":
        if type(v) is not int or v < 0:
            raise ValueError("treatment build_number must be a non-negative int")
    elif field_name == "backends":
        if (not isinstance(v, (list, tuple)) or not v
                or any(not isinstance(x, str) or not x for x in v)):
            raise ValueError("treatment backends must be non-empty strings")
    elif field_name == "flags":
        if isinstance(v, str):
            if not v:
                raise ValueError("treatment flags must be non-empty")
        elif (not isinstance(v, (list, tuple))
              or any(not isinstance(x, str) or not x for x in v)):
            raise ValueError("treatment flags must be a string or list of strings")
    _canonical(v)  # canonical-checkable, finite, acyclic

@dataclass(frozen=True)
class ExperimentPlan:
    """Workload vs permitted-treatment separation, declared up front.

    The workload descriptor is what was run and must be identical on
    both arms. The treatment descriptor is what may differ (build
    commit, executable, flags, kernel...): baseline/candidate build
    commits differing is the treatment, never a workload difference.
    A plan naming a workload field as permitted treatment, or a
    treatment field inside the workload, is rejected. EVERY declared
    per-arm treatment value is enforced against the experiment
    treatment and the bench originals at verification -- a declared
    backend/flags/kernel that the evidence does not carry, or
    contradicts, cannot keep. `logits_coverage_rows` declares how
    many logits rows the correctness evidence must cover."""
    workload: dict
    permitted_treatment_fields: tuple = DEFAULT_PERMITTED_TREATMENT_FIELDS
    baseline_treatment: dict = field(default_factory=dict)
    candidate_treatment: dict = field(default_factory=dict)
    logits_coverage_rows: int | None = None
    def __post_init__(self):
        if not isinstance(self.workload, (dict, MappingProxyType)):
            raise ValueError("plan workload must be a dict")
        workload_fingerprint(self.workload)
        bad = TREATMENT_FIELDS & set(_thaw(self.workload))
        if bad:
            raise ValueError(f"treatment fields {sorted(bad)} inside "
                             "workload descriptor; build identity is "
                             "treatment, not workload")
        if isinstance(self.permitted_treatment_fields, (str, bytes)) \
                or not isinstance(self.permitted_treatment_fields,
                                  (list, tuple)):
            raise ValueError("permitted_treatment_fields must be a list/tuple")
        permitted = tuple(self.permitted_treatment_fields)
        if any(not isinstance(f, str) or not f for f in permitted):
            raise ValueError("permitted_treatment_fields must be strings")
        if len(set(permitted)) != len(permitted):
            raise ValueError("permitted_treatment_fields has duplicates")
        unknown = set(permitted) - TREATMENT_FIELDS
        if unknown:
            raise ValueError(f"permitted treatment fields {sorted(unknown)} "
                             "are not treatment fields (workload fields "
                             "cannot be permitted treatment)")
        object.__setattr__(self, "permitted_treatment_fields", permitted)
        for name in ("baseline_treatment", "candidate_treatment"):
            raw = getattr(self, name)
            if raw is None:
                raw = {}
            if not isinstance(raw, (dict, MappingProxyType)):
                raise ValueError(f"{name} must be a dict")
            t = _thaw(raw)
            extra = set(t) - set(permitted)
            if extra:
                raise ValueError(f"{name} fields {sorted(extra)} not in "
                                 "permitted treatment descriptor")
            for f, v in t.items():
                _validate_treatment_value(f, v)
            object.__setattr__(self, name, _freeze(t))
        coverage = self.logits_coverage_rows
        workload_coverage = _logits_coverage_required(_thaw(self.workload))
        if coverage is not None:
            if type(coverage) is not int or coverage <= 0:
                raise ValueError("logits_coverage_rows must be a positive int")
            if workload_coverage is not None and workload_coverage != coverage:
                raise ValueError("plan logits coverage contradicts workload")
        elif workload_coverage is not None:
            coverage = workload_coverage
            object.__setattr__(self, "logits_coverage_rows", coverage)
        object.__setattr__(self, "workload", _freeze(_thaw(self.workload)))
    def to_dict(self):
        d = {"workload": _thaw(self.workload),
             "permitted_treatment_fields": list(self.permitted_treatment_fields),
             "baseline_treatment": _thaw(self.baseline_treatment),
             "candidate_treatment": _thaw(self.candidate_treatment)}
        if self.logits_coverage_rows is not None:
            d["logits_coverage_rows"] = self.logits_coverage_rows
        return d
    @classmethod
    def from_dict(cls, d):
        if isinstance(d, cls): return d
        if not isinstance(d, (dict, MappingProxyType)):
            raise ValueError("plan must be an ExperimentPlan or dict")
        d = _thaw(d)
        unknown = set(d) - {"workload", "permitted_treatment_fields",
                            "baseline_treatment", "candidate_treatment",
                            *_LOGITS_COVERAGE_KEYS}
        if unknown or "workload" not in d:
            raise ValueError(f"plan descriptor invalid: {sorted(unknown)}")
        coverage_vals = [d[k] for k in _LOGITS_COVERAGE_KEYS
                         if d.get(k) is not None]
        if len(set(map(repr, coverage_vals))) > 1:
            raise ValueError("plan logits coverage aliases contradict")
        permitted = d.get("permitted_treatment_fields")
        return cls(workload=d["workload"],
                   permitted_treatment_fields=tuple(
                       DEFAULT_PERMITTED_TREATMENT_FIELDS
                       if permitted is None else permitted),
                   baseline_treatment=d.get("baseline_treatment") or {},
                   candidate_treatment=d.get("candidate_treatment") or {},
                   logits_coverage_rows=(coverage_vals[0]
                                         if coverage_vals else None))

def _arm_build_identity(treatment, arm):
    """(build_commit, executable_sha256) declared for one arm, flat
    (baseline_build_commit) or nested (baseline: {build_commit})."""
    t = _thaw(treatment)
    nested = t.get(arm) if isinstance(t.get(arm), dict) else {}
    commit = t.get(f"{arm}_build_commit", nested.get("build_commit"))
    exe = t.get(f"{arm}_executable_sha256", nested.get("executable_sha256"))
    return commit, exe

def _measurement_ids_of(row):
    """Normalized measurement IDs declared by a bench summary row.
    Empty/malformed values are not identities and never appear."""
    row = _thaw(row) if isinstance(row, (dict, MappingProxyType)) else {}
    ids = []
    if isinstance(row.get("measurement_ids"), (list, tuple)):
        for x in row["measurement_ids"]:
            nid = _normalized_measurement_id(x)
            if nid is not None and nid not in ids:
                ids.append(nid)
    nid = _record_measurement_id(
        {k: row[k] for k in _MEASUREMENT_ID_KEYS if k in row})
    if nid is not None and nid not in ids:
        ids.append(nid)
    return ids

def _measurement_fingerprints(bench_rows):
    """measurement_id -> fingerprint of the ORIGINAL record it names
    (identity keys removed, everything else canonical). This is the
    normalized measurement identity: reuse is legitimate iff the
    fingerprint is identical, whatever experiment reuses it. Rows
    without originals fingerprint their summary evidence instead."""
    out = {}
    if not isinstance(bench_rows, (dict, MappingProxyType)):
        return out
    for arm in ("baseline", "candidate"):
        row = _thaw(bench_rows.get(arm)) if isinstance(
            bench_rows.get(arm), (dict, MappingProxyType)) else {}
        records = row.get("records") if isinstance(row.get("records"), list) else []
        for rec in records:
            if not isinstance(rec, dict):
                continue
            nid = _record_measurement_id(rec)
            if nid is None:
                continue
            body = {k: v for k, v in rec.items()
                    if k not in _MEASUREMENT_ID_KEYS
                    and k not in ("measurement_ids",
                                  "prompt_token_hash", "prompt_tokens")}
            # One execution, two representations: samples_ns and
            # samples_ts name the same measurement. Normalize ns
            # evidence to derived ts so reuse across representations
            # is identical, not a fingerprint conflict.
            if isinstance(body.get("samples_ns"), list):
                ntok = (body.get("n_prompt") or 0) + \
                    (body.get("n_gen") or 0)
                if type(ntok) is int and ntok > 0 and all(
                        type(v) is int and v > 0
                        for v in body["samples_ns"]):
                    derived = [round(1e9 * ntok / v, 9)
                               for v in body["samples_ns"]]
                    if "samples_ts" not in body and \
                            "samples" not in body:
                        body["samples_ts"] = derived
                for k in ("samples_ns", "avg_ns", "stddev_ns"):
                    body.pop(k, None)
            if "samples" in body and "samples_ts" not in body:
                body["samples_ts"] = body.pop("samples")
            elif "samples" in body:
                body.pop("samples")
            if isinstance(body.get("samples_ts"), list):
                body["samples_ts"] = [
                    round(float(v), 9) if _finite_number(v) else v
                    for v in body["samples_ts"]]
            try:
                canon = json.dumps(_canonical(body), sort_keys=True,
                                   separators=(",", ":"))
            except (ValueError, TypeError):
                continue
            _fp = hashlib.sha256(canon.encode()).hexdigest()
            if nid in out and out[nid] != _fp:
                # One ID naming two different original records in
                # the same evidence: never silently overwrite --
                # a conflict marker no reservation can match.
                out[nid] = "conflicting-measurement-records"
            else:
                out[nid] = _fp
        if not records:
            for nid in _measurement_ids_of(row):
                body = {k: row.get(k) for k in
                        ("workload", "treatment", "samples_ts", "reps",
                         "tok_s", "model_sha256")}
                try:
                    canon = json.dumps(_canonical(body), sort_keys=True,
                                       separators=(",", ":"))
                except (ValueError, TypeError):
                    continue
                out.setdefault(nid, hashlib.sha256(canon.encode()).hexdigest())
    return out

def _arm_measurement_fingerprints(bench_rows, arm):
    """measurement_id -> fingerprint for one arm only."""
    if not isinstance(bench_rows, (dict, MappingProxyType)):
        return {}
    return _measurement_fingerprints({arm: bench_rows.get(arm)})


def _fresh_candidate_stats(rec, new_executions):
    """(gain, mean_tok_s, stddev) of ONLY the fresh candidate
    executions, from their own original samples -- samples_ts,
    the samples alias, or samples_ns derived through the workload
    token count. Fractional credit applied to the blended measured
    gain let old fast executions reward new slow ones; learning
    performance is recomputed from fresh executions or not at all."""
    if not new_executions:
        return None
    row = _thaw(rec.bench_rows).get("candidate") if isinstance(
        rec.bench_rows, (dict, MappingProxyType)) else None
    records = row.get("records") if isinstance(row, dict) else None
    if not isinstance(records, list) or not records:
        return None
    fingerprints = _arm_measurement_fingerprints(rec.bench_rows,
                                                 "candidate")
    workload = _thaw(rec.workload)
    samples, found = [], set()
    for record in records:
        if not isinstance(record, dict):
            continue
        mid = _record_measurement_id(record)
        key = (mid, fingerprints.get(mid))
        if key not in new_executions:
            continue
        vals = record.get("samples_ts", record.get("samples"))
        if vals is None and record.get("samples_ns") is not None:
            ns = record["samples_ns"]
            ntok = (record.get("n_prompt", workload.get("n_prompt", 0))
                    or 0) + (record.get("n_gen",
                                         workload.get("n_gen", 0)) or 0)
            if (not isinstance(ns, list) or not ns
                    or any(type(v) is not int or v <= 0 for v in ns)
                    or type(ntok) is not int or ntok <= 0):
                return None
            vals = [1e9 * ntok / v for v in ns]
            if any(not math.isfinite(v) or v <= 0 or v > MAX_TOK_S
                   for v in vals):
                return None
        if not isinstance(vals, list) or not vals or any(
                not _finite_number(v) or float(v) <= 0 for v in vals):
            return None
        samples += [float(v) for v in vals]
        found.add(key)
    if found != set(new_executions) or not samples:
        return None
    baseline = float(rec.baseline_tok_s)
    if not _finite_number(baseline) or baseline <= 0:
        return None
    mean = _mean(samples)
    gain = mean / baseline - 1.0
    if not _valid_gain(gain):
        return None
    return gain, mean, _pstdev(samples)

def _fresh_candidate_gain(rec, new_executions):
    stats = _fresh_candidate_stats(rec, new_executions)
    return stats[0] if stats is not None else None

def _measurement_set_key(bench_rows):
    """Learning identity: the candidate-arm measurement set itself.
    Reusing the same candidate executions -- even under a changed
    plan, note or treatment declaration -- is the same evidence and
    must not earn repeated reward/penalty. Baseline reuse across
    different candidate executions remains legitimate. Returns None
    when there is no candidate measurement identity to key on."""
    cand = _arm_measurement_fingerprints(bench_rows, "candidate")
    if not cand:
        return None
    return tuple(sorted(cand.items()))

CONTROLLED_WORKLOAD_FIELDS = ("n_depth", "use_mmap", "flash_attn")

def _controlled_workload_problems(w, where="workload"):
    """Controlled fields change what tok/s means; they must be
    declared, correctly typed, on workload and bench evidence --
    never silently defaulted."""
    problems = []
    if not isinstance(w, (dict, MappingProxyType)):
        return [f"{where} controlled fields missing {CONTROLLED_WORKLOAD_FIELDS}"]
    w = _thaw(w)
    if type(w.get("n_depth")) is not int or w.get("n_depth", -1) < 0:
        problems.append(f"{where} n_depth required (non-negative int)")
    # mmap alias must agree, canonical name required
    if type(w.get("use_mmap")) is not bool:
        problems.append(f"{where} use_mmap required (genuine bool)")
    elif "mmap" in w and w["mmap"] is not w["use_mmap"]:
        problems.append(f"{where} use_mmap/mmap aliases contradict")
    fa = w.get("flash_attn")
    if not (type(fa) is bool or (type(fa) is int and 0 <= fa <= 2)):
        problems.append(f"{where} flash_attn required (bool or int 0..2)")
    return problems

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


def _bench_row_problems(row, arm, workload, samples, treatment=None, plan=None, policy=None):
    """One arm's bench row: summary recomputed from the ORIGINAL
    llama-bench records (content-addressed artifacts). A summary that
    contradicts its originals, missing per-arm model hash, missing
    measurement IDs, or declared rows != actual records all fail."""
    if not isinstance(row, (dict, MappingProxyType)) or not row:
        return [f"{arm} bench row missing"]
    row = _thaw(row); problems = []
    # Strictness is a property of the policy the record was written
    # under, not of "current": deriving a historical outcome under
    # its own policy must apply that era's rules exactly.
    _pol = VERIFICATION_POLICY if policy is None else policy
    strict = bool(_pol.get("strict_all_original_records"))
    controlled = bool(_pol.get("controlled_workload_fields_required"))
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
    if controlled:
        problems += _controlled_workload_problems(
            rw, f"{arm} bench row workload")
        for f in CONTROLLED_WORKLOAD_FIELDS:
            if f in workload and rw.get(f) != workload.get(f) or \
                    (f in workload and type(rw.get(f)) is not type(workload.get(f))):
                problems.append(f"{arm} bench row {f}={rw.get(f)!r} != "
                                f"workload {workload.get(f)!r}")
            if f in row and row[f] is not None and row[f] != rw.get(f):
                problems.append(f"{arm} bench row {f} contradicts row workload")
    for f in ("n_prompt", "n_gen", "n_vocab", "n_threads", "seed",
              "n_batch", "n_ubatch", "n_ctx", "type_k", "type_v",
              "cpu_mask", "cpu_strict", "poll", "n_parallel"):
        if f in workload and (f in rw or f != "n_vocab") and rw.get(f) != workload.get(f):
            problems.append(f"{arm} bench row {f}={rw.get(f)!r} != "
                            f"workload {workload.get(f)!r}")
        if f in ("n_prompt", "n_gen", "n_threads", "seed") and f not in rw:
            problems.append(f"{arm} bench row workload missing {f}")
    # Measurement IDs are required only from the policy era that
    # introduced them (v6+); a genuine round-5 record has none and
    # must migrate as the success it was, not as an audit.
    require_mids = bool(_pol.get("require_measurement_ids"))
    mids = _measurement_ids_of(row)
    if require_mids and not mids:
        problems.append(f"{arm} measurement ID required")
    declared_ids = row.get("measurement_ids")
    if require_mids and (not isinstance(declared_ids, (list, tuple))
                         or not declared_ids):
        problems.append(f"{arm} measurement_ids list required")
    elif isinstance(declared_ids, (list, tuple)) and declared_ids:
        normalized = [_normalized_measurement_id(x) for x in declared_ids]
        if any(n is None for n in normalized):
            problems.append(f"{arm} measurement_ids contains empty/malformed ID")
        elif len(normalized) != len(set(normalized)):
            problems.append(f"{arm} duplicate measurement IDs")
        elif sorted(normalized) != sorted(mids):
            problems.append(f"{arm} measurement_ids contradict measurement_id")
    if require_mids and _measurement_id_malformed(
            {k: row[k] for k in _MEASUREMENT_ID_KEYS if k in row}):
        problems.append(f"{arm} measurement_id empty/malformed/contradictory")
    # Original artifacts required only from v6+; round-5 summaries
    # are the evidence of their era.
    require_originals = bool(_pol.get("require_original_bench_artifacts"))
    records = row.get("records")
    if not isinstance(records, list) or not records:
        if require_originals:
            problems.append(f"{arm} original bench records required "
                            "(content-addressed artifacts)")
        records = []
    for declared_key in ("declared_rows", "measurement_count"):
        v = row.get(declared_key)
        if v is not None and (type(v) is not int or v != len(records)):
            problems.append(f"{arm} declared {declared_key}="
                            f"{v!r} != actual {len(records)} records")
    if records and require_originals and \
            row.get("declared_rows") is None:
        problems.append(f"{arm} declared_rows required (= actual records)")
    if strict and records:
        # STRICT all-record verification: every original record is
        # individually valid, carries its own per-execution
        # measurement identity and its own complete samples. A
        # malformed original cannot be discarded while the rest
        # keeps; an execution with empty ID or no samples is not
        # evidence.
        if "record" in row and row["record"] != records[0]:
            problems.append(f"{arm} summary record contradicts originals[0]")
        record_ids = []
        for i, rec in enumerate(records):
            if not isinstance(rec, dict) or not rec:
                problems.append(f"{arm} original record {i} malformed")
                continue
            nid = _record_measurement_id(rec)
            if nid is None:
                problems.append(
                    f"{arm} original record {i} has no per-execution "
                    "measurement identity (empty/malformed/missing ID)")
            else:
                record_ids.append(nid)
            try:
                single = parse_llama_bench(json.dumps([rec]), strict=True)
            except Exception as e:
                problems.append(f"{arm} original record {i} malformed: {e}")
                continue
            if len(single) != 1 or not single[0]["samples_complete"] \
                    or single[0]["samples_ts"] is None:
                problems.append(
                    f"{arm} original record {i} has no complete samples")
            elif single[0]["workload_fingerprint"] != fp:
                problems.append(
                    f"{arm} original record {i} workload contradicts summary")
        if len(record_ids) != len(set(record_ids)):
            problems.append(f"{arm} duplicate per-execution measurement IDs")
        if sorted(record_ids) != sorted(mids):
            problems.append(
                f"{arm} summary measurement IDs != per-execution IDs "
                "of original records")
    # recompute performance from originals; summary cannot contradict
    if records:
        try:
            recomputed = parse_llama_bench(json.dumps(records),
                                           strict=strict)
        except Exception as e:
            recomputed = []
            if strict:
                problems.append(f"{arm} original records strict "
                                f"verification failed: {e}")
        if len(recomputed) != 1:
            problems.append(f"{arm} original records do not recompute to "
                            f"exactly one workload/treatment group "
                            f"({len(recomputed)})")
        else:
            rc = recomputed[0]
            if rc["workload_fingerprint"] != fp:
                problems.append(f"{arm} summary workload contradicts originals")
            if rc["samples_ts"] is None or len(rc["samples_ts"]) != \
                    len(samples) or any(
                    not math.isclose(float(a), float(b), rel_tol=1e-9,
                                     abs_tol=1e-9)
                    for a, b in zip(rc["samples_ts"], samples)):
                # tolerance covers samples_ns -> samples_ts derivation
                # rounding; a genuinely different sample still fails
                problems.append(f"{arm} summary samples contradict originals")
            if not math.isclose(rc["tok_s"], _mean(samples),
                                rel_tol=1e-9, abs_tol=1e-9):
                problems.append(f"{arm} performance contradicts originals")
            if rc["reps"] != len(samples):
                problems.append(f"{arm} original reps != sample count")
            if require_mids and \
                    sorted(rc["measurement_ids"]) != sorted(mids):
                problems.append(f"{arm} measurement IDs contradict originals")
            rt = row.get("treatment") or {}
            if _thaw(rt) != rc["treatment"]:
                problems.append(f"{arm} summary treatment contradicts originals")
            if row.get("treatment_fingerprint") != rc["treatment_fingerprint"]:
                problems.append(f"{arm} treatment fingerprint contradicts originals")
    rs = row.get("samples_ts")
    if not isinstance(rs, list) or any(not _finite_number(v) for v in rs) \
            or [float(v) for v in rs] != list(samples):
        problems.append(f"{arm} bench row samples do not match timing samples")
    if type(row.get("reps")) is not int or row.get("reps") != len(samples):
        problems.append(f"{arm} bench row reps != sample count")
    if strict:
        if row.get("samples_complete") is not True:
            problems.append(f"{arm} bench row samples_complete must be "
                            "exactly True (partial/undeclared is not evidence)")
        # summary alias fields, when present, cannot contradict
        for alias, expect in (("avg_ts", _mean(samples)),
                              ("avg", _mean(samples))):
            if alias in row and (not _finite_number(row[alias])
                                 or not math.isclose(float(row[alias]), expect,
                                                     rel_tol=1e-9, abs_tol=1e-9)):
                problems.append(f"{arm} bench row {alias} contradicts samples")
        if "stddev_ts" in row and row["stddev_ts"] is not None and (
                not _finite_number(row["stddev_ts"]) or not math.isclose(
                    float(row["stddev_ts"]), _pstdev(samples),
                    rel_tol=1e-6, abs_tol=1e-9)):
            problems.append(f"{arm} bench row stddev_ts contradicts samples")
        if "partial_samples_ts" in row and row["partial_samples_ts"] is not None:
            problems.append(f"{arm} bench row carries partial samples")
        rt0 = row.get("treatment") or {}
        if "build_commit" in row and row["build_commit"] != rt0.get("build_commit"):
            problems.append(f"{arm} bench row build_commit contradicts treatment")
        for f in ("seed", "n_depth", "n_parallel", "cpu_mask", "cpu_strict",
                  "poll", "use_mmap", "flash_attn", "n_prompt", "n_gen",
                  "n_batch", "n_ubatch", "n_threads", "type_k", "type_v"):
            if f in row and row[f] is not None and f in rw and row[f] != rw[f]:
                problems.append(f"{arm} bench row {f} contradicts row workload")
    elif row.get("samples_complete") is False:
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

def _treatment_values_equal(field_name, a, b):
    if field_name == "executable_sha256":
        return str(a).lower() == str(b).lower()
    if field_name == "flags":
        def _tokens(v):
            if isinstance(v, str):
                return v.split()
            if isinstance(v, (list, tuple)):
                return [str(x) for x in v]
            return None
        ta, tb = _tokens(a), _tokens(b)
        return ta is not None and ta == tb
    return _thaw(a) == _thaw(b)

def _prompt_identity(d):
    """(sha256, id, token_hash) prompt identity declared by a
    descriptor; prompt text hashes to its sha256 identity and a
    prompt token list hashes to its prompt_token_hash identity.
    Contradictory declarations return "contradictory"."""
    if not isinstance(d, (dict, MappingProxyType)):
        return None, None, None
    d = _thaw(d)
    sha = d.get("prompt_sha256", d.get("prompt_hash"))
    if isinstance(d.get("prompt"), str) and d["prompt"]:
        text_sha = hashlib.sha256(d["prompt"].encode()).hexdigest()
        if sha is not None and str(sha).lower() != text_sha:
            return "contradictory", d.get("prompt_id"), None
        sha = text_sha
    token_hash = d.get("prompt_token_hash")
    toks = d.get("prompt_tokens", d.get("token_ids"))
    if isinstance(toks, (list, tuple)) and all(
            type(x) is int and x >= 0 for x in toks):
        computed = hashlib.sha256(json.dumps(
            list(toks), separators=(",", ":")).encode()).hexdigest()
        if token_hash is not None and \
                str(token_hash).lower() != computed:
            return "contradictory", d.get("prompt_id"), "contradictory"
        token_hash = computed
    elif toks is not None:
        return "contradictory", d.get("prompt_id"), "contradictory"
    return (str(sha).lower() if isinstance(sha, str) else sha,
            d.get("prompt_id"),
            str(token_hash).lower()
            if isinstance(token_hash, str) else token_hash)

def _is_sha256(v):
    return isinstance(v, str) and len(v) == 64 and all(
        c in "0123456789abcdefABCDEF" for c in v)

def _expected_correctness_identity(meta, workload, treatment,
                                   bench_rows=None, policy=None):
    """Separate correctness-artifact identity: the logits artifacts
    carry their own identity block (artifact hashes/shape/dtype +
    model/seed/prompt-token/workload/build identity), distinct
    from performance evidence, so correctness evidence can never
    be silently paired with another execution."""
    w, t = _thaw(workload), _thaw(treatment)
    _sha, _pid, _th = _prompt_identity(w)
    ident = {
        "reference_sha256": meta.get("reference_sha256"),
        "candidate_sha256": meta.get("candidate_sha256"),
        "reference_nbytes": meta.get("reference_nbytes"),
        "candidate_nbytes": meta.get("candidate_nbytes"),
        "shape": list(meta.get("shape") or []),
        "dtype": meta.get("dtype", "f32"),
        "byte_order": meta.get("byte_order", "little"),
        "model_sha256": (str(w["model_sha256"]).lower()
                         if _is_sha256(w.get("model_sha256"))
                         else w.get("model_sha256")),
        "seed": w.get("seed"),
        "prompt_token_hash": _th,
        "prompt_sha256": _sha,
        "prompt_id": _pid,
        "workload_fingerprint": workload_fingerprint(w),
    }
    for arm in ("baseline", "candidate"):
        commit, exe = _arm_build_identity(t, arm)
        ident[f"{arm}_build_commit"] = commit
        ident[f"{arm}_executable_sha256"] = (
            str(exe).lower() if _is_sha256(exe) else exe)
    _pol = VERIFICATION_POLICY if policy is None else policy
    if _pol.get("correctness_measurement_identity"):
        # Correctness artifacts are bound to the exact measurement
        # executions they came from, per arm: the same measurement
        # ID carrying a different correctness artifact is a
        # conflict, never a second pairing.
        for arm in ("baseline", "candidate"):
            row = bench_rows.get(arm) if isinstance(
                bench_rows, (dict, MappingProxyType)) else None
            ident[f"{arm}_measurement_ids"] = sorted(
                _measurement_ids_of(row)) if row is not None else []
    return ident

def _correctness_measurement_bindings(rec):
    """measurement_id -> fingerprint of the correctness artifact
    bound to that execution (arm-specific: baseline IDs bind the
    reference artifact, candidate IDs the candidate artifact, each
    with workload/model/seed/prompt/build identity). Reusing a
    measurement ID with a conflicting correctness artifact is
    corrupt, however identical the bench original is."""
    out = {}
    if not isinstance(rec.bench_rows, (dict, MappingProxyType)):
        return out
    meta = _thaw(rec.logits)
    w, t = _thaw(rec.workload), _thaw(rec.treatment)
    _sha, _pid, _th = _prompt_identity(w)
    for arm, artifact in (("baseline", "reference"),
                          ("candidate", "candidate")):
        commit, exe = _arm_build_identity(t, arm)
        payload = {
            "arm": arm,
            "artifact_sha256": meta.get(f"{artifact}_sha256"),
            "artifact_nbytes": meta.get(f"{artifact}_nbytes"),
            "shape": list(meta.get("shape") or []),
            "dtype": meta.get("dtype", "f32"),
            "byte_order": meta.get("byte_order", "little"),
            "model_sha256": (str(w["model_sha256"]).lower()
                             if _is_sha256(w.get("model_sha256"))
                             else w.get("model_sha256")),
            "seed": w.get("seed"),
            # Prompt/workload-fingerprint declarations are era
            # identity completions (absent in era evidence,
            # present in a corrected modern resubmission of the
            # same executions); binding them would make the
            # round-6 audit reservation block its own correction.
            # The artifact hash itself binds the correctness
            # evidence for this execution.
            "build_commit": commit,
            "executable_sha256": (str(exe).lower()
                                  if _is_sha256(exe) else exe),
        }
        canon = json.dumps(_canonical(payload), sort_keys=True,
                           separators=(",", ":"))
        binding = hashlib.sha256(canon.encode()).hexdigest()
        row = rec.bench_rows.get(arm)
        for mid in _measurement_ids_of(row):
            if mid in out and out[mid] != binding:
                # Same ID on both arms with different artifacts:
                # keep a conflict marker no reservation can match.
                out[mid] = "conflicting-correctness-artifacts"
            else:
                out[mid] = binding
    return out

def _prompt_identity_fingerprint(d):
    """Fingerprint of prompt identity declared by a descriptor,
    or None when it declares none (era evidence). Contradictory
    declarations fingerprint as a conflict marker."""
    sha, pid, th = _prompt_identity(d)
    if sha == "contradictory" or th == "contradictory":
        return "contradictory-prompt-identity"
    if sha is None and pid is None and th is None:
        return None
    canon = json.dumps([sha, pid, th], separators=(",", ":"))
    return hashlib.sha256(canon.encode()).hexdigest()

def _measurement_prompt_bindings(rec):
    """measurement_id -> prompt identity fingerprint bound to
    that execution. The bench original is the execution record;
    row workload / experiment workload supply identity only when
    the original declares none. Era executions bind None -- a
    corrected modern resubmission supplements the binding, and
    once bound, the ID cannot be reassigned to another prompt
    (baseline reuse on a different prompt is not reuse)."""
    out = {}
    if not isinstance(rec.bench_rows, (dict, MappingProxyType)):
        return out
    workload_fp = _prompt_identity_fingerprint(rec.workload)
    for arm in ("baseline", "candidate"):
        row = _thaw(rec.bench_rows.get(arm)) if isinstance(
            rec.bench_rows.get(arm), (dict, MappingProxyType)) else {}
        if not isinstance(row, dict):
            continue
        row_fp = _prompt_identity_fingerprint(row.get("workload"))
        records = row.get("records") if isinstance(
            row.get("records"), list) else []
        seen = set()
        for record in records:
            if not isinstance(record, dict):
                continue
            mid = _record_measurement_id(record)
            if mid is None:
                continue
            seen.add(mid)
            fp = _prompt_identity_fingerprint(record)
            if fp is None:
                fp = row_fp if row_fp is not None else workload_fp
            if mid in out and out[mid] is not None and fp is not None \
                    and out[mid] != fp:
                out[mid] = "conflicting-prompt-identities"
            elif out.get(mid) is None:
                out[mid] = fp
        for mid in _measurement_ids_of(row):
            if mid not in seen and mid not in out:
                out[mid] = row_fp if row_fp is not None else workload_fp
    return out

def _prompt_bindings_conflict(a, b):
    return a is not None and b is not None and a != b

def _evidence_problems(*, candidate, area, gain_kind, effort, workload,
                       treatment, timing_samples, bench_rows, plan=None,
                       policy=None, logits_shape=None, logits=None):
    """Workload-evidence completeness. Any problem => revert with no
    performance reward (diagnostic gain only)."""
    problems = []
    w, t = _thaw(workload), _thaw(treatment)
    policy = VERIFICATION_POLICY if policy is None else policy
    strict = bool(policy.get("plan_treatment_values_enforced"))
    flat_strict = bool(policy.get(
        "plan_flat_treatment_enforced"))
    controlled = bool(policy.get(
        "controlled_workload_fields_required"))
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
    # Malformed/missing vocab is incomplete evidence (audit-only),
    # never a correctness penalty and never a crash: a vocab that is
    # a string/bool/contradictory alias cannot be compared to the
    # logits shape, so the submission is malformed, not wrong.
    try:
        vocab = _workload_vocab(w)
        if vocab is None:
            problems.append("workload vocab missing (n_vocab required)")
    except ValueError as e:
        problems.append(f"workload vocab malformed: {e}")
    if policy.get("token_list_consistency"):
        problems += [f"workload {p}" for p in
                     _token_list_problems(w, w)]
        if plan is not None:
            problems += [f"plan workload {p}" for p in
                         _token_list_problems(plan.workload, w)]
        if isinstance(bench_rows, (dict, MappingProxyType)):
            for arm in ("baseline", "candidate"):
                row = _thaw(bench_rows.get(arm)) if isinstance(
                    bench_rows.get(arm),
                    (dict, MappingProxyType)) else {}
                if not isinstance(row, dict):
                    continue
                problems += [f"{arm} bench row {p}" for p in
                             _token_list_problems(row, w)]
                problems += [f"{arm} bench row workload {p}"
                             for p in _token_list_problems(
                                 row.get("workload"), w)]
                for i, rec in enumerate(row.get("records") or []):
                    problems += [f"{arm} bench original {i} {p}"
                                 for p in _token_list_problems(rec, w)]
        if isinstance(logits, (dict, MappingProxyType)):
            problems += [f"correctness evidence {p}" for p in
                         _token_list_problems(logits, w)]
    if policy.get("deterministic_arm_token_sequences"):
        _gen_sources = [("workload", w)]
        if plan is not None:
            _gen_sources.append(("plan workload", plan.workload))
        if isinstance(bench_rows, (dict, MappingProxyType)):
            for arm in ("baseline", "candidate"):
                row = _thaw(bench_rows.get(arm)) if isinstance(
                    bench_rows.get(arm),
                    (dict, MappingProxyType)) else {}
                if not isinstance(row, dict):
                    continue
                _gen_sources.append((f"{arm} bench row", row))
                _gen_sources.append(
                    (f"{arm} bench row workload", row.get("workload")))
                for i, rec in enumerate(row.get("records") or []):
                    _gen_sources.append(
                        (f"{arm} bench original {i}", rec))
        _gen_ids = {}
        for where, src in _gen_sources:
            gid = _generated_token_identity(src)
            if gid == "contradictory":
                problems.append(
                    f"{where} generated token identity contradictory "
                    "(generated hash/list aliases disagree)")
            elif gid is not None:
                _gen_ids.setdefault(gid, []).append(where)
        if len(_gen_ids) > 1:
            problems.append(
                "generated token sequences contradict across arms/"
                "descriptors (deterministic arm token sequences): "
                + "; ".join(f"{gid[:12]}... from {sorted(wheres)}"
                            for gid, wheres in sorted(_gen_ids.items())))
    # treatment executable/build identity required per arm
    for arm in ("baseline", "candidate"):
        commit, exe = _arm_build_identity(t, arm)
        if policy.get("require_treatment_build_identity") and \
                not commit and not exe:
            problems.append(f"treatment {arm} executable/build identity required")
        if exe is not None and (not isinstance(exe, str) or len(exe) != 64
                                or any(c not in "0123456789abcdefABCDEF"
                                       for c in exe)):
            problems.append(f"treatment {arm} executable_sha256 invalid")
        if commit is not None and (not isinstance(commit, str) or not commit):
            problems.append(f"treatment {arm} build_commit invalid")
    if flat_strict:
        # Flat and unplanned treatment declarations are enforced too:
        # candidate_flags/baseline_flags (or a top-level flags) that
        # the plan forbids, or that contradict the bench execution
        # evidence, cannot keep -- only checking nested/planned
        # fields left a flat-treatment hole.
        for arm in ("baseline", "candidate"):
            nested = t.get(arm) if isinstance(t.get(arm), dict) else {}
            bench_t = {}
            if isinstance(bench_rows, (dict, MappingProxyType)) and \
                    isinstance(bench_rows.get(arm), (dict, MappingProxyType)):
                bench_t = _thaw(bench_rows[arm]).get("treatment") or {}
            declared_sources = {}
            for f in TREATMENT_FIELDS:
                sources = []
                if f in nested:
                    sources.append((f"treatment {arm}", nested[f]))
                flat = f"{arm}_{f}"
                if flat in t:
                    sources.append((f"treatment {flat}", t[flat]))
                if arm == "candidate" and f in t:
                    sources.append((f"treatment {f}", t[f]))
                if sources:
                    declared_sources[f] = sources
            for f, sources in declared_sources.items():
                if plan is not None and \
                        f not in plan.permitted_treatment_fields:
                    problems.append(
                        f"treatment {arm} field {f!r} not permitted "
                        "by plan (flat/unplanned treatment)")
                for where, v in sources:
                    try:
                        _validate_treatment_value(f, v)
                    except ValueError as e:
                        problems.append(f"{where} invalid: {e}")
                        continue
                    if f in bench_t:
                        same = _treatment_values_equal(f, v, bench_t[f])
                        if not same:
                            problems.append(
                                f"{where}={v!r} contradicts bench "
                                f"execution evidence {bench_t[f]!r} "
                                "(unplanned treatment)")
                vals = [_thaw(v) for _where, v in sources]
                if any(v != vals[0] for v in vals[1:]):
                    problems.append(
                        f"treatment {arm} field {f!r} declared "
                        "contradictorily (nested vs flat)")
    if plan is not None and policy.get("plan_treatment_values_enforced"):
        if workload_fingerprint(w) != workload_fingerprint(plan.workload):
            problems.append("workload does not match ExperimentPlan workload")
        # EVERY declared plan treatment value is enforced (current
        # policy): it must be carried, identically, by the experiment
        # treatment (nested arm dict or flat arm_field) and/or the
        # bench originals' treatment -- and contradicted by neither.
        for arm, pt in (("baseline", plan.baseline_treatment),
                        ("candidate", plan.candidate_treatment)):
            declared = _thaw(pt)
            nested = t.get(arm) if isinstance(t.get(arm), dict) else {}
            bench_t = {}
            if isinstance(bench_rows, (dict, MappingProxyType)) and \
                    isinstance(bench_rows.get(arm), (dict, MappingProxyType)):
                bench_t = _thaw(bench_rows[arm]).get("treatment") or {}
            if strict:
                extra_nested = set(nested) - set(plan.permitted_treatment_fields)
                if extra_nested:
                    problems.append(
                        f"treatment {arm} fields {sorted(extra_nested)} "
                        "not permitted by plan")
                for f in declared:
                    sources = []
                    if f in nested:
                        sources.append(("treatment", nested[f]))
                    flat = f"{arm}_{f}"
                    if flat in t:
                        sources.append(("treatment", t[flat]))
                    if f in bench_t:
                        sources.append(("bench originals", bench_t[f]))
                    if f not in bench_t:
                        # A declaration is not execution evidence:
                        # planned flags/backend/kernel/build values
                        # must appear in the bench originals that
                        # actually ran, not merely be restated in
                        # the experiment treatment.
                        problems.append(
                            f"plan {arm} treatment {f}={declared[f]!r} "
                            "not carried by bench execution evidence "
                            "(declaration alone is not evidence)")
                    for where, v in sources:
                        same = _treatment_values_equal(
                            f, v, declared[f])
                        if not same:
                            problems.append(
                                f"plan {arm} treatment {f}={declared[f]!r} "
                                f"contradicted by {where} value {v!r}")
            else:
                commit, exe = _arm_build_identity(t, arm)
                pcommit = declared.get("build_commit")
                pexe = declared.get("executable_sha256")
                if pcommit is not None and commit != pcommit:
                    problems.append(f"treatment {arm} build_commit != plan")
                if pexe is not None and str(exe).lower() != str(pexe).lower():
                    problems.append(f"treatment {arm} executable != plan")
    # logits coverage rows: declared coverage (plan or workload)
    # must be met by the correctness evidence rows
    if strict and logits_shape is not None:
        try:
            required_rows = _logits_coverage_required(w)
        except ValueError as e:
            problems.append(str(e)); required_rows = None
        if plan is not None and plan.logits_coverage_rows is not None:
            if required_rows is not None and \
                    required_rows != plan.logits_coverage_rows:
                problems.append("logits coverage plan/workload contradict")
            required_rows = plan.logits_coverage_rows
        if required_rows is not None:
            rows_covered = math.prod(logits_shape[:-1]) if len(logits_shape) > 1 else 1
            if rows_covered < required_rows:
                problems.append(
                    f"logits coverage {rows_covered} rows < declared "
                    f"{required_rows} rows")
    # workload completeness
    if controlled:
        problems += _controlled_workload_problems(w)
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
    minimum = policy["min_samples_per_arm"]
    for arm in ("baseline", "candidate"):
        if len(samples[arm]) < minimum:
            problems.append(f"{arm} has {len(samples[arm])} samples < "
                            f"policy minimum {minimum}")
    if policy.get("execution_evidence_binding"):
        # Correctness, performance and prompt identity are one
        # execution: declared treatment (flags included) must be
        # OBSERVED in the bench originals, prompt identity must
        # agree everywhere it is declared (and be carried by the
        # performance evidence when the workload declares it), and
        # stamped correctness identity must match this workload /
        # treatment. A declaration alone is not evidence.
        for arm in ("baseline", "candidate"):
            nested = t.get(arm) if isinstance(t.get(arm), dict) else {}
            bench_t = {}
            if isinstance(bench_rows, (dict, MappingProxyType)) and \
                    isinstance(bench_rows.get(arm),
                               (dict, MappingProxyType)):
                bench_t = _thaw(bench_rows[arm]).get("treatment") or {}
            declared_fields = set(nested) & TREATMENT_FIELDS
            declared_fields |= {f for f in TREATMENT_FIELDS
                                if f"{arm}_{f}" in t}
            if arm == "candidate":
                declared_fields |= {f for f in set(t) & TREATMENT_FIELDS
                                    if not f.startswith(
                                        ("baseline_", "candidate_"))}
            for f in sorted(declared_fields):
                if f not in bench_t:
                    problems.append(
                        f"treatment {arm} field {f!r} not observed in "
                        "bench execution evidence (declaration alone "
                        "is not evidence)")
        exp_sha, exp_id, exp_th = _prompt_identity(w)
        if exp_sha == "contradictory" or exp_th == "contradictory":
            problems.append("workload prompt identity contradictory")
        if policy.get("prompt_token_hash_required") and \
                not _is_sha256(exp_th):
            problems.append(
                "workload prompt_token_hash required (sha256 of the "
                "prompt token ids; prompt identity is not optional)")
        if plan is not None:
            plan_sha, plan_id, plan_th = _prompt_identity(plan.workload)
            if (plan_sha, plan_id, plan_th) != (exp_sha, exp_id, exp_th) \
                    and (plan_sha is not None or plan_id is not None
                         or plan_th is not None):
                problems.append("plan prompt identity contradicts workload")
        if isinstance(bench_rows, (dict, MappingProxyType)):
            for arm in ("baseline", "candidate"):
                row = _thaw(bench_rows.get(arm)) if isinstance(
                    bench_rows.get(arm), (dict, MappingProxyType)) else {}
                if not isinstance(row, dict):
                    continue
                sources = [("bench row workload", row.get("workload"))]
                records = row.get("records") if isinstance(
                    row.get("records"), list) else []
                sources += [(f"bench original {i}", r)
                            for i, r in enumerate(records)
                            if isinstance(r, dict)]
                for where, src in sources:
                    sha, pid, th = _prompt_identity(src)
                    if sha == "contradictory" or th == "contradictory":
                        problems.append(
                            f"{arm} {where} prompt identity contradictory")
                    if policy.get("prompt_token_hash_required") and \
                            not _is_sha256(th):
                        problems.append(
                            f"{arm} {where} prompt_token_hash required "
                            "(performance evidence must carry prompt "
                            "token identity)")
                    if exp_th is not None and th != exp_th:
                        problems.append(
                            f"{arm} {where} prompt_token_hash {th!r} != "
                            f"workload prompt_token_hash {exp_th!r} "
                            "(correctness/performance prompt binding)")
                    if exp_th is None and th is not None and \
                            not policy.get("prompt_token_hash_required"):
                        problems.append(
                            f"{arm} {where} prompt_token_hash not "
                            "declared by workload (unbound prompt "
                            "evidence)")
                    if exp_sha is not None and sha != exp_sha:
                        problems.append(
                            f"{arm} {where} prompt_sha256 {sha!r} != "
                            f"workload prompt identity {exp_sha!r} "
                            "(correctness/performance prompt binding)")
                    if exp_id is not None and pid != exp_id:
                        problems.append(
                            f"{arm} {where} prompt_id {pid!r} != "
                            f"workload prompt identity {exp_id!r}")
                    if exp_sha is None and sha is not None:
                        problems.append(
                            f"{arm} {where} prompt identity not declared "
                            "by workload (unbound prompt evidence)")
                    if exp_id is None and pid is not None:
                        problems.append(
                            f"{arm} {where} prompt_id not declared by "
                            "workload (unbound prompt evidence)")
        if isinstance(logits, (dict, MappingProxyType)):
            meta = _thaw(logits)
            checks = {
                "model_sha256": w.get("model_sha256"),
                "seed": w.get("seed"),
                "prompt_sha256": exp_sha,
                "prompt_id": exp_id,
                "prompt_token_hash": exp_th,
                "workload_fingerprint": workload_fingerprint(w),
            }
            for arm in ("baseline", "candidate"):
                commit, exe = _arm_build_identity(t, arm)
                checks[f"{arm}_build_commit"] = commit
                checks[f"{arm}_executable_sha256"] = exe
            for f, want in checks.items():
                if f in meta and meta[f] is not None:
                    got = meta[f]
                    same = (str(got).lower() == str(want).lower()
                            if f.endswith("sha256") or
                            f == "workload_fingerprint"
                            else got == want)
                    if want is None or not same:
                        problems.append(
                            f"correctness evidence {f}={got!r} != "
                            f"execution identity {want!r} "
                            "(correctness/performance binding)")
            if policy.get("prompt_token_hash_required") and \
                    not _is_sha256(meta.get("prompt_token_hash")):
                problems.append(
                    "correctness evidence prompt_token_hash required "
                    "(correctness artifacts must carry prompt token "
                    "identity)")
            if policy.get("correctness_artifact_identity_separate"):
                ci = meta.get("correctness_identity")
                if not isinstance(ci, dict) or not ci:
                    problems.append(
                        "correctness artifact identity required "
                        "(separate correctness_identity block; "
                        "performance identity cannot stand in for it)")
                else:
                    want_ci = _expected_correctness_identity(
                        meta, w, t, bench_rows=bench_rows,
                        policy=policy)
                    if _thaw(ci) != want_ci:
                        problems.append(
                            "correctness artifact identity contradicts "
                            "execution identity (separate correctness "
                            f"identity): {ci!r} != {want_ci!r}")
    # bench rows match each other + workload + samples
    if not isinstance(bench_rows, (dict, MappingProxyType)) or \
            set(bench_rows) != {"baseline", "candidate"}:
        problems.append("bench rows for both arms required")
    else:
        fps = []
        for arm in ("baseline", "candidate"):
            problems += _bench_row_problems(bench_rows[arm], arm, w,
                                            samples[arm], treatment=t,
                                            plan=plan, policy=policy)
            rw = _thaw(bench_rows[arm]).get("workload") \
                if isinstance(bench_rows[arm], (dict, MappingProxyType)) else None
            if isinstance(rw, dict) and rw:
                try: fps.append(workload_fingerprint(rw))
                except (ValueError, TypeError): pass
        if len(fps) == 2 and fps[0] != fps[1]:
            problems.append("baseline/candidate bench rows are different "
                            "workloads")
        if policy.get("require_measurement_ids"):
            mids = [m for arm in ("baseline", "candidate")
                    for m in _measurement_ids_of(bench_rows[arm])]
            if len(mids) != len(set(mids)):
                problems.append("duplicate measurement ID across bench rows")
    return problems

def _derive_outcome(*, candidate, area, gain_kind, effort, workload,
                    treatment, logits, timing_samples, bench_rows, plan=None,
                    policy=None):
    """The one derivation, under the fixed verification policy.
    Correctness failure or incomplete evidence: measured_gain is None
    (excluded from performance reward); the observed gain is reported
    separately as diagnostic_gain and never teaches the brain."""
    policy = VERIFICATION_POLICY if policy is None else policy
    meta = _validate_logits_metadata(logits, require_evidence=True)
    samples = _validate_timing_samples(timing_samples, require_arms=True)
    try:
        vocab = _workload_vocab(workload)
        vocab_malformed = vocab is None
    except ValueError:
        vocab = None
        vocab_malformed = True
    vocab_ok = vocab is not None and vocab == meta["shape"][-1]
    argmax_ok = bool(meta["argmax_match"]) and all(
        a == b for a, b in meta["argmax_rows"])
    # Malformed/missing vocab: audit-only incomplete evidence below,
    # not a correctness veto. A well-formed vocab that disagrees
    # with the logits shape IS a correctness veto.
    correctness_ok = bool(meta["ok"]) and argmax_ok and \
        (vocab_ok or vocab_malformed)
    base, cand = samples["baseline"], samples["candidate"]
    stats = {"baseline_tok_s": _mean(base), "candidate_tok_s": _mean(cand),
             "baseline_stddev": _pstdev(base),
             "candidate_stddev": _pstdev(cand)}
    gain = stats["candidate_tok_s"] / stats["baseline_tok_s"] - 1.0
    diagnostic = gain if _valid_gain(gain) else None
    if not correctness_ok:
        if not vocab_ok and not vocab_malformed:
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
        timing_samples=timing_samples, bench_rows=bench_rows, plan=plan,
        policy=policy, logits_shape=meta["shape"], logits=logits)
    if problems:
        return {"decision": "revert",
                "reason": "incomplete workload evidence: " + "; ".join(problems),
                "measured_gain": None, "diagnostic_gain": diagnostic,
                "correctness_ok": True, **stats}
    gate = decide(correctness_ok=True,
                  baseline_tok_s=stats["baseline_tok_s"],
                  candidate_tok_s=stats["candidate_tok_s"],
                  min_gain=policy["min_gain"],
                  noise_margin=policy["noise_margin"],
                  baseline_workload=_thaw(workload),
                  candidate_workload=_thaw(workload),
                  baseline_stddev=stats["baseline_stddev"],
                  candidate_stddev=stats["candidate_stddev"])
    return {**gate, "diagnostic_gain": None,
            "correctness_ok": True, **stats}

def _evidence_complete(rec, policy=None) -> bool:
    """Complete, well-formed evidence (whatever the outcome), under
    the given policy (current by default). A valid loss -- complete
    evidence that lost on gain/noise or correctness -- is a real
    measurement: it reserves its measurement identity and teaches.
    Malformed/incomplete evidence is audit-only: it reserves
    nothing and carries no ranking penalty. Historical records are
    judged under their historical policy when asked, so migration
    can tell a valid historical loss from a historical audit."""
    policy = VERIFICATION_POLICY if policy is None else policy
    try:
        meta = _validate_logits_metadata(rec.logits, require_evidence=True)
        problems = _evidence_problems(
            candidate=rec.candidate, area=rec.area,
            gain_kind=rec.gain_kind, effort=rec.effort,
            workload=rec.workload, treatment=rec.treatment,
            timing_samples=rec.timing_samples, bench_rows=rec.bench_rows,
            plan=rec.plan, policy=policy,
            logits_shape=meta["shape"], logits=rec.logits)
    except Exception:
        return False
    return not problems

_HISTORICAL_VERSIONS = ("gas-giant-verification/5",
                        "gas-giant-verification/6",
                        "gas-giant-verification/7",
                        "gas-giant-verification/8",
                        "gas-giant-verification/9",
                        "gas-giant-verification/10",
                        "gas-giant-verification/11",
                        "gas-giant-verification/12",
                        "gas-giant-verification/13")

def _historical_policy(rec):
    version = getattr(rec, "historical_policy_version", None)
    return _policy_for_version(version) if version else None

def _historical_valid(rec) -> bool:
    """Evidence was complete under the historical policy: a valid
    historical outcome (keep or valid loss), not an audit record."""
    policy = _historical_policy(rec)
    return policy is not None and _evidence_complete(rec, policy)

_NEW_ERA_PROBLEM_MARKERS = ("prompt_token_hash",
                            "correctness artifact identity")

def _current_problems(rec):
    try:
        meta = _validate_logits_metadata(rec.logits,
                                         require_evidence=True)
        return _evidence_problems(
            candidate=rec.candidate, area=rec.area,
            gain_kind=rec.gain_kind, effort=rec.effort,
            workload=rec.workload, treatment=rec.treatment,
            timing_samples=rec.timing_samples,
            bench_rows=rec.bench_rows, plan=rec.plan,
            policy=VERIFICATION_POLICY, logits_shape=meta["shape"],
            logits=rec.logits)
    except Exception:
        return ["unparseable evidence"]

def _fails_current_only_on_new_era(rec) -> bool:
    """Historical evidence cannot retroactively carry round-12
    declarations (prompt_token_hash, separate correctness
    identity). A record valid under its own policy that fails
    current evidence ONLY on those new-era requirements keeps its
    historical outcome; any other current failure downgrades."""
    problems = _current_problems(rec)
    return bool(problems) and all(
        any(m in prob for m in _NEW_ERA_PROBLEM_MARKERS)
        for prob in problems)

def _historical_preserve_eligible(rec) -> bool:
    """May migration preserve this historical outcome as the record
    outcome? Round-5 decisions survive (valid under the rules they
    were written with, before the strict-evidence era). Later keeps
    that fail current strict evidence downgrade -- a historical
    keep assertion can never override current evidence. Historical
    reverts preserve their learning: valid losses always, audit
    reverts only from before the round-8 audit/learning split."""
    version = getattr(rec, "historical_policy_version", None)
    decision = getattr(rec, "historical_decision", None)
    if version not in _HISTORICAL_VERSIONS or decision is None:
        return False
    if version == "gas-giant-verification/5":
        return True
    if decision == "keep":
        # Valid historical keep failing current evidence only on
        # round-12 declarations it could not have carried.
        return bool(_historical_valid(rec)
                    and _fails_current_only_on_new_era(rec))
    if decision != "revert":
        return False
    if _historical_valid(rec):
        return True
    return version in ("gas-giant-verification/6",
                       "gas-giant-verification/7")

def _historical_learning(rec) -> bool:
    """Historical learning is a property of the evidence and the
    historical outcome, never of the migration path taken to get
    here. A record migrated stepwise (v10 -> v11 -> current, where
    the intermediate policy could still derive its outcome and so
    left historical_outcome_preserved False) must learn exactly
    as the same record migrated directly. Eligibility plus an
    outcome that IS the historical outcome decides; the preserved
    flag is an annotation of one path, not the source of truth."""
    if not _historical_preserve_eligible(rec):
        return False
    if getattr(rec, "historical_outcome_preserved", False):
        return True
    return bool(
        rec.decision == rec.historical_decision
        and rec.correctness_ok == rec.historical_correctness_ok
        and rec.reason == rec.historical_reason
        and ((rec.measured_gain is None)
             == (rec.historical_measured_gain is None))
        and (rec.measured_gain is None or math.isclose(
            float(rec.measured_gain),
            float(rec.historical_measured_gain),
            rel_tol=1e-12, abs_tol=1e-15))
        and ((rec.diagnostic_gain is None)
             == (rec.historical_diagnostic_gain is None))
        and (rec.diagnostic_gain is None or math.isclose(
            float(rec.diagnostic_gain),
            float(rec.historical_diagnostic_gain),
            rel_tol=1e-12, abs_tol=1e-15)))

def _audit_only(rec) -> bool:
    return not _evidence_complete(rec) and not _historical_learning(rec)

def _reserves_measurements(rec) -> bool:
    if rec.decision == "keep" or _evidence_complete(rec):
        return True
    if not _historical_learning(rec):
        return False
    if _historical_valid(rec):
        return True
    # Pre-round-8 audit reverts carried a learning penalty in
    # their era, and their measurement executions were reserved
    # then: a genuine round-6 audit DB carries those reservations,
    # and migration must neither brick on them nor free the IDs
    # for a conflicting reuse. (Current-policy audits still
    # reserve nothing.)
    return getattr(rec, "historical_policy_version", None) in (
        "gas-giant-verification/5", "gas-giant-verification/6",
        "gas-giant-verification/7")

def _evidence_fingerprint(workload_fp, treatment_fp, logits, samples,
                          bench_rows, plan=None, policy=None,
                          candidate=None, area=None, gain_kind=None,
                          effort=None):
    payload = {"workload_fingerprint": workload_fp,
               "treatment_fingerprint": treatment_fp,
               "policy_fingerprint": verification_policy_fingerprint(policy),
               "logits": _thaw(logits), "timing_samples": _thaw(samples),
               "bench_rows": _thaw(bench_rows) if bench_rows else None,
               "bench_artifact_hashes": _bench_artifact_hashes(bench_rows),
               "plan": plan.to_dict() if plan is not None else None}
    version = policy["version"] if policy is not None else \
        VERIFICATION_POLICY["version"]
    if version not in ("gas-giant-verification/5",
                       "gas-giant-verification/6",
                       "gas-giant-verification/7",
                       "gas-giant-verification/8"):
        # Evidence identity includes the candidate declaration:
        # correcting an invalid effort/gain_kind/area/candidate is
        # DIFFERENT evidence, never an alias of the invalid record.
        payload["candidate_identity"] = {
            "candidate": candidate, "area": area,
            "gain_kind": gain_kind, "effort": effort}
    if policy is not None and policy["version"] == "gas-giant-verification/5":
        # Round-5 payload predates plan/artifact-hash keys; a real
        # round-5 database fingerprints this way and must migrate,
        # not brick on a formula it never used.
        payload = {k: payload[k] for k in
                   ("workload_fingerprint", "treatment_fingerprint",
                    "policy_fingerprint", "logits", "timing_samples",
                    "bench_rows")}
    canon = json.dumps(_canonical(payload), sort_keys=True,
                       separators=(",", ":"))
    return hashlib.sha256(canon.encode()).hexdigest()

def _evidence_fingerprint_candidates(*recs):
    """Every evidence fingerprint these records' evidence could
    legitimately carry under an era policy formula (round-5
    payload predates plan keys; plan may be absent in era form).
    A stored fingerprint outside this set is foreign/tampered,
    never silently repaired; inside it, migration may rewrite."""
    out = set()
    for cand in recs:
        if cand is None:
            continue
        out.add(cand.evidence_fingerprint)
        plans = [cand.plan, None]
        try:
            bc, _ = _arm_build_identity(
                _thaw(cand.treatment), "baseline")
            cc, _ = _arm_build_identity(
                _thaw(cand.treatment), "candidate")
            plans.append(ExperimentPlan(
                workload=_thaw(cand.workload),
                baseline_treatment={"build_commit": bc},
                candidate_treatment={"build_commit": cc}))
        except Exception:
            pass
        for ver in [VERIFICATION_POLICY["version"],
                    *_PRIOR_POLICIES]:
            for plan in plans:
                try:
                    out.add(_evidence_fingerprint(
                        cand.workload_fingerprint,
                        cand.treatment_fingerprint, cand.logits,
                        cand.timing_samples, cand.bench_rows,
                        plan=plan,
                        policy=_policy_for_version(ver),
                        candidate=cand.candidate, area=cand.area,
                        gain_kind=cand.gain_kind,
                        effort=cand.effort))
                except Exception:
                    pass
    return out

def _learning_attribution(rec, credited_executions, evidence_seen,
                          _force_policy=None, _force_historical=None,
                          _force_evidence_policy=None):
    """Deterministic learning attribution for one committed record,
    given the executions/evidence credited by earlier records in
    insertion order. This is the single computation both the brain
    (applying it live) and the ledger (persisting it in the durable
    learning event and validating it on replay) use, so persisted
    attribution can never drift from applied learning."""
    candidate_executions = set(
        _arm_measurement_fingerprints(rec.bench_rows,
                                     "candidate").items())
    new_executions = candidate_executions - set(credited_executions)
    raw_credit = (len(new_executions) / len(candidate_executions)
                  if candidate_executions else 1.0)
    known = {c.id: c for c in CATALOGUE}.get(rec.candidate)
    ranking_eligible = (
        known is not None and known.status == "candidate"
        and known.area == rec.area
        and known.gain_kind == rec.gain_kind
        and (rec.effort is None
             or float(rec.effort) == float(known.effort)))
    historical = (_historical_learning(rec)
                  if _force_historical is None else _force_historical)
    # Learning is versioned by the policy whose rules produced
    # it: a historical outcome teaches under its historical
    # policy (thresholds included), never silently reinterpreted
    # under whatever policy is current at replay time.
    learning_policy = (_force_policy if _force_policy is not None
                       else _historical_policy(rec) if historical
                       else VERIFICATION_POLICY)
    _evidence_policy = (_force_evidence_policy
                        if _force_evidence_policy is not None
                        else learning_policy)
    audit_only = (not _evidence_complete(rec, _evidence_policy)
                  and not historical)
    attr = {
        "learning_policy_version": learning_policy["version"],
        "learning_policy_fingerprint":
            verification_policy_fingerprint(learning_policy),
        "historical_policy_version": (
            getattr(rec, "historical_policy_version", None)
            if _force_historical is None else None),
        "attempt_id": rec.attempt_id, "candidate": rec.candidate,
        "area": rec.area, "gain_kind": rec.gain_kind,
        "evidence_fingerprint": rec.evidence_fingerprint,
        "decision": rec.decision,
        "correctness_ok": bool(rec.correctness_ok),
        "ranking_eligible": bool(ranking_eligible),
        "audit_only": bool(audit_only),
        "historical_learning": bool(historical),
        "duplicate_evidence": bool(
            rec.evidence_fingerprint in evidence_seen),
        "credit": 0.0, "attempts": 0.0, "gain": 0.0,
        "gain_weight": 0.0, "fresh_gain": None,
        "failure": 0.0, "correctness_failure": 0.0,
        "new_executions": len(new_executions),
        "total_executions": len(candidate_executions),
        # Exact credited identities, persisted in the durable
        # learning event: counts alone cannot prove WHICH
        # executions were credited, so tampering with the credited
        # set is detectable on replay.
        "candidate_execution_identities": sorted(
            [list(x) for x in candidate_executions]),
        "new_execution_identities": sorted(
            [list(x) for x in new_executions]),
        "previously_credited_execution_identities": sorted(
            [list(x) for x in
             candidate_executions & set(credited_executions)]),
        "credited_execution_identities": [],
        "consumed_execution_identities": [],
        "consume_credit": False,
        "reserves_measurements": bool(
            _reserves_measurements(rec)
            if _force_historical is None else
            rec.decision == "keep" or
            _evidence_complete(rec, _evidence_policy)),
    }
    if attr["duplicate_evidence"] or not ranking_eligible or audit_only:
        return attr, candidate_executions, new_executions
    if raw_credit <= 0.0 and not historical:
        return attr, candidate_executions, new_executions
    if historical and rec.historical_measured_gain is None:
        credit, consume = 1.0, False
    else:
        credit, consume = raw_credit, True
    fresh_gain = fresh_stats = None
    if rec.correctness_ok and rec.measured_gain is not None:
        fresh_stats = _fresh_candidate_stats(rec, new_executions)
        fresh_gain = fresh_stats[0] if fresh_stats else None
        if fresh_gain is None and credit >= 1.0:
            fresh_gain = float(rec.measured_gain)
    if fresh_stats is not None:
        gate = decide(
            correctness_ok=True,
            baseline_tok_s=float(rec.baseline_tok_s),
            candidate_tok_s=fresh_stats[1],
            min_gain=learning_policy["min_gain"],
            noise_margin=learning_policy["noise_margin"],
            baseline_workload=_thaw(rec.workload),
            candidate_workload=_thaw(rec.workload),
            baseline_stddev=float(rec.baseline_stddev),
            candidate_stddev=fresh_stats[2])
        failed = gate["decision"] == "revert"
    elif fresh_gain is not None:
        failed = fresh_gain < learning_policy["min_gain"] \
            or rec.decision == "revert"
    else:
        failed = rec.decision == "revert"
    attr.update({
        # Credited = executions this record's learning credit
        # was earned on (fresh executions normally; the full set
        # for a historical audit penalty, which credits without
        # consuming). Consumed = executions removed from future
        # credit. The distinction is persisted exactly.
        "credited_execution_identities": sorted(
            [list(x) for x in (new_executions if consume
                               else candidate_executions)])
        if (consume or historical) else [],
        "consumed_execution_identities": sorted(
            [list(x) for x in candidate_executions]) if consume else [],
        "credit": credit, "attempts": credit,
        "gain": credit * fresh_gain if fresh_gain is not None else 0.0,
        "gain_weight": credit if fresh_gain is not None else 0.0,
        "fresh_gain": fresh_gain,
        "failure": credit if failed else 0.0,
        "correctness_failure": credit if not rec.correctness_ok else 0.0,
        "consume_credit": consume,
    })
    return attr, candidate_executions, new_executions

def _attribution_json(attr) -> str:
    return json.dumps(attr, sort_keys=True, separators=(",", ":"),
                      allow_nan=False)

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
        # malformed vocab is audit-only evidence, judged by the
        # verifier -- constructing the draft must not crash on it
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
    # Historical outcome preserved across policy migration (round-5
    # decision; round-6/7 audit learning). None for native records.
    historical_policy_version: str | None = None
    historical_decision: str | None = None
    historical_measured_gain: float | None = None
    historical_diagnostic_gain: float | None = None
    historical_correctness_ok: bool | None = None
    historical_reason: str | None = None
    historical_outcome_preserved: bool = False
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
        # A record validates under the fixed policy it was written
        # with (current, or a known prior policy awaiting ledger
        # migration). Unknown policy versions never validate.
        policy = _policy_for_version(self.policy_version)
        if self.policy_fingerprint != verification_policy_fingerprint(policy):
            raise ValueError("verification policy version/fingerprint "
                             "mismatch (fixed policy, not candidate-set)")
        if not _finite_number(self.min_gain) \
                or not _finite_number(self.noise_margin) \
                or float(self.min_gain) != policy["min_gain"] \
                or float(self.noise_margin) != policy["noise_margin"]:
            raise ValueError("min_gain/noise_margin contradict fixed policy")
        # historical fields are all-or-none and self-consistent
        hist = (self.historical_policy_version, self.historical_decision,
                self.historical_correctness_ok, self.historical_reason)
        if any(v is not None for v in hist) or \
                self.historical_outcome_preserved:
            if any(v is None for v in hist):
                raise ValueError("historical outcome fields incomplete")
            _policy_for_version(self.historical_policy_version)
            def _ver(v):
                try: return int(str(v).rsplit("/", 1)[1])
                except Exception: return -1
            if _ver(self.historical_policy_version) >= _ver(policy["version"]):
                raise ValueError("historical policy must predate record policy")
            validate_decision_gain(self.historical_decision,
                                   self.historical_measured_gain)
            if self.historical_diagnostic_gain is not None and \
                    not _valid_gain(self.historical_diagnostic_gain):
                raise ValueError("historical diagnostic gain invalid")
            if type(self.historical_correctness_ok) is not bool or \
                    not isinstance(self.historical_reason, str):
                raise ValueError("historical outcome fields invalid")
            if type(self.historical_outcome_preserved) is not bool:
                raise ValueError("historical_outcome_preserved must be bool")
            if self.historical_outcome_preserved and (
                    self.decision != self.historical_decision
                    or self.correctness_ok !=
                    self.historical_correctness_ok
                    or self.reason != self.historical_reason):
                raise ValueError(
                    "preserved historical outcome contradicts record")
        efp = _evidence_fingerprint(wfp, tfp, self.logits,
                                    self.timing_samples, self.bench_rows,
                                    plan=self.plan, policy=policy,
                                    candidate=self.candidate,
                                    area=self.area,
                                    gain_kind=self.gain_kind,
                                    effort=self.effort)
        if self.evidence_fingerprint != efp:
            raise ValueError("evidence_fingerprint mismatch (immutable)")
        derived = _derive_outcome(
            candidate=self.candidate, area=self.area,
            gain_kind=self.gain_kind, effort=self.effort,
            workload=self.workload, treatment=self.treatment,
            logits=self.logits, timing_samples=self.timing_samples,
            bench_rows=self.bench_rows, plan=self.plan, policy=policy)
        if self.historical_policy_version is not None:
            # Historical outcome fields are evidence-bound, never
            # assertions: they must equal the outcome derived from
            # this record's evidence under the historical policy.
            # A forged historical keep/gain/correctness/reason --
            # however self-consistent -- cannot override evidence,
            # and a failed/missing historical outcome earns nothing.
            hist_derived = _derive_outcome(
                candidate=self.candidate, area=self.area,
                gain_kind=self.gain_kind, effort=self.effort,
                workload=self.workload, treatment=self.treatment,
                logits=self.logits, timing_samples=self.timing_samples,
                bench_rows=self.bench_rows, plan=self.plan,
                policy=_policy_for_version(
                    self.historical_policy_version))
            for field_name, want in (
                    ("historical_decision", hist_derived["decision"]),
                    ("historical_correctness_ok",
                     hist_derived["correctness_ok"])):
                if getattr(self, field_name) != want:
                    raise ValueError(
                        f"{field_name} contradicts evidence-derived "
                        f"historical outcome {want!r}")
            for field_name, want in (
                    ("historical_measured_gain",
                     hist_derived["measured_gain"]),
                    ("historical_diagnostic_gain",
                     hist_derived["diagnostic_gain"])):
                got = getattr(self, field_name)
                if (got is None) != (want is None) or (
                        got is not None and (
                            not _finite_number(got)
                            or not math.isclose(float(got), want,
                                                rel_tol=1e-12,
                                                abs_tol=1e-15))):
                    raise ValueError(
                        f"{field_name} contradicts evidence-derived "
                        f"historical outcome {want!r}")
            if self.historical_outcome_preserved and \
                    not _historical_preserve_eligible(self):
                raise ValueError(
                    "preserved historical outcome is not eligible "
                    "for preservation (historical assertions cannot "
                    "override current evidence)")
        # Effective preservation is path-independent: an eligible
        # historical outcome that IS the record outcome validates
        # as preserved whether an intermediate migration set the
        # flag or not.
        preserved = bool(self.historical_outcome_preserved
                         or _historical_learning(self))
        expected_decision = self.historical_decision if preserved \
            else derived["decision"]
        if expected_decision != self.decision:
            raise ValueError(f"decision {self.decision!r} contradicts "
                             f"evidence-derived {derived['decision']!r}")
        dg = self.historical_measured_gain if preserved \
            else derived["measured_gain"]
        mg = self.measured_gain
        if (dg is None) != (mg is None) or (
                dg is not None and not math.isclose(float(mg), dg,
                                                    rel_tol=1e-12, abs_tol=1e-15)):
            raise ValueError(f"measured_gain {mg!r} contradicts "
                             f"sample-derived {dg!r}")
        # Reason wording is exact for current-policy records;
        # older-era wording migrates as an annotation (decision/
        # gain/correctness remain evidence-bound, provenance and
        # identity bind the text).
        if not self.reason:
            raise ValueError("reason must be non-empty")
        if _policy_is_current(policy) and not preserved and \
                self.reason != derived["reason"]:
            raise ValueError("reason contradicts evidence-derived reason")
        expected_correct = self.historical_correctness_ok if preserved \
            else derived["correctness_ok"]
        if type(self.correctness_ok) is not bool or \
                self.correctness_ok != expected_correct:
            raise ValueError("correctness_ok contradicts evidence")
        dd = self.historical_diagnostic_gain if preserved \
            else derived["diagnostic_gain"]
        md = self.diagnostic_gain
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
                atol=policy["atol"], rtol=policy["rtol"],
                require_argmax=True)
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
            try:
                vocab = _workload_vocab(self.workload)
            except ValueError:
                vocab = None
            if vocab != meta["shape"][-1] and not preserved:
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
                "candidate_stddev": float(self.candidate_stddev),
                **({"historical_policy_version":
                    self.historical_policy_version,
                    "historical_decision": self.historical_decision,
                    "historical_measured_gain":
                    (float(self.historical_measured_gain)
                     if self.historical_measured_gain is not None else None),
                    "historical_diagnostic_gain":
                    (float(self.historical_diagnostic_gain)
                     if self.historical_diagnostic_gain is not None else None),
                    "historical_correctness_ok":
                    self.historical_correctness_ok,
                    "historical_reason": self.historical_reason,
                    "historical_outcome_preserved":
                    self.historical_outcome_preserved}
                   if self.historical_policy_version is not None else {})}

    def canonical_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True,
                          separators=(",", ":"), allow_nan=False)

    def identity_json(self) -> str:
        """Attempt identity: everything except ts/state, so a retry
        with a new timestamp is the same attempt."""
        d = self.to_dict(); d.pop("ts"); d.pop("state")
        d.pop("note", None)  # audit note: never identity, never dedup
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
        unknown = set(d) - required - {"effort", "note", "plan",
            "bench_artifact_hashes", "historical_policy_version",
            "historical_decision", "historical_measured_gain",
            "historical_diagnostic_gain", "historical_correctness_ok",
            "historical_reason", "historical_outcome_preserved"}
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
                   historical_policy_version=d.get(
                       "historical_policy_version"),
                   historical_decision=d.get("historical_decision"),
                   historical_measured_gain=d.get(
                       "historical_measured_gain"),
                   historical_diagnostic_gain=d.get(
                       "historical_diagnostic_gain"),
                   historical_correctness_ok=d.get(
                       "historical_correctness_ok"),
                   historical_reason=d.get("historical_reason"),
                   historical_outcome_preserved=d.get(
                       "historical_outcome_preserved", False),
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
        # Stamp correctness evidence with the execution identity it
        # belongs to, so it can never be paired with performance
        # evidence from a different model/prompt/build.
        _w = _thaw(draft.workload); _t = _thaw(draft.treatment)
        _psha, _pid, _pth = _prompt_identity(_w)
        logits = {**logits,
                  "model_sha256": _w.get("model_sha256"),
                  "seed": _w.get("seed"),
                  "workload_fingerprint": draft.workload_fingerprint}
        if _psha is not None and _psha != "contradictory":
            logits["prompt_sha256"] = _psha
        if _pid is not None:
            logits["prompt_id"] = _pid
        if _pth is not None and _pth != "contradictory":
            logits["prompt_token_hash"] = _pth
        for _arm in ("baseline", "candidate"):
            _commit, _exe = _arm_build_identity(_t, _arm)
            if _commit is not None:
                logits[f"{_arm}_build_commit"] = _commit
            if _exe is not None:
                logits[f"{_arm}_executable_sha256"] = _exe
        # Separate correctness-artifact identity block.
        logits["correctness_identity"] = \
            _expected_correctness_identity(
            logits, _w, _t, bench_rows=draft.bench_rows)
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
                plan=draft.plan, candidate=draft.candidate,
                area=draft.area, gain_kind=draft.gain_kind,
                effort=draft.effort),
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
    already in the store and recompute to that summary.

    Relational consistency is validated in bulk on every replay:
    columns vs embedded record, canonical JSON exactness, duplicate
    evidence, artifact-table hashes, measurement reservations (kept
    experiments only; rejected experiments reserve nothing; baseline
    measurement reuse with identical original record is legitimate),
    and attempt-ID aliases from evidence dedup (a deduped attempt ID
    is reserved forever and cannot be reused for different evidence).
    Records written under a prior fixed policy are validated under
    that policy, then migrated: re-derived under the current policy
    and rewritten, so an old database replays instead of bricking."""
    SCHEMA_VERSION = 15
    _TABLE_ORDER = ("experiment_records", "logits_artifacts",
                    "bench_artifacts", "measurement_ids",
                    "attempt_aliases", "learning_events",
                    "migration_provenance", "supplement_identities")
    _REQUIRED_COLUMNS = {
        "experiment_records": {"attempt_id", "canonical_json",
            "workload_fingerprint", "treatment_fingerprint",
            "decision", "area", "gain_kind", "measured_gain", "ts",
            "state", "evidence_fingerprint"},
        "logits_artifacts": {"sha256", "nbytes", "data"},
        "bench_artifacts": {"sha256", "canonical_json"},
        "measurement_ids": {"measurement_id", "evidence_fingerprint",
            "attempt_id", "measurement_fingerprint",
            "correctness_fingerprint", "prompt_fingerprint"},
        "attempt_aliases": {"attempt_id", "canonical_attempt_id",
            "identity_json"},
        "learning_events": {"seq", "attempt_id",
            "evidence_fingerprint", "identity_json",
            "attribution_json"},
        "migration_provenance": {"attempt_id",
            "historical_policy_version", "pre_identity_json",
            "pre_evidence_fingerprint", "post_identity_json"},
        "supplement_identities": {"canonical_attempt_id",
            "declarations_json"},
    }
    # Columns a genuine legacy DB may lack (added by migration).
    _LEGACY_MISSING_COLUMNS = {
        "experiment_records": {"workload_fingerprint",
            "treatment_fingerprint", "state", "evidence_fingerprint"},
        "measurement_ids": {"measurement_fingerprint",
                            "correctness_fingerprint",
                            "prompt_fingerprint"},
        "learning_events": {"attribution_json"},
    }
    def __init__(self, path):
        # Canonical DB identity: a symlinked path is the same
        # ledger (same lock) as the real path.
        self.path = _canonical_db_path(path)
        self._schema_migrating = False
        # Schema creation/migration is serialized cross-process:
        # concurrent first-open cannot race CREATE/ALTER.
        with _file_lock(Path(str(self.path) + ".ledger.lock")):
            self._schema_init()

    def _verify_schema_shape(self, con, tables, version):
        """Deleted tables/columns are corruption, never silently
        recreated. A durable schema version says exactly what must
        exist; a legacy (version 0) DB must be era-consistent --
        a later table present while an earlier one is missing is
        deletion, not an old database."""
        if version > self.SCHEMA_VERSION:
            raise ValueError(
                f"ledger schema version {version} newer than "
                f"supported {self.SCHEMA_VERSION} (relational)")
        if tables and "experiment_records" not in tables:
            raise ValueError(
                "ledger schema corrupted: experiment_records "
                "missing while other tables exist (deleted table, "
                "relational)")
        round11 = {"learning_events", "migration_provenance"}
        if 0 < len(round11 & tables) < 2:
            raise ValueError(
                "ledger schema corrupted: learning_events/"
                "migration_provenance partially missing (deleted "
                "table, relational)")
        if version == self.SCHEMA_VERSION:
            missing = [t for t in self._TABLE_ORDER if t not in tables]
            if missing:
                raise ValueError(
                    f"ledger schema corrupted: table(s) {missing} "
                    "deleted from a schema-version-"
                    f"{self.SCHEMA_VERSION} database (relational)")
        elif tables:
            present_idx = [self._TABLE_ORDER.index(t)
                           for t in self._TABLE_ORDER if t in tables]
            for i in range(max(present_idx)):
                if self._TABLE_ORDER[i] not in tables:
                    raise ValueError(
                        "ledger schema corrupted: table "
                        f"{self._TABLE_ORDER[i]!r} missing while "
                        "later tables exist (deleted table, "
                        "relational)")
        for table in tables & set(self._REQUIRED_COLUMNS):
            cols = {r[1] for r in con.execute(
                f"PRAGMA table_info({table})")}
            missing = self._REQUIRED_COLUMNS[table] - cols
            allowed = set() if version == self.SCHEMA_VERSION else \
                self._LEGACY_MISSING_COLUMNS.get(table, set())
            if missing - allowed:
                raise ValueError(
                    f"ledger schema corrupted: {table} column(s) "
                    f"{sorted(missing - allowed)} deleted "
                    "(relational)")

    def _schema_init(self):
        """Atomic schema migration with a durable schema version
        (PRAGMA user_version). Schema DDL, record migration,
        learning-event/attribution/provenance backfill and the
        version bump commit in ONE transaction: a crash or a
        corrupt record mid-migration rolls the database back to
        exactly its pre-migration state, never a half-migrated
        schema with the backfill flag lost."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._schema_migrated = False
        self._pre_schema_version = None
        self._added_columns = set()
        self._added_tables = set()
        self._legacy_round11_backfill = False
        with self._connect() as con:
            con.execute("BEGIN IMMEDIATE")
            try:
                tables = {r[0] for r in con.execute(
                    "SELECT name FROM sqlite_master "
                    "WHERE type='table' AND name NOT LIKE 'sqlite_%'")}
                version = con.execute(
                    "PRAGMA user_version").fetchone()[0]
                if type(version) is not int or version < 0:
                    raise ValueError(
                        f"ledger schema version {version!r} corrupt "
                        "(relational)")
                self._verify_schema_shape(con, tables, version)
                self._pre_schema_version = version
                if version == self.SCHEMA_VERSION:
                    con.commit()
                    return
                # ---- migration (legacy or fresh), one transaction
                self._schema_migrating = True
                self._schema_migrated = True
                round11 = {"learning_events", "migration_provenance"}
                self._legacy_round11_backfill = bool(
                    "experiment_records" in tables
                    and not (round11 & tables))
                con.execute("""CREATE TABLE IF NOT EXISTS
                    experiment_records (
                    attempt_id TEXT PRIMARY KEY,
                    canonical_json TEXT NOT NULL,
                    workload_fingerprint TEXT,
                    treatment_fingerprint TEXT,
                    decision TEXT NOT NULL,
                    area TEXT NOT NULL,
                    gain_kind TEXT NOT NULL,
                    measured_gain REAL,
                    ts REAL NOT NULL,
                    state TEXT,
                    evidence_fingerprint TEXT)""")
                if "experiment_records" not in tables:
                    self._added_tables.add("experiment_records")
                cols = {r[1] for r in con.execute(
                    "PRAGMA table_info(experiment_records)")}
                for col, decl in (("workload_fingerprint", "TEXT"),
                                  ("treatment_fingerprint", "TEXT"),
                                  ("state", "TEXT"),
                                  ("evidence_fingerprint", "TEXT")):
                    if col not in cols:
                        con.execute(
                            f"ALTER TABLE experiment_records "
                            f"ADD COLUMN {col} {decl}")
                        self._added_columns.add(col)
                for table, ddl in (
                    ("logits_artifacts", """CREATE TABLE IF NOT EXISTS
                        logits_artifacts (sha256 TEXT PRIMARY KEY,
                        nbytes INTEGER NOT NULL, data BLOB NOT NULL)"""),
                    ("bench_artifacts", """CREATE TABLE IF NOT EXISTS
                        bench_artifacts (sha256 TEXT PRIMARY KEY,
                        canonical_json TEXT NOT NULL)"""),
                    ("measurement_ids", """CREATE TABLE IF NOT EXISTS
                        measurement_ids (measurement_id TEXT PRIMARY KEY,
                        evidence_fingerprint TEXT NOT NULL,
                        attempt_id TEXT NOT NULL,
                        measurement_fingerprint TEXT,
                        correctness_fingerprint TEXT,
                        prompt_fingerprint TEXT)"""),
                    ("attempt_aliases", """CREATE TABLE IF NOT EXISTS
                        attempt_aliases (attempt_id TEXT PRIMARY KEY,
                        canonical_attempt_id TEXT NOT NULL,
                        identity_json TEXT NOT NULL)"""),
                    ("learning_events", """CREATE TABLE IF NOT EXISTS
                        learning_events (seq INTEGER PRIMARY KEY
                        AUTOINCREMENT,
                        attempt_id TEXT UNIQUE NOT NULL,
                        evidence_fingerprint TEXT NOT NULL,
                        identity_json TEXT NOT NULL,
                        attribution_json TEXT)"""),
                    ("migration_provenance", """CREATE TABLE IF NOT
                        EXISTS migration_provenance (
                        attempt_id TEXT PRIMARY KEY,
                        historical_policy_version TEXT NOT NULL,
                        pre_identity_json TEXT NOT NULL,
                        pre_evidence_fingerprint TEXT NOT NULL,
                        post_identity_json TEXT NOT NULL)"""),
                    ("supplement_identities", """CREATE TABLE IF NOT
                        EXISTS supplement_identities (
                        canonical_attempt_id TEXT PRIMARY KEY,
                        declarations_json TEXT NOT NULL)""")):
                    if table not in tables:
                        self._added_tables.add(table)
                    con.execute(ddl)
                mcols = {r[1] for r in con.execute(
                    "PRAGMA table_info(measurement_ids)")}
                if "measurement_fingerprint" not in mcols:
                    con.execute("ALTER TABLE measurement_ids ADD "
                                "COLUMN measurement_fingerprint TEXT")
                    self._added_columns.add("measurement_fingerprint")
                if "correctness_fingerprint" not in mcols:
                    con.execute("ALTER TABLE measurement_ids ADD "
                                "COLUMN correctness_fingerprint TEXT")
                    self._added_columns.add("correctness_fingerprint")
                if "prompt_fingerprint" not in mcols:
                    con.execute("ALTER TABLE measurement_ids ADD "
                                "COLUMN prompt_fingerprint TEXT")
                    self._added_columns.add("prompt_fingerprint")
                ecols = {r[1] for r in con.execute(
                    "PRAGMA table_info(learning_events)")}
                if "attribution_json" not in ecols:
                    con.execute("ALTER TABLE learning_events ADD "
                                "COLUMN attribution_json TEXT")
                    self._added_columns.add("attribution_json")
                # Record migration + backfills in the SAME
                # transaction; any corruption rolls back DDL too.
                self._load_all(con)
                con.execute(
                    f"PRAGMA user_version = {self.SCHEMA_VERSION}")
                con.commit()
            except BaseException:
                con.rollback()
                raise
            finally:
                self._schema_migrating = False

    def _assert_schema_current(self, con):
        """Schema version/shape are revalidated on EVERY load, not
        only at open: a version changed after open (lowered to
        force a laundering migration, raised, or tables/columns
        deleted) is relational corruption, never silently
        repaired by the next read."""
        if getattr(self, "_schema_migrating", False):
            return
        version = con.execute("PRAGMA user_version").fetchone()[0]
        if version != self.SCHEMA_VERSION:
            raise ValueError(
                f"ledger schema version {version!r} changed after "
                f"open (expected {self.SCHEMA_VERSION}; relational "
                "corruption, not a migration)")
        tables = {r[0] for r in con.execute(
            "SELECT name FROM sqlite_master WHERE type='table' "
            "AND name NOT LIKE 'sqlite_%'")}
        self._verify_schema_shape(con, tables, version)

    def _connect(self):
        con = sqlite3.connect(self.path, timeout=30.0)
        # DELETE journal, not WAL: WAL sidecars are pathname-
        # specific, so a hardlinked DB opened under its other
        # name gets a second -wal and disk I/O errors. The
        # ledger is lock-serialized; WAL buys nothing here.
        con.execute("PRAGMA journal_mode=DELETE")
        con.execute("PRAGMA synchronous=FULL")
        return con

    @staticmethod
    def _experiment_identity(rec) -> str:
        """Version-independent experiment identity: evidence only,
        policy/outcome/historical annotations and era-added
        declarations normalized away. Alias/event identity stored
        in the DB is this form, so migration never rewrites it and
        a migrated retry resolves to the canonical record."""
        return _version_independent_identity(rec)

    @staticmethod
    def _full_experiment_identity(rec) -> str:
        """Full record identity incl. policy/outcome annotations;
        used only for migration provenance pre/post audit."""
        d = rec.to_dict() if hasattr(rec, "to_dict") else dict(rec)
        for k in ("ts", "state", "attempt_id", "note"):
            d.pop(k, None)
        return json.dumps(d, sort_keys=True, separators=(",", ":"),
                          allow_nan=False)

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
            if not isinstance(row, dict):
                row = {}
            for sha, record in zip(hashes, row.get("records") or []):
                stored = con.execute(
                    "SELECT canonical_json FROM bench_artifacts "
                    "WHERE sha256=?", (sha,)).fetchone()
                if stored is None:
                    raise ValueError(f"original bench artifact {arm} "
                                     f"{sha[:12]}... not in artifact store")
                try:
                    stored_rec = json.loads(
                        stored[0],
                        object_pairs_hook=_reject_duplicate_keys)
                except Exception as e:
                    raise ValueError(f"bench artifact {arm} corrupted "
                                     f"(unparseable): {e}")
                if stored_rec != record:
                    raise ValueError(f"bench artifact {arm} corrupted "
                                     "(stored original != embedded record)")
        raws = self._load_artifacts(con, rec)
        full = replace(rec, reference_logits_raw=raws["reference"],
                       candidate_logits_raw=raws["candidate"])
        full.validate()
        return full

    def _migrate_record(self, rec):
        """Re-derive a prior-policy record under the current policy,
        preserving historical outcomes where the rules changed
        meaning: a round-5 decision survives migration (it was valid
        under the policy it was written with), valid historical
        losses keep their learning, and a round-6/7 audit-only
        revert keeps the learning penalty it carried before the
        round-8 audit/learning split (round-8/9 audits gain no
        retroactive penalty). A later keep that no longer meets
        strict evidence still downgrades, and historical fields
        must equal the evidence-derived historical outcome."""
        derived = _derive_outcome(
            candidate=rec.candidate, area=rec.area,
            gain_kind=rec.gain_kind, effort=rec.effort,
            workload=rec.workload, treatment=rec.treatment,
            logits=rec.logits, timing_samples=rec.timing_samples,
            bench_rows=rec.bench_rows, plan=rec.plan,
            policy=VERIFICATION_POLICY)
        prior = rec.policy_version
        historical_version = rec.historical_policy_version or prior
        historical = {
            "historical_policy_version": historical_version,
            "historical_decision": (rec.historical_decision
                                    if rec.historical_decision is not None
                                    else rec.decision),
            "historical_measured_gain": (
                rec.historical_measured_gain
                if rec.historical_policy_version is not None
                else rec.measured_gain),
            "historical_diagnostic_gain": (
                rec.historical_diagnostic_gain
                if rec.historical_policy_version is not None
                else rec.diagnostic_gain),
            "historical_correctness_ok": (
                rec.historical_correctness_ok
                if rec.historical_correctness_ok is not None
                else rec.correctness_ok),
            "historical_reason": (rec.historical_reason
                                  if rec.historical_reason is not None
                                  else rec.reason),
        }
        # Preservation is recomputed from eligibility under the
        # CURRENT policy, never retained from an intermediate
        # migration: stepwise and direct migration of the same
        # evidence must land on the same outcome and learning.
        # (Retaining the flag made learning migration-path
        # dependent: v10 -> v11 left preserved=False because v11
        # could still derive the keep, then v11 -> current
        # downgraded it, while direct v10 -> current preserved
        # it.) A downgraded keep is still never resurrected:
        # eligibility itself requires valid historical evidence
        # failing current rules only on new-era declarations.
        # Namespace probe, not replace(): the historical policy
        # may equal the record's own prior policy at this instant,
        # which validate() rightly rejects on a real record.
        probe = types.SimpleNamespace(
            candidate=rec.candidate, area=rec.area,
            gain_kind=rec.gain_kind, effort=rec.effort,
            workload=rec.workload, treatment=rec.treatment,
            logits=rec.logits, timing_samples=rec.timing_samples,
            bench_rows=rec.bench_rows, plan=rec.plan,
            historical_policy_version=historical_version,
            historical_decision=historical["historical_decision"],
            historical_outcome_preserved=False)
        preserve = _historical_preserve_eligible(probe)
        outcome = historical if preserve else derived
        return replace(
            rec,
            decision=(outcome["historical_decision"] if preserve
                      else derived["decision"]),
            measured_gain=(outcome["historical_measured_gain"]
                           if preserve else derived["measured_gain"]),
            diagnostic_gain=(outcome["historical_diagnostic_gain"]
                             if preserve
                             else derived["diagnostic_gain"]),
            correctness_ok=(outcome["historical_correctness_ok"]
                            if preserve else derived["correctness_ok"]),
            reason=(outcome["historical_reason"] if preserve
                    else derived["reason"]),
            baseline_tok_s=derived["baseline_tok_s"],
            candidate_tok_s=derived["candidate_tok_s"],
            baseline_stddev=derived["baseline_stddev"],
            candidate_stddev=derived["candidate_stddev"],
            state=ExperimentState.COMMITTED,
            policy_version=VERIFICATION_POLICY["version"],
            policy_fingerprint=verification_policy_fingerprint(),
            evidence_fingerprint=_evidence_fingerprint(
                rec.workload_fingerprint, rec.treatment_fingerprint,
                rec.logits, rec.timing_samples, rec.bench_rows,
                plan=rec.plan, policy=VERIFICATION_POLICY,
                candidate=rec.candidate, area=rec.area,
                gain_kind=rec.gain_kind, effort=rec.effort),
            min_gain=VERIFICATION_POLICY["min_gain"],
            noise_margin=VERIFICATION_POLICY["noise_margin"],
            historical_outcome_preserved=preserve, **historical)

    def _expected_reservations(self, recs):
        """measurement_id -> (measurement_fp, evidence_fp,
        attempt_id, correctness_fp) from reserving outcomes
        (keeps, valid losses, and pre-round-8 audit penalties
        whose era reserved their executions), first reserver wins
        in insertion order. Current-policy malformed audits
        reserve nothing. The same ID with a conflicting
        correctness artifact is corrupt however identical the
        bench original is."""
        expected = {}
        for rec in recs:
            if not _reserves_measurements(rec):
                continue
            bindings = _correctness_measurement_bindings(rec)
            prompts = _measurement_prompt_bindings(rec)
            for mid, mfp in _measurement_fingerprints(rec.bench_rows).items():
                cfp = bindings.get(mid)
                pfp = prompts.get(mid)
                if mid in expected and (
                        expected[mid][0] != mfp
                        or expected[mid][3] != cfp
                        or _prompt_bindings_conflict(
                            expected[mid][4], pfp)):
                    raise ValueError(
                        f"measurement_id {mid!r} reserved for two "
                        "different measurement records, conflicting "
                        "correctness artifacts, or different prompt "
                        "identities (relational)")
                if mid in expected:
                    if expected[mid][4] is None and pfp is not None:
                        # Correction supplement: era reservation
                        # bound no prompt; the corrected record
                        # supplements it and the binding persists.
                        expected[mid] = (*expected[mid][:4], pfp)
                else:
                    expected[mid] = (mfp, rec.evidence_fingerprint,
                                     rec.attempt_id, cfp, pfp)
        return expected

    def _load_all(self, con):
        """Bulk replay with full relational consistency. Caller owns
        the transaction (migration writes happen here). Returns
        (records, aliases, learning_events) with records committed
        + recomputed. Learning events and migration provenance are
        validated relationally in the same transaction."""
        self._assert_schema_current(con)
        rows = con.execute(
            "SELECT attempt_id, canonical_json, workload_fingerprint,"
            " treatment_fingerprint, decision, area, gain_kind,"
            " measured_gain, ts, state, evidence_fingerprint"
            " FROM experiment_records ORDER BY rowid").fetchall()  # insertion order: ts may be out of order, reservations are first-come
        recs, seen_evidence, migrated_any = [], {}, False
        pre_recs, pre_identity, migrated_ids = [], {}, set()
        pre_evidence, converted_alias = {}, {}
        for row in rows:
            (pk, canon, wfp, tfp, decision, area, gain_kind,
             measured_gain, ts, state_col, efp_col) = row
            try:
                d = json.loads(canon,
                               object_pairs_hook=_reject_duplicate_keys,
                               parse_constant=lambda name: (_ for _ in ()).throw(
                                   ValueError(f"non-finite literal {name}")))
            except Exception as e:
                raise ValueError(f"experiment record {pk!r} canonical_json "
                                 f"unparseable/duplicate keys: {e}")
            if isinstance(d, dict) and d.get("attempt_id") != pk:
                raise ValueError("SQLite PK != embedded attempt_id")
            if not isinstance(canon, str) or not isinstance(d, dict) \
                    or d.get("state") not in ("verified", "committed"):
                # A corrupted audit record is relational corruption:
                # it raises, it is never silently skipped (skipping
                # would erase audit history and diverge live/replay).
                raise ValueError(
                    f"experiment record {pk!r} corrupted: canonical "
                    "record is not a verified/committed experiment")
            rec = VerifiedExperiment.from_dict(d)
            # columns must agree with the embedded record, exactly
            col_expect = {
                "workload_fingerprint": (wfp, rec.workload_fingerprint),
                "treatment_fingerprint": (tfp, rec.treatment_fingerprint),
                "decision": (decision, rec.decision),
                "area": (area, rec.area),
                "gain_kind": (gain_kind, rec.gain_kind),
                "measured_gain": (measured_gain,
                                  float(rec.measured_gain)
                                  if rec.measured_gain is not None else None),
                "ts": (ts, float(rec.ts)),
                "evidence_fingerprint": (efp_col, rec.evidence_fingerprint),
            }
            prior_policy = not _policy_is_current(
                _policy_for_version(rec.policy_version))
            for col, (got, want) in col_expect.items():
                if got is None and col in ("workload_fingerprint",
                                           "treatment_fingerprint",
                                           "evidence_fingerprint"):
                    if col in self._added_columns or prior_policy:
                        continue  # genuine pre-column schema / migration
                    raise ValueError(
                        f"SQLite column {col} is NULL (relational "
                        "consistency); fingerprints are never silently "
                        "repaired")
                if got != want or (col in ("measured_gain", "ts")
                                   and got is not None
                                   and type(got) not in (int, float)):
                    raise ValueError(
                        f"SQLite column {col}={got!r} contradicts embedded "
                        f"record {want!r} (relational consistency)")
            if state_col is None and "state" not in self._added_columns \
                    and not prior_policy:
                raise ValueError("SQLite state column is NULL "
                                 "(relational consistency)")
            if state_col is not None and state_col != d["state"] and not (
                    state_col == "committed" and d["state"] == "verified"):
                raise ValueError("SQLite state column contradicts embedded "
                                 "record (relational consistency)")
            if canon != rec.canonical_json() and not prior_policy:
                # Prior-policy records (round 5) predate plan/artifact
                # keys in canonical form; they are rewritten below.
                raise ValueError("canonical_json is not the canonical form "
                                 "of the embedded record (relational)")
            full = self._recompute(con, rec)
            pre_recs.append(full._with_state(ExperimentState.COMMITTED))
            pre_identity[full.attempt_id] = \
                self._full_experiment_identity(full)
            pre_evidence[full.attempt_id] = full.evidence_fingerprint
            pre_full = full
            if prior_policy:
                full = self._migrate_record(full)
                migrated_any = True
                migrated_ids.add(full.attempt_id)
                con.execute(
                    "UPDATE experiment_records SET canonical_json=?,"
                    " decision=?, measured_gain=?, state=?,"
                    " evidence_fingerprint=?, workload_fingerprint=?,"
                    " treatment_fingerprint=? WHERE attempt_id=?",
                    (full.canonical_json(), full.decision,
                     float(full.measured_gain)
                     if full.measured_gain is not None else None,
                     "committed", full.evidence_fingerprint,
                     full.workload_fingerprint, full.treatment_fingerprint,
                     full.attempt_id))
                # Durable provenance, written in the migration
                # transaction itself: historical annotations in
                # canonical JSON alone prove nothing.
                existing_prov = con.execute(
                    "SELECT historical_policy_version FROM "
                    "migration_provenance WHERE attempt_id=?",
                    (full.attempt_id,)).fetchone()
                if existing_prov is None:
                    con.execute(
                        "INSERT INTO migration_provenance (attempt_id,"
                        " historical_policy_version, pre_identity_json,"
                        " pre_evidence_fingerprint, post_identity_json)"
                        " VALUES (?,?,?,?,?)",
                        (full.attempt_id,
                         full.historical_policy_version,
                         pre_identity[full.attempt_id],
                         pre_evidence[full.attempt_id],
                         self._full_experiment_identity(full)))
                else:
                    con.execute(
                        "UPDATE migration_provenance SET "
                        "post_identity_json=? WHERE attempt_id=?",
                        (self._full_experiment_identity(full),
                         full.attempt_id))
            elif self._added_columns and (wfp is None or tfp is None
                                          or efp_col is None
                                          or state_col is None):
                con.execute(
                    "UPDATE experiment_records SET workload_fingerprint=?,"
                    " treatment_fingerprint=?, evidence_fingerprint=?,"
                    " state=? WHERE attempt_id=?",
                    (full.workload_fingerprint, full.treatment_fingerprint,
                     full.evidence_fingerprint, d["state"], pk))
            full = full._with_state(ExperimentState.COMMITTED)
            canonical = seen_evidence.get(full.evidence_fingerprint)
            if canonical is not None:
                # Identical evidence becoming identical only through
                # migration in this load is a valid alias, not a
                # duplicate canonical record: convert it durably.
                if _same_experiment(canonical, full) and (
                        full.attempt_id in migrated_ids
                        or canonical.attempt_id in migrated_ids):
                    converted_alias[full.attempt_id] = \
                        canonical.attempt_id
                    con.execute("DELETE FROM experiment_records "
                                "WHERE attempt_id=?", (full.attempt_id,))
                    con.execute(
                        "INSERT OR IGNORE INTO attempt_aliases "
                        "(attempt_id, canonical_attempt_id, identity_json)"
                        " VALUES (?,?,?)",
                        (full.attempt_id, canonical.attempt_id,
                         self._experiment_identity(canonical)))
                    con.execute("DELETE FROM learning_events "
                                "WHERE attempt_id=?", (full.attempt_id,))
                    con.execute("DELETE FROM migration_provenance "
                                "WHERE attempt_id=?", (full.attempt_id,))
                    continue
                raise ValueError(
                    "duplicate evidence_fingerprint across canonical "
                    "records (dedup must alias, not duplicate)")
            seen_evidence[full.evidence_fingerprint] = full
            recs.append(full)
        # artifact tables: every stored artifact hashes to its key
        for sha, nbytes, data in con.execute(
                "SELECT sha256, nbytes, data FROM logits_artifacts"):
            if type(nbytes) is not int or nbytes != len(data) or \
                    hashlib.sha256(bytes(data)).hexdigest() != sha:
                raise ValueError("logits artifact table corrupted "
                                 "(hash/size mismatch, relational)")
        for sha, canon in con.execute(
                "SELECT sha256, canonical_json FROM bench_artifacts"):
            try:
                rec_d = json.loads(canon,
                                   object_pairs_hook=_reject_duplicate_keys)
                digest = hashlib.sha256(json.dumps(
                    _canonical(rec_d), sort_keys=True,
                    separators=(",", ":")).encode()).hexdigest()
            except Exception as e:
                raise ValueError(f"bench artifact table corrupted: {e}")
            if digest != sha or canon != json.dumps(rec_d, sort_keys=True):
                raise ValueError("bench artifact table corrupted "
                                 "(hash/canonical mismatch, relational)")
        # attempt aliases: canonical exists, identity matches, alias
        # is not itself a canonical attempt
        by_id = {r.attempt_id: r for r in recs}
        aliases = {}
        for alias_id, canonical_id, identity in con.execute(
                "SELECT attempt_id, canonical_attempt_id, identity_json"
                " FROM attempt_aliases"):
            if alias_id in by_id:
                raise ValueError(f"attempt alias {alias_id!r} collides with "
                                 "a canonical attempt (relational)")
            if canonical_id in converted_alias:
                canonical_id = converted_alias[canonical_id]
                con.execute("UPDATE attempt_aliases SET "
                            "canonical_attempt_id=? WHERE attempt_id=?",
                            (canonical_id, alias_id))
            canonical = by_id.get(canonical_id)
            if canonical is None:
                raise ValueError(f"attempt alias {alias_id!r} points at "
                                 "missing canonical attempt (relational)")
            want = self._experiment_identity(canonical)
            if identity != want:
                # Legacy stored identity was the full record form.
                # Rewrite ONLY during schema migration (or when the
                # canonical record migrated in this load) and only
                # if its version-independent core is exactly the
                # canonical evidence. Tampered evidence identity
                # is corruption, never laundered.
                _legacy_same = False
                try:
                    _legacy_same = _core_experiment_identity(
                        json.loads(identity), migration=True) == want
                except Exception:
                    _legacy_same = False
                if _legacy_same and (getattr(
                        self, "_schema_migrating", False)
                        or canonical_id in migrated_ids):
                    con.execute("UPDATE attempt_aliases SET "
                                "identity_json=? WHERE attempt_id=?",
                                (want, alias_id))
                else:
                    raise ValueError(
                        f"attempt alias {alias_id!r} identity "
                        "contradicts canonical record (relational)")
            aliases[alias_id] = canonical_id
        # Supplement identity persisted: declarations a modern
        # retry supplemented against an era canonical record are
        # durable, so a second retry-alias with contradictory
        # hashes rejects instead of aliasing absent-vs-complete.
        self._supplements = {}
        for canon_id, decl_json in con.execute(
                "SELECT canonical_attempt_id, declarations_json "
                "FROM supplement_identities"):
            if canon_id in converted_alias:
                new_id = converted_alias[canon_id]
                con.execute(
                    "UPDATE supplement_identities SET "
                    "canonical_attempt_id=? "
                    "WHERE canonical_attempt_id=?",
                    (new_id, canon_id))
                canon_id = new_id
            canonical = by_id.get(canon_id)
            if canonical is None:
                raise ValueError(
                    f"supplement identity for {canon_id!r} points "
                    "at missing canonical attempt (relational)")
            try:
                decl = json.loads(
                    decl_json,
                    object_pairs_hook=_reject_duplicate_keys)
            except Exception as e:
                raise ValueError(
                    f"supplement identity for {canon_id!r} corrupt "
                    f"(unparseable): {e}")
            if not isinstance(decl, dict) or not decl or \
                    decl_json != json.dumps(
                        decl, sort_keys=True,
                        separators=(",", ":"), allow_nan=False):
                raise ValueError(
                    f"supplement identity for {canon_id!r} corrupt "
                    "(not canonical declarations, relational)")
            canon_decl = _era_declarations(canonical)
            bad = [k for k, v in decl.items()
                   if k in canon_decl and canon_decl[k] != v]
            if bad:
                raise ValueError(
                    f"supplement identity for {canon_id!r} "
                    f"contradicts canonical declarations "
                    f"{sorted(bad)} (relational)")
            for k, v in decl.items():
                if ("hash" in k or "sha256" in k
                        or "fingerprint" in k) and \
                        isinstance(v, str) and \
                        not _valid_fingerprint(v):
                    raise ValueError(
                        f"supplement identity for {canon_id!r} "
                        f"carries invalid/zero fingerprint {k} "
                        "(relational)")
            self._supplements[canon_id] = decl
        # measurement reservations: exact relational match, rebuilt
        # only on schema/policy migration
        expected = self._expected_reservations(recs)
        actual = {mid: (mfp, efp, aid, cfp, pfp)
                  for mid, efp, aid, mfp, cfp, pfp in con.execute(
            "SELECT measurement_id, evidence_fingerprint, attempt_id,"
            " measurement_fingerprint, correctness_fingerprint,"
            " prompt_fingerprint FROM measurement_ids")}
        if migrated_any or self._schema_migrated:
            # Rebuild is bound to evidence, not a laundering step:
            # stored reservations must already agree with the
            # pre- or post-migration records (NULL measurement
            # fingerprint only where that column/schema predates
            # it). Extra, missing, or repointed reservations for
            # non-migrated records raise even during migration.
            if "measurement_ids" not in self._added_tables:
                def _pre_reserves(r):
                    if r.decision == "keep":
                        return True
                    if _evidence_complete(
                            r, _policy_for_version(r.policy_version)):
                        return True
                    # Genuine pre-round-8 audit: penalty era, its
                    # executions were reserved then. A round-6
                    # audit reservation in an era DB is genuine
                    # relational state, not corruption to brick
                    # migration on -- and not an ID to free.
                    return r.policy_version in (
                        "gas-giant-verification/5",
                        "gas-giant-verification/6",
                        "gas-giant-verification/7")
                expected_pre = {}
                for r in pre_recs:
                    if not _pre_reserves(r):
                        continue
                    _bindings = _correctness_measurement_bindings(r)
                    _prompts = _measurement_prompt_bindings(r)
                    for mid, mfp in _measurement_fingerprints(
                            r.bench_rows).items():
                        _pfp = _prompts.get(mid)
                        if mid in expected_pre:
                            if expected_pre[mid][4] is None and \
                                    _pfp is not None:
                                expected_pre[mid] = (
                                    *expected_pre[mid][:4], _pfp)
                        else:
                            expected_pre[mid] = (
                                mfp, r.evidence_fingerprint,
                                r.attempt_id, _bindings.get(mid), _pfp)
                # Per-execution mapping: a stored fingerprint that
                # belongs to a DIFFERENT execution is an ID swap,
                # however the migration allowances below read.
                _all_expected = {}
                for _src in (expected_pre, expected):
                    for _mid, _e in _src.items():
                        _all_expected.setdefault(_mid, []).append(_e)
                for mid, (mfp, efp, aid, cfp, pfp) in actual.items():
                    for _idx, _label in (
                            (0, "measurement"), (3, "correctness")):
                        _stored = (mfp, cfp)[_idx == 3]
                        if _stored is None:
                            continue
                        _own = {e[_idx] for e in
                                _all_expected.get(mid, [])}
                        _other = {e[_idx] for _m, _es in
                                  _all_expected.items() if _m != mid
                                  for e in _es}
                        if _stored not in _own and _stored in _other:
                            raise ValueError(
                                f"measurement_id {mid!r} reservation "
                                f"{_label} fingerprint belongs to a "
                                "different execution (measurement ID "
                                "swap, relational)")
                    options = [e for e in (expected_pre.get(mid),
                                           expected.get(mid)) if e]
                    if not options:
                        raise ValueError(
                            f"measurement_id {mid!r} reservation has "
                            "no reserving record (relational)")
                    # Invalid/zero fingerprints are never
                    # silently repaired by migration rebuild: a
                    # stored fingerprint must exactly equal the
                    # pre- or post-migration expected value
                    # (NULL only where column/binding predates it).
                    if not any(
                            (aid == e[2]
                             or converted_alias.get(aid) == e[2]) and
                            efp == e[1] and
                            (mfp == e[0] or (mfp is None and (
                                aid in migrated_ids or
                                "measurement_fingerprint"
                                in self._added_columns))) and
                            (cfp == e[3] or (cfp is None and (
                                aid in migrated_ids or
                                "correctness_fingerprint"
                                in self._added_columns))) and
                            (pfp == e[4] or pfp is None)
                            for e in options):
                        raise ValueError(
                            f"measurement_id {mid!r} reservation "
                            "contradicts its record (relational)")
                _pre_by_id = {r.attempt_id: r for r in pre_recs}
                for mid, e in expected_pre.items():
                    if mid not in actual:
                        _pre = _pre_by_id.get(e[2])
                        # Era audit reservations are rebuilt on
                        # migration when absent (simulated era DBs
                        # downgraded from a current audit carry
                        # none); present ones were validated above
                        # and the rebuilt reservation then binds
                        # the ID. Missing keep/valid-loss
                        # reservations remain corruption.
                        if _pre is not None and \
                                _pre.decision != "keep" and \
                                not _evidence_complete(
                                    _pre, _policy_for_version(
                                        _pre.policy_version)) and \
                                _pre.policy_version in (
                                    "gas-giant-verification/5",
                                    "gas-giant-verification/6",
                                    "gas-giant-verification/7"):
                            continue
                        raise ValueError(
                            f"measurement_id {mid!r} reservation "
                            "missing (relational)")
            con.execute("DELETE FROM measurement_ids")
            for mid, (mfp, efp, aid, cfp, pfp) in expected.items():
                con.execute(
                    "INSERT INTO measurement_ids (measurement_id,"
                    " evidence_fingerprint, attempt_id,"
                    " measurement_fingerprint,"
                    " correctness_fingerprint, prompt_fingerprint)"
                    " VALUES (?,?,?,?,?,?)",
                    (mid, efp, aid, mfp, cfp, pfp))
            self._schema_migrated = False
        elif actual != expected:
            raise ValueError(
                "measurement_ids table contradicts kept records "
                f"(relational): stored {sorted(actual)} vs expected "
                f"{sorted(expected)}")
        # ---- durable learning events + historical provenance
        event_rows = con.execute(
            "SELECT seq, attempt_id, evidence_fingerprint, "
            "identity_json, attribution_json"
            " FROM learning_events ORDER BY seq").fetchall()
        prov_rows = {r[0]: r[1:] for r in con.execute(
            "SELECT attempt_id, historical_policy_version,"
            " pre_identity_json, pre_evidence_fingerprint,"
            " post_identity_json FROM migration_provenance")}
        if getattr(self, "_legacy_round11_backfill", False) and \
                not event_rows:
            # One-time legacy upgrade: pre-round-11 DBs have no
            # durable tables to validate against; backfill from the
            # validated records in insertion order, in this txn.
            for rec in recs:
                con.execute(
                    "INSERT INTO learning_events (attempt_id,"
                    " evidence_fingerprint, identity_json) VALUES (?,?,?)",
                    (rec.attempt_id, rec.evidence_fingerprint,
                     self._experiment_identity(rec)))
                if rec.historical_policy_version is not None and \
                        rec.attempt_id not in prov_rows:
                    con.execute(
                        "INSERT INTO migration_provenance (attempt_id,"
                        " historical_policy_version, pre_identity_json,"
                        " pre_evidence_fingerprint, post_identity_json)"
                        " VALUES (?,?,?,?,?)",
                        (rec.attempt_id, rec.historical_policy_version,
                         self._full_experiment_identity(rec),
                         rec.evidence_fingerprint,
                         self._full_experiment_identity(rec)))
            self._legacy_round11_backfill = False
            event_rows = con.execute(
                "SELECT seq, attempt_id, evidence_fingerprint,"
                " identity_json, attribution_json"
                " FROM learning_events ORDER BY seq").fetchall()
            prov_rows = {r[0]: r[1:] for r in con.execute(
                "SELECT attempt_id, historical_policy_version,"
                " pre_identity_json, pre_evidence_fingerprint,"
                " post_identity_json FROM migration_provenance")}
        if [r[1] for r in event_rows] != [r.attempt_id for r in recs]:
            raise ValueError(
                "learning_events table contradicts canonical records "
                "(missing/extra/reordered durable learning event, "
                "relational)")
        # Seq integrity: positive ints, strictly increasing in
        # record order. Negative/zero/non-int/reordered seq is
        # relational corruption (cursor arithmetic depends on it).
        _prev_seq = 0
        for _row in event_rows:
            _seq = _row[0]
            if type(_seq) is not int or _seq <= 0 or _seq <= _prev_seq:
                raise ValueError(
                    f"learning event seq {_seq!r} corrupt "
                    "(negative/non-integer/non-increasing seq, "
                    "relational)")
            _prev_seq = _seq
        # Persisted learning attribution: recomputed deterministically
        # in insertion order; stored attribution must match exactly.
        # Backfill only during schema migration / legacy upgrade.
        _credited, _evidence_seen = set(), set()
        _attributions = []
        for rec in recs:
            _attr, _cand_exec, _new_exec = _learning_attribution(
                rec, _credited, _evidence_seen)
            _attributions.append(
                (_attr, rec, set(_credited), set(_evidence_seen)))
            if _attr["consume_credit"]:
                _credited |= _cand_exec
            _evidence_seen.add(rec.evidence_fingerprint)
        events = []
        _pending_attribution = []
        for (seq, aid, efp, identity, attribution), rec, \
                (attr, _rec_ctx, _credited_ctx, _seen_ctx) in \
                zip(event_rows, recs, _attributions):
            want_identity = self._experiment_identity(rec)
            want_attribution = _attribution_json(attr)
            # validated after provenance (below): a forged
            # historical record must report provenance corruption,
            # not an attribution mismatch it also causes
            _pre_by_aid = {r.attempt_id: r for r in pre_recs}
            _pending_attribution.append(
                (aid, attribution, want_attribution, rec,
                 _credited_ctx, _seen_ctx, _pre_by_aid.get(aid)))
            if identity != want_identity or \
                    efp != rec.evidence_fingerprint:
                _legacy_same = False
                try:
                    _legacy_same = _core_experiment_identity(
                        json.loads(identity), migration=True) == \
                        want_identity
                except Exception:
                    _legacy_same = False
                # Stored event fingerprint must recompute from
                # pre/post evidence under SOME era policy formula
                # (round-5 payload predates plan keys); invalid/
                # zero/foreign fingerprints are never repaired.
                _efp_candidates = \
                    _evidence_fingerprint_candidates(
                        _pre_by_aid.get(aid), rec)
                _efp_candidates.add(pre_evidence.get(aid))
                if (aid in migrated_ids or getattr(
                        self, "_schema_migrating", False)) and \
                        _legacy_same and _valid_fingerprint(efp) and \
                        efp in _efp_candidates:
                    con.execute(
                        "UPDATE learning_events SET "
                        "evidence_fingerprint=?, identity_json=? "
                        "WHERE attempt_id=?",
                        (rec.evidence_fingerprint, want_identity, aid))
                else:
                    raise ValueError(
                        f"learning event for {aid!r} contradicts its "
                        "record (relational)")
            events.append({"seq": seq, "attempt_id": aid,
                           "evidence_fingerprint":
                           rec.evidence_fingerprint,
                           "identity_json": want_identity,
                           "attribution": attr})
        for rec in recs:
            prov = prov_rows.pop(rec.attempt_id, None)
            if rec.historical_policy_version is None:
                if prov is not None:
                    raise ValueError(
                        f"migration provenance for {rec.attempt_id!r} "
                        "without historical outcome (relational)")
                continue
            if prov is None:
                raise ValueError(
                    f"historical outcome for {rec.attempt_id!r} has no "
                    "durable migration provenance; historical "
                    "annotations alone prove nothing (relational)")
            version, pre_id, pre_efp, post_id = prov
            if version != rec.historical_policy_version or \
                    version not in _HISTORICAL_VERSIONS:
                raise ValueError(
                    f"migration provenance version for "
                    f"{rec.attempt_id!r} contradicts record (relational)")
            want_post = self._full_experiment_identity(rec)
            if post_id != want_post:
                if rec.attempt_id in migrated_ids and \
                        post_id == pre_identity.get(rec.attempt_id):
                    con.execute(
                        "UPDATE migration_provenance SET "
                        "post_identity_json=? WHERE attempt_id=?",
                        (want_post, rec.attempt_id))
                elif getattr(self, "_schema_migrating", False):
                    # Legacy provenance stored version-independent /
                    # pre-migration identity as post; rewrite only
                    # if its core evidence is exactly this record.
                    _legacy_same = False
                    try:
                        _legacy_same = _core_experiment_identity(
                            json.loads(post_id), migration=True) == \
                            self._experiment_identity(rec)
                    except Exception:
                        _legacy_same = False
                    if not _legacy_same:
                        raise ValueError(
                            f"migration provenance for "
                            f"{rec.attempt_id!r} contradicts record "
                            "identity (relational)")
                    con.execute(
                        "UPDATE migration_provenance SET "
                        "post_identity_json=? WHERE attempt_id=?",
                        (want_post, rec.attempt_id))
                else:
                    raise ValueError(
                        f"migration provenance for {rec.attempt_id!r} "
                        "contradicts record identity (relational)")
            # Corrupt provenance: pre-identity must parse, name this
            # attempt, carry the same version-independent evidence,
            # and its evidence fingerprint must recompute from its
            # own fields under its own policy. A forged pre-image
            # proves nothing and is relational corruption.
            try:
                pre_d = json.loads(
                    pre_id,
                    object_pairs_hook=_reject_duplicate_keys)
            except Exception as e:
                raise ValueError(
                    f"migration provenance pre-identity for "
                    f"{rec.attempt_id!r} corrupt (unparseable): {e}")
            if not isinstance(pre_d, dict):
                raise ValueError(
                    f"migration provenance pre-identity for "
                    f"{rec.attempt_id!r} corrupt (not a record)")
            # attempt_id is excluded from full identity; if present
            # it must agree.
            if pre_d.get("attempt_id", rec.attempt_id) != rec.attempt_id:
                raise ValueError(
                    f"migration provenance pre-identity for "
                    f"{rec.attempt_id!r} names another attempt "
                    "(relational)")
            try:
                pre_core = _core_experiment_identity(
                    pre_d, migration=True)
            except Exception as e:
                raise ValueError(
                    f"migration provenance pre-identity for "
                    f"{rec.attempt_id!r} corrupt: {e}")
            if pre_core != self._experiment_identity(rec):
                raise ValueError(
                    f"migration provenance pre-identity for "
                    f"{rec.attempt_id!r} contradicts record evidence "
                    "(corrupt provenance, relational)")
            # Supplement metadata binding: era declarations in
            # the pre-image (prompt identity, per-execution
            # measurement mapping, plan, correctness identity,
            # build identity) must be carried identically by the
            # migrated record. Metadata supplemented after the
            # era (absent pre, present post) is a correction
            # supplement; metadata present pre but different or
            # absent post is tampering the core identity --
            # which normalizes declarations away -- cannot see.
            if pre_id != want_post:
                _pre_decl = _era_declarations(pre_d)
                _post_decl = _era_declarations(rec)
                _decl_bad = [k for k, v in _pre_decl.items()
                             if _post_decl.get(k) != v]
                if _decl_bad:
                    raise ValueError(
                        f"migration provenance supplement metadata "
                        f"for {rec.attempt_id!r} contradicts record "
                        f"declarations {sorted(_decl_bad)} "
                        "(provenance supplement tamper, relational)")
            # Evidence fingerprint recomputation: genuine migration
            # pre-image carries its era policy; legacy backfill
            # pre-image is the post record itself.
            _pre_policy_version = pre_d.get("policy_version")
            _efp_ok = False
            if pre_efp == rec.evidence_fingerprint and \
                    pre_id == want_post:
                _efp_ok = True
            elif _pre_policy_version in _HISTORICAL_VERSIONS or \
                    _pre_policy_version == version:
                try:
                    _plan = ExperimentPlan.from_dict(pre_d["plan"]) \
                        if pre_d.get("plan") else None
                    _recomputed = _evidence_fingerprint(
                        pre_d["workload_fingerprint"],
                        pre_d["treatment_fingerprint"],
                        pre_d["logits"], pre_d["timing_samples"],
                        pre_d["bench_rows"], plan=_plan,
                        policy=_policy_for_version(
                            _pre_policy_version),
                        candidate=pre_d["candidate"],
                        area=pre_d["area"],
                        gain_kind=pre_d["gain_kind"],
                        effort=pre_d.get("effort"))
                    _efp_ok = (_recomputed == pre_efp)
                except Exception:
                    _efp_ok = False
            if not _efp_ok:
                raise ValueError(
                    f"migration provenance pre-evidence fingerprint "
                    f"for {rec.attempt_id!r} does not recompute "
                    "(corrupt provenance, relational)")
            # Provenance outcome binding: the pre-image's outcome
            # fields are not free text. Tampering with decision /
            # gains / correctness / reason / policy in the
            # pre-image -- while keeping core evidence and the
            # evidence fingerprint intact -- is corruption. The
            # pre-image outcome must be the historical outcome
            # (genuine era record), or an intermediate migrated
            # record whose historical fields are this record's
            # and whose outcome derives under its own policy, or
            # the legacy backfill post-image itself.
            if pre_id != want_post:
                def _outcome_matches(d, decision, measured,
                                     diagnostic, correctness, reason):
                    def _gain_eq(got, want):
                        if (got is None) != (want is None):
                            return False
                        return got is None or (
                            _finite_number(got) and math.isclose(
                                float(got), float(want),
                                rel_tol=1e-12, abs_tol=1e-15))
                    return (d.get("decision") == decision
                            and _gain_eq(d.get("measured_gain"),
                                         measured)
                            and _gain_eq(d.get("diagnostic_gain"),
                                         diagnostic)
                            and d.get("correctness_ok") is correctness
                            and d.get("reason") == reason)
                _pre_hist_version = pre_d.get(
                    "historical_policy_version")
                _outcome_ok = False
                if _pre_policy_version == version and \
                        _pre_hist_version is None and not any(
                            k.startswith("historical_")
                            for k in pre_d):
                    _outcome_ok = _outcome_matches(
                        pre_d, rec.historical_decision,
                        rec.historical_measured_gain,
                        rec.historical_diagnostic_gain,
                        rec.historical_correctness_ok,
                        rec.historical_reason)
                elif _pre_hist_version == version and \
                        _pre_policy_version in \
                        _HISTORICAL_VERSIONS + (
                            VERIFICATION_POLICY["version"],):
                    def _gain_eq2(got, want):
                        if (got is None) != (want is None):
                            return False
                        return got is None or (
                            _finite_number(got) and math.isclose(
                                float(got), float(want),
                                rel_tol=1e-12, abs_tol=1e-15))
                    _hist_ok = (
                        pre_d.get("historical_decision")
                        == rec.historical_decision
                        and _gain_eq2(
                            pre_d.get("historical_measured_gain"),
                            rec.historical_measured_gain)
                        and _gain_eq2(
                            pre_d.get("historical_diagnostic_gain"),
                            rec.historical_diagnostic_gain)
                        and pre_d.get("historical_correctness_ok")
                        is rec.historical_correctness_ok
                        and pre_d.get("historical_reason")
                        == rec.historical_reason)
                    if _hist_ok and pre_d.get(
                            "historical_outcome_preserved"):
                        _outcome_ok = _outcome_matches(
                            pre_d, rec.historical_decision,
                            rec.historical_measured_gain,
                            rec.historical_diagnostic_gain,
                            rec.historical_correctness_ok,
                            rec.historical_reason)
                    elif _hist_ok:
                        try:
                            _pre_plan = ExperimentPlan.from_dict(
                                pre_d["plan"]) if pre_d.get(
                                    "plan") else None
                            _pre_derived = _derive_outcome(
                                candidate=pre_d["candidate"],
                                area=pre_d["area"],
                                gain_kind=pre_d["gain_kind"],
                                effort=pre_d.get("effort"),
                                workload=pre_d["workload"],
                                treatment=pre_d["treatment"],
                                logits=pre_d["logits"],
                                timing_samples=pre_d[
                                    "timing_samples"],
                                bench_rows=pre_d["bench_rows"],
                                plan=_pre_plan,
                                policy=_policy_for_version(
                                    _pre_policy_version))
                            _outcome_ok = _outcome_matches(
                                pre_d, _pre_derived["decision"],
                                _pre_derived["measured_gain"],
                                _pre_derived["diagnostic_gain"],
                                _pre_derived["correctness_ok"],
                                _pre_derived["reason"])
                        except Exception:
                            _outcome_ok = False
                # Policy identity in the pre-image must also be
                # exact: fingerprint and fixed thresholds.
                if _outcome_ok:
                    try:
                        _pre_policy = _policy_for_version(
                            _pre_policy_version)
                        _outcome_ok = (
                            pre_d.get("policy_fingerprint")
                            == verification_policy_fingerprint(
                                _pre_policy)
                            and _finite_number(pre_d.get("min_gain"))
                            and float(pre_d["min_gain"])
                            == _pre_policy["min_gain"]
                            and _finite_number(
                                pre_d.get("noise_margin"))
                            and float(pre_d["noise_margin"])
                            == _pre_policy["noise_margin"])
                    except Exception:
                        _outcome_ok = False
                if not _outcome_ok:
                    raise ValueError(
                        f"migration provenance outcome fields for "
                        f"{rec.attempt_id!r} contradict the "
                        "historical outcome (provenance outcome "
                        "tamper, relational)")
        if prov_rows:
            raise ValueError(
                "migration provenance for missing/non-historical "
                f"records {sorted(prov_rows)} (relational)")
        for aid, attribution, want_attribution, _rec, \
                _credited_ctx, _seen_ctx, _pre_rec in \
                _pending_attribution:
            if attribution == want_attribution:
                continue
            # Upgrade is bound, never a laundering step: a stored
            # attribution may be rewritten only when it is absent
            # (schema backfill) or legacy-equivalent -- identical
            # to the recomputed attribution apart from the
            # learning-policy version fields it predates (or the
            # prior policy version it was written under). A
            # tampered attribution in a migrating DB raises.
            _legacy_equivalent = False
            if isinstance(attribution, str):
                try:
                    _stored = json.loads(
                        attribution,
                        object_pairs_hook=_reject_duplicate_keys)
                    if isinstance(_stored, dict):
                        # Era attribution schemas: round 12 has
                        # neither credited identities nor policy
                        # versioning; round 13 adds identities;
                        # round 14 adds policy fields. Legacy-
                        # equivalent only on EXACT recomputation
                        # under an era schema/policy, including
                        # evidence_fingerprint (never overwritten
                        # with the stored value: tamper fails).
                        _policy_fields = (
                            "learning_policy_version",
                            "learning_policy_fingerprint",
                            "historical_policy_version")
                        _identity_fields = (
                            "candidate_execution_identities",
                            "new_execution_identities",
                            "previously_credited_execution_identities",
                            "credited_execution_identities",
                            "consumed_execution_identities")
                        _has_policy = any(
                            k in _stored for k in _policy_fields)
                        _has_identities = any(
                            k in _stored for k in _identity_fields)
                        if _has_policy and not all(
                                k in _stored for k in _policy_fields):
                            raise ValueError(
                                "partial attribution policy fields")
                        if _has_identities and not all(
                                k in _stored
                                for k in _identity_fields):
                            raise ValueError(
                                "partial attribution identity fields")
                        _generation = (14 if _has_policy else
                                       13 if _has_identities else 12)
                        def _ver_no(v):
                            try:
                                return int(str(v).rsplit("/", 1)[1])
                            except Exception:
                                return None
                        _era_nos = [_ver_no(v) for v in (
                            _rec.policy_version,
                            getattr(_pre_rec, "policy_version",
                                    None))]
                        _pre_schema = getattr(
                            self, "_pre_schema_version", None)
                        if _generation < 14 and not (
                                _pre_schema in (0, None)
                                or (type(_pre_schema) is int
                                    and _pre_schema <= _generation)
                                or any(n is not None
                                       and n <= _generation
                                       for n in _era_nos)):
                            raise ValueError(
                                "attribution schema generation "
                                "contradicts ledger era")
                        _stored_ver = _stored.get(
                            "learning_policy_version")
                        if _stored_ver is not None and _stored_ver \
                                not in {
                                    _rec.policy_version,
                                    getattr(_pre_rec,
                                            "policy_version", None),
                                    _rec.historical_policy_version,
                                    "gas-giant-verification/14",
                                    VERIFICATION_POLICY["version"]}:
                            raise ValueError(
                                "attribution learning policy "
                                "version contradicts ledger era")
                        _strip = []
                        if not _has_policy:
                            _strip += list(_policy_fields)
                        if not _has_identities:
                            _strip += list(_identity_fields)
                        _versions = []
                        for _v in (_stored_ver,
                                _rec.historical_policy_version,
                                _rec.policy_version,
                                getattr(_pre_rec, "policy_version",
                                        None),
                                VERIFICATION_POLICY["version"]):
                            if _v is not None and _v not in _versions:
                                _versions.append(_v)
                        for _cand in (_rec, _pre_rec):
                            if _cand is None or _legacy_equivalent:
                                continue
                            for _ver in _versions:
                                for _force_hist in (None, False):
                                    _native, _ce, _ne = \
                                        _learning_attribution(
                                            _cand, _credited_ctx,
                                            _seen_ctx,
                                            _force_policy=
                                            _policy_for_version(_ver),
                                            _force_historical=
                                            _force_hist,
                                            _force_evidence_policy=
                                            _policy_for_version(
                                                _cand.policy_version))
                                    for _k in _strip:
                                        _native.pop(_k, None)
                                    if _stored == _native or (
                                            _valid_fingerprint(
                                                _stored.get(
                                                    "evidence_"
                                                    "fingerprint"))
                                            and _stored.get(
                                                "evidence_fingerprint")
                                            in _evidence_fingerprint_candidates(
                                                _pre_rec, _rec)
                                            and {**_native,
                                                 "evidence_fingerprint":
                                                 _stored.get(
                                                     "evidence_"
                                                     "fingerprint")}
                                            == _stored):
                                        _legacy_equivalent = True
                                        break
                                if _legacy_equivalent:
                                    break
                except Exception:
                    _legacy_equivalent = False
            if (attribution is None and (
                    "attribution_json" in self._added_columns
                    or "learning_events" in self._added_tables)) or \
                    (_legacy_equivalent and (
                        aid in migrated_ids or getattr(
                            self, "_schema_migrating", False))):
                con.execute(
                    "UPDATE learning_events SET attribution_json=? "
                    "WHERE attempt_id=?", (want_attribution, aid))
            else:
                raise ValueError(
                    f"learning event attribution for {aid!r} "
                    "contradicts recomputed attribution "
                    "(persisted learning attribution, relational)")
        return recs, aliases, events

    def _persist_supplement(self, con, canonical, retry):
        """Bind a retry's supplemented era declarations durably:
        absent-vs-complete resolves ONE supplement; a later
        retry-alias with contradictory declarations rejects."""
        canon_decl = _era_declarations(canonical)
        retry_decl = _era_declarations(retry)
        bad = [k for k, v in retry_decl.items()
               if k in canon_decl and canon_decl[k] != v]
        if bad:
            raise ValueError(
                f"retry supplement declarations {sorted(bad)} "
                "contradict canonical record (supplement identity)")
        supplement = {k: v for k, v in retry_decl.items()
                      if k not in canon_decl}
        existing = dict(getattr(self, "_supplements", {}).get(
            canonical.attempt_id, {}))
        bad = [k for k, v in supplement.items()
               if k in existing and existing[k] != v]
        if bad:
            raise ValueError(
                f"retry-alias supplement declarations {sorted(bad)} "
                "contradict the persisted supplement identity for "
                f"{canonical.attempt_id!r}; contradictory hashes "
                "cannot both alias the same era record "
                "(supplement identity persisted)")
        merged = {**existing, **supplement}
        if merged and merged != existing:
            con.execute(
                "INSERT INTO supplement_identities "
                "(canonical_attempt_id, declarations_json) "
                "VALUES (?,?) ON CONFLICT(canonical_attempt_id) "
                "DO UPDATE SET declarations_json="
                "excluded.declarations_json",
                (canonical.attempt_id,
                 json.dumps(merged, sort_keys=True,
                            separators=(",", ":"),
                            allow_nan=False)))
            self._supplements[canonical.attempt_id] = merged

    def _append_locked(self, verified) -> VerifiedExperiment:
        if not isinstance(verified, VerifiedExperiment):
            raise ValueError("ledger accepts only VerifiedExperiment "
                             "(draft -> verifier -> ledger)")
        verified.validate()
        committed = verified._with_state(ExperimentState.COMMITTED)
        with self._connect() as con:
            con.execute("BEGIN IMMEDIATE")
            try:
                existing_recs, aliases, _events = self._load_all(con)
                by_id = {r.attempt_id: r for r in existing_recs}
                identity = self._full_experiment_identity(committed)
                # deduped attempt ID is reserved: same evidence returns
                # the canonical record, different evidence is rejected
                if committed.attempt_id in aliases:
                    canonical = by_id[aliases[committed.attempt_id]]
                    if not _same_experiment(canonical, committed):
                        raise ValueError(
                            f"attempt_id {committed.attempt_id!r} already "
                            "deduped to a committed experiment with "
                            "different evidence; attempt IDs are not reusable")
                    self._persist_supplement(con, canonical, committed)
                    con.commit()
                    return canonical
                if committed.attempt_id in by_id:
                    existing = by_id[committed.attempt_id]
                    if not _same_experiment(existing, committed):
                        raise ValueError(
                            f"attempt_id {committed.attempt_id!r} already "
                            "committed with different evidence")
                    self._persist_supplement(con, existing, committed)
                    con.commit()
                    return existing
                for existing in existing_recs:
                    if existing.evidence_fingerprint == \
                            committed.evidence_fingerprint or \
                            _same_experiment(existing, committed):
                        # Identical evidence, new attempt ID: learn
                        # once, reserve the new ID as an alias
                        # forever. Alias identity is the canonical
                        # version-independent identity.
                        self._persist_supplement(
                            con, existing, committed)
                        con.execute(
                            "INSERT INTO attempt_aliases (attempt_id,"
                            " canonical_attempt_id, identity_json)"
                            " VALUES (?,?,?)",
                            (committed.attempt_id, existing.attempt_id,
                             self._experiment_identity(existing)))
                        con.commit()
                        return existing
                if committed.historical_policy_version is not None and \
                        _policy_is_current(_policy_for_version(
                            committed.policy_version)):
                    raise ValueError(
                        "historical outcome has no durable migration "
                        "provenance; historical annotations alone "
                        "prove nothing")
                # measurement reuse: kept experiments only reserve;
                # reuse with identical original record (baseline
                # reuse) is legitimate, same ID naming a different
                # record is corrupt. Rejected experiments neither
                # reserve nor are blocked by reservations.
                if _reserves_measurements(committed):
                    reserved = self._expected_reservations(existing_recs)
                    _bindings = _correctness_measurement_bindings(
                        committed)
                    _prompts = _measurement_prompt_bindings(committed)
                    for mid, mfp in _measurement_fingerprints(
                            committed.bench_rows).items():
                        if mid in reserved and (
                                reserved[mid][0] != mfp
                                or reserved[mid][3]
                                != _bindings.get(mid)
                                or _prompt_bindings_conflict(
                                    reserved[mid][4],
                                    _prompts.get(mid))):
                            raise ValueError(
                                f"measurement_id {mid!r} already used for "
                                "a different measurement record, "
                                "conflicting correctness artifact, or "
                                "a different prompt identity "
                                "(global reuse; prompt reassignment "
                                "is not baseline reuse)")
                # store raw artifacts (or require them already stored)
                if committed.reference_logits_raw is not None:
                    for raw in (committed.reference_logits_raw,
                                committed.candidate_logits_raw):
                        con.execute(
                            "INSERT OR IGNORE INTO logits_artifacts "
                            "(sha256, nbytes, data) VALUES (?,?,?)",
                            (hashlib.sha256(raw).hexdigest(), len(raw), raw))
                for arm, hashes in _bench_artifact_hashes(
                        committed.bench_rows).items():
                    brow = _thaw(committed.bench_rows).get(arm) or {}
                    if not isinstance(brow, dict):
                        brow = {}
                    for sha, record in zip(hashes, brow.get("records") or []):
                        con.execute(
                            "INSERT OR IGNORE INTO bench_artifacts "
                            "(sha256, canonical_json) VALUES (?,?)",
                            (sha, json.dumps(record, sort_keys=True)))
                full = self._recompute(con, committed)
                if not _policy_is_current(
                        _policy_for_version(full.policy_version)):
                    full = self._migrate_record(full)
                    committed = full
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
                # Durable learning event + persisted attribution in
                # the SAME transaction as the committed record: no
                # committed record without its event/attribution,
                # no event without its record.
                _credited, _seen = set(), set()
                for _r in existing_recs:
                    _a, _ce, _ne = _learning_attribution(
                        _r, _credited, _seen)
                    if _a["consume_credit"]:
                        _credited |= _ce
                    _seen.add(_r.evidence_fingerprint)
                _attr, _ce, _ne = _learning_attribution(
                    committed, _credited, _seen)
                con.execute(
                    "INSERT INTO learning_events (attempt_id,"
                    " evidence_fingerprint, identity_json,"
                    " attribution_json) VALUES (?,?,?,?)",
                    (committed.attempt_id,
                     committed.evidence_fingerprint,
                     self._experiment_identity(committed),
                     _attribution_json(_attr)))
                if committed.historical_policy_version is not None:
                    con.execute(
                        "INSERT INTO migration_provenance (attempt_id,"
                        " historical_policy_version, pre_identity_json,"
                        " pre_evidence_fingerprint, post_identity_json)"
                        " VALUES (?,?,?,?,?)",
                        (committed.attempt_id,
                         committed.historical_policy_version,
                         identity, verified.evidence_fingerprint,
                         self._full_experiment_identity(committed)))
                if _reserves_measurements(committed):
                    _bindings = _correctness_measurement_bindings(
                        committed)
                    _prompts = _measurement_prompt_bindings(committed)
                    for mid, mfp in _measurement_fingerprints(
                            committed.bench_rows).items():
                        con.execute(
                            "INSERT INTO measurement_ids "
                            "(measurement_id, evidence_fingerprint, attempt_id,"
                            " measurement_fingerprint,"
                            " correctness_fingerprint, prompt_fingerprint)"
                            " VALUES (?,?,?,?,?,?)"
                            " ON CONFLICT(measurement_id) DO UPDATE SET"
                            " prompt_fingerprint="
                            "excluded.prompt_fingerprint"
                            " WHERE measurement_ids.prompt_fingerprint"
                            " IS NULL",
                            (mid, committed.evidence_fingerprint,
                             committed.attempt_id, mfp,
                             _bindings.get(mid), _prompts.get(mid)))
                con.commit()
            except BaseException:
                con.rollback(); raise
        return full

    def _get_locked(self, attempt_id):
        """Read back one committed record by attempt ID (aliases from
        evidence dedup resolve to the canonical record), bulk-validated
        and recomputed from raw artifacts. None if absent."""
        if not isinstance(attempt_id, str) or not attempt_id:
            raise ValueError("attempt_id required")
        with self._connect() as con:
            con.execute("BEGIN IMMEDIATE")
            try:
                recs, aliases, _events = self._load_all(con)
                con.commit()
            except BaseException:
                con.rollback(); raise
        by_id = {r.attempt_id: r for r in recs}
        if attempt_id in by_id:
            return by_id[attempt_id]
        if attempt_id in aliases:
            return by_id[aliases[attempt_id]]
        return None

    def _records_locked(self) -> list:
        """Committed records, bulk relationally validated, each
        recomputed from raw artifacts; prior-policy records migrated."""
        with self._connect() as con:
            con.execute("BEGIN IMMEDIATE")
            try:
                recs, _aliases, _events = self._load_all(con)
                con.commit()
            except BaseException:
                con.rollback(); raise
        return recs

    def _records_and_events(self):
        """Records + durable learning events, one validated load."""
        try:
            return self._records_and_events_locked()
        except sqlite3.OperationalError as e:
            if "no such table" in str(e) or \
                    "no such column" in str(e):
                raise ValueError(
                    f"ledger schema corrupted: {e} (deleted "
                    "table/column, relational)") from e
            raise
    def _records_and_events_locked(self):
        with _file_lock(Path(str(self.path) + ".ledger.lock")):
            with self._connect() as con:
                con.execute("BEGIN IMMEDIATE")
                try:
                    recs, _aliases, events = self._load_all(con)
                    con.commit()
                except BaseException:
                    con.rollback(); raise
            return recs, events

    def __len__(self):
        with _file_lock(Path(str(self.path) + ".ledger.lock")):
            return len(self._records_locked())

    def _export_jsonl_locked(self, path) -> int:
        dest = Path(path)
        _reject_export_dest(
            dest, [self.path, Path(str(self.path) + "-wal"),
                   Path(str(self.path) + "-shm"),
                   Path(str(self.path) + "-journal")],
            "export_jsonl")
        recs = self._records_locked()
        _atomic_write(dest, "".join(
            json.dumps(r.to_dict(include_raw=True), sort_keys=True,
                       separators=(",", ":"), allow_nan=False) + "\n"
            for r in recs).encode())
        return len(recs)

    def _guarded(self, fn, *args):
        """A table/column deleted after open is relational
        corruption (ValueError), never a raw sqlite error or a
        silently recreated empty table."""
        try:
            with _file_lock(Path(str(self.path) + ".ledger.lock")):
                return fn(*args)
        except sqlite3.OperationalError as e:
            if "no such table" in str(e) or \
                    "no such column" in str(e):
                raise ValueError(
                    f"ledger schema corrupted: {e} (deleted "
                    "table/column, relational)") from e
            raise
    def append(self, verified) -> VerifiedExperiment:
        return self._guarded(self._append_locked, verified)
    def get(self, attempt_id):
        return self._guarded(self._get_locked, attempt_id)
    def records(self) -> list:
        return self._guarded(self._records_locked)
    def export_jsonl(self, path) -> int:
        return self._guarded(self._export_jsonl_locked, path)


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
