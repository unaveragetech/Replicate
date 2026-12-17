"""Round-6 adversarial tests: expert round-5 REVISE. Global
measurement identity, performance recomputed from original artifacts,
ExperimentPlan workload/treatment separation, per-arm hashes/IDs,
treatment build identity, unknown/audit-only no keep, SQLite
PK=embedded ID, immutable policy, parser alias/cpu_strict/poll/
malformed samples, loader normalization, comparator overflow."""
import json, sqlite3, struct
import pytest
from replicate.gasgiant import (CATALOGUE, VERIFICATION_POLICY,
    ExperimentLedger, ExperimentPlan, GasGiantBrain, VerifiedExperiment,
    compare_logits, compare_logits_binary, parse_llama_bench,
    verify_experiment, workload_fingerprint)
from replicate.logits_harness import load_logits, load_logits_binary
from gasgiant_helpers import (W, bench_row, bench_rows, draft, submit,
                              treatment_for)

C = CATALOGUE[0]
KEY = (C.area, C.gain_kind)

# ---- global measurement identity: identical evidence learns once
def test_identical_evidence_new_attempt_learns_once(tmp_path):
    brain = GasGiantBrain(tmp_path / "b.db")
    a = submit(brain, C, gain=0.2, attempt_id="g1")
    b = submit(brain, C, gain=0.2, attempt_id="g2")  # same evidence
    assert b.attempt_id == "g1"  # deduped to original commit
    assert brain.area_attempts[KEY] == 1
    assert GasGiantBrain(tmp_path / "b.db").area_attempts[KEY] == 1
    assert len(ExperimentLedger(tmp_path / "b.db").records()) == 1

def test_measurement_id_reuse_different_evidence_rejected(tmp_path):
    brain = GasGiantBrain(tmp_path / "b.db")
    submit(brain, C, gain=0.2, attempt_id="r1")
    # same measurement IDs (deterministic from samples would differ,
    # so force reuse) with different performance evidence
    samples = {"baseline": [100.0] * 3, "candidate": [130.0] * 3}
    rows = bench_rows(W, {"baseline": [100.0] * 3,
                          "candidate": [120.0] * 3})
    rows["candidate"] = bench_row(W, samples["candidate"],
                                  rows["candidate"]["measurement_id"],
                                  "cand0002", "d" * 64)
    with pytest.raises(ValueError, match="measurement_id"):
        brain.submit(draft(C, samples=samples, bench_rows=rows,
                           attempt_id="r2"))

# ---- performance recomputed from original artifacts
@pytest.mark.parametrize("mutate", [
    lambda r: r["candidate"].update(tok_s=999.0),
    lambda r: r["candidate"].update(samples_ts=[999.0] * 3),
    lambda r: r["candidate"]["records"][0].update(avg_ts=999.0),
    lambda r: r["candidate"]["records"][0].update(
        samples_ts=[999.0] * 3, avg_ts=999.0),
    lambda r: r["candidate"].update(records=[]),
    lambda r: r["candidate"].pop("records"),
    lambda r: r["candidate"].update(declared_rows=2),
    lambda r: r["candidate"].update(measurement_count=5),
    lambda r: r["candidate"].pop("declared_rows"),
    lambda r: r["candidate"].update(model_sha256=None),
    lambda r: r["candidate"]["workload"].pop("model_sha256"),
    lambda r: r["candidate"].update(measurement_ids=[]),
])
def test_summary_cannot_contradict_originals(mutate):
    samples = {"baseline": [100.0] * 3, "candidate": [150.0] * 3}
    rows = bench_rows(W, samples)
    mutate(rows)
    if "workload" in rows["candidate"]:
        rows["candidate"]["workload_fingerprint"] = workload_fingerprint(
            rows["candidate"]["workload"])
    v = verify_experiment(draft(C, samples=samples, bench_rows=rows))
    assert v.decision == "revert" and v.measured_gain is None, v.reason

def test_bench_artifact_store_tamper_rejected(tmp_path):
    brain = GasGiantBrain(tmp_path / "b.db")
    submit(brain, C, gain=0.2, attempt_id="ba1")
    con = sqlite3.connect(tmp_path / "b.db")
    con.execute("UPDATE bench_artifacts SET canonical_json=?",
                (json.dumps({"avg_ts": 999}),))
    con.commit(); con.close()
    with pytest.raises(ValueError, match="bench artifact"):
        ExperimentLedger(tmp_path / "b.db").get("ba1")

# ---- ExperimentPlan: build commit differs = treatment, workload same
def test_plan_build_commit_difference_is_treatment():
    plan = ExperimentPlan(workload=dict(W),
                          baseline_treatment={"build_commit": "base0001"},
                          candidate_treatment={"build_commit": "cand0002"})
    v = verify_experiment(draft(C, gain=0.2, plan=plan))
    assert v.decision == "keep"  # different builds, same workload
    rows = parse_llama_bench(json.dumps([
        {**bench_rows(W, {"baseline": [100.0] * 3,
                          "candidate": [120.0] * 3})["baseline"]["records"][0]},
        {**bench_rows(W, {"baseline": [100.0] * 3,
                          "candidate": [120.0] * 3})["candidate"]["records"][0]}]))
    assert len(rows) == 2
    assert rows[0]["workload_fingerprint"] == rows[1]["workload_fingerprint"]
    assert rows[0]["treatment_fingerprint"] != rows[1]["treatment_fingerprint"]

def test_plan_rejects_treatment_in_workload_and_unpermitted():
    with pytest.raises(ValueError, match="treatment"):
        ExperimentPlan(workload={**W, "build_commit": "abc"})
    with pytest.raises(ValueError, match="permitted"):
        ExperimentPlan(workload=dict(W),
                       permitted_treatment_fields=("build_commit",),
                       candidate_treatment={"flags": ["-O3"]})
    # workload carrying build identity cannot keep even without plan
    v = verify_experiment(draft(C, gain=0.2, plan=None,
                                workload={**W, "build_commit": "x"}))
    assert v.decision == "revert"

# ---- treatment identity + unknown/audit-only
@pytest.mark.parametrize("treatment", [
    {"candidate": C.id, "area": C.area},
    {"candidate": C.id, "area": C.area, "baseline_build_commit": "b"},
    {"candidate": C.id, "area": C.area,
     "baseline_executable_sha256": "zz", "candidate_build_commit": "c"},
])
def test_treatment_build_identity_required(treatment):
    v = verify_experiment(draft(C, gain=0.2, treatment=treatment))
    assert v.decision == "revert" and v.measured_gain is None

def test_unknown_and_audit_only_cannot_keep():
    from replicate.gasgiant import Candidate, ExperimentDraft
    from gasgiant_helpers import REF
    for cand in (Candidate("nope", "build", "t", "m", 0.1, 0.1,
                           C.effort, "v"),
                 [c for c in CATALOGUE if c.status == "audit-only"][0]):
        samples = {"baseline": [100.0] * 3, "candidate": [150.0] * 3}
        d = ExperimentDraft.from_candidate(
            cand, attempt_id="u1", workload=dict(W),
            treatment=treatment_for(cand), reference_logits=REF,
            candidate_logits=REF, logits_shape=(1, 2),
            timing_samples=samples, bench_rows=bench_rows(W, samples),
            plan=ExperimentPlan(workload=dict(W)))
        v = verify_experiment(d)
        assert v.decision == "revert" and v.measured_gain is None, cand.id

# ---- SQLite PK = embedded ID
def test_sqlite_pk_embedded_id_mismatch(tmp_path):
    brain = GasGiantBrain(tmp_path / "b.db")
    submit(brain, C, gain=0.2, attempt_id="pk1")
    con = sqlite3.connect(tmp_path / "b.db")
    (canon,) = con.execute(
        "SELECT canonical_json FROM experiment_records").fetchone()
    d = json.loads(canon); d["attempt_id"] = "forged"
    con.execute("UPDATE experiment_records SET canonical_json=?",
                (json.dumps(d),)); con.commit(); con.close()
    with pytest.raises(ValueError, match="PK"):
        ExperimentLedger(tmp_path / "b.db").get("pk1")
    with pytest.raises(ValueError, match="PK"):
        ExperimentLedger(tmp_path / "b.db").records()

# ---- policy immutable frozen
def test_policy_immutable():
    with pytest.raises(TypeError):
        VERIFICATION_POLICY["atol"] = 1e9
    with pytest.raises(TypeError):
        del VERIFICATION_POLICY["atol"]
    assert VERIFICATION_POLICY["version"] == "gas-giant-verification/14"

# ---- parser alias / cpu_strict / poll / malformed samples
def _row(**kw):
    return {"model_filename": "t.gguf", "model_sha256": "b" * 64,
            "seed": 42, "n_prompt": 128, "n_gen": 64, "n_threads": 4,
            "reps": 3, "avg_ts": 100.0, "stddev_ts": 0.0,
            "samples_ts": [100.0, 100.0, 100.0], **kw}

@pytest.mark.parametrize("bad", [
    {"tok_s": 999.0}, {"samples": [1.0, 2.0, 3.0]},
    {"threads": 8}, {"model": "other.gguf"}, {"sha256": "c" * 64},
    {"cpu_strict": "yes"}, {"cpu_strict": 1}, {"poll": -1},
    {"poll": 1.5}, {"poll": True},
    {"samples_ns": [1, 2]}, {"samples_ns": [0, 0, 0]},
    {"samples_ns": ["x"] * 3}, {"samples_ns": [1920000000] * 3,
     "avg_ns": 5},
    {"avg_ns": 0}, {"avg_ns": -5}, {"stddev_ns": -1},
    {"samples_ts": [100.0, float("inf"), 100.0]},
])
def test_parser_alias_cpu_poll_malformed(bad):
    rows = parse_llama_bench(json.dumps([_row(**bad), _row(n_gen=32)]))
    assert [r["n_gen"] for r in rows] == [32], bad

def test_parser_cpu_strict_poll_identity_and_alias_ok():
    rows = parse_llama_bench(json.dumps([
        _row(cpu_strict=True, poll=50), _row(cpu_strict=False, poll=50),
        _row(cpu_strict=True, poll=0)]))
    assert len(rows) == 3
    assert len({r["workload_fingerprint"] for r in rows}) == 3
    ok = parse_llama_bench(json.dumps([_row(tok_s=100.0, threads=4,
                                            samples=[100.0] * 3)]))
    assert len(ok) == 1 and ok[0]["tok_s"] == 100.0
    # samples_ns alone derives samples_ts (192 tokens / 1.92s = 100)
    r = _row(samples_ns=[1920000000] * 3, avg_ns=1920000000)
    del r["samples_ts"]
    rows = parse_llama_bench(json.dumps([r]))
    assert rows and rows[0]["samples_ts"] == [100.0] * 3

# ---- loader normalization
@pytest.mark.parametrize("kw", [
    {"dtype": "f128"}, {"dtype": None}, {"byte_order": "middle"},
    {"shape": (True, 2)}, {"shape": (0, 2)}, {"shape": "12"},
    {"shape": (10 ** 20, 2)}, {"shape": (2.0, 2)},
])
def test_loader_errors_normalized(tmp_path, kw):
    p = tmp_path / "l.json"
    p.write_text(json.dumps({"shape": [1, 2], "logits": [0.0, 1.0]}))
    with pytest.raises(ValueError):
        load_logits(p, **kw)
    with pytest.raises(ValueError):
        load_logits_binary(p, kw.pop("shape", (1, 2)), **kw)

def test_loader_malformed_json_and_huge(tmp_path):
    p = tmp_path / "l.json"; p.write_text("{not json")
    with pytest.raises(ValueError):
        load_logits(p)
    p.write_text(json.dumps({"shape": [1, 2], "logits": [10 ** 400, 1]}))
    with pytest.raises(ValueError):
        load_logits(p)
    p.write_text(json.dumps({"shape": [1, 2], "dtype": 32,
                             "logits": [0.0, 1.0]}))
    with pytest.raises(ValueError):
        load_logits(p)

# ---- comparator tolerance overflow
def test_comparator_tolerance_overflow():
    # bound would overflow float to inf; Decimal keeps it exact:
    # err 1e308 vs rtol*|a| = 1e308*1 -> within; err 2e308 impossible
    assert compare_logits([1e308], [0.0], atol=0, rtol=1.0)["ok"]
    assert not compare_logits([1e308], [-1e308], atol=0, rtol=1.0)["ok"]
    assert compare_logits([1.0], [2.0], atol=1e308, rtol=0)["ok"]
    r = compare_logits_binary(struct.pack("<d", 1e308),
                              struct.pack("<d", -1e308), shape=[1],
                              dtype="f64", atol=0, rtol=1.0)
    assert not r["ok"]
