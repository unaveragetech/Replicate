"""Round-7 adversarial tests: expert round-6 REVISE. Strict all-record
verification, per-execution measurement identity, ExperimentPlan
treatment/coverage enforcement, rejected experiments reserve nothing,
baseline reuse, unknown candidate no ranking effect, dedup attempt
reservation, SQLite bulk relational consistency, policy migration,
parser/loader remaining types."""
import copy, json, sqlite3
import pytest
import replicate.gasgiant as gg
from replicate.gasgiant import (CATALOGUE, Candidate, ExperimentDraft,
    ExperimentLedger, ExperimentPlan, GasGiantBrain, parse_llama_bench,
    verify_experiment)
from replicate.logits_harness import load_logits, load_logits_binary
from gasgiant_helpers import (BASE_COMMIT, CAND_COMMIT, REF, W, bench_row,
                              bench_rows, draft, submit, treatment_for)

C = CATALOGUE[0]
KEY = (C.area, C.gain_kind)
SAMPLES = {"baseline": [100.0] * 3, "candidate": [120.0] * 3}

def _row(**kw):
    return {"model_filename": "t.gguf", "model_sha256": "b" * 64,
            "seed": 42, "n_prompt": 128, "n_gen": 64, "n_threads": 4,
            "reps": 3, "avg_ts": 100.0, "stddev_ts": 0.0,
            "samples_ts": [100.0, 100.0, 100.0], **kw}

# ---- strict all-record: malformed originals cannot discard + keep
@pytest.mark.parametrize("extra", [
    {"bogus": 1},
    {"model_filename": "t.gguf", "avg_ts": "fast"},
    {**_row(), "measurement_id": "extra-1", "samples_ts": [999.0] * 3,
     "avg_ts": 999.0, "n_gen": 32},
])
def test_malformed_extra_original_cannot_keep(extra):
    rows = bench_rows(W, SAMPLES)
    rows["candidate"]["records"].append(extra)
    rows["candidate"]["declared_rows"] = 2
    rows["candidate"]["measurement_count"] = 2
    v = verify_experiment(draft(C, samples=SAMPLES, bench_rows=rows))
    assert v.decision == "revert" and v.measured_gain is None, v.reason

def test_strict_parser_all_records():
    with pytest.raises(ValueError, match="strict"):
        parse_llama_bench(json.dumps([_row(), {"bogus": 1}]), strict=True)
    assert len(parse_llama_bench(json.dumps([_row()]), strict=True)) == 1
    with pytest.raises(ValueError, match="strict"):
        parse_llama_bench("[]", strict=True)
    with pytest.raises(ValueError, match="strict"):
        parse_llama_bench("{nope", strict=True)

# ---- per-execution identity: empty IDs / no samples are not evidence
@pytest.mark.parametrize("mutate", [
    lambda r: (r.update(measurement_id="", measurement_ids=[""]),
               r["records"][0].update(measurement_id="")),
    lambda r: (r.update(measurement_id="  ", measurement_ids=["  "]),
               r["records"][0].update(measurement_id="  ")),
    lambda r: r["records"][0].pop("measurement_id"),
    lambda r: r["records"][0].update(measurement_id=1.5),
    lambda r: r["records"][0].update(run_id="different-id"),
    lambda r: r["records"][0].pop("samples_ts"),
    lambda r: r["records"][0].update(samples_complete=False),
    lambda r: r.update(samples_complete=False),
    lambda r: r.pop("samples_complete"),
    lambda r: r.update(samples_complete=1),
    lambda r: r.update(declared_rows=True),
    lambda r: r.update(reps=True),
])
def test_per_execution_identity_and_samples_required(mutate):
    rows = bench_rows(W, SAMPLES)
    mutate(rows["candidate"])
    v = verify_experiment(draft(C, samples=SAMPLES, bench_rows=rows))
    assert v.decision == "revert" and v.measured_gain is None, v.reason

def test_two_executions_each_with_identity_can_keep():
    samples = {"baseline": [100.0] * 6, "candidate": [120.0] * 6}
    rows = {}
    for arm, commit, exe in (("baseline", BASE_COMMIT, "c" * 64),
                             ("candidate", CAND_COMMIT, "d" * 64)):
        row = bench_row(W, samples[arm][:3], f"m-{arm}-1", commit, exe)
        row["samples_ts"] = list(samples[arm]); row["reps"] = 6
        rec2 = copy.deepcopy(row["records"][0])
        rec2["measurement_id"] = f"m-{arm}-2"
        row["records"] = [row["records"][0], rec2]
        row["record"] = row["records"][0]
        row["measurement_ids"] = [f"m-{arm}-1", f"m-{arm}-2"]
        row["declared_rows"] = row["measurement_count"] = 2
        rows[arm] = row
    v = verify_experiment(draft(C, samples=samples, bench_rows=rows))
    assert v.decision == "keep", v.reason

# ---- ExperimentPlan enforces all declared treatment values + coverage
def test_plan_all_treatment_values_enforced():
    plan = ExperimentPlan(
        workload=dict(W),
        baseline_treatment={"build_commit": BASE_COMMIT,
                            "flags": ["-O2"], "backend": "CPU"},
        candidate_treatment={"build_commit": CAND_COMMIT,
                             "flags": ["-O3"], "backend": "Metal"})
    v = verify_experiment(draft(C, gain=0.2, plan=plan))
    assert v.decision == "revert" and "plan" in v.reason
    # carried identically by nested treatment + bench backend: keeps
    samples = SAMPLES
    rows = bench_rows(W, samples)
    for arm, backend, flags in (("baseline", "CPU", ["-O2"]),
                                ("candidate", "Metal", ["-O3"])):
        rows[arm]["records"][0]["backend"] = backend
        rows[arm]["records"][0]["flags"] = flags
        rows[arm]["treatment"]["backend"] = backend
        rows[arm]["treatment"]["flags"] = flags
        from replicate.gasgiant import treatment_fingerprint
        rows[arm]["treatment_fingerprint"] = treatment_fingerprint(
            rows[arm]["treatment"])
    treatment = treatment_for(C)
    treatment["baseline_flags"] = ["-O2"]
    treatment["candidate_flags"] = ["-O3"]
    v = verify_experiment(draft(C, samples=samples, bench_rows=rows,
                                treatment=treatment, plan=plan))
    assert v.decision == "keep", v.reason

def test_plan_permitted_fields_and_value_types():
    with pytest.raises(ValueError, match="not treatment"):
        ExperimentPlan(workload=dict(W), permitted_treatment_fields=("seed",))
    with pytest.raises(ValueError, match="duplicates"):
        ExperimentPlan(workload=dict(W),
                       permitted_treatment_fields=("flags", "flags"))
    with pytest.raises(ValueError, match="flags"):
        ExperimentPlan(workload=dict(W),
                       candidate_treatment={"flags": [3]})
    with pytest.raises(ValueError, match="build_number"):
        ExperimentPlan(workload=dict(W),
                       candidate_treatment={"build_number": True})
    with pytest.raises(ValueError, match="list/tuple"):
        ExperimentPlan(workload=dict(W), permitted_treatment_fields="flags")

def test_plan_logits_coverage_rows():
    plan = ExperimentPlan(workload=dict(W), logits_coverage_rows=4)
    v = verify_experiment(draft(C, gain=0.2, plan=plan))
    assert v.decision == "revert" and "coverage" in v.reason
    plan1 = ExperimentPlan(workload=dict(W), logits_coverage_rows=1)
    assert verify_experiment(draft(C, gain=0.2, plan=plan1)).decision == "keep"
    with pytest.raises(ValueError, match="coverage"):
        ExperimentPlan(workload={**W, "logits_coverage_rows": 2},
                       logits_coverage_rows=3)
    with pytest.raises(ValueError, match="positive int"):
        ExperimentPlan(workload=dict(W), logits_coverage_rows=True)

# ---- rejected reserve nothing; baseline reuse; normalized identity
def test_rejected_experiment_does_not_reserve_measurements(tmp_path):
    brain = GasGiantBrain(tmp_path / "b.db")
    slow = {"baseline": [100.0] * 3, "candidate": [100.1] * 3}
    rejected = brain.submit(draft(C, samples=slow,
                                  bench_rows=bench_rows(W, SAMPLES),
                                  attempt_id="rej"))
    assert rejected.decision == "revert"
    kept = submit(brain, C, gain=0.2, attempt_id="ok")
    assert kept.decision == "keep"
    # round 8: malformed rejected record is audit-only, no attempt
    assert brain.area_attempts[KEY] == 1

def test_baseline_reuse_and_normalized_measurement_identity(tmp_path):
    brain = GasGiantBrain(tmp_path / "b.db")
    submit(brain, C, gain=0.2, attempt_id="a1")
    samples2 = {"baseline": [100.0] * 3, "candidate": [130.0] * 3}
    rows = bench_rows(W, samples2)
    rows["baseline"] = bench_rows(W, SAMPLES)["baseline"]  # same execution
    kept = brain.submit(draft(C, samples=samples2, bench_rows=rows,
                              attempt_id="a2"))
    assert kept.decision == "keep"
    assert brain.area_attempts[KEY] == 2
    # same normalized ID (" 001 " == 1) naming a different record rejects
    brain2 = GasGiantBrain(tmp_path / "b2.db")
    rows_a = bench_rows(W, SAMPLES)
    for arm in rows_a:
        rows_a[arm]["measurement_id"] = 1 if arm == "baseline" else 2
        rows_a[arm]["measurement_ids"] = [rows_a[arm]["measurement_id"]]
        rows_a[arm]["records"][0]["measurement_id"] = \
            rows_a[arm]["measurement_id"]
    assert brain2.submit(draft(C, samples=SAMPLES, bench_rows=rows_a,
                               attempt_id="n1")).decision == "keep"
    rows_b = bench_rows(W, samples2)
    rows_b["baseline"]["measurement_id"] = " 001 "
    rows_b["baseline"]["measurement_ids"] = [" 001 "]
    rows_b["baseline"]["records"][0]["measurement_id"] = " 001 "
    rows_b["baseline"]["records"][0]["samples_ts"] = [90.0] * 3
    rows_b["baseline"]["records"][0]["avg_ts"] = 90.0
    rows_b["baseline"]["samples_ts"] = [90.0] * 3
    rows_b["baseline"]["tok_s"] = 90.0
    samples_b = {"baseline": [90.0] * 3, "candidate": [130.0] * 3}
    with pytest.raises(ValueError, match="measurement_id"):
        brain2.submit(draft(C, samples=samples_b, bench_rows=rows_b,
                            attempt_id="n2"))

# ---- unknown candidate: no ranking effect
def test_unknown_candidate_no_ranking_effect(tmp_path):
    brain = GasGiantBrain(tmp_path / "b.db")
    before = brain.score(C)
    unknown = Candidate("nope", C.area, "t", "m", 0.1, 0.1, C.effort, "v")
    d = ExperimentDraft.from_candidate(
        unknown, attempt_id="u1", workload=dict(W),
        treatment=treatment_for(unknown), reference_logits=REF,
        candidate_logits=REF, logits_shape=(1, 2), timing_samples=SAMPLES,
        bench_rows=bench_rows(W, SAMPLES),
        plan=ExperimentPlan(workload=dict(W)))
    assert brain.submit(d).decision == "revert"
    assert brain.score(C) == before
    assert brain.area_attempts == {} and brain.area_fail == {}
    assert GasGiantBrain(tmp_path / "b.db").score(C) == before

# ---- dedup attempt ID reserved, not reusable for different evidence
def test_dedup_attempt_id_not_reusable(tmp_path):
    brain = GasGiantBrain(tmp_path / "b.db")
    submit(brain, C, gain=0.2, attempt_id="g1")
    assert submit(brain, C, gain=0.2, attempt_id="g2").attempt_id == "g1"
    assert ExperimentLedger(tmp_path / "b.db").get("g2").attempt_id == "g1"
    with pytest.raises(ValueError, match="not reusable|different evidence"):
        submit(brain, C, gain=0.3, attempt_id="g2")
    assert brain.area_attempts[KEY] == 1

# ---- SQLite bulk relational consistency
def _tamper(tmp_path, fn):
    db = tmp_path / "b.db"
    brain = GasGiantBrain(db)
    submit(brain, C, gain=0.2, attempt_id="t1")
    submit(brain, C, gain=0.2, attempt_id="t2")  # alias
    con = sqlite3.connect(db); fn(con); con.commit(); con.close()
    with pytest.raises(ValueError):
        ExperimentLedger(db).records()

@pytest.mark.parametrize("fn", [
    lambda c: c.execute("UPDATE experiment_records SET decision='revert'"),
    lambda c: c.execute("UPDATE experiment_records SET area='quant'"),
    lambda c: c.execute("UPDATE experiment_records SET measured_gain=0.5"),
    lambda c: c.execute("UPDATE experiment_records SET ts=ts+1"),
    lambda c: c.execute("UPDATE experiment_records SET state='draft'"),
    lambda c: c.execute("DELETE FROM measurement_ids"),
    lambda c: c.execute("INSERT INTO measurement_ids (measurement_id, evidence_fingerprint, attempt_id, measurement_fingerprint) VALUES "
                        "('x','e','t1','f')"),
    lambda c: c.execute("UPDATE measurement_ids SET attempt_id='t2'"),
    lambda c: c.execute("UPDATE attempt_aliases SET identity_json='{}'"),
    lambda c: c.execute("UPDATE attempt_aliases SET "
                        "canonical_attempt_id='missing'"),
    lambda c: c.execute("INSERT INTO logits_artifacts VALUES "
                        "('" + "0" * 64 + "',1,x'00')"),
    lambda c: c.execute("INSERT INTO bench_artifacts VALUES "
                        "('" + "0" * 64 + "','{}')"),
])
def test_sqlite_bulk_relational_consistency(tmp_path, fn):
    _tamper(tmp_path, fn)

def test_sqlite_duplicate_evidence_row_rejected(tmp_path):
    db = tmp_path / "b.db"
    brain = GasGiantBrain(db)
    rec = submit(brain, C, gain=0.2, attempt_id="d1")
    d = rec.to_dict(); d["attempt_id"] = "d2"
    con = sqlite3.connect(db)
    con.execute("INSERT INTO experiment_records (attempt_id, canonical_json,"
                " workload_fingerprint, treatment_fingerprint, decision,"
                " area, gain_kind, measured_gain, ts, state,"
                " evidence_fingerprint) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                ("d2", json.dumps(d, sort_keys=True, separators=(",", ":")),
                 rec.workload_fingerprint, rec.treatment_fingerprint,
                 rec.decision, rec.area, rec.gain_kind, rec.measured_gain,
                 rec.ts, "committed", rec.evidence_fingerprint))
    con.commit(); con.close()
    with pytest.raises(ValueError, match="duplicate evidence"):
        ExperimentLedger(db).records()

# ---- policy migration: old DB replay
def _downgrade_policy(db, version):
    rec = ExperimentLedger(db).records()[0]
    d = rec.to_dict()
    policy = gg._policy_for_version(version)
    d["policy_version"] = version
    d["policy_fingerprint"] = gg.verification_policy_fingerprint(policy)
    plan = ExperimentPlan.from_dict(d["plan"]) if d["plan"] else None
    d["evidence_fingerprint"] = gg._evidence_fingerprint(
        d["workload_fingerprint"], d["treatment_fingerprint"], d["logits"],
        d["timing_samples"], d["bench_rows"], plan=plan, policy=policy)
    con = sqlite3.connect(db)
    con.execute("UPDATE experiment_records SET canonical_json=?,"
                " evidence_fingerprint=?",
                (json.dumps(d, sort_keys=True, separators=(",", ":")),
                 d["evidence_fingerprint"]))
    con.execute("UPDATE measurement_ids SET measurement_fingerprint=NULL,"
                " evidence_fingerprint=?", (d["evidence_fingerprint"],))
    con.execute("UPDATE learning_events SET evidence_fingerprint=?",
                (d["evidence_fingerprint"],))
    for aid, attr_json in con.execute(
            "SELECT attempt_id, attribution_json "
            "FROM learning_events").fetchall():
        if attr_json:
            attr = json.loads(attr_json)
            attr["evidence_fingerprint"] = d["evidence_fingerprint"]
            con.execute(
                "UPDATE learning_events SET attribution_json=? "
                "WHERE attempt_id=?",
                (json.dumps(attr, sort_keys=True,
                            separators=(",", ":")), aid))
    con.commit(); con.close()
    return d

@pytest.mark.parametrize("version", ["gas-giant-verification/6",
                                     "gas-giant-verification/5"])
def test_policy_migration_old_db_replay(tmp_path, version):
    db = tmp_path / "b.db"
    brain = GasGiantBrain(db)
    submit(brain, C, gain=0.2, attempt_id="old1")
    _downgrade_policy(db, version)
    replayed = GasGiantBrain(db)  # must not brick
    assert replayed.area_attempts[KEY] == 1
    rec = ExperimentLedger(db).get("old1")
    assert rec.policy_version == "gas-giant-verification/15"
    assert rec.decision == "keep" and rec.measured_gain == pytest.approx(0.2)
    # migrated DB keeps working for new experiments
    assert submit(replayed, C, gain=0.3, attempt_id="new1").decision == "keep"

def test_policy_migration_downgrades_strict_failure(tmp_path):
    db = tmp_path / "b.db"
    brain = GasGiantBrain(db)
    submit(brain, C, gain=0.2, attempt_id="old1")
    _downgrade_policy(db, "gas-giant-verification/6")
    # strip samples_complete (v6 tolerated missing, v7 strict does not)
    con = sqlite3.connect(db)
    (canon,) = con.execute("SELECT canonical_json FROM "
                           "experiment_records").fetchone()
    d = json.loads(canon)
    for arm in d["bench_rows"].values():
        arm.pop("samples_complete", None)
    plan = ExperimentPlan.from_dict(d["plan"])
    policy = gg._policy_for_version("gas-giant-verification/6")
    d["evidence_fingerprint"] = gg._evidence_fingerprint(
        d["workload_fingerprint"], d["treatment_fingerprint"], d["logits"],
        d["timing_samples"], d["bench_rows"], plan=plan, policy=policy)
    con.execute("UPDATE experiment_records SET canonical_json=?,"
                " evidence_fingerprint=?",
                (json.dumps(d, sort_keys=True, separators=(",", ":")),
                 d["evidence_fingerprint"]))
    con.execute("UPDATE measurement_ids SET evidence_fingerprint=?",
                (d["evidence_fingerprint"],))
    con.execute("UPDATE learning_events SET evidence_fingerprint=?",
                (d["evidence_fingerprint"],))
    for aid, attr_json in con.execute(
            "SELECT attempt_id, attribution_json "
            "FROM learning_events").fetchall():
        if attr_json:
            attr = json.loads(attr_json)
            attr["evidence_fingerprint"] = d["evidence_fingerprint"]
            con.execute(
                "UPDATE learning_events SET attribution_json=? "
                "WHERE attempt_id=?",
                (json.dumps(attr, sort_keys=True,
                            separators=(",", ":")), aid))
    con.commit(); con.close()
    replayed = GasGiantBrain(db)
    rec = ExperimentLedger(db).get("old1")
    assert rec.decision == "revert" and rec.measured_gain is None
    assert rec.diagnostic_gain == pytest.approx(0.2)
    assert replayed.area_gain == {}

def test_unknown_policy_never_validates(tmp_path):
    db = tmp_path / "b.db"
    brain = GasGiantBrain(db)
    submit(brain, C, gain=0.2, attempt_id="p1")
    con = sqlite3.connect(db)
    (canon,) = con.execute("SELECT canonical_json FROM "
                           "experiment_records").fetchone()
    d = json.loads(canon); d["policy_version"] = "gas-giant-verification/99"
    con.execute("UPDATE experiment_records SET canonical_json=?",
                (json.dumps(d, sort_keys=True, separators=(",", ":")),))
    con.commit(); con.close()
    with pytest.raises(ValueError, match="policy"):
        ExperimentLedger(db).records()

# ---- parser remaining types / samples_complete / ns stddev
@pytest.mark.parametrize("bad", [
    {"samples_complete": "yes"}, {"samples_complete": 1},
    {"measurement_id": ""}, {"measurement_id": "  "},
    {"measurement_id": 1.5}, {"measurement_id": True},
    {"measurement_id": ["x"]}, {"run_id": "other",
     "measurement_id": "mine"},
    {"stddev_ns": 999999999}, {"stddev_ns": 1.5}, {"stddev_ns": True},
    {"avg_ns": 5}, {"avg_ns": 1920000000.0}, {"avg_ns": True},
    {"samples_ns": [1920000000] * 3, "stddev_ts": 50.0},
    {"n_prompt": 128.0}, {"seed": "42"}, {"cpu_mask": 1.5},
    {"flash_attn": "yes"}, {"backends": "CPU"}, {"build_number": True},
    {"model_filename": 7}, {"type_k": 3}, {"use_mmap": 1},
])
def test_parser_remaining_types(bad):
    rows = parse_llama_bench(json.dumps([_row(**bad), _row(n_gen=32)]))
    assert [r["n_gen"] for r in rows] == [32], bad

def test_parser_samples_complete_honesty():
    rows = parse_llama_bench(json.dumps([_row(samples_complete=False)]))
    assert rows[0]["samples_complete"] is False
    assert rows[0]["samples_ts"] is None
    assert rows[0]["partial_samples_ts"] == [100.0] * 3
    r = _row(samples_complete=True); del r["samples_ts"]
    assert parse_llama_bench(json.dumps([r])) == []
    # avg_ns/stddev_ns consistent with ts evidence: accepted
    rows = parse_llama_bench(json.dumps(
        [_row(avg_ns=1920000000, stddev_ns=0)]))
    assert len(rows) == 1 and rows[0]["samples_complete"] is True
    # normalized duplicate identity across keys/types drops both
    rows = parse_llama_bench(json.dumps(
        [_row(measurement_id=1), _row(run_id=" 001 "), _row(n_gen=32)]))
    assert [r["n_gen"] for r in rows] == [32]

# ---- loader duplicate keys / shape / dtype errors
@pytest.mark.parametrize("text", [
    '{"shape":[1,2],"shape":[1,2],"logits":[0,1]}',
    '{"shape":[1,2],"logits":[0,1],"extra":1}',
    '{"shape":[1,2],"logits":[0,NaN]}',
    '{"shape":[1,2],"logits":[0,Infinity]}',
    '{"shape":"12","logits":[0,1]}',
    '{"shape":[1.0,2],"logits":[0,1]}',
    '{"shape":[true,2],"logits":[0,1]}',
    '{"shape":[1,2],"logits":{"a":1}}',
    '{"shape":[1,2],"logits":[0,true]}',
    '{"shape":[1,2],"dtype":"float32","logits":[0,1]}',
    '{"shape":[1,2],"dtype":32,"logits":[0,1]}',
    '{"shape":[1,2],"byte_order":"little-endian","logits":[0,1]}',
    '{"shape":[1,2],"byte_order":1,"logits":[0,1]}',
])
def test_loader_json_shape_dtype_duplicate(tmp_path, text):
    p = tmp_path / "l.json"; p.write_text(text)
    with pytest.raises(ValueError):
        load_logits(p)

def test_loader_shape_argument_contradiction_and_binary_json(tmp_path):
    p = tmp_path / "l.json"
    p.write_text(json.dumps({"shape": [2, 1], "logits": [0.0, 1.0]}))
    with pytest.raises(ValueError, match="contradicts"):
        load_logits(p, shape=(1, 2))
    with pytest.raises(ValueError, match="not raw binary"):
        load_logits_binary(p, (1, 2))
    with pytest.raises(ValueError):
        load_logits(123)
    with pytest.raises(ValueError):
        load_logits(p, dtype="F32")
    with pytest.raises(ValueError):
        load_logits(p, byte_order="middle")
