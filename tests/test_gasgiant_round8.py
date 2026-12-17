"""Round-8 adversarial tests: expert round-7 REVISE (419/419 bundled,
prior 175/236, new 7/21, round-6 harness 21/27). Learning keyed by
measurement set, valid losses reserve identity, malformed audit has
no ranking penalty, planned flags need execution evidence, controlled
workload fields, n_logits_rows naming, audit-note dedup alias replay,
out-of-order timestamps, NULL fingerprint, round-5 DB migration."""
import copy, json, sqlite3
import pytest
import replicate.gasgiant as gg
from replicate.gasgiant import (CATALOGUE, ExperimentLedger, ExperimentPlan,
    GasGiantBrain, treatment_fingerprint, verify_experiment)
from gasgiant_helpers import (BASE_COMMIT, CAND_COMMIT, W, bench_rows,
                              draft, submit, treatment_for)

C = CATALOGUE[0]
KEY = (C.area, C.gain_kind)
SAMPLES = {"baseline": [100.0] * 3, "candidate": [120.0] * 3}
LOSS = {"baseline": [100.0] * 3, "candidate": [90.0] * 3}

# ---- reused candidate measurements: no repeated reward, plan-only too
def test_reused_candidate_measurements_no_repeated_reward(tmp_path):
    brain = GasGiantBrain(tmp_path / "b.db")
    rows = bench_rows(W, SAMPLES)
    rows["candidate"]["records"][0]["backend"] = "CPU"
    rows["candidate"]["treatment"]["backend"] = "CPU"
    rows["candidate"]["treatment_fingerprint"] = treatment_fingerprint(
        rows["candidate"]["treatment"])
    brain.submit(draft(C, samples=SAMPLES, bench_rows=rows,
                       attempt_id="r1"))
    assert brain.area_attempts[KEY] == 1
    gain_before = list(brain.area_gain[KEY])
    # same candidate executions, plan-only change + new note: the
    # plan now declares the backend the execution already carried
    plan2 = ExperimentPlan(
        workload=dict(W),
        baseline_treatment={"build_commit": BASE_COMMIT},
        candidate_treatment={"build_commit": CAND_COMMIT,
                             "backend": "CPU"})
    rec = brain.submit(draft(C, samples=SAMPLES, bench_rows=rows,
                             attempt_id="r2",
                             note="plan-only change", plan=plan2))
    assert rec.decision == "keep"
    assert brain.area_attempts[KEY] == 1
    assert brain.area_gain[KEY] == gain_before
    # replay agrees
    brain2 = GasGiantBrain(tmp_path / "b.db")
    assert brain2.area_attempts[KEY] == 1
    assert brain2.area_gain[KEY] == gain_before
    # genuinely new candidate measurements still learn (baseline reuse)
    samples2 = {"baseline": [100.0] * 3, "candidate": [130.0] * 3}
    rows2 = bench_rows(W, samples2)
    rows2["baseline"] = bench_rows(W, SAMPLES)["baseline"]
    brain.submit(draft(C, samples=samples2, bench_rows=rows2,
                       attempt_id="r3"))
    assert brain.area_attempts[KEY] == 2

def test_reused_candidate_loss_no_repeated_penalty(tmp_path):
    brain = GasGiantBrain(tmp_path / "b.db")
    rec = brain.submit(draft(C, samples=LOSS, attempt_id="l1"))
    assert rec.decision == "revert" and rec.measured_gain is not None
    assert brain.area_attempts[KEY] == 1 and brain.area_fail[KEY] == 1
    brain.submit(draft(C, samples=LOSS, attempt_id="l2", note="again"))
    assert brain.area_attempts[KEY] == 1 and brain.area_fail[KEY] == 1

# ---- valid losses durably reserve measurement identity
def test_valid_loss_reserves_identity(tmp_path):
    db = tmp_path / "b.db"
    brain = GasGiantBrain(db)
    rec = brain.submit(draft(C, samples=LOSS, attempt_id="loss1"))
    assert rec.decision == "revert"
    con = sqlite3.connect(db)
    reserved = {r[0] for r in con.execute(
        "SELECT measurement_id FROM measurement_ids")}
    con.close()
    assert reserved  # loss reserved durably, not just in memory
    # same ID naming a different record is rejected after reopen
    brain2 = GasGiantBrain(db)
    rows = bench_rows(W, SAMPLES)
    # reuse loss candidate ID but with different samples/record
    loss_rows = bench_rows(W, LOSS)
    cand_id = loss_rows["candidate"]["measurement_id"]
    rows["candidate"]["measurement_id"] = cand_id
    rows["candidate"]["measurement_ids"] = [cand_id]
    rows["candidate"]["records"][0]["measurement_id"] = cand_id
    with pytest.raises(ValueError, match="measurement_id"):
        brain2.submit(draft(C, samples=SAMPLES, bench_rows=rows,
                            attempt_id="steal"))
    # identical reuse of the loss measurements is not a conflict
    brain2.submit(draft(C, samples=LOSS, attempt_id="loss2"))
    assert brain2.area_attempts[KEY] == 1  # keyed set: no double count

# ---- malformed known candidate: audit only, no ranking penalty
@pytest.mark.parametrize("mutate", [
    lambda rows: rows["candidate"].pop("records"),
    lambda rows: rows["candidate"].update(samples_complete=False),
    lambda rows: rows.pop("candidate"),
])
def test_malformed_known_candidate_no_ranking_penalty(tmp_path, mutate):
    brain = GasGiantBrain(tmp_path / "b.db")
    before = brain.score(C)
    rows = bench_rows(W, SAMPLES)
    mutate(rows)
    rec = brain.submit(draft(C, samples=SAMPLES, bench_rows=rows,
                             attempt_id="bad1"))
    assert rec.decision == "revert" and rec.measured_gain is None
    assert brain.score(C) == before
    assert brain.area_attempts == {} and brain.area_fail == {}
    assert brain.area_gain == {}
    # audit record is still in the ledger, replay also penalty-free
    assert ExperimentLedger(tmp_path / "b.db").get("bad1") is not None
    brain2 = GasGiantBrain(tmp_path / "b.db")
    assert brain2.score(C) == before and brain2.area_attempts == {}
    # and it reserved nothing: same measurements can still keep+learn
    kept = submit(brain, C, gain=0.2, attempt_id="good1")
    assert kept.decision == "keep" and brain.area_attempts[KEY] == 1

def test_correctness_loss_still_penalized(tmp_path):
    brain = GasGiantBrain(tmp_path / "b.db")
    rec = submit(brain, C, gain=0.2, correct=False, attempt_id="cf1")
    assert rec.decision == "revert" and not rec.correctness_ok
    assert brain.area_attempts[KEY] == 1
    assert brain.area_correctness_fail[KEY] == 1

# ---- planned flags: execution evidence, not declaration
def test_planned_flags_require_execution_evidence():
    plan = ExperimentPlan(
        workload=dict(W),
        baseline_treatment={"build_commit": BASE_COMMIT, "flags": ["-O2"]},
        candidate_treatment={"build_commit": CAND_COMMIT,
                             "flags": ["-O3"]})
    treatment = treatment_for(C)
    treatment["baseline_flags"] = ["-O2"]
    treatment["candidate_flags"] = ["-O3"]
    nested = treatment_for(C)
    nested["baseline"] = {"flags": ["-O2"]}
    nested["candidate"] = {"flags": ["-O3"]}
    for t in (treatment, nested):
        v = verify_experiment(draft(C, samples=SAMPLES, treatment=t,
                                    plan=plan))
        assert v.decision == "revert" and "execution evidence" in v.reason
    # flags in the original bench records: keeps
    rows = bench_rows(W, SAMPLES)
    for arm, flags in (("baseline", ["-O2"]), ("candidate", ["-O3"])):
        rows[arm]["records"][0]["flags"] = flags
        rows[arm]["treatment"]["flags"] = flags
        rows[arm]["treatment_fingerprint"] = treatment_fingerprint(
            rows[arm]["treatment"])
    v = verify_experiment(draft(C, samples=SAMPLES, bench_rows=rows,
                                treatment=treatment, plan=plan))
    assert v.decision == "keep", v.reason
    # execution evidence contradicting the plan: reverts
    rows["candidate"]["records"][0]["flags"] = ["-O2"]
    rows["candidate"]["treatment"]["flags"] = ["-O2"]
    rows["candidate"]["treatment_fingerprint"] = treatment_fingerprint(
        rows["candidate"]["treatment"])
    v = verify_experiment(draft(C, samples=SAMPLES, bench_rows=rows,
                                treatment=treatment, plan=plan))
    assert v.decision == "revert"

# ---- controlled workload fields required
@pytest.mark.parametrize("field,bad", [
    ("n_depth", None), ("n_depth", -1), ("n_depth", True),
    ("use_mmap", None), ("use_mmap", 1), ("use_mmap", "yes"),
    ("flash_attn", None), ("flash_attn", "on"), ("flash_attn", 3),
])
def test_controlled_workload_fields_required(field, bad):
    w = dict(W)
    if bad is None:
        w.pop(field)
    else:
        w[field] = bad
    v = verify_experiment(draft(C, gain=0.2, workload=w,
                                plan=ExperimentPlan(workload=w)))
    assert v.decision == "revert" and field in v.reason, v.reason

def test_controlled_fields_must_match_bench_evidence():
    rows = bench_rows(W, SAMPLES)
    for arm in rows:
        rows[arm]["records"][0]["use_mmap"] = False
        rows[arm]["workload"]["use_mmap"] = False
        from replicate.gasgiant import workload_fingerprint
        rows[arm]["workload_fingerprint"] = workload_fingerprint(
            rows[arm]["workload"])
    v = verify_experiment(draft(C, samples=SAMPLES, bench_rows=rows))
    assert v.decision == "revert" and "use_mmap" in v.reason
    # flash_attn int form is legitimate controlled evidence
    w = {**W, "flash_attn": 1}
    v = verify_experiment(draft(C, gain=0.2, workload=w,
                                bench_rows=bench_rows(w, SAMPLES),
                                plan=ExperimentPlan(workload=w)))
    assert v.decision == "keep", v.reason

# ---- logits coverage n_logits_rows naming
def test_n_logits_rows_coverage_naming():
    for where in ("workload", "plan", "plan_dict"):
        if where == "workload":
            w = {**W, "n_logits_rows": 4}
            d = draft(C, gain=0.2, workload=w,
                      plan=ExperimentPlan(workload=w))
        elif where == "plan":
            d = draft(C, gain=0.2,
                      plan=ExperimentPlan(workload=dict(W),
                                          logits_coverage_rows=4))
        else:
            d = draft(C, gain=0.2,
                      plan={"workload": dict(W), "n_logits_rows": 4})
        v = verify_experiment(d)
        assert v.decision == "revert" and "coverage" in v.reason, where
    w = {**W, "n_logits_rows": 1}
    v = verify_experiment(draft(C, gain=0.2, workload=w,
                                plan=ExperimentPlan(workload=w)))
    assert v.decision == "keep", v.reason
    with pytest.raises(ValueError, match="contradict"):
        ExperimentPlan(workload={**W, "n_logits_rows": 2},
                       logits_coverage_rows=3)

# ---- audit note dedup alias replay
def test_audit_note_dedup_alias_replay(tmp_path):
    db = tmp_path / "b.db"
    brain = GasGiantBrain(db)
    submit(brain, C, gain=0.2, attempt_id="n1", note="first note")
    rec = submit(brain, C, gain=0.2, attempt_id="n2",
                 note="different audit note")
    assert rec.attempt_id == "n1"  # deduped despite note
    assert brain.area_attempts[KEY] == 1
    # replay must not brick on alias identity (note excluded)
    brain2 = GasGiantBrain(db)
    assert brain2.area_attempts[KEY] == 1
    assert ExperimentLedger(db).get("n2").attempt_id == "n1"
    # same attempt, different note only: idempotent retry
    submit(brain2, C, gain=0.2, attempt_id="n1", note="retry note")
    assert brain2.area_attempts[KEY] == 1

# ---- out-of-order timestamps: baseline reuse reservations stable
def test_out_of_order_timestamps_baseline_reuse(tmp_path):
    db = tmp_path / "b.db"
    brain = GasGiantBrain(db)
    ledger = ExperimentLedger(db)
    v1 = verify_experiment(draft(C, samples=SAMPLES, attempt_id="t-late"))
    ledger.append(gg.replace(v1, ts=2000.0))
    samples2 = {"baseline": [100.0] * 3, "candidate": [130.0] * 3}
    rows2 = bench_rows(W, samples2)
    rows2["baseline"] = bench_rows(W, SAMPLES)["baseline"]  # reuse
    v2 = verify_experiment(draft(C, samples=samples2, bench_rows=rows2,
                                 attempt_id="t-early"))
    ledger.append(gg.replace(v2, ts=1000.0))  # earlier ts, later insert
    recs = ExperimentLedger(db).records()  # must not brick
    assert [r.attempt_id for r in recs] == ["t-late", "t-early"]
    brain2 = GasGiantBrain(db)
    assert brain2.area_attempts[KEY] == 2

# ---- NULL fingerprint: no silent repair
@pytest.mark.parametrize("col", ["workload_fingerprint",
                                 "treatment_fingerprint",
                                 "evidence_fingerprint", "state"])
def test_null_fingerprint_no_silent_repair(tmp_path, col):
    db = tmp_path / "b.db"
    brain = GasGiantBrain(db)
    submit(brain, C, gain=0.2, attempt_id="x1")
    con = sqlite3.connect(db)
    con.execute(f"UPDATE experiment_records SET {col}=NULL")
    con.commit(); con.close()
    with pytest.raises(ValueError, match="NULL"):
        ExperimentLedger(db).records()
    con = sqlite3.connect(db)
    val = con.execute(f"SELECT {col} FROM experiment_records").fetchone()[0]
    con.close()
    assert val is None  # not repaired behind our back

def test_null_measurement_fingerprint_no_silent_repair(tmp_path):
    db = tmp_path / "b.db"
    brain = GasGiantBrain(db)
    submit(brain, C, gain=0.2, attempt_id="x1")
    con = sqlite3.connect(db)
    con.execute("UPDATE measurement_ids SET measurement_fingerprint=NULL")
    con.commit(); con.close()
    with pytest.raises(ValueError):
        ExperimentLedger(db).records()

# ---- round-5 DB migration: legacy fingerprint formula + schema
def test_round5_db_migration_fingerprint(tmp_path):
    db = tmp_path / "b.db"
    brain = GasGiantBrain(db)
    rec = submit(brain, C, gain=0.2, attempt_id="old5")
    # rewrite as a genuine round-5 record: v5 policy, legacy evidence
    # fingerprint (no plan/artifact keys), no plan keys in canonical
    # JSON, pre-column schema (state/evidence columns dropped values)
    d = rec.to_dict()
    policy5 = gg._policy_for_version("gas-giant-verification/5")
    d["policy_version"] = "gas-giant-verification/5"
    d["policy_fingerprint"] = gg.verification_policy_fingerprint(policy5)
    d["evidence_fingerprint"] = gg._evidence_fingerprint(
        d["workload_fingerprint"], d["treatment_fingerprint"],
        d["logits"], d["timing_samples"], d["bench_rows"], policy=policy5)
    d.pop("plan", None); d.pop("bench_artifact_hashes", None)
    con = sqlite3.connect(db)
    con.execute("UPDATE experiment_records SET canonical_json=?,"
                " evidence_fingerprint=NULL, state=NULL",
                (json.dumps(d, sort_keys=True, separators=(",", ":")),))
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
    # simulate pre-column schema by marking columns as newly added is
    # internal; instead verify migration via a fresh ledger object
    # whose schema check sees existing columns -- NULL state/evidence
    # with a prior-policy record is migration, not tamper.
    replayed = GasGiantBrain(db)
    got = ExperimentLedger(db).get("old5")
    assert got.policy_version == "gas-giant-verification/15"
    assert got.decision == "keep", got.reason
    assert replayed.area_attempts[KEY] == 1
    # migrated DB keeps working
    assert submit(replayed, C, gain=0.3, attempt_id="new8").decision == "keep"
