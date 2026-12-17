"""Round-9 adversarial tests: expert round-8 REVISE (446/446 bundled,
prior 192/257, new 5/19, round-7 harness 17/21). Overlapping
measurement sets earn per-execution credit only; live brain agrees
with replay; correcting invalid effort/gain_kind is not aliased to
the invalid record; malformed vocab is audit-only; plan-forbidden
flat treatment and unplanned flags contradicting execution revert;
corrupted audit records raise; round-5 historical decision and
round-6/7 audit-only learning survive migration."""
import json, math, sqlite3
import pytest
import replicate.gasgiant as gg
from replicate.gasgiant import (CATALOGUE, ExperimentLedger,
    ExperimentPlan, GasGiantBrain, treatment_fingerprint,
    verify_experiment, workload_fingerprint)
from gasgiant_helpers import (BASE_COMMIT, CAND_COMMIT, W, bench_row,
                              bench_rows, draft, submit, treatment_for)

C = CATALOGUE[0]
KEY = (C.area, C.gain_kind)
SAMPLES = {"baseline": [100.0] * 3, "candidate": [120.0] * 3}
LOSS = {"baseline": [100.0] * 3, "candidate": [90.0] * 3}

def multi_candidate_rows(ids, per_record_samples):
    rows = [bench_row(W, s, mid, CAND_COMMIT, "d" * 64)
            for mid, s in zip(ids, per_record_samples)]
    samples = [v for s in per_record_samples for v in s]
    mean = sum(samples) / len(samples)
    sd = math.sqrt(sum((v - mean) ** 2 for v in samples) / len(samples))
    row = dict(rows[0])
    row.update(samples_ts=samples, reps=len(samples), tok_s=mean,
               stddev=sd, declared_rows=len(ids),
               measurement_count=len(ids), measurement_id=ids[0],
               measurement_ids=list(ids),
               records=[r["records"][0] for r in rows],
               record=rows[0]["records"][0])
    base = bench_rows(W, SAMPLES)["baseline"]
    return {"baseline": base, "candidate": row}, samples

# ---- overlapping measurement sets: per-execution credit only
def test_overlapping_sets_per_execution_credit(tmp_path):
    db = tmp_path / "b.db"
    brain = GasGiantBrain(db)
    rows, cand = multi_candidate_rows(["m-a", "m-b"], [[120.0] * 3] * 2)
    samples = {"baseline": [100.0] * 3, "candidate": cand}
    rec = brain.submit(draft(C, samples=samples, bench_rows=rows,
                             attempt_id="o1"))
    assert rec.decision == "keep", rec.reason
    assert brain.area_attempts[KEY] == 1.0
    assert brain.area_gain[KEY] == [pytest.approx(0.2), 1.0]
    # overlap: m-b reused, m-c new -> half credit, not a full reward
    rows2, cand2 = multi_candidate_rows(["m-b", "m-c"], [[120.0] * 3] * 2)
    rec2 = brain.submit(draft(C, samples=samples, bench_rows=rows2,
                              attempt_id="o2", note="overlap"))
    assert rec2.decision == "keep", rec2.reason
    assert brain.area_attempts[KEY] == pytest.approx(1.5)
    total, n = brain.area_gain[KEY]
    assert n == pytest.approx(1.5) and total == pytest.approx(0.3)
    # fully reused set: no credit at all
    brain.submit(draft(C, samples=samples, bench_rows=rows2,
                       attempt_id="o3", note="again"))
    assert brain.area_attempts[KEY] == pytest.approx(1.5)
    # replay agrees exactly
    replayed = GasGiantBrain(db)
    assert replayed.area_attempts == brain.area_attempts
    assert replayed.area_gain == brain.area_gain
    assert replayed.score(C) == brain.score(C)

def test_overlapping_loss_fractional_penalty(tmp_path):
    brain = GasGiantBrain(tmp_path / "b.db")
    rows, cand = multi_candidate_rows(["m-a", "m-b"], [[90.0] * 3] * 2)
    samples = {"baseline": [100.0] * 3, "candidate": cand}
    brain.submit(draft(C, samples=samples, bench_rows=rows,
                       attempt_id="l1"))
    rows2, _ = multi_candidate_rows(["m-b", "m-c"], [[90.0] * 3] * 2)
    brain.submit(draft(C, samples=samples, bench_rows=rows2,
                       attempt_id="l2"))
    assert brain.area_attempts[KEY] == pytest.approx(1.5)
    assert brain.area_fail[KEY] == pytest.approx(1.5)

# ---- live vs replay agreement (external commits)
def test_live_brain_syncs_external_commits(tmp_path):
    db = tmp_path / "b.db"
    live = GasGiantBrain(db)
    other = GasGiantBrain(db)
    submit(other, C, gain=0.2, attempt_id="ext1")
    # live score/attempts must match a fresh replay, not stale state
    assert live.score(C) == GasGiantBrain(db).score(C)
    assert live.area_attempts[KEY] == 1.0
    # and a subsequent live submit credits overlapping executions
    # against the external commit, exactly as replay would
    submit(live, C, gain=0.2, attempt_id="ext2", note="same executions")
    assert live.area_attempts[KEY] == 1.0
    assert GasGiantBrain(db).area_attempts == live.area_attempts
    assert GasGiantBrain(db).area_gain == live.area_gain

# ---- correcting invalid effort/gain_kind: no alias corruption
@pytest.mark.parametrize("bad", [{"effort": 0.99},
                                 {"gain_kind": "tooling_wall_time"},
                                 {"area": "quant"}])
def test_correcting_invalid_declaration_not_aliased(tmp_path, bad):
    db = tmp_path / "b.db"
    brain = GasGiantBrain(db)
    invalid = gg.replace(draft(C, samples=SAMPLES, attempt_id="bad1"),
                         **bad)
    rec = brain.submit(invalid)
    assert rec.decision == "revert" and rec.measured_gain is None
    assert brain.area_attempts == {} and brain.area_gain == {}
    # corrected declaration, same executions: different evidence,
    # must keep and learn -- not dedup-alias to the invalid record
    fixed = brain.submit(draft(C, samples=SAMPLES, attempt_id="fix1"))
    assert fixed.attempt_id == "fix1" and fixed.decision == "keep", \
        fixed.reason
    assert brain.area_attempts[KEY] == 1.0
    assert ExperimentLedger(db).get("fix1").decision == "keep"
    assert GasGiantBrain(db).area_attempts == brain.area_attempts

# ---- malformed vocab: audit-only, no penalty, correctable
@pytest.mark.parametrize("vocab", ["2", True, 0, -1, 2.0, None])
def test_malformed_vocab_audit_only(tmp_path, vocab):
    db = tmp_path / "b.db"
    brain = GasGiantBrain(db)
    before = brain.score(C)
    w = dict(W)
    if vocab is None:
        w.pop("n_vocab")
    else:
        w["n_vocab"] = vocab
    rec = brain.submit(draft(C, samples=SAMPLES, workload=w,
                             plan=ExperimentPlan(workload=w),
                             attempt_id="voc1"))
    assert rec.decision == "revert" and rec.measured_gain is None
    assert "vocab" in rec.reason
    assert brain.score(C) == before
    assert brain.area_attempts == {} and brain.area_fail == {}
    assert ExperimentLedger(db).get("voc1") is not None  # audit kept
    assert GasGiantBrain(db).area_attempts == {}
    # corrected vocab, same executions: learns
    fixed = brain.submit(draft(C, samples=SAMPLES, attempt_id="voc2"))
    assert fixed.decision == "keep" and brain.area_attempts[KEY] == 1.0

def test_contradictory_vocab_aliases_audit_only(tmp_path):
    brain = GasGiantBrain(tmp_path / "b.db")
    w = {**W, "vocab_size": 999}
    rec = brain.submit(draft(C, samples=SAMPLES, workload=w,
                             plan=ExperimentPlan(workload=w),
                             attempt_id="voc-alias"))
    assert rec.decision == "revert" and "vocab" in rec.reason
    assert brain.area_attempts == {}

def test_wellformed_vocab_mismatch_still_correctness_penalty(tmp_path):
    brain = GasGiantBrain(tmp_path / "b.db")
    rec = brain.submit(draft(C, samples=SAMPLES,
                             workload={**W, "n_vocab": 1024},
                             plan=ExperimentPlan(
                                 workload={**W, "n_vocab": 1024}),
                             attempt_id="voc-mismatch"))
    assert rec.decision == "revert" and not rec.correctness_ok
    assert brain.area_attempts[KEY] == 1.0
    assert brain.area_correctness_fail[KEY] == 1.0

# ---- plan-forbidden flat treatment / unplanned flags
def _rows_with_flags(base_flags, cand_flags):
    rows = bench_rows(W, SAMPLES)
    for arm, flags in (("baseline", base_flags), ("candidate", cand_flags)):
        rows[arm]["records"][0]["flags"] = flags
        rows[arm]["treatment"]["flags"] = flags
        rows[arm]["treatment_fingerprint"] = treatment_fingerprint(
            rows[arm]["treatment"])
    return rows

def test_plan_forbidden_flat_treatment_reverts():
    plan = ExperimentPlan(workload=dict(W),
                          permitted_treatment_fields=("build_commit",),
                          baseline_treatment={"build_commit": BASE_COMMIT},
                          candidate_treatment={"build_commit": CAND_COMMIT})
    treatment = treatment_for(C)
    treatment["candidate_flags"] = ["-O3"]
    v = verify_experiment(draft(C, samples=SAMPLES, treatment=treatment,
                                bench_rows=_rows_with_flags(["-O2"], ["-O3"]),
                                plan=plan))
    assert v.decision == "revert" and "not permitted" in v.reason
    # top-level flat flags are treatment too
    treatment2 = treatment_for(C); treatment2["flags"] = ["-O3"]
    v2 = verify_experiment(draft(C, samples=SAMPLES, treatment=treatment2,
                                 bench_rows=_rows_with_flags(["-O2"], ["-O3"]),
                                 plan=plan))
    assert v2.decision == "revert" and "not permitted" in v2.reason

@pytest.mark.parametrize("declare", ["flat", "nested", "top"])
def test_unplanned_flags_contradicting_execution_revert(declare):
    treatment = treatment_for(C)
    if declare == "flat":
        treatment["candidate_flags"] = ["-O3"]
    elif declare == "nested":
        treatment["baseline"] = {"flags": ["-O3"]}
    else:
        treatment["flags"] = ["-O3"]
    # execution actually ran -O2; plan declares no flags at all
    v = verify_experiment(draft(
        C, samples=SAMPLES, treatment=treatment,
        bench_rows=_rows_with_flags(["-O2"], ["-O2"])))
    assert v.decision == "revert" and "contradicts bench" in v.reason, \
        v.reason
    # agreeing unplanned flags keep
    agree = (["-O3"], ["-O2"]) if declare == "nested" else (["-O2"], ["-O3"])
    v2 = verify_experiment(draft(
        C, samples=SAMPLES, treatment=treatment,
        bench_rows=_rows_with_flags(*agree)))
    assert v2.decision == "keep", v2.reason

# ---- corrupted audit record: raises, never silently skipped
@pytest.mark.parametrize("corrupt", ["state-draft", "not-dict",
                                     "missing-state", "bad-json"])
def test_corrupted_audit_record_raises(tmp_path, corrupt):
    db = tmp_path / "b.db"
    brain = GasGiantBrain(db)
    rows = bench_rows(W, SAMPLES)
    rows["candidate"].pop("records")  # malformed -> audit-only
    rec = brain.submit(draft(C, samples=SAMPLES, bench_rows=rows,
                             attempt_id="audit1"))
    assert rec.decision == "revert" and brain.area_attempts == {}
    con = sqlite3.connect(db)
    (canon,) = con.execute("SELECT canonical_json FROM "
                           "experiment_records").fetchone()
    if corrupt == "bad-json":
        new = "{not json"
    elif corrupt == "not-dict":
        new = json.dumps(["audit1"])
    else:
        d = json.loads(canon)
        if corrupt == "state-draft":
            d["state"] = "draft"
        else:
            d.pop("state")
        new = json.dumps(d, sort_keys=True, separators=(",", ":"))
    con.execute("UPDATE experiment_records SET canonical_json=?", (new,))
    con.commit(); con.close()
    with pytest.raises(ValueError):
        ExperimentLedger(db).records()
    with pytest.raises(ValueError):
        GasGiantBrain(db)
    with pytest.raises(ValueError):
        brain.score(C)  # live agrees with replay: both raise

# ---- migration: historical decision / audit learning preserved
def _downgrade(db, version, mutate=None):
    rec = ExperimentLedger(db).records()[0]
    d = rec.to_dict()
    policy = gg._policy_for_version(version)
    d["policy_version"] = version
    d["policy_fingerprint"] = gg.verification_policy_fingerprint(policy)
    if mutate:
        mutate(d)
    # reason/outcome as derived under the historical policy
    plan = ExperimentPlan.from_dict(d["plan"]) if d.get("plan") else None
    derived = gg._derive_outcome(
        candidate=d["candidate"], area=d["area"],
        gain_kind=d["gain_kind"], effort=d["effort"],
        workload=d["workload"], treatment=d["treatment"],
        logits=d["logits"], timing_samples=d["timing_samples"],
        bench_rows=d["bench_rows"], plan=plan, policy=policy)
    for k in ("decision", "measured_gain", "diagnostic_gain",
              "correctness_ok", "reason"):
        d[k] = derived[k]
    d["evidence_fingerprint"] = gg._evidence_fingerprint(
        d["workload_fingerprint"], d["treatment_fingerprint"],
        d["logits"], d["timing_samples"], d["bench_rows"],
        plan=plan, policy=policy, candidate=d["candidate"],
        area=d["area"], gain_kind=d["gain_kind"], effort=d["effort"])
    if version == "gas-giant-verification/5":
        d.pop("plan", None); d.pop("bench_artifact_hashes", None)
    con = sqlite3.connect(db)
    con.execute("UPDATE experiment_records SET canonical_json=?,"
                " decision=?, measured_gain=?, evidence_fingerprint=?",
                (json.dumps(d, sort_keys=True, separators=(",", ":")),
                 d["decision"], d["measured_gain"],
                 d["evidence_fingerprint"]))
    con.execute("UPDATE measurement_ids SET evidence_fingerprint=?",
                (d["evidence_fingerprint"],))
    # genuine era durable state names the era evidence fingerprint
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

def test_round5_migration_preserves_historical_decision(tmp_path):
    db = tmp_path / "b.db"
    brain = GasGiantBrain(db)
    submit(brain, C, gain=0.2, attempt_id="old5")
    def strip(d):
        for arm in d["bench_rows"].values():
            arm.pop("samples_complete", None)  # v5 tolerated, v9 strict
    _downgrade(db, "gas-giant-verification/5", strip)
    replayed = GasGiantBrain(db)
    rec = ExperimentLedger(db).get("old5")
    assert rec.policy_version == "gas-giant-verification/15"
    assert rec.historical_policy_version == "gas-giant-verification/5"
    assert rec.decision == "keep"  # historical decision, not downgraded
    assert rec.measured_gain == pytest.approx(0.2)
    assert replayed.area_attempts[KEY] == 1.0
    assert replayed.area_gain[KEY][1] == 1.0
    # second replay is stable (historical outcome persists)
    assert GasGiantBrain(db).area_attempts == replayed.area_attempts
    assert ExperimentLedger(db).get("old5").decision == "keep"

@pytest.mark.parametrize("version", ["gas-giant-verification/6",
                                     "gas-giant-verification/7"])
def test_round67_audit_migration_preserves_learning(tmp_path, version):
    db = tmp_path / "b.db"
    brain = GasGiantBrain(db)
    rows = bench_rows(W, SAMPLES)
    rows["candidate"]["samples_complete"] = False  # malformed evidence
    rec = brain.submit(draft(C, samples=SAMPLES, bench_rows=rows,
                             attempt_id="audit-old"))
    assert rec.decision == "revert"
    assert brain.area_attempts == {}  # round-9 audit-only: no penalty
    _downgrade(db, version)
    replayed = GasGiantBrain(db)
    # historical penalty preserved: migration does not erase learning
    assert replayed.area_attempts[KEY] == 1.0
    assert replayed.area_fail[KEY] == 1.0
    assert replayed.area_gain == {}
    migrated = ExperimentLedger(db).get("audit-old")
    assert migrated.decision == "revert"
    assert migrated.historical_policy_version == version
    # corrected valid resubmission still learns (credit not consumed)
    fixed = submit(replayed, C, gain=0.2, attempt_id="audit-fixed")
    assert fixed.decision == "keep"
    assert replayed.area_attempts[KEY] == 2.0
    assert GasGiantBrain(db).area_attempts == replayed.area_attempts

def test_round8_audit_migration_no_retroactive_penalty(tmp_path):
    db = tmp_path / "b.db"
    brain = GasGiantBrain(db)
    rows = bench_rows(W, SAMPLES)
    rows["candidate"]["samples_complete"] = False
    brain.submit(draft(C, samples=SAMPLES, bench_rows=rows,
                       attempt_id="audit8"))
    _downgrade(db, "gas-giant-verification/8")
    replayed = GasGiantBrain(db)
    assert replayed.area_attempts == {} and replayed.area_fail == {}
