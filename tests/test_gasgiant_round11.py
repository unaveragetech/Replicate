"""Round-11 adversarial tests: expert round-10 REVISE (506/506
bundled, prior 220/293, new 5/13, round-9 harness 12/17).
Transactional durable learning events + cursor; unified brain/ledger
lock; migrated identical-evidence alias valid; samples_ns fresh
credit; noise-rejected learning failure; historical annotation
alias/penalty provenance; execution-evidence binding (correctness /
performance identity, observed flags, prompt identity); migration
round-5 success and round-6 audit under their own policies."""
import json, sqlite3, threading, time
import pytest
import replicate.gasgiant as gg
from replicate.gasgiant import (CATALOGUE, ExperimentLedger,
    ExperimentPlan, GasGiantBrain, parse_llama_bench,
    treatment_fingerprint, workload_fingerprint)
from gasgiant_helpers import W, bench_rows, draft, submit, treatment_for
from test_gasgiant_round9 import _downgrade, multi_candidate_rows

C = CATALOGUE[0]
KEY = (C.area, C.gain_kind)
SAMPLES = {"baseline": [100.0] * 3, "candidate": [120.0] * 3}
LOSS = {"baseline": [100.0] * 3, "candidate": [90.0] * 3}

def _sql(db, q, args=()):
    con = sqlite3.connect(db)
    rows = con.execute(q, args).fetchall()
    con.commit(); con.close()
    return rows

# ---- transactional learning events, durable cursor
def test_learning_event_committed_with_record_and_cursor(tmp_path):
    db = tmp_path / "b.db"
    brain = GasGiantBrain(db)
    submit(brain, C, gain=0.2, attempt_id="e1")
    submit(brain, C, gain=0.3, attempt_id="e2")
    events = _sql(db, "SELECT seq, attempt_id FROM learning_events "
                      "ORDER BY seq")
    assert [a for _s, a in events] == ["e1", "e2"]
    assert brain._learning_cursor == events[-1][0]
    replayed = GasGiantBrain(db)
    assert replayed._learning_cursor == brain._learning_cursor
    assert replayed.area_attempts == brain.area_attempts == {KEY: 2.0}

def test_deleted_learning_event_is_corruption(tmp_path):
    db = tmp_path / "b.db"
    brain = GasGiantBrain(db)
    submit(brain, C, gain=0.2, attempt_id="e1")
    _sql(db, "DELETE FROM learning_events")
    with pytest.raises(ValueError, match="learning_events"):
        ExperimentLedger(db).records()
    with pytest.raises(ValueError, match="learning_events"):
        GasGiantBrain(db)

def test_forged_learning_event_identity_is_corruption(tmp_path):
    db = tmp_path / "b.db"
    brain = GasGiantBrain(db)
    submit(brain, C, gain=0.2, attempt_id="e1")
    _sql(db, "UPDATE learning_events SET identity_json='{}'")
    with pytest.raises(ValueError, match="learning event"):
        ExperimentLedger(db).records()

def test_failed_learning_rolls_back_and_event_consumed_once(tmp_path):
    db = tmp_path / "b.db"
    brain = GasGiantBrain(db)
    original = brain._learn_committed
    calls = {"n": 0}
    def flaky(rec, replay=False):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("simulated crash after DB commit")
        return original(rec, replay=replay)
    brain._learn_committed = flaky
    with pytest.raises(RuntimeError):
        submit(brain, C, gain=0.2, attempt_id="crash1")
    # record + event committed durably; brain state rolled back
    assert len(ExperimentLedger(db).records()) == 1
    assert brain.area_attempts == {}
    assert brain._learning_cursor == 0
    # next sync consumes the durable event exactly once
    brain.score(C)
    assert brain.area_attempts[KEY] == 1.0
    brain.score(C)
    assert brain.area_attempts[KEY] == 1.0
    assert GasGiantBrain(db).area_attempts == brain.area_attempts

def test_partial_sync_failure_restores_state(tmp_path):
    db = tmp_path / "b.db"
    live = GasGiantBrain(db)
    other = GasGiantBrain(db)
    submit(other, C, gain=0.2, attempt_id="x1")
    submit(other, C, gain=0.3, attempt_id="x2")
    original = live._learn_committed
    seen = []
    def fail_second(rec, replay=False):
        seen.append(rec.attempt_id)
        if rec.attempt_id == "x2":
            raise RuntimeError("boom mid-sync")
        return original(rec, replay=replay)
    live._learn_committed = fail_second
    with pytest.raises(RuntimeError):
        live.score(C)
    assert live.area_attempts == {}  # x1 not partially learned
    assert live._learning_cursor == 0
    live._learn_committed = original
    live.score(C)
    assert live.area_attempts[KEY] == 2.0

# ---- unified brain + ledger lock
def test_unified_lock_ledger_commit_learned_live(tmp_path):
    db = tmp_path / "b.db"
    live = GasGiantBrain(db)
    # direct ledger commit (no brain) must be learned by live brain
    from replicate.gasgiant import verify_experiment
    ExperimentLedger(db).append(
        verify_experiment(draft(C, gain=0.2, attempt_id="direct1")))
    assert live.score(C) == GasGiantBrain(db).score(C)
    assert live.area_attempts[KEY] == 1.0

def test_unified_lock_blocks_brain_and_ledger(tmp_path):
    db = tmp_path / "b.db"
    brain = GasGiantBrain(db)
    submit(brain, C, gain=0.2, attempt_id="u1")
    done = []
    def score():
        brain.score(C)
        done.append(True)
    with gg._file_lock(str(db) + ".ledger.lock"):
        t = threading.Thread(target=score)
        t.start()
        time.sleep(0.3)
        assert done == []  # brain waits on the ledger lock: unified
    t.join(10)
    assert done == [True]

def test_concurrent_direct_ledger_and_brain(tmp_path):
    db = tmp_path / "b.db"
    brain = GasGiantBrain(db)
    from replicate.gasgiant import verify_experiment
    errors = []
    def direct(i):
        try:
            ExperimentLedger(db).append(verify_experiment(
                draft(C, gain=0.2 + i / 100, attempt_id=f"d{i}")))
        except Exception as e:  # noqa: BLE001
            errors.append(e)
    def via_brain(i):
        try:
            submit(brain, C, gain=0.4 + i / 100, attempt_id=f"b{i}")
        except Exception as e:  # noqa: BLE001
            errors.append(e)
    threads = [threading.Thread(target=direct, args=(i,))
               for i in range(3)] + \
              [threading.Thread(target=via_brain, args=(i,))
               for i in range(3)]
    for t in threads: t.start()
    for t in threads: t.join(60)
    assert errors == []
    replayed = GasGiantBrain(db)
    assert replayed.area_attempts[KEY] == 6.0
    assert brain.score(C) == replayed.score(C)
    assert brain.area_attempts == replayed.area_attempts
    assert brain.area_gain == replayed.area_gain

# ---- migrated identical-evidence alias valid
@pytest.mark.parametrize("version", ["gas-giant-verification/9",
                                     "gas-giant-verification/10"])
def test_migrated_identical_evidence_alias_valid(tmp_path, version):
    db = tmp_path / "b.db"
    brain = GasGiantBrain(db)
    submit(brain, C, gain=0.2, attempt_id="canon")
    _downgrade(db, version)
    migrated = GasGiantBrain(db)
    assert migrated.area_attempts[KEY] == 1.0
    # identical evidence under a new attempt: valid alias, no brick,
    # no double learning
    rec = submit(migrated, C, gain=0.2, attempt_id="alias")
    assert rec.attempt_id == "canon"
    assert len(ExperimentLedger(db).records()) == 1
    assert migrated.area_attempts[KEY] == 1.0
    assert GasGiantBrain(db).area_attempts[KEY] == 1.0
    # retry of the canonical attempt itself is idempotent too
    rec2 = submit(migrated, C, gain=0.2, attempt_id="canon")
    assert rec2.attempt_id == "canon"
    assert migrated.area_attempts[KEY] == 1.0

def test_migrated_duplicate_canonical_converts_to_alias(tmp_path):
    db = tmp_path / "b.db"
    brain = GasGiantBrain(db)
    submit(brain, C, gain=0.2, attempt_id="canon")
    submit(brain, C, gain=0.2, attempt_id="alias")
    # simulate the alias having been a canonical record under the
    # prior policy: identical evidence, older policy fingerprint
    con = sqlite3.connect(db)
    canon, = con.execute("SELECT canonical_json FROM experiment_records "
                         "WHERE attempt_id='canon'").fetchone()
    d = json.loads(canon)
    d["attempt_id"] = "alias"
    policy = gg._policy_for_version("gas-giant-verification/10")
    d["policy_version"] = "gas-giant-verification/10"
    d["policy_fingerprint"] = gg.verification_policy_fingerprint(policy)
    plan = ExperimentPlan.from_dict(d["plan"])
    d["evidence_fingerprint"] = gg._evidence_fingerprint(
        d["workload_fingerprint"], d["treatment_fingerprint"],
        d["logits"], d["timing_samples"], d["bench_rows"], plan=plan,
        policy=policy, candidate=d["candidate"], area=d["area"],
        gain_kind=d["gain_kind"], effort=d["effort"])
    con.execute("DELETE FROM attempt_aliases WHERE attempt_id='alias'")
    con.execute(
        "INSERT INTO experiment_records (attempt_id, canonical_json,"
        " workload_fingerprint, treatment_fingerprint, decision, area,"
        " gain_kind, measured_gain, ts, state, evidence_fingerprint)"
        " VALUES (?,?,?,?,?,?,?,?,?,?,?)",
        ("alias", json.dumps(d, sort_keys=True, separators=(",", ":")),
         d["workload_fingerprint"], d["treatment_fingerprint"],
         d["decision"], d["area"], d["gain_kind"], d["measured_gain"],
         d["ts"], "committed", d["evidence_fingerprint"]))
    con.execute("INSERT INTO learning_events (attempt_id,"
                " evidence_fingerprint, identity_json) VALUES (?,?,?)",
                ("alias", d["evidence_fingerprint"],
                 gg.ExperimentLedger._experiment_identity(
                     gg.VerifiedExperiment.from_dict(d))))
    con.commit(); con.close()
    recs = ExperimentLedger(db).records()
    assert [r.attempt_id for r in recs] == ["canon"]
    assert GasGiantBrain(db).area_attempts[KEY] == 1.0
    assert ExperimentLedger(db).get("alias").attempt_id == "canon"

# ---- samples_ns fresh credit
def test_samples_ns_fresh_execution_credit(tmp_path):
    db = tmp_path / "b.db"
    brain = GasGiantBrain(db)
    rows, cand = multi_candidate_rows(["m-a", "m-b"],
                                      [[200.0] * 3, [200.0] * 3])
    brain.submit(draft(C, samples={"baseline": [100.0] * 3,
                                   "candidate": cand},
                       bench_rows=rows, attempt_id="ns-old"))
    rows2, cand2 = multi_candidate_rows(["m-b", "m-c"],
                                        [[200.0] * 3, [90.0] * 3])
    for rec in rows2["candidate"]["records"]:
        rec["samples_ns"] = [int(192e9 / v)
                             for v in rec.pop("samples_ts")]
    rec = brain.submit(draft(C, samples={"baseline": [100.0] * 3,
                                         "candidate": cand2},
                             bench_rows=rows2, attempt_id="ns-new"))
    assert rec.decision == "keep"  # blended gate
    total, n = brain.area_gain[KEY]
    assert n == pytest.approx(1.5)
    assert total == pytest.approx(0.95, abs=1e-6)  # fresh -10% credited
    assert brain.area_fail[KEY] == pytest.approx(0.5)
    assert GasGiantBrain(db).area_gain == brain.area_gain

def test_samples_ns_only_evidence_keeps_and_learns(tmp_path):
    brain = GasGiantBrain(tmp_path / "b.db")
    rows = bench_rows(W, SAMPLES)
    for arm in rows.values():
        for rec in arm["records"]:
            rec["samples_ns"] = [int(192e9 / v)
                                 for v in rec.pop("samples_ts")]
    rec = brain.submit(draft(C, samples=SAMPLES, bench_rows=rows,
                             attempt_id="ns-only"))
    assert rec.decision == "keep"
    assert brain.area_gain[KEY][0] == pytest.approx(0.2, abs=1e-6)

# ---- noise-rejected learning stats
def test_noise_rejected_gain_is_failure(tmp_path):
    db = tmp_path / "b.db"
    brain = GasGiantBrain(db)
    samples = {"baseline": [50.0, 150.0] * 2,
               "candidate": [110.0] * 4}
    rec = brain.submit(draft(C, samples=samples, attempt_id="noise1"))
    assert rec.decision == "revert"
    assert "noise" in rec.reason
    assert brain.area_attempts[KEY] == 1.0
    assert brain.area_fail[KEY] == 1.0
    assert brain.fail_rate(C.area, C.gain_kind) == 1.0
    assert GasGiantBrain(db).area_fail == brain.area_fail

def test_below_threshold_gain_is_failure(tmp_path):
    brain = GasGiantBrain(tmp_path / "b.db")
    rec = submit(brain, C, gain=0.005, attempt_id="small1")
    assert rec.decision == "revert"
    assert brain.area_fail[KEY] == 1.0

# ---- historical annotations: alias / penalty provenance
def test_forged_historical_annotation_without_provenance(tmp_path):
    db = tmp_path / "b.db"
    brain = GasGiantBrain(db)
    rows = bench_rows(W, SAMPLES)
    for arm in rows.values():
        arm.pop("samples_complete", None)  # current audit, v5 keep
    rec = brain.submit(draft(C, samples=SAMPLES, bench_rows=rows,
                             attempt_id="forge1"))
    assert rec.decision == "revert" and brain.area_attempts == {}
    con = sqlite3.connect(db)
    canon, = con.execute("SELECT canonical_json FROM "
                         "experiment_records").fetchone()
    d = json.loads(canon)
    hist = gg._derive_outcome(
        candidate=d["candidate"], area=d["area"],
        gain_kind=d["gain_kind"], effort=d["effort"],
        workload=d["workload"], treatment=d["treatment"],
        logits=d["logits"], timing_samples=d["timing_samples"],
        bench_rows=d["bench_rows"],
        plan=ExperimentPlan.from_dict(d["plan"]),
        policy=gg._policy_for_version("gas-giant-verification/5"))
    assert hist["decision"] == "keep"
    d.update(historical_policy_version="gas-giant-verification/5",
             historical_decision=hist["decision"],
             historical_measured_gain=hist["measured_gain"],
             historical_diagnostic_gain=hist["diagnostic_gain"],
             historical_correctness_ok=hist["correctness_ok"],
             historical_reason=hist["reason"],
             historical_outcome_preserved=True,
             decision=hist["decision"],
             measured_gain=hist["measured_gain"],
             diagnostic_gain=hist["diagnostic_gain"],
             correctness_ok=hist["correctness_ok"],
             reason=hist["reason"])
    con.execute("UPDATE experiment_records SET canonical_json=?,"
                " decision=?, measured_gain=?",
                (json.dumps(d, sort_keys=True, separators=(",", ":")),
                 d["decision"], d["measured_gain"]))
    # even with reservations forged to match, provenance is missing
    _forged = gg.VerifiedExperiment.from_dict(d)
    _bindings = gg._correctness_measurement_bindings(_forged)
    _prompts = gg._measurement_prompt_bindings(_forged)
    for mid, mfp in gg._measurement_fingerprints(
            d["bench_rows"]).items():
        con.execute("INSERT OR IGNORE INTO measurement_ids "
                    "(measurement_id, evidence_fingerprint, attempt_id,"
                    " measurement_fingerprint, correctness_fingerprint,"
                    " prompt_fingerprint)"
                    " VALUES (?,?,?,?,?,?)",
                    (mid, d["evidence_fingerprint"],
                     "forge1", mfp, _bindings.get(mid),
                     _prompts.get(mid)))
    con.execute("UPDATE learning_events SET identity_json=?",
                (gg.ExperimentLedger._experiment_identity(
                    gg.VerifiedExperiment.from_dict(d)),))
    con.commit(); con.close()
    with pytest.raises(ValueError, match="provenance"):
        ExperimentLedger(db).records()
    with pytest.raises(ValueError, match="provenance"):
        GasGiantBrain(db)

def test_historical_alias_no_double_penalty(tmp_path):
    db = tmp_path / "b.db"
    brain = GasGiantBrain(db)
    rows = bench_rows(W, SAMPLES)
    rows["candidate"]["samples_complete"] = False
    brain.submit(draft(C, samples=SAMPLES, bench_rows=rows,
                       attempt_id="audit6"))
    _downgrade(db, "gas-giant-verification/6")
    migrated = GasGiantBrain(db)
    assert migrated.area_attempts[KEY] == 1.0
    assert migrated.area_fail[KEY] == 1.0
    # identical evidence alias of the historical audit record:
    # valid, and the penalty is not applied twice
    rec = migrated.submit(draft(C, samples=SAMPLES, bench_rows=rows,
                                attempt_id="audit6-alias"))
    assert rec.attempt_id == "audit6"
    assert migrated.area_attempts[KEY] == 1.0
    assert GasGiantBrain(db).area_attempts[KEY] == 1.0
    # provenance row exists and binds the historical version
    prov = _sql(db, "SELECT historical_policy_version FROM "
                    "migration_provenance WHERE attempt_id='audit6'")
    assert prov == [("gas-giant-verification/6",)]

def test_deleted_provenance_is_corruption(tmp_path):
    db = tmp_path / "b.db"
    brain = GasGiantBrain(db)
    submit(brain, C, gain=0.2, attempt_id="p1")
    _downgrade(db, "gas-giant-verification/9")
    GasGiantBrain(db)
    _sql(db, "DELETE FROM migration_provenance")
    with pytest.raises(ValueError, match="provenance"):
        ExperimentLedger(db).records()

# ---- execution evidence binding
def test_declared_flags_not_observed_revert(tmp_path):
    brain = GasGiantBrain(tmp_path / "b.db")
    t = treatment_for(C)
    t["candidate_flags"] = ["--fast"]
    rows = bench_rows(W, SAMPLES)  # no flags in execution evidence
    rec = brain.submit(draft(C, treatment=t, samples=SAMPLES,
                             bench_rows=rows, attempt_id="flags1"))
    assert rec.decision == "revert"
    assert "not observed" in rec.reason
    assert brain.area_attempts == {}  # audit-only, no penalty

def test_observed_flags_keep_string_or_list(tmp_path):
    brain = GasGiantBrain(tmp_path / "b.db")
    t = treatment_for(C)
    t["candidate_flags"] = "--fast -O3"
    rows = bench_rows(W, SAMPLES)
    row = rows["candidate"]
    row["treatment"] = {**row["treatment"], "flags": ["--fast", "-O3"]}
    row["treatment_fingerprint"] = treatment_fingerprint(row["treatment"])
    for rec in row["records"]:
        rec["flags"] = ["--fast", "-O3"]
    row["record"] = row["records"][0]
    rec = brain.submit(draft(C, treatment=t, samples=SAMPLES,
                             bench_rows=rows, attempt_id="flags2"))
    assert rec.decision == "keep"

def test_prompt_identity_mismatch_reverts(tmp_path):
    brain = GasGiantBrain(tmp_path / "b.db")
    w = dict(W, prompt_sha256="e" * 64)
    rows = bench_rows(w, SAMPLES)
    for arm in rows.values():
        for rec in arm["records"]:
            rec["prompt_sha256"] = "f" * 64
    rec = brain.submit(draft(C, workload=w, samples=SAMPLES,
                             bench_rows=rows, attempt_id="prompt1"))
    assert rec.decision == "revert"
    assert "prompt" in rec.reason
    assert brain.area_attempts == {}

def test_prompt_identity_bound_everywhere_keeps(tmp_path):
    brain = GasGiantBrain(tmp_path / "b.db")
    w = dict(W, prompt_sha256="e" * 64)
    rec = brain.submit(draft(C, workload=w, samples=SAMPLES,
                             attempt_id="prompt2"))
    assert rec.decision == "keep"
    assert rec.logits["prompt_sha256"] == "e" * 64
    assert rec.logits["model_sha256"] == W["model_sha256"]
    assert rec.logits["candidate_build_commit"] == "cand0002"

def test_prompt_identity_unbound_original_reverts(tmp_path):
    brain = GasGiantBrain(tmp_path / "b.db")
    rows = bench_rows(W, SAMPLES)
    for arm in rows.values():
        for rec in arm["records"]:
            rec["prompt_sha256"] = "f" * 64
    rec = brain.submit(draft(C, samples=SAMPLES, bench_rows=rows,
                             attempt_id="prompt3"))
    assert rec.decision == "revert"
    assert "prompt" in rec.reason

def test_parser_prompt_identity_groups_separately():
    base = {"model_filename": "t.gguf", "model_sha256": "a" * 64,
            "n_prompt": 128, "n_gen": 64, "avg_ts": 100.0,
            "samples_ts": [100.0] * 3, "reps": 3}
    rows = parse_llama_bench(json.dumps([
        {**base, "prompt_sha256": "e" * 64, "measurement_id": "m1"},
        {**base, "prompt_sha256": "f" * 64, "measurement_id": "m2"},
        {**base, "prompt": "hello", "measurement_id": "m3"}]))
    assert len(rows) == 3
    fps = {r["workload_fingerprint"] for r in rows}
    assert len(fps) == 3

def test_correctness_identity_tamper_rejected(tmp_path):
    db = tmp_path / "b.db"
    brain = GasGiantBrain(db)
    submit(brain, C, gain=0.2, attempt_id="bind1")
    con = sqlite3.connect(db)
    canon, = con.execute("SELECT canonical_json FROM "
                         "experiment_records").fetchone()
    d = json.loads(canon)
    d["logits"]["candidate_build_commit"] = "other999"
    con.execute("UPDATE experiment_records SET canonical_json=?",
                (json.dumps(d, sort_keys=True, separators=(",", ":")),))
    con.commit(); con.close()
    with pytest.raises(ValueError):
        ExperimentLedger(db).records()

# ---- migration: round-5 success, round-6 audit
def test_round5_authentic_success_migrates(tmp_path):
    db = tmp_path / "b.db"
    brain = GasGiantBrain(db)
    submit(brain, C, gain=0.2, attempt_id="old5")
    def strip(d):
        # genuine round-5 evidence: no plan, no measurement IDs, no
        # originals, no build identity, no controlled fields
        d["treatment"] = {"candidate": C.id, "area": C.area}
        for arm in d["bench_rows"].values():
            for k in ("samples_complete", "measurement_id",
                      "measurement_ids", "declared_rows",
                      "measurement_count", "records", "record",
                      "treatment", "treatment_fingerprint",
                      "build_commit"):
                arm.pop(k, None)
            for k in ("n_depth", "use_mmap", "flash_attn"):
                arm["workload"].pop(k, None)
            arm["workload_fingerprint"] = workload_fingerprint(
                arm["workload"])
        for k in ("n_depth", "use_mmap", "flash_attn"):
            d["workload"].pop(k, None)
        d["workload_fingerprint"] = workload_fingerprint(d["workload"])
        d["treatment_fingerprint"] = treatment_fingerprint(
            d["treatment"])
        d["reason"] = "verified gain (round-5 wording)"
    d = _downgrade(db, "gas-giant-verification/5", strip)
    _sql(db, "UPDATE experiment_records SET workload_fingerprint=?,"
             " treatment_fingerprint=?",
         (d["workload_fingerprint"], d["treatment_fingerprint"]))
    # reservations / round-11 tables from the modern submit do not
    # belong to a genuine round-5 DB
    _sql(db, "DELETE FROM measurement_ids")
    _sql(db, "DROP TABLE learning_events")
    _sql(db, "DROP TABLE migration_provenance")
    _sql(db, "DROP TABLE IF EXISTS supplement_identities")
    _sql(db, "PRAGMA user_version = 0")  # genuine era DB: no durable version
    replayed = GasGiantBrain(db)
    rec = ExperimentLedger(db).get("old5")
    assert rec.decision == "keep"
    assert rec.historical_policy_version == "gas-giant-verification/5"
    assert rec.measured_gain == pytest.approx(0.2)
    assert replayed.area_attempts[KEY] == 1.0
    assert replayed.area_gain[KEY][0] == pytest.approx(0.2)
    assert GasGiantBrain(db).area_gain == replayed.area_gain

def test_round6_authentic_audit_migrates_with_penalty(tmp_path):
    db = tmp_path / "b.db"
    brain = GasGiantBrain(db)
    rows = bench_rows(W, SAMPLES)
    rows["candidate"]["samples_complete"] = False
    brain.submit(draft(C, samples=SAMPLES, bench_rows=rows,
                       attempt_id="audit6"))
    def strip(d):
        for k in ("n_depth", "use_mmap", "flash_attn"):
            d["workload"].pop(k, None)
            for arm in d["bench_rows"].values():
                arm["workload"].pop(k, None)
                arm["workload_fingerprint"] = workload_fingerprint(
                    arm["workload"])
        d["workload_fingerprint"] = workload_fingerprint(d["workload"])
        d["reason"] = "incomplete evidence (round-6 wording)"
    d = _downgrade(db, "gas-giant-verification/6", strip)
    _sql(db, "UPDATE experiment_records SET workload_fingerprint=?,"
             " treatment_fingerprint=?",
         (d["workload_fingerprint"], d["treatment_fingerprint"]))
    _sql(db, "DROP TABLE learning_events")
    _sql(db, "DROP TABLE migration_provenance")
    _sql(db, "DROP TABLE IF EXISTS supplement_identities")
    _sql(db, "PRAGMA user_version = 0")  # genuine era DB: no durable version
    replayed = GasGiantBrain(db)
    rec = ExperimentLedger(db).get("audit6")
    assert rec.decision == "revert"
    assert rec.historical_policy_version == "gas-giant-verification/6"
    assert replayed.area_attempts[KEY] == 1.0
    assert replayed.area_fail[KEY] == 1.0
    assert replayed.area_gain == {}
    assert GasGiantBrain(db).area_attempts == replayed.area_attempts

@pytest.mark.parametrize("version", ["gas-giant-verification/5",
                                     "gas-giant-verification/6",
                                     "gas-giant-verification/10"])
def test_migration_versions_still_learn(tmp_path, version):
    db = tmp_path / "b.db"
    brain = GasGiantBrain(db)
    submit(brain, C, samples=LOSS, attempt_id="loss-old")
    _downgrade(db, version)
    replayed = GasGiantBrain(db)
    assert replayed.area_attempts[KEY] == 1.0
    assert replayed.area_fail[KEY] == 1.0
    assert replayed.area_gain[KEY][0] == pytest.approx(-0.1)
