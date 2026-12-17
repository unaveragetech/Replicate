"""Round-13 adversarial tests: expert round-12 REVISE (582/582
bundled, prior 249/323, new 6/15, round-11 harness 15/17).
Migration-path-independent historical learning; round-6 audit
reservations; genuine migrated retry with complete identity;
conflicting correctness artifacts per measurement ID; token
lists contradicting n_prompt/n_vocab; hardlinked DB lock
identity; schema version changed after open; provenance outcome
tamper; exact credited identities persisted."""
import hashlib, json, os, sqlite3, threading, time
import pytest
import replicate.gasgiant as gg
from replicate.gasgiant import (CATALOGUE, ExperimentLedger,
    ExperimentPlan, GasGiantBrain, parse_llama_bench,
    workload_fingerprint)
from gasgiant_helpers import W, bench_rows, draft, submit
from test_gasgiant_round9 import _downgrade, multi_candidate_rows
from test_gasgiant_round12 import _era_db, _sql

C = CATALOGUE[0]
KEY = (C.area, C.gain_kind)
SAMPLES = {"baseline": [100.0] * 3, "candidate": [120.0] * 3}
LOSS = {"baseline": [100.0] * 3, "candidate": [90.0] * 3}

# ---- migration-path-dependent learning
def test_migration_path_independent_historical_learning(tmp_path):
    # Direct: v10 era keep -> current. Evidence fails current
    # only on new-era declarations, historical keep preserved.
    db = tmp_path / "direct.db"
    brain = GasGiantBrain(db)
    submit(brain, C, gain=0.2, attempt_id="path1")
    _era_db(db, "gas-giant-verification/10")
    direct = GasGiantBrain(db)
    direct_rec = ExperimentLedger(db).get("path1")
    assert direct_rec.decision == "keep"
    assert direct_rec.historical_outcome_preserved is True
    assert direct.area_attempts[KEY] == 1.0
    assert direct.area_gain[KEY][0] == pytest.approx(0.2)

    # Stepwise: same evidence reached v11 first (v11 could still
    # derive the keep, so preserved=False), carrying historical
    # v10 fields. Migrating onward must land identically --
    # learning may not depend on the migration path.
    db2 = tmp_path / "step.db"
    brain2 = GasGiantBrain(db2)
    submit(brain2, C, gain=0.2, attempt_id="path1")
    _era_db(db2, "gas-giant-verification/10")
    # simulate the intermediate v11 state: policy v11, historical
    # v10 outcome recorded, preserved flag False, outcome keep
    con = sqlite3.connect(db2)
    canon, = con.execute("SELECT canonical_json FROM "
                         "experiment_records").fetchone()
    d = json.loads(canon)
    hist_reason = d["reason"]
    d.update(policy_version="gas-giant-verification/11",
             policy_fingerprint=gg.verification_policy_fingerprint(
                 gg._policy_for_version(
                     "gas-giant-verification/11")),
             historical_policy_version="gas-giant-verification/10",
             historical_decision="keep",
             historical_measured_gain=0.2,
             historical_diagnostic_gain=None,
             historical_correctness_ok=True,
             historical_reason=hist_reason,
             historical_outcome_preserved=False)
    plan = ExperimentPlan.from_dict(d["plan"]) if d.get("plan") else None
    d["evidence_fingerprint"] = gg._evidence_fingerprint(
        d["workload_fingerprint"], d["treatment_fingerprint"],
        d["logits"], d["timing_samples"], d["bench_rows"], plan=plan,
        policy=gg._policy_for_version("gas-giant-verification/11"),
        candidate=d["candidate"], area=d["area"],
        gain_kind=d["gain_kind"], effort=d["effort"])
    con.execute("UPDATE experiment_records SET canonical_json=?,"
                " evidence_fingerprint=?",
                (json.dumps(d, sort_keys=True, separators=(",", ":")),
                 d["evidence_fingerprint"]))
    con.execute("UPDATE measurement_ids SET evidence_fingerprint=?",
                (d["evidence_fingerprint"],))
    con.commit(); con.close()
    stepwise = GasGiantBrain(db2)
    step_rec = ExperimentLedger(db2).get("path1")
    assert step_rec.decision == direct_rec.decision == "keep"
    assert step_rec.historical_outcome_preserved is True
    assert stepwise.area_attempts == direct.area_attempts
    assert stepwise.area_gain == direct.area_gain
    assert stepwise.score(C) == direct.score(C)

def test_historical_learning_flag_not_source_of_truth(tmp_path):
    # Eligible historical outcome with preserved=False but outcome
    # identical to historical: historical learning still applies.
    db = tmp_path / "b.db"
    brain = GasGiantBrain(db)
    rows = bench_rows(W, SAMPLES)
    rows["candidate"]["samples_complete"] = False
    brain.submit(draft(C, samples=SAMPLES, bench_rows=rows,
                       attempt_id="audit6"))
    _era_db(db, "gas-giant-verification/6")
    replayed = GasGiantBrain(db)
    rec = ExperimentLedger(db).get("audit6")
    assert gg._historical_learning(rec) is True
    unflagged = gg.replace(rec, historical_outcome_preserved=False)
    assert gg._historical_learning(unflagged) is True
    assert replayed.area_attempts[KEY] == 1.0

# ---- round-6 audit reservation
def test_round6_audit_reservation_genuine_era(tmp_path):
    db = tmp_path / "b.db"
    brain = GasGiantBrain(db)
    rows = bench_rows(W, SAMPLES)
    rows["candidate"]["samples_complete"] = False
    brain.submit(draft(C, samples=SAMPLES, bench_rows=rows,
                       attempt_id="audit6"))
    d = _era_db(db, "gas-giant-verification/6")
    # genuine era DB: audit executions were reserved then
    era_rec = gg.VerifiedExperiment.from_dict(d)
    bindings = gg._correctness_measurement_bindings(era_rec)
    for mid, mfp in gg._measurement_fingerprints(
            d["bench_rows"]).items():
        _sql(db, "INSERT OR REPLACE INTO measurement_ids "
                 "(measurement_id, evidence_fingerprint, attempt_id,"
                 " measurement_fingerprint, correctness_fingerprint)"
                 " VALUES (?,?,?,?,?)",
             (mid, d["evidence_fingerprint"], "audit6", mfp,
              bindings.get(mid)))
    replayed = GasGiantBrain(db)
    assert replayed.area_attempts[KEY] == 1.0
    assert replayed.area_fail[KEY] == 1.0
    attr, = _sql(db, "SELECT attribution_json FROM learning_events "
                     "WHERE attempt_id='audit6'")[0]
    attr = json.loads(attr)
    assert [x[0] for x in attr["credited_execution_identities"]] == \
        rows["candidate"]["measurement_ids"]
    assert attr["consumed_execution_identities"] == []
    reserved = _sql(db, "SELECT measurement_id, attempt_id FROM "
                        "measurement_ids ORDER BY measurement_id")
    assert len(reserved) == 2
    assert all(aid == "audit6" for _mid, aid in reserved)
    # corrected resubmission of the same executions still learns
    fixed = submit(replayed, C, gain=0.2, attempt_id="audit-fixed")
    assert fixed.decision == "keep"
    assert replayed.area_attempts[KEY] == 2.0
    # but the reserved IDs cannot be reused for different
    # measurement records
    conflict_samples = {"baseline": [100.0] * 3,
                        "candidate": [130.0] * 3}
    conflict_rows = bench_rows(W, conflict_samples)
    for arm in ("baseline", "candidate"):
        mid = rows[arm]["measurement_ids"][0]
        conflict_rows[arm]["measurement_id"] = mid
        conflict_rows[arm]["measurement_ids"] = [mid]
        conflict_rows[arm]["records"][0]["measurement_id"] = mid
        conflict_rows[arm]["record"] = conflict_rows[arm]["records"][0]
    with pytest.raises(ValueError, match="measurement_id"):
        replayed.submit(draft(C, samples=conflict_samples,
                              bench_rows=conflict_rows,
                              attempt_id="conflict1"))

# ---- genuine migrated retry, complete identity
def test_genuine_migrated_retry_complete_identity(tmp_path):
    db = tmp_path / "b.db"
    brain = GasGiantBrain(db)
    submit(brain, C, gain=0.2, attempt_id="canon")
    _era_db(db, "gas-giant-verification/6")
    migrated = GasGiantBrain(db)
    assert migrated.area_attempts[KEY] == 1.0
    # modern retry carrying complete identity declarations the
    # era record could not: prompt token list + hash everywhere,
    # correctness measurement identity, plan, artifact hashes
    toks = [0, 1] * 64  # len == n_prompt, ids < n_vocab
    th = hashlib.sha256(json.dumps(
        toks, separators=(",", ":")).encode()).hexdigest()
    w = {**W, "prompt_tokens": toks, "prompt_token_hash": th}
    canon = ExperimentLedger(db).get("canon")
    rows = bench_rows(w, SAMPLES)
    for arm in ("baseline", "candidate"):
        mid = gg._measurement_ids_of(canon.bench_rows[arm])[0]
        rows[arm]["measurement_id"] = mid
        rows[arm]["measurement_ids"] = [mid]
        rows[arm]["records"][0]["measurement_id"] = mid
    for arm in rows.values():
        arm["workload"]["prompt_tokens"] = toks
        arm["workload_fingerprint"] = workload_fingerprint(
            arm["workload"])
        for rec in arm["records"]:
            rec["prompt_tokens"] = toks
            rec["prompt_token_hash"] = th
        arm["record"] = arm["records"][0]
    rec = migrated.submit(draft(
        C, samples=SAMPLES, workload=w, bench_rows=rows,
        plan=ExperimentPlan(
            workload=w,
            baseline_treatment={"build_commit": "base0001"},
            candidate_treatment={"build_commit": "cand0002"}),
        attempt_id="retry-complete"))
    assert rec.attempt_id == "canon"
    assert migrated.area_attempts[KEY] == 1.0
    assert len(ExperimentLedger(db).records()) == 1
    assert GasGiantBrain(db).area_attempts[KEY] == 1.0

def test_migrated_retry_contradictory_identity_not_alias(tmp_path):
    db = tmp_path / "b.db"
    brain = GasGiantBrain(db)
    submit(brain, C, gain=0.2, attempt_id="canon")
    _era_db(db, "gas-giant-verification/10")
    migrated = GasGiantBrain(db)
    # same evidence but different measurement executions declared:
    # explicit identity contradiction, not a retry
    rows = bench_rows(W, SAMPLES, tag="different-executions")
    rec = migrated.submit(draft(C, samples=SAMPLES, bench_rows=rows,
                                attempt_id="other-exec"))
    assert rec.attempt_id == "other-exec"
    assert migrated.area_attempts[KEY] == 2.0

# ---- conflicting correctness artifacts / measurement IDs
def test_correctness_identity_carries_measurement_ids(tmp_path):
    brain = GasGiantBrain(tmp_path / "b.db")
    rec = submit(brain, C, gain=0.2, attempt_id="ci1")
    ci = rec.logits["correctness_identity"]
    assert ci["baseline_measurement_ids"] == \
        tuple(sorted(gg._measurement_ids_of(rec.bench_rows["baseline"])))
    assert ci["candidate_measurement_ids"] == \
        tuple(sorted(gg._measurement_ids_of(rec.bench_rows["candidate"])))

def test_correctness_identity_measurement_id_tamper_reverts(tmp_path):
    brain = GasGiantBrain(tmp_path / "b.db")
    rec = submit(brain, C, gain=0.2, attempt_id="ci2")
    d = rec.to_dict()
    logits = json.loads(json.dumps(d["logits"]))
    logits["correctness_identity"]["candidate_measurement_ids"] = \
        ["someone-elses-execution"]
    derived = gg._derive_outcome(
        candidate=d["candidate"], area=d["area"],
        gain_kind=d["gain_kind"], effort=d["effort"],
        workload=d["workload"], treatment=d["treatment"],
        logits=logits, timing_samples=d["timing_samples"],
        bench_rows=d["bench_rows"],
        plan=ExperimentPlan.from_dict(d["plan"]))
    assert derived["decision"] == "revert"
    assert "correctness artifact identity" in derived["reason"]

def test_conflicting_correctness_artifact_same_measurement_id(tmp_path):
    brain = GasGiantBrain(tmp_path / "b.db")
    rows = bench_rows(W, SAMPLES)
    rec = brain.submit(draft(C, samples=SAMPLES, bench_rows=rows,
                             attempt_id="ok1"))
    assert rec.decision == "keep"
    # same candidate execution, different correctness artifact
    # (flipped logits): the measurement ID cannot name both
    with pytest.raises(ValueError, match="correctness artifact"):
        brain.submit(draft(C, samples=SAMPLES, bench_rows=rows,
                           correct=False, attempt_id="wrong1"))
    assert brain.area_attempts[KEY] == 1.0
    assert brain.area_correctness_fail == {}
    # reservation persisted with correctness fingerprint
    db = brain._sqlite_path
    fps = _sql(db, "SELECT correctness_fingerprint FROM "
                   "measurement_ids")
    assert fps and all(len(fp) == 64 for fp, in fps)

def test_baseline_reuse_different_candidate_correctness_ok(tmp_path):
    brain = GasGiantBrain(tmp_path / "b.db")
    rows = bench_rows(W, SAMPLES)
    brain.submit(draft(C, samples=SAMPLES, bench_rows=rows,
                       attempt_id="b1"))
    # baseline execution reused, candidate execution new: legit
    rows2 = bench_rows(W, SAMPLES, tag="second-candidate")
    rows2["baseline"] = rows["baseline"]
    rec = brain.submit(draft(C, samples=SAMPLES, bench_rows=rows2,
                             attempt_id="b2"))
    assert rec.decision == "keep"
    assert brain.area_attempts[KEY] == 2.0

# ---- token lists contradict n_prompt / n_vocab
def test_parser_token_list_contradictions_drop():
    base = {"model_filename": "t.gguf", "model_sha256": "a" * 64,
            "n_prompt": 4, "n_gen": 3, "n_vocab": 16,
            "avg_ts": 100.0, "samples_ts": [100.0] * 3, "reps": 3}
    good = {**base, "prompt_tokens": [1, 2, 3, 4],
            "measurement_id": "good"}
    bad_len = {**base, "prompt_tokens": [1, 2],
               "measurement_id": "bad-len"}
    bad_vocab = {**base, "prompt_tokens": [1, 2, 3, 16],
                 "measurement_id": "bad-vocab"}
    bad_gen = {**base, "generated_tokens": [1, 2],
               "measurement_id": "bad-gen"}
    rows = parse_llama_bench(json.dumps(
        [good, bad_len, bad_vocab, bad_gen]))
    assert len(rows) == 1
    assert rows[0]["measurement_ids"] == ["good"]
    with pytest.raises(ValueError):
        parse_llama_bench(json.dumps([bad_len]), strict=True)
    with pytest.raises(ValueError):
        parse_llama_bench(json.dumps([bad_vocab]), strict=True)

@pytest.mark.parametrize("toks", [[0, 1], [0, 1] * 63 + [0, 2]])
def test_workload_token_list_contradiction_reverts(tmp_path, toks):
    # len != n_prompt=128, or token id >= n_vocab=2
    brain = GasGiantBrain(tmp_path / "b.db")
    th = hashlib.sha256(json.dumps(
        toks, separators=(",", ":")).encode()).hexdigest()
    w = {**W, "prompt_tokens": toks, "prompt_token_hash": th}
    rec = brain.submit(draft(
        C, samples=SAMPLES, workload=w,
        plan=ExperimentPlan(workload=w), attempt_id="tok1"))
    assert rec.decision == "revert"
    assert "prompt_tokens" in rec.reason
    assert brain.area_attempts == {}

def test_bench_original_token_list_contradiction_reverts(tmp_path):
    brain = GasGiantBrain(tmp_path / "b.db")
    rows = bench_rows(W, SAMPLES)
    for arm in rows.values():
        for rec in arm["records"]:
            rec["prompt_tokens"] = [0, 1]  # n_prompt is 128
    rec = brain.submit(draft(C, samples=SAMPLES, bench_rows=rows,
                             attempt_id="tok2"))
    assert rec.decision == "revert"
    assert brain.area_attempts == {}

# ---- hardlinked DB lock identity
def test_hardlinked_db_shares_lock_and_ledger(tmp_path):
    real = tmp_path / "real.db"
    brain = GasGiantBrain(real)
    submit(brain, C, gain=0.2, attempt_id="hard1")
    link = tmp_path / "hard.db"
    os.link(real, link)
    assert gg._unified_lock_path(str(link) + ".ledger.lock") == \
        gg._unified_lock_path(str(real) + ".brain.lock")
    linked = GasGiantBrain(link)
    assert linked.area_attempts == brain.area_attempts
    submit(linked, C, gain=0.3, attempt_id="hard2")
    assert brain.score(C) == GasGiantBrain(real).score(C)
    assert brain.area_attempts[KEY] == 2.0

def test_hardlink_lock_blocks_other_name(tmp_path):
    real = tmp_path / "real.db"
    brain = GasGiantBrain(real)
    submit(brain, C, gain=0.2, attempt_id="hard3")
    other_dir = tmp_path / "elsewhere"
    other_dir.mkdir()
    link = other_dir / "hard.db"
    os.link(real, link)
    linked = GasGiantBrain(link)
    done = []
    def score():
        linked.score(C)
        done.append(True)
    with gg._file_lock(str(real) + ".ledger.lock"):
        t = threading.Thread(target=score)
        t.start()
        time.sleep(0.3)
        assert done == []
    t.join(10)
    assert done == [True]

# ---- schema version changed after open
@pytest.mark.parametrize("version", [0, 12, 99])
def test_schema_version_changed_after_open(tmp_path, version):
    db = tmp_path / "b.db"
    brain = GasGiantBrain(db)
    submit(brain, C, gain=0.2, attempt_id="sv1")
    ledger = ExperimentLedger(db)
    _sql(db, f"PRAGMA user_version = {version}")
    with pytest.raises(ValueError, match="schema version"):
        ledger.records()
    with pytest.raises(ValueError, match="schema version"):
        brain.score(C)
    # not laundered back by the failed reads
    assert _sql(db, "PRAGMA user_version") == [(version,)]

def test_schema_version_changed_after_open_append(tmp_path):
    db = tmp_path / "b.db"
    brain = GasGiantBrain(db)
    submit(brain, C, gain=0.2, attempt_id="sv2")
    ledger = ExperimentLedger(db)
    _sql(db, "PRAGMA user_version = 12")
    verified = gg.verify_experiment(draft(C, gain=0.3,
                                          attempt_id="sv3"))
    with pytest.raises(ValueError, match="schema version"):
        ledger.append(verified)
    assert _sql(db, "PRAGMA user_version") == [(12,)]

# ---- provenance outcome fields tamper
def _migrated_db(tmp_path):
    db = tmp_path / "b.db"
    brain = GasGiantBrain(db)
    submit(brain, C, samples=LOSS, attempt_id="p1")
    _downgrade(db, "gas-giant-verification/10")
    GasGiantBrain(db)
    return db

@pytest.mark.parametrize("field,val", [
    ("decision", "keep"),
    ("measured_gain", 5.0),
    ("diagnostic_gain", 0.5),
    ("correctness_ok", False),
    ("reason", "tampered reason"),
    ("policy_version", "gas-giant-verification/9"),
    ("policy_fingerprint", "0" * 64),
    ("min_gain", 0.5),
    ("historical_reason", "forged"),
    ("historical_decision", "keep"),
])
def test_provenance_outcome_tamper_is_corruption(tmp_path, field, val):
    db = _migrated_db(tmp_path)
    pre, = _sql(db, "SELECT pre_identity_json FROM "
                    "migration_provenance")[0]
    d = json.loads(pre)
    d[field] = val
    _sql(db, "UPDATE migration_provenance SET pre_identity_json=?",
         (json.dumps(d, sort_keys=True, separators=(",", ":")),))
    with pytest.raises(ValueError, match="provenance"):
        ExperimentLedger(db).records()

# ---- exact credited identities persisted
def test_credited_identities_persisted_exactly(tmp_path):
    db = tmp_path / "b.db"
    brain = GasGiantBrain(db)
    rows, cand = multi_candidate_rows(["m-a", "m-b"], [[120.0] * 3] * 2)
    samples = {"baseline": [100.0] * 3, "candidate": cand}
    brain.submit(draft(C, samples=samples, bench_rows=rows,
                       attempt_id="c1"))
    rows2, cand2 = multi_candidate_rows(["m-b", "m-c"],
                                        [[120.0] * 3] * 2)
    brain.submit(draft(C, samples=samples, bench_rows=rows2,
                       attempt_id="c2", note="overlap"))
    attrs = {a: json.loads(j) for a, j in _sql(
        db, "SELECT attempt_id, attribution_json FROM "
            "learning_events ORDER BY seq")}
    first = attrs["c1"]
    assert [x[0] for x in first["credited_execution_identities"]] == \
        ["m-a", "m-b"]
    assert all(len(x[1]) == 64
               for x in first["credited_execution_identities"])
    second = attrs["c2"]
    assert [x[0] for x in second["candidate_execution_identities"]] == \
        ["m-b", "m-c"]
    assert [x[0] for x in second["new_execution_identities"]] == ["m-c"]
    assert [x[0] for x in
            second["previously_credited_execution_identities"]] == ["m-b"]
    assert [x[0] for x in second["credited_execution_identities"]] == \
        ["m-c"]
    # tampering with the exact credited set is corruption
    bad = json.loads(json.dumps(second))
    bad["credited_execution_identities"] = \
        bad["candidate_execution_identities"]
    _sql(db, "UPDATE learning_events SET attribution_json=? "
             "WHERE attempt_id='c2'",
         (json.dumps(bad, sort_keys=True, separators=(",", ":")),))
    with pytest.raises(ValueError, match="attribution"):
        ExperimentLedger(db).records()

def test_credited_identities_audit_empty(tmp_path):
    db = tmp_path / "b.db"
    brain = GasGiantBrain(db)
    rows = bench_rows(W, SAMPLES)
    rows["candidate"]["samples_complete"] = False
    brain.submit(draft(C, samples=SAMPLES, bench_rows=rows,
                       attempt_id="audit-credit"))
    attr, = _sql(db, "SELECT attribution_json FROM learning_events")[0]
    attr = json.loads(attr)
    assert attr["credited_execution_identities"] == []
    assert attr["consumed_execution_identities"] == []
    assert attr["candidate_execution_identities"]
