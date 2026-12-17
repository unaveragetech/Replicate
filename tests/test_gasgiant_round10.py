"""Round-10 adversarial tests: expert round-9 REVISE (472/472
bundled, prior 208/276, new 6/17, round-8 harness 15/19).
Historical outcome fields are evidence-bound and cannot override
evidence; failed/missing historical assertions earn no reward;
historical metadata alias corruption is not laundered by migration;
fractional credit uses fresh-execution performance only (old fast
cannot reward new slow); concurrent commits keep live/replay
agreement under locking; migration for rounds 5/6/7/8/9 complete.
Note: round-9 benchmarks said 474 tests; actual was 472
(446 prior + 26 new) -- arithmetic error, corrected round 10."""
import json, math, multiprocessing, sqlite3, threading
import pytest
import replicate.gasgiant as gg
from replicate.gasgiant import (CATALOGUE, ExperimentLedger,
    ExperimentPlan, GasGiantBrain, verify_experiment)
from gasgiant_helpers import (BASE_COMMIT, CAND_COMMIT, W, bench_row,
                              bench_rows, draft, submit)
from test_gasgiant_round9 import _downgrade, multi_candidate_rows

C = CATALOGUE[0]
KEY = (C.area, C.gain_kind)
SAMPLES = {"baseline": [100.0] * 3, "candidate": [120.0] * 3}
LOSS = {"baseline": [100.0] * 3, "candidate": [90.0] * 3}

def _tamper(db, fn):
    con = sqlite3.connect(db)
    rows = con.execute("SELECT attempt_id, canonical_json FROM "
                       "experiment_records ORDER BY rowid").fetchall()
    for pk, canon in rows:
        d = json.loads(canon)
        fn(d)
        con.execute("UPDATE experiment_records SET canonical_json=?,"
                    " decision=?, measured_gain=? WHERE attempt_id=?",
                    (json.dumps(d, sort_keys=True,
                                separators=(",", ":")),
                     d["decision"], d["measured_gain"], pk))
    con.commit(); con.close()

def _forge_historical(d, **over):
    d.update(historical_policy_version="gas-giant-verification/5",
             historical_decision="keep",
             historical_measured_gain=5.0,
             historical_diagnostic_gain=None,
             historical_correctness_ok=True,
             historical_reason="forged historical keep",
             historical_outcome_preserved=True,
             decision="keep", measured_gain=5.0,
             diagnostic_gain=None, correctness_ok=True,
             reason="forged historical keep")
    d.update(over)

# ---- historical fields cannot override evidence
def test_forged_historical_keep_on_slow_evidence_rejected(tmp_path):
    db = tmp_path / "b.db"
    brain = GasGiantBrain(db)
    submit(brain, C, samples=LOSS, attempt_id="slow1")
    _tamper(db, _forge_historical)
    with pytest.raises(ValueError):
        ExperimentLedger(db).records()
    with pytest.raises(ValueError):
        GasGiantBrain(db)

def test_forged_historical_gain_on_fast_evidence_rejected(tmp_path):
    db = tmp_path / "b.db"
    brain = GasGiantBrain(db)
    submit(brain, C, gain=0.2, attempt_id="fast1")
    # evidence really gains 20%; historical assertion says 500%
    _tamper(db, _forge_historical)
    with pytest.raises(ValueError, match="historical"):
        GasGiantBrain(db)

def test_forged_historical_correctness_rejected(tmp_path):
    db = tmp_path / "b.db"
    brain = GasGiantBrain(db)
    brain.submit(draft(C, samples=SAMPLES, correct=False,
                       attempt_id="wrong1"))
    _tamper(db, _forge_historical)
    with pytest.raises(ValueError):
        GasGiantBrain(db)

@pytest.mark.parametrize("over", [
    {"historical_decision": "keep", "historical_measured_gain": None,
     "decision": "keep", "measured_gain": None},
    {"historical_correctness_ok": False, "correctness_ok": False},
    {"historical_reason": "because I said so",
     "reason": "because I said so"},
    {"historical_policy_version": "gas-giant-verification/10"},
    {"historical_policy_version": "gas-giant-verification/99"},
])
def test_historical_assertion_variants_rejected(tmp_path, over):
    db = tmp_path / "b.db"
    brain = GasGiantBrain(db)
    submit(brain, C, gain=0.2, attempt_id="h1")
    _tamper(db, lambda d: _forge_historical(d, **over))
    with pytest.raises(ValueError):
        GasGiantBrain(db)

def test_historical_keep_v6_cannot_override_current_strict(tmp_path):
    # A genuine round-6 keep whose evidence fails current strict
    # rules downgrades; preserving it by assertion is ineligible.
    db = tmp_path / "b.db"
    brain = GasGiantBrain(db)
    submit(brain, C, gain=0.2, attempt_id="old6keep")
    def strip(d):
        for arm in d["bench_rows"].values():
            arm.pop("samples_complete", None)
    _downgrade(db, "gas-giant-verification/6", strip)
    replayed = GasGiantBrain(db)
    rec = ExperimentLedger(db).get("old6keep")
    assert rec.decision == "revert" and rec.measured_gain is None
    assert rec.historical_decision == "keep"
    assert not rec.historical_outcome_preserved
    assert replayed.area_gain == {}
    # second replay does not resurrect the historical keep
    assert ExperimentLedger(db).get("old6keep").decision == "revert"
    assert GasGiantBrain(db).area_gain == {}

# ---- historical assertions: no reward failed/missing
@pytest.mark.parametrize("version", ["gas-giant-verification/5",
                                     "gas-giant-verification/6",
                                     "gas-giant-verification/7",
                                     "gas-giant-verification/8",
                                     "gas-giant-verification/9"])
def test_migration_correctness_failure_no_reward(tmp_path, version):
    db = tmp_path / "b.db"
    brain = GasGiantBrain(db)
    brain.submit(draft(C, samples=SAMPLES, correct=False,
                       attempt_id="bad-old"))
    _downgrade(db, version)
    replayed = GasGiantBrain(db)
    rec = ExperimentLedger(db).get("bad-old")
    assert rec.decision == "revert" and rec.measured_gain is None
    assert replayed.area_gain == {}
    assert replayed.area_correctness_fail[KEY] == 1.0
    assert GasGiantBrain(db).area_gain == {}

@pytest.mark.parametrize("version", ["gas-giant-verification/5",
                                     "gas-giant-verification/7",
                                     "gas-giant-verification/8",
                                     "gas-giant-verification/9"])
def test_migration_valid_loss_learning_preserved(tmp_path, version):
    db = tmp_path / "b.db"
    brain = GasGiantBrain(db)
    submit(brain, C, samples=LOSS, attempt_id="loss-old")
    _downgrade(db, version)
    replayed = GasGiantBrain(db)
    rec = ExperimentLedger(db).get("loss-old")
    assert rec.decision == "revert"
    assert rec.measured_gain == pytest.approx(-0.1)
    assert replayed.area_attempts[KEY] == 1.0
    assert replayed.area_fail[KEY] == 1.0
    total, n = replayed.area_gain[KEY]
    assert total == pytest.approx(-0.1) and n == 1.0
    assert GasGiantBrain(db).area_gain == replayed.area_gain

@pytest.mark.parametrize("version,penalty", [
    ("gas-giant-verification/5", 1.0),
    ("gas-giant-verification/6", 1.0),
    ("gas-giant-verification/7", 1.0),
    ("gas-giant-verification/8", 0.0),
    ("gas-giant-verification/9", 0.0)])
def test_migration_audit_penalty_by_era(tmp_path, version, penalty):
    db = tmp_path / "b.db"
    brain = GasGiantBrain(db)
    rows = bench_rows(W, SAMPLES)
    rows["candidate"]["samples_complete"] = False
    brain.submit(draft(C, samples=SAMPLES, bench_rows=rows,
                       attempt_id="audit-old"))
    _downgrade(db, version)
    replayed = GasGiantBrain(db)
    assert replayed.area_attempts.get(KEY, 0.0) == penalty
    assert replayed.area_gain == {}
    # corrected resubmission learns regardless of era
    fixed = submit(replayed, C, gain=0.2, attempt_id="audit-fixed")
    assert fixed.decision == "keep"
    assert replayed.area_attempts[KEY] == penalty + 1.0
    assert GasGiantBrain(db).area_attempts == replayed.area_attempts

@pytest.mark.parametrize("version", ["gas-giant-verification/7",
                                     "gas-giant-verification/8",
                                     "gas-giant-verification/9"])
def test_migration_keep_current_strict_survives(tmp_path, version):
    db = tmp_path / "b.db"
    brain = GasGiantBrain(db)
    submit(brain, C, gain=0.2, attempt_id="keep-old")
    _downgrade(db, version)
    replayed = GasGiantBrain(db)
    rec = ExperimentLedger(db).get("keep-old")
    assert rec.decision == "keep"
    assert rec.measured_gain == pytest.approx(0.2)
    assert replayed.area_gain[KEY][0] == pytest.approx(0.2)

# ---- historical metadata alias corruption
def _alias_setup(tmp_path):
    db = tmp_path / "b.db"
    brain = GasGiantBrain(db)
    submit(brain, C, gain=0.2, attempt_id="canon1")
    # identical evidence, new attempt -> alias reserved
    submit(brain, C, gain=0.2, attempt_id="alias1")
    con = sqlite3.connect(db)
    n = con.execute("SELECT COUNT(*) FROM attempt_aliases").fetchone()[0]
    con.close()
    assert n == 1
    return db, brain

def test_alias_identity_tamper_raises(tmp_path):
    db, _ = _alias_setup(tmp_path)
    con = sqlite3.connect(db)
    (identity,) = con.execute("SELECT identity_json FROM "
                              "attempt_aliases").fetchone()
    d = json.loads(identity)
    d["historical_decision"] = "keep"
    d["historical_measured_gain"] = 5.0
    con.execute("UPDATE attempt_aliases SET identity_json=?",
                (json.dumps(d, sort_keys=True,
                            separators=(",", ":")),))
    con.commit(); con.close()
    with pytest.raises(ValueError, match="alias"):
        ExperimentLedger(db).records()

def test_alias_tamper_not_laundered_by_unrelated_migration(tmp_path):
    db, brain = _alias_setup(tmp_path)
    submit(brain, C, gain=0.3, attempt_id="other1")
    con = sqlite3.connect(db)
    con.execute("UPDATE attempt_aliases SET identity_json='{}'")
    con.commit(); con.close()
    # downgrade only the unrelated record: migration of other1 must
    # not silently repair the corrupted alias for canon1
    # downgrade only other1 via direct policy edit
    con = sqlite3.connect(db)
    (canon,) = con.execute("SELECT canonical_json FROM "
                           "experiment_records WHERE attempt_id='other1'"
                           ).fetchone()
    d = json.loads(canon)
    policy = gg._policy_for_version("gas-giant-verification/9")
    d["policy_version"] = "gas-giant-verification/9"
    d["policy_fingerprint"] = gg.verification_policy_fingerprint(policy)
    plan = ExperimentPlan.from_dict(d["plan"])
    d["evidence_fingerprint"] = gg._evidence_fingerprint(
        d["workload_fingerprint"], d["treatment_fingerprint"],
        d["logits"], d["timing_samples"], d["bench_rows"],
        plan=plan, policy=policy, candidate=d["candidate"],
        area=d["area"], gain_kind=d["gain_kind"], effort=d["effort"])
    con.execute("UPDATE experiment_records SET canonical_json=?,"
                " evidence_fingerprint=? WHERE attempt_id='other1'",
                (json.dumps(d, sort_keys=True, separators=(",", ":")),
                 d["evidence_fingerprint"]))
    con.commit(); con.close()
    with pytest.raises(ValueError, match="alias"):
        ExperimentLedger(db).records()

def test_reservation_tamper_not_laundered_by_migration(tmp_path):
    db, brain = _alias_setup(tmp_path)
    submit(brain, C, gain=0.3, attempt_id="other1")
    con = sqlite3.connect(db)
    con.execute("INSERT INTO measurement_ids (measurement_id, evidence_fingerprint, attempt_id, measurement_fingerprint) VALUES "
                "('m-forged', 'x', 'canon1', 'y')")
    con.commit(); con.close()
    with pytest.raises(ValueError, match="measurement"):
        ExperimentLedger(db).records()

# ---- fractional credit: fresh performance only
def test_old_fast_cannot_reward_new_slow(tmp_path):
    db = tmp_path / "b.db"
    brain = GasGiantBrain(db)
    rows, cand = multi_candidate_rows(["m-a", "m-b"],
                                      [[200.0] * 3, [200.0] * 3])
    samples = {"baseline": [100.0] * 3, "candidate": cand}
    brain.submit(draft(C, samples=samples, bench_rows=rows,
                       attempt_id="fast-old"))
    assert brain.area_gain[KEY] == [pytest.approx(1.0), 1.0]
    # reuse one fast execution, add one slow: blended mean 145
    # still "keeps", but fresh performance is -10%: no reward,
    # fractional failure instead
    rows2, cand2 = multi_candidate_rows(["m-b", "m-c"],
                                        [[200.0] * 3, [90.0] * 3])
    samples2 = {"baseline": [100.0] * 3, "candidate": cand2}
    rec = brain.submit(draft(C, samples=samples2, bench_rows=rows2,
                             attempt_id="slow-new"))
    assert rec.decision == "keep"  # blended gate unchanged
    total, n = brain.area_gain[KEY]
    assert n == pytest.approx(1.5)
    assert total == pytest.approx(1.0 + 0.5 * -0.1)
    assert brain.area_fail[KEY] == pytest.approx(0.5)
    replayed = GasGiantBrain(db)
    assert replayed.area_gain == brain.area_gain
    assert replayed.area_fail == brain.area_fail

def test_old_slow_cannot_bury_new_fast(tmp_path):
    brain = GasGiantBrain(tmp_path / "b.db")
    rows, cand = multi_candidate_rows(["m-a", "m-b"],
                                      [[90.0] * 3, [90.0] * 3])
    samples = {"baseline": [100.0] * 3, "candidate": cand}
    brain.submit(draft(C, samples=samples, bench_rows=rows,
                       attempt_id="slow-old"))
    rows2, cand2 = multi_candidate_rows(["m-b", "m-c"],
                                        [[90.0] * 3, [200.0] * 3])
    samples2 = {"baseline": [100.0] * 3, "candidate": cand2}
    brain.submit(draft(C, samples=samples2, bench_rows=rows2,
                       attempt_id="fast-new"))
    total, n = brain.area_gain[KEY]
    assert total == pytest.approx(-0.1 + 0.5 * 1.0)
    assert brain.area_fail[KEY] == pytest.approx(1.0)  # first only

# ---- concurrent commits: live/replay agreement
def test_concurrent_brains_same_executions(tmp_path):
    db = tmp_path / "b.db"
    brains = [GasGiantBrain(db), GasGiantBrain(db)]
    errors = []
    def work(i):
        try:
            submit(brains[i], C, gain=0.2, attempt_id=f"conc{i}")
        except Exception as e:  # noqa: BLE001
            errors.append(e)
    threads = [threading.Thread(target=work, args=(i,))
               for i in range(2)]
    for t in threads: t.start()
    for t in threads: t.join()
    assert errors == []
    replayed = GasGiantBrain(db)
    assert replayed.area_attempts[KEY] == 1.0
    for b in brains:
        assert b.score(C) == replayed.score(C)
        assert b.area_attempts == replayed.area_attempts
        assert b.area_gain == replayed.area_gain

def test_concurrent_brains_overlapping_executions(tmp_path):
    db = tmp_path / "b.db"
    brains = [GasGiantBrain(db) for _ in range(4)]
    rows, cand = multi_candidate_rows(["m-a", "m-b"],
                                      [[120.0] * 3] * 2)
    samples = {"baseline": [100.0] * 3, "candidate": cand}
    errors = []
    def work(i):
        try:
            brains[i].submit(draft(C, samples=samples, bench_rows=rows,
                                   attempt_id=f"ov{i}", note=str(i)))
        except Exception as e:  # noqa: BLE001
            errors.append(e)
    threads = [threading.Thread(target=work, args=(i,))
               for i in range(4)]
    for t in threads: t.start()
    for t in threads: t.join()
    assert errors == []
    replayed = GasGiantBrain(db)
    assert replayed.area_attempts[KEY] == 1.0
    for b in brains:
        assert b.area_attempts == replayed.area_attempts
        assert b.area_gain == replayed.area_gain

def _proc_submit(db, attempt_id, gain):
    brain = GasGiantBrain(db)
    submit(brain, CATALOGUE[0], gain=gain, attempt_id=attempt_id)

def test_concurrent_processes_live_replay(tmp_path):
    db = str(tmp_path / "b.db")
    GasGiantBrain(db)
    procs = [multiprocessing.Process(
        target=_proc_submit, args=(db, f"proc{i}", 0.2))
        for i in range(3)]
    for p in procs: p.start()
    for p in procs:
        p.join(60)
        assert p.exitcode == 0
    replayed = GasGiantBrain(db)
    # identical executions across processes learn once
    assert replayed.area_attempts[KEY] == 1.0
    assert replayed.area_gain[KEY][1] == 1.0
