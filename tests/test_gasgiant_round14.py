"""Round-14 adversarial tests: expert round-13 REVISE (613/613
bundled, prior 261/338, new 8/14, migrations 15/15). Baseline
measurement prompt reassignment; migrated measurement ID swap;
conflicting token representations; empty token list on a zero
phase; historical correction metadata supplement provenance;
attribution learning policy versioning."""
import hashlib, json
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

def _hash_toks(toks):
    return hashlib.sha256(json.dumps(
        toks, separators=(",", ":")).encode()).hexdigest()

# ---- baseline measurement prompt reassignment
def test_baseline_measurement_prompt_reassignment_rejected(tmp_path):
    brain = GasGiantBrain(tmp_path / "b.db")
    rows = bench_rows(W, SAMPLES)
    brain.submit(draft(C, samples=SAMPLES, bench_rows=rows,
                       attempt_id="p1"))
    # same baseline execution ID, different prompt identity,
    # fresh candidate execution: the baseline measurement was
    # not run on this prompt and cannot be reassigned to it
    w2 = {**W, "prompt_token_hash": "e" * 64}
    rows2 = bench_rows(w2, SAMPLES, tag="fresh-candidate")
    rows2["baseline"] = json.loads(json.dumps(rows["baseline"]))
    for rec in rows2["baseline"]["records"]:
        rec["prompt_token_hash"] = "e" * 64
    rows2["baseline"]["record"] = rows2["baseline"]["records"][0]
    rows2["baseline"]["workload"]["prompt_token_hash"] = "e" * 64
    rows2["baseline"]["workload_fingerprint"] = workload_fingerprint(
        rows2["baseline"]["workload"])
    with pytest.raises(ValueError, match="measurement_id"):
        brain.submit(draft(C, samples=SAMPLES, workload=w2,
                           bench_rows=rows2, attempt_id="p2"))
    assert brain.area_attempts[KEY] == 1.0

def test_candidate_measurement_prompt_reassignment_rejected(tmp_path):
    brain = GasGiantBrain(tmp_path / "b.db")
    rows = bench_rows(W, SAMPLES)
    brain.submit(draft(C, samples=SAMPLES, bench_rows=rows,
                       attempt_id="p3"))
    w2 = {**W, "prompt_token_hash": "e" * 64}
    rows2 = bench_rows(w2, SAMPLES, tag="fresh-baseline")
    rows2["candidate"] = json.loads(json.dumps(rows["candidate"]))
    for rec in rows2["candidate"]["records"]:
        rec["prompt_token_hash"] = "e" * 64
    rows2["candidate"]["record"] = rows2["candidate"]["records"][0]
    rows2["candidate"]["workload"]["prompt_token_hash"] = "e" * 64
    rows2["candidate"]["workload_fingerprint"] = workload_fingerprint(
        rows2["candidate"]["workload"])
    with pytest.raises(ValueError, match="measurement_id"):
        brain.submit(draft(C, samples=SAMPLES, workload=w2,
                           bench_rows=rows2, attempt_id="p4"))

def test_prompt_identity_bound_in_reservation(tmp_path):
    db = tmp_path / "b.db"
    brain = GasGiantBrain(db)
    submit(brain, C, gain=0.2, attempt_id="p5")
    fps = _sql(db, "SELECT prompt_fingerprint FROM measurement_ids")
    assert fps and all(fp and len(fp) == 64 for fp, in fps)
    # tampering with the bound prompt identity is corruption
    _sql(db, "UPDATE measurement_ids SET prompt_fingerprint=?",
         ("0" * 64,))
    with pytest.raises(ValueError, match="measurement_id"):
        ExperimentLedger(db).records()

def test_era_audit_correction_supplements_prompt_binding(tmp_path):
    # Era audit reserved executions with no prompt identity;
    # the corrected modern resubmission supplements it and the
    # reservation then binds that prompt (a later reassignment
    # to another prompt is rejected).
    db = tmp_path / "b.db"
    brain = GasGiantBrain(db)
    rows = bench_rows(W, SAMPLES)
    rows["candidate"]["samples_complete"] = False
    brain.submit(draft(C, samples=SAMPLES, bench_rows=rows,
                       attempt_id="audit6"))
    _era_db(db, "gas-giant-verification/6")
    replayed = GasGiantBrain(db)
    fixed = submit(replayed, C, gain=0.2, attempt_id="audit-fixed")
    assert fixed.decision == "keep"
    fps = _sql(db, "SELECT prompt_fingerprint FROM measurement_ids")
    assert fps and all(fp for fp, in fps)
    assert GasGiantBrain(db).area_attempts[KEY] == 2.0

# ---- migrated measurement ID swap
def test_migrated_retry_measurement_id_swap_not_alias(tmp_path):
    db = tmp_path / "b.db"
    brain = GasGiantBrain(db)
    rows, cand = multi_candidate_rows(
        ["m-a", "m-b"], [[120.0] * 3, [90.0] * 3])
    samples = {"baseline": [100.0] * 3, "candidate": cand}
    brain.submit(draft(C, samples=samples, bench_rows=rows,
                       attempt_id="canon"))
    _era_db(db, "gas-giant-verification/10")
    migrated = GasGiantBrain(db)
    assert migrated.area_attempts[KEY] == 1.0
    # same executions, IDs swapped between the two candidate
    # records: per-execution ID->record mapping differs, this
    # is not the same evidence and must not alias
    swapped, cand2 = multi_candidate_rows(
        ["m-b", "m-a"], [[120.0] * 3, [90.0] * 3])
    # not an alias, and the swapped IDs are already reserved
    # for the opposite records: rejected, never laundered
    with pytest.raises(ValueError, match="measurement_id"):
        migrated.submit(draft(C, samples=samples,
                              bench_rows=swapped,
                              attempt_id="swapped"))
    assert migrated.area_attempts[KEY] == 1.0

def test_era_declarations_per_execution_mapping():
    rows, cand = multi_candidate_rows(
        ["m-a", "m-b"], [[120.0] * 3, [90.0] * 3])
    samples = {"baseline": [100.0] * 3, "candidate": cand}
    rec = gg.verify_experiment(draft(C, samples=samples,
                                     bench_rows=rows,
                                     attempt_id="map1"))
    swapped, _ = multi_candidate_rows(
        ["m-b", "m-a"], [[120.0] * 3, [90.0] * 3])
    rec2 = gg.verify_experiment(draft(C, samples=samples,
                                      bench_rows=swapped,
                                      attempt_id="map2"))
    assert gg._era_declarations(rec) != gg._era_declarations(rec2)
    # invariant evidence alone cannot tell them apart -- the
    # per-execution mapping is what makes them different
    assert gg._invariant_experiment_identity(rec) == \
        gg._invariant_experiment_identity(rec2)

def test_duplicate_measurement_id_conflicting_records(tmp_path):
    # one ID naming two different original records in a single
    # submission: fingerprint map must not silently overwrite
    brain = GasGiantBrain(tmp_path / "b.db")
    rows, cand = multi_candidate_rows(
        ["m-a", "m-a"], [[120.0] * 3, [90.0] * 3])
    samples = {"baseline": [100.0] * 3, "candidate": cand}
    fps = gg._measurement_fingerprints(rows)
    assert fps["m-a"].startswith("conflicting")
    rec = brain.submit(draft(C, samples=samples, bench_rows=rows,
                             attempt_id="dup1"))
    assert rec.decision == "revert"
    assert brain.area_attempts == {}

def test_reservation_id_swap_during_migration_is_corruption(tmp_path):
    db = tmp_path / "b.db"
    brain = GasGiantBrain(db)
    submit(brain, C, gain=0.2, attempt_id="swap1")
    _era_db(db, "gas-giant-verification/10")
    # swap the two reservations' measurement fingerprints
    rows = _sql(db, "SELECT measurement_id, measurement_fingerprint "
                    "FROM measurement_ids ORDER BY measurement_id")
    assert len(rows) == 2
    _sql(db, "UPDATE measurement_ids SET measurement_fingerprint=? "
             "WHERE measurement_id=?", (rows[1][1], rows[0][0]))
    _sql(db, "UPDATE measurement_ids SET measurement_fingerprint=? "
             "WHERE measurement_id=?", (rows[0][1], rows[1][0]))
    with pytest.raises(ValueError, match="measurement_id"):
        ExperimentLedger(db).records()

# ---- conflicting token representations
def test_parser_conflicting_token_representations_drop():
    base = {"model_filename": "t.gguf", "model_sha256": "a" * 64,
            "n_prompt": 4, "n_gen": 3, "n_vocab": 16,
            "avg_ts": 100.0, "samples_ts": [100.0] * 3, "reps": 3}
    good = {**base, "prompt_tokens": [1, 2, 3, 4],
            "token_ids": [1, 2, 3, 4],
            "generated_tokens": [5, 6, 7],
            "output_tokens": [5, 6, 7],
            "measurement_id": "good"}
    bad_prompt = {**base, "prompt_tokens": [1, 2, 3, 4],
                  "token_ids": [4, 3, 2, 1],
                  "measurement_id": "bad-prompt"}
    bad_gen = {**base, "generated_tokens": [5, 6, 7],
               "output_tokens": [7, 6, 5],
               "measurement_id": "bad-gen"}
    bad_completion = {**base, "generated_tokens": [5, 6, 7],
                      "completion_tokens": [5, 6, 8],
                      "measurement_id": "bad-completion"}
    rows = parse_llama_bench(json.dumps(
        [good, bad_prompt, bad_gen, bad_completion]))
    assert len(rows) == 1
    assert rows[0]["measurement_ids"] == ["good"]
    with pytest.raises(ValueError):
        parse_llama_bench(json.dumps([bad_prompt]), strict=True)

def test_workload_conflicting_token_representations_revert(tmp_path):
    brain = GasGiantBrain(tmp_path / "b.db")
    toks = [0, 1] * 64
    w = {**W, "prompt_tokens": toks,
         "prompt_token_hash": _hash_toks(toks),
         "token_ids": [1, 0] * 64}
    rec = brain.submit(draft(
        C, samples=SAMPLES, workload=w,
        plan=ExperimentPlan(workload=w), attempt_id="tok-conflict"))
    assert rec.decision == "revert"
    assert "token" in rec.reason
    assert brain.area_attempts == {}

def test_generated_token_hash_conflict_reverts(tmp_path):
    brain = GasGiantBrain(tmp_path / "b.db")
    gen = [0, 1] * 32  # n_gen=64
    w = {**W, "generated_tokens": gen,
         "generated_token_hash": _hash_toks([1, 0] * 32)}
    rec = brain.submit(draft(
        C, samples=SAMPLES, workload=w,
        plan=ExperimentPlan(workload=w), attempt_id="gen-hash"))
    assert rec.decision == "revert"
    assert brain.area_attempts == {}

# ---- empty token list on a zero phase
def test_parser_empty_token_list_zero_phase():
    base = {"model_filename": "t.gguf", "model_sha256": "a" * 64,
            "n_vocab": 16, "avg_ts": 100.0,
            "samples_ts": [100.0] * 3, "reps": 3}
    decode_only = {**base, "n_prompt": 0, "n_gen": 3,
                   "prompt_tokens": [], "generated_tokens": [1, 2, 3],
                   "measurement_id": "decode-only"}
    prefill_only = {**base, "n_prompt": 4, "n_gen": 0,
                    "prompt_tokens": [1, 2, 3, 4],
                    "generated_tokens": [],
                    "measurement_id": "prefill-only"}
    empty_but_declared = {**base, "n_prompt": 4, "n_gen": 3,
                          "prompt_tokens": [],
                          "measurement_id": "empty-declared"}
    rows = parse_llama_bench(json.dumps(
        [decode_only, prefill_only, empty_but_declared]))
    ids = sorted(m for r in rows for m in r["measurement_ids"])
    assert ids == ["decode-only", "prefill-only"]
    # empty prompt still has a prompt identity: hash of []
    dec = [r for r in rows
           if r["measurement_ids"] == ["decode-only"]][0]
    assert dec["workload"]["prompt_token_hash"] == _hash_toks([])

def test_empty_prompt_zero_phase_experiment_keeps(tmp_path):
    brain = GasGiantBrain(tmp_path / "b.db")
    w = {**W, "n_prompt": 0, "n_gen": 64, "prompt_tokens": [],
         "prompt_token_hash": _hash_toks([])}
    rec = brain.submit(draft(
        C, samples=SAMPLES, workload=w,
        plan=ExperimentPlan(
            workload=w,
            baseline_treatment={"build_commit": "base0001"},
            candidate_treatment={"build_commit": "cand0002"}),
        attempt_id="empty-prompt"))
    assert rec.decision == "keep", rec.reason

def test_empty_generated_zero_phase_experiment_keeps(tmp_path):
    brain = GasGiantBrain(tmp_path / "b.db")
    w = {**W, "n_gen": 0, "generated_tokens": []}
    rec = brain.submit(draft(
        C, samples=SAMPLES, workload=w,
        plan=ExperimentPlan(
            workload=w,
            baseline_treatment={"build_commit": "base0001"},
            candidate_treatment={"build_commit": "cand0002"}),
        attempt_id="empty-gen"))
    assert rec.decision == "keep", rec.reason

# ---- historical correction metadata supplement provenance
def _migrated_db(tmp_path):
    db = tmp_path / "b.db"
    brain = GasGiantBrain(db)
    submit(brain, C, samples=LOSS, attempt_id="p1")
    _downgrade(db, "gas-giant-verification/10")
    GasGiantBrain(db)
    return db

@pytest.mark.parametrize("mutate", [
    lambda d: d["workload"].update(prompt_token_hash="e" * 64),
    lambda d: d["bench_rows"]["candidate"].update(
        measurement_ids=["someone-else"]),
    lambda d: d["bench_rows"]["candidate"]["records"][0].update(
        measurement_id="someone-else"),
    lambda d: d.update(plan={"workload": d["workload"],
                             "baseline_treatment": {},
                             "candidate_treatment": {}}),
    lambda d: d["logits"].update(
        correctness_identity={"prompt_token_hash": "e" * 64}),
    lambda d: d["treatment"].update(
        candidate_build_commit="tampered-commit"),
])
def test_provenance_supplement_metadata_tamper(tmp_path, mutate):
    db = _migrated_db(tmp_path)
    pre, = _sql(db, "SELECT pre_identity_json FROM "
                    "migration_provenance")[0]
    d = json.loads(pre)
    mutate(d)
    _sql(db, "UPDATE migration_provenance SET pre_identity_json=?",
         (json.dumps(d, sort_keys=True, separators=(",", ":")),))
    with pytest.raises(ValueError, match="provenance"):
        ExperimentLedger(db).records()

# ---- attribution learning policy versioning
def test_attribution_carries_learning_policy_version(tmp_path):
    db = tmp_path / "b.db"
    brain = GasGiantBrain(db)
    submit(brain, C, gain=0.2, attempt_id="attr1")
    attr, = _sql(db, "SELECT attribution_json FROM learning_events")[0]
    attr = json.loads(attr)
    assert attr["learning_policy_version"] == \
        gg.VERIFICATION_POLICY["version"] == \
        "gas-giant-verification/15"
    assert attr["learning_policy_fingerprint"] == \
        gg.verification_policy_fingerprint()
    assert attr["historical_policy_version"] is None
    # version tamper is corruption
    attr["learning_policy_version"] = "gas-giant-verification/9"
    _sql(db, "UPDATE learning_events SET attribution_json=?",
         (json.dumps(attr, sort_keys=True, separators=(",", ":")),))
    with pytest.raises(ValueError, match="attribution"):
        ExperimentLedger(db).records()

def test_historical_attribution_policy_version(tmp_path):
    db = tmp_path / "b.db"
    brain = GasGiantBrain(db)
    submit(brain, C, gain=0.2, attempt_id="attr2")
    _era_db(db, "gas-giant-verification/10")
    replayed = GasGiantBrain(db)
    assert replayed.area_attempts[KEY] == 1.0
    attr, = _sql(db, "SELECT attribution_json FROM learning_events")[0]
    attr = json.loads(attr)
    assert attr["historical_policy_version"] == \
        "gas-giant-verification/10"
    assert attr["learning_policy_version"] == \
        "gas-giant-verification/10"
    assert attr["learning_policy_fingerprint"] == \
        gg.verification_policy_fingerprint(
            gg._policy_for_version("gas-giant-verification/10"))

def test_attribution_tamper_during_migration_not_laundered(tmp_path):
    db = tmp_path / "b.db"
    brain = GasGiantBrain(db)
    submit(brain, C, gain=0.2, attempt_id="attr3")
    # downgrade policy only (durable tables/attribution remain):
    # migration must not silently rewrite a tampered attribution
    _downgrade(db, "gas-giant-verification/10")
    attr, = _sql(db, "SELECT attribution_json FROM learning_events")[0]
    attr = json.loads(attr)
    attr["gain"] = 9.0
    attr["attempts"] = 9.0
    _sql(db, "UPDATE learning_events SET attribution_json=?",
         (json.dumps(attr, sort_keys=True, separators=(",", ":")),))
    with pytest.raises(ValueError, match="attribution"):
        ExperimentLedger(db).records()

def test_legacy_unversioned_attribution_upgrades(tmp_path):
    db = tmp_path / "b.db"
    brain = GasGiantBrain(db)
    submit(brain, C, gain=0.2, attempt_id="attr4")
    _downgrade(db, "gas-giant-verification/13")
    # strip version fields: genuine pre-round-14 attribution
    attr, = _sql(db, "SELECT attribution_json FROM learning_events")[0]
    attr = json.loads(attr)
    for k in ("learning_policy_version",
              "learning_policy_fingerprint",
              "historical_policy_version"):
        attr.pop(k, None)
    _sql(db, "UPDATE learning_events SET attribution_json=?",
         (json.dumps(attr, sort_keys=True, separators=(",", ":")),))
    replayed = GasGiantBrain(db)
    assert replayed.area_attempts[KEY] == 1.0
    attr, = _sql(db, "SELECT attribution_json FROM learning_events")[0]
    assert json.loads(attr)["learning_policy_version"] == \
        "gas-giant-verification/15"

def test_round13_db_migrates_to_round14(tmp_path):
    db = tmp_path / "b.db"
    brain = GasGiantBrain(db)
    submit(brain, C, gain=0.2, attempt_id="mig14")
    _downgrade(db, "gas-giant-verification/13")
    attr, = _sql(db, "SELECT attribution_json FROM learning_events")[0]
    attr = json.loads(attr)
    for k in ("learning_policy_version",
              "learning_policy_fingerprint",
              "historical_policy_version"):
        attr.pop(k, None)
    _sql(db, "UPDATE learning_events SET attribution_json=?",
         (json.dumps(attr, sort_keys=True, separators=(",", ":")),))
    _sql(db, "ALTER TABLE measurement_ids DROP COLUMN "
             "prompt_fingerprint")
    _sql(db, "PRAGMA user_version = 13")
    replayed = GasGiantBrain(db)
    assert replayed.area_attempts[KEY] == 1.0
    assert _sql(db, "PRAGMA user_version") == [(15,)]
    fps = _sql(db, "SELECT prompt_fingerprint FROM measurement_ids")
    assert fps and all(fp for fp, in fps)
    attr, = _sql(db, "SELECT attribution_json FROM learning_events")[0]
    assert json.loads(attr)["learning_policy_version"] == \
        "gas-giant-verification/15"
    assert GasGiantBrain(db).area_attempts[KEY] == 1.0
