"""Round-15 adversarial tests: expert round-14 REVISE (638/638
bundled, prior 272/352, new 4/14, migration 15/17 with a round-12
regression). Round-12 attribution schema migration; supplement
identity persisted so retry-alias contradictory hashes reject;
invalid/zero fingerprints never silently repaired; attribution
evidence-fingerprint tamper; generated hash conflicts/malformed
and deterministic arm token sequences."""
import hashlib, json
import pytest
import replicate.gasgiant as gg
from replicate.gasgiant import (CATALOGUE, ExperimentLedger,
    ExperimentPlan, GasGiantBrain, parse_llama_bench)
from gasgiant_helpers import W, bench_rows, draft, submit
from test_gasgiant_round9 import _downgrade
from test_gasgiant_round12 import _era_db, _sql

C = CATALOGUE[0]
KEY = (C.area, C.gain_kind)
SAMPLES = {"baseline": [100.0] * 3, "candidate": [120.0] * 3}
LOSS = {"baseline": [100.0] * 3, "candidate": [90.0] * 3}
POLICY_FIELDS = ("learning_policy_version",
                 "learning_policy_fingerprint",
                 "historical_policy_version")
IDENTITY_FIELDS = ("candidate_execution_identities",
                   "new_execution_identities",
                   "previously_credited_execution_identities",
                   "credited_execution_identities",
                   "consumed_execution_identities")

def _hash_toks(toks):
    return hashlib.sha256(json.dumps(
        toks, separators=(",", ":")).encode()).hexdigest()

def _strip_attribution(db, fields):
    attr, = _sql(db, "SELECT attribution_json FROM learning_events")[0]
    attr = json.loads(attr)
    for k in fields:
        attr.pop(k, None)
    _sql(db, "UPDATE learning_events SET attribution_json=?",
         (json.dumps(attr, sort_keys=True, separators=(",", ":")),))
    return attr

# ---- round-12 attribution schema migration (regression)
def test_round12_attribution_schema_migrates(tmp_path):
    # Genuine round-12 DB: policy /12, schema 12, attribution with
    # neither credited identities (round 13) nor policy versioning
    # (round 14). Round 14 bricked this; round 15 must migrate it.
    db = tmp_path / "b.db"
    brain = GasGiantBrain(db)
    submit(brain, C, gain=0.2, attempt_id="r12")
    def _era12(d):
        ci = d["logits"].get("correctness_identity") or {}
        ci.pop("baseline_measurement_ids", None)
        ci.pop("candidate_measurement_ids", None)
    _d12 = _downgrade(db, "gas-giant-verification/12", _era12)
    _sql(db, "UPDATE learning_events SET evidence_fingerprint=?",
         (_d12["evidence_fingerprint"],))
    _attr = _strip_attribution(db, POLICY_FIELDS + IDENTITY_FIELDS)
    _attr["evidence_fingerprint"] = _d12["evidence_fingerprint"]
    _sql(db, "UPDATE learning_events SET attribution_json=?",
         (json.dumps(_attr, sort_keys=True,
                     separators=(",", ":")),))
    _sql(db, "ALTER TABLE measurement_ids DROP COLUMN "
             "prompt_fingerprint")
    _sql(db, "DROP TABLE supplement_identities")
    _sql(db, "PRAGMA user_version = 12")
    replayed = GasGiantBrain(db)
    assert replayed.area_attempts[KEY] == 1.0
    assert _sql(db, "PRAGMA user_version") == [(15,)]
    attr, = _sql(db, "SELECT attribution_json FROM learning_events")[0]
    attr = json.loads(attr)
    assert attr["learning_policy_version"] == \
        "gas-giant-verification/12"  # historical policy teaches
    assert attr["candidate_execution_identities"]
    assert GasGiantBrain(db).area_attempts[KEY] == 1.0

def test_round12_historical_attribution_schema_migrates(tmp_path):
    # Historical (era) record whose round-12 attribution carries
    # historical_learning with no identity/policy fields.
    db = tmp_path / "b.db"
    brain = GasGiantBrain(db)
    submit(brain, C, samples=LOSS, attempt_id="r12h")
    _era_db(db, "gas-giant-verification/10")
    GasGiantBrain(db)  # migrate to current first
    _strip_attribution(db, POLICY_FIELDS + IDENTITY_FIELDS)
    _sql(db, "DROP TABLE supplement_identities")
    _sql(db, "PRAGMA user_version = 12")
    replayed = GasGiantBrain(db)
    assert replayed.area_attempts[KEY] == 1.0
    attr, = _sql(db, "SELECT attribution_json FROM learning_events")[0]
    assert json.loads(attr)["learning_policy_version"] == \
        "gas-giant-verification/10"

def test_round12_attribution_tamper_not_laundered(tmp_path):
    db = tmp_path / "b.db"
    brain = GasGiantBrain(db)
    submit(brain, C, gain=0.2, attempt_id="r12t")
    def _era12(d):
        ci = d["logits"].get("correctness_identity") or {}
        ci.pop("baseline_measurement_ids", None)
        ci.pop("candidate_measurement_ids", None)
    _d12 = _downgrade(db, "gas-giant-verification/12", _era12)
    _sql(db, "UPDATE learning_events SET evidence_fingerprint=?",
         (_d12["evidence_fingerprint"],))
    attr = _strip_attribution(db, POLICY_FIELDS + IDENTITY_FIELDS)
    attr["evidence_fingerprint"] = _d12["evidence_fingerprint"]
    attr["gain"] = 9.0
    _sql(db, "UPDATE learning_events SET attribution_json=?",
         (json.dumps(attr, sort_keys=True, separators=(",", ":")),))
    _sql(db, "DROP TABLE supplement_identities")
    _sql(db, "PRAGMA user_version = 12")
    with pytest.raises(ValueError, match="attribution"):
        ExperimentLedger(db).records()

def test_attribution_evidence_fingerprint_tamper(tmp_path):
    # Tampering ONLY attribution.evidence_fingerprint during a
    # migrating open must raise (it was overwritten with the
    # stored value before comparison).
    for bad in ("0" * 64, "f" * 64, "bogus"):
        db = tmp_path / f"b-{bad[:4]}.db"
        brain = GasGiantBrain(db)
        submit(brain, C, gain=0.2, attempt_id="attr-efp")
        _downgrade(db, "gas-giant-verification/13")
        attr, = _sql(db, "SELECT attribution_json "
                         "FROM learning_events")[0]
        attr = json.loads(attr)
        attr["evidence_fingerprint"] = bad
        _sql(db, "UPDATE learning_events SET attribution_json=?",
             (json.dumps(attr, sort_keys=True,
                         separators=(",", ":")),))
        with pytest.raises(ValueError, match="attribution"):
            ExperimentLedger(db).records()

def test_null_attribution_not_repaired_in_current_schema(tmp_path):
    db = tmp_path / "b.db"
    brain = GasGiantBrain(db)
    submit(brain, C, gain=0.2, attempt_id="attr-null")
    _sql(db, "UPDATE learning_events SET attribution_json=NULL")
    _sql(db, "PRAGMA user_version = 14")  # migrating open
    with pytest.raises(ValueError, match="attribution"):
        ExperimentLedger(db).records()

# ---- supplement identity persisted: contradictory retry-alias
def _era_canonical(tmp_path):
    db = tmp_path / "b.db"
    brain = GasGiantBrain(db)
    brain.submit(draft(C, samples=SAMPLES,
                       bench_rows=bench_rows(W, SAMPLES, tag="supp"),
                       attempt_id="canon"))
    _era_db(db, "gas-giant-verification/10")
    return db, GasGiantBrain(db)

def _retry_with_prompt_hash(brain, attempt_id, prompt_hash):
    w = {**W, "prompt_token_hash": prompt_hash}
    return brain.submit(draft(
        C, samples=SAMPLES, workload=w,
        bench_rows=bench_rows(w, SAMPLES, tag="supp"),
        plan=ExperimentPlan(
            workload=w,
            baseline_treatment={"build_commit": "base0001"},
            candidate_treatment={"build_commit": "cand0002"}),
        attempt_id=attempt_id))

def test_supplement_persisted_contradictory_retry_alias_rejects(
        tmp_path):
    db, migrated = _era_canonical(tmp_path)
    # first modern retry supplements prompt identity the era
    # record could not carry; it aliases and binds durably
    rec = _retry_with_prompt_hash(migrated, "retry-1", "e" * 64)
    assert rec.attempt_id == "canon"
    rows = _sql(db, "SELECT declarations_json "
                    "FROM supplement_identities")
    assert rows and "e" * 64 in rows[0][0]
    # a second retry-alias with a contradictory hash must reject,
    # not alias again as absent-vs-complete
    with pytest.raises(ValueError, match="supplement"):
        _retry_with_prompt_hash(migrated, "retry-2", "f" * 64)
    assert migrated.area_attempts[KEY] == 1.0
    assert len(ExperimentLedger(db).records()) == 1
    # binding survives reopen; same supplement still resolves
    reopened = GasGiantBrain(db)
    rec = _retry_with_prompt_hash(reopened, "retry-3", "e" * 64)
    assert rec.attempt_id == "canon"
    with pytest.raises(ValueError, match="supplement"):
        _retry_with_prompt_hash(reopened, "retry-4", "f" * 64)

def test_supplement_same_attempt_contradiction_rejects(tmp_path):
    db, migrated = _era_canonical(tmp_path)
    rec = _retry_with_prompt_hash(migrated, "canon", "e" * 64)
    assert rec.attempt_id == "canon"
    with pytest.raises(ValueError, match="supplement"):
        _retry_with_prompt_hash(migrated, "canon", "f" * 64)

def test_supplement_tamper_is_corruption(tmp_path):
    db, migrated = _era_canonical(tmp_path)
    _retry_with_prompt_hash(migrated, "retry-1", "e" * 64)
    _sql(db, "UPDATE supplement_identities SET declarations_json=?",
         (json.dumps({"workload:prompt_token_hash": "0" * 64},
                     sort_keys=True, separators=(",", ":")),))
    with pytest.raises(ValueError, match="supplement"):
        ExperimentLedger(db).records()
    _sql(db, "UPDATE supplement_identities SET declarations_json="
             "'not json'")
    with pytest.raises(ValueError, match="supplement"):
        ExperimentLedger(db).records()

def test_deleted_supplement_table_is_corruption(tmp_path):
    db = tmp_path / "b.db"
    brain = GasGiantBrain(db)
    submit(brain, C, gain=0.2, attempt_id="s1")
    _sql(db, "DROP TABLE supplement_identities")
    with pytest.raises(ValueError, match="corrupt"):
        ExperimentLedger(db).records()

# ---- invalid/zero fingerprints not silently repaired
@pytest.mark.parametrize("col", ["measurement_fingerprint",
                                 "correctness_fingerprint",
                                 "prompt_fingerprint",
                                 "evidence_fingerprint"])
@pytest.mark.parametrize("bad", ["0" * 64, "bogus", "f" * 64])
def test_invalid_reservation_fingerprint_not_repaired(
        tmp_path, col, bad):
    db = tmp_path / "b.db"
    brain = GasGiantBrain(db)
    submit(brain, C, gain=0.2, attempt_id="fp1")
    _downgrade(db, "gas-giant-verification/13")  # migrating open
    _sql(db, f"UPDATE measurement_ids SET {col}=?", (bad,))
    with pytest.raises(ValueError, match="measurement_id"):
        ExperimentLedger(db).records()
    # not repaired behind our back
    vals = {r[0] for r in _sql(
        db, f"SELECT {col} FROM measurement_ids")}
    assert vals == {bad}

@pytest.mark.parametrize("bad", ["0" * 64, "bogus"])
def test_invalid_learning_event_fingerprint_not_repaired(
        tmp_path, bad):
    db = tmp_path / "b.db"
    brain = GasGiantBrain(db)
    submit(brain, C, gain=0.2, attempt_id="fp2")
    _downgrade(db, "gas-giant-verification/13")
    _sql(db, "UPDATE learning_events SET evidence_fingerprint=?",
         (bad,))
    with pytest.raises(ValueError, match="learning event"):
        ExperimentLedger(db).records()

# ---- generated hash conflicts / malformed
def test_parser_generated_hash_malformed_and_conflicts_drop():
    base = {"model_filename": "t.gguf", "model_sha256": "a" * 64,
            "n_prompt": 4, "n_gen": 3, "n_vocab": 16,
            "avg_ts": 100.0, "samples_ts": [100.0] * 3, "reps": 3}
    good = {**base, "generated_tokens": [1, 2, 3],
            "generated_token_hash": _hash_toks([1, 2, 3]),
            "measurement_id": "good"}
    rows_in = [good,
        {**base, "generated_token_hash": "bogus",
         "measurement_id": "bad-format"},
        {**base, "generated_token_hash": "0" * 64,
         "measurement_id": "zero"},
        {**base, "generated_token_hash": "e" * 64,
         "output_token_hash": "f" * 64,
         "measurement_id": "alias-conflict"},
        {**base, "generated_tokens": [1, 2, 3],
         "output_token_hash": _hash_toks([3, 2, 1]),
         "measurement_id": "list-conflict"}]
    rows = parse_llama_bench(json.dumps(rows_in))
    assert [r["measurement_ids"] for r in rows] == [["good"]]
    assert rows[0]["workload"]["generated_token_hash"] == \
        _hash_toks([1, 2, 3])
    with pytest.raises(ValueError):
        parse_llama_bench(json.dumps(rows_in), strict=True)

def test_parser_generated_sequence_is_workload_identity():
    base = {"model_filename": "t.gguf", "model_sha256": "a" * 64,
            "n_prompt": 4, "n_gen": 3, "n_vocab": 16,
            "avg_ts": 100.0, "samples_ts": [100.0] * 3, "reps": 3}
    rows = parse_llama_bench(json.dumps([
        {**base, "generated_tokens": [1, 2, 3],
         "measurement_id": "g1"},
        {**base, "generated_tokens": [3, 2, 1],
         "measurement_id": "g2"}]))
    assert len(rows) == 2  # different sequences, never grouped
    assert rows[0]["workload_fingerprint"] != \
        rows[1]["workload_fingerprint"]

@pytest.mark.parametrize("mutate", [
    lambda w: w.update(generated_token_hash="bogus"),
    lambda w: w.update(generated_token_hash="0" * 64),
    lambda w: w.update(generated_token_hash="e" * 64,
                       output_token_hash="f" * 64),
])
def test_workload_generated_hash_malformed_reverts(tmp_path, mutate):
    brain = GasGiantBrain(tmp_path / "b.db")
    w = dict(W); mutate(w)
    rec = brain.submit(draft(
        C, samples=SAMPLES, workload=w,
        plan=ExperimentPlan(workload=w), attempt_id="gen-bad"))
    assert rec.decision == "revert"
    assert "generated" in rec.reason
    assert brain.area_attempts == {}

# ---- deterministic arm token sequences
def test_arm_generated_sequences_must_agree(tmp_path):
    brain = GasGiantBrain(tmp_path / "b.db")
    rows = bench_rows(W, SAMPLES)
    gen_a, gen_b = [0, 1] * 32, [1, 0] * 32  # n_gen=64
    for arm, gen in (("baseline", gen_a), ("candidate", gen_b)):
        for rec in rows[arm]["records"]:
            rec["generated_tokens"] = gen
        rows[arm]["record"] = rows[arm]["records"][0]
    rec = brain.submit(draft(C, samples=SAMPLES, bench_rows=rows,
                             attempt_id="arm-gen"))
    assert rec.decision == "revert"
    assert "generated token sequences contradict" in rec.reason
    assert brain.area_attempts == {}

def test_arm_generated_sequences_agreeing_keep(tmp_path):
    brain = GasGiantBrain(tmp_path / "b.db")
    rows = bench_rows(W, SAMPLES)
    gen = [0, 1] * 32
    for arm in ("baseline", "candidate"):
        for rec in rows[arm]["records"]:
            rec["generated_tokens"] = gen
            rec["generated_token_hash"] = _hash_toks(gen)
        rows[arm]["record"] = rows[arm]["records"][0]
        rows[arm]["generated_token_hash"] = _hash_toks(gen)
        rows[arm]["workload"]["generated_token_hash"] = \
            _hash_toks(gen)
        rows[arm]["workload_fingerprint"] = \
            gg.workload_fingerprint(rows[arm]["workload"])
    rec = brain.submit(draft(C, samples=SAMPLES, bench_rows=rows,
                             attempt_id="arm-gen-ok"))
    assert rec.decision == "keep", rec.reason

def test_workload_vs_arm_generated_hash_conflict_reverts(tmp_path):
    brain = GasGiantBrain(tmp_path / "b.db")
    w = {**W, "generated_token_hash": _hash_toks([0, 1] * 32)}
    rows = bench_rows(w, SAMPLES)
    for rec in rows["candidate"]["records"]:
        rec["generated_token_hash"] = _hash_toks([1, 0] * 32)
    rows["candidate"]["record"] = rows["candidate"]["records"][0]
    rec = brain.submit(draft(
        C, samples=SAMPLES, workload=w, bench_rows=rows,
        plan=ExperimentPlan(
            workload=w,
            baseline_treatment={"build_commit": "base0001"},
            candidate_treatment={"build_commit": "cand0002"}),
        attempt_id="gen-arm-conflict"))
    assert rec.decision == "revert"
    assert brain.area_attempts == {}
