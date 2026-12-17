"""Round-12 adversarial tests: expert round-11 REVISE (536/536
bundled, prior 230/306, new 7/17, migration 10/11).
Atomic schema migration + durable schema version; version-
independent experiment identity (migrated retries resolve);
canonical DB/lock identity under symlinks; export cannot replace
.lock; negative seq / corrupt provenance / deleted tables are
corruption; prompt_token_hash required; correctness artifact
identity separate; brain.learn alias truthful; learning
attribution persisted in events; round-6 audit migration."""
import json, os, sqlite3, threading, time
import pytest
import replicate.gasgiant as gg
from replicate.gasgiant import (CATALOGUE, ExperimentLedger,
    ExperimentPlan, GasGiantBrain, parse_llama_bench,
    treatment_fingerprint, workload_fingerprint)
from gasgiant_helpers import W, bench_rows, draft, submit
from test_gasgiant_round9 import _downgrade

C = CATALOGUE[0]
KEY = (C.area, C.gain_kind)
SAMPLES = {"baseline": [100.0] * 3, "candidate": [120.0] * 3}
LOSS = {"baseline": [100.0] * 3, "candidate": [90.0] * 3}

def _sql(db, q, args=()):
    con = sqlite3.connect(db)
    rows = con.execute(q, args).fetchall()
    con.commit(); con.close()
    return rows

def _era_db(db, version, *, audit=False, strip_stamps=True):
    """Downgrade the single record to an era policy and remove
    round-11/12 durable schema, simulating a genuine era DB."""
    def strip(d):
        d.pop("bench_artifact_hashes", None)
        if version == "gas-giant-verification/5":
            d.pop("plan", None)
        if strip_stamps:
            for k in list(d["logits"]):
                if k not in ("ok", "reason", "shape", "dtype",
                             "byte_order", "nbytes", "max_abs_err",
                             "argmax_match", "argmax_rows",
                             "reference_sha256", "candidate_sha256",
                             "reference_nbytes", "candidate_nbytes"):
                    d["logits"].pop(k)
        # era workload: no prompt_token_hash declaration
        d["workload"].pop("prompt_token_hash", None)
        d["workload_fingerprint"] = workload_fingerprint(d["workload"])
        for arm in d["bench_rows"].values():
            arm["workload"].pop("prompt_token_hash", None)
            arm["workload_fingerprint"] = workload_fingerprint(
                arm["workload"])
            for rec in arm.get("records") or []:
                rec.pop("prompt_token_hash", None)
            if isinstance(arm.get("record"), dict):
                arm["record"].pop("prompt_token_hash", None)
        if d.get("plan"):
            d["plan"]["workload"].pop("prompt_token_hash", None)
    d = _downgrade(db, version, strip)
    _sql(db, "UPDATE experiment_records SET workload_fingerprint=?",
         (d["workload_fingerprint"],))
    # era bench originals are the artifacts of their era
    _sql(db, "DELETE FROM bench_artifacts")
    for arm, hashes in gg._bench_artifact_hashes(
            d["bench_rows"]).items():
        for sha, record in zip(
                hashes, d["bench_rows"][arm].get("records") or []):
            _sql(db, "INSERT OR IGNORE INTO bench_artifacts "
                     "VALUES (?,?)",
                 (sha, json.dumps(record, sort_keys=True)))
    for mid, mfp in gg._measurement_fingerprints(
            d["bench_rows"]).items():
        _sql(db, "UPDATE measurement_ids SET "
                 "measurement_fingerprint=? WHERE measurement_id=?",
             (mfp, mid))
    _sql(db, "UPDATE measurement_ids SET prompt_fingerprint=NULL, "
             "correctness_fingerprint=NULL")
    _sql(db, "DROP TABLE learning_events")
    _sql(db, "DROP TABLE migration_provenance")
    _sql(db, "DROP TABLE IF EXISTS supplement_identities")
    _sql(db, "PRAGMA user_version = 0")
    return d

# ---- atomic schema migration + durable schema version
def test_durable_schema_version_set_and_stable(tmp_path):
    db = tmp_path / "b.db"
    brain = GasGiantBrain(db)
    submit(brain, C, gain=0.2, attempt_id="v1")
    assert _sql(db, "PRAGMA user_version") == [(15,)]
    assert ExperimentLedger.SCHEMA_VERSION == 15
    GasGiantBrain(db)
    assert _sql(db, "PRAGMA user_version") == [(15,)]

def test_schema_migration_atomic_on_corrupt_record(tmp_path):
    db = tmp_path / "b.db"
    brain = GasGiantBrain(db)
    submit(brain, C, gain=0.2, attempt_id="m1")
    _era_db(db, "gas-giant-verification/6")
    # corrupt the record so migration load must fail
    _sql(db, "UPDATE experiment_records SET canonical_json='{}'")
    with pytest.raises(ValueError):
        ExperimentLedger(db)
    # rollback: schema untouched -- no round-11 tables recreated,
    # version still legacy, retry sees the same pre-migration DB
    tables = {r[0] for r in _sql(
        db, "SELECT name FROM sqlite_master WHERE type='table'")}
    assert "learning_events" not in tables
    assert "migration_provenance" not in tables
    assert _sql(db, "PRAGMA user_version") == [(0,)]
    with pytest.raises(ValueError):
        ExperimentLedger(db)
    tables = {r[0] for r in _sql(
        db, "SELECT name FROM sqlite_master WHERE type='table'")}
    assert "learning_events" not in tables

def test_schema_migration_backfills_attribution_and_version(tmp_path):
    db = tmp_path / "b.db"
    brain = GasGiantBrain(db)
    submit(brain, C, gain=0.2, attempt_id="m2")
    _era_db(db, "gas-giant-verification/10")
    replayed = GasGiantBrain(db)
    assert replayed.area_attempts[KEY] == 1.0
    assert _sql(db, "PRAGMA user_version") == [(15,)]
    attr, = _sql(db, "SELECT attribution_json FROM learning_events")[0]
    assert json.loads(attr)["attempts"] == 1.0
    assert json.loads(attr)["gain"] == pytest.approx(0.2)

def test_future_schema_version_rejected(tmp_path):
    db = tmp_path / "b.db"
    GasGiantBrain(db)
    _sql(db, "PRAGMA user_version = 99")
    with pytest.raises(ValueError, match="schema version"):
        ExperimentLedger(db)

# ---- deleted tables / columns corruption
@pytest.mark.parametrize("table", ["attempt_aliases",
                                   "measurement_ids",
                                   "bench_artifacts",
                                   "logits_artifacts",
                                   "learning_events",
                                   "migration_provenance",
                                   "experiment_records"])
def test_deleted_table_is_corruption(tmp_path, table):
    db = tmp_path / "b.db"
    brain = GasGiantBrain(db)
    submit(brain, C, gain=0.2, attempt_id="d1")
    _sql(db, f"DROP TABLE {table}")
    with pytest.raises(ValueError, match="corrupt"):
        ExperimentLedger(db).records()
    with pytest.raises(ValueError, match="corrupt"):
        GasGiantBrain(db)

def test_deleted_table_after_open_is_corruption(tmp_path):
    db = tmp_path / "b.db"
    brain = GasGiantBrain(db)
    submit(brain, C, gain=0.2, attempt_id="d2")
    ledger = ExperimentLedger(db)
    _sql(db, "DROP TABLE attempt_aliases")
    with pytest.raises(ValueError, match="corrupt"):
        ledger.records()

def test_deleted_column_is_corruption(tmp_path):
    db = tmp_path / "b.db"
    brain = GasGiantBrain(db)
    submit(brain, C, gain=0.2, attempt_id="d3")
    _sql(db, "ALTER TABLE learning_events DROP COLUMN attribution_json")
    with pytest.raises(ValueError, match="corrupt"):
        ExperimentLedger(db).records()

def test_legacy_partial_schema_is_corruption(tmp_path):
    # later table present, earlier deleted: not a genuine era DB
    db = tmp_path / "b.db"
    brain = GasGiantBrain(db)
    submit(brain, C, gain=0.2, attempt_id="d4")
    _sql(db, "DROP TABLE attempt_aliases")
    _sql(db, "PRAGMA user_version = 0")
    with pytest.raises(ValueError, match="corrupt"):
        ExperimentLedger(db)

# ---- negative / corrupt seq
@pytest.mark.parametrize("seq", [-5, 0])
def test_nonpositive_seq_is_corruption(tmp_path, seq):
    db = tmp_path / "b.db"
    brain = GasGiantBrain(db)
    submit(brain, C, gain=0.2, attempt_id="s1")
    _sql(db, "UPDATE learning_events SET seq=?", (seq,))
    with pytest.raises(ValueError, match="seq"):
        ExperimentLedger(db).records()
    with pytest.raises(ValueError, match="seq"):
        GasGiantBrain(db)

def test_reordered_seq_is_corruption(tmp_path):
    db = tmp_path / "b.db"
    brain = GasGiantBrain(db)
    submit(brain, C, gain=0.2, attempt_id="s1")
    submit(brain, C, gain=0.3, attempt_id="s2")
    _sql(db, "UPDATE learning_events SET seq=99 WHERE attempt_id='s1'")
    with pytest.raises(ValueError, match="learning_events|seq"):
        ExperimentLedger(db).records()

# ---- corrupt provenance
def _migrated_db(tmp_path):
    db = tmp_path / "b.db"
    brain = GasGiantBrain(db)
    submit(brain, C, samples=LOSS, attempt_id="p1")
    _downgrade(db, "gas-giant-verification/10")
    GasGiantBrain(db)
    return db

@pytest.mark.parametrize("col,val", [
    ("pre_identity_json", "{}"),
    ("pre_identity_json", "not json"),
    ("pre_evidence_fingerprint", "0" * 64),
    ("post_identity_json", "{}"),
    ("historical_policy_version", "gas-giant-verification/9"),
])
def test_corrupt_provenance_is_corruption(tmp_path, col, val):
    db = _migrated_db(tmp_path)
    _sql(db, f"UPDATE migration_provenance SET {col}=?", (val,))
    with pytest.raises(ValueError, match="provenance"):
        ExperimentLedger(db).records()

def test_forged_provenance_preimage_other_evidence(tmp_path):
    db = _migrated_db(tmp_path)
    # pre-image of a different experiment (different gain samples)
    other = tmp_path / "o.db"
    ob = GasGiantBrain(other)
    submit(ob, C, gain=0.5, attempt_id="p1")
    rec = ExperimentLedger(other).get("p1")
    _sql(db, "UPDATE migration_provenance SET pre_identity_json=?",
         (gg.ExperimentLedger._full_experiment_identity(rec),))
    with pytest.raises(ValueError, match="provenance"):
        ExperimentLedger(db).records()

# ---- version-independent identity, migrated retries resolve
@pytest.mark.parametrize("version", ["gas-giant-verification/5",
                                     "gas-giant-verification/6",
                                     "gas-giant-verification/10",
                                     "gas-giant-verification/11"])
def test_migrated_retry_resolves_same_and_alias(tmp_path, version):
    db = tmp_path / "b.db"
    brain = GasGiantBrain(db)
    submit(brain, C, gain=0.2, attempt_id="canon")
    if version == "gas-giant-verification/11":
        _downgrade(db, version)
    else:
        _era_db(db, version)
    migrated = GasGiantBrain(db)
    assert migrated.area_attempts[KEY] == 1.0
    # same-attempt retry under current policy resolves, no brick
    rec = submit(migrated, C, gain=0.2, attempt_id="canon")
    assert rec.attempt_id == "canon"
    # new-attempt identical evidence aliases to canonical
    rec = submit(migrated, C, gain=0.2, attempt_id="retry-alias")
    assert rec.attempt_id == "canon"
    assert len(ExperimentLedger(db).records()) == 1
    assert migrated.area_attempts[KEY] == 1.0
    assert GasGiantBrain(db).area_attempts[KEY] == 1.0
    # stored alias/event identity is version-independent
    alias_identity, = _sql(db, "SELECT identity_json FROM "
                           "attempt_aliases")[0]
    canon = ExperimentLedger(db).get("canon")
    assert alias_identity == gg._version_independent_identity(canon)
    assert "policy_version" not in json.loads(alias_identity)

def test_corrected_resubmission_is_not_alias(tmp_path):
    db = tmp_path / "b.db"
    brain = GasGiantBrain(db)
    rows = bench_rows(W, SAMPLES)
    rows["candidate"]["samples_complete"] = False
    brain.submit(draft(C, samples=SAMPLES, bench_rows=rows,
                       attempt_id="audit-old"))
    _era_db(db, "gas-giant-verification/6")
    migrated = GasGiantBrain(db)
    assert migrated.area_attempts[KEY] == 1.0  # round-6 penalty
    fixed = submit(migrated, C, gain=0.2, attempt_id="audit-fixed")
    assert fixed.decision == "keep"
    assert migrated.area_attempts[KEY] == 2.0

# ---- round-6 audit migration (genuine era evidence)
def test_round6_audit_migration_genuine_era(tmp_path):
    db = tmp_path / "b.db"
    brain = GasGiantBrain(db)
    rows = bench_rows(W, SAMPLES)
    rows["candidate"]["samples_complete"] = False
    brain.submit(draft(C, samples=SAMPLES, bench_rows=rows,
                       attempt_id="audit6"))
    _era_db(db, "gas-giant-verification/6")
    replayed = GasGiantBrain(db)
    rec = ExperimentLedger(db).get("audit6")
    assert rec.decision == "revert"
    assert rec.historical_policy_version == "gas-giant-verification/6"
    assert replayed.area_attempts[KEY] == 1.0
    assert replayed.area_fail[KEY] == 1.0
    assert replayed.area_gain == {}
    # retry of the audit evidence resolves; penalty once
    rec2 = replayed.submit(draft(C, samples=SAMPLES, bench_rows=rows,
                                 attempt_id="audit6-retry"))
    assert rec2.attempt_id == "audit6"
    assert replayed.area_attempts[KEY] == 1.0
    assert GasGiantBrain(db).area_attempts[KEY] == 1.0
    # attribution persisted for the historical penalty
    attr, = _sql(db, "SELECT attribution_json FROM learning_events")[0]
    attr = json.loads(attr)
    assert attr["historical_learning"] is True
    assert attr["attempts"] == 1.0 and attr["failure"] == 1.0
    assert attr["gain"] == 0.0

# ---- canonical DB/lock identity symlink
def test_symlink_db_shares_lock_and_ledger(tmp_path):
    real = tmp_path / "real.db"
    brain = GasGiantBrain(real)
    submit(brain, C, gain=0.2, attempt_id="sym1")
    link = tmp_path / "link.db"
    os.symlink(real, link)
    assert gg._unified_lock_path(str(link) + ".ledger.lock") == \
        gg._unified_lock_path(str(real) + ".brain.lock")
    linked = GasGiantBrain(link)
    assert linked._sqlite_path == brain._sqlite_path
    assert linked.area_attempts == brain.area_attempts
    submit(linked, C, gain=0.3, attempt_id="sym2")
    assert brain.score(C) == GasGiantBrain(real).score(C)
    assert brain.area_attempts[KEY] == 2.0

def test_symlink_parent_dir_shares_lock(tmp_path):
    real_dir = tmp_path / "real"
    real_dir.mkdir()
    brain = GasGiantBrain(real_dir / "b.db")
    submit(brain, C, gain=0.2, attempt_id="sym3")
    link_dir = tmp_path / "linkdir"
    os.symlink(real_dir, link_dir)
    linked = GasGiantBrain(link_dir / "b.db")
    assert linked._sqlite_path == brain._sqlite_path
    assert linked.area_attempts[KEY] == 1.0

def test_symlink_lock_blocks_other_path(tmp_path):
    real = tmp_path / "real.db"
    brain = GasGiantBrain(real)
    submit(brain, C, gain=0.2, attempt_id="sym4")
    link = tmp_path / "link.db"
    os.symlink(real, link)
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

# ---- export cannot replace .lock
def test_export_cannot_replace_lock(tmp_path):
    db = tmp_path / "b.db"
    brain = GasGiantBrain(db)
    submit(brain, C, gain=0.2, attempt_id="x1")
    for dest in (str(db) + ".lock", str(db) + ".brain.lock",
                 str(db) + ".ledger.lock", tmp_path / "other.lock"):
        with pytest.raises(ValueError, match="lock"):
            brain.export_jsonl(dest)
        with pytest.raises(ValueError, match="lock"):
            ExperimentLedger(db).export_jsonl(dest)
    # symlink to the lock file is also rejected, lock intact
    link = tmp_path / "sneaky.jsonl"
    os.symlink(str(db) + ".lock", link)
    with pytest.raises(ValueError, match="lock"):
        brain.export_jsonl(link)
    assert brain.export_jsonl(tmp_path / "ok.jsonl") == 1
    assert brain.score(C) == GasGiantBrain(db).score(C)

# ---- prompt_token_hash required
def test_prompt_token_hash_required_workload(tmp_path):
    brain = GasGiantBrain(tmp_path / "b.db")
    w = {k: v for k, v in W.items() if k != "prompt_token_hash"}
    rec = brain.submit(draft(C, workload=w, samples=SAMPLES,
                             attempt_id="pth1"))
    assert rec.decision == "revert"
    assert "prompt_token_hash" in rec.reason
    assert brain.area_attempts == {}

def test_prompt_token_hash_required_bench_originals(tmp_path):
    brain = GasGiantBrain(tmp_path / "b.db")
    rows = bench_rows(W, SAMPLES)
    for arm in rows.values():
        arm["workload"].pop("prompt_token_hash")
        arm["workload_fingerprint"] = workload_fingerprint(
            arm["workload"])
        for rec in arm["records"]:
            rec.pop("prompt_token_hash", None)
    rec = brain.submit(draft(C, samples=SAMPLES, bench_rows=rows,
                             attempt_id="pth2"))
    assert rec.decision == "revert"
    assert "prompt_token_hash" in rec.reason

def test_prompt_token_hash_mismatch_reverts(tmp_path):
    brain = GasGiantBrain(tmp_path / "b.db")
    rows = bench_rows(W, SAMPLES)
    for arm in rows.values():
        for rec in arm["records"]:
            rec["prompt_token_hash"] = "e" * 64
    rec = brain.submit(draft(C, samples=SAMPLES, bench_rows=rows,
                             attempt_id="pth3"))
    assert rec.decision == "revert"
    assert "prompt_token_hash" in rec.reason
    assert brain.area_attempts == {}

def test_prompt_tokens_hash_binding_and_parser():
    import hashlib
    toks = [1, 2, 3, 42]
    th = hashlib.sha256(json.dumps(
        toks, separators=(",", ":")).encode()).hexdigest()
    base = {"model_filename": "t.gguf", "model_sha256": "a" * 64,
            "n_prompt": 4, "n_gen": 64, "avg_ts": 100.0,
            "samples_ts": [100.0] * 3, "reps": 3}
    rows = parse_llama_bench(json.dumps([
        {**base, "prompt_tokens": toks, "measurement_id": "m1"},
        {**base, "prompt_token_hash": th, "measurement_id": "m2"},
        {**base, "prompt_tokens": [9], "measurement_id": "m3"}]))
    # m1+m2 same workload group; m3's token list contradicts
    # n_prompt=4 (round-13 token-list consistency) and drops
    assert len(rows) == 1
    fps = {r["workload_fingerprint"] for r in rows}
    assert len(fps) == 1
    assert any(r["workload"].get("prompt_token_hash") == th
               for r in rows)

def test_prompt_token_hash_stamped_on_correctness(tmp_path):
    brain = GasGiantBrain(tmp_path / "b.db")
    rec = submit(brain, C, gain=0.2, attempt_id="pth4")
    assert rec.decision == "keep"
    assert rec.logits["prompt_token_hash"] == W["prompt_token_hash"]
    assert rec.logits["correctness_identity"]["prompt_token_hash"] == \
        W["prompt_token_hash"]

# ---- correctness artifact identity separate
def test_correctness_identity_separate_block(tmp_path):
    brain = GasGiantBrain(tmp_path / "b.db")
    rec = submit(brain, C, gain=0.2, attempt_id="ci1")
    ci = rec.logits["correctness_identity"]
    assert ci["reference_sha256"] == rec.logits["reference_sha256"]
    assert ci["candidate_sha256"] == rec.logits["candidate_sha256"]
    assert ci["model_sha256"] == W["model_sha256"]
    assert ci["workload_fingerprint"] == rec.workload_fingerprint
    assert ci["candidate_build_commit"] == "cand0002"

def test_correctness_identity_tamper_rejected(tmp_path):
    db = tmp_path / "b.db"
    brain = GasGiantBrain(db)
    submit(brain, C, gain=0.2, attempt_id="ci2")
    con = sqlite3.connect(db)
    canon, = con.execute("SELECT canonical_json FROM "
                         "experiment_records").fetchone()
    d = json.loads(canon)
    d["logits"]["correctness_identity"]["candidate_build_commit"] = \
        "other999"
    con.execute("UPDATE experiment_records SET canonical_json=?",
                (json.dumps(d, sort_keys=True, separators=(",", ":")),))
    con.commit(); con.close()
    with pytest.raises(ValueError):
        ExperimentLedger(db).records()

def test_correctness_identity_missing_reverts(tmp_path):
    # a directly-derived outcome without the separate block cannot
    # keep under current policy
    brain = GasGiantBrain(tmp_path / "b.db")
    rec = submit(brain, C, gain=0.2, attempt_id="ci3")
    d = rec.to_dict()
    logits = dict(d["logits"])
    logits.pop("correctness_identity")
    derived = gg._derive_outcome(
        candidate=d["candidate"], area=d["area"],
        gain_kind=d["gain_kind"], effort=d["effort"],
        workload=d["workload"], treatment=d["treatment"],
        logits=logits, timing_samples=d["timing_samples"],
        bench_rows=d["bench_rows"],
        plan=ExperimentPlan.from_dict(d["plan"]))
    assert derived["decision"] == "revert"
    assert "correctness artifact identity" in derived["reason"]

# ---- brain.learn alias truthful
def test_learn_alias_truthful(tmp_path):
    db = tmp_path / "b.db"
    brain = GasGiantBrain(db)
    submit(brain, C, gain=0.2, attempt_id="canon")
    submit(brain, C, gain=0.2, attempt_id="alias")
    # already learned: alias learn is a no-op, truthfully False
    assert brain.learn("alias") is False
    assert brain.learn("canon") is False
    assert GasGiantBrain(db).learn("alias") is False
    assert brain.area_attempts[KEY] == 1.0

def test_learn_alias_external_commit_true_once(tmp_path):
    db = tmp_path / "b.db"
    live = GasGiantBrain(db)
    other = GasGiantBrain(db)
    submit(other, C, gain=0.2, attempt_id="canon")
    submit(other, C, gain=0.2, attempt_id="alias")
    # first learn via alias applies canonical learning: True once
    assert live.learn("alias") is True
    assert live.area_attempts[KEY] == 1.0
    assert live.learn("alias") is False
    assert live.learn("canon") is False

# ---- learning attribution persisted in events
def test_attribution_persisted_and_validated(tmp_path):
    db = tmp_path / "b.db"
    brain = GasGiantBrain(db)
    submit(brain, C, gain=0.2, attempt_id="at1")
    submit(brain, C, samples=LOSS, attempt_id="at2")
    rows = _sql(db, "SELECT attempt_id, attribution_json FROM "
                    "learning_events ORDER BY seq")
    attrs = {a: json.loads(j) for a, j in rows}
    assert attrs["at1"]["attempts"] == 1.0
    assert attrs["at1"]["gain"] == pytest.approx(0.2)
    assert attrs["at1"]["failure"] == 0.0
    assert attrs["at2"]["failure"] == 1.0
    assert attrs["at2"]["gain"] == pytest.approx(-0.1)
    # tampered attribution is corruption
    bad = dict(attrs["at1"], gain=9.9)
    _sql(db, "UPDATE learning_events SET attribution_json=? "
             "WHERE attempt_id='at1'",
         (json.dumps(bad, sort_keys=True, separators=(",", ":")),))
    with pytest.raises(ValueError, match="attribution"):
        ExperimentLedger(db).records()

def test_attribution_null_is_corruption(tmp_path):
    db = tmp_path / "b.db"
    brain = GasGiantBrain(db)
    submit(brain, C, gain=0.2, attempt_id="at3")
    _sql(db, "UPDATE learning_events SET attribution_json=NULL")
    with pytest.raises(ValueError, match="attribution"):
        ExperimentLedger(db).records()

def test_attribution_audit_and_fractional(tmp_path):
    db = tmp_path / "b.db"
    brain = GasGiantBrain(db)
    rows = bench_rows(W, SAMPLES)
    rows["candidate"]["samples_complete"] = False
    brain.submit(draft(C, samples=SAMPLES, bench_rows=rows,
                       attempt_id="at-audit"))
    attr, = _sql(db, "SELECT attribution_json FROM learning_events")[0]
    attr = json.loads(attr)
    assert attr["audit_only"] is True
    assert attr["attempts"] == 0.0 and attr["failure"] == 0.0
    assert attr["consume_credit"] is False
    # corrected resubmission of same executions learns in full
    fixed = submit(brain, C, gain=0.2, attempt_id="at-fixed")
    assert fixed.decision == "keep"
    assert brain.area_attempts[KEY] == 1.0
