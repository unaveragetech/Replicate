"""Round-5 adversarial tests: expert round-4 REVISE (authoritative
evidence boundary). Brain learns only by committed attempt ID read
back from SQLite; correctness failure excluded from performance
reward; raw logits in a content-addressed artifact store recomputed
on commit/replay; fixed versioned policy; complete workload evidence;
parser grouping/identity; bundle hardlink/atomic; binary loader."""
import array, json, os, sqlite3, struct, zipfile
import pytest
from replicate.gasgiant import (CATALOGUE, ExperimentDraft, ExperimentLedger,
    ExperimentState, GasGiantBrain, VerifiedExperiment, build_bundle,
    compare_logits_binary, parse_llama_bench, verification_policy_fingerprint,
    verify_experiment, workload_fingerprint)
from replicate.logits_harness import load_logits, load_logits_binary
from gasgiant_helpers import W, REF, bench_row, bench_rows, draft, submit

C = CATALOGUE[0]
KEY = (C.area, C.gain_kind)

# ---- brain learns only by committed attempt ID read back from SQLite
def test_state_flip_serialized_record_teaches_nothing(tmp_path):
    brain = GasGiantBrain(tmp_path / "b.db")
    v = verify_experiment(draft(C, gain=0.2, attempt_id="flip1"))
    d = v.to_dict(include_raw=True); d["state"] = "committed"  # the flip
    forged = VerifiedExperiment.from_dict(d)
    assert forged.state is ExperimentState.COMMITTED
    with pytest.raises(ValueError):
        brain.learn(forged)
    with pytest.raises(ValueError):
        brain.learn(d)
    with pytest.raises(ValueError):
        brain.record(forged)          # not in ledger
    with pytest.raises(ValueError):
        brain.learn("flip1")          # attempt ID not committed
    assert brain.area_attempts == {}
    # commit for real, then learn by attempt ID read back
    ledger = ExperimentLedger(tmp_path / "b.db")
    ledger.append(v)
    assert brain.learn("flip1") is True
    assert brain.area_attempts[KEY] == 1
    assert brain.learn("flip1") is False  # idempotent
    # a different brain replays from SQLite only
    assert GasGiantBrain(tmp_path / "b.db").area_attempts[KEY] == 1

def test_record_identity_must_match_ledger_row(tmp_path):
    brain = GasGiantBrain(tmp_path / "b.db")
    committed = submit(brain, C, gain=0.2, attempt_id="id1")
    other = verify_experiment(draft(C, gain=0.3, attempt_id="id1"))
    with pytest.raises(ValueError):
        brain.record(other)

# ---- correctness failure: no performance reward, diagnostic separate
def test_correctness_failure_excluded_from_reward(tmp_path):
    brain = GasGiantBrain(tmp_path / "b.db")
    rec = submit(brain, C, gain=0.9, correct=False, attempt_id="bad1")
    assert rec.decision == "revert" and rec.correctness_ok is False
    assert rec.measured_gain is None
    assert abs(rec.diagnostic_gain - 0.9) < 1e-12
    assert KEY not in brain.area_gain            # no reward learned
    assert brain.area_correctness_fail[KEY] == 1
    assert brain.area_fail[KEY] == 1
    # a later keep's posterior is unpolluted by the diagnostic gain
    submit(brain, C, gain=0.2, attempt_id="good1")
    total, n = brain.area_gain[KEY]
    assert n == 1 and abs(total - 0.2) < 1e-12
    # serialized diagnostic cannot be promoted to measured
    d = rec.to_dict(include_raw=True)
    d["measured_gain"] = d["diagnostic_gain"]
    with pytest.raises(ValueError):
        VerifiedExperiment.from_dict(d)

# ---- raw logits artifact store: recompute on commit/replay
def test_summary_substitution_rejected_on_replay(tmp_path):
    path = tmp_path / "b.db"
    brain = GasGiantBrain(path)
    submit(brain, C, gain=0.2, correct=False, attempt_id="sub1")
    # tamper the stored summary into a keep-grade summary
    con = sqlite3.connect(path)
    (canon,) = con.execute("SELECT canonical_json FROM experiment_records").fetchone()
    d = json.loads(canon)
    d["logits"]["ok"] = True; d["logits"]["argmax_match"] = True
    d["logits"]["argmax_rows"] = [[1, 1]]; d["logits"]["max_abs_err"] = 0.0
    d["correctness_ok"] = True; d["decision"] = "keep"
    d["measured_gain"] = 0.2; d["diagnostic_gain"] = None
    con.execute("UPDATE experiment_records SET canonical_json=?",
                (json.dumps(d),)); con.commit(); con.close()
    with pytest.raises(ValueError):
        GasGiantBrain(path)  # replay recomputes from artifacts

def test_artifact_tamper_and_missing_rejected(tmp_path):
    path = tmp_path / "b.db"
    brain = GasGiantBrain(path)
    submit(brain, C, gain=0.2, attempt_id="art1")
    con = sqlite3.connect(path)
    con.execute("UPDATE logits_artifacts SET data=? WHERE nbytes=8",
                (struct.pack("<2f", 9.0, 9.0),)); con.commit(); con.close()
    with pytest.raises(ValueError):
        ExperimentLedger(path).get("art1")
    # summary-only record cannot commit into an empty store
    v = verify_experiment(draft(C, gain=0.2, attempt_id="art2"))
    summary_only = VerifiedExperiment.from_dict(v.to_dict())
    with pytest.raises(ValueError, match="artifact"):
        ExperimentLedger(tmp_path / "empty.db").append(summary_only)
    # ...but commits where artifacts already exist and recompute
    ledger = ExperimentLedger(tmp_path / "full.db")
    ledger.append(v)
    again = ledger.append(VerifiedExperiment.from_dict(
        verify_experiment(draft(C, gain=0.2, attempt_id="art3")).to_dict()))
    assert again.attempt_id == "art2"  # identical evidence deduped globally (round 6)

def test_export_embeds_raw_and_reimports(tmp_path):
    brain = GasGiantBrain(tmp_path / "b.db")
    submit(brain, C, gain=0.2, attempt_id="exp1")
    out = tmp_path / "e.jsonl"
    assert brain.export_jsonl(out) == 1
    d = json.loads(out.read_text())
    assert "data_b64" in d["logits_artifacts"]["reference"]
    rec = VerifiedExperiment.from_dict(d)  # recomputes from embedded raw
    assert rec.decision == "keep"
    d["logits"]["max_abs_err"] = 123.0    # summary substitution
    with pytest.raises(ValueError):
        VerifiedExperiment.from_dict(d)

# ---- fixed versioned policy, not candidate-controlled
@pytest.mark.parametrize("kw", [{"atol": 1e9}, {"rtol": 1e9},
                                {"min_gain": 0.0}, {"noise_margin": 0.0,
                                 "atol": 0.0}])
def test_candidate_cannot_loosen_policy(kw):
    if kw == {"noise_margin": 0.0, "atol": 0.0}:
        kw = {"atol": 0.0}  # even tightening is not candidate's call
    with pytest.raises(ValueError, match="policy"):
        draft(C, correct=False, gain=0.5, **kw)

def test_policy_in_fingerprint_and_record():
    v = verify_experiment(draft(C, gain=0.2))
    assert v.policy_version == "gas-giant-verification/12"
    assert v.policy_fingerprint == verification_policy_fingerprint()
    d = v.to_dict(include_raw=True)
    d["policy_fingerprint"] = "0" * 64
    with pytest.raises(ValueError):
        VerifiedExperiment.from_dict(d)
    d = v.to_dict(include_raw=True); d["min_gain"] = 0.0
    with pytest.raises(ValueError):
        VerifiedExperiment.from_dict(d)

# ---- workload evidence complete
def test_min_samples_per_arm():
    samples = {"baseline": [100.0, 100.0], "candidate": [150.0, 150.0]}
    v = verify_experiment(draft(C, samples=samples))
    assert v.decision == "revert" and v.measured_gain is None
    assert "minimum" in v.reason and abs(v.diagnostic_gain - 0.5) < 1e-12

@pytest.mark.parametrize("mutate", [
    lambda w, t, r: w.pop("model_sha256"),
    lambda w, t, r: w.update(model_sha256="b" * 64),       # hash disagree
    lambda w, t, r: t.update(candidate="rust-rope"),       # ID mismatch
    lambda w, t, r: t.update(area="kv"),                   # area mismatch
    lambda w, t, r: t.pop("area"),
    lambda w, t, r: r["candidate"].update(reps=99),
    lambda w, t, r: r["candidate"].update(samples_ts=[1.0, 2.0, 3.0]),
    lambda w, t, r: r["candidate"].update(tok_s=999.0),
    lambda w, t, r: r["candidate"]["workload"].update(n_threads=8),
    lambda w, t, r: r["candidate"].update(measurement_id="m-base"),
])
def test_incomplete_workload_evidence_reverts(mutate):
    samples = {"baseline": [100.0] * 3, "candidate": [150.0] * 3}
    w = dict(W); t = {"candidate": C.id, "area": C.area}
    rows = bench_rows(w, samples)
    mutate(w, t, rows)
    # keep row fingerprints self-consistent where workload mutated
    for arm in rows:
        rows[arm]["workload_fingerprint"] = workload_fingerprint(
            rows[arm]["workload"])
    v = verify_experiment(draft(C, workload=w, treatment=t,
                                samples=samples, bench_rows=rows))
    assert v.decision == "revert" and v.measured_gain is None, v.reason
    assert v.diagnostic_gain is not None

def test_no_bench_rows_no_keep():
    v = verify_experiment(draft(C, gain=0.5, bench_rows=None))
    assert v.decision == "revert" and "bench rows" in v.reason

# ---- parser: partial grouping honest, identity fields, dup IDs, bounds
def _row(**kw):
    return {"model_filename": "t.gguf", "model_sha256": "b" * 64,
            "seed": 42, "n_prompt": 128, "n_gen": 64, "n_threads": 4,
            "reps": 3, "avg_ts": 100.0, "stddev_ts": 0.0,
            "samples_ts": [100.0, 100.0, 100.0], **kw}

def test_parser_partial_samples_honest():
    no_samples = _row(); del no_samples["samples_ts"]; del no_samples["stddev_ts"]
    rows = parse_llama_bench(json.dumps([_row(), no_samples]))
    assert len(rows) == 1
    g = rows[0]
    assert g["reps"] == 6 and g["samples_complete"] is False
    assert g["samples_ts"] is None and g["timing_samples"] is None
    assert g["partial_samples_ts"] == [100.0, 100.0, 100.0]

@pytest.mark.parametrize("field,vals", [
    ("cpu_mask", ["0xF", "0xFF"]), ("build_commit", ["abc", "def"]),
    ("build_number", [1, 2]), ("n_parallel", [1, 4]),
    ("backends", [["CPU"], ["CPU", "BLAS"]]),
])
def test_parser_identity_fields_in_fingerprint(field, vals):
    rows = parse_llama_bench(json.dumps([_row(**{field: vals[0]}),
                                         _row(**{field: vals[1]})]))
    assert len(rows) == 2  # never grouped
    if field in ("build_commit", "build_number", "backends"):
        # treatment identity: same workload, different treatment
        assert rows[0]["workload_fingerprint"] == rows[1]["workload_fingerprint"]
        assert rows[0]["treatment_fingerprint"] != rows[1]["treatment_fingerprint"]
    else:
        assert rows[0]["workload_fingerprint"] != rows[1]["workload_fingerprint"]

def test_parser_duplicate_measurement_ids_dropped():
    rows = parse_llama_bench(json.dumps([
        _row(measurement_id="m1"), _row(measurement_id="m1"),
        _row(measurement_id="m2", n_gen=32)]))
    assert [r["n_gen"] for r in rows] == [32]

@pytest.mark.parametrize("bad", [
    {"reps": 100001, "samples_ts": None},
    {"stddev_ts": 1e308},
    {"n_parallel": 0},
    {"cpu_mask": ""},
    {"backends": "CPU"},
])
def test_parser_aggregation_bounds(bad):
    row = _row(**{k: v for k, v in bad.items() if v is not None})
    if bad.get("samples_ts") is None and "samples_ts" in bad:
        del row["samples_ts"]
    rows = parse_llama_bench(json.dumps([row, _row(n_gen=32)]))
    assert [r["n_gen"] for r in rows] == [32]

# ---- bundle hardlink identity + atomic publish
def test_bundle_hardlink_input_identity(tmp_path):
    src = tmp_path / "src"; src.mkdir()
    (src / "test_a.py").write_text("def test_a(): pass")
    out = tmp_path / "b.zip"; out.write_bytes(b"previous bundle")
    os.link(out, src / "alias.bin")  # input IS the output, another name
    with pytest.raises(ValueError, match="identity"):
        build_bundle(out, round_no=5, include=[src], benchmarks={})
    assert out.read_bytes() == b"previous bundle"  # untouched
    (src / "alias.bin").unlink()
    os.link(src / "test_a.py", src / "copy.py")  # duplicate input identity
    with pytest.raises(ValueError, match="identity"):
        build_bundle(out, round_no=5, include=[src], benchmarks={})
    assert out.read_bytes() == b"previous bundle"

def test_bundle_atomic_publish_failure_keeps_prior(tmp_path, monkeypatch):
    src = tmp_path / "src"; src.mkdir()
    (src / "test_a.py").write_text("def test_a(): pass")
    out = tmp_path / "b.zip"
    build_bundle(out, round_no=5, include=[src], benchmarks={})
    prior = out.read_bytes()
    import replicate.gasgiant as gg
    real_replace = os.replace
    monkeypatch.setattr(gg.os, "replace",
                        lambda a, b: (_ for _ in ()).throw(OSError("boom")))
    with pytest.raises(OSError):
        build_bundle(out, round_no=5, include=[src], benchmarks={"x": 1})
    monkeypatch.setattr(gg.os, "replace", real_replace)
    assert out.read_bytes() == prior
    assert not list(tmp_path.glob("*.tmp"))

# ---- binary loader memoryview/dtype/byteorder/shape contradiction
def test_memoryview_contradictions():
    ref = struct.pack("<2f", 0.0, 1.0)
    ok = compare_logits_binary(memoryview(ref), memoryview(bytearray(ref)),
                               shape=[1, 2])
    assert ok["ok"]
    doubles = array.array("d", [0.0, 1.0])  # 16 bytes, f64 format
    r = compare_logits_binary(memoryview(doubles), ref, shape=[1, 2],
                              dtype="f64")
    assert not r["ok"] and "format" in r["reason"]
    ints = array.array("i", [0, 1])
    assert not compare_logits_binary(memoryview(ints), ref,
                                     shape=[1, 2])["ok"]
    with pytest.raises(ValueError):
        ExperimentDraft.from_candidate(
            C, attempt_id="mv1", workload=dict(W),
            treatment={"candidate": C.id, "area": C.area},
            reference_logits=memoryview(doubles), candidate_logits=REF,
            logits_shape=(1, 2), logits_dtype="f64",
            timing_samples={"baseline": [100.0] * 3,
                            "candidate": [120.0] * 3})

def test_loader_dtype_byteorder_shape_contradictions(tmp_path):
    raw = tmp_path / "l.f64"; raw.write_bytes(struct.pack("<2d", 0.0, 1.0))
    with pytest.raises(ValueError, match="suffix"):
        load_logits(raw, shape=(1, 2), dtype="f32")
    with pytest.raises(ValueError, match="suffix"):
        load_logits_binary(raw, (1, 2), dtype="f32")
    p = tmp_path / "l.json"
    p.write_text(json.dumps({"shape": [1, 2], "dtype": "f64",
                             "logits": [0.0, 1.0]}))
    with pytest.raises(ValueError, match="dtype"):
        load_logits(p, dtype="f32")
    p.write_text(json.dumps({"shape": [1, 2], "byte_order": "big",
                             "logits": [0.0, 1.0]}))
    with pytest.raises(ValueError, match="byte_order"):
        load_logits(p, byte_order="little")
