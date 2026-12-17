"""Round-4 adversarial tests: expert round-3 REVISE findings.

Pipeline: ExperimentDraft (evidence only) -> independent verifier
derives decision/gain -> immutable VerifiedExperiment -> SQLite ->
brain learns only verified committed. Plus export/legacy/parser/
GGUF/bundle hardening.
"""
import dataclasses, json, struct, zipfile
import pytest
from replicate.gasgiant import (CATALOGUE, ExperimentDraft, ExperimentLedger,
    ExperimentRecord, ExperimentState, ExperimentVerifier, GasGiantBrain,
    VerifiedExperiment, build_bundle, decide, default_bundle_include,
    parse_llama_bench, verify_experiment, workload_fingerprint)
from replicate.gguf_tiny import read_gguf_header, tensor_nbytes
from replicate.logits_harness import evaluate, load_logits
from gasgiant_helpers import W, REF, FLIPPED, draft, submit

C = CATALOGUE[0]

# ---- draft -> verifier -> verified -> committed -> learn
def test_pipeline_states_and_derived_outcome(tmp_path):
    d = draft(C, gain=0.2, attempt_id="a1")
    assert d.state is ExperimentState.DRAFT
    assert not hasattr(d, "decision") and not hasattr(d, "measured_gain")
    with pytest.raises(TypeError):  # contradictory keep cannot be stated
        draft(C, decision="keep")
    v = verify_experiment(d)
    assert v.state is ExperimentState.VERIFIED
    assert v.decision == "keep" and abs(v.measured_gain - 0.2) < 1e-12
    assert v.attempt_id == "a1"
    brain = GasGiantBrain(tmp_path / "b.db")
    with pytest.raises(ValueError):  # verified but not committed: no learn
        brain.learn(v)
    assert brain.area_attempts == {}
    committed = brain.submit(d)
    assert committed.state is ExperimentState.COMMITTED
    assert brain.area_attempts[(C.area, C.gain_kind)] == 1
    # retry same attempt/evidence: idempotent, learns once
    again = brain.submit(draft(C, gain=0.2, attempt_id="a1"))
    assert again.attempt_id == "a1"
    assert brain.area_attempts[(C.area, C.gain_kind)] == 1
    brain2 = GasGiantBrain(tmp_path / "b.db")
    assert brain2.area_attempts == brain.area_attempts

@pytest.mark.parametrize("kw,decision", [
    ({"gain": 0.2, "correct": False}, "revert"),   # logits veto beats gain
    ({"gain": 0.0}, "revert"),                      # zero gain never keeps
    ({"gain": -0.5}, "revert"),
    ({"gain": 0.005}, "revert"),                    # below threshold
    ({"gain": 0.2}, "keep"),
])
def test_verifier_derives_decision(kw, decision):
    assert verify_experiment(draft(C, **kw)).decision == decision

def test_verifier_vocab_mismatch_reverts():
    v = verify_experiment(draft(C, gain=0.5, workload={**W, "n_vocab": 1024}))
    assert v.decision == "revert" and "vocab" in v.reason
    v = verify_experiment(draft(C, gain=0.5,
                                workload={k: v for k, v in W.items()
                                          if k != "n_vocab"}))
    assert v.decision == "revert"

def test_verified_immutable_and_fingerprints():
    v = verify_experiment(draft(C, attempt_id="im1"))
    with pytest.raises(dataclasses.FrozenInstanceError):
        v.decision = "revert"
    with pytest.raises(TypeError):
        v.workload["seed"] = 99
    with pytest.raises(TypeError):
        v.timing_samples["baseline"] = (1.0,)
    assert v.workload_fingerprint == workload_fingerprint(W)
    # mutating the source dict after drafting cannot move fingerprints
    w = dict(W); d = draft(C, workload=w); w["seed"] = 999
    assert verify_experiment(d).workload_fingerprint == workload_fingerprint(W)

def test_verified_direct_construction_rejected():
    v = verify_experiment(draft(C))
    with pytest.raises(ValueError):
        VerifiedExperiment(**{k: getattr(v, k) for k in
                              ("candidate", "area", "attempt_id", "workload",
                               "treatment", "logits", "timing_samples",
                               "decision", "measured_gain", "reason", "state",
                               "workload_fingerprint", "treatment_fingerprint",
                               "evidence_fingerprint", "baseline_tok_s",
                               "candidate_tok_s", "baseline_stddev",
                               "candidate_stddev", "ts")})

@pytest.mark.parametrize("mutate", [
    lambda d: d.update(decision="keep", measured_gain=0.9),
    lambda d: d.update(decision="revert"),  # evidence says keep
    lambda d: d.pop("attempt_id"),
    lambda d: d.update(attempt_id=""),
    lambda d: d.update(state="draft"),
    lambda d: d.update(workload_fingerprint="0" * 64),
    lambda d: d.update(evidence_fingerprint="0" * 64),
    lambda d: d["logits"].update(ok=False),
    lambda d: d["logits"].update(argmax_match=False),
    lambda d: d["logits"].pop("reference_sha256"),
    lambda d: d["workload"].update(n_vocab=999),
    lambda d: d.update(timing_samples={"baseline": [100.0],
                                       "candidate": [100.0]}),
    lambda d: d.update(baseline_tok_s=1.0),
    lambda d: d.update(reason="because I said so"),
])
def test_contradictory_record_rejected(mutate):
    d = verify_experiment(draft(C, gain=0.2)).to_dict()
    # fingerprints must be recomputed for workload mutation to isolate
    mutate(d)
    if d["workload"].get("n_vocab") == 999:
        d["workload_fingerprint"] = workload_fingerprint(d["workload"])
    with pytest.raises(ValueError):
        ExperimentRecord.from_dict(d)

def test_ledger_only_verified_and_retry_timestamp(tmp_path):
    ledger = ExperimentLedger(tmp_path / "l.db")
    with pytest.raises(ValueError):
        ledger.append(draft(C))
    with pytest.raises(ValueError):
        ledger.append({"decision": "keep", "measured_gain": 0.2})
    v = verify_experiment(draft(C, attempt_id="r1"), ts=1000.0)
    committed = ledger.append(v)
    # retry verified later (different ts), same evidence: idempotent
    v2 = verify_experiment(draft(C, attempt_id="r1"), ts=2000.0)
    again = ledger.append(v2)
    assert again.ts == committed.ts == 1000.0
    assert len(ledger) == 1
    with pytest.raises(ValueError):
        ledger.append(verify_experiment(draft(C, attempt_id="r1", gain=0.3)))

def test_brain_learns_only_committed_sqlite(tmp_path):
    path = tmp_path / "b.db"
    brain = GasGiantBrain(path)
    submit(brain, C, gain=0.2, attempt_id="s1")
    # tamper DB row into contradictory keep: replay must not learn it
    import sqlite3
    con = sqlite3.connect(path)
    (canon,) = con.execute("SELECT canonical_json FROM experiment_records").fetchone()
    d = json.loads(canon); d["measured_gain"] = 9.0
    con.execute("UPDATE experiment_records SET canonical_json=?",
                (json.dumps(d),)); con.commit(); con.close()
    with pytest.raises(ValueError):
        GasGiantBrain(path)

# ---- export cannot overwrite DB/input
def test_export_cannot_overwrite_db_or_input(tmp_path):
    brain = GasGiantBrain(tmp_path / "b.db")
    submit(brain, C, gain=0.2)
    with pytest.raises(ValueError):
        brain.export_jsonl(tmp_path / "b.db")
    with pytest.raises(ValueError):
        ExperimentLedger(tmp_path / "b.db").export_jsonl(tmp_path / "b.db")
    legacy = GasGiantBrain(tmp_path / "l.jsonl")
    submit(legacy, C, gain=0.2)
    with pytest.raises(ValueError):
        legacy.export_jsonl(tmp_path / "l.jsonl")
    # symlink to the DB is still the DB
    link = tmp_path / "link.jsonl"; link.symlink_to(tmp_path / "b.db")
    with pytest.raises(ValueError):
        brain.export_jsonl(link)
    assert brain.export_jsonl(tmp_path / "ok.jsonl") == 1

# ---- legacy JSONL: missing newline, retry timestamp idempotent
def test_legacy_jsonl_missing_newline_and_retry(tmp_path):
    path = tmp_path / "l.jsonl"
    path.write_text('{"legacy": true}')  # no trailing newline
    brain = GasGiantBrain(path)
    committed = submit(brain, C, gain=0.2, attempt_id="j1")
    lines = path.read_text().splitlines()
    assert json.loads(lines[0]) == {"legacy": True}
    assert json.loads(lines[1])["attempt_id"] == "j1"
    # retry same attempt/evidence (new ts): no second line, no double learn
    again = submit(brain, C, gain=0.2, attempt_id="j1")
    assert again.ts == committed.ts
    assert len(path.read_text().splitlines()) == 2
    assert brain.area_attempts[(C.area, C.gain_kind)] == 1
    brain2 = GasGiantBrain(path)  # legacy line ignored, verified learned
    assert brain2.area_attempts == brain.area_attempts
    with pytest.raises(ValueError):
        submit(brain, C, gain=0.3, attempt_id="j1")

# ---- gate zero-gain + recursive descriptor
def test_gate_zero_gain_and_recursive():
    w = {"model": "t", "n_vocab": 2}
    base = dict(correctness_ok=True, baseline_workload=w,
                candidate_workload=dict(w), min_gain=0.0, noise_margin=0.0)
    assert decide(baseline_tok_s=100, candidate_tok_s=100,
                  **base)["decision"] == "revert"
    assert decide(baseline_tok_s=100, candidate_tok_s=100.1,
                  **base)["decision"] == "keep"
    rec = {"model": "t"}; rec["self"] = rec
    assert decide(correctness_ok=True, baseline_tok_s=100,
                  candidate_tok_s=200, baseline_workload=rec,
                  candidate_workload=rec)["decision"] == "revert"
    deep = cur = {}
    for _ in range(100):
        cur["x"] = {}; cur = cur["x"]
    with pytest.raises(ValueError):
        workload_fingerprint(deep)
    with pytest.raises(ValueError):
        draft(C, workload=rec)

# ---- harness flat loader removed
def test_harness_no_flat_bypass(tmp_path):
    p = tmp_path / "l.json"; p.write_text("[1.0, 2.0, 3.0, 4.0]")
    with pytest.raises(ValueError):
        load_logits(p)
    p.write_text('{"shape": [2, 2], "logits": [1, 2, 3, 4]}')
    assert load_logits(p) == [[1.0, 2.0], [3.0, 4.0]]
    with pytest.raises(ValueError):  # declared shape contradicts count
        p.write_text('{"shape": [3, 2], "logits": [1, 2, 3, 4]}')
        load_logits(p)
    raw = tmp_path / "l.f32"; raw.write_bytes(struct.pack("<4f", 1, 2, 3, 4))
    with pytest.raises(ValueError):
        load_logits(raw)
    assert load_logits(raw, shape=(2, 2))[1] == [3.0, 4.0]
    out = evaluate(candidate="x", area="build", attempt_id="e1",
                   workload=dict(W), treatment={"candidate": "x"},
                   reference_logits=REF, candidate_logits=FLIPPED,
                   logits_shape=(1, 2),
                   timing_samples={"baseline": [100.0],
                                   "candidate": [200.0]})
    assert out["decision"] == "revert" and out["state"] == "verified"

# ---- parser grouping + contradictions + inf unknown
def _row(**kw):
    return {"model_filename": "t.gguf", "model_sha256": "b" * 64,
            "seed": 42, "n_prompt": 128, "n_gen": 64, "n_threads": 4,
            "reps": 2, "avg_ts": 100.0, "stddev_ts": 0.0,
            "samples_ts": [100.0, 100.0], **kw}

def test_parser_repeated_measurements_grouped():
    rows = parse_llama_bench(json.dumps([
        _row(), _row(avg_ts=110.0, samples_ts=[110.0, 110.0]),
        _row(n_threads=8)]))
    assert len(rows) == 2
    g = rows[0]
    assert g["measurement_count"] == 2 and g["reps"] == 4
    assert g["samples_ts"] == [100.0, 100.0, 110.0, 110.0]
    assert g["tok_s"] == 105.0 and len(g["records"]) == 2

@pytest.mark.parametrize("bad", [
    {"avg_ts": 120.0},                                   # avg vs samples
    {"stddev_ts": 50.0},                                 # stddev vs samples
    {"reps": 3},                                         # reps vs samples
    {"reps": 2, "n_reps": 5},                            # reps alias clash
    {"model_sha": "c" * 64},                             # hash alias clash
    {"use_mmap": True, "mmap": False},                   # mmap alias clash
    {"unknown_field": float("inf")},                     # inf unknown field
    {"unknown_field": {"nested": [float("nan")]}},
    {"unknown_field": 10 ** 30},
])
def test_parser_contradictions_rejected(bad):
    text = json.dumps([_row(**bad), _row(n_gen=32)])
    rows = parse_llama_bench(text)
    assert [r["n_gen"] for r in rows] == [32]
    # literal Infinity in an unknown field poisons only its row
    text = ('[{"n_prompt":1,"avg_ts":10,"mystery":Infinity},'
            + json.dumps(_row()) + ']')
    assert len(parse_llama_bench(text)) == 1
    text = '[{"n_prompt":1,"avg_ts":1e999}]'
    assert parse_llama_bench(text) == []

# ---- GGUF quantized row alignment / empty unknown / signed alignment
def test_gguf_quantized_first_dim_alignment():
    assert tensor_nbytes(8, [32, 2]) == 68       # Q8_0 rows of 32
    with pytest.raises(ValueError):
        tensor_nbytes(8, [16, 2])                # total divides, row doesn't
    with pytest.raises(ValueError):
        tensor_nbytes(10, [128, 2])              # Q2_K block 256
    assert tensor_nbytes(10, [256, 2]) == 168
    for dims in ([], [0], [True], [32.0], [-32]):
        with pytest.raises(ValueError):
            tensor_nbytes(8, dims)

def _gguf_bytes(metadata, tensors=b"", n_tensors=0):
    def s(t):
        b = t.encode(); return struct.pack("<Q", len(b)) + b
    body = b"".join(metadata)
    data = struct.pack("<IIQQ", 0x46554747, 3, n_tensors,
                       len(metadata)) + body + tensors
    return data + b"\x00" * ((-len(data)) % 32) + b"\x00" * 128

def _kv(key, mtype, payload):
    b = key.encode()
    return struct.pack("<Q", len(b)) + b + struct.pack("<I", mtype) + payload

def test_gguf_empty_unknown_type_and_signed_alignment(tmp_path):
    p = tmp_path / "t.gguf"
    # empty array of unknown element type 999
    p.write_bytes(_gguf_bytes([_kv("x", 9, struct.pack("<IQ", 999, 0))]))
    with pytest.raises(ValueError, match="unknown"):
        read_gguf_header(p)
    # alignment as i32 (signed) with plausible value 32
    p.write_bytes(_gguf_bytes([_kv("general.alignment", 5,
                                   struct.pack("<i", 32))]))
    with pytest.raises(ValueError, match="alignment"):
        read_gguf_header(p)
    # alignment as i64
    p.write_bytes(_gguf_bytes([_kv("general.alignment", 11,
                                   struct.pack("<q", 32))]))
    with pytest.raises(ValueError, match="alignment"):
        read_gguf_header(p)
    # alignment as u32 is fine
    p.write_bytes(_gguf_bytes([_kv("general.alignment", 4,
                                   struct.pack("<I", 32))]))
    assert read_gguf_header(p)["alignment"] == 32

# ---- bundle missing source / output overwrite input
def test_bundle_missing_source_and_overwrite(tmp_path):
    src = tmp_path / "src"; src.mkdir()
    (src / "test_a.py").write_text("def test_a(): pass")
    with pytest.raises(FileNotFoundError):
        build_bundle(tmp_path / "b.zip", round_no=4,
                     include=[src, tmp_path / "missing"], benchmarks={})
    with pytest.raises(ValueError):  # output == included file
        build_bundle(src / "test_a.py", round_no=4, include=[src],
                     benchmarks={})
    with pytest.raises(ValueError):  # output inside included dir
        build_bundle(src / "b.zip", round_no=4, include=[src],
                     benchmarks={})
    f = tmp_path / "input.txt"; f.write_text("x")
    with pytest.raises(ValueError):
        build_bundle(f, round_no=4, include=[f, src], benchmarks={})
    assert f.read_text() == "x"  # input untouched
    # default include: missing source tree raises, never silently omits
    root = tmp_path / "root"; (root / "tests").mkdir(parents=True)
    (root / "tests" / "test_a.py").write_text("def test_a(): pass")
    with pytest.raises(FileNotFoundError):
        default_bundle_include(root)
