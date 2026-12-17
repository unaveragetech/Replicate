"""Round-3 adversarial tests: expert round-2 REVISE findings."""
import json, struct, zipfile
import pytest
from replicate.gasgiant import (CATALOGUE, Candidate, ExperimentDraft,
    ExperimentLedger, ExperimentRecord, ExperimentState,
    ExperimentVerifier, GasGiantBrain, build_bundle, compare_logits_binary,
    decide, default_bundle_include, parse_llama_bench,
    synthetic_model_spec, treatment_fingerprint, workload_fingerprint)
from gasgiant_helpers import draft as _draft, submit as _submit, REF
from replicate.gguf_tiny import build_gguf_bytes, read_gguf_header, tensor_nbytes

W = {"model": "tiny.gguf", "model_sha256": "a" * 64, "seed": 42,
     "n_prompt": 128, "n_gen": 64, "n_threads": 4, "n_vocab": 2,
     "n_depth": 0, "use_mmap": True, "flash_attn": False,
     "prompt_token_hash": "b" * 64}
T = {"candidate": "build-flags", "area": "build", "flags": ["-O3", "-march=native"],
     "baseline_build_commit": "base0001", "candidate_build_commit": "cand0002",
     "baseline_executable_sha256": "c" * 64,
     "candidate_executable_sha256": "d" * 64}
SAMPLES = {"baseline": [100.0, 100.0, 100.0], "candidate": [120.0, 120.0, 120.0]}

def _rec(**kw):
    kw.setdefault("workload", dict(W)); kw.setdefault("treatment", dict(T))
    if "gain" not in kw and "samples" not in kw:
        kw["samples"] = {k: list(v) for k, v in SAMPLES.items()}
    return ExperimentVerifier().verify(_draft(CATALOGUE[0], **kw))

# ---- canonical ExperimentRecord
def test_record_fingerprints_separate():
    r = _rec()
    assert r.workload_fingerprint == workload_fingerprint(W)
    assert r.treatment_fingerprint == treatment_fingerprint(T)
    r2 = _rec(treatment={"candidate": "build-flags", "flags": ["-O2"]})
    assert r2.workload_fingerprint == r.workload_fingerprint
    assert r2.treatment_fingerprint != r.treatment_fingerprint
    r3 = _rec(workload={**W, "seed": 43})
    assert r3.treatment_fingerprint == r.treatment_fingerprint
    assert r3.workload_fingerprint != r.workload_fingerprint
    # type-tagged: True is not 1, 1 is not 1.0
    assert workload_fingerprint({"a": True}) != workload_fingerprint({"a": 1})
    assert workload_fingerprint({"a": 1}) != workload_fingerprint({"a": 1.0})

def test_record_unique_attempt_ids_and_roundtrip():
    a, b = _rec(), _rec()
    assert a.attempt_id != b.attempt_id
    back = ExperimentRecord.from_dict(a.to_dict())
    assert back.attempt_id == a.attempt_id
    assert back.to_dict()["timing_samples"] == SAMPLES
    assert back.canonical_json() == a.canonical_json()

@pytest.mark.parametrize("mutate", [
    lambda d: d.update(decision="keep", measured_gain=None),
    lambda d: d.update(measured_gain=0.0),
    lambda d: d.update(measured_gain=-0.1),
    lambda d: d.update(measured_gain=10.5),
    lambda d: d.update(decision="maybe"),
    lambda d: d.update(effort=1.5), lambda d: d.update(effort=True),
    lambda d: d.update(gain_kind="vibes"),
    lambda d: d.update(attempt_id=""), lambda d: d.pop("attempt_id"),
    lambda d: d.update(candidate=""), lambda d: d.update(note=3),
    lambda d: d.update(ts=-1), lambda d: d.update(state="draft"),
    lambda d: d.update(timing_samples={"baseline": [], "candidate": [1.0]}),
    lambda d: d.update(timing_samples={"baseline": [0.0], "candidate": [1.0]}),
    lambda d: d.update(workload={}),
    lambda d: d["logits"].update(ok=False),
    lambda d: d["logits"].update(argmax_rows=[[0, 1]]),
    lambda d: d["logits"].update(reference_sha256="xyz"),
    lambda d: d["logits"].update(dtype="bf16"),
])
def test_record_strict_validation(mutate):
    d = _rec().to_dict(); mutate(d)
    with pytest.raises(ValueError):
        ExperimentRecord.from_dict(d)

def test_record_declared_fingerprint_mismatch():
    d = _rec().to_dict(); d["workload_fingerprint"] = "0" * 64
    with pytest.raises(ValueError):
        ExperimentRecord.from_dict(d)
    d = _rec().to_dict(); d["surprise"] = 1
    with pytest.raises(ValueError):
        ExperimentRecord.from_dict(d)

# ---- binary logits
def _blob(vals, fmt="<4f"):
    return struct.pack(fmt, *vals)

def test_binary_logits_reshape_argmax():
    ref = _blob([10.0, 0.0, 1.0, 1.00005])
    cand = _blob([10.0, 0.0, 1.00005, 1.0])  # row 2 flips
    r = compare_logits_binary(ref, cand, shape=[2, 2], atol=1e-3, rtol=0)
    assert not r["ok"] and r["argmax_rows"] == [[0, 0], [1, 0]]
    ok = compare_logits_binary(ref, ref, shape=[2, 2])
    assert ok["ok"] and ok["nbytes"] == 16 and ok["dtype"] == "f32"
    d = ExperimentDraft.from_candidate(
        CATALOGUE[0], attempt_id="bin1", workload=dict(W), treatment=dict(T),
        reference_logits=ref, candidate_logits=ref, logits_shape=(2, 2),
        timing_samples=dict(SAMPLES))
    rec = ExperimentVerifier().verify(d)
    assert rec.logits["argmax_rows"] == ((0, 0), (1, 1))

@pytest.mark.parametrize("ref,cand,kw", [
    (b"\x00" * 12, _blob([1, 2, 3, 4]), {"shape": [2, 2]}),
    (_blob([1, 2, 3, 4]), b"\x00" * 20, {"shape": [2, 2]}),
    ("notbytes", _blob([1, 2, 3, 4]), {"shape": [2, 2]}),
    (_blob([1, 2, 3, float("nan")]), _blob([1, 2, 3, 4]), {"shape": [2, 2]}),
    (_blob([1, 2, 3, 4]), _blob([1, 2, 3, 4]), {"shape": [3, 2]}),
    (_blob([1, 2, 3, 4]), _blob([1, 2, 3, 4]), {"shape": [2, 2], "dtype": "i8"}),
    (_blob([1, 2, 3, 4]), _blob([1, 2, 3, 4]),
     {"shape": [2, 2], "byte_order": "middle"}),
])
def test_binary_logits_byte_validation(ref, cand, kw):
    assert not compare_logits_binary(ref, cand, **kw)["ok"]

def test_binary_logits_f16_big_endian():
    ref = struct.pack(">4e", 1.0, 2.0, 3.0, 4.0)
    r = compare_logits_binary(ref, ref, shape=[4], dtype="f16",
                              byte_order="big")
    assert r["ok"] and r["nbytes"] == 8

# ---- transactional SQLite ledger + model updates only on commit
def test_sqlite_ledger_unique_ids_and_export(tmp_path):
    ledger = ExperimentLedger(tmp_path / "l.db")
    rec = _rec()
    committed = ledger.append(rec)
    assert committed.state is ExperimentState.COMMITTED
    assert ledger.append(rec).attempt_id == rec.attempt_id  # retry idempotent
    with pytest.raises(ValueError):     # same id, different evidence
        ledger.append(_rec(attempt_id=rec.attempt_id, gain=0.3))
    with pytest.raises(ValueError):     # dicts/drafts never commit
        ledger.append({"candidate": "x", "decision": "keep"})
    with pytest.raises(ValueError):
        ledger.append(_draft(CATALOGUE[0]))
    assert len(ledger) == 1
    out = tmp_path / "export.jsonl"
    assert ledger.export_jsonl(out) == 1
    exported = json.loads(out.read_text())
    assert exported["attempt_id"] == rec.attempt_id
    assert exported["state"] == "committed"
    assert exported["timing_samples"] == SAMPLES
    assert exported["workload_fingerprint"] == rec.workload_fingerprint

def test_brain_sqlite_commit_then_learn(tmp_path):
    path = tmp_path / "brain.db"
    brain = GasGiantBrain(path)
    cand = CATALOGUE[0]
    rec = _submit(brain, cand, workload=dict(W), treatment=dict(T),
                  samples=dict(SAMPLES))
    assert rec.state is ExperimentState.COMMITTED
    assert brain.area_attempts[("build", "end_to_end_tok_s")] == 1
    brain2 = GasGiantBrain(path)  # replay committed verified from SQLite
    assert brain2.area_attempts == brain.area_attempts
    assert brain2.export_jsonl(tmp_path / "e.jsonl") == 1
    before = dict(brain.area_attempts)
    with pytest.raises(ValueError):
        _submit(brain, cand, gain=0.9, attempt_id=rec.attempt_id)
    assert brain.area_attempts == before

def test_brain_keep_requires_plausible_gain(tmp_path):
    brain = GasGiantBrain(tmp_path / "l.db")
    for gain in (None, 0.0, -0.2, 10.5, 1e308):
        with pytest.raises(ValueError):
            brain.record(CATALOGUE[0], decision="keep", measured_gain=gain)
    assert brain.area_attempts == {}
    # zero/negative derived gain verifies as revert, never keep
    assert _submit(brain, CATALOGUE[0], gain=0.0).decision == "revert"

# ---- decision/effort admissible domain
@pytest.mark.parametrize("kw", [
    {"expected_gain": 11.0}, {"expected_gain": -1.0}, {"risk": 1.1},
    {"effort": 1.1}, {"effort": -0.1}, {"effort": float("nan")},
    {"effort": True}, {"gain_kind": "nope"}, {"status": "live"},
])
def test_candidate_domain(kw):
    base = dict(id="x", area="build", title="t", mechanism="m",
                expected_gain=0.05, risk=0.1, effort=0.5, verify="v")
    with pytest.raises(ValueError):
        Candidate(**{**base, **kw})

def test_decide_plausible_bounds():
    gate = dict(correctness_ok=True, baseline_workload=W,
                candidate_workload=dict(W))
    assert decide(baseline_tok_s=100, candidate_tok_s=120, **gate)["decision"] == "keep"
    # +2000% is not evidence, it is a bug
    assert decide(baseline_tok_s=100, candidate_tok_s=2100, **gate)["decision"] == "revert"
    assert decide(baseline_tok_s=1e12, candidate_tok_s=1.2e12, **gate)["decision"] == "revert"

# ---- parser: full record, duplicate keys, zero work, bool flash_attn
def _row(**kw):
    return {"model_filename": "t.gguf", "model_sha256": "b" * 64,
            "seed": 42, "n_depth": 128, "use_mmap": True,
            "flash_attn": False, "reps": 3, "n_prompt": 128, "n_gen": 64,
            "n_batch": 512, "n_threads": 4, "avg_ts": 100.0,
            "stddev_ts": 1.0, "samples_ts": [99.0, 100.0, 101.0],
            "build_commit": "abc123", **kw}

def test_parser_preserves_full_record():
    rows = parse_llama_bench(json.dumps([_row()]))
    assert len(rows) == 1
    r = rows[0]
    assert r["model_sha256"] == "b" * 64 and r["seed"] == 42
    assert r["n_depth"] == 128 and r["use_mmap"] is True
    assert r["flash_attn"] is False and r["reps"] == 3
    assert r["samples_ts"] == [99.0, 100.0, 101.0]
    assert r["record"]["build_commit"] == "abc123"  # nothing dropped
    assert r["workload"]["seed"] == 42
    # fingerprint separates seed/mmap/flash/depth/reps/sha
    variants = [_row(seed=43), _row(use_mmap=False), _row(flash_attn=True),
                _row(n_depth=256), _row(),
                _row(model_sha256="c" * 64), _row()]
    grouped = parse_llama_bench(json.dumps(variants))
    assert len(grouped) == 6  # repeated base measurement grouped
    assert max(r["measurement_count"] for r in grouped) == 2

def test_parser_duplicate_keys_reject():
    assert parse_llama_bench(
        '[{"n_prompt":1,"n_prompt":2,"avg_ts":10}]') == []
    assert parse_llama_bench(
        '{"results":[],"results":[]}') == []

@pytest.mark.parametrize("bad", [
    {"n_prompt": 0, "n_gen": 0}, {"flash_attn": "on"},
    {"use_mmap": 0}, {"seed": 1.5},
    {"n_depth": -1}, {"reps": 0}, {"model_sha256": "zz"},
    {"samples_ts": []}, {"samples_ts": [100.0, -1.0]},
    {"n_batch": 0}, {"n_threads": 0},
])
def test_parser_rejects(bad):
    rows = parse_llama_bench(json.dumps([_row(**bad), _row(n_gen=32)]))
    assert [r["n_gen"] for r in rows] == [32]

def test_parser_zero_prompt_positive_gen_ok():
    assert len(parse_llama_bench(json.dumps([_row(n_prompt=0)]))) == 1

# ---- GGUF reader hardening
def _gguf(tmp_path, mutate=None):
    data = bytearray(build_gguf_bytes(synthetic_model_spec()))
    if mutate: mutate(data)
    p = tmp_path / "t.gguf"; p.write_bytes(bytes(data)); return p

def test_gguf_unknown_tensor_type(tmp_path):
    assert tensor_nbytes(8, [32]) == 34
    with pytest.raises(ValueError):
        tensor_nbytes(999, [32])
    with pytest.raises(ValueError):
        tensor_nbytes(8, [33])  # not block-divisible
    head = read_gguf_header(_gguf(tmp_path))
    assert all(t["nbytes"] > 0 for t in head["tensors"])

def test_gguf_duplicate_tensor_name(tmp_path):
    def s(t):
        b = t.encode(); return struct.pack("<Q", len(b)) + b
    body = b""
    for off in (0, 32):
        body += s("dup") + struct.pack("<I", 1) + struct.pack("<Q", 4)
        body += struct.pack("<IQ", 0, off)
    data = struct.pack("<IIQQ", 0x46554747, 3, 2, 0) + body
    data += b"\x00" * ((-len(data)) % 32) + b"\x00" * 64
    p = tmp_path / "t.gguf"; p.write_bytes(data)
    with pytest.raises(ValueError, match="duplicate"):
        read_gguf_header(p)

def test_gguf_overlap_and_alignment(tmp_path):
    # craft minimal GGUF: 2 F32 tensors [4] at same offset -> overlap
    def s(t):
        b = t.encode(); return struct.pack("<Q", len(b)) + b
    body = b""
    for name in ("a", "b"):
        body += s(name) + struct.pack("<I", 1) + struct.pack("<Q", 4)
        body += struct.pack("<IQ", 0, 0)
    header = struct.pack("<IIQQ", 0x46554747, 3, 2, 0)
    data = header + body
    data += b"\x00" * ((-len(data)) % 32) + b"\x00" * 64
    p = tmp_path / "t.gguf"; p.write_bytes(data)
    with pytest.raises(ValueError, match="overlap"):
        read_gguf_header(p)
    # unaligned offset
    body2 = s("a") + struct.pack("<I", 1) + struct.pack("<Q", 4) \
        + struct.pack("<IQ", 0, 4)
    data2 = struct.pack("<IIQQ", 0x46554747, 3, 1, 0) + body2
    data2 += b"\x00" * ((-len(data2)) % 32) + b"\x00" * 64
    p.write_bytes(data2)
    with pytest.raises(ValueError, match="aligned"):
        read_gguf_header(p)
    # unknown type id in file
    body3 = s("a") + struct.pack("<I", 1) + struct.pack("<Q", 4) \
        + struct.pack("<IQ", 999, 0)
    data3 = struct.pack("<IIQQ", 0x46554747, 3, 1, 0) + body3
    data3 += b"\x00" * ((-len(data3)) % 32) + b"\x00" * 64
    p.write_bytes(data3)
    with pytest.raises(ValueError, match="unknown"):
        read_gguf_header(p)

def test_gguf_bad_alignment_metadata(tmp_path):
    data = bytearray(build_gguf_bytes(synthetic_model_spec()))
    idx = data.find(b"general.alignment")
    assert idx > 0
    # value follows key + type u32
    struct.pack_into("<I", data, idx + len(b"general.alignment") + 4, 24)
    p = tmp_path / "t.gguf"; p.write_bytes(bytes(data))
    with pytest.raises(ValueError, match="alignment"):
        read_gguf_header(p)

# ---- bundle: missing tests dir, empty test, case collision
def test_bundle_missing_tests_dir(tmp_path):
    with pytest.raises(FileNotFoundError):
        default_bundle_include(tmp_path)
    (tmp_path / "tests").mkdir()
    with pytest.raises(FileNotFoundError):
        default_bundle_include(tmp_path)

def test_bundle_empty_test_and_case_collision(tmp_path):
    src = tmp_path / "src"; src.mkdir()
    (src / "test_empty.py").write_text("   \n")
    with pytest.raises(ValueError, match="empty test"):
        build_bundle(tmp_path / "b.zip", round_no=3, include=[src],
                     benchmarks={})
    src2 = tmp_path / "src2"; src2.mkdir()
    (src2 / "test_a.py").write_text("def test_a(): pass")
    (src2 / "Data.txt").write_text("x")
    (src2 / "data.txt").write_text("y")
    with pytest.raises(ValueError, match="case-colliding"):
        build_bundle(tmp_path / "b.zip", round_no=3, include=[src2],
                     benchmarks={})
