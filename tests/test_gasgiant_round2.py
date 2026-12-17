"""Round-2 adversarial tests: expert round-1 REVISE findings."""
import json, math, struct, zipfile
import pytest
from replicate.gasgiant import (CATALOGUE, Candidate, GasGiantBrain,
    build_bundle, compare_logits, decide, parse_llama_bench,
    synthetic_model_spec)
from replicate import gg_kernels as K
from replicate.gguf_tiny import build_gguf_bytes, read_gguf_header
from gasgiant_helpers import submit

NAN, INF, HUGE = float("nan"), float("inf"), 10**400
W = {"model": "tiny.gguf", "n_prompt": 128, "n_gen": 64, "n_batch": 512,
     "n_threads": 4, "type_k": "f16", "type_v": "f16", "seed": 1337}
GATE = dict(correctness_ok=True, baseline_tok_s=100.0, candidate_tok_s=120.0,
            baseline_workload=W, candidate_workload=dict(W))

# ---- per-row argmax + scalar/huge/derived-overflow logits
def test_argmax_per_row_not_global():
    ref = [[10.0, 0.0], [1.0, 1.00005]]
    cand = [[10.0, 0.0], [1.00005, 1.0]]  # row 2 flips, global same
    r = compare_logits(ref, cand, atol=1e-3, rtol=0)
    assert not r["ok"] and r["argmax_match"] is False
    assert r["argmax_rows"] == [(0, 0), (1, 0)]
    assert compare_logits(ref, ref)["argmax_rows"] == [(0, 0), (1, 1)]

@pytest.mark.parametrize("ref,cand", [
    (1.0, 1.0), (HUGE, HUGE), ([HUGE], [HUGE]), ([1.0], [HUGE]),
    ([1e308], [-1e308]),  # derived error overflows
])
def test_logits_scalar_huge_overflow(ref, cand):
    assert not compare_logits(ref, cand)["ok"]

def test_logits_huge_tolerance_no_crash():
    assert not compare_logits([1.0], [1.0], atol=HUGE)["ok"]

# ---- gate: workload required, derived overflow, huge ints
@pytest.mark.parametrize("kw", [
    {}, {"baseline_workload": W}, {"candidate_workload": W},
    {"baseline_workload": {}, "candidate_workload": {}},
    {"baseline_workload": "tiny", "candidate_workload": "tiny"},
    {"baseline_workload": {**W, "seed": NAN},
     "candidate_workload": {**W, "seed": NAN}},
    {"baseline_workload": {**W, "seed": HUGE},
     "candidate_workload": {**W, "seed": HUGE}},
    {"baseline_workload": {**W, "n_threads": 8},
     "candidate_workload": W},
    {"baseline_workload": {**W, "seed": True},
     "candidate_workload": {**W, "seed": 1}},  # True is not 1
])
def test_gate_workload_required(kw):
    base = {k: v for k, v in GATE.items() if "workload" not in k}
    assert decide(**base, **kw)["decision"] == "revert"

@pytest.mark.parametrize("kw", [
    {"baseline_tok_s": HUGE}, {"candidate_tok_s": HUGE},
    {"baseline_tok_s": 1e-308, "candidate_tok_s": 1e308},  # gain overflow
    {"baseline_stddev": 1e308, "baseline_tok_s": 1e-308},  # noise overflow
    {"candidate_stddev": HUGE}, {"min_gain": HUGE},
])
def test_gate_derived_overflow(kw):
    assert decide(**{**GATE, **kw})["decision"] == "revert"

def test_gate_keep_still_works():
    assert decide(**GATE)["decision"] == "keep"

# ---- parser: full fingerprint, malformed no-crash, NaN stddev
def _row(**kw):
    return {"model_filename": "t.gguf", "n_prompt": 128, "n_gen": 64,
            "n_batch": 512, "n_ubatch": 512, "n_threads": 4,
            "type_k": "f16", "type_v": "f16", "avg_ts": 100.0,
            "stddev_ts": 1.0, **kw}

def test_parser_fingerprint_distinguishes_workloads():
    rows = parse_llama_bench(json.dumps([
        _row(), _row(),  # exact duplicate dropped
        _row(n_batch=256), _row(n_threads=8), _row(type_k="q8_0"),
        _row(type_v="q8_0"), _row(n_ubatch=128)]))
    assert len(rows) == 6
    assert rows[0]["workload"]["n_batch"] == 512
    assert rows[0]["n_threads"] == 4 and rows[0]["type_k"] == "f16"

@pytest.mark.parametrize("bad", [
    {"avg_ts": HUGE}, {"avg_ts": True}, {"n_prompt": HUGE},
    {"n_prompt": 1.5}, {"n_prompt": True}, {"n_threads": "4"},
    {"n_batch": [512]}, {"type_k": {"x": 1}}, {"model_filename": ["t"]},
    {"stddev_ts": NAN}, {"stddev_ts": INF}, {"stddev_ts": -1},
    {"stddev_ts": "1"}, {"n_gen": -1},
])
def test_parser_malformed_rows_dropped(bad):
    text = json.dumps([_row(**bad), _row(avg_ts=50.0, n_gen=32)])
    rows = parse_llama_bench(text)  # must not raise
    assert [r["tok_s"] for r in rows] == [50.0]

def test_parser_nan_stddev_literal():
    assert parse_llama_bench(
        '[{"n_prompt":1,"avg_ts":10,"stddev_ts":NaN}]') == []

# ---- brain: negative-penalty monotonic, canonical dedup, isolation
def _cand(gain):
    return Candidate("build-flags", "build", "t", "m", gain, 0.1, 0.15, "v")

def test_negative_posterior_failure_penalty_monotonic(tmp_path):
    scores = []
    for fails in range(4):
        brain = GasGiantBrain(tmp_path / f"l{fails}.jsonl")
        for i in range(fails):
            submit(brain, _cand(-0.5), gain=-0.5 - i * 0.01, note=str(i))
        # keep now requires a positive measured gain (round 3 shared
        # admissible domain); small positive keep, posterior stays low
        submit(brain, _cand(-0.5), gain=0.01, note="keep")
        scores.append(brain.score(_cand(-0.5)))
    assert scores == sorted(scores, reverse=True)
    assert len(set(scores)) == len(scores)  # strictly decreasing

def test_ledger_canonical_dedup_and_atomic_notes(tmp_path):
    path = tmp_path / "l.jsonl"
    rec = {"area": "build", "decision": "revert", "measured_gain": -0.1,
           "gain_kind": "end_to_end_tok_s", "note": "n"}
    shuffled = dict(reversed(list(rec.items())))
    path.write_text(json.dumps(rec) + "\n" + json.dumps(shuffled) + "\n"
                    + json.dumps({**rec, "measured_gain": -0.100000}) + "\n")
    brain = GasGiantBrain(path)
    # legacy unverified lines never teach (round 4)
    assert brain.area_attempts == {}
    with pytest.raises(ValueError):
        brain.record(CATALOGUE[0], decision="keep", note=123)
    with pytest.raises(ValueError):
        brain.record(CATALOGUE[0], decision="keep", measured_gain=HUGE)
    with pytest.raises(ValueError):
        brain.record(CATALOGUE[0], decision="keep", measured_gain=1e308)

def test_cross_metric_isolation(tmp_path):
    brain = GasGiantBrain(tmp_path / "l.jsonl")
    tooling = Candidate("t", "build", "t", "m", 0.05, 0.1, 0.5, "v",
                        gain_kind="tooling_wall_time")
    submit(brain, tooling, gain=-0.9)
    # round 7: unknown candidate has no ranking effect at all
    assert brain.fail_rate("build", "end_to_end_tok_s") == 0.0
    assert brain.fail_rate("build", "tooling_wall_time") == 0.0
    assert brain.score(_cand(0.05)) == GasGiantBrain(
        tmp_path / "empty.jsonl").score(_cand(0.05))

# ---- bundle: duplicate manifest, missing tests
def test_bundle_reserved_and_missing_tests(tmp_path):
    src = tmp_path / "src"; src.mkdir()
    (src / "MANIFEST.json").write_text("{}")
    (src / "test_a.py").write_text("def test_a(): pass")
    with pytest.raises(ValueError):
        build_bundle(tmp_path / "b.zip", round_no=2, include=[src],
                     benchmarks={})
    src2 = tmp_path / "src2"; src2.mkdir()
    (src2 / "a.txt").write_text("hi")
    with pytest.raises(ValueError):  # no tests
        build_bundle(tmp_path / "b.zip", round_no=2, include=[src2],
                     benchmarks={})
    with pytest.raises(ValueError):  # empty include
        build_bundle(tmp_path / "b.zip", round_no=2, include=[],
                     benchmarks={})
    m = build_bundle(tmp_path / "b.zip", round_no=2, include=[src2],
                     benchmarks={}, require_tests=False)
    assert m["round"] == 2

# ---- GGUF: dtype honesty, aligned offsets, truncation
def test_gguf_dtype_and_alignment(tmp_path):
    spec = synthetic_model_spec()
    assert spec["dtype"] == "f32"
    with pytest.raises(ValueError):
        build_gguf_bytes({**spec, "dtype": "f16"})
    data = build_gguf_bytes(spec)
    p = tmp_path / "t.gguf"; p.write_bytes(data)
    head = read_gguf_header(p)
    assert all(t["offset"] % 32 == 0 for t in head["tensors"])
    assert head["data_start_aligned"] % 32 == 0

@pytest.mark.parametrize("cut", [0, 10, 23, 24, 100, 1000])
def test_gguf_truncation_raises_valueerror(tmp_path, cut):
    data = build_gguf_bytes(synthetic_model_spec())
    p = tmp_path / "t.gguf"; p.write_bytes(data[:cut])
    with pytest.raises(ValueError):
        read_gguf_header(p)

def test_gguf_truncated_tensor_data(tmp_path):
    data = build_gguf_bytes(synthetic_model_spec())
    p = tmp_path / "t.gguf"; p.write_bytes(data[:-10])
    with pytest.raises(ValueError):
        read_gguf_header(p)

def test_gguf_bad_magic_and_version(tmp_path):
    data = bytearray(build_gguf_bytes(synthetic_model_spec()))
    data[0] ^= 0xFF
    p = tmp_path / "t.gguf"; p.write_bytes(bytes(data))
    with pytest.raises(ValueError):
        read_gguf_header(p)
    data = bytearray(build_gguf_bytes(synthetic_model_spec()))
    struct.pack_into("<I", data, 4, 99)
    p.write_bytes(bytes(data))
    with pytest.raises(ValueError):
        read_gguf_header(p)

# ---- dequant validation + explicit f32
@pytest.mark.parametrize("scales,quants", [
    ([1.0], [128] + [0] * 31), ([1.0], [-129] + [0] * 31),
    ([1.0], [True] + [0] * 31), ([1.0], [1.0] + [0] * 31),
    ([1.0], ["1"] + [0] * 31), (["1"], [0] * 32),
    ([HUGE], [0] * 32), ("x", [0] * 32), ([1.0], "x" * 32),
    (None, [0] * 32), ([1.0], None),
])
def test_dequant_q8_validation(scales, quants):
    with pytest.raises(ValueError):
        K.dequant_q8_0_ref(scales, quants)

@pytest.mark.parametrize("scales,packed", [
    ([1.0], [True] * 16), ([1.0], [1.0] * 16), ([1.0], [-1] * 16),
    ([HUGE], [0] * 16), ([1.0], "x" * 16), (None, [0] * 16),
])
def test_dequant_q4_validation(scales, packed):
    with pytest.raises(ValueError):
        K.dequant_q4_0_ref(scales, packed)

def test_dequant_explicit_f32():
    # scale 0.1 is stored f16 upstream; output is f32(quant*f32(f16(0.1)))
    out = K.dequant_q8_0_ref([0.1], [127] + [0] * 31)
    assert out[0] == struct.unpack("<f", struct.pack(
        "<f", 127 * struct.unpack("<e", struct.pack("<e", 0.1))[0]))[0]
    assert K.dequant_q4_0_ref([0.5], bytes([0x88] * 16)) == [0.0] * 32
    twin = K.copperhead_kernels()["dequant_q8_0"]
    assert twin([0.1], [127] + [0] * 31) == out
    with pytest.raises(ValueError):
        twin([1.0], [999] + [0] * 31)
