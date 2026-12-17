import json, math, random, struct, zipfile
import pytest
from replicate.gasgiant import (CATALOGUE, REJECTED, GasGiantBrain,
    build_bundle, compare_logits, decide, default_bundle_include,
    parse_llama_bench, synthetic_model_spec)
from replicate import gg_kernels as K
from replicate.gguf_tiny import build_gguf_bytes, read_gguf_header, write_tiny_gguf
from replicate.logits_harness import evaluate, load_logits
from gasgiant_helpers import submit, W as HW, REF

NAN, INF = float("nan"), float("inf")

# ---- compare_logits
@pytest.mark.parametrize("ref,cand", [
    ([], []), ([1.0], []), ([NAN], [NAN]), ([1.0], [NAN]), ([INF], [INF]),
    ([1.0], [-INF]), ([True], [1.0]), (["1"], [1.0]), (None, [1.0]),
    ([1.0], None), ([[1.0, 2.0]], [[1.0], [2.0]]), ([[1.0], [2.0, 3.0]],
    [[1.0], [2.0, 3.0]]), ("abc", "abc"),
])
def test_compare_logits_rejects(ref, cand):
    assert not compare_logits(ref, cand)["ok"]

@pytest.mark.parametrize("kw", [{"atol": -1}, {"atol": NAN}, {"rtol": INF},
                                {"atol": True}, {"require_argmax": 1}])
def test_compare_logits_bad_tolerance(kw):
    assert not compare_logits([1.0], [1.0], **kw)["ok"]

def test_compare_logits_argmax_policy():
    # within tolerance but argmax flips -> different token -> fail
    r = compare_logits([1.0, 1.00005], [1.00005, 1.0], atol=1e-3, rtol=0)
    assert not r["ok"] and r["argmax_match"] is False
    r2 = compare_logits([1.0, 1.00005], [1.00005, 1.0], atol=1e-3, rtol=0,
                        require_argmax=False)
    assert r2["ok"]
    assert compare_logits([[1.0, 2.0]], [[1.0, 2.0]])["shape"] == (1, 2)

# ---- decide
@pytest.mark.parametrize("kw", [
    {"correctness_ok": 1}, {"correctness_ok": "yes"},
    {"baseline_tok_s": NAN}, {"baseline_tok_s": INF}, {"baseline_tok_s": 0},
    {"candidate_tok_s": -5}, {"candidate_tok_s": "110"},
    {"candidate_tok_s": True}, {"min_gain": -0.1}, {"min_gain": NAN},
    {"min_gain": 2}, {"noise_margin": -1}, {"noise_margin": INF},
])
def test_decide_rejects_malformed(kw):
    w = {"model": "tiny", "n_gen": 64}
    base = {"correctness_ok": True, "baseline_tok_s": 100.0,
            "candidate_tok_s": 200.0, "baseline_workload": w,
            "candidate_workload": dict(w)}
    assert decide(**{**base, **kw})["decision"] == "revert"

def test_decide_workload_and_noise():
    w = {"model": "tiny", "n_gen": 64}
    assert decide(correctness_ok=True, baseline_tok_s=100, candidate_tok_s=120,
                  baseline_workload=w, candidate_workload={**w, "n_gen": 32}
                  )["decision"] == "revert"
    assert decide(correctness_ok=True, baseline_tok_s=100, candidate_tok_s=120,
                  baseline_workload=w)["decision"] == "revert"
    # +2% gain inside noise margin / stddev -> revert
    assert decide(correctness_ok=True, baseline_tok_s=100, candidate_tok_s=102,
                  noise_margin=0.02, baseline_workload=w,
                  candidate_workload=w)["decision"] == "revert"
    assert decide(correctness_ok=True, baseline_tok_s=100, candidate_tok_s=102,
                  baseline_stddev=2.0, candidate_stddev=2.0,
                  baseline_workload=w, candidate_workload=w
                  )["decision"] == "revert"
    assert decide(correctness_ok=True, baseline_tok_s=100, candidate_tok_s=120,
                  baseline_workload=w, candidate_workload=dict(w)
                  )["decision"] == "keep"

# ---- brain: bounded fail_rate, attempts, gain kinds, corrupt ledger
def test_brain_attempts_and_gain_kinds(tmp_path):
    brain = GasGiantBrain(tmp_path / "l.jsonl")
    c = CATALOGUE[0]
    submit(brain, c, gain=-0.1)
    submit(brain, c, gain=0.2)
    assert brain.area_attempts[(c.area, c.gain_kind)] == 2
    assert brain.fail_rate(c.area) == 0.5
    # tooling gain must not pollute tok/s posterior
    tooling = [x for x in CATALOGUE if x.gain_kind == "tooling_wall_time"][0]
    submit(brain, tooling, gain=5.0)
    assert (tooling.area, "end_to_end_tok_s") not in brain.area_gain
    # asserted outcomes are not accepted at all (round 4)
    with pytest.raises(ValueError):
        brain.record(c, decision="keep", measured_gain=NAN)
    with pytest.raises(ValueError):
        brain.record(c, decision="maybe")

def test_brain_corrupt_ledger(tmp_path):
    path = tmp_path / "l.jsonl"
    good = json.dumps({"area": "build", "decision": "revert",
                       "measured_gain": -0.1, "gain_kind": "end_to_end_tok_s"})
    path.write_text("\n".join([
        "null", "not json", '{"area": "build", "decision": "revert",'
        ' "measured_gain": NaN}', good, good,  # duplicate counted once
        '{"area": null, "decision": "keep"}', ""]))
    brain = GasGiantBrain(path)
    # legacy unverified JSONL never teaches (round 4)
    assert brain.area_attempts == {}
    assert brain.fail_rate("build") == 0.0
    assert 0.0 <= brain.fail_rate("nope") <= 1.0

def test_catalogue_expert_order_and_rejected():
    brain = GasGiantBrain.__new__(GasGiantBrain)
    brain.area_gain, brain.area_fail, brain.area_attempts = {}, {}, {}
    ranked = [c.id for _, c in brain.rank()]
    assert ranked[0] == "build-flags"
    assert ranked.index("sampling-topk") < ranked.index("rust-softmax")
    assert ranked[-1] == "py-gguf-quant-audit"
    assert {r["id"] for r in REJECTED} >= {"list-rmsnorm", "list-softmax"}

# ---- parser robustness
def test_parse_llama_bench_robust():
    text = json.dumps([
        {"model_filename": "t.gguf", "n_prompt": 128, "n_gen": 0,
         "avg_ts": 100.0, "stddev_ts": 1.0},
        {"model_filename": "t.gguf", "n_prompt": 128, "n_gen": 0,
         "avg_ts": 999.0},  # repeated measurement: grouped, not dropped
        {"avg_ts": None, "n_prompt": 1}, {"avg_ts": "fast", "n_prompt": 1},
        {"n_prompt": 1}, None, 42,
        {"model_filename": "t.gguf", "n_prompt": 0, "n_gen": 64,
         "avg_ts": 50.0, "stddev_ts": None}])
    rows = parse_llama_bench(text)
    assert [r["tok_s"] for r in rows] == [549.5, 50.0]
    assert rows[0]["measurement_count"] == 2
    assert parse_llama_bench('[{"avg_ts": NaN, "n_prompt": 1}]') == []
    assert parse_llama_bench('[{"avg_ts": Infinity, "n_prompt": 1}]') == []
    assert parse_llama_bench(None) == [] and parse_llama_bench("") == []
    assert parse_llama_bench('{"results": null}') == []

# ---- bundle robustness + manifest coverage
def test_bundle_strict_and_manifest_covers_all(tmp_path):
    src = tmp_path / "src"; src.mkdir(); (src / "a.txt").write_text("hi")
    (src / "test_a.py").write_text("def test_a(): pass")
    out = tmp_path / "b.zip"
    m = build_bundle(out, round_no=1, include=[src],
                     benchmarks={"tok_s": 1.0}, notes="n")
    with zipfile.ZipFile(out) as z:
        names = set(z.namelist())
        man = json.loads(z.read("MANIFEST.json"))
    assert names - {"MANIFEST.json"} == set(man["files"])
    assert {"EXPERT-PROMPT.txt", "NOTES.md", "benchmarks.json"} <= set(man["files"])
    with pytest.raises(FileNotFoundError):
        build_bundle(out, round_no=1, include=[tmp_path / "missing"],
                     benchmarks={})
    with pytest.raises(ValueError):  # duplicate arc name
        build_bundle(out, round_no=1, include=[src / "a.txt", src / "a.txt"],
                     benchmarks={})
    with pytest.raises(ValueError):  # NaN benchmarks
        build_bundle(out, round_no=1, include=[src], benchmarks={"x": NAN})
    with pytest.raises(ValueError):
        build_bundle(out, round_no=-1, include=[src], benchmarks={})
    with pytest.raises(ValueError):
        build_bundle(out, round_no=True, include=[src], benchmarks={})

def test_default_bundle_include_has_all_tests():
    inc = default_bundle_include()
    assert any(i.endswith("tests") for i in inc)
    assert any(i.endswith("replicate") for i in inc)

# ---- Q8_0 upstream-exact
def test_q8_zero_block_and_half_away():
    scales, quants = K.quantize_q8_0_ref([0.0] * 32)
    assert scales == [0.0] and quants == [0] * 32
    x = [127.0, 0.5, -0.5, 2.5, -2.5, 1.5, -1.5] + [0.0] * 25
    _, q = K.quantize_q8_0_ref(x)  # scale 1: roundf away, not banker's
    assert q[:7] == [127, 1, -1, 3, -3, 2, -2]

@pytest.mark.parametrize("fn,args", [
    (K.quantize_q8_0_ref, ([1.0] * 33,)), (K.quantize_q8_0_ref, ([NAN] * 32,)),
    (K.quantize_q8_0_ref, ([INF] * 32,)),
    (K.dequant_q8_0_ref, ([1.0], [0] * 31)),
    (K.dequant_q4_0_ref, ([1.0], [0] * 15)),
    (K.dequant_q4_0_ref, ([1.0], [256] * 16)),
    (K.dequant_q4_0_ref, ([NAN], [0] * 16)),
])
def test_kernel_trailing_and_bad_input(fn, args):
    with pytest.raises(ValueError):
        fn(*args)

def test_q8_copperhead_twin_matches_ref():
    random.seed(3)
    x = [random.gauss(0, 2) for _ in range(320)] + [0.0] * 32
    twin = K.copperhead_tooling_kernels()["quantize_q8_0"]
    assert twin(x) == K.quantize_q8_0_ref(x)
    with pytest.raises(ValueError):
        twin([1.0] * 33)

# ---- tiny GGUF + logits harness (prep code, not run in fork)
def test_tiny_gguf_roundtrip(tmp_path):
    spec = synthetic_model_spec()
    out = tmp_path / "tiny.gguf"
    info = write_tiny_gguf(out, spec)
    head = read_gguf_header(out)
    assert head["version"] == 3
    assert head["n_tensors"] == 1 + 9 * spec["n_layer"] + 2
    assert "general.architecture" in head["metadata_keys"]
    assert head["tensors"][0]["name"] == "token_embd.weight"
    assert info["size"] == out.stat().st_size > 0
    assert build_gguf_bytes(spec) == out.read_bytes()  # deterministic
    with pytest.raises(ValueError):
        build_gguf_bytes({**spec, "n_embd": 250})

def test_logits_harness(tmp_path):
    from gasgiant_helpers import bench_rows, treatment_for
    from replicate.gasgiant import CATALOGUE
    samples = {"baseline": [100.0, 100.0, 100.0],
               "candidate": [110.0, 110.0, 110.0]}
    base = dict(candidate="build-flags", area="build", attempt_id="h1",
                workload=dict(HW),
                treatment=treatment_for(CATALOGUE[0]),
                reference_logits=REF, candidate_logits=REF,
                logits_shape=(1, 2), timing_samples=samples,
                bench_rows=bench_rows(HW, samples))
    ok = evaluate(**base)
    assert ok["decision"] == "keep" and ok["state"] == "verified"
    bad_samples = {"baseline": [100.0, 100.0, 100.0],
                   "candidate": [200.0, 200.0, 200.0]}
    bad = evaluate(**{**base, "attempt_id": "h2",
                      "candidate_logits": struct.pack("<2f", 1.0, 0.0),
                      "timing_samples": bad_samples,
                      "bench_rows": bench_rows(HW, bad_samples)})
    assert bad["decision"] == "revert"
    # flat loader bypass removed: shape is required
    p = tmp_path / "logits.json"; p.write_text('{"logits": [1.5, 2.5]}')
    with pytest.raises(ValueError):
        load_logits(p)
    p.write_text('{"shape": [1, 2], "logits": [1.5, 2.5]}')
    assert load_logits(p) == [[1.5, 2.5]]
    raw = tmp_path / "logits.f32"; raw.write_bytes(struct.pack("<4f", 1, 2, 3, 4))
    with pytest.raises(ValueError):
        load_logits(raw)
    assert load_logits(raw, shape=(2, 2)) == [[1.0, 2.0], [3.0, 4.0]]
