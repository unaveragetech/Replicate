import json, math, random, zipfile
from replicate.gasgiant import (CATALOGUE, GasGiantBrain, build_bundle,
                               compare_logits, decide, parse_llama_bench,
                               synthetic_model_spec)
from replicate import gg_kernels as K
from gasgiant_helpers import submit

def test_catalogue_ranked_and_learns(tmp_path):
    brain = GasGiantBrain(tmp_path / "ledger.jsonl")
    ranked = brain.rank()
    assert len(ranked) == len(CATALOGUE)
    assert ranked[0][0] >= ranked[-1][0]
    top = ranked[0][1]
    submit(brain, top, gain=-0.2, note="test")
    brain2 = GasGiantBrain(tmp_path / "ledger.jsonl")  # replay
    assert brain2.area_fail[(top.area, top.gain_kind)] == 1

def test_gate_correctness_veto_and_gain():
    assert decide(correctness_ok=False, baseline_tok_s=100,
                  candidate_tok_s=200)["decision"] == "revert"
    w = {"model": "tiny", "n_gen": 64}
    assert decide(correctness_ok=True, baseline_tok_s=100,
                  candidate_tok_s=100.5, baseline_workload=w,
                  candidate_workload=w)["decision"] == "revert"
    d = decide(correctness_ok=True, baseline_tok_s=100, candidate_tok_s=110,
               baseline_workload=w, candidate_workload=dict(w))
    assert d["decision"] == "keep" and abs(d["measured_gain"] - 0.1) < 1e-9

def test_compare_logits():
    assert compare_logits([1.0, 2.0, 0.5], [1.0, 2.0001, 0.5])["ok"]
    assert not compare_logits([1.0, 2.0], [1.0, 2.5])["ok"]
    assert not compare_logits([1.0], [1.0, 2.0])["ok"]

def test_parse_llama_bench_and_synthetic_spec():
    rows = parse_llama_bench(json.dumps(
        [{"model_filename": "tiny.gguf", "n_prompt": 128, "n_gen": 64,
          "avg_ts": 123.4, "stddev_ts": 1.2}]))
    assert rows[0]["tok_s"] == 123.4
    assert parse_llama_bench("not json") == []
    assert synthetic_model_spec()["n_vocab"] == 1024

def test_bundle_manifest(tmp_path):
    src = tmp_path / "src"; src.mkdir()
    (src / "a.txt").write_text("hello")
    (src / "test_a.py").write_text("def test_a(): pass")
    out = tmp_path / "gas-giant-round0-bundle.zip"
    m = build_bundle(out, round_no=0, include=[src],
                     benchmarks={"tok_s": 1.0}, notes="round 0")
    with zipfile.ZipFile(out) as z:
        names = z.namelist()
        assert "MANIFEST.json" in names and "EXPERT-PROMPT.txt" in names
        assert "benchmarks.json" in names and "src/a.txt" in names
        man = json.loads(z.read("MANIFEST.json"))
    assert man["files"]["src/a.txt"]["size"] == 5
    assert m["bundle_size"] == out.stat().st_size

def test_reference_kernels():
    random.seed(7)
    x = [random.gauss(0, 1) for _ in range(64)]
    w = [1.0] * 64
    y = K.rmsnorm_ref(x, w)
    assert abs(math.sqrt(sum(v * v for v in y) / 64) - 1.0) < 1e-3
    s = K.softmax_ref(x); assert abs(sum(s) - 1.0) < 1e-12
    r = K.rope_ref(x, 3)
    assert abs(sum(v * v for v in r) - sum(v * v for v in x)) < 1e-9
    scales, quants = K.quantize_q8_0_ref(x)
    dq = K.dequant_q8_0_ref(scales, quants)
    assert max(abs(a - b) for a, b in zip(x, dq)) < 0.05
    packed = [0x88] * 16
    assert K.dequant_q4_0_ref([0.5], packed) == [0.0] * 32
