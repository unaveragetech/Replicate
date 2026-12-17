import json, os, sys, time
from pathlib import Path
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from replicate.brain import DecisionModel, extract_features, FEATURES
from replicate.engine import Engine
from replicate.sandbox import evaluate
from replicate.suggesters import LlamaSuggester, OpenAISuggester
from replicate.target import load_target
from replicate.transforms import generate_candidates

TARGET = '''# === Start Editable Section ===
def total(n):
    t = 0.0
    for i in range(n):
        t += i * 1.5
    return t
# === End Editable Section ===
__replicate_cases__ = {"total": [(10,), (20000,)]}
__replicate_tests__ = ["assert total(0) == 0.0"]
'''

@pytest.fixture()
def target(tmp_path):
    p = tmp_path / "target.py"; p.write_text(TARGET); return p

def test_target_parse(target):
    t = load_target(target)
    assert t.functions() == ["total"]
    assert "def total" in t.with_editable(t.editable)

def test_target_missing_markers(tmp_path):
    p = tmp_path / "x.py"; p.write_text("x=1\n")
    with pytest.raises(ValueError): load_target(p)

def test_transforms_generate_copperhead():
    names = [c.transform for c in generate_candidates("def f(n):\n    t=0\n    for i in range(n):\n        t+=i\n    return t\n")]
    assert "copperhead_forward" in names and "sum_builtin" in names

def test_comprehension_transform():
    code = "def f(xs):\n    out=[]\n    for x in xs:\n        out.append(x*2)\n    return out\n"
    cand = [c for c in generate_candidates(code) if c.transform == "comprehension"]
    assert cand and "for x in xs" in cand[0].code and "append" not in cand[0].code

def test_brain_ranks_and_is_fast(tmp_path):
    model = DecisionModel(path=tmp_path / "m.json")
    code = "def f(n):\n    t=0.0\n    for i in range(n):\n        t+=i*i*0.5\n    return t\n"
    ranked = model.rank(code, generate_candidates(code))
    assert ranked[0][1].transform.startswith("copperhead")
    t0 = time.perf_counter()
    for _ in range(1000): model.predict(code, "copperhead_forward")
    assert (time.perf_counter() - t0) / 1000 < 0.001  # sub-ms inference

def test_brain_online_learning_persists(tmp_path):
    path = tmp_path / "m.json"
    model = DecisionModel(path=path)
    code = "def f(n):\n    return n+1\n"
    before = model.predict(code, "copperhead_forward")["expected_speedup"]
    for _ in range(20):
        model.learn(code, "copperhead_forward", accepted=False, measured_speedup=0.5)
    after = DecisionModel(path=path).predict(code, "copperhead_forward")["expected_speedup"]
    assert after < before and path.exists()

def test_features_shape():
    assert len(extract_features("def f(n):\n    return n\n")) == len(FEATURES)

def test_sandbox_differential_catches_wrong_candidate():
    bad = TARGET.replace("t += i * 1.5", "t += i * 2.5")
    r = evaluate(TARGET, bad, timeout=30)
    assert not r.differential_ok and not r.ok

def test_sandbox_mutation_mismatch():
    orig = ("# === Start Editable Section ===\n"
            "def f(xs):\n    xs.append(1)\n    return len(xs)\n"
            "# === End Editable Section ===\n"
            "__replicate_cases__ = {'f': [([1, 2],)]}\n")
    cand = orig.replace("xs.append(1)", "pass")
    r = evaluate(orig, cand, timeout=30)
    assert not r.differential_ok

def test_sandbox_timeout():
    slow = TARGET.replace("for i in range(n):", "for i in range(10**12):")
    r = evaluate(TARGET, slow, timeout=5)
    assert not r.ok and r.error

def test_engine_applies_and_rollbacks(target, tmp_path):
    eng = Engine(str(target), mode="full", log=lambda *a: None,
                 model=DecisionModel(path=tmp_path / "m.json"))
    applied = eng.run(rounds=2)
    assert applied and applied[0].result.speedup > 1.05
    assert "copperhead" in target.read_text() or "sum(" in target.read_text()
    assert eng.history() and eng.rollback()
    assert "copperhead" not in target.read_text()

def test_engine_admin_reject(target, tmp_path):
    eng = Engine(str(target), mode="admin", approve=lambda it: False,
                 log=lambda *a: None, model=DecisionModel(path=tmp_path / "m.json"))
    it = eng.iterate()
    assert it is not None and not it.accepted
    assert "copperhead" not in target.read_text()

def test_optional_suggesters_off_by_default(monkeypatch):
    monkeypatch.delenv("REPLICATE_GGUF", raising=False)
    monkeypatch.delenv("REPLICATE_LLM_BASE", raising=False)
    assert not LlamaSuggester().available()
    assert not OpenAISuggester().available()
    assert LlamaSuggester().suggest("def f(n):\n    return n\n") == []

def test_shipped_weights_reproducible():
    import subprocess
    r = subprocess.run([sys.executable, "scripts/train_brain.py", "--check"],
                       capture_output=True, text=True,
                       cwd=Path(__file__).resolve().parent.parent)
    assert r.returncode == 0, r.stdout + r.stderr
