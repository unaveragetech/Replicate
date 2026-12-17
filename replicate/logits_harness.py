"""Logits correctness + gate harness, ready for the fork (not run in it).

Loads baseline/candidate logits (JSON list or raw little-endian f32),
compares them with the strict comparator, and feeds the result plus
measured tok/s on an identical workload into the keep/revert gate.
"""
from __future__ import annotations
import json, struct
from pathlib import Path
from .gasgiant import compare_logits, decide

def load_logits(path) -> list:
    p = Path(path)
    if p.suffix == ".json":
        data = json.loads(p.read_text())
        if isinstance(data, dict):
            data = data.get("logits")
        if not isinstance(data, list):
            raise ValueError("logits JSON must be a list or {'logits': [...]}")
        return data
    raw = p.read_bytes()
    if len(raw) % 4:
        raise ValueError("raw logits file size is not a multiple of 4 (f32)")
    return list(struct.unpack(f"<{len(raw)//4}f", raw))

def evaluate(*, baseline_logits, candidate_logits, baseline_tok_s,
             candidate_tok_s, workload, atol=1e-4, rtol=1e-3,
             min_gain=0.01, noise_margin=0.0,
             baseline_stddev=None, candidate_stddev=None) -> dict:
    """workload: one dict describing the identical run both sides used
    (model, prompt, n_prompt, n_gen, threads, seed...). Required —
    tok/s without an identical workload is not evidence."""
    if not isinstance(workload, dict) or not workload:
        return {"decision": "revert", "reason": "workload descriptor required",
                "measured_gain": None, "logits": None}
    cmp_ = compare_logits(baseline_logits, candidate_logits,
                          atol=atol, rtol=rtol, require_argmax=True)
    gate = decide(correctness_ok=cmp_["ok"], baseline_tok_s=baseline_tok_s,
                  candidate_tok_s=candidate_tok_s, min_gain=min_gain,
                  noise_margin=noise_margin,
                  baseline_workload=workload, candidate_workload=workload,
                  baseline_stddev=baseline_stddev,
                  candidate_stddev=candidate_stddev)
    return {**gate, "logits": cmp_, "workload": workload}
