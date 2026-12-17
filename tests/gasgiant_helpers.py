"""Shared evidence builders for Gas Giant tests (round 5 pipeline)."""
import math, struct, uuid
from replicate.gasgiant import ExperimentDraft, workload_fingerprint

W = {"model": "tiny.gguf", "model_sha256": "a" * 64, "seed": 42,
     "n_prompt": 128, "n_gen": 64, "n_threads": 4, "n_vocab": 2}
REF = struct.pack("<2f", 0.0, 1.0)
FLIPPED = struct.pack("<2f", 1.0, 0.0)

def bench_row(workload, samples, measurement_id=None):
    rw = {k: workload[k] for k in
          ("model_sha256", "seed", "n_prompt", "n_gen", "n_threads")
          if k in workload}
    rw["model_filename"] = workload.get("model", "tiny.gguf")
    mean = sum(samples) / len(samples)
    sd = math.sqrt(sum((v - mean) ** 2 for v in samples) / len(samples))
    row = {"workload": rw, "workload_fingerprint": workload_fingerprint(rw),
           "model_sha256": workload.get("model_sha256"),
           "samples_ts": list(samples), "samples_complete": True,
           "reps": len(samples), "tok_s": mean, "stddev": sd}
    if measurement_id is not None:
        row["measurement_id"] = measurement_id
    return row

def bench_rows(workload, samples):
    return {"baseline": bench_row(workload, samples["baseline"], "m-base"),
            "candidate": bench_row(workload, samples["candidate"], "m-cand")}

def draft(candidate, *, gain=0.2, correct=True, attempt_id=None,
          note="", workload=None, treatment=None, samples=None, **kw):
    workload = dict(workload or W)
    if samples is None:
        samples = {"baseline": [100.0, 100.0, 100.0],
                   "candidate": [100.0 * (1 + gain)] * 3}
    if treatment is None:
        treatment = {"candidate": candidate.id, "area": candidate.area}
    if "bench_rows" not in kw:
        kw["bench_rows"] = bench_rows(workload, samples)
    return ExperimentDraft.from_candidate(
        candidate, attempt_id=attempt_id or uuid.uuid4().hex,
        workload=workload, treatment=treatment,
        reference_logits=REF,
        candidate_logits=REF if correct else FLIPPED,
        logits_shape=(1, 2), timing_samples=samples, note=note, **kw)

def submit(brain, candidate, **kw):
    return brain.submit(draft(candidate, **kw))
