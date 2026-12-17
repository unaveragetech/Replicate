"""Shared evidence builders for Gas Giant tests (round 6 pipeline)."""
import hashlib, math, struct, uuid
from replicate.gasgiant import (ExperimentDraft, ExperimentPlan,
    treatment_fingerprint, workload_fingerprint)

W = {"model": "tiny.gguf", "model_sha256": "a" * 64, "seed": 42,
     "n_prompt": 128, "n_gen": 64, "n_threads": 4, "n_vocab": 2,
     "n_depth": 0, "use_mmap": True, "flash_attn": False,
     "prompt_token_hash": "b" * 64}
REF = struct.pack("<2f", 0.0, 1.0)
FLIPPED = struct.pack("<2f", 1.0, 0.0)
BASE_COMMIT, CAND_COMMIT = "base0001", "cand0002"

def bench_row(workload, samples, measurement_id=None, build_commit=BASE_COMMIT, executable_sha256="c"*64):
    rw = {k: workload[k] for k in
          ("model_sha256", "seed", "n_prompt", "n_gen", "n_threads",
           "n_depth", "use_mmap", "flash_attn", "prompt_sha256",
           "prompt_token_hash",
           "prompt_id")
          if k in workload}
    rw["model_filename"] = workload.get("model", "tiny.gguf")
    mean = sum(samples) / len(samples)
    sd = math.sqrt(sum((v - mean) ** 2 for v in samples) / len(samples))
    record = {**rw, "build_commit": build_commit, "executable_sha256": executable_sha256,
              "reps": len(samples), "avg_ts": mean, "stddev_ts": sd,
              "samples_ts": list(samples)}
    if measurement_id is not None:
        record["measurement_id"] = measurement_id
    treatment = {"build_commit": build_commit, "executable_sha256": executable_sha256}
    row = {"workload": rw, "workload_fingerprint": workload_fingerprint(rw),
           "treatment": treatment,
           "treatment_fingerprint": treatment_fingerprint(treatment),
           "build_commit": build_commit,
           "model_sha256": workload.get("model_sha256"),
           "samples_ts": list(samples), "samples_complete": True,
           "reps": len(samples), "tok_s": mean, "stddev": sd,
           "declared_rows": 1, "measurement_count": 1,
           "records": [record], "record": record}
    if measurement_id is not None:
        row["measurement_id"] = measurement_id
        row["measurement_ids"] = [measurement_id]
    return row

def bench_rows(workload, samples, tag=None):
    tag = tag or hashlib.sha256(repr((sorted(workload.items()), samples)).encode()).hexdigest()[:12]
    return {"baseline": bench_row(workload, samples["baseline"], f"m-base-{tag}", BASE_COMMIT),
            "candidate": bench_row(workload, samples["candidate"], f"m-cand-{tag}", CAND_COMMIT, "d"*64)}

def treatment_for(candidate):
    return {"candidate": candidate.id, "area": candidate.area,
            "baseline_build_commit": BASE_COMMIT,
            "candidate_build_commit": CAND_COMMIT,
            "baseline_executable_sha256": "c" * 64,
            "candidate_executable_sha256": "d" * 64}

def draft(candidate, *, gain=0.2, correct=True, attempt_id=None,
          note="", workload=None, treatment=None, samples=None, **kw):
    workload = dict(workload or W)
    if samples is None:
        samples = {"baseline": [100.0, 100.0, 100.0],
                   "candidate": [100.0 * (1 + gain)] * 3}
    if treatment is None:
        treatment = treatment_for(candidate)
    if "bench_rows" not in kw:
        kw["bench_rows"] = bench_rows(workload, samples)
        _flags = treatment.get("candidate_flags", treatment.get("flags"))
        if _flags is not None:
            _row = kw["bench_rows"]["candidate"]
            _row["treatment"] = {**_row["treatment"], "flags": _flags}
            _row["treatment_fingerprint"] = treatment_fingerprint(
                _row["treatment"])
            for _rec in _row["records"]:
                _rec["flags"] = _flags
            _row["record"] = _row["records"][0]
    if "plan" not in kw:
        kw["plan"] = ExperimentPlan(
            workload=workload,
            baseline_treatment={"build_commit": BASE_COMMIT},
            candidate_treatment={"build_commit": CAND_COMMIT})
    return ExperimentDraft.from_candidate(
        candidate, attempt_id=attempt_id or uuid.uuid4().hex,
        workload=workload, treatment=treatment,
        reference_logits=REF,
        candidate_logits=REF if correct else FLIPPED,
        logits_shape=(1, 2), timing_samples=samples, note=note, **kw)

def submit(brain, candidate, **kw):
    return brain.submit(draft(candidate, **kw))
