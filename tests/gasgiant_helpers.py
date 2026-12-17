"""Shared evidence builders for Gas Giant tests (round 4 pipeline)."""
import struct, uuid
from replicate.gasgiant import ExperimentDraft

W = {"model": "tiny.gguf", "model_sha256": "a" * 64, "seed": 42,
     "n_prompt": 128, "n_gen": 64, "n_threads": 4, "n_vocab": 2}
REF = struct.pack("<2f", 0.0, 1.0)
FLIPPED = struct.pack("<2f", 1.0, 0.0)

def draft(candidate, *, gain=0.2, correct=True, attempt_id=None,
          note="", workload=None, treatment=None, samples=None, **kw):
    if samples is None:
        samples = {"baseline": [100.0, 100.0],
                   "candidate": [100.0 * (1 + gain)] * 2}
    return ExperimentDraft.from_candidate(
        candidate, attempt_id=attempt_id or uuid.uuid4().hex,
        workload=dict(workload or W),
        treatment=treatment or {"candidate": candidate.id},
        reference_logits=REF,
        candidate_logits=REF if correct else FLIPPED,
        logits_shape=(1, 2), timing_samples=samples, note=note, **kw)

def submit(brain, candidate, **kw):
    return brain.submit(draft(candidate, **kw))
