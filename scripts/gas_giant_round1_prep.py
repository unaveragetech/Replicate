"""Gas Giant prep entry points (ready, not run inside the fork).

  python scripts/gas_giant_round1_prep.py tiny-model out.gguf
  python scripts/gas_giant_round1_prep.py gate base.f32 cand.f32 \
      --shape 1,1024 --attempt-id try-1 \
      --baseline-samples '[100,101,100]' --candidate-samples '[120,121,120]' \
      --workload '{"model":"tiny.gguf","n_vocab":1024,"seed":1337}' \
      --treatment '{"candidate":"build-flags"}'
Decision/gain are derived by the verifier from evidence; there is no
asserted tok/s or correctness flag to pass in.
"""
import argparse, json, sys
sys.path.insert(0, ".")
from replicate.gasgiant import synthetic_model_spec
from replicate.gguf_tiny import write_tiny_gguf, read_gguf_header
from replicate.logits_harness import evaluate, load_logits_binary

def main(argv=None):
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("tiny-model"); t.add_argument("out")
    g = sub.add_parser("gate")
    g.add_argument("baseline_logits"); g.add_argument("candidate_logits")
    g.add_argument("--shape", required=True, help="rows,vocab e.g. 1,1024")
    g.add_argument("--attempt-id", required=True)
    g.add_argument("--candidate", default="build-flags")
    g.add_argument("--area", default="build")
    g.add_argument("--baseline-samples", required=True, help="JSON list tok/s")
    g.add_argument("--candidate-samples", required=True, help="JSON list tok/s")
    g.add_argument("--workload", required=True, help="JSON workload descriptor")
    g.add_argument("--treatment", required=True, help="JSON treatment descriptor")
    g.add_argument("--baseline-bench-row", required=True,
                   help="JSON parsed llama-bench row (baseline arm)")
    g.add_argument("--candidate-bench-row", required=True,
                   help="JSON parsed llama-bench row (candidate arm)")
    a = p.parse_args(argv)
    if a.cmd == "tiny-model":
        info = write_tiny_gguf(a.out, synthetic_model_spec())
        print(json.dumps({**info, "header": read_gguf_header(a.out)}, indent=1))
        return 0
    shape = tuple(int(x) for x in a.shape.split(","))
    result = evaluate(
        candidate=a.candidate, area=a.area, attempt_id=a.attempt_id,
        workload=json.loads(a.workload), treatment=json.loads(a.treatment),
        reference_logits=load_logits_binary(a.baseline_logits, shape),
        candidate_logits=load_logits_binary(a.candidate_logits, shape),
        logits_shape=shape,
        timing_samples={"baseline": json.loads(a.baseline_samples),
                        "candidate": json.loads(a.candidate_samples)},
        bench_rows={"baseline": json.loads(a.baseline_bench_row),
                    "candidate": json.loads(a.candidate_bench_row)})
    print(json.dumps(result, indent=1))
    return 0 if result["decision"] == "keep" else 1

if __name__ == "__main__":
    sys.exit(main())
