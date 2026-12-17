"""Round-1 prep entry points (ready, not run inside the fork).

  python scripts/gas_giant_round1_prep.py tiny-model out.gguf
  python scripts/gas_giant_round1_prep.py gate base.json cand.json \
      --baseline-tok-s 100 --candidate-tok-s 110 \
      --workload '{"model":"tiny.gguf","n_prompt":128,"n_gen":64,"threads":4,"seed":1337}'
"""
import argparse, json, sys
sys.path.insert(0, ".")
from replicate.gasgiant import synthetic_model_spec
from replicate.gguf_tiny import write_tiny_gguf, read_gguf_header
from replicate.logits_harness import load_logits, evaluate

def main(argv=None):
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("tiny-model"); t.add_argument("out")
    g = sub.add_parser("gate")
    g.add_argument("baseline_logits"); g.add_argument("candidate_logits")
    g.add_argument("--baseline-tok-s", type=float, required=True)
    g.add_argument("--candidate-tok-s", type=float, required=True)
    g.add_argument("--workload", required=True, help="JSON workload descriptor")
    g.add_argument("--noise-margin", type=float, default=0.0)
    a = p.parse_args(argv)
    if a.cmd == "tiny-model":
        info = write_tiny_gguf(a.out, synthetic_model_spec())
        print(json.dumps({**info, "header": read_gguf_header(a.out)}, indent=1))
        return 0
    result = evaluate(baseline_logits=load_logits(a.baseline_logits),
                      candidate_logits=load_logits(a.candidate_logits),
                      baseline_tok_s=a.baseline_tok_s,
                      candidate_tok_s=a.candidate_tok_s,
                      workload=json.loads(a.workload),
                      noise_margin=a.noise_margin)
    print(json.dumps(result, indent=1))
    return 0 if result["decision"] == "keep" else 1

if __name__ == "__main__":
    sys.exit(main())
