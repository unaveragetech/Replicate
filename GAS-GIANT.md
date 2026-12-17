# Project Gas Giant

**Goal:** Copperhead speeds up everything possible within llama.cpp.
**Method:** the Copperhead research loop, pointed at a fork — one robot
builds, one robot breaks, the man says enough because the robots can't.

- Fork: `unaveragetech/llama.cpp` (of `ggml-org/llama.cpp`), branch `gas-giant`
- Control loop: this repo (Replicate) — decision-model brain ranks
  optimization candidates, sandbox/gate verifies, ledger remembers,
  online learning from every outcome
- Expert loop: each round ships a full bundle zip (source snapshot/diff,
  tests, benchmarks, SHA-256 manifest, expert prompt) exactly like the
  Copperhead bundles, for independent verification
- No model download: throughput/correctness testing uses a tiny
  random-weight GGUF generated locally (4 layers, 256 embd, 1024 vocab).
  Random weights verify kernels and tok/s; they say nothing about quality.

## The loop

```
brain ranks candidates ─► build candidate in fork
        ▲                        │
        │                        ▼
   ledger learns ◄── gate: correctness vs upstream (hard veto)
                     then measured tok/s gain ≥ 1% or revert
                                │
                     bundle zip ─► accredited external expert
                     (verify, break, remember everything)
```

Rules, inherited from Copperhead: exact semantics or a loud decline,
never silently wrong; measured wins only; a revert with evidence beats
a fake speedup; every prior round's harness reruns unchanged.

## Candidate catalogue (brain-ranked, round 0)

| Candidate | Area | Mechanism |
|---|---|---|
| py-gguf-quant | python-tooling | `@cp.jit` on gguf-py quantize/dequantize loops |
| py-tokenizer-bpe | python-tooling | `@cp.jit` on BPE merge loops (string work = Copperhead's best) |
| build-flags | build | march/LTO/thread sweep, honest baseline hygiene |
| rust-dequant-q4 | quant | forward-optimizer Rust Q4_0/Q8_0 dequant via FFI |
| rust-rmsnorm | ggml-cpu | forward-optimizer Rust RMSNorm via FFI |
| thread-scheduling | ggml-cpu | decode small-matmul chunking audit |
| rust-softmax | ggml-cpu | Rust softmax rows |
| rust-rope | ggml-cpu | Rust RoPE |
| kv-cache-layout | kv | copy-elision audit (profile first) |
| sampling-topk | sampling | fused top-k/top-p/min-p |

Run `replicate gas-giant plan` for live scores; scores move as the
ledger accumulates outcomes.

## Round 0 — control plane + kernel evidence (2026-12-17)

Built before touching the fork's build: candidate catalogue + online
bandit brain, keep/revert gate (correctness veto, ≥1% measured gain),
logits tolerance comparator, llama-bench JSON parser, bundle builder
with manifest + expert prompt, CLI (`replicate gas-giant plan|bundle`),
and reference kernels mirroring ggml op shapes (RMSNorm, softmax, RoPE,
Q8_0/Q4_0 dequant, silu, Q8_0 quantize) with Copperhead twins.

Differential verification at n=4096: max abs error 0 (rmsnorm,
dequant), ~3e-18 (softmax), ~4e-16 (silu) — semantics exact.

**Honest loss:** at n=4096 the Copperhead twins are *slower* than pure
Python (0.64–0.98×) — list conversion overhead dominates at that size,
and auto correctly stays near Python. This is the dot-product lesson
again: small kernels belong in C++/ggml, Copperhead wins where the
work per call is large (conversion tooling over whole tensors, string
workloads) or where generated Rust is linked directly via FFI with no
Python-list conversion in the path. Size/engine sweep (rmsnorm, n=4k..1M, list input): auto 0.87-0.97x,
explicit rust 0.29-0.39x, forward 0.77-1.05x. NumPy-array input is far
worse (declines to elementwise Python). Conclusion stands.

**Measured wins, same method, int-heavy tooling kernels at n=262144:**
quantize Q8_0 **3.14x** (136.3 -> 43.4 ms, quants bit-identical),
dequantize Q4_0 **1.71x** (28.8 -> 16.8 ms, exact). BPE pair-count
declined (untyped dict) at 0.88x — typed-dict rewrite is a round-1
candidate. Brain ranking was right: python-tooling first.

## Status / blockers

- Fork created, clone present, branch `gas-giant` — **build not yet run**:
  the cloned content tripped an execution-risk check; processing it
  (build/test/git inside the clone) needs the owner's explicit go-ahead
  naming that check. Everything not touching the clone is done.
- Next on approval: CPU Release build, upstream test subset, locally
  generated tiny GGUF, llama-bench baseline (prefill/decode tok/s),
  profile, then refinement rounds per catalogue order.

## Honest limits

- ggml's CPU kernels are hand-tuned SIMD; generated Rust beating them
  op-for-op is unlikely except where fusion/layout wins. The realistic
  wins: Python tooling (conversion is minutes of pure Python), fused
  ops, sampling, scheduling, and build hygiene. The loop's job is to
  find out which, with evidence, and revert the rest.
- Tiny-model tok/s does not predict large-model tok/s; it is a
  correctness + relative-throughput harness, nothing more.
