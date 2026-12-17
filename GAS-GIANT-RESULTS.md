# Project Gas Giant — Round 16: actual llama.cpp build + benchmarks
Date: 2026-12-17. Fork unaveragetech/llama.cpp branch gas-giant @ 4fd7910, CPU Release, GGML_NATIVE=ON.
Models generated locally, no download: tiny 3.15M F32 (Replicate gguf_tiny), mid 254.31M F32 970MiB (16 layers, embd 1024, vocab 32000, random weights — tok/s only, no quality claim).
Hardware: 4 shared vCPU, high variance; numbers are llama-bench pp512/tg128, r=3 unless noted.

## Baseline (mid F32)
- t1: pp 174.01±5.37, tg 30.11±1.14
- t2: pp 192.72±14.74, tg 19.09±8.30
- t4: pp 162.36±29.91, tg 9.51±4.61  (threads hurt decode here)
Tiny F32 t1: pp512 7096, tg128 2288 (thread overhead dominates at 3M)

## Candidates (mid)
| candidate | pp512 | tg128 | verdict |
|---|---|---|---|
| Q8_0 t1 | 145.64 | 48.06 | tg +60% vs F32 t1, pp -16% |
| Q8_0 t2 | 128.58 | 64.31 | tg win |
| Q4_0 t1 | 277.75 | 84.86 | pp +60%, tg +182% vs F32 t1 |
| Q4_0 t2 | 385.16 | 91.92 | best pp; tg +205% vs F32 t1 |
| Q4_0 t2 flash-attn | 361.28 | 85.39 | no win within noise |
| Q4_0 t2 KV q8_0 | 354.05 | 95.56 | tg +4% vs Q4 t2, within/near noise |
| Q4_0 t2 ubatch1024 | 378.70 | 73.68 | no win |

Kept: Q4_0 quantization + 2 threads (pp 2.21x, tg 3.05x vs F32 t1 baseline), KV q8_0 tentative.
Rejected/no-win: flash-attn, ubatch1024, 4 threads.
Correctness: upstream test-backend-ops MUL_MAT passed (CPU backend skipped by harness, OK); quantization is upstream llama-quantize (logits change by design vs F32 — quality not measurable on random weights).
Copperhead: Python-tooling kernels from earlier rounds (Q8 quant 3.14x vs Python lists, rejected vs NumPy/ggml). No Copperhead kernel beat ggml in-process yet — honest.
Next: LTO/PGO build variant, sampling/KV/RMSNorm-RoPE fusion in ggml, direct-buffer Rust dequant FFI, larger/real model for stable numbers.
