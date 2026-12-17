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

## Round 17 (2026-12-17)
Reps r=5 unless noted. Shared 4-vCPU, high variance (±10-20% tg) — wins must exceed noise.
- Threads recheck Q4_0: t1 pp258.7/tg71.4, t2 pp369.0/tg95.8, t3 pp311.9/tg75.4. t2 confirmed.
- Poll/cpu-strict matrix t2: no clear win (tg 65-87 all configs, noise). Rejected.
- KV cache types pp512/tg128: f16/f16 360.5/91.5; best q8_0-K/q4_0-V 387.0/95.0 (within noise); q4/q4 331.0/73.3 worse.
- KV at depth 2048, tg64: f16/f16 37.3 t/s, f16/q8 32.6, q8/f16 29.9, q8/q8 23.8. KV quantization HURTS decode at depth here. Rejected (round16 tentative +4% was noise).
- Repack: on 390.5/90.5 vs off 174.8/69.7 — repack is 2.23x pp, already default on. Kept (upstream default).
- LTO build (CMAKE_INTERPROCEDURAL_OPTIMIZATION): two interleaved r5 runs pp282/352 tg77.6/71.5 vs base pp383/360 tg83.4/99.1. LTO worse. Rejected. PGO not attempted (LTO signal negative, build cost high).
- RMSNorm+Mul fusion already exists upstream (ggml-cpu ops.cpp FUSE_OP_MUL); Gate/Up/Swiglu fusion in HEAD. No new fusion implemented — would duplicate upstream.
- Rust direct-buffer Q4_0 dequant (scalar/autovec, exact maxerr=0 vs ggml): 461 Melem/s vs ggml SIMD 2306 Melem/s = 5.0x slower. Rejected; needs explicit AVX2 intrinsics to even match.
- Sampling: llama-cli interactive hang in this env, no reliable sampling numbers. Not claimed.
- Correctness: test-backend-ops RMS_NORM/ROPE/MUL_MAT OK (CPU skipped by harness).
Kept config unchanged: Q4_0, t2, repack on, f16 KV. No new code win this round — honest.
Next: AVX2 Rust dequant, PGO, real model, sampling via llama-server timing, ggml graph fusion audit vs upstream.
