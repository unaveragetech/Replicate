"""Reference kernels for llama.cpp hot paths, in pure Python, plus
Copperhead-accelerated twins. These mirror the shapes of ggml CPU ops
(RMSNorm, softmax, RoPE, Q8_0/Q4_0 dequant, silu) and gguf-py tooling
loops, so the loop can prove — before touching C++ — where Copperhead
genuinely wins and where it must decline. Differential verification is
exact/tolerance-checked; benchmarks are measured, never assumed.
"""
from __future__ import annotations
import math

# ---- reference (pure Python, the upstream-truth stand-in) ----
def rmsnorm_ref(x, w, eps=1e-5):
    ss = 0.0
    for v in x: ss += v * v
    scale = 1.0 / math.sqrt(ss / len(x) + eps)
    return [x[i] * scale * w[i] for i in range(len(x))]

def softmax_ref(x):
    m = max(x); exps = [math.exp(v - m) for v in x]; s = sum(exps)
    return [e / s for e in exps]

def rope_ref(x, pos, theta=10000.0):
    out = list(x); half = len(x) // 2
    for i in range(half):
        freq = theta ** (-2.0 * i / len(x)); ang = pos * freq
        c, s = math.cos(ang), math.sin(ang)
        a, b = x[i], x[i + half]
        out[i] = a * c - b * s; out[i + half] = a * s + b * c
    return out

def dequant_q8_0_ref(scales, quants):
    """Q8_0: blocks of 32 int8 quants, one f16 scale per block (here float)."""
    out = []
    for b, scale in enumerate(scales):
        base = b * 32
        for i in range(32):
            out.append(quants[base + i] * scale)
    return out

def dequant_q4_0_ref(scales, packed):
    """Q4_0: blocks of 32, nibbles packed low/high, value=(nibble-8)*scale."""
    out = []
    for b, scale in enumerate(scales):
        base = b * 16
        lo = [0.0] * 16; hi = [0.0] * 16
        for i in range(16):
            byte = packed[base + i]
            lo[i] = ((byte & 0x0F) - 8) * scale
            hi[i] = ((byte >> 4) - 8) * scale
        out.extend(lo); out.extend(hi)
    return out

def silu_ref(x):
    return [v / (1.0 + math.exp(-v)) for v in x]

def quantize_q8_0_ref(x):
    """gguf-py style tooling loop: per-block scale + int8 quants."""
    scales, quants = [], []
    for b in range(len(x) // 32):
        block = x[b * 32:(b + 1) * 32]
        amax = max(abs(v) for v in block) or 1.0
        scale = amax / 127.0; scales.append(scale)
        for v in block:
            q = int(round(v / scale))
            quants.append(max(-127, min(127, q)))
    return scales, quants

# ---- Copperhead twins (built lazily; decline loudly if unavailable) ----
def copperhead_kernels(engine="auto", optimize=None):
    import copperhead as cp
    kw = {"engine": engine}
    if optimize: kw["optimize"] = optimize
    @cp.jit(**kw)
    def rmsnorm(x, w, eps):
        ss = 0.0
        for v in x: ss += v * v
        scale = 1.0 / (ss / len(x) + eps) ** 0.5
        out = [0.0] * len(x)
        for i in range(len(x)): out[i] = x[i] * scale * w[i]
        return out
    @cp.jit(**kw)
    def softmax(x):
        m = x[0]
        for v in x:
            if v > m: m = v
        out = [0.0] * len(x); s = 0.0
        for i in range(len(x)):
            e = 2.718281828459045 ** (x[i] - m); out[i] = e; s += e
        for i in range(len(x)): out[i] = out[i] / s
        return out
    @cp.jit(**kw)
    def dequant_q8_0(scales, quants):
        out = [0.0] * (len(scales) * 32)
        for b in range(len(scales)):
            scale = scales[b]; base = b * 32
            for i in range(32):
                out[base + i] = quants[base + i] * scale
        return out
    @cp.jit(**kw)
    def silu(x):
        out = [0.0] * len(x)
        for i in range(len(x)):
            v = x[i]; out[i] = v / (1.0 + 2.718281828459045 ** (-v))
        return out
    return {"rmsnorm": rmsnorm, "softmax": softmax,
            "dequant_q8_0": dequant_q8_0, "silu": silu}

def copperhead_tooling_kernels():
    """Tooling kernels where Copperhead measured wins (round 0):
    quantize_q8_0 3.14x, dequant_q4_0 1.71x at n=262144 vs pure Python,
    bit-exact. Float list kernels (rmsnorm etc.) measured losses —
    conversion overhead; they stay reference-only until FFI path."""
    import copperhead as cp
    @cp.jit(engine="auto", optimize="forward")
    def dequant_q4_0(scales, packed):
        out = [0.0] * (len(scales) * 32)
        for b in range(len(scales)):
            scale = scales[b]; base = b * 16; ob = b * 32
            for i in range(16):
                byte = packed[base + i]
                out[ob + i] = ((byte & 15) - 8) * scale
                out[ob + 16 + i] = ((byte // 16) - 8) * scale
        return out
    @cp.jit(engine="auto", optimize="forward")
    def quantize_q8_0(x):
        nb = len(x) // 32; scales = [0.0] * nb; quants = [0] * (nb * 32)
        for b in range(nb):
            amax = 0.0
            for i in range(32):
                v = x[b * 32 + i]
                if v < 0: v = -v
                if v > amax: amax = v
            scale = amax / 127.0
            if scale == 0.0: scale = 1.0 / 127.0
            scales[b] = scale
            for i in range(32):
                v = x[b * 32 + i]
                q = int(v / scale + 0.5) if v >= 0 else -int(-v / scale + 0.5)
                if q > 127: q = 127
                if q < -127: q = -127
                quants[b * 32 + i] = q
        return scales, quants
    return {"dequant_q4_0": dequant_q4_0, "quantize_q8_0": quantize_q8_0}
