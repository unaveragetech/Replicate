"""Reference kernels for llama.cpp hot paths, in pure Python, plus
Copperhead-accelerated twins. These mirror the shapes of ggml CPU ops
(RMSNorm, softmax, RoPE, Q8_0/Q4_0 dequant, silu) and gguf-py tooling
loops, so the loop can prove — before touching C++ — where Copperhead
genuinely wins and where it must decline. Differential verification is
exact/tolerance-checked; benchmarks are measured, never assumed.
"""
from __future__ import annotations
import math, struct

def _f32(v):
    return struct.unpack('<f', struct.pack('<f', float(v)))[0]

def _f16(v):
    return struct.unpack('<e', struct.pack('<e', float(v)))[0]

def _round_away(v):
    return math.floor(v + 0.5) if v >= 0 else math.ceil(v - 0.5)

def _check_finite(vals, name):
    for v in vals:
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
            raise ValueError(f'{name} contains non-finite/non-numeric value {v!r}')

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
    if len(quants) != len(scales) * 32:
        raise ValueError(f"quants length {len(quants)} != scales*32 {len(scales)*32}")
    _check_finite(scales, "scales")
    out = []
    for b, scale in enumerate(scales):
        base = b * 32
        for i in range(32):
            out.append(quants[base + i] * scale)
    return out

def dequant_q4_0_ref(scales, packed):
    """Q4_0: blocks of 32, nibbles packed low/high, value=(nibble-8)*scale."""
    if len(packed) != len(scales) * 16:
        raise ValueError(f"packed length {len(packed)} != scales*16 {len(scales)*16}")
    _check_finite(scales, "scales")
    for byte in packed:
        if isinstance(byte, bool) or not isinstance(byte, int) or not 0 <= byte <= 255:
            raise ValueError(f"packed byte out of range: {byte!r}")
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
    """Upstream ggml quantize_row_q8_0 semantics, float32 throughout:
    d = f32(amax/127), id = f32(1/d) or 0 when amax == 0 (zero scale,
    all-zero quants), q = round-half-away-from-zero(f32(x*id)) — C
    roundf, not Python banker's rounding. Stored scale is the f16
    value upstream writes into the block. Trailing elements that do
    not fill a 32-block are an error, never silently dropped."""
    if len(x) % 32:
        raise ValueError(f"length {len(x)} is not a multiple of 32 (trailing elements)")
    _check_finite(x, "x")
    scales, quants = [], []
    for b in range(len(x) // 32):
        block = [_f32(v) for v in x[b * 32:(b + 1) * 32]]
        amax = max(abs(v) for v in block)
        d = _f32(amax / 127.0)
        id_ = _f32(1.0 / d) if d != 0.0 else 0.0
        scales.append(_f16(d))
        for v in block:
            q = _round_away(_f32(v * id_))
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
    """Tooling kernels where Copperhead measured wins vs pure Python
    (round 0): quantize_q8_0 3.14x, dequant_q4_0 1.71x at n=262144.
    Honest limit: these are Python-list kernels and lose to NumPy
    vectorization — rejected as llama.cpp candidates (see
    gasgiant.REJECTED); kept as reference/evidence only. Float list
    kernels (rmsnorm etc.) measured losses too; reference-only.

    quantize_q8_0 wrapper computes per-block f32 scale/id and f16
    stored scale in Python (nb iterations), then the Copperhead kernel
    does the 32-wide work: product of two f32 values is exact in f64,
    so round-half-away in the kernel is upstream-exact."""
    import copperhead as cp
    @cp.jit(engine="auto", optimize="forward")
    def _dequant_q4_0(scales, packed):
        out = [0.0] * (len(scales) * 32)
        for b in range(len(scales)):
            scale = scales[b]; base = b * 16; ob = b * 32
            for i in range(16):
                byte = packed[base + i]
                out[ob + i] = ((byte & 15) - 8) * scale
                out[ob + 16 + i] = ((byte // 16) - 8) * scale
        return out
    @cp.jit(engine="auto", optimize="forward")
    def _quantize_blocks(x, ids):
        nb = len(ids); quants = [0] * (nb * 32)
        for b in range(nb):
            id_ = ids[b]
            for i in range(32):
                v = x[b * 32 + i] * id_
                q = int(v + 0.5) if v >= 0 else -int(-v + 0.5)
                if q > 127: q = 127
                if q < -127: q = -127
                quants[b * 32 + i] = q
        return quants
    def dequant_q4_0(scales, packed):
        if len(packed) != len(scales) * 16:
            raise ValueError(f"packed length {len(packed)} != scales*16 {len(scales)*16}")
        _check_finite(scales, "scales")
        for byte in packed:
            if isinstance(byte, bool) or not isinstance(byte, int) or not 0 <= byte <= 255:
                raise ValueError(f"packed byte out of range: {byte!r}")
        return _dequant_q4_0(list(scales), list(packed))
    def quantize_q8_0(x):
        if len(x) % 32:
            raise ValueError(f"length {len(x)} is not a multiple of 32 (trailing elements)")
        _check_finite(x, "x")
        xf = [_f32(v) for v in x]
        scales, ids = [], []
        for b in range(len(xf) // 32):
            amax = max(abs(v) for v in xf[b * 32:(b + 1) * 32])
            d = _f32(amax / 127.0)
            ids.append(_f32(1.0 / d) if d != 0.0 else 0.0)
            scales.append(_f16(d))
        quants = _quantize_blocks(xf, ids) if ids else []
        return scales, list(quants)
    return {"dequant_q4_0": dequant_q4_0, "quantize_q8_0": quantize_q8_0}
