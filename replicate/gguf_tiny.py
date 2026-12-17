"""Tiny random-weight GGUF generator, pure stdlib, no download.

Writes a GGUF v3 file with llama architecture metadata and F32
tensors, deterministic from a seed. Random weights verify kernels,
logits plumbing and tok/s; they say nothing about model quality.

This is round-1 prep code: it is unit-tested locally (header/metadata/
tensor table round-trip) and is NOT run inside the llama.cpp fork
until the owner approves processing the clone.
"""
from __future__ import annotations
import math, random, struct
from pathlib import Path

# GGUF metadata value types
_U32, _F32, _BOOL, _STR, _ARR, _I32 = 4, 6, 7, 8, 9, 5
_TENSOR_F32 = 0
_ALIGNMENT = 32

def _s(text: str) -> bytes:
    b = text.encode("utf-8")
    return struct.pack("<Q", len(b)) + b

def _kv_str(key, val): return _s(key) + struct.pack("<I", _STR) + _s(val)
def _kv_u32(key, val): return _s(key) + struct.pack("<II", _U32, int(val))
def _kv_f32(key, val): return _s(key) + struct.pack("<If", _F32, float(val))
def _kv_bool(key, val): return _s(key) + struct.pack("<I?", _BOOL, bool(val))
def _kv_arr_str(key, vals):
    return (_s(key) + struct.pack("<IIQ", _ARR, _STR, len(vals))
            + b"".join(_s(v) for v in vals))
def _kv_arr_f32(key, vals):
    return (_s(key) + struct.pack("<IIQ", _ARR, _F32, len(vals))
            + struct.pack(f"<{len(vals)}f", *vals))
def _kv_arr_i32(key, vals):
    return (_s(key) + struct.pack("<IIQ", _ARR, _I32, len(vals))
            + struct.pack(f"<{len(vals)}i", *vals))

def _tensor_specs(spec):
    """(name, ggml dims) — ggml dims are innermost-first."""
    e, ff, v, layers = spec["n_embd"], spec["n_ff"], spec["n_vocab"], spec["n_layer"]
    kv = spec["n_head_kv"] * (e // spec["n_head"])
    specs = [("token_embd.weight", (e, v))]
    for i in range(layers):
        specs += [
            (f"blk.{i}.attn_norm.weight", (e,)),
            (f"blk.{i}.attn_q.weight", (e, e)),
            (f"blk.{i}.attn_k.weight", (e, kv)),
            (f"blk.{i}.attn_v.weight", (e, kv)),
            (f"blk.{i}.attn_output.weight", (e, e)),
            (f"blk.{i}.ffn_norm.weight", (e,)),
            (f"blk.{i}.ffn_gate.weight", (e, ff)),
            (f"blk.{i}.ffn_up.weight", (e, ff)),
            (f"blk.{i}.ffn_down.weight", (ff, e)),
        ]
    specs += [("output_norm.weight", (e,)), ("output.weight", (e, v))]
    return specs

def validate_spec(spec) -> dict:
    required = ("n_layer", "n_embd", "n_head", "n_head_kv", "n_ff",
                "n_vocab", "n_ctx", "seed")
    for k in required:
        v = spec.get(k)
        if type(v) is not int or v <= 0:
            raise ValueError(f"spec {k} must be a positive int, got {v!r}")
    if spec["n_embd"] % spec["n_head"]:
        raise ValueError("n_embd must divide by n_head")
    if spec["n_head"] % spec["n_head_kv"]:
        raise ValueError("n_head must divide by n_head_kv")
    return spec

def build_gguf_bytes(spec) -> bytes:
    validate_spec(spec)
    rng = random.Random(spec["seed"])
    e, v = spec["n_embd"], spec["n_vocab"]
    tokens = [f"<tok{i}>" for i in range(v)]
    tokens[0], tokens[1] = "<unk>", "<s>"
    if v > 2: tokens[2] = "</s>"
    metadata = [
        _kv_str("general.architecture", "llama"),
        _kv_str("general.name", "gas-giant-tiny-random"),
        _kv_u32("general.alignment", _ALIGNMENT),
        _kv_u32("llama.context_length", spec["n_ctx"]),
        _kv_u32("llama.embedding_length", e),
        _kv_u32("llama.block_count", spec["n_layer"]),
        _kv_u32("llama.feed_forward_length", spec["n_ff"]),
        _kv_u32("llama.attention.head_count", spec["n_head"]),
        _kv_u32("llama.attention.head_count_kv", spec["n_head_kv"]),
        _kv_f32("llama.attention.layer_norm_rms_epsilon", 1e-5),
        _kv_f32("llama.rope.freq_base", 10000.0),
        _kv_u32("llama.vocab_size", v),
        _kv_str("tokenizer.ggml.model", "llama"),
        _kv_arr_str("tokenizer.ggml.tokens", tokens),
        _kv_arr_f32("tokenizer.ggml.scores", [0.0] * v),
        _kv_arr_i32("tokenizer.ggml.token_type", [1] * v),
        _kv_u32("tokenizer.ggml.bos_token_id", 1),
        _kv_u32("tokenizer.ggml.eos_token_id", 2 if v > 2 else 1),
        _kv_bool("tokenizer.ggml.add_bos_token", True),
    ]
    tensors = _tensor_specs(spec)
    # tensor data: deterministic small gaussians; norms near 1
    blobs, offsets, offset = [], [], 0
    for name, dims in tensors:
        n = math.prod(dims)
        if name.endswith("_norm.weight"):
            vals = [1.0 + rng.gauss(0, 0.01) for _ in range(n)]
        else:
            scale = 1.0 / math.sqrt(dims[0])
            vals = [rng.gauss(0, scale) for _ in range(n)]
        blob = struct.pack(f"<{n}f", *vals)
        offsets.append(offset); blobs.append(blob); offset += len(blob)
    header = struct.pack("<IIQQ", 0x46554747, 3, len(tensors), len(metadata))
    body = b"".join(metadata)
    for (name, dims), off in zip(tensors, offsets):
        body += _s(name) + struct.pack("<I", len(dims))
        body += struct.pack(f"<{len(dims)}Q", *dims)
        body += struct.pack("<IQ", _TENSOR_F32, off)
    data_start = len(header) + len(body)
    pad = (-data_start) % _ALIGNMENT
    return header + body + b"\x00" * pad + b"".join(blobs)

def write_tiny_gguf(path, spec) -> dict:
    data = build_gguf_bytes(spec)
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return {"path": str(path), "size": len(data), "spec": dict(spec)}

def read_gguf_header(path) -> dict:
    """Parse header + metadata keys + tensor table (verification only)."""
    data = Path(path).read_bytes()
    magic, version, n_tensors, n_kv = struct.unpack_from("<IIQQ", data, 0)
    if magic != 0x46554747:
        raise ValueError("not a GGUF file")
    pos = 24
    def read_str():
        nonlocal pos
        (n,) = struct.unpack_from("<Q", data, pos); pos += 8
        text = data[pos:pos + n].decode("utf-8"); pos += n
        return text
    def skip_value(t):
        nonlocal pos
        sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
        if t == _STR:
            read_str()
        elif t == _ARR:
            elem, count = struct.unpack_from("<IQ", data, pos); pos += 12
            for _ in range(count): skip_value(elem)
        elif t in sizes:
            pos += sizes[t]
        else:
            raise ValueError(f"unknown GGUF metadata type {t}")
    keys = []
    for _ in range(n_kv):
        keys.append(read_str())
        (t,) = struct.unpack_from("<I", data, pos); pos += 4
        skip_value(t)
    tensors = []
    for _ in range(n_tensors):
        name = read_str()
        (nd,) = struct.unpack_from("<I", data, pos); pos += 4
        dims = struct.unpack_from(f"<{nd}Q", data, pos); pos += 8 * nd
        ttype, off = struct.unpack_from("<IQ", data, pos); pos += 12
        tensors.append({"name": name, "dims": list(dims),
                        "type": ttype, "offset": off})
    return {"version": version, "n_tensors": n_tensors, "n_kv": n_kv,
            "metadata_keys": keys, "tensors": tensors,
            "data_start_aligned": (pos + (-pos) % _ALIGNMENT)}
