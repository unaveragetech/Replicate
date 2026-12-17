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
    if not isinstance(spec, dict):
        raise ValueError("spec must be a dict")
    for k in required:
        v = spec.get(k)
        lo = 0 if k == "seed" else 1
        if type(v) is not int or v < lo:
            raise ValueError(f"spec {k} must be an int >= {lo}, got {v!r}")
    if spec["n_embd"] % spec["n_head"]:
        raise ValueError("n_embd must divide by n_head")
    if spec["n_head"] % spec["n_head_kv"]:
        raise ValueError("n_head must divide by n_head_kv")
    if spec["n_head_kv"] > spec["n_head"]:
        raise ValueError("n_head_kv must not exceed n_head")
    if spec["n_vocab"] < 3:
        raise ValueError("n_vocab must be >= 3 (unk/bos/eos)")
    # The writer emits F32 tensors; a spec claiming f16 would be a lie
    # in the metadata, so reject any dtype we do not actually write.
    dtype = spec.get("dtype", "f32")
    if dtype != "f32":
        raise ValueError(f"unsupported dtype {dtype!r}: writer emits f32 only")
    arch = spec.get("arch", "llama")
    if arch != "llama":
        raise ValueError(f"unsupported arch {arch!r}")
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
        pad = (-offset) % _ALIGNMENT  # every tensor offset aligned
        if pad:
            blobs.append(b"\x00" * pad); offset += pad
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

# ggml tensor types: type id -> (name, block elements, block bytes)
_TENSOR_TYPES = {
    0: ("F32", 1, 4), 1: ("F16", 1, 2), 2: ("Q4_0", 32, 18),
    3: ("Q4_1", 32, 20), 6: ("Q5_0", 32, 22), 7: ("Q5_1", 32, 24),
    8: ("Q8_0", 32, 34), 9: ("Q8_1", 32, 36), 10: ("Q2_K", 256, 84),
    11: ("Q3_K", 256, 110), 12: ("Q4_K", 256, 144), 13: ("Q5_K", 256, 176),
    14: ("Q6_K", 256, 210), 15: ("Q8_K", 256, 292), 16: ("IQ2_XXS", 256, 66),
    17: ("IQ2_XS", 256, 74), 18: ("IQ3_XXS", 256, 50), 19: ("IQ1_S", 256, 50),
    20: ("IQ4_NL", 32, 18), 21: ("IQ3_S", 256, 110), 22: ("IQ2_S", 256, 82),
    23: ("IQ4_XS", 256, 136), 24: ("I8", 1, 1), 25: ("I16", 1, 2),
    26: ("I32", 1, 4), 27: ("I64", 1, 8), 28: ("F64", 1, 8),
    29: ("IQ1_M", 256, 56), 30: ("BF16", 1, 2),
}

def tensor_nbytes(ttype, dims) -> int:
    """Byte size of a tensor of ggml type `ttype`.

    Quantized types are row-blocked: the FIRST dimension (ggml ne[0],
    innermost) must be divisible by the block size — a total element
    count that happens to divide is not enough ([16, 2] Q8_0 is
    invalid even though 32 elements make one block). Unknown types,
    empty/zero/bool dims raise ValueError."""
    if type(ttype) is not int or ttype not in _TENSOR_TYPES:
        raise ValueError(f"unknown GGUF tensor type {ttype}")
    if not isinstance(dims, (list, tuple)) or not dims or len(dims) > 4:
        raise ValueError(f"tensor dims invalid: {dims!r}")
    if any(type(d) is not int or d <= 0 or d > 2**40 for d in dims):
        raise ValueError(f"tensor dims invalid: {dims!r}")
    name, block_elems, block_bytes = _TENSOR_TYPES[ttype]
    if dims[0] % block_elems:
        raise ValueError(f"tensor first dim {dims[0]} not divisible by "
                         f"{name} block size {block_elems} "
                         "(quantized rows are block-aligned)")
    n = math.prod(dims)
    return (n // block_elems) * block_bytes

def read_gguf_header(path) -> dict:
    """Parse header + metadata keys + tensor table (verification only).

    Every read is bounds-checked: truncated files, absurd counts,
    overlong strings, unknown metadata/tensor types, duplicate
    metadata keys or tensor names, empty names, ndims outside 1..4,
    non-power-of-two or inconsistent alignment, unaligned offsets,
    tensor data beyond EOF (all dtypes, block sizes included) and
    overlapping tensor ranges raise ValueError — never struct.error."""
    data = Path(path).read_bytes()
    def need(pos, n, what):
        if pos < 0 or n < 0 or pos + n > len(data):
            raise ValueError(f"truncated GGUF: {what} at {pos}+{n} "
                             f"beyond file size {len(data)}")
    need(0, 24, "header")
    magic, version, n_tensors, n_kv = struct.unpack_from("<IIQQ", data, 0)
    if magic != 0x46554747:
        raise ValueError("not a GGUF file")
    if version != 3:
        raise ValueError(f"unsupported GGUF version {version}")
    if n_tensors > 100000 or n_kv > 100000:
        raise ValueError("absurd GGUF counts")
    pos = 24
    def read_str():
        nonlocal pos
        need(pos, 8, "string length")
        (n,) = struct.unpack_from("<Q", data, pos); pos += 8
        if n > 10_000_000:
            raise ValueError("absurd GGUF string length")
        need(pos, n, "string bytes")
        try:
            text = data[pos:pos + n].decode("utf-8")
        except UnicodeDecodeError as e:
            raise ValueError(f"invalid UTF-8 in GGUF string: {e}") from e
        pos += n
        return text
    def read_u32(what):
        nonlocal pos
        need(pos, 4, what)
        (v,) = struct.unpack_from("<I", data, pos); pos += 4
        return v
    _META_FMT = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i",
                 6: "<f", 7: "<B", 10: "<Q", 11: "<q", 12: "<d"}
    def read_value(t, depth=0):
        nonlocal pos
        if depth > 4:
            raise ValueError("GGUF metadata nesting too deep")
        if t == _STR:
            return read_str()
        if t == _ARR:
            need(pos, 12, "array header")
            elem, count = struct.unpack_from("<IQ", data, pos); pos += 12
            if count > 10_000_000:
                raise ValueError("absurd GGUF array count")
            if elem == _ARR:
                raise ValueError("nested GGUF metadata arrays unsupported")
            if elem not in _META_FMT and elem != _STR:
                # unknown element type is invalid even when count == 0
                raise ValueError(f"unknown GGUF metadata type {elem}")
            return [read_value(elem, depth + 1) for _ in range(count)]
        if t in _META_FMT:
            fmt = _META_FMT[t]
            need(pos, struct.calcsize(fmt), "metadata value")
            (v,) = struct.unpack_from(fmt, data, pos)
            pos += struct.calcsize(fmt)
            if t == 7 and v not in (0, 1):
                raise ValueError(f"invalid GGUF bool byte {v}")
            return bool(v) if t == 7 else v
        raise ValueError(f"unknown GGUF metadata type {t}")
    keys, metadata, metadata_types = [], {}, {}
    for _ in range(n_kv):
        key = read_str()
        if not key:
            raise ValueError("empty GGUF metadata key")
        if key in metadata:
            raise ValueError(f"duplicate GGUF metadata key {key!r}")
        mtype = read_u32("metadata type")
        metadata_types[key] = mtype
        metadata[key] = read_value(mtype)
        keys.append(key)
    alignment = metadata.get("general.alignment", _ALIGNMENT)
    # alignment is a u32 in the spec: a signed (i32/i64) or bool/float
    # encoding is invalid even if the numeric value looks plausible
    if "general.alignment" in metadata and metadata_types["general.alignment"] != _U32:
        raise ValueError("invalid GGUF alignment: general.alignment must "
                         "be u32, not a signed/other metadata type")
    if (type(alignment) is not int or alignment < 8
            or alignment > 4096 or alignment & (alignment - 1)):
        raise ValueError(f"invalid GGUF alignment {alignment!r}: "
                         "must be a power of two in [8, 4096]")
    tensors, seen_names = [], set()
    for _ in range(n_tensors):
        name = read_str()
        if not name:
            raise ValueError("empty GGUF tensor name")
        if name in seen_names:
            raise ValueError(f"duplicate GGUF tensor name {name!r}")
        seen_names.add(name)
        nd = read_u32("tensor ndims")
        if nd < 1 or nd > 4:
            raise ValueError(f"absurd tensor ndims {nd}")
        need(pos, 8 * nd + 12, "tensor dims/type/offset")
        dims = struct.unpack_from(f"<{nd}Q", data, pos); pos += 8 * nd
        if any(d == 0 or d > 2**40 for d in dims):
            raise ValueError(f"absurd tensor dims {dims}")
        ttype, off = struct.unpack_from("<IQ", data, pos); pos += 12
        nbytes = tensor_nbytes(ttype, dims)  # unknown type raises
        tensors.append({"name": name, "dims": list(dims), "type": ttype,
                        "type_name": _TENSOR_TYPES[ttype][0],
                        "offset": off, "nbytes": nbytes})
    data_start = pos + (-pos) % alignment
    if tensors and data_start > len(data):
        raise ValueError("truncated GGUF: tensor data start beyond EOF")
    ranges = []
    for t in tensors:
        if t["offset"] % alignment:
            raise ValueError(f"tensor {t['name']} offset {t['offset']} "
                             f"not {alignment}-aligned")
        start = data_start + t["offset"]
        end = start + t["nbytes"]
        if end > len(data):
            raise ValueError(f"truncated GGUF: tensor {t['name']} "
                             f"data beyond EOF")
        ranges.append((start, end, t["name"]))
    ranges.sort()
    for (s1, e1, n1), (s2, e2, n2) in zip(ranges, ranges[1:]):
        if s2 < e1:
            raise ValueError(f"overlapping GGUF tensors {n1!r} and {n2!r}")
    return {"version": version, "n_tensors": n_tensors, "n_kv": n_kv,
            "metadata_keys": keys, "metadata": metadata,
            "tensors": tensors, "alignment": alignment,
            "data_start_aligned": data_start}
