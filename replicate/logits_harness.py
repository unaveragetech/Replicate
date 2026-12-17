"""Logits correctness harness feeding the verified experiment pipeline.

No flat-loader bypass: logits always carry an explicit shape, so
per-row argmax and vocab checks mean something. Raw binary files
require a declared shape; JSON must declare shape (or be nested rows
whose shape is unambiguous). Evaluation goes through
ExperimentDraft -> ExperimentVerifier: decision/gain are derived from
logits + timing samples, never asserted tok/s.
"""
from __future__ import annotations
import json, math, os, struct
from pathlib import Path
from .gasgiant import ExperimentDraft, ExperimentVerifier

_DTYPES = {"f16": ("e", 2), "f32": ("f", 4), "f64": ("d", 8)}

def _check_shape(shape):
    if (not isinstance(shape, (list, tuple)) or not shape or len(shape) > 8
            or any(type(d) is not int or d <= 0 or d > 2**31 for d in shape)
            or math.prod(shape) > 2**31):
        raise ValueError(f"logits shape required/invalid: {shape!r}")
    return tuple(shape)

def _check_dtype_order(dtype, byte_order):
    """All loader argument errors normalized to ValueError."""
    if not isinstance(dtype, str) or dtype not in _DTYPES:
        raise ValueError(f"dtype {dtype!r} not in {sorted(_DTYPES)}")
    if byte_order not in ("little", "big"):
        raise ValueError(f"byte_order {byte_order!r} invalid")
    return dtype, byte_order

def _reshape(flat, shape):
    if len(flat) != math.prod(shape):
        raise ValueError(f"logits count {len(flat)} != shape {shape}")
    if len(shape) == 1:
        return list(flat)
    step = math.prod(shape[1:])
    return [_reshape(flat[i * step:(i + 1) * step], shape[1:])
            for i in range(shape[0])]

def _flatten_nested(v, _depth=0):
    if _depth > 8:
        raise ValueError("logits nested too deeply")
    if isinstance(v, list):
        if not v:
            raise ValueError("empty logits")
        parts = [_flatten_nested(x, _depth + 1) for x in v]
        shapes = {sh for _, sh in parts}
        if len(shapes) != 1:
            raise ValueError("ragged logits")
        flat = [x for f, _ in parts for x in f]
        return flat, (len(v),) + parts[0][1]
    if not isinstance(v, (int, float)) or isinstance(v, bool):
        raise ValueError(f"logit not finite number: {v!r}")
    try:
        fv = float(v)
    except (OverflowError, ValueError):
        raise ValueError(f"logit not finite number: {v!r}")
    if not math.isfinite(fv):
        raise ValueError(f"logit not finite number: {v!r}")
    return [fv], ()

def load_logits(path, shape=None, dtype="f32", byte_order="little") -> list:
    """Load logits as nested rows with an explicit shape.

    JSON: {"shape": [rows, vocab], "logits": [flat...]} or nested
    rows. A flat JSON list without shape is rejected — flattening
    destroys row/vocab structure. Raw binary requires shape."""
    _check_dtype_order(dtype, byte_order)
    if shape is not None:
        shape = _check_shape(shape)
    if not isinstance(path, (str, os.PathLike)):
        raise ValueError(f"logits path invalid: {type(path).__name__}")
    p = Path(path)
    suffix_dtype = {".f16": "f16", ".f32": "f32", ".f64": "f64"}.get(
        p.suffix.lower())
    if suffix_dtype is not None and suffix_dtype != dtype:
        raise ValueError(f"file suffix {p.suffix} contradicts dtype {dtype!r}")
    if p.suffix.lower() == ".json":
        def _no_dup(pairs):
            obj = {}
            for k, v in pairs:
                if k in obj:
                    raise ValueError(f"duplicate JSON key {k!r}")
                obj[k] = v
            return obj
        def _no_const(name):
            raise ValueError(f"non-finite JSON literal {name}")
        try:
            data = json.loads(p.read_text(), object_pairs_hook=_no_dup,
                              parse_constant=_no_const)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError,
                ValueError) as e:
            raise ValueError(f"logits JSON unreadable: {e}") from e
        if isinstance(data, dict):
            unknown = set(data) - {"shape", "logits", "dtype", "byte_order"}
            if unknown:
                raise ValueError(f"unknown logits JSON fields: {sorted(unknown)}")
            if data.get("dtype") is not None:
                if not isinstance(data["dtype"], str) \
                        or data["dtype"] not in _DTYPES:
                    raise ValueError(f"declared dtype {data['dtype']!r} invalid")
                if data["dtype"] != dtype:
                    raise ValueError(f"declared dtype {data['dtype']!r} "
                                     f"contradicts dtype {dtype!r}")
            if data.get("byte_order") is not None:
                if data["byte_order"] not in ("little", "big"):
                    raise ValueError(
                        f"declared byte_order {data['byte_order']!r} invalid")
                if data["byte_order"] != byte_order:
                    raise ValueError("declared byte_order contradicts argument")
            declared = data.get("shape")
            if declared is not None:
                declared = _check_shape(declared)
                if shape is not None and declared != shape:
                    raise ValueError(f"declared shape {declared} contradicts "
                                     f"shape argument {shape}")
            else:
                declared = shape
            if "logits" in data and not isinstance(data["logits"], list):
                raise ValueError("logits must be a list")
            values = data.get("logits")
            if values is None:
                raise ValueError("logits JSON dict must carry 'logits'")
            if isinstance(values, list) and values \
                    and isinstance(values[0], list):
                flat, inferred = _flatten_nested(values)
                if declared is not None and _check_shape(declared) != inferred:
                    raise ValueError(f"declared shape {declared} != nested {inferred}")
                return _reshape(flat, inferred)
            if declared is None:
                raise ValueError("flat logits JSON must declare shape; "
                                 "flat loading is not accepted")
            flat, _ = _flatten_nested(values)
            return _reshape(flat, _check_shape(declared))
        if isinstance(data, list) and data and isinstance(data[0], list):
            flat, inferred = _flatten_nested(data)
            if shape is not None and _check_shape(shape) != inferred:
                raise ValueError(f"declared shape {shape} != nested {inferred}")
            return _reshape(flat, inferred)
        raise ValueError("flat logits JSON must declare shape; "
                         "flat loading is not accepted")
    if shape is None:
        raise ValueError("raw logits require an explicit shape; "
                         "flat loading is not accepted")
    shape = _check_shape(shape)
    try:
        raw = p.read_bytes()
    except OSError as e:
        raise ValueError(f"logits file unreadable: {e}") from e
    fmt, size = _DTYPES[dtype]
    count = math.prod(shape)
    if len(raw) != count * size:
        raise ValueError(f"raw logits {len(raw)} bytes != shape {shape} "
                         f"{dtype} ({count * size} bytes)")
    prefix = "<" if byte_order == "little" else ">"
    flat = list(struct.unpack(f"{prefix}{count}{fmt}", raw))
    if any(not math.isfinite(v) for v in flat):
        raise ValueError("non-finite logit in raw payload")
    return _reshape(flat, shape)

def load_logits_binary(path, shape, dtype="f32", byte_order="little") -> bytes:
    """Load raw logits bytes after exact shape/size validation."""
    shape = _check_shape(shape)
    _check_dtype_order(dtype, byte_order)
    if not isinstance(path, (str, os.PathLike)):
        raise ValueError(f"logits path invalid: {type(path).__name__}")
    if Path(path).suffix.lower() == ".json":
        raise ValueError("JSON logits are not raw binary; use load_logits")
    suffix_dtype = {".f16": "f16", ".f32": "f32", ".f64": "f64"}.get(
        Path(path).suffix.lower())
    if suffix_dtype is not None and suffix_dtype != dtype:
        raise ValueError(f"file suffix contradicts dtype {dtype!r}")
    try:
        raw = Path(path).read_bytes()
    except OSError as e:
        raise ValueError(f"logits file unreadable: {e}") from e
    expected = math.prod(shape) * _DTYPES[dtype][1]
    if len(raw) != expected:
        raise ValueError(f"raw logits {len(raw)} bytes != shape {shape} "
                         f"{dtype} ({expected} bytes)")
    return raw

def evaluate(*, candidate, area, attempt_id, workload, treatment, plan=None,
             reference_logits: bytes, candidate_logits: bytes,
             logits_shape, timing_samples, bench_rows=None, effort=None,
             gain_kind="end_to_end_tok_s", note="",
             logits_dtype="f32", byte_order="little") -> dict:
    """Verify one experiment from evidence. Returns the verified
    record dict (state 'verified'); commit via ExperimentLedger /
    GasGiantBrain.submit before anything learns from it."""
    draft = ExperimentDraft(
        candidate=candidate, area=area, attempt_id=attempt_id,
        workload=workload, treatment=treatment,
        reference_logits=reference_logits,
        candidate_logits=candidate_logits, logits_shape=tuple(logits_shape),
        timing_samples=timing_samples, bench_rows=bench_rows, plan=plan,
        effort=effort, gain_kind=gain_kind,
        note=note, logits_dtype=logits_dtype, byte_order=byte_order)
    return ExperimentVerifier().verify(draft).to_dict()
