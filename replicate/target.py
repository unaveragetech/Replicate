"""Editable-section target scripts.

A target is a normal Python file with one marked region::

    # === Start Editable Section ===
    def hot(n): ...
    # === End Editable Section ===

    __replicate_cases__ = {"hot": [(1000,), (5000,)]}
    __replicate_tests__ = ["assert hot(3) == 6"]   # optional

Cases/tests live outside the editable region so a candidate can never
weaken its own verification.
"""
from __future__ import annotations
import ast, hashlib
from dataclasses import dataclass
from pathlib import Path

START = "# === Start Editable Section ==="
END = "# === End Editable Section ==="

@dataclass
class Target:
    path: Path
    source: str
    editable: str
    prefix: str
    suffix: str
    @property
    def sha(self): return hashlib.sha256(self.source.encode()).hexdigest()[:16]
    def with_editable(self, code: str) -> str:
        return self.prefix + code.rstrip() + "\n" + self.suffix
    def functions(self) -> list[str]:
        tree = ast.parse(self.editable)
        return [n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]

def load_target(path) -> Target:
    p = Path(path); src = p.read_text()
    lines = src.splitlines(keepends=True)
    s = e = None
    for i, line in enumerate(lines):
        if START in line: s = i
        elif END in line: e = i
    if s is None or e is None or e <= s:
        raise ValueError(f"{p}: missing editable section markers")
    return Target(p, src, "".join(lines[s+1:e]), "".join(lines[:s+1]), "".join(lines[e:]))

def validate_code(code: str) -> ast.Module:
    return ast.parse(code)
