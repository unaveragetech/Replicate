"""Transform library — the brain's action space.

Each transform maps editable-section source -> candidate source (or None
when inapplicable). Transforms are deliberately small and semantics-
preserving by construction; the sandbox differential verifier is the
backstop, not the transform author's optimism.
"""
from __future__ import annotations
import ast, copy
from dataclasses import dataclass

@dataclass
class Candidate:
    transform: str
    code: str
    rationale: str
    engine_hint: str = "auto"

def _parse(code):
    try: return ast.parse(code)
    except SyntaxError: return None

def _unparse(tree): return ast.unparse(tree) + "\n"

def _hot_functions(tree):
    return [n for n in tree.body if isinstance(n, ast.FunctionDef)]

def _has_copperhead(tree):
    return any(isinstance(n, ast.Import) and any(a.name == "copperhead" for a in n.names)
               for n in tree.body)

def _copperhead(code, optimize):
    tree = _parse(code)
    if tree is None or _has_copperhead(tree): return None
    fns = _hot_functions(tree)
    if not fns: return None
    kw = [ast.keyword(arg="engine", value=ast.Constant("auto"))]
    if optimize: kw.append(ast.keyword(arg="optimize", value=ast.Constant("forward")))
    dec = ast.Call(func=ast.Attribute(value=ast.Name(id="cp", ctx=ast.Load()),
                                      attr="jit", ctx=ast.Load()), args=[], keywords=kw)
    for fn in fns:
        if not fn.decorator_list:
            fn.decorator_list = [copy.deepcopy(dec)]
    tree.body.insert(0, ast.Import(names=[ast.alias(name="copperhead", asname="cp")]))
    ast.fix_missing_locations(tree)
    return _unparse(tree)

def t_copperhead_auto(code):
    out = _copperhead(code, False)
    return Candidate("copperhead_auto", out, "Wrap hot functions in @cp.jit(engine='auto') — Rust/Numba/CPython tournament", "auto") if out else None

def t_copperhead_forward(code):
    out = _copperhead(code, True)
    return Candidate("copperhead_forward", out, "Wrap hot functions in @cp.jit(engine='auto', optimize='forward') — semantic optimizer + tournament", "forward") if out else None

def t_copperhead_rust(code):
    tree = _parse(code)
    if tree is None or _has_copperhead(tree) or not _hot_functions(tree): return None
    dec = ast.Call(func=ast.Attribute(value=ast.Name(id="cp", ctx=ast.Load()), attr="jit", ctx=ast.Load()),
                   args=[], keywords=[ast.keyword(arg="engine", value=ast.Constant("rust")),
                                      ast.keyword(arg="optimize", value=ast.Constant("forward"))])
    for fn in _hot_functions(tree):
        if not fn.decorator_list: fn.decorator_list = [copy.deepcopy(dec)]
    tree.body.insert(0, ast.Import(names=[ast.alias(name="copperhead", asname="cp")]))
    ast.fix_missing_locations(tree)
    return Candidate("copperhead_rust", _unparse(tree), "Force Copperhead Rust forward-optimizer backend", "rust")

def t_copperhead_numba(code):
    tree = _parse(code)
    if tree is None or _has_copperhead(tree) or not _hot_functions(tree): return None
    dec = ast.Call(func=ast.Attribute(value=ast.Name(id="cp", ctx=ast.Load()), attr="jit", ctx=ast.Load()),
                   args=[], keywords=[ast.keyword(arg="engine", value=ast.Constant("numba"))])
    for fn in _hot_functions(tree):
        if not fn.decorator_list: fn.decorator_list = [copy.deepcopy(dec)]
    tree.body.insert(0, ast.Import(names=[ast.alias(name="copperhead", asname="cp")]))
    ast.fix_missing_locations(tree)
    return Candidate("copperhead_numba", _unparse(tree), "Force Copperhead Numba backend", "numba")

class _AppendToComp(ast.NodeTransformer):
    """out=[]; for x in it: out.append(expr)  ->  out=[expr for x in it]"""
    changed = False
    def visit_FunctionDef(self, node):
        self.generic_visit(node)
        body, i = node.body, 0
        while i < len(body) - 1:
            a, b = body[i], body[i+1]
            if (isinstance(a, ast.Assign) and len(a.targets) == 1
                and isinstance(a.targets[0], ast.Name)
                and isinstance(a.value, ast.List) and not a.value.elts
                and isinstance(b, ast.For) and len(b.body) == 1 and not b.orelse):
                stmt = b.body[0]
                if (isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call)
                    and isinstance(stmt.value.func, ast.Attribute)
                    and stmt.value.func.attr == "append"
                    and isinstance(stmt.value.func.value, ast.Name)
                    and stmt.value.func.value.id == a.targets[0].id
                    and len(stmt.value.args) == 1):
                    comp = ast.ListComp(elt=stmt.value.args[0],
                        generators=[ast.comprehension(target=b.target, iter=b.iter, ifs=[], is_async=0)])
                    body[i:i+2] = [ast.Assign(targets=a.targets, value=comp)]
                    self.changed = True
                    continue
            i += 1
        return node

def t_comprehension(code):
    tree = _parse(code)
    if tree is None: return None
    tr = _AppendToComp(); tree = tr.visit(tree)
    if not tr.changed: return None
    ast.fix_missing_locations(tree)
    return Candidate("comprehension", _unparse(tree), "Append-loop -> list comprehension", "python")

class _SumBuiltin(ast.NodeTransformer):
    """total=0; for x in it: total += expr  ->  total=sum(expr for x in it)"""
    changed = False
    def visit_FunctionDef(self, node):
        self.generic_visit(node)
        body, i = node.body, 0
        while i < len(body) - 1:
            a, b = body[i], body[i+1]
            if (isinstance(a, ast.Assign) and len(a.targets) == 1
                and isinstance(a.targets[0], ast.Name)
                and isinstance(a.value, ast.Constant) and a.value.value == 0
                and isinstance(b, ast.For) and len(b.body) == 1 and not b.orelse):
                stmt = b.body[0]
                if (isinstance(stmt, ast.AugAssign) and isinstance(stmt.op, ast.Add)
                    and isinstance(stmt.target, ast.Name)
                    and stmt.target.id == a.targets[0].id):
                    gen = ast.GeneratorExp(elt=stmt.value,
                        generators=[ast.comprehension(target=b.target, iter=b.iter, ifs=[], is_async=0)])
                    call = ast.Call(func=ast.Name(id="sum", ctx=ast.Load()), args=[gen], keywords=[])
                    body[i:i+2] = [ast.Assign(targets=a.targets, value=call)]
                    self.changed = True
                    continue
            i += 1
        return node

def t_sum_builtin(code):
    tree = _parse(code)
    if tree is None: return None
    tr = _SumBuiltin(); tree = tr.visit(tree)
    if not tr.changed: return None
    ast.fix_missing_locations(tree)
    return Candidate("sum_builtin", _unparse(tree), "Accumulator loop -> sum(generator)", "python")

def t_memoize(code):
    tree = _parse(code)
    if tree is None: return None
    changed = False
    for fn in _hot_functions(tree):
        calls_self = any(isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                         and n.func.id == fn.name for n in ast.walk(fn))
        if calls_self and not fn.decorator_list:
            fn.decorator_list = [ast.Call(
                func=ast.Attribute(value=ast.Name(id="functools", ctx=ast.Load()),
                                   attr="lru_cache", ctx=ast.Load()),
                args=[], keywords=[ast.keyword(arg="maxsize", value=ast.Constant(None))])]
            changed = True
    if not changed: return None
    tree.body.insert(0, ast.Import(names=[ast.alias(name="functools")]))
    ast.fix_missing_locations(tree)
    return Candidate("memoize", _unparse(tree), "Recursive function -> functools.lru_cache", "python")

class _HoistLen(ast.NodeTransformer):
    """for i in range(len(x)): body using len(x) -> hoist _len_x = len(x)"""
    changed = False
    def visit_FunctionDef(self, node):
        self.generic_visit(node)
        for stmt in node.body:
            if isinstance(stmt, ast.For):
                lens = [n for n in ast.walk(stmt)
                        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                        and n.func.id == "len" and len(n.args) == 1
                        and isinstance(n.args[0], ast.Name)]
                if len(lens) >= 2:
                    name = lens[0].args[0].id
                    var = f"_len_{name}"
                    for call in lens:
                        call.func = ast.Name(id="__replicate_len__", ctx=ast.Load())
                    # replace marker calls with the hoisted name via unparse-safe rewrite
                    class R(ast.NodeTransformer):
                        def visit_Call(self, n):
                            if isinstance(n.func, ast.Name) and n.func.id == "__replicate_len__":
                                return ast.Name(id=var, ctx=ast.Load())
                            return self.generic_visit(n)
                    R().visit(stmt)
                    idx = node.body.index(stmt)
                    node.body.insert(idx, ast.Assign(
                        targets=[ast.Name(id=var, ctx=ast.Store())],
                        value=ast.Call(func=ast.Name(id="len", ctx=ast.Load()),
                                       args=[ast.Name(id=name, ctx=ast.Load())], keywords=[])))
                    self.changed = True
                    break
        return node

def t_hoist_len(code):
    tree = _parse(code)
    if tree is None: return None
    tr = _HoistLen(); tree = tr.visit(tree)
    if not tr.changed: return None
    ast.fix_missing_locations(tree)
    return Candidate("hoist_len", _unparse(tree), "Hoist repeated len() out of loop", "python")

TRANSFORMS = [t_copperhead_forward, t_copperhead_auto, t_copperhead_rust,
              t_copperhead_numba, t_comprehension, t_sum_builtin,
              t_memoize, t_hoist_len]
TRANSFORM_NAMES = ["copperhead_forward", "copperhead_auto", "copperhead_rust",
                   "copperhead_numba", "comprehension", "sum_builtin",
                   "memoize", "hoist_len"]

def generate_candidates(code: str) -> list[Candidate]:
    out = []
    for fn in TRANSFORMS:
        try:
            c = fn(code)
        except Exception:
            c = None
        if c and c.code.strip() != code.strip():
            out.append(c)
    return out
