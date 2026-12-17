"""The loop: suggest -> verify in sandbox -> benchmark -> gate -> apply.

Acceptance rule (full-control): differential semantics match AND target
tests pass AND measured speedup >= min_speedup. Admin mode additionally
requires approval of the diff. Every outcome is ledgered (JSONL) and fed
back into the decision model. Applied changes are backed up under
``.replicate/history/`` for rollback, and optionally git-committed.
"""
from __future__ import annotations
import difflib, json, shutil, subprocess, time
from dataclasses import dataclass, field
from pathlib import Path
from .brain import DecisionModel
from .sandbox import evaluate
from .suggesters import all_suggesters
from .target import load_target

@dataclass
class Iteration:
    transform: str
    rationale: str
    prediction: dict
    diff: str
    result: object = None
    accepted: bool = False
    reason: str = ""

@dataclass
class Engine:
    target_path: str
    mode: str = "full"            # full | admin
    min_speedup: float = 1.05
    timeout: float = 60
    use_git: bool = False
    model: DecisionModel = field(default_factory=DecisionModel)
    approve: object = None        # callable(Iteration) -> bool, admin mode
    log: object = print

    @property
    def state_dir(self):
        d = Path(self.target_path).resolve().parent / ".replicate"
        (d / "history").mkdir(parents=True, exist_ok=True)
        return d

    def _ledger(self, record):
        record = {"ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **record}
        with open(self.state_dir / "ledger.jsonl", "a") as f:
            f.write(json.dumps(record) + "\n")
        return record

    def iterate(self, max_candidates=4) -> Iteration | None:
        target = load_target(self.target_path)
        ranked = []
        for suggester in all_suggesters(self.model):
            try: ranked += suggester.suggest(target.editable)
            except Exception as ex: self.log(f"suggester {suggester.name} unavailable: {ex}")
        ranked.sort(key=lambda t: t[0].get("score", 0), reverse=True)
        if not ranked:
            self.log("no candidates (already optimal or no transform applies)")
            self._ledger({"event": "no_candidates", "target": str(target.path)})
            return None
        for pred, cand in ranked[:max_candidates]:
            diff = "\n".join(difflib.unified_diff(
                target.editable.splitlines(), cand.code.splitlines(),
                "current", cand.transform, lineterm=""))
            it = Iteration(cand.transform, cand.rationale, pred, diff)
            self.log(f"candidate {cand.transform}: predicted "
                     f"{pred.get('expected_speedup', 0):.2f}x risk {pred.get('risk', 0):.2f}")
            result = evaluate(target.source, target.with_editable(cand.code),
                              timeout=self.timeout)
            it.result = result
            if result.error:
                it.reason = f"sandbox: {result.error}"
            elif not result.differential_ok:
                it.reason = "differential semantics mismatch"
            elif not result.tests_ok:
                it.reason = "target tests failed"
            elif not result.speedup or result.speedup < self.min_speedup:
                it.reason = f"speedup {result.speedup} below {self.min_speedup}x gate"
            else:
                it.reason = f"verified {result.speedup:.2f}x, best={result.best_engine}"
                if self.mode == "admin":
                    ok = bool(self.approve and self.approve(it))
                    it.accepted = ok
                    if not ok: it.reason += " — rejected at approval gate"
                else:
                    it.accepted = True
            self.model.learn(target.editable, cand.transform,
                             accepted=it.accepted and result.ok,
                             measured_speedup=result.speedup)
            self._ledger({"event": "iteration", "target": str(target.path),
                          "transform": cand.transform, "accepted": it.accepted,
                          "reason": it.reason, "speedup": result.speedup,
                          "bench": result.bench, "best_engine": result.best_engine,
                          "prediction": pred})
            self.log(f"  -> {'ACCEPT' if it.accepted else 'reject'}: {it.reason}")
            if it.accepted:
                self._apply(target, cand)
                return it
            if self.mode == "admin" and result.ok:
                return it  # admin said no; stop rather than shop for a yes
        return None

    def _apply(self, target, cand):
        backup = self.state_dir / "history" / f"{int(time.time())}-{target.sha}.py"
        shutil.copy(target.path, backup)
        target.path.write_text(target.with_editable(cand.code))
        self._ledger({"event": "applied", "target": str(target.path),
                      "transform": cand.transform, "backup": str(backup)})
        if self.use_git:
            root = subprocess.run(["git", "-C", str(target.path.parent),
                                   "rev-parse", "--show-toplevel"],
                                  capture_output=True, text=True)
            if root.returncode == 0:
                subprocess.run(["git", "-C", root.stdout.strip(), "add", str(target.path)])
                subprocess.run(["git", "-C", root.stdout.strip(), "commit", "-m",
                                f"replicate: {cand.transform} on {target.path.name}"],
                               capture_output=True)

    def run(self, rounds=5):
        applied = []
        for i in range(rounds):
            self.log(f"--- round {i+1}/{rounds}")
            it = self.iterate()
            if it is None or not it.accepted:
                break
            applied.append(it)
        return applied

    def rollback(self):
        hist = sorted((self.state_dir / "history").glob("*.py"))
        if not hist: return None
        shutil.copy(hist[-1], self.target_path)
        self._ledger({"event": "rollback", "from": str(hist[-1])})
        return str(hist[-1])

    def history(self):
        p = self.state_dir / "ledger.jsonl"
        return [json.loads(l) for l in p.read_text().splitlines()] if p.exists() else []
