"""replicate CLI."""
from __future__ import annotations
import argparse, json, sys
from .brain import DecisionModel
from .engine import Engine
from .target import load_target
from .transforms import generate_candidates

def main(argv=None):
    p = argparse.ArgumentParser(prog="replicate",
        description="Self-improving code loop: decision-model brain + Copperhead tournament, verified in a sandbox.")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run improvement rounds on a target")
    r.add_argument("target"); r.add_argument("--rounds", type=int, default=5)
    r.add_argument("--mode", choices=["full", "admin"], default="full")
    r.add_argument("--min-speedup", type=float, default=1.05)
    r.add_argument("--git", action="store_true", help="git-commit applied changes")
    d = sub.add_parser("demo", help="run the bundled demo target")
    d.add_argument("--rounds", type=int, default=3)
    s = sub.add_parser("suggest", help="show brain-ranked candidates, apply nothing")
    s.add_argument("target")
    h = sub.add_parser("history", help="show the audit ledger")
    h.add_argument("target")
    b = sub.add_parser("rollback", help="restore the last backed-up version")
    b.add_argument("target")
    sub.add_parser("model", help="decision-model info")
    gg = sub.add_parser("gas-giant", help="Project Gas Giant: llama.cpp fork loop")
    ggs = gg.add_subparsers(dest="gg_cmd", required=True)
    ggs.add_parser("plan", help="brain-ranked optimization candidates")
    gb = ggs.add_parser("bundle", help="build expert-loop bundle zip")
    gb.add_argument("--round", type=int, default=0)
    gb.add_argument("--include", nargs="*", default=[])
    gb.add_argument("--benchmarks", default="{}")
    gb.add_argument("--out", default=None)
    g = sub.add_parser("gui", help="launch the control panel")
    g.add_argument("target", nargs="?", default="demo/target.py")
    a = p.parse_args(argv)

    if a.cmd == "gas-giant":
        from .gasgiant import GasGiantBrain, build_bundle, default_bundle_include
        if a.gg_cmd == "plan":
            for score, c in GasGiantBrain().rank():
                print(f"{score:6.3f}  {c.id:22s} [{c.area}] {c.title}")
            return 0
        if a.gg_cmd == "bundle":
            out = a.out or f"gas-giant-round{a.round}-bundle.zip"
            m = build_bundle(out, round_no=a.round, include=a.include or default_bundle_include(),
                             benchmarks=json.loads(a.benchmarks))
            print(json.dumps({k: m[k] for k in
                  ("bundle", "bundle_size", "bundle_sha256")}, indent=1))
            return 0
    if a.cmd == "model":
        print(json.dumps(DecisionModel().info(), indent=1)); return 0
    if a.cmd == "gui":
        from .gui import run_gui; run_gui(a.target); return 0
    if a.cmd == "demo":
        from pathlib import Path
        target = str(Path(__file__).resolve().parent.parent / "demo" / "target.py")
        eng = Engine(target, mode="full")
        applied = eng.run(rounds=a.rounds)
        print(f"demo: {len(applied)} change(s) applied to {target}")
        return 0
    if a.cmd == "suggest":
        t = load_target(a.target); model = DecisionModel()
        for pred, cand in model.rank(t.editable, generate_candidates(t.editable)):
            print(f"{cand.transform:20s} predicted {pred['expected_speedup']:7.2f}x  "
                  f"risk {pred['risk']:.2f}  {cand.rationale}")
        return 0
    if a.cmd == "history":
        for rec in Engine(a.target).history():
            print(json.dumps(rec))
        return 0
    if a.cmd == "rollback":
        print(Engine(a.target).rollback() or "nothing to roll back"); return 0
    if a.cmd == "run":
        def approve(it):
            print(it.diff)
            return input(f"Apply {it.transform} ({it.reason})? [y/N] ").lower() == "y"
        eng = Engine(a.target, mode=a.mode, min_speedup=a.min_speedup,
                     use_git=a.git, approve=approve if a.mode == "admin" else None)
        applied = eng.run(rounds=a.rounds)
        print(f"{len(applied)} change(s) applied")
        return 0
    return 1

if __name__ == "__main__":
    sys.exit(main())
