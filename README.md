# Replicate

A self-improving code loop with a **baked-in decision-model brain** and
**[Copperhead](https://github.com/unaveragetech/copperhead-rust-python)**
as its acceleration engine. No LLM required, no model download, no
network: the brain ships inside the package as 1.7 KB of trained weights
and answers in microseconds.

Rewritten from the ground up from the original Tkinter prototype
(preserved in [`legacy/`](legacy/)): suggest → inject into the editable
section → verify → apply only if proven better.

## Architecture

```
                ┌────────────────────────────────────────────┐
                │  BRAIN (baked in, no download)             │
                │  decision model: AST/profile features      │
                │  -> predicted speedup + correctness risk   │
                │  per transform; learns online from outcomes│
                └──────────────┬─────────────────────────────┘
                               │ ranks
                ┌──────────────▼─────────────────────────────┐
   target.py ──►│  TRANSFORM LIBRARY (action space)          │
   editable     │  copperhead forward/auto/rust/numba,       │
   section      │  comprehension, sum-builtin, memoize,      │
                │  hoist-len  (+ optional local GGUF /       │
                │  TokenBroker suggester if already present) │
                └──────────────┬─────────────────────────────┘
                               │ candidate
                ┌──────────────▼─────────────────────────────┐
                │  SANDBOX (subprocess, rlimits, timeout,    │
                │  scrubbed env)                             │
                │  differential verify: values, exact types, │
                │  argument mutation  +  target tests        │
                │  benchmark tournament: CPython vs Rust vs  │
                │  Numba vs auto (Copperhead)                │
                └──────────────┬─────────────────────────────┘
                               │ pass + faster?
                ┌──────────────▼─────────────────────────────┐
                │  GATE: full-control auto-apply, or admin   │
                │  approval of the diff (CLI prompt / GUI)   │
                │  apply + backup + JSONL ledger + optional  │
                │  git commit; outcome feeds back to brain   │
                └────────────────────────────────────────────┘
```

### The brain

Not an LLM — a **decision model**. Two linear heads (expected
log-speedup, correctness risk) over 17 AST/profile features plus a
transform one-hot (25 dimensions total). Weights ship in
`replicate/model_weights.json`, trained by
[`scripts/train_brain.py`](scripts/train_brain.py) on a seeded synthetic
corpus (5,760 labelled rows; `--check` verifies the shipped weights
reproduce exactly). Inference is one dot product: sub-millisecond,
pure stdlib (numpy used only if already present).

**Online learning:** every loop outcome — accepted/rejected, measured
speedup — SGD-updates a user-local copy at `~/.cache/replicate/model.json`.
The shipped weights are the prior; your machine's history is the
posterior. Delete that file to reset.

**Optional extras, never required, never downloaded:** if a GGUF model
already exists locally (`REPLICATE_GGUF=/path/model.gguf` +
`pip install replicate-loop[llama]`), a llama.cpp suggester joins the
candidate pool with JSON-constrained output. Same for an
OpenAI-compatible endpoint such as TokenBroker
(`REPLICATE_LLM_BASE/KEY/MODEL` env vars). Their candidates face the
identical sandbox verification.

## Targets

A target is a Python file with one editable section; cases and tests
live outside it so a candidate cannot weaken its own verification:

```python
# === Start Editable Section ===
def checksum(n):
    total = 0.0
    for i in range(n):
        total += (i % 97) * 1.5 - (i % 13)
    return total
# === End Editable Section ===

__replicate_cases__ = {"checksum": [(1000,), (400000,)]}
__replicate_tests__ = ["assert checksum(0) == 0.0"]
```

## Usage

```bash
pip install -e .            # pulls copperhead-rust-python[accelerated]
replicate demo              # run the loop on demo/target.py
replicate run mytarget.py --rounds 5                 # full control
replicate run mytarget.py --mode admin               # approve each diff
replicate run mytarget.py --git                      # commit applied changes
replicate suggest mytarget.py    # brain-ranked candidates, apply nothing
replicate history mytarget.py    # audit ledger (JSONL)
replicate rollback mytarget.py   # restore last backup
replicate model                  # brain info
replicate gui demo/target.py     # control panel (thread + queue, no freeze)
```

Acceptance rule: differential semantics match (values, exact types,
argument mutation) **and** target tests pass **and** measured speedup
≥ 1.05× (configurable). Anything else is rejected and ledgered, and the
brain learns from it either way.

### Demo result (measured)

```
candidate copperhead_forward: predicted 20.91x risk 0.10
  -> ACCEPT: verified 7.23x, best=candidate
```
Original 113.8 ms vs candidate 15.7 ms over the demo cases in the
sandbox tournament (the list-argument function drags the average;
the numeric checksum alone accelerates ~46× under Copperhead Rust).

## Safety

Candidates execute only in a subprocess sandbox: CPU/memory/file-size
rlimits, hard timeout, temp cwd, environment scrubbed of keys/tokens
(toolchain paths only, so rustc is reachable). Applied changes keep a
timestamped backup under `.replicate/history/`; the ledger at
`.replicate/ledger.jsonl` records every candidate, prediction, bench,
and decision.

## Tests

```bash
pip install -e '.[dev]' && pytest -q
```
14 tests: target parsing, transforms, brain ranking/speed/online
learning, sandbox differential/mutation/timeout rejection, engine
apply+rollback, admin reject, optional suggesters off by default,
shipped-weights reproducibility.

## Legacy

`legacy/` holds the original prototype (Main.py / helper.py /
test_helper.py) unchanged. Its ideas — editable section, test-before-
apply, full/admin modes — are the spine of this rewrite; its bugs
(asyncio blocking the Tk mainloop, per-call locks, stub suggester, no
rollback) are fixed here.
