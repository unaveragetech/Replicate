# Project Gas Giant

**Goal:** Copperhead speeds up everything possible within llama.cpp.
**Method:** the Copperhead research loop, pointed at a fork — one robot
builds, one robot breaks, the man says enough because the robots can't.

- Fork: `unaveragetech/llama.cpp` (of `ggml-org/llama.cpp`), branch `gas-giant`
- Control loop: this repo (Replicate) — decision-model brain ranks
  optimization candidates, sandbox/gate verifies, ledger remembers,
  online learning from every outcome
- Expert loop: each round ships a full bundle zip (source snapshot/diff,
  tests, benchmarks, SHA-256 manifest, expert prompt) exactly like the
  Copperhead bundles, for independent verification
- No model download: throughput/correctness testing uses a tiny
  random-weight GGUF generated locally (4 layers, 256 embd, 1024 vocab).
  Random weights verify kernels and tok/s; they say nothing about quality.

## The loop

```
brain ranks candidates ─► build candidate in fork
        ▲                        │
        │                        ▼
   ledger learns ◄── gate: correctness vs upstream (hard veto)
                     then measured tok/s gain ≥ 1% or revert
                                │
                     bundle zip ─► accredited external expert
                     (verify, break, remember everything)
```

Rules, inherited from Copperhead: exact semantics or a loud decline,
never silently wrong; measured wins only; a revert with evidence beats
a fake speedup; every prior round's harness reruns unchanged.

## Candidate catalogue (expert order, round 1)

| # | Candidate | Area | Mechanism |
|---|---|---|---|
| 1 | build-flags | build | march/LTO/thread sweep, honest baseline hygiene |
| 2 | sampling-topk | sampling | fused top-k/top-p/min-p, single-pass partial selection |
| 3 | thread-scheduling | ggml-cpu | decode small-matmul chunking audit |
| 4 | rust-dequant-q4 | quant | forward-optimizer Rust Q4_0/Q8_0 dequant via FFI (no Python lists) |
| 5 | kv-cache-layout | kv | copy-elision audit (profile first) |
| 6 | rust-rmsnorm | ggml-cpu | forward-optimizer Rust RMSNorm via FFI |
| 7 | rust-rope | ggml-cpu | Rust RoPE via FFI |
| 8 | py-tokenizer-bpe | python-tooling | audit-only: profile before any Copperhead work |
| 9 | rust-softmax | ggml-cpu | Rust softmax rows via FFI |
| 10 | py-gguf-quant-audit | python-tooling | audit-only vs NumPy (see rejected) |

Run `replicate gas-giant plan` for live scores; scores move as the
ledger accumulates outcomes. Gains are tracked separately by kind
(end-to-end tok/s vs tooling wall time) and never mixed.

### Rejected honestly: Python-list kernels vs NumPy/ggml

List-based rmsnorm/softmax/silu/dequant kernels lose to NumPy
vectorization and ggml SIMD (round-0 evidence below); quantize Q8_0's
3.14x was vs pure Python, and gguf-py is already NumPy — no claim vs
NumPy. BPE pair-count declined at 0.88x. These are not candidates;
Copperhead enters llama.cpp via FFI-generated Rust or proven tooling
gaps only. See `gasgiant.REJECTED`.

## Round 15 — expert round-14 REVISE fixes (2026-12-17)

Fork build still blocked pending owner approval; clone untouched.
Expert round 14: 638/638 bundled, prior adversarial 272/352, new
adversarial 4/14, migrations 15/17 -- a round-12 regression.
Verification policy bumped to `gas-giant-verification/15`
(v5-v14 retained for migration), schema version 15.

- Round-12 attribution schema migration: era attribution schemas
  are recognized exactly -- round 12 (neither credited identities
  nor learning-policy versioning), round 13 (identities), round
  14 (policy fields) -- bound to ledger/record era and accepted
  only on exact recomputation under an era schema/policy.
  Round 14 stripped only policy fields, so genuine round-12
  attribution bricked migration.
- Supplement identity persisted: declarations a modern retry
  supplements against an era canonical record (absent there,
  present in the retry) are stored durably in
  `supplement_identities` (schema 15). A second retry-alias
  carrying contradictory hashes rejects instead of aliasing
  again as absent-vs-complete; supplement tamper/deletion is
  relational corruption.
- Invalid/zero fingerprints are never silently repaired:
  migration rebuild of measurement reservations requires each
  stored fingerprint to exactly equal the pre- or post-migration
  expected value (NULL only where the column/binding genuinely
  predates it); learning-event and attribution fingerprints
  must recompute from the evidence under an era formula.
  Attribution evidence-fingerprint tamper during migration
  raises -- it is no longer overwritten with the stored value
  before comparison. NULL attribution in a current-schema DB
  is corruption, not backfill.
- Generated token identity: generated/output/completion hash
  aliases must be well-formed non-zero sha256, agree with each
  other and with any token list, in parser, workload, plan,
  bench rows/originals and correctness evidence; the parser
  canonicalizes one `generated_token_hash` into the workload
  fingerprint, so different generated sequences never group.
- Deterministic arm token sequences: every declared generated
  sequence across workload, plan, and both bench arms must be
  one sequence; baseline/candidate generating different tokens
  under the same seed/prompt reverts, never keeps.

31 new round-15 adversarial tests. Full suite: 669 passed.

## Round 14 — expert round-13 REVISE fixes (2026-12-17)

Fork build still blocked pending owner approval; clone untouched.
Expert round 13: 613/613 bundled, prior adversarial 261/338, new
adversarial 8/14, migrations 15/15. Verification policy bumped to
`gas-giant-verification/14` (v5-v13 retained for migration),
schema version 14.

- Baseline measurement prompt reassignment: reservations now
  bind prompt identity (`measurement_ids.prompt_fingerprint`,
  sha/id/token-hash of the execution's prompt). Reusing a
  baseline (or candidate) measurement ID on a different prompt
  is rejected in brain and ledger; era reservations bound no
  prompt, a corrected resubmission supplements the binding and
  it persists. Tampering with the bound prompt fingerprint is
  relational corruption.
- Migrated measurement ID swap: era declarations carry the
  per-execution ID->record mapping in record order (not a
  sorted ID set), so swapping IDs between executions is
  different evidence, never an alias; one ID naming two
  different originals fingerprints as a conflict marker instead
  of silently overwriting; a stored reservation fingerprint
  belonging to a different execution is an ID swap and raises
  even during migration.
- Conflicting token representations: prompt_tokens vs
  token_ids and generated/output/completion tokens must agree
  exactly wherever declared (parser, workload, plan, bench
  rows/originals, correctness evidence), and declared token
  hashes must hash the list they name.
- Empty token list on a zero phase: `prompt_tokens: []` with
  `n_prompt=0` (decode-only) and `generated_tokens: []` with
  `n_gen=0` (prefill-only) are valid evidence with a real
  prompt identity (hash of `[]`); empty against a positive or
  undeclared count still contradicts.
- Historical correction metadata supplement provenance:
  era declarations in the migration-provenance pre-image
  (prompt identity, per-execution measurement mapping, plan,
  correctness identity, build identity) must be carried
  identically by the migrated record; supplemented metadata
  (absent pre, present post) is a correction supplement,
  different/absent-post metadata is provenance tamper.
- Attribution learning policy versioning: persisted
  attribution carries `learning_policy_version` +
  fingerprint + historical policy version; historical outcomes
  teach under their historical policy thresholds. Stored
  attribution rewrites during migration only when absent or
  legacy/policy-native equivalent (recomputed exactly under
  the policy it was written under, against pre- or
  post-migration record) -- tampered attribution in a
  migrating DB raises instead of being laundered.

25 new round-14 adversarial tests. Full suite: 638 passed.

## Round 13 — expert round-12 REVISE fixes (2026-12-17)

Fork build still blocked pending owner approval; clone untouched.
Expert round 12: 582/582 bundled, prior adversarial 249/323, new
adversarial 6/15, round-11 harness 15/17 -- strongest so far.
Verification policy bumped to `gas-giant-verification/13`
(v5-v12 retained for migration), schema version 13.

- Migration-path-independent learning: historical preservation
  is recomputed from eligibility under the current policy on
  every migration, never retained from an intermediate step.
  Stepwise (v10 -> v11 -> current, preserved flag False) and
  direct migration of the same evidence land on the same
  outcome, attempts, gain and score. `_historical_learning`
  likewise derives from eligibility + outcome identity, not
  the preserved flag.
- Round-6 audit reservation: pre-round-8 audit penalties
  reserved their executions in their era; genuine era
  reservations validate and persist through migration (absent
  ones are rebuilt), the IDs cannot be reused for different
  measurement records, and a corrected resubmission of the
  same executions still learns.
- Genuine migrated retry with complete identity: invariant
  evidence identity plus explicit era-declaration comparison.
  Absent-vs-complete declarations (plan, prompt token
  list/hash, measurement IDs, correctness stamps/identity,
  bench summary derivations, build identity, vocab/controlled
  fields) resolve to the canonical record; explicit
  contradictions on both sides (samples_complete, plan,
  measurement IDs, stamps) remain different evidence.
- Conflicting correctness artifacts per measurement ID:
  `correctness_identity` carries per-arm measurement IDs
  validated exactly, and reservations persist a
  `correctness_fingerprint` binding each measurement ID to its
  arm's correctness artifact. The same ID with a different
  artifact is corrupt however identical the bench original;
  baseline reuse with a new candidate execution stays legit.
- Token-list consistency: prompt/generated/output token lists
  whose length contradicts n_prompt/n_gen, or containing ids
  at/above n_vocab, are contradictory evidence in the parser,
  workload, plan, bench summary/originals and correctness
  evidence -- never a separate workload.
- Hardlinked DB lock identity: lock identity is the DB inode
  (inode-derived lock name plus flock on the DB file itself),
  so hardlinks -- including in other directories -- share one
  lock with the real path and symlinks. Journal mode is DELETE,
  not WAL (WAL sidecars are pathname-specific and break
  hardlinked opens).
- Schema version changed after open: version/shape are
  revalidated on every ledger load and before every brain
  ledger access; a lowered/raised version is relational
  corruption and is never laundered back by a "migration".
- Provenance outcome binding: pre-image outcome fields
  (decision, gains, correctness, reason, policy version/
  fingerprint/thresholds, historical fields) must equal the
  historical outcome or derive under the pre-image policy;
  tampering them while keeping core evidence intact raises.
- Exact credited identities persisted: attribution carries
  candidate/new/previously-credited/credited/consumed
  execution identities (measurement ID + fingerprint), not
  just counts, validated exactly on replay. Historical audit
  penalty credits its executions without consuming them.

31 new round-13 adversarial tests. Full suite: 615 passed.

## Round 12 — expert round-11 REVISE fixes (2026-12-17)

Fork build still blocked pending owner approval; clone untouched.
Expert round 11: 536/536 bundled, prior adversarial 230/306, new
adversarial 7/17, migration harness 10/11. Verification policy
bumped to `gas-giant-verification/12` (v5-v11 retained for
migration).

- Atomic schema migration + durable schema version: schema DDL,
  record migration, learning-event/attribution/provenance backfill
  and the `PRAGMA user_version = 12` bump commit in ONE
  transaction. A corrupt record mid-migration rolls the DB back
  to its exact pre-migration state. Deleted tables/columns (from
  a versioned DB, an era-inconsistent legacy DB, or after open)
  are relational corruption, never silently recreated.
- Version-independent experiment identity: alias/event identity is
  evidence only (policy/outcome/historical annotations and
  era-added declarations normalized away), so migrated retries
  (same attempt or new alias, v5/v6/v10/v11) resolve to the
  canonical record. Explicit era declarations on both sides must
  still agree -- a corrected resubmission is different evidence.
- Canonical DB/lock identity: symlinked DB paths and parent dirs
  resolve to the same ledger and the same unified lock.
- Export cannot replace `.lock` (direct, brain/ledger suffix, or
  via symlink): replacing a lock file destroys lock identity.
- Relational corruption strict: negative/zero/reordered learning
  event seq, corrupt migration provenance (pre-identity must
  parse, name the attempt, match core evidence, and its evidence
  fingerprint must recompute), and deleted tables all raise.
- `prompt_token_hash` required: workload, plan, bench summary,
  bench originals and correctness evidence must carry the sha256
  of the prompt token ids (parser derives it from
  `prompt_tokens` and groups by it). Era records failing current
  evidence only on round-12 declarations keep their historical
  outcome.
- Correctness artifact identity separate: logits carry a
  `correctness_identity` block (artifact hashes/shape/dtype +
  model/seed/prompt-token/workload/build identity) validated
  exactly; performance identity cannot stand in for it.
- `brain.learn(alias)` truthful: True only if that call applied
  the canonical learning; already-learned alias/canonical is
  False.
- Learning attribution persisted in events: credit/attempts/
  gain/failure/correctness/audit/historical attribution is
  computed once (shared brain/ledger computation), stored in
  `learning_events.attribution_json` in the commit transaction,
  backfilled on migration, and validated exactly on replay.
- Round-6 audit migration: genuine era audit evidence (no
  stamps, no prompt_token_hash, no round-11 tables) migrates with
  its penalty once, retry resolves, attribution persisted.

582 tests total: 578 pass in this environment (536 prior + 46 new
round-12 adversarial tests) and the same 4 pre-existing
environment failures as round 11 (Copperhead twin/dequant module
absent, engine apply/admin) -- no new failures.

## Round 11 — expert round-10 REVISE fixes (2026-12-17)

Fork build still blocked pending owner approval; clone untouched.
Expert round 10: 506/506 bundled, prior adversarial 220/293, new
adversarial 5/13, round-9 harness 12/17. Verification policy bumped
to `gas-giant-verification/11` (v5/v6/v7/v8/v9/v10 retained for
migration).

- Transactional learning events: every committed record carries a
  durable `learning_events` row written in the same DB transaction;
  brains consume events by cursor, advancing only after each event
  applies, and any sync/submit failure restores the exact pre-state
  (no partial learning). Missing/forged/reordered events are
  relational corruption.
- Unified lock: brain and ledger share one reentrant cross-process
  lock per DB, so a direct ledger commit can never slip between a
  brain sync and its signature update.
- Migrated identical-evidence alias is valid: alias identity is the
  canonical identity (historical annotations included), core-evidence
  retry/alias is idempotent, and identical evidence becoming
  identical through migration converts to a durable alias.
- `samples_ns` fresh credit: fresh-execution performance derives
  from samples_ns (and measurement identity normalizes across
  samples_ts/samples_ns representations).
- Noise-rejected learning stats: a positive gain rejected as noise
  (below threshold + measured stddev margin) counts as a failure.
- Historical provenance: historical annotations require a durable
  `migration_provenance` row written by the migration transaction
  itself; forged annotations (even with forged reservations/events)
  earn nothing. Historical alias penalty applies once.
- Execution-evidence binding: declared treatment/flags must be
  observed in bench originals, prompt identity must agree across
  workload/plan/bench summary/originals (parser groups by it), and
  correctness logits are stamped with model/seed/prompt/build
  identity that must match the performance evidence.
- Migration round-5 success / round-6 audit: evidence requirements
  are era-gated (measurement IDs, originals, build identity, plan
  enforcement, controlled fields), so genuine round-5 keeps and
  round-6 audit penalties migrate under their own policies.

536 tests pass (506 prior + 30 new round-11 adversarial tests).

## Round 10 — expert round-9 REVISE fixes (2026-12-17)

Fork build still blocked pending owner approval; clone untouched.
Expert round 9: 472/472 bundled, prior adversarial 208/276, new
adversarial 6/17, round-8 harness 15/19. Verification policy bumped
to `gas-giant-verification/10` (v5/v6/v7/v8/v9 retained for
migration).

**Test-count discrepancy, noted:** round-9 benchmarks and this
file said 474 tests; the actual suite was 472 (446 prior + 26 new;
474 was an arithmetic error). Round-10 counts below are measured,
not derived.

- Historical outcome fields are evidence-bound: they must equal
  the outcome re-derived from the record's own evidence under the
  historical policy (decision, gains, correctness, reason).
  Forged historical keeps/gains/correctness cannot override
  evidence, preserved outcomes must be preservation-eligible
  (round-5 outcomes, valid historical losses, pre-round-8 audit
  penalties), and a failed/missing historical outcome earns no
  performance reward.
- Historical metadata alias corruption: migration rewrites an
  attempt alias only when its canonical record migrated in the
  same load and the stored identity is exactly the pre-migration
  identity; measurement reservations are likewise bound to
  pre/post-migration records. Tampering is never laundered by an
  unrelated record's migration.
- Fractional credit is fresh-execution performance only: learning
  gain/failure are recomputed from the new candidate executions'
  own samples. Old fast executions cannot reward new slow ones
  (blended keep, fractional failure), and old slow cannot bury
  new fast.
- Concurrent commits: brain sync/commit/learn and ledger
  schema/append/read/export are serialized cross-process with
  file locks (plus per-brain thread lock), so live state agrees
  with replay under concurrent threads and processes.
- Migration complete for rounds 5/6/7/8/9: valid losses keep
  learning in every era, audit penalties only pre-round-8,
  correctness failures never reward, later keeps failing current
  strict evidence downgrade and are never resurrected by a later
  policy bump, strictness is judged by each policy's own flags.

506 tests pass (472 prior + 34 new round-10 adversarial tests).

## Round 9 — expert round-8 REVISE fixes (2026-12-17)

Fork build still blocked pending owner approval; clone untouched.
Expert round 8: 446/446 bundled, prior adversarial 192/257, new
adversarial 5/19, round-7 harness 17/21. Verification policy bumped
to `gas-giant-verification/9` (v5/v6/v7/v8 retained for migration).

- Per-execution learning credit: candidate executions are credited
  once, globally, by measurement identity. An overlapping
  measurement set earns only the fraction of its candidate
  executions that are new (attempts/gain/failures are fractional);
  a fully reused set earns nothing. Audit-only and
  ranking-ineligible submissions consume no credit, so correcting
  them and resubmitting the same executions can still learn.
- Live brain agrees with replay: a brain syncs records committed
  externally (another brain/ledger, migration rewrite, tampered
  row — content-hash signature) in insertion order before learning
  or scoring.
- Evidence identity includes the candidate declaration
  (candidate/area/gain_kind/effort): correcting an invalid
  effort/gain_kind is different evidence, never dedup-aliased to
  the invalid record.
- Malformed/missing/contradictory vocab is audit-only incomplete
  evidence (ledgered, no ranking penalty, no crash); a well-formed
  vocab disagreeing with the logits shape remains a correctness
  veto with penalty.
- Plan enforcement covers flat treatment (`candidate_flags`,
  top-level `flags`, ...): plan-forbidden flat fields revert, and
  unplanned treatment declarations contradicting bench execution
  evidence revert whether nested, flat, or top-level.
- A corrupted audit record (non-dict canonical JSON, missing/draft
  state, bad JSON) is relational corruption and raises on replay
  and live sync — never silently skipped.
- Migration preserves history: a round-5 decision (keep or loss)
  survives migration with its gain and learning; a round-6/7
  audit-only revert keeps the attempt/failure penalty it carried
  before the round-8 audit/learning split, without consuming
  execution credit. Round-8 audit records gain no retroactive
  penalty, and round-6/7/8 keeps failing current strict evidence
  still downgrade.

474 tests pass (446 prior + 26 new round-9 adversarial tests; the
full suite count includes legacy tests).

## Round 8 — expert round-7 REVISE fixes (2026-12-17)

Fork build still blocked pending owner approval; clone untouched.
Expert round 7: 419/419 bundled, prior adversarial 175/236, new
adversarial 7/21, round-6 harness 21/27. Verification policy bumped
to `gas-giant-verification/8` (v5/v6/v7 retained for migration).

- Learning is keyed by the candidate measurement set: reusing the
  same candidate executions — including under a plan-only change,
  new note or restated declaration — earns no repeated reward or
  penalty. Baseline reuse across genuinely new candidate
  executions still learns.
- Valid losses durably reserve measurement identity (SQLite
  `measurement_ids`, brain, replay): complete evidence that lost
  on gain/noise/correctness is a real measurement; the same ID
  naming a different record later rejects. Malformed records
  reserve nothing.
- Audit vs learning are separate: malformed/incomplete evidence
  for a known candidate is ledgered for audit with NO ranking
  penalty (no attempt/failure/gain); correctness losses with
  complete evidence still penalize.
- Planned flags (and every declared plan treatment value) require
  execution evidence in the bench originals; restating them in the
  experiment treatment is a declaration, not evidence. Parser now
  carries `flags`/`kernel` as bench treatment identity.
- Controlled workload fields `n_depth`, `use_mmap`, `flash_attn`
  are required, correctly typed, and must match bench evidence on
  both arms — never silently defaulted.
- Logits coverage accepts the `n_logits_rows` naming (workload,
  plan dict, plan field; aliases must agree).
- Audit note is excluded from attempt/experiment identity: dedup
  alias replay no longer bricks on a changed note, and a retry
  differing only by note is idempotent.
- Ledger replay is insertion-ordered, not timestamp-ordered:
  out-of-order timestamps with baseline reuse keep first-come
  reservations stable.
- NULL fingerprint/state/measurement-fingerprint columns are
  relational corruption and raise; they are never silently
  repaired (genuine pre-column schema and prior-policy migration
  excepted).
- Round-5 databases migrate: the legacy v5 evidence-fingerprint
  payload (predating plan/artifact-hash keys) and pre-plan
  canonical form are recognized, re-derived under v8, rewritten.

446 tests pass (419 prior, three prior tests updated for the new
audit/policy semantics, + 27 new round-8 adversarial tests).

## Round 7 — expert round-6 REVISE fixes (2026-12-17)

Fork build still blocked pending owner approval; clone untouched.
Expert round 6: 339/339 bundled, prior adversarial 150/209, new
adversarial 5/27. Verification policy bumped to
`gas-giant-verification/7`.

- Strict all-record verification: every original bench record is
  individually parsed (`parse_llama_bench(strict=True)`); a malformed
  original can no longer be discarded while the rest keeps. Each
  execution carries its own per-execution measurement identity
  (empty/malformed/missing ID or no complete samples is not
  evidence) and summary IDs must equal the per-execution IDs.
- `ExperimentPlan` enforces EVERY declared treatment value (flags,
  backend, kernel, build identity...) against treatment + bench
  originals; permitted fields must be treatment fields, no
  duplicates; declared `logits_coverage_rows` must be covered by
  the correctness evidence rows.
- Rejected experiments reserve no measurement IDs. Normalized
  measurement identity (1 == " 001 ") is separate from experiment
  identity: baseline reuse across experiments is legitimate iff the
  ID still names the identical original record (measurement
  fingerprint); same ID naming a different record rejects.
- Unknown/catalogue-mismatched candidates have no ranking effect:
  attempt remembered, area statistics unmoved.
- Evidence dedup reserves the deduped attempt ID as an alias
  forever; reusing it for different evidence rejects, `get` resolves
  the alias to the canonical record.
- SQLite bulk replay relational consistency: columns vs embedded
  record, canonical JSON exactness, duplicate evidence, artifact
  table hashes, measurement reservations exact (kept only), alias
  identity — any tamper raises on replay.
- Policy migration: prior-policy (/5, /6) ledgers validate under
  their own fixed policy, then re-derive under /7 and rewrite on
  replay (a keep failing strict evidence downgrades to revert with
  diagnostic gain); unknown policies never validate. Old DBs replay
  instead of bricking.
- Parser/loader remaining types: samples_complete honesty (False =
  partial, True with no samples contradicts, non-bool poisons),
  avg_ns/stddev_ns cross-checked against ts evidence even without
  samples_ns, malformed measurement identity poisons the row;
  loader rejects duplicate JSON keys, unknown fields, non-finite
  literals, shape-argument contradictions, invalid declared
  dtype/byte_order, JSON-as-binary.

80 new round-7 tests. Full suite: 419 passed.

## Round 6 — expert round-5 REVISE fixes (2026-12-17)

Fork build still blocked pending owner approval; clone untouched.
Expert round 5: 288/288 bundled, prior adversarial 126/178, new
adversarial 7/31, round-4 criticals fixed.

- Global measurement identity: identical evidence under a new
  attempt ID learns once (ledger returns the original commit; brain
  dedups by evidence fingerprint + measurement IDs on replay); a
  measurement ID reused for different evidence rejects globally
  (`measurement_ids` table).
- Benchmark performance recomputed from content-addressed original
  llama-bench records (`bench_artifacts`, SHA-256 keyed, hashes in
  the record): summary samples/tok-s/reps/treatment/measurement IDs
  contradicting the originals revert; declared rows must equal
  actual records; per-arm model SHA-256 and measurement IDs required.
- `ExperimentPlan`: workload vs permitted-treatment descriptor
  declared up front. Build commit/number/type, backend(s), cpu/gpu
  info and executable SHA are treatment identity — baseline and
  candidate builds differ there while sharing one workload
  fingerprint; treatment fields inside a workload reject.
- Treatment executable/build identity required per arm and must
  match each arm's bench treatment. Unknown candidates and
  audit-only catalogue candidates cannot keep.
- SQLite primary key must equal the embedded attempt ID (columns
  must agree with the embedded record) on get/records/append.
- Verification policy `gas-giant-verification/6` is immutable
  (`MappingProxyType`; in-process mutation raises TypeError).
- Parser: alias contradictions (tok_s/samples/threads/model/sha256/
  ctx/batch/ubatch) poison the row; `cpu_strict` (bool) and `poll`
  (int) are workload identity; malformed/contradictory
  `samples_ns`/`avg_ns`/`stddev_ns` reject, valid ns evidence derives
  samples_ts; flash_attn accepts upstream int enum or bool.
- Loader: shape/dtype/byte-order/malformed-JSON/huge-int errors all
  normalized to ValueError.
- Comparator: tolerance bound computed in Decimal — float overflow
  to inf can never silently admit a huge error.

51 new round-6 tests. Full suite: 339 passed.

## Round 5 — expert round-4 REVISE fixes (2026-12-17)

Fork build still blocked pending owner approval; clone untouched.
Expert round 4: 249/249 bundled, prior adversarial 101/144, new
adversarial 9/34 — authoritative-evidence-boundary round:

- Brain learns ONLY by committed attempt ID read back from the SQLite
  ledger (`brain.learn(attempt_id)`; submit commits, reads back,
  learns from the read-back). Record objects, dicts and serialized
  records with state flipped to "committed" teach nothing; identity
  must match the ledger row. Legacy `.jsonl` brain paths map to a
  SQLite sidecar — the JSONL file is never read.
- Correctness failure is excluded from performance reward:
  `measured_gain=None`, observed gain kept separately as
  `diagnostic_gain`, never learned; correctness failures counted
  separately (`area_correctness_fail`).
- Raw logits live in a content-addressed SQLite artifact store
  (`logits_artifacts`, SHA-256 keyed). Commit stores artifacts +
  record atomically and recomputes the summary from raw bytes;
  replay/read-back recomputes again. Summary substitution, artifact
  tampering and summary-only commits into an empty store all reject.
  Export embeds raw artifacts base64 (self-contained, recomputed on
  import).
- Fixed versioned verification policy (`gas-giant-verification/5`:
  atol/rtol/min_gain/noise/min-samples), not candidate-controlled —
  drafts stating different tolerances reject; policy version +
  fingerprint in every record and evidence fingerprint.
- Workload evidence complete or revert (diagnostic only): bench rows
  for both arms matching each other, the workload (model hash,
  prompt/gen/threads/seed/...), timing samples, reps, tok/s/stddev;
  minimum 3 samples per arm; candidate ID/area must match treatment
  (and catalogue area/gain-kind/effort); workload model SHA-256 and
  shape fields required.
- Parser: partial-sample grouping is honest (`samples_complete`,
  `partial_samples_ts`, no fabricated sample set); cpu_mask,
  build_commit/build_number/build_type, n_parallel, backends, cpu/gpu
  info in the workload fingerprint; duplicate measurement IDs drop
  every row carrying them; aggregation bounds (reps/samples/stddev/
  derived tok/s).
- Bundle: hardlink/symlink input identity (input that IS the output,
  or a duplicate included inode) rejects; publish is atomic
  (temp + fsync + replace; failure leaves the prior bundle intact).
- Binary loader: memoryview format/itemsize/contiguity/shape
  contradictions reject; declared dtype/byte_order in JSON and
  `.f16/.f32/.f64` suffix vs dtype argument contradictions reject.

39 new round-5 tests; prior fixtures updated to complete evidence
(3 samples/arm, bench rows, treatment area) and SQLite-only learning.
Full suite: 288 passed.

## Round 4 — expert round-3 REVISE fixes (2026-12-17)

Fork build still blocked pending owner approval; clone untouched.
Expert round 3: 212/212 bundled, prior adversarial 84/101, new
adversarial 13/43 — evidence-pipeline round. Asserted outcomes are
gone; a contradictory keep is now unrepresentable:

- Explicit states: `ExperimentDraft` (evidence only — raw logits +
  timing samples, NO decision/gain fields) → independent
  `ExperimentVerifier` derives decision/gain from the evidence
  (binary logits compare, per-row argmax, workload vocab ==
  shape[-1], sample means/stddevs, gate) → immutable
  `VerifiedExperiment` (deep-frozen evidence, fingerprints computed
  once, validation re-derives the outcome) → SQLite commit
  (state=committed) → brain learns only verified committed records.
  Drafts/dicts/asserted decision/gain are rejected at every step;
  legacy unverified JSONL/SQLite rows never teach.
- Attempt ID required at draft, preserved through verify/commit/
  export; retry with a different timestamp is idempotent (identity
  excludes ts/state) in both SQLite and legacy JSONL. Legacy JSONL
  append repairs a missing trailing newline in the same write.
- `export_jsonl` refuses to overwrite its database/input (incl.
  WAL/journal and symlinks/hardlinks), writes atomically.
- Keep requires ok logits evidence, matching argmax rows, hashes,
  and workload vocab == logits shape[-1]; record validation
  re-derives decision, gain, reason and sample stats.
- Gate: zero gain never keeps (even at min_gain=0); recursive/deep
  workload descriptors fail closed, never RecursionError.
- Legacy logits harness: flat loader removed — shape is required
  (JSON declared/nested or raw with explicit shape); evaluation runs
  draft → verifier, no asserted tok/s.
- Parser: repeated measurements of one workload are grouped
  (samples concatenated, reps summed, tok/s re-derived);
  contradictory avg/stddev/reps vs samples, reps/n_reps,
  model_sha/model_sha256 and use_mmap/mmap aliases reject the row;
  non-finite values in unknown fields poison their row.
- GGUF: quantized tensors require first-dim (row) block alignment,
  empty arrays of unknown element type reject, signed-encoded
  general.alignment rejects (u32 only).
- Bundle: missing sources raise (default include never silently
  omits), output overwriting an input or landing inside an included
  source directory rejects, input untouched.

42 new round-4 tests; prior tests updated to the evidence pipeline.
Full suite: 249 passed.

## Round 3 — expert round-2 REVISE fixes (2026-12-17)

Fork build still blocked pending owner approval; clone untouched.
Expert round 2: 140/140 bundled, prior adversarial 51/57, new
adversarial 10/44 — canonical-record round:

- `ExperimentRecord`: unique attempt ID, workload and treatment
  fingerprinted separately (type-tagged canonical SHA-256), logits
  as validated shape/dtype/byte-order metadata, raw timing samples
  preserved grouped by arm, declared fingerprints recomputed.
- `compare_logits_binary`: exact byte-length validation, reshape by
  declared shape/dtype (f16/f32/f64, either byte order), finite
  check, per-row argmax, hashes — metadata feeds the record.
- Transactional SQLite `ExperimentLedger`: unique attempt IDs,
  validated records only, commit before any model update (brain
  learns only from committed records; JSONL path same ordering),
  exact replay idempotent, conflicting ID raises, JSONL export.
  Brain accepts a `.db`/`.sqlite` ledger path.
- One shared admissible domain for candidate priors, gate, brain,
  ledger and record: effort/risk in [0,1], gain in (-1, +1000%],
  keep requires a measured positive plausible gain.
- Parser: full original record preserved per row (model SHA, seed,
  n_depth, mmap, reps, raw samples), duplicate JSON keys reject,
  zero-work rows and non-bool flash_attn/use_mmap drop, NaN/Infinity
  literals poison only their own row.
- GGUF reader: unknown tensor types, block-divisibility, duplicate
  tensor names/metadata keys, empty names, alignment metadata
  validation, all-dtype bounds, overlapping tensor ranges.
- Bundle: missing tests directory raises, empty test files and
  case-colliding entries reject.
- Q8 twin docstrings: upstream-equivalence claims removed; still a
  rejected llama.cpp candidate vs NumPy/ggml.

198 Gas Giant tests pass (126 prior, one prior test updated for the
keep-requires-positive-gain domain, + 72 new). Full suite 210 passed
with 2 pre-existing engine failures in this environment (verified
identical on the pre-round tree).

## Round 2 — expert round-1 REVISE fixes (2026-12-17)

Fork build still blocked pending owner approval; clone untouched.
Expert round 1: 70/70 bundled, round-0 adversarial 24/24, new
adversarial 5/33 — gate hardening round:

- `compare_logits`: argmax is per-row (last axis), scalar logits
  rejected, huge ints and derived-error overflow fail closed.
- `decide`: workload descriptors required on both sides and
  canonically identical (True != 1); derived gain/noise/threshold
  must be finite — overflow reverts, never keeps.
- `parse_llama_bench`: full workload fingerprint (batch/ubatch,
  threads, KV types, model); malformed fields dropped without
  crashing; NaN/invalid stddev drops the row.
- Decision model: additive failure penalty (monotonic even with a
  negative posterior), attempts/failures/gains isolated by gain
  kind, canonical ledger dedup, single-write fsync appends, notes
  and gain magnitude validated.
- Bundle: reserved names (a second MANIFEST.json anywhere) and
  missing test files raise.
- GGUF: spec dtype is f32 (what the writer emits; f16 spec
  rejected), every tensor offset 32-aligned, header parser
  bounds-checks truncation/counts/strings/offsets.
- Dequant: int8/byte range and type validation everywhere;
  Copperhead Q8/Q4 kernels explicit-f32 (f16 scale widened, f32
  outputs) and remain rejected llama.cpp candidates vs NumPy/ggml.

140 tests pass (70 prior + 70 new adversarial).

## Round 1 prep — expert Revise fixes (2026-12-17)

Fork build still blocked pending owner approval; nothing was built or
run inside the clone. Fixed in Replicate instead:

- `compare_logits`: rejects NaN/inf/empty/ragged/shape-mismatch/
  non-numeric/bool logits and invalid tolerances; argmax must match
  (a flipped argmax is a different token, even inside tolerance).
- `decide`: genuine-bool correctness, finite positive throughput,
  threshold/noise validation, identical-workload requirement, noise
  margin + stddev accounted before keep.
- Q8_0 quantize: upstream-exact — float32 throughout, round-half-away
  (C `roundf`, not banker's), zero block gives zero scale/quants,
  stored scale is the f16 block value, trailing elements error.
- Decision model: explicit attempts, fail_rate bounded [0,1],
  gain kinds separate, corrupt/duplicate/null/NaN ledger lines dropped.
- Parser/bundle: llama-bench null/NaN/duplicate/missing rows dropped;
  bundle raises on missing/duplicate includes, strict-JSON benchmarks,
  manifest hashes every entry except MANIFEST.json itself, default
  bundle includes all tests.
- Ready code (not run in fork): tiny GGUF generator
  (`replicate/gguf_tiny.py`, deterministic, stdlib-only) and logits
  harness (`replicate/logits_harness.py`,
  `scripts/gas_giant_round1_prep.py`).

## Round 0 — control plane + kernel evidence (2026-12-17)

Built before touching the fork's build: candidate catalogue + online
bandit brain, keep/revert gate (correctness veto, ≥1% measured gain),
logits tolerance comparator, llama-bench JSON parser, bundle builder
with manifest + expert prompt, CLI (`replicate gas-giant plan|bundle`),
and reference kernels mirroring ggml op shapes (RMSNorm, softmax, RoPE,
Q8_0/Q4_0 dequant, silu, Q8_0 quantize) with Copperhead twins.

Differential verification at n=4096: max abs error 0 (rmsnorm,
dequant), ~3e-18 (softmax), ~4e-16 (silu) — semantics exact.

**Honest loss:** at n=4096 the Copperhead twins are *slower* than pure
Python (0.64–0.98×) — list conversion overhead dominates at that size,
and auto correctly stays near Python. This is the dot-product lesson
again: small kernels belong in C++/ggml, Copperhead wins where the
work per call is large (conversion tooling over whole tensors, string
workloads) or where generated Rust is linked directly via FFI with no
Python-list conversion in the path. Size/engine sweep (rmsnorm, n=4k..1M, list input): auto 0.87-0.97x,
explicit rust 0.29-0.39x, forward 0.77-1.05x. NumPy-array input is far
worse (declines to elementwise Python). Conclusion stands.

**Measured wins, same method, int-heavy tooling kernels at n=262144:**
quantize Q8_0 **3.14x** (136.3 -> 43.4 ms, quants bit-identical),
dequantize Q4_0 **1.71x** (28.8 -> 16.8 ms, exact). BPE pair-count
declined (untyped dict) at 0.88x — typed-dict rewrite is a round-1
candidate. Brain ranking was right: python-tooling first.

## Status / blockers

- Fork created, clone present, branch `gas-giant` — **build not yet run**:
  the cloned content tripped an execution-risk check; processing it
  (build/test/git inside the clone) needs the owner's explicit go-ahead
  naming that check. Everything not touching the clone is done.
- Next on approval: CPU Release build, upstream test subset, locally
  generated tiny GGUF, llama-bench baseline (prefill/decode tok/s),
  profile, then refinement rounds per catalogue order.

## Honest limits

- ggml's CPU kernels are hand-tuned SIMD; generated Rust beating them
  op-for-op is unlikely except where fusion/layout wins. The realistic
  wins: Python tooling (conversion is minutes of pure Python), fused
  ops, sampling, scheduling, and build hygiene. The loop's job is to
  find out which, with evidence, and revert the rest.
- Tiny-model tok/s does not predict large-model tok/s; it is a
  correctness + relative-throughput harness, nothing more.
