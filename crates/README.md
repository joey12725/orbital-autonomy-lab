# The shared engine

[Orbital Autonomy Lab](../README.md) · [Engine design](../docs/environment.md) · [Validation plan](../docs/scale-and-validation.md)

One headless Rust event loop owns causality at every scale. This page fixes the contracts between the crates, the Python package and the views. The design rationale lives in [docs/environment.md](../docs/environment.md). Where the two disagree, the design document states the intent and this page states what the code does.

## Layout

| Path | Depends on | Contents |
|---|---|---|
| `crates/oal-contract` | serde only | Time, identifiers, the local decision record, candidate menu, `Policy` trait, and the tensor, text and byte codecs. **No dependency on the engine.** |
| `crates/oal-core` | contract | The kernel. Event queue and ordering, world state, compute, communications, peer protocol, node-local knowledge, ground segment, power, heat, operations, ledger, digest, snapshot. |
| `crates/oal-orbit` | libm, serde | Circular J2 orbits, eclipse, ground visibility, inter-satellite line of sight, contact window generation and its exhaustive checks. No dependency on the kernel. |
| `crates/oal-scenario` | core, orbit, fleet-sample | Manifests (TOML), population binding by parent asset ID, the two fixtures, randomized scenario families. |
| `crates/oal-policy` | **contract only** | Rule policies. A policy crate that cannot name `oal_core` cannot read world truth. |
| `crates/oal-eval` | contract, core | Scores computed from the ledger after a run. |
| `crates/oal-conformance` | all | Golden fixtures, digests and cross-crate invariants. |
| `crates/oal-cli` | all | The `oal` binary. |
| `crates/oal-py` | all | `oal_engine`, the batched Python environment (PyO3, built with maturin). |
| `crates/oal-batch` | contract, core, scenario, policy, eval | The Rust core of `oal_engine.BatchEnv`: one engine per episode slot, advanced in parallel on a private rayon pool. Tested with the workspace; `oal-py` is a thin binding over it. |
| `experiments/fleet` | — | The existing hardware sampler, used as a library and left a standalone package. |
| `python/oal` | `oal_engine` | Experiment design, learners, datasets, statistics, reports. |
| `scenarios/` | — | Versioned manifests. |
| `views/` | — | Offline viewers that read one exported trace. |

## Time, identity and randomness

- `Time(i64)` and `Dur(i64)` count **microseconds** from the scenario epoch. Every event time is an integer. Fixture times are exact.
- `AssetId(u32)` is the parent fleet ID, the same number `fleet_sample::Fleet::sample` takes. Slices keep parent IDs. Ground stations, gateways and external relays are nodes with IDs at and above `0xF000_0000`.
- Every counter a node can observe is owner-local: message numbers, attempt ordinals and decision sequence numbers count per node. A global counter would leak hidden activity.
- Random draws are stateless and keyed by `(seed, process, asset or pair, semantic event identity, draw index)`. A retry cannot resample the weather, and one process cannot shift another's draws. No draw is keyed by a global event count.
- Transcendental functions come from the `libm` crate, never the platform, so digests are portable.

## Event order

Events are totally ordered by `(time, round, phase, kind, owner, subject, owner-local sequence)`. The key is content-derived. No insertion counter and no hash-map iteration order can reach it.

| Phase | What commits |
|---|---|
| `Finish` | Work and transfers completing, including one that ends exactly as its window closes |
| `Change` | Windows closing then opening, faults, threshold crossings, protective mode changes |
| `Deliver` | Messages handed to inboxes |
| `Timeout` | Timers still live after delivery. A reply at its timeout wins. |
| `Apply` | Commands rechecked, completed policy responses revalidated and applied |
| `Decide` | All simultaneous decisions exposed from one pre-action state |

A consequence at the same instant that targets an already-processed phase enters the next round. More than 64 rounds at one instant is an invalid zero-time cycle and fails the run. Every prediction carries the generation of what it predicts. A stale prediction is dropped and counted, never logged, so no job completes twice.

**Rounding goes against the benefit.** Protective edges fire early (reserve, hot limit, eclipse entry, window close). Beneficial edges fire late (completion, receipt, restore, eclipse exit, window open).

## State

Integer wherever a quantity is conserved: time in µs, bytes, work in micro-units of reference service, energy in microjoules with `i128` intermediates, power in milliwatts. Heat-store temperature is `f64` with a closed-form first-order solution and is quantized to millikelvin in every record. Integration is segment-additive, so a digest cannot depend on where commits fall.

## The decision boundary

A policy receives a `LocalRecord` and returns a `Choice`. Nothing else crosses.

- Each node owns a `Knowledge` store. Its only inputs are provisioned facts, local sensing, the node's own actions, its own timers and messages actually delivered to it. The record and the candidate menu are pure functions of that store.
- The record carries dated values: when sampled and when received. A missing receipt is `Unknown`, never absent.
- Peers appear under node-local aliases in a stable local order. Routing keys `(episode, node, sequence)` travel beside the record and are never model input.
- The engine assigns decision delay and resource cost from the manifest. The choice is revalidated when applied. Abstention, timeout, stale rejection and fallback are logged separately.
- Rule policies and external learners use the same `advance` / `submit` path.

```rust
pub trait Policy: Send {
    fn name(&self) -> &str;
    fn decide(&mut self, record: &LocalRecord) -> Choice;   // one instance per node, private memory
}
pub enum Boundary { Decisions(Vec<DecisionRequest>), Terminal }
impl Engine {
    pub fn advance(&mut self) -> Result<Boundary, EngineError>;
    pub fn submit(&mut self, responses: &[(DecisionKey, Choice)]) -> Result<(), EngineError>;
    pub fn snapshot(&self) -> Snapshot;                     // also `Engine: Clone` for forks
    pub fn digest(&self) -> Digest;
}
```

### Tensor layout `oal.obs/1`

One row per pending decision. Trailing dimensions are fixed. Values are finite `f32`, scaled to order one. Column names are exported by the engine (`feature_names`) and learners must treat columns as opaque.

| Array | Shape, dtype | Contents |
|---|---|---|
| `keys` | `[B,3] u64` | Episode index, node asset ID, node-local decision sequence. Routing only. |
| `self_job` | `[B,32] f32` | Local clock features, deadline slack, own queue and worker, energy and thermal margins, mode, the job in hand |
| `peers` | `[B,4,12] f32` | Per neighbor alias: link state, dated advertisement, ages, presence bits |
| `history` | `[B,8,8] f32` | Recent local events, newest last, with presence bit |
| `candidates` | `[B,8,12] f32` | Per menu entry: action type one-hot, target alias, locally estimated finish, staging and delivery slack, information age, cost |
| `valid` | `[B,8] bool` | Eligible menu entries. Padding is false. |

A choice is a menu index in `0..8`, or `-1` to abstain. Overflow beyond four peers or eight candidates is logged, never silently dropped from the physical world.

### Python environment `oal_engine.BatchEnv`

```python
env = BatchEnv(manifest_path_or_toml, num_episodes, controlled="all" | [role, ...], workers=0)
batch = env.reset(seeds)                 # u64[E]; advances every episode to its first barrier
batch = env.step(choices)                # i16[B] for the rows of the previous batch, in order
batch.keys, batch.self_job, batch.peers, batch.history, batch.candidates, batch.valid
env.done                                 # bool[E]
env.outcomes()                           # dict of arrays for episodes that ended since the last call
env.records_json(rows=None)              # canonical local records of the current batch, one JSON string each
env.snapshot(episode) -> bytes; env.restore(episode, blob)
env.feature_names; env.schema_digest; env.num_episodes
```

`step` applies the submitted choices, then advances every unfinished episode to its next decision barrier or its end, in parallel across episodes and with the GIL released. Rows are sorted by episode, time, node and sequence. Nodes that are not `controlled` are decided inside Rust by the manifest's rule policy. `outcomes()` returns at least `episode`, `seed`, `split_share`, `on_time_share`, `offered_value`, `decisions`, `fallbacks`, `hard_violations` and `digest`. No reward is visible before an episode ends.

**As built.** The constructor also takes `overrides`, a dict of dotted manifest keys to values (`{"scenario.params.return_window_s": 12, "policy.default": "local_only"}`); `manifest` may be a path or TOML text. `controlled=[]` leaves every node to the rule policy, so a whole episode runs inside Rust during `reset`. A choice is `-1` or the index of a valid menu entry of its row; anything else, or a wrong number of choices, raises `ValueError` before any episode changes. `step` after `restore` without `observe` raises `RuntimeError`. An engine error or panic in one episode marks that slot done without an outcome and raises `RuntimeError` after every other episode has advanced. Results do not depend on `workers`. Uncontrolled nodes are answered at the same barrier, from the same pre-action state and through the same `submit` call as controlled ones; rule-policy instances keep no memory, so a snapshot of the engine is the whole episode.

Extensions the Python learners use:

| Name | Meaning |
|---|---|
| `batch.time_us` | `i64[B]`, each row's node-local observation time in µs. Harness metadata, not a model input. |
| `keys[:, 0]`, `outcomes()["episode"]` | The slot index `0..E-1`. A snapshot restored into another slot reports the new slot. |
| `env.shapes` | Block name to the shape of one row without the batch axis, from the `oal-contract` tensor constants. Learners size themselves from it. |
| `env.feature_names` | Block name to its column names, in layout order. |
| `env.last_applied` | `i16` per row of the batch passed to the last `step`: the menu index applied after revalidation and fallback, or `-1` when no menu entry was applied (rejected as stale, fallback action not on the menu, or the episode ended first). A row whose application is still pending when `step` returns, because the decision delay outlasts the gap to the next barrier, carries the index that will be applied unless revalidation rejects it. |
| `env.observe()` | The current batch without advancing. Required after `restore`. |
| `env.reset_episodes(indices, seeds)` | Restarts the listed slots and returns the whole current batch, so a trainer can keep every slot busy. |
| `env.reseed_future(episode, salt)` | Re-keys every exogenous random draw that slot makes from now on (`Engine::reseed_future`). Draws already made and the ledger so far are untouched. Salt 0 is the episode's own future; the same salt gives the same future. |
| `env.rule_choices(name=None)` | `i16[B]`, what a rule policy (named, or the manifest's per role) chooses on each row. |
| `outcomes()["end_time_us"]` | Engine time at the end of the episode. |
| `outcomes()["decision_outcomes"]` | Per finished episode, `{(node asset ID, node-local seq): (qualifying on-time receipt for that decision's job, the executing node crossed its reserve)}`, computed from the ledger after the episode by `oal_eval::labels`. Never readable before the end. |
| other outcome keys | `abstentions`, `stale_choices`, `timed_out`, `split_delivered`, `on_time_cohort`, `cohort_jobs`, `duplicate_receipts`. `hard_violations` counts failed end-of-episode invariant checks (0 or 1). |
| `env.rust_seconds`, `env.workers`, `env.physics_digest` | Wall seconds spent in the core with the GIL released; pool size; the manifest's physics digest. |
| `oal_engine.rule_policies()`, `oal_engine.shapes()`, `oal_engine.feature_names()` | Module-level metadata. |

## Ledger, digest and capture

Every committed change appends one record: sequence, time, phase, kind, actor, subject, cause, sampled and received times, bytes, resource deltas, outcome, and which nodes observed it. The run digest is a BLAKE3 chain over the canonical bytes of each record, computed before any sink sees the record. Capture level, batching and worker count cannot change it. A sink receives `&Record` and returns nothing.

Trace export `oal.trace/1` is a directory: `header.json` (schema, units, time origin, manifest digests, chain head, label), `events.jsonl`, `decisions.jsonl` (record, menu, choice, delay, applied or fallback) and `segments.jsonl` for geometric runs. The four views read this and nothing else.

## Manifests

A manifest has five independently versioned and digested blocks: `scenario` (mission, contacts, jobs, faults, ground, treatments), `population`, `fidelity`, `policy`, `capture`. The physics digest covers the first four. Capture is excluded. Interventions and hidden causes live under `scenario.private` and never reach a record.

Turning a constraint off is a scenario treatment, never a fidelity setting. The two acceptance fixtures declare `power = "unconstrained"` and `thermal = "unconstrained"`.

## Invariants the suite enforces

1. Both fixtures: on-time counts `min(6,W)`, `min(22,W)`, `min(24,W)` for every `W` in `0..=30`, and all twelve cells of the job 42 table.
2. Bytes, energy and work are conserved. Terminals are exclusive. One credit per job ID.
3. The local decision record at minute 25 is byte-identical across the three hidden causes.
4. Changing hidden traffic on the far side of a cut leaves the island's records and actions identical until a causal message arrives.
5. Digest equality: run twice, capture off and full, one worker and many, snapshot then continue, and the six roles embedded in a causally disjoint larger parent.
6. A stale-generation command has no effect. A current-generation command in a healthy control succeeds.

## Checks

```sh
./check.sh            # format, lint, Rust tests, Python lint and tests
```
