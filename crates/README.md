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
| `crates/oal-cli` | all | The `oal` binary, `oal-mission` (Experiment E) and `oal-judgment` (Experiment C's episodes and forks, and the judgment parents of Experiment F's corpus). |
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
- Random draws are stateless and keyed by `(seed, process, asset or pair, semantic event identity, draw index)`. A retry cannot resample the weather, and one process cannot shift another's draws. No draw is keyed by a global event count. A private message injection's draw is keyed by the message's identity and a stable hash of the injection's own fields, never its position in the list, so adding an unrelated injection changes no other fate. A receipt's identity includes the custody it acknowledges (`input` or `result`). An injection may name that custody instead of an attempt (`custody = "input"` with no attempt and no `nth`); it then covers every attempt, and its coin is drawn per sender, recipient, job, custody and the receipt's occurrence among those, whatever the attempt ordinal. The split families' receipt loss uses this form, so it hits input receipts only and a receipt common to two policies gets the same coin under both.
- After the epoch every exogenous draw goes through one place (`Kernel::exogenous_below`, a probabilistic message injection's coin), and only there does the future salt (`Engine::reseed_future`) reach a run. `Engine::log_draws` records those draws on one engine copy (key, threshold, outcome; observation only, not part of a snapshot, no change to any record or digest), and `Engine::draws_agree(draws, salt)` says whether each would fall the same way under another salt. When it does for every draw a run made, the same run under that salt takes exactly the same path. The placement planner (`oal_batch::placement`) uses this to run a fork once for the salts of a block that it provably cannot tell apart.
- Transcendental functions come from the `libm` crate, never the platform, so digests are portable. One exception sits outside the kernel: `experiments/fleet` samples hardware with the platform's `f64` functions, and a scenario's resolved hardware depends on them. `oal-conformance/tests/golden.rs` pins resolved fleet hardware so a platform that samples differently fails loudly.
- A link is identified by its unordered pair of assets. The world stores it with the lower asset first and in pair order, so the order and orientation of a manifest's link list cannot change a run.
- A node's peer aliases are a permutation of its neighbours keyed by `(seed, node, peer)`, not declaration order. At most 256 peers get an alias (`MAX_ALIASED_PEERS`). Neighbours beyond that are logged as `PeerUnaliased` and never named, so an alias never wraps onto another peer.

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

A consequence at the same instant that targets an already-processed phase enters the next round. Scheduling an event in the past is a kernel bug and panics. From round 64 at one instant, a round whose semantic fingerprint repeats is an invalid zero-time cycle and fails the run. The `round_ceiling` backstop counts rounds without progress, where progress is a new low in open jobs at that instant, so a burst of N simultaneous jobs on one node may take about N rounds. Every prediction carries the generation of what it predicts. A stale prediction is dropped and counted, never logged, so no job completes twice.

**Rounding goes against the benefit.** Protective edges fire early (reserve, hot limit, eclipse entry, window close). Beneficial edges fire late (completion, receipt, restore, eclipse exit, window open).

## State

Integer wherever a quantity is conserved: time in µs, bytes, work in micro-units of reference service, energy in microjoules with `i128` intermediates, power in milliwatts. Heat-store temperature is `f64` with a closed-form first-order solution and is quantized to millikelvin in every record. Integer integration is segment-additive. The heat store's closed form is not bit-exact under subdivision, so a node's energy and heat stores settle, and its latches are evaluated, only at that node's own input changes and edges; every other read projects without committing. A digest therefore cannot depend on where another node's events fall. Energy used per node accumulates in `u128` nanojoules and never saturates.

## The decision boundary

A policy receives a `LocalRecord` and returns a `Choice`. Nothing else crosses.

- Each node owns a `Knowledge` store. Its only inputs are provisioned facts, local sensing, the node's own actions, its own timers and messages actually delivered to it. The record and the candidate menu are pure functions of that store.
- The record carries dated values: when sampled and when received. A missing receipt is `Unknown`, never absent.
- A ground forecast becomes knowledge when it is issued. An issue at or before the epoch is provisioned; a later one is scheduled and logged as `ForecastReceived`. A station's issue replaces that node's earlier forecasts of the station, and an older issue never replaces a newer one.
- A node routes results to ground only along a forecast contact of its own or a neighbour's advertised ETA. A ground link that is up but has no forecast is not a route.
- `scenario.epoch_adverts` provisions adverts a node already holds at the epoch: the sender's genuine advert at the epoch (before the epoch the world is its initial state, provisioned forecasts included), dated `sampled <= 0` and received at the epoch. Endpoints must be linked satellites, the advert must not have expired at the epoch, and a `(sender, to)` pair appears once. Delivery triggers no decision and writes no record; the expiry timer is armed as for any advert. The split generator provisions one from every island node to each island neighbour linked at the epoch when every island node's adverts are delayed by an age (`stale_all`), sampled at minus that age, so the age changes only how old the held state is.
- Peers appear under node-local aliases in a stable local order. Routing keys `(episode, node, sequence)` travel beside the record and are never model input.
- The engine assigns decision delay and resource cost from the manifest. The choice is revalidated when applied. Abstention, timeout, stale rejection and fallback are logged separately.
- Rule policies and external learners use the same `advance` / `submit` path.
- `submit` checks the whole batch before applying any of it. An unknown key (`UnknownKey`) or a key repeated in one batch (`DuplicateKey`) rejects the batch and leaves the engine unchanged.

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

### What the menu shows when a worker is paused

The estimator is total: it returns for every record, its time arithmetic is checked, and a span the engine reports as `Dur::MAX` (a paused, shed or stalled worker's `service` and `backlog`, own or advertised) is unbounded, so everything derived from it is absent.

- **Paused self** (compute scale 0 in nominal mode: a throttle to 0, or the payload shed at the power reserve). `RunLocal` stays on the menu, because committing to the local queue is still allowed and the job runs when the scale returns. Its `finish`, `staged` and `slack` are absent, and its energy estimate saturates when the payload draw is nonzero. Limited and safe modes never offer `RunLocal`.
- **Paused peer** (an advert with unbounded `service` or `backlog`, for example a neighbour in safe mode). The offer stays on the menu while the advert shows workers, because the peer can still accept and buffer the input. Its `finish`, `staged` and `slack` are absent; `info_age` and transfer energy are present.
- **Undeliverable.** `slack` is absent when no ground route is known, or when the route is the node's own contacts and no known contact can carry the whole result between its staging time and the contact's close. A transfer ending exactly at the close counts. A transfer is never assumed to resume across contacts. A neighbour's advertised return has an opening and no close, so a result handed to it is assumed to go at that opening.

### Tensor layout `oal.obs/2`

One row per pending decision. Trailing dimensions are fixed. Every value is a finite `f32` in [-1, 1]. Each column has a name, a one-line meaning and a scale; the layout as built is exported by `oal_contract::tensor::layout_json` and committed as [`oal-contract/fixtures/layout.json`](oal-contract/fixtures/layout.json). Learners must treat columns as opaque.

| Array | Shape, dtype | Contents |
|---|---|---|
| `keys` | `[B,3] u64` | Episode index, node asset ID, node-local decision sequence. Routing only. |
| `self_job` | `[B,105] f32` | Squashed clock and time to answer, trigger one-hot, mode one-hot, own queue and workers, own backlog and service with `*_bounded` bits, energy and thermal state with presence bits, provisioned draws, the best known ground route, the job in hand, two forecast slots (opening, close, length, rate, issued age) and four attempt slots (worker, sent age, state one-hot, evidence age, query pending), each with a presence bit |
| `peers` | `[B,4,27] f32` | Per neighbour alias: link one-hot, rates, delay, own outbound queue, last heard, and the dated advert (sampled and received ages, workers, spare slots, queue, reserved, backlog and service with `*_bounded` bits, ground return and hops), with presence bits |
| `history` | `[B,8,29] f32` | Recent local events, newest last: age, kind one-hot, peer and job with presence bits |
| `candidates` | `[B,8,18] f32` | Per menu entry: action one-hot, target alias, duplicate, procedure number, estimated finish, staging and slack each with a presence bit, information age with a presence bit, energy, displaces local work |
| `valid` | `[B,8] bool` | Eligible menu entries. Padding is false. |

Scales: a flag is 0 or 1; a signed quantity `x` (times are taken relative to the decision time) is `x/(|x|+k)`; a count or size `n` is `n/(n+k)`; a fraction in parts per million is clamped to [0, 1]; an alias `a` is `(a+1)/4`, 0 for none. Each column's `k` is in the layout. A value column is 0 whenever its presence or `*_bounded` column is 0, so absent and zero never collide. The schema digest covers the layout name, every block shape and every column name and scale.

A choice is a menu index in `0..8`, or `-1` to abstain. Overflow beyond four peers or eight candidates is logged, never silently dropped from the physical world. The current menu rules build at most `2 + 4` entries (run here, one offer or query per peer, defer), so the last two candidate rows are padding until procedures are offered.

### The record in each codec

Every field of a `LocalRecord`, by the JSON path `to_json` emits (use these names; `[]` is every element of a list), against the text and tensor codecs. JSON is derived from the record structs and the canonical bytes write every field in declaration order, so both carry every field. The canonical, text and tensor encoders name every field of every record struct, so a new field does not compile until each has a decision, and `oal-contract/tests/codec_parity.rs` checks that this table covers every field and that changing a field changes the text and the tensor columns listed. The routing key (`DecisionKey`) is in no codec. Machine-readable fixtures for consumers outside Rust, with the field names to use, are in [`oal-contract/fixtures/`](oal-contract/fixtures/README.md).

<!-- record-codec-table:begin (generated by crates/oal-contract/tests/codec_parity.rs) -->

| JSON field | Text | Tensor |
|---|---|---|
| `schema` | `oal.record/N` header | none: fixed by the layout version; `validate` admits one schema |
| `kind` | header word (`placement`) | none: one kind; a second kind needs its own layout |
| `trigger` | `trigger=` | `self_job.trigger_*` |
| `now` | `now=`; every age is taken from it | `self_job.clock` |
| `due` | `due=` | `self_job.due_in` |
| `own.mode` | `self mode=` | `self_job.mode_*` |
| `own.config_gen` | `gen=` | `self_job.config_gen` |
| `own.workers` | `self workers=` | `self_job.workers` |
| `own.busy` | `busy=` | `self_job.busy` |
| `own.queue_len` | `self queue=` | `self_job.queue_len` |
| `own.backlog` | `self backlog=` (`unbounded` when paused) | `self_job.backlog_bounded`, `self_job.backlog` |
| `own.service` | `self service=` (`unbounded` when paused) | `self_job.service_bounded`, `self_job.service` |
| `own.throttle_ppm` | `throttle=` | `self_job.throttle` |
| `own.soc_ppm` | `soc=` (`-` when not sensed) | `self_job.soc_present`, `self_job.soc` |
| `own.reserve_ppm` | `reserve=` | `self_job.reserve` |
| `own.temp_mk` | `temp=` (`-` when not sensed) | `self_job.temp_present`, `self_job.temp_margin` |
| `own.hot_limit_mk` | `hot_limit=` | `self_job.hot_limit`, `self_job.temp_margin` |
| `own.storage_free` | `storage_free=` | `self_job.storage_free` |
| `own.terminals_free` | `terminals_free=` | `self_job.terminals_free` |
| `own.staged_results` | `staged=` | `self_job.staged_results` |
| `own.unplaced` | `unplaced=` | `self_job.unplaced` |
| `own.lease` | `lease=` | `self_job.lease` |
| `own.payload_mw` | `payload=` | `self_job.payload_power` |
| `own.radio_mw` | `radio=` | `self_job.radio_power` |
| `job.alias` | `job jN` | `history.is_job_in_hand` |
| `job.value` | `value=` | `self_job.job_value` |
| `job.deadline` | `deadline=` | `self_job.deadline_in` |
| `job.input_bytes` | `input=` | `self_job.input_bytes` |
| `job.result_bytes` | `result=` | `self_job.result_bytes` |
| `job.work` | `work=` | `self_job.work` |
| `job.held_since` | `held_since=` | `self_job.held_age` |
| `job.copies_outstanding` | `copies=` | `self_job.copies_outstanding` |
| `attempts[].peer` | `attempt at=` (`self` for local) | `self_job.attempt*_local`, `self_job.attempt*_peer` |
| `attempts[].sent` | `sent=` | `self_job.attempt*_sent_age` |
| `attempts[].state` | `state=` | `self_job.attempt*_unknown`, `self_job.attempt*_confirmed`, `self_job.attempt*_denied`, `self_job.attempt*_completed` |
| `attempts[].evidence_at` | `evidence=` (`-` when none) | `self_job.attempt*_evidence_present`, `self_job.attempt*_evidence_age` |
| `attempts[].query_pending` | `query_pending=` | `self_job.attempt*_query_pending` |
| `peers[].alias` | `peer pN` | row index of `peers` |
| `peers[].link` | `link=` | `peers.link_*` |
| `peers[].rate_out` | `out=` | `peers.rate_out` |
| `peers[].rate_in` | `in=` | `peers.rate_in` |
| `peers[].delay` | `delay=` | `peers.delay` |
| `peers[].out_queue_bytes` | `queued=` | `peers.out_queue_bytes` |
| `peers[].inflight` | `inflight=` | `peers.inflight` |
| `peers[].pending` | `pending=` | `peers.pending` |
| `peers[].pending_bytes` | `pending_bytes=` | `peers.pending_bytes` |
| `peers[].advert` | `advert(...)` or `advert=-` | `peers.advert_present` |
| `peers[].advert.sampled` | `sampled=` and `age=` | `peers.advert_age` |
| `peers[].advert.received` | `received=` | `peers.advert_received_age` |
| `peers[].advert.workers` | advert `workers=` | `peers.workers` |
| `peers[].advert.spare_slots` | `spare=` | `peers.spare_slots` |
| `peers[].advert.queue` | advert `queue=` | `peers.queue` |
| `peers[].advert.reserved` | `reserved=` | `peers.reserved` |
| `peers[].advert.backlog` | advert `backlog=` (`unbounded` when paused) | `peers.backlog_bounded`, `peers.backlog` |
| `peers[].advert.service` | advert `service=` (`unbounded` when paused) | `peers.service_bounded`, `peers.service` |
| `peers[].advert.ground_eta` | `eta=` (`-` when none) | `peers.eta_present`, `peers.eta_in` |
| `peers[].advert.ground_hops` | `hops=` | `peers.hops` |
| `peers[].last_heard` | `heard=` (`-` when never) | `peers.heard_present`, `peers.heard_age` |
| `forecasts[].issued` | `issued=` | `self_job.forecast*_issued_age` |
| `forecasts[].opens` | `opens=` | `self_job.forecast*_opens_in`, `self_job.forecast*_length` |
| `forecasts[].closes` | `closes=` | `self_job.forecast*_closes_in`, `self_job.forecast*_length` |
| `forecasts[].rate` | `rate=` | `self_job.forecast*_rate` |
| `history[].at` | `event at=` | `history.age` |
| `history[].kind` | event kind word | `history.kind_*` |
| `history[].peer` | event `pN` | `history.has_peer`, `history.peer` |
| `history[].job` | event `jN` | `history.has_job`, `history.is_job_in_hand` |
| `candidates[].id` | `option N` | row index of `candidates` |
| `candidates[].action` | `option N <action>` | `candidates.run_local`, `candidates.offer`, `candidates.query`, `candidates.defer`, `candidates.procedure`, `candidates.target`, `candidates.duplicate`, `candidates.procedure_id` |
| `candidates[].estimate.finish` | `finish=` (`-` when absent) | `candidates.finish_present`, `candidates.finish_in` |
| `candidates[].estimate.staged` | `staged=` (`-` when absent) | `candidates.staged_present`, `candidates.staged_in` |
| `candidates[].estimate.slack` | `slack=` (`-` when absent) | `candidates.slack_present`, `candidates.slack` |
| `candidates[].estimate.info_age` | `age=` (`-` when absent) | `candidates.info_age_present`, `candidates.info_age` |
| `candidates[].estimate.energy_uj` | `energy=` | `candidates.energy` |
| `candidates[].estimate.displaces_local` | `displaces=` | `candidates.displaces_local` |

<!-- record-codec-table:end -->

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

**As built.** The constructor also takes `overrides`, a dict of dotted manifest keys to values (`{"scenario.params.return_window_s": 12, "policy.default": "local_only"}`); `manifest` may be a path or TOML text. `controlled=[]` leaves every node to the rule policy, so a whole episode runs inside Rust during `reset`. A choice is `-1` or the index of a valid menu entry of its row; anything else, or a wrong number of choices, raises `ValueError` before any episode changes. `step` after `restore` without `observe` raises `RuntimeError`. An engine error or panic in one episode marks that slot done without an outcome and raises `RuntimeError` after every other episode has advanced; no known input causes one, and the isolation stays as defence in depth. Results do not depend on `workers`. Uncontrolled nodes are answered at the same barrier, from the same pre-action state and through the same `submit` call as controlled ones; rule-policy instances keep no memory, so a snapshot of the engine is the whole episode.

Extensions the Python learners use:

| Name | Meaning |
|---|---|
| `batch.time_us` | `i64[B]`, each row's node-local observation time in µs. Harness metadata, not a model input. |
| `keys[:, 0]`, `outcomes()["episode"]` | The slot index `0..E-1`. A snapshot restored into another slot reports the new slot. |
| `outcomes()["digest"]` | The ledger chain head. It depends on the seed even when a manifest draws nothing at random, because peer aliases are a permutation keyed by the seed; scores do not. |
| `env.shapes` | Block name to the shape of one row without the batch axis, from the `oal-contract` tensor constants. Learners size themselves from it. |
| `env.feature_names` | Block name to its column names, in layout order (`oal_contract::feature_names`). |
| `env.layout_json`, `oal_engine.layout_json()`, `oal_engine.schema_digest()` | The layout document `oal_contract::tensor::layout_json` (the same JSON as [`oal-contract/fixtures/layout.json`](oal-contract/fixtures/layout.json)) and its digest. `oal-batch` tests that its shapes and names are this document's. `oal.env.native_layout()` parses it. |
| `env.last_applied` | `i16` per row of the batch passed to the last `step`: the menu index applied after revalidation and fallback, or `-1` when no menu entry was applied (rejected as stale, fallback action not on the menu, or the episode ended first). A row whose application is still pending when `step` returns, because the decision delay outlasts the gap to the next barrier, carries the index that will be applied unless revalidation rejects it. |
| `env.observe()` | The current batch without advancing. Required after `restore`. |
| `env.reset_episodes(indices, seeds)` | Restarts the listed slots and returns the whole current batch, so a trainer can keep every slot busy. |
| `env.reseed_future(episode, salt)` | Re-keys every exogenous random draw that slot makes from now on (`Engine::reseed_future`). The salt changes only the seed of each draw, never its key, so an injection's draw stays keyed by the message and the injection's own fields and an unrelated injection still shifts nothing. Draws already made and the ledger so far are untouched. Salt 0 is the episode's own future; the same salt gives the same future. The salt is part of a snapshot. |
| `env.plan_row(episode, row, fixed, rule, salts, eligible, depth, reuse=True)` | Values every candidate of one eligible row (a node in `eligible` with at least two valid entries) by forks and picks one, without changing the slot (`oal_batch::placement`). Each fork is a copy re-keyed with a salt of the block before it advances (salt 0 is refused); depth 1 runs the rule to the end, depth 2 plans every later eligible row by one-step lookahead. `fixed` holds the earlier rows of the barrier as `(row, choice)`. A candidate unsafe under any salt is excluded; ties within 1e-9 keep the rule, then the lowest index. `reuse` lets a continuation stand for one that provably ends in the same leaf (salt agreement, the rule's own path); off, every continuation runs and the values are the same. Used by the exploratory placement screen ([docs/placement-screen.md](../docs/placement-screen.md)). |
| `env.rule_choices(name=None)` | `i16[B]`, what a rule policy (named, or the manifest's per role) chooses on each row. |
| `outcomes()["end_time_us"]` | Engine time at the end of the episode. |
| `outcomes()["decision_outcomes"]` | Per finished episode, `{(node asset ID, node-local seq): (qualifying on-time receipt for that decision's job, the executing node crossed its reserve)}`, computed from the ledger after the episode by `oal_eval::labels`. "Qualifying" is decided by the code that counts `split_delivered`, over the frozen cohort `Summary.cohort`. "Crossed its reserve" means a `PayloadShed` or `BusSafeEntered` record for that node. Never readable before the end. |
| other outcome keys | `abstentions`, `stale_choices`, `timed_out`, `split_delivered`, `on_time_cohort`, `cohort_jobs`, `duplicate_receipts`. `hard_violations` counts failed end-of-episode invariant checks (0 or 1). |
| `env.rust_seconds`, `env.workers`, `env.physics_digest` | Wall seconds spent in the core with the GIL released; pool size; the manifest's physics digest. |
| `oal_engine.rule_policies()`, `oal_engine.shapes()`, `oal_engine.feature_names()` | Module-level metadata. |
| `env.restore_many(blobs, plan)` | Restores and reseeds several slots in one call: `plan` lists `(slot, blob index, salt)`. The same as `restore` then `reseed_future` per slot. Experiment F's generator forks with it. |
| `env.run_to_end_with_rule(name=None)` | Steps every unfinished slot to its end with one rule inside Rust, without building observation batches; returns the number of decisions. The same as stepping with `rule_choices(name)` until the batch is empty. |
| `env.fork_outcomes(focal_keys)` | For each slot that ended, `(slot, split_share, hard_violations, digest, (qualifying, crossed) or None)` with the decision outcome looked up only for `focal_keys[slot]`: the fork teacher's compact form of `outcomes()`. |
| `env.reset_mixed(episodes, seeds)` | Gives every slot its own pre-resolved `SplitEpisode` and starts it from its seed (Experiment D's mixture environment). |
| `oal_engine.SplitFamilies(dir)`, `oal_engine.JudgmentFamily(file)` | The split families of a directory, or Experiment C's judgment family, loaded once. `manifest(...)` returns the exact text `oal episode` or `oal-judgment manifest` prints; `episode(...)` and `episode_with_text(...)` return a `SplitEpisode` resolved in process through the generator's TOML text path (`oal_batch::generate`), which `BatchEnv` accepts in place of a manifest without parsing it again. `Family::episode_direct`, which `oal sweep` uses, is a separate builder that never renders TOML. |
| `oal_engine.project_record(record_json, treatment)` | The record a learner under `full`, `no_fresh` or `no_msgs` sees (`oal_policy::ablation::project`, Experiment C's one projection). |
| `oal_engine.record_tensors(record_json)` | The contract tensors of one record (`oal_contract::to_tensors`), padding included. |
| `oal_engine.rule_choice(spec, record_json)` | The menu index a rule spec chooses on one record, `-1` when it abstains. |

The fast paths above (`restore_many`, `run_to_end_with_rule`, `fork_outcomes`, the in-process episodes) each have a plain equivalent. Experiment F's audit regenerates its sample on the plain ones only (`f_audit.reference_parent`: the binaries' text, `restore` and `reseed_future` per slot, Python stepping with `rule_choices`, `outcomes()`), so a defect in a fast path changes the generator's rows and not the reference rows, and the audit reports it.

## Ledger, digest and capture

Every committed change appends one record: sequence, time, phase, kind, actor, subject, cause, sampled and received times, bytes, resource deltas, outcome, and which nodes observed it. The run digest is a BLAKE3 chain over the canonical bytes of each record, computed before any sink sees the record. Capture level, batching and worker count cannot change it. A sink receives `&Record` and returns nothing. A snapshot and a fork keep the capture level; neither keeps the sink.

Causes chain a decision to its trigger: `DecisionRaised` names the record that first triggered the node's decision, `DecisionApplied` names its `DecisionRaised`, and the first effect of the choice names its `DecisionApplied`.

Scores (`oal_eval`) come from the ledger alone. The split cohort is frozen at the cut: jobs whose input is held on the island at `cut_start` and not yet finished, plus jobs released on the island during the cut, the half-open interval `(cut_start, cut_end)`. A job released at the instant the cut ends is not in the cohort: no attempt of positive length can start and finish inside the cut. A job qualifies when an island node started its attempt at or after `cut_start`, finished it at or before `cut_end`, and the result reached ground at or before its deadline (inclusive, to the microsecond). Recovery time and control bytes per useful result count only on-time cohort credits.

The split funnel (`oal_eval::funnel`, protocol Figure A2) counts each cohort job once per stage, linked by attempt. *Finished*: some attempt started and finished on one island node inside the cut. *Staged by the cut end*: such an attempt's result was, by `cut_end`, held at, queued to or forwarded to the node or relay that carries it off the island (an island node with a contact to a non-island node, or a non-island peer), earlier onward transmission included. *Staged by the deadline*: the same through the job's deadline. *Accepted*: its on-time ground credit came from such an attempt; the accepted value is the split value. Accepted is a subset of staged by the deadline, which is a subset of finished. An accepted result first staged after the cut end is counted separately (`value_accepted_staged_after_cut`), so staging by the cut end nests exactly when that value is zero. All on-time value of the cohort, wherever and whenever computed, is `on_time_value` and is not a funnel stage.

The offline feasibility bound (`oal_eval::feasibility_bound`) reads only the scenario, so it refuses a scenario whose cut does not start at the epoch or that releases a job before it; otherwise its cohort is exactly the scorer's.

Trace export `oal.trace/1` is a directory: `header.json` (schema, units, time origin, manifest digests, chain head, label), `events.jsonl`, `decisions.jsonl` (record, menu, choice, delay, applied or fallback) and `segments.jsonl` for geometric runs. The four views read this and nothing else. As built (`oal_eval::trace`, [views/README.md](../views/README.md)) it also holds `observations.jsonl` (each node's observation stream, passed to a sink at capture level full), `provision.json`, `jobs.json`, `kinds.json` and, for scripted contacts, `topology.json`.

- **Header.** `run` records what ran: the manifest, seed, resolved policy, every scenario parameter after overrides (string parameters such as `hidden` included), the `--set` overrides in order (`overrides`) and the `--policy` name (`policy_override`). `oal run --policy NAME` is applied to the manifest (default policy set, role policies cleared) before it is resolved, so the policy digest is the digest of the policy that ran: `--policy trust` and `--set policy.default=trust` give the same header digests. `partial: true` marks an export taken before `episode_end`. The notes state that storage deltas cover job inputs only, plus custody releases: result custody carries no storage delta, so summing `delta.storage` does not give occupancy and can go negative.
- **Provision.** A ground station's line also carries `operator` when the scenario has operations: the staleness limit and the last report the operator held per satellite, built from the scenario's operator spec by the rule the kernel applies at the first advance.
- **Verification.** `oal trace verify DIR [--expect DIGEST]` recomputes the chain from the exported records, compares it with the header and, with `--expect`, with a digest from outside the trace. It then checks every other file against the chain: each decision line against its hash, its raised and applied records and its menu, and its action, status, reason and delay against the recorded outcome; at capture level full, a line for every applied decision; every deciding node's records rebuilt from its provision and observations; each observation anchored to a record its node observed; jobs against release and ground-receipt records; window indices and forecast sizes against `topology.json`; and a final `episode_end`, whose count of credits matches, unless the header says `partial`. A bundle with malformed or non-canonical base64 is an error, never a panic.
- **Replay.** `oal trace replay CHOICES --out DIR [--manifest FILE] [--expect DIGEST]` re-runs one batch episode from `oal.choices/1`: `{"schema": "oal.choices/1", "manifest", "overrides", "seed", "episode", "controlled", "digest", "choices": [{"node", "seq", "choice"}]}`. `choices` lists, for the slot, every row the driver submitted (node and sequence from the `keys` columns, the submitted menu index or `-1` to abstain; not `last_applied`, since an abstention and a pick of the fallback's entry record different outcomes); `controlled` is `null` for every node or the controlled roles; `digest` is the slot's `EpisodeOutcome.digest`. Uncontrolled nodes run the manifest's rule policies, submitted in the batch's order. The trace is written only if the chain head equals the expected digest and the trace verifies (`oal_eval::trace::replay`, `crates/oal-batch/tests/trace_replay.rs`). On the Python side `oal.choices.choice_plans(rollout, manifest, controlled=..., overrides=...)` builds one file per slot from an `oal.env.collect_episodes` rollout and `write_choices` writes it (`python/tests/test_trace_replay_choices.py` drives split24 by a rule through the batch environment, replays it to the same digest and verifies with `--expect`).

## Links, placement and result custody

- A contact window with `end <= start`, or one wholly before the epoch, carries nothing: it is logged `WindowSkipped` and the next window is scheduled. A window that closes while its link is still acquiring is sensed `Down` at both ends.
- Routing, in the engine and in the contract's estimator, considers only neighbours whose link the node senses `Up`. An advert's route expires with the advert; the expiry is a node-local timer.
- A holder's offer is answered within `query_timeout` plus two link delays, or withdrawn (`AttemptWithdrawn`, `Expired`) and the job reopens. An outbox attempt is withdrawn the same way when its peer's advert expires. Attempts still in the outbox, offered, or accepted with the input not yet transmitting are withdrawn (`Duplicate`) once the job's result is in hand.
- A worker's reservation is a lease: released (`ReservationReleased`) when it reports the input missing, or when the input has not arrived by `receipt_timeout` plus the input's airtime, `query_timeout` and two link delays.
- Every result message carries a per-copy transfer number. Only a receipt from the peer the copy was sent to, echoing that number, releases custody (`CustodyReleased` names that peer). A copy whose receipt is overdue after `receipt_timeout` is sent again (`ResultRetransmitted`), perhaps by a new route. A repeated copy is acknowledged again and stored once.
- A node that receives a copy of a result it already holds queued or sent takes its own copy back, whichever peer that copy went to, and routes it afresh: the peer that forwarded the copy round a loop is told the result is in custody here, and a late receipt for the earlier transfer names a forgotten transfer and releases nothing. Before, the node kept its copy as sent, and when the loop closed through that very peer's late receipt no copy was left anywhere.
- A ground station never gives a result back, so its receipt for any transfer of a job proves delivery. The node marks the job delivered, withdraws a queued resend and releases its copy; a resend already on the air is released when its own receipt or custody timer comes, and any later routing of a copy of a delivered job releases it (`ResultDiscarded`) instead of sending it. Otherwise a receipt that can only cross after the custody timer fires, as under a return plan with no uplink slot after its result slot, would name a stale transfer at every contact and the node would resend forever.
- A node short of storage refuses custody (`CustodyRefused`); the sender keeps the copy and retries after `receipt_timeout`. A copy queued but not yet transmitting is pulled back (`MsgWithdrawn`) and re-routed only when a different next hop is chosen: the route changed, the advert expired or a forecast closed. While the next hop is unchanged and only its link is down, the copy stays queued and keeps any partial progress (`TxInterrupted`, `Kept`, under `protocol.resume`), so a result longer than any one window still crosses. The partial bytes of every withdrawn message count in the `discarded_partial_bytes` diagnostic; `withdrawn_partial_bytes` gives that part alone.
- A worker's advert is honest about storage: it advertises no spare slots while its free storage cannot take the smallest input it has been offered, and re-advertises when that changes. A holder whose offer is denied while the worker's advert still shows a spare slot backs off from that worker for `receipt_timeout` (timer `OfferBackoff`) before offering to it again, so an offer and a denial can never cycle at one instant.
- The last-feasible retry deadline is re-armed whenever the node's knowledge changes: an advert, a link change, a closed forecast, a reply, a denial, a query or offer timeout. This covers every open job with an overdue receipt and every open job whose deadline is armed, including one whose overdue attempt has since been denied. It never reads world truth. `last_feasible_start` uses the offer estimate's queue model: a spare peer's advertised backlog and reservations, and this node's own transfers queued ahead, push the latest start earlier, and a peer that cannot finish in time from now does not count. When no start remains feasible after now, an armed deadline is cancelled.

## Operations: commands, containment, reboots and reconciliation

As built in `oal_core::{command, protect, compute, return_window, operator}` and scored by `oal_eval::incident`:

- **Verification means configuration and effect.** A completed command is `Verified` only by a fresh health sample whose mode, generation and payload cell match it *and* whose measured effect does: the worker is making progress and the compute scale equals the commanded one (full scale for a return to full load, the controller's limit for the limited configuration). A sample with the configuration but not the effect is a failed verification: the command stays `Completed` with `verify_failed` set, a failed `Measurement` naming the command is logged, and one review (`ReviewReason::Unverified`) is raised per command. A later sample with the effect can still verify it. A sample without the configuration neither verifies nor fails.
- **The stall watchdog is re-armed** whenever work starts on, or a command returns load to, a worker whose stall is still present (not in safe mode, not paused, not rebooting). Work black-holed on a stalled worker is therefore detected; the scorer counts every such start (`stalled_work_starts`) and counts an exposure as a missed detection when no detection follows it.
- **Every containment is a latched transition.** Each detection logs `ModeChanged` with a new generation, including a second containment while already limited after a declared recovery; safe mode stays safe. A command conditional on an older generation is rejected.
- **Reboots.** No queued task starts while the payload computer is rebooting. When the reboot ends, the durably committed tasks it preserved go first, in their original order, and are logged `WorkRestarted`. A reboot during a reboot keeps the computer down until the later end.
- **The return plan follows the node's own current forecasts.** Health and incident sends are re-armed whenever a forecast is received or closes; a planned send whose window the node no longer holds is cancelled and, if its timer still fires, does nothing. Forecasts provisioned at the epoch arm exactly the sends they did before.
- **Late reports are reconciled on arrival.** After ground reconciles a contact, a report that arrives later moves its items from `Unresolved` to resolved and is logged `Reconciled`. A duplicated or older health report never replaces the receipt time of the observation ground already holds.
- **Operator demand** counts distinct incidents (node, incident) that requested review for the per-1,000-satellite-hours rate. In `oal_eval::incident::OperatorDemand` that count is `review_incidents` and `review_requests` is the raw request count; in Experiment B's rows (`oal_eval::endurance`, `oal gaps run`) `review_requests` is the distinct count, as the report's column contract says, and `review_request_count` the raw one. **Payload availability** counts the incident intervals and every reboot's downtime from the ledger's `NodeRebooted` records, each overlap once.

## Runner provenance

`oal sweep` and `oal gaps` append rows to resumable files, and `oal parents` writes the parent table. Every row carries `run_fingerprint`, a BLAKE3 hash of the row schema (tag and column names), the build identity and the row's inputs (for a sweep row: family digest, canonical policy spec, rules revision; for an Experiment B row: family digest, incident rule, canonical placement, generator and rules revisions). A rerun recomputes the fingerprint each existing row should have and refuses to append when any row differs, lacks one, or names a family outside the run. `oal-mission run` (Experiment E) writes its own `fingerprint` object into every row and refuses a resume onto rows whose fingerprint, scenario digest or selection differ (see its module documentation). It records each invocation's start and end in `invocations.jsonl`, so a killed invocation shows as a start without an end, and once an invocation's arms are done it rewrites rows, trajectories and timing in canonical (seed, arm) order, so the row bytes depend neither on the worker count nor on an interruption. The run manifest keeps one `invocations` entry per invocation with its UTC start and stop times, workers, counts and build; times appear in manifests only.

The build identity is the SHA-256 of the executable that ran (`binary_sha256`, `crates/oal-cli/src/provenance.rs`), the digest the program freeze record (`python/oal/program/freeze.py`) holds for each binary under `binaries_sha256`. Nothing about the source tree is read at run time: the git revision and whether the tree was clean are recorded once, in the freeze record. Sweep rows carry `binary_sha256` as a column; `oal sweep --freeze FILE` refuses to write unless the record holds the running binary's digest, and held-out parents (a `held_out` namespace of `experiments/program/seeds.toml`) run only with an evaluation freeze record. `oal-mission` puts the same digest in its fingerprint (`binary_sha256`) beside the revision and tree state it reads for its own scored-run check. The program's runners hash `oal`, `oal-mission` and `oal-judgment` the same way (`oal.program.freeze.build_identity`), and Experiments C and F record the `oal-judgment` digest they ran. The native module `oal_engine` is hashed into the freeze record as `native_module`; the runners build it from the same tree whenever they build the binaries (always for a held-out run).

## Manifests

A manifest has five independently versioned and digested blocks: `scenario` (mission, contacts, jobs, faults, ground, treatments), `population`, `fidelity`, `policy`, `capture`. The physics digest covers the first four. Capture is excluded. Interventions and hidden causes live under `scenario.private` and never reach a record.

Validation rejects a negative duration by field name before the run (decision delay and timeout, link delay, control airtime and acquisition, protocol timers, injection delay and duplicate offset, reboot time, the protective controller's `detect_after`, `settle`, `interval`, `self_test`, `dwell`, `timeout`, `retry_after` and `monitor`, and the operator's `stale_after`), and a forecast issued after the window it predicts opens. It also rejects an energy reserve (payload or bus) with neither an exit margin nor a dwell, which would let the latch chatter. A node without an energy spec takes the manifest defaults (5 % margin, 60 s dwell).

The power latches are engine code (`oal-core/src/power.rs` holds the table). A payload shed pauses only the node's bulk sends, and only while supply is below its load with the payload off (`BulkPaused`, then `BulkResumed` as soon as supply covers that load or the shed clears). Links, terminals and control traffic stay. Restricting the radio to the command path and releasing other terminals belong to bus safe and discharge-cap level 2. No latch leaves and re-enters in one instant.

Turning a constraint off is a scenario treatment, never a fidelity setting. The two acceptance fixtures declare `power = "unconstrained"` and `thermal = "unconstrained"`.

## Invariants the suite enforces

1. Both fixtures: on-time counts `min(6,W)`, `min(22,W)`, `min(24,W)` for every `W` in `0..=30`, and all twelve cells of the job 42 table.
2. Bytes, energy and work are conserved. Terminals are exclusive. One credit per job ID. Every finished result is accounted for at every barrier: received at ground, held by a node, in flight, or dropped with a logged reason (`Engine::custody`).
3. The local decision record at minute 25 is byte-identical across the three hidden causes.
4. Changing hidden traffic on the far side of a cut leaves the island's records and actions identical until a causal message arrives. Changing hidden truth on the island itself (a peer's queue, a neighbour's fault, a realized contact, a dropped receipt) leaves a node's records identical until information about it can reach that node.
5. Digest equality: run twice, capture off and full, one worker and many, snapshot then continue, and the six roles embedded in a causally disjoint larger parent. For the embedding the run digest cannot be equal, because it chains every record of the parent; the suite (`oal-conformance/tests/embedding.rs`) checks instead that the roles' decision records, a BLAKE3 chain over the ledger projected onto the roles, and their outcomes are byte-identical alone and in the parent, and that each role has the same peer aliases in both for several seeds (the alias permutation depends only on the seed, the node and its neighbour set, which a slice keeps through its stubs). With modelled power and heat on every satellite, the roles' energy and heat stores are bit-identical too.
6. A stale-generation command has no effect. A current-generation command in a healthy control succeeds.

## Performance

**Ledger storage.** A `Record` is 192 bytes inline. Almost every record has one observer, held in a `Vec` with its own 32-byte heap block, so a stored record costs about 224 bytes. A 4.56-million-record mission arm grows by about 945 MiB. Records are kept in sealed chunks of 256 behind `Arc`s, plus an open tail. A clone shares the sealed chunks and copies only the tail, so forking an engine costs about the same at any ledger length. `Ledger::records()` returns a `Records` view rather than a slice. `slice(a..b)`, indexing, `iter()` and comparisons with slices and vectors behave like the old `&[Record]`. The snapshot format is unchanged.

**Retention and folds.** `Engine::set_retention(Retention::Kinds(set))` keeps only the listed kinds, plus `KERNEL_KINDS`, which the kernel reads back. `Retention::digest_only()` keeps just those kernel kinds. Every record is still hashed into the chain, numbered, passed to the sink and counted (`Ledger::appended()`). So the digest, the stats and every count stay the same. `Engine::add_fold(Box<dyn Fold>)` registers an accumulator that sees every record as it is appended; `Engine::fold::<T>(i)` reads it back. Use a fold when a scorer needs a sum over a kind that is not retained. `oal-conformance/tests/retention_forks.rs` checks across five scenarios and two seeds that retention changes nothing but what is stored. The default is `Retention::All`.

**Mission arms.** `oal_eval::mission::run_arm` keeps a lean ledger (`ArmLedger::Lean`): only `SCORED_KINDS`, the kinds the arm's scorers read back, and the returner's transmitted bytes through a fold. `oal-mission run --full-ledger` keeps every record. Rows, digests and record counts are the same either way (`oal-conformance/tests/mission.rs`, `lean_and_full_arms_score_identically`). `oal-conformance/tests/scored_kinds.rs` compares the two retentions on fixtures that produce every kind in the list, a retransmitted result included, and a unit test in `oal-eval` refuses any kind named in the scorers' code that the list leaves out. A full E1 nominal arm then peaks at about 115 MiB instead of about 2.4 GiB (measured, one arm alone). Arms in flight are `min(--workers, budget / measured peak)`.

**Stable-state iteration.** `Kernel::stabilize` visits only the nodes whose visit can change something: the node of each event (both ends of a link event), a node whose draw changed, a node with an own event due at its latches, and a node the previous visit changed. Each pass visits them in ascending node order. Every skipped visit is a no-op, so the records, their order and the number of passes are those of a scan of every node. The set is not part of a snapshot, and a new or restored kernel visits every node once. Debug builds run the full scan and panic if a node outside the set changes anything; `OAL_SETTLE_CHECK=0` turns that check off. Release builds never run it.

**Verification.** `Ledger::verify()` returns at once for a ledger built by `append` in this process. In release builds it does not recompute the chain; debug builds still do. `append` is the only way a record is stored, it hashes exactly the bytes it stores, and stored records are never mutated. A ledger read from a snapshot is recomputed in full. A filtered ledger cannot be recomputed and reports whether it was built in process.

**Restores in a batch.** `BatchEnv::restore` keeps the last blob it parsed and the engine parsed from it. Restoring the same bytes again clones that engine instead of parsing JSON. A fork loop restores one blob into every slot, so it parses once.

**Measuring.** `cargo run --release -p oal-batch --bin oal-bench -- MODE ...` provides these modes:

| Mode | What it reports |
|---|---|
| `sizes` | Type sizes |
| `episode MANIFEST [--retain all\|digest]` | Events, records, bytes per record, observer heap, CPU, events per CPU second, peak RSS, records by kind |
| `family` | A split family under a rule policy |
| `fork MANIFEST` | Clone, snapshot and restore cost at barriers, with fork digests checked |
| `forks MANIFEST --slots K` | A demonstration fork loop |
| `batch MANIFEST --episodes E --workers W` | `BatchEnv` decisions per wall and CPU second under random valid choices |

Counts are deterministic. Times depend on the host.

Measured on a shared 24-thread host under load, average 38 to 66. Figures are the minimum CPU of at least five runs except where marked. "Before" is commit 68b2a14.

| Workload | Before | After |
|---|---|---|
| Split sweep `oal sweep --seeds dev:4 --workers 1`, CPU | 2.43 s | 1.88 to 2.02 s |
| geo96 episode (651,844 events), events per CPU second | 0.82 to 0.90 M | 0.99 to 1.01 M |
| Split family under greedy_pull (1,320 episodes), CPU per episode | 1.04 ms | 0.98 to 1.01 ms |
| geo96 clone at 162,754 records | 29.6 ms | 0.33 ms |
| split24 fork loop, 32 slots per barrier, CPU per barrier (mean) | 70 ms | 27 ms |
| `BatchEnv` split24, 4,096 episodes, decisions per CPU second | 18 to 23 k | 21 to 27 k |
| geo96 peak RSS, `--retain digest` | 228 MiB | 12 MiB |
| Mission arm, 8 warm-up cycles, peak RSS with the scorer's kinds retained | 1,000 MiB | 54 MiB (measured with an uncommitted change to `oal_eval::mission`, not yet adopted) |

**Short split episodes and the network path.** `oal sweep` keeps one copy of an episode's manifest per unit and sets its policy default per rule, instead of a deep copy per row. Each link holds a lazily built index of the injections that can apply in each direction, so `send` and the transmission path no longer scan every injection per message; the index is never serialized or compared. `flush_adverts` and the advert refresh compute a node's route once and share one advert body across its peers. Rows, digests and snapshot bytes are unchanged. Measured on the same shared host, load 22 to 28, five alternating runs each; instructions are user-space instructions retired, which vary far less than CPU time on a loaded host:

| Workload | Before | After |
|---|---|---|
| Experiment A rules on the three `prereg-a` families, 6 rules, `--seeds dev:4 --workers 1` (144 units, 1,512 engine runs): instructions | 41.30 G | 34.78 G |
| The same sweep, CPU (minimum; median) | 4.87 s; 5.63 s | 4.54 s; 5.13 s |
| `oal gaps run --seeds dev:4 --workers 1` (768 episodes): instructions; minimum CPU | 10.32 G; 1.06 s | 10.31 G; 1.05 s |
| `oal scale --cases shell96-full --reps 1`: instructions; minimum CPU | 4.08 G; 0.52 s | 3.99 G; 0.51 s |

Sampled with a debugger before these changes, 34% of the A sweep was scenario generation, which writes each episode as TOML and parses it back, twice per unit (the episode and its uncut twin). Of the uncut twin runs, two in three repeat an engine run that the same parent's `*_uncut` regime or another regime already made, with an identical digest.

`BatchEnv` throughput depends on the episodes (the engine's own work) and on how many cores the process can get. On the shared host the agent's cgroup received about 2.5 cores, so 8 and 16 workers measure contention, not scaling.

## Checks

```sh
./check.sh            # format, lint (oal-py included), Rust, fleet and release tests, native module, Python lint and tests
```
