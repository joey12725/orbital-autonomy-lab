# Placement screen: deeper search on development parents

[Orbital Autonomy Lab](../README.md) · [Headroom map](headroom-map.md) · [Experiment F rulings](amendments-experiment-f.md) · [Network split](network-split.md)

**Status: exploratory, outside the registered analyses of OAL-CPU-01.** Everything this screen produces is simulated, from development parents only, and exploratory. It is the one CPU study of deeper placement search that ruling J of the decisions before the evaluation freeze allows: 30 `split_dev` parents, no rental, no new parent, no alternative endpoint. **The matrix has not been run.** This page fixes its design, its command and its measured cost so the design can be reviewed first. Code: [`python/oal/explore/placement.py`](../python/oal/explore/placement.py) and the native planner [`crates/oal-batch/src/placement.rs`](../crates/oal-batch/src/placement.rs).

## What it decides

The [headroom map](headroom-map.md) found 2.4 points of whole-episode placement headroom with one step of lookahead, chosen on re-keyed futures, and a scorer capacity bound 13.7 points above the rule. Two levels of hindsight lookahead gained more on the two slices where they were affordable. None of that shows five points from local information. This screen asks it once, with a fixed stop rule:

- For **each** salt block, the depth-2 oracle gains at least 5 points over R\* with a lower 95% bound above 0, **and** a local cue model replayed closed-loop on held-out parents gains with a lower bound above 0, with complete pairing and zero hard violations in scored trajectories.
- Both blocks must pass. A slice, a block average or a hindsight score cannot rescue a failure. Failure or an incomplete matrix stops with no rental recommendation.
- A pass justifies considering a separately registered rental. It is no five-point claim for any learner.

## The matrix

| | |
|---|---|
| Parents | `split_dev` 10000–10029, exactly. Any other parent is refused. |
| Cells | `prereg_a1`, `prereg_a2`, `prereg_a3` × 2, 10 and 30 minutes, ample return: nine cells, equal weight. |
| Rule | R\* as frozen by Experiment A (`experiments/program/frozen/rstar.json`): `edf_pull`. |
| Policies per (parent, cell) | `rstar`; `d1_A`, `d1_B` (one-step lookahead); `d2_A`, `d2_B` (depth 2); `cue_A`, `cue_B` (local cue replays). Block A plans on salts {1, 2}, block B on {3, 4}. |
| Rows | 30 × 9 × 7 = 1,890, one per (parent, cell, policy). |
| Endpoint | Per parent, 100 × the equal-weight mean over the nine cells of (policy − R\*) whole-episode split share. |
| Intervals | Paired 95% percentile intervals over whole parents, 50,000 resamples, PCG64 seed 20261214 (protocol section 1.4). |

## How each step is implemented

**Step 1, the matrix on one build.** `make_plan` fixes the parents, cells, policies and blocks and refuses any other development plan. `bind_plan` writes `plan.json` with the build identity (SHA-256 of `oal`, of the compiled `oal_engine` extension, of `rstar.json`, of the three family files and of the exploration code) and refuses to resume under any other. R\* and both depths are recomputed in the same matrix; nothing from the headroom map is reused. The analysis compares this matrix's R\* level with the frozen development sweep and refuses to interpret gains if they differ (see the next section).

**Step 2, the decision rule.** At every eligible decision, an island node of role D, E or F with at least two valid actions, each candidate is valued by continuations to the end of the episode:

- depth 1: the candidate applied, R\* for everything after it;
- depth 2: the candidate applied, then a continuation that itself plans every later eligible decision by one-step lookahead with the same block, with R\* beyond each inner choice.

Rows of one barrier are decided in row order (node, then sequence); the choices already made at the barrier stay fixed in every fork of a later row. A candidate with a hard violation in any of its continuations is unsafe and excluded. Among the safe ones the best mean wins; a tie within 1e−9 keeps the rule's choice, then the lowest index. An empty safe menu is recorded (`outer_empty_safe`, `inner_empty_safe`) and fails the screen; the rule's choice is applied so the trajectory still completes and the matrix stays complete. The native `Planner` implements this at every level; `pick_best` in Python is the same rule and is checked against the native pick at every decision of every run.

**Step 3, salt blocks.** Each fork is a copy of the engine **re-keyed with a salt of the block before it advances**, at both levels: the outer continuation itself, and every inner fork inside it. A block is refused if it contains salt 0. The candidate's value is the mean over the block's salts. The chosen action is applied to the scored trajectory, which runs on the realized future (salt 0) and is never re-keyed, and the next decision is planned from there. The rows count every re-key by salt at both levels (`reseeds`), and the analysis fails a block that planned with any salt outside it.

**Step 4, the local cue model.** Every depth-2 decision of a block logs, for every safe candidate other than the rule's, the candidate's columns, their difference from the rule's candidate and the node's `self_job` block (no peer, history or hidden data), with the candidate's nested gain over the rule. Per block, the sorted parents are split into two keyed halves (seed 20261214); a regression tree (depth 3, minimum leaf 30, eight quantile cuts) is fitted on one half's gains, all nine cells, and replayed closed-loop on the other half's episodes, then the reverse. The replayed policy takes the candidate with the largest strictly positive predicted gain, the lowest index on ties, otherwise the rule. `cue_model_for` refuses a tree fitted on the parent it would replay.

**Step 5, the analysis.** `analyse` refuses an incomplete matrix, a duplicate, a row of another plan or build, an unlabelled row and any parent outside 10000–10029. For each block it reports depth-1 and depth-2 gains, the depth increment (depth 2 − depth 1), the local replay gain (its interval is approximate, because the training folds overlap across predictions), decisions, changes, unsafe exclusions and empty safe menus at both levels, salts used, and per cell descriptive intervals that cannot rescue anything. It passes only if both blocks pass and nothing failed: hard violations in any scored trajectory, a trajectory that does not replay, a planner value that does not replay, a salt outside its block, an empty safe menu, or an R\* level that does not reconcile.

**Replay.** Every row's choices are replayed barrier by barrier in a fresh episode, which must end at the same digest and share (`replay_ok`). For the planned policies the last planned decision is replayed and planned again, with and without the shortcuts below, and every continuation's share and digest must match the recorded values (`inner_replay_ok`).

## Reconciling R\*: 0.642 in the headroom map, 0.680 in the development sweep

The headroom map reports R\* at 0.642 on the nine ample cells of these 30 parents; the refrozen development sweep of Experiment A (`rstar.json`, commit 410f06a) reports `edf_pull` at 0.680. Both are right for their builds. Checked on the 270 R\* episodes (rule levels only, no search):

| | Mean split share, 270 episodes |
|---|---|
| Headroom map build (31d3dfd), its own manifests | 0.6417695 |
| Current build, the headroom map build's manifests | 0.6417695, every episode identical |
| Current build, current manifests, `oal sweep` | 0.6795267 |
| Current build, current manifests, the screen's native path (`BatchEnv`, controlled all) | 0.6795267, every episode identical to the sweep |

- **Manifests.** The whole difference is in the resolved manifests of A2 and A3. Commit d58d517 ("Fix the six Experiment A family findings", merged in 82c4da5, after the headroom map's build) provisions each holder's pre-cut view of its peers at the epoch (`[[scenario.epoch_adverts]]`), so a stale advert changes only the age of the state held, not whether the peer is known. All 180 A2 and A3 manifests gained these adverts; the 90 A1 manifests are unchanged apart from the absolute fleet path. R\* moves from 0.640 to 0.716 in A2 and from 0.531 to 0.568 in A3 (2-minute A2 0.322 → 0.500, 2-minute A3 0.244 → 0.333); A1 stays at 0.755.
- **Policy.** The rule is `edf_pull` in both: `rstar.json` named it at 31d3dfd (then with a development mean of 0.636 from an earlier build) and names it now. The rules revision moved from `rules/1` to `rules/2` in between, but the change concerns only the resource-aware rule's zero penalties; `edf_pull` is untouched.
- **Scorer.** The scorer changed too (the half-open cohort, the linked funnel), but on the old manifests the current engine and scorer reproduce every one of the 270 split shares of the old build exactly. Nothing in the 3.78-point difference comes from the scorer or the engine.
- **Code path.** At 31d3dfd the sweep reproduces the map's 0.642 (0.6417695), and on the current build the sweep and the screen's native path agree on every episode, share and digest. The evaluation path contributes nothing either.

So the headroom map's rows are rows of a different population and are never spliced into this matrix. The screen recomputes R\* and requires its level to equal the frozen sweep's 0.6795267 before any gain is interpreted.

## Exact savings

Depth 2 costs roughly the square of depth 1 per episode: every candidate of every decision is valued by a continuation that itself plans every later decision. Three changes make it affordable without approximating anything:

1. **Native forking.** The planner runs in Rust (`oal_batch::placement`, exposed as `BatchEnv.plan_row`) on cloned engines; a clone shares the sealed ledger chunks. The values are identical, to the digest, to a pure-Python twin that forks through snapshot, restore, re-key and step (tests below).
2. **Salt agreement.** The future salt reaches a run only through exogenous draws (`Kernel::exogenous_below`, the one call site, for probabilistic message injections). The engine can log the draws a continuation makes (`Engine::log_draws`; observation only, not part of a snapshot, no change to records or digests). If every draw of a run under salt 1 falls on the same side of its threshold under salt 2 (`Engine::draws_agree`), the run under salt 2 takes exactly the same path and ends in the same state, salt aside, so it is not run again. This is exact by induction over the draws.
3. **The rule's own path.** Inside a depth-2 continuation, while every choice applied so far is the rule's, the continuation's state at each barrier is the state of the rule's rollout from where that run of rule choices began (same state, same choices, same salt). The fork of the rule's choice under the continuation's own salt is then that rollout, so its leaf is reused (`shadowed`).

`reuse=False` switches both shortcuts off; tests and the per-row inner replay check that every value, pick and logical count is the same. The rows count logical continuations (`continuations`, `rule_rollouts`) separately from the ones that were not executed (`reused`, `shadowed`).

## Cost

COST_SECTION

## Tests

`python/tests/test_explore_placement.py` (integration parents only) and `crates/oal-batch/tests/placement.rs`:

- **Replay identity.** Native depth-1 and depth-2 values equal the Python twin's, share and digest, at every eligible row of the first barriers of A2 and A3 parents, including rows that share a barrier. Every trial row replays; the last planned decision replans to the recorded values; a task run twice gives the same row.
- **Salt separation.** At a state whose values depend on the future (the two blocks see different shares), the planner's values are identical whatever future the planned state itself carries (salt 0, 77 or 3), at depth 1 and 2. A deliberately leaky twin whose outer continuation is not re-keyed changes with that future, so the test fails on a leak. Salt 0 in a block is refused.
- **Barrier order.** A later row of a barrier is planned with the earlier row's choice fixed, equal to the twin for every choice of the earlier row, and different earlier choices give different continuations; a fixed row that does not come first is refused.
- **Unsafe exclusion and the tie rule,** in Python and in Rust, including an unsafe rule choice on a tie and an empty safe menu.
- **Shortcuts.** Salt agreement and the rule's own path change no value and no logical count at either depth.
- **Cue model.** Each tree is replayed only on parents it was not fitted on, the halves are the keyed split of the sorted parents, a tree fitted on the replayed parent is refused, and a closed-loop replay continues from its own choices.
- **Refusals.** The analysis refuses an incomplete matrix, a duplicate, another plan or build, an unlabelled row, a parent outside 10000–10029 and trial rows; the screen refuses every other parent; trial runs refuse every parent outside 1000–1999; the development plan is the fixed matrix only; a resume under another plan or build is refused.
- **Verdict logic.** Both blocks must pass; one block below five points, a local replay interval reaching 0, any scored hard violation, empty safe menu, replay failure, salt outside its block or unreconciled R\* level fails the screen.

## Commands

From `python/`, with the private wheel's `oal_engine` first on the import path and `OAL_BIN` pointing to the `oal` of the same build:

```sh
# Trial runs and the cost estimate: integration parents only.
python -m oal.explore.placement trial --parents 1000,1001 --out ../runs/placement-trial --workers 6
python -m oal.explore.placement cost --rows ../runs/placement-trial/rows.jsonl --threads 8,16,22

# The fixed matrix, once. Rerun the same command to resume after an interruption; it prints
# counts only, writes rows.jsonl first and analysis.json only when the matrix is complete.
python -m oal.explore.placement run --out ../runs/placement-screen --workers 16
```
