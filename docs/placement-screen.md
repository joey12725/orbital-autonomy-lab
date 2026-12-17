# Placement screen: deeper search on development parents

[Orbital Autonomy Lab](../README.md) · [Headroom map](headroom-map.md) · [Experiment F rulings](amendments-experiment-f.md) · [Network split](network-split.md)

**Status: exploratory, outside the registered analyses of OAL-CPU-01.** Everything this screen produces is simulated, from development parents only, and exploratory. It is the one CPU study of deeper placement search that ruling J of the decisions before the evaluation freeze allows: 30 `split_dev` parents, no rental, no new parent, no alternative endpoint. **The matrix has been run once, after this design was fixed, and fails its stop rule: no rental recommendation** ([Result](#result)). Everything from [What it decides](#what-it-decides) to [Commands](#commands) is the design, command and cost estimate as fixed before the run, unchanged. Code: [`python/oal/explore/placement.py`](../python/oal/explore/placement.py) and the native planner [`crates/oal-batch/src/placement.rs`](../crates/oal-batch/src/placement.rs).

## Result

**Simulated, development, exploratory.** One run of the fixed matrix on the 30 `split_dev` parents, outside the registered analyses (deviation entry 104). Verdict of `analyse`: **fail: stop, no rental recommendation.** Both bars fail in both salt blocks. The depth-2 oracle gains about four points against a bar of five, and the local cue replay gains exactly nothing.

| Points over R\* per parent (nine cells, equal weight), 30 parents, paired 95% interval | Block A, salts {1, 2} | Block B, salts {3, 4} |
|---|---|---|
| Depth 1 | +3.10 [+2.13, +4.22] | +3.06 [+2.10, +4.20] |
| **Depth 2** (bar: at least +5 with lower bound above 0) | **+3.96 [+2.82, +5.27]** | **+3.84 [+2.72, +5.13]** |
| Depth 2 minus depth 1 | +0.86 [+0.59, +1.16] | +0.78 [+0.52, +1.06] |
| **Local cue replay** (bar: lower bound above 0) | **0.00 [0.00, 0.00]** | **0.00 [0.00, 0.00]** |
| Decisions changed from the rule: depth 2, cue replay | 1,126 of 40,507; 9 of 41,792 | 1,015 of 40,823; 82 of 41,599 |

- **Integrity.** All 1,890 rows are present (30 parents × 9 cells × 7 policies: 1,350 rows of R\*, depth 1 and depth 2 and 540 cue replays), none twice, all with the label, one plan hash and one build. The build identity of the plan is also the one at this commit. R\*'s mean is 0.6795267, equal to the frozen development sweep, so the gains are interpreted. Scored trajectories have no hard violations, the planners found no hard-violation forks, no unsafe candidate and no empty safe menu, every row replays to its digest and its last planned decision, and every block planned only with its own salts. Depth 2 never scored below R\* in any of the 270 episodes of either block: it was higher in 121 (A) and 120 (B) and equal in the rest.
- **Independent recomputation.** Separate code that imports nothing from the project recomputed every number of the analysis from the rows. That covers the R\* level and its reconciliation, the counts, the cell weights and whole-parent averaging, and the bootstrap (PCG64, 50,000 resamples, seed 20261214, percentile limits). All 246 numbers agree exactly.
- **By condition.** The table below is descriptive only. The cue replay is 0.00 [0.00, 0.00] in every cell of both blocks.

| Cell | R\* | Depth 1, A | Depth 2, A | Depth 2, B |
|---|---|---|---|---|
| A1, 2 min | 0.517 | +1.11 [+0.00, +2.78] | +1.11 [+0.00, +2.78] | +1.11 [+0.00, +2.78] |
| A1, 10 min | 0.857 | +2.08 [+1.11, +3.19] | +2.36 [+1.11, +3.75] | +2.36 [+1.11, +3.75] |
| A1, 30 min | 0.890 | +1.71 [+0.74, +2.82] | +1.81 [+0.79, +3.01] | +1.81 [+0.79, +3.01] |
| A2, 2 min | 0.500 | +1.67 [+0.00, +3.33] | +2.22 [+0.56, +4.44] | +2.22 [+0.56, +4.44] |
| A2, 10 min | 0.819 | +2.78 [+1.67, +4.03] | +3.89 [+2.36, +5.42] | +3.33 [+2.08, +4.72] |
| A2, 30 min | 0.828 | +3.66 [+2.45, +5.05] | +4.77 [+3.33, +6.30] | +4.77 [+3.29, +6.39] |
| A3, 2 min | 0.333 | +5.56 [+1.11, +10.56] | +6.11 [+1.67, +11.11] | +6.11 [+1.67, +11.11] |
| A3, 10 min | 0.660 | +5.69 [+3.61, +7.92] | **+7.50 [+5.42, +9.58]** | **+7.36 [+5.28, +9.58]** |
| A3, 30 min | 0.711 | +3.66 [+2.50, +4.86] | +5.88 [+4.44, +7.36] | +5.51 [+4.17, +6.85] |

### Why the local replay is exactly zero

The zero is real, and it is not a defect. Almost all of it is abstention. The few changes the cue made were exact ties.

- **The trees mostly abstain.** Each block has two trees, each fitted on one half and replayed on the other. Two of the four trees, one per block, have only negative leaves, so they never leave the rule. The other two have one positive leaf each: in A, 45 training rows with a mean gain of +0.008 share; in B, 849 rows with +0.027, where the node has unplaced work, a continue trigger and almost no backlog. The logged candidate gains explain why. Of the 98,030 (A) and 98,997 (B) logged rows, 87% are exactly 0, 10–11% negative and only 2.1–2.2% positive. A depth-3 tree of mean gains with leaves of at least 30 rows therefore predicts a negative mean almost everywhere. The rule "take the largest strictly positive prediction, otherwise R\*" then keeps R\*.
- **The changes had no effect on the score.** The cue changed 9 decisions in 7 episodes (A) and 82 decisions in 23 episodes (B), all with the tree of the positive leaf. Those episodes end with other digests than R\*'s, so the trajectories really changed (in three of them checked, the episode took 1, 2 and 72 fewer decisions). Their split shares are identical, however, in all 270 episodes of each block. All 30 parent differences are therefore exactly 0, and every bootstrap resample is 0 too. The interval [0, 0] shows that the cue never changed a split share. It is not a precise estimate.
- **The changed decisions, replayed with the engine.** All 91 changed decisions were replayed from the state the cue saw. At all 91, the rule's action and the cue's have equal depth-1 values under the block's salts and the same realized split share (salt 0) when R\* follows. At 89 of them their depth-2 values are equal too (one is lower in A, one higher in B), and depth 2 itself kept the rule's action at 90 of the 91. In B, 80 of the 82 changes ran a job locally where the rule deferred it, and 2 ran it locally where the rule offered it to a peer. In A, 6 of the 9 ran a job locally instead of deferring it, and where the rule ran a job locally, 2 made a duplicate offer and 1 sent a status query. Either way, the episode delivered the same split share.
- **Held out correctly.** The halves reproduce the keyed split of the sorted parents (seed 20261214). No replay used a tree fitted on its own parent, and refitting each tree from the logged gains reproduces it exactly.
- **Positive controls.** These are diagnostics, outside the fixed protocol, and cannot change the verdict.
  - Synthetic rows. The screen's own tree and pick rule ran on 50,000 synthetic rows with the screen's mix of zero, negative and positive gains, plus a planted binary cue: present in 0.2% to 5% of the rows, worth +0.01 or +0.03 in 70% of them. A positive leaf was found every time. On fresh rows the pick rule chose exactly the planted rows and nothing else. With nothing planted, it abstained.
  - The real engine. A planted tree that predicts a gain everywhere changes every eligible decision on parents 10000–10002 (27 episodes). The split share changed in 25 of those episodes, by −28 points on average. The replay and the score respond to the choices.
- **When a tree does act, it loses.** These variants are post hoc and not part of the screen, which allows no feature or model search. Fitted on all 30 parents and replayed on the same parents (in-sample), the screen's tree shape abstains in A (0.00) and loses in B: −4.33 [−6.69, −2.15] over 4,969 changes. Deeper trees (depth 8, minimum leaf 5, 16 cuts) fitted on the screen's halves and replayed on the other half lose too: −4.08 [−6.56, −1.92] in A and −1.80 [−3.62, −0.13] in B. Only the same deep tree fitted and replayed in-sample, which leaks, gains in B: +1.22 [+0.73, +1.77]; in A it gives −0.12 [−1.15, +0.92]. The labels do not match the replay. Each label is a candidate's gain when lookahead plans everything after it, averaged over two planning futures, at states on the depth-2 trajectory. The replay takes the action on R\*'s trajectory and lets R\* decide everything after it.

**Verdict on the zero:** a true negative for the rule as fixed. Held out, it found nothing to change except ties. As a test of whether local information can recover placement gains, though, it is weak, for three reasons. Most of the zero is abstention by construction. The label does not match how the rule is replayed. With 2% positive rows, a shallow tree of means cannot isolate the decisive decisions. The screen's verdict does not depend on this: the oracle bar fails in both blocks on its own.

### What it shows and what it does not

- **It shows** that on these 30 development parents, in the nine ample cells, against R\* = `edf_pull`, the depth-2 search planned on two salts per block gains about four points (+3.96 and +3.84), with upper limits of +5.27 and +5.13. The second level adds 0.8–0.9 points to one-step lookahead, which holds most of the gain. The search uses the simulator: it forks the full engine state, including the state no node can see. Within this rule family (one or two levels of lookahead with R\* beyond), this horizon, these salts and this load, a learner that imitates this planner has about four points to recover, not five. That is an upper reference for this family and these conditions only.
- **It does not show** that no policy can gain five points. Deeper search, more or other planning futures, another base rule, scarce return, other families and evaluation parents were not measured. It makes no claim about learners in general. The cue is one shallow tree with one fixed label, and its zero is mostly abstention. It also does not show that local records carry no signal: a leaky in-sample tree gained +1.2 in B.
- **Largest gain: A3 (coupled resources) at 10 minutes,** +7.50 [+5.42, +9.58] in A and +7.36 [+5.28, +9.58] in B. Over its three cuts, A3 gives +6.50 [+4.65, +8.53] and +6.33 [+4.44, +8.38]. Finite reserves, thermal headroom, competing relay traffic and derating leave R\* furthest from the best play there (0.333 at 2 minutes, 0.660 at 10). In A1, R\* is already at 0.86–0.89 at 10 and 30 minutes, and depth 2 gains 1.1–2.4 points there.
- **No slice can rescue the verdict.** The stop rule fixed the nine-cell endpoint before the run, and the cells above are descriptive. Picking the best of 9 cells × 2 blocks after seeing them is selection on the outcome. And the local bar fails in every cell of both blocks, since the cue replay is 0.00 in all 18, so no slice passes both bars.
- **For learning to have room, several things would have to change,** and each would be a new, separately registered study:
  1. An oracle that clears the bar first, for example under heavier load, scarce return or more A3-like coupling.
  2. Labels that match deployment: the gain of an action followed by the policy that will actually follow it, on the states that policy visits.
  3. A learner aimed at the rare decisive decisions (2% of candidates, 87% exact ties) rather than at mean gains.
  4. More than 15 training parents per fold.

### Deviations and limits

- **Protocol.** No deviation. The fixed matrix ran once to completion, with no interim look, on the plan and build bound before it started. The design sections below are unchanged.
- **Cost.** The run took 118.6 CPU-hours, against the 72.2 projected below. Depth 2 at 30 minutes took 116.1 of them. The longest task took 4.24 hours (parent 10007, `prereg_a3`, 30 minutes, depth 2, block A), against a projected longest of 1.22, and the peak resident memory of a worker was 311 MiB, against 48. Cost on screen parents varied more than on the integration parents measured, as the uncertainty paragraph below allowed. This has no effect on any row.
- **Record.** The rows, trajectories, cue trees and analysis are not committed, because this page names no place for them. Their SHA-256: `analysis.json` `8ab8a997e1f11ec73d60d8a49ba66fbf3ec66746fd09289634dfa0b94766ef6a`, `rows.jsonl` `0a40f27b6e3289a5909dd9410a3fc068017caae27a7812181bdfe782fe30bdac`, `plan.json` `cc9619373409b9dcecf86b8be6465f791f73a8f0738887cc2d7310d0b506d31e`, `cue/A.json` `1e68909f75bcd39d9891ebcdf8d3014de23d9c78d397122c5ece24c0c7e430c3`, `cue/B.json` `b7e4cd77c24c29cadcadfe09ac337524d1b6aedc4cf686054481be7a3d817add`. The plan hash in every row is `7490858e…`.
- **Limits.** The results are simulated and come from 30 development parents only, with ample return, two planning salts per block and depth 2 at most. The oracle sees the hidden present state; the salts replace only exogenous futures. The cue intervals are approximate because the training folds overlap, and here they are degenerate. The diagnostics in [Why the local replay is exactly zero](#why-the-local-replay-is-exactly-zero) are post hoc and cannot change the verdict.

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

## The merged engine gives the same rows

The screen runs on the build that carries the sealed corpus and the two reviewed optimization passes of the engine (ledger encoding, power settling, sweep retention, direct episode generation). Those passes must not change a digest. Before the merge and after it, the same trial tasks ran on integration parents with the same code: parent 1002 in all nine cells (every family and cut, including six depth-2 tasks at 30 minutes that each took under ten minutes), and parents 1000, 1001 and 1003 at 2 and 10 minutes in all three families, seven policies each. That is 189 rows.

- Every field of every row is identical apart from the plan hash (it carries the build identity) and the timing fields. That includes the split share, digest, hard violations, the choices' hash, the decision, change, exclusion and empty-menu counts at both levels, the continuation counts, the shortcut counts, the salts and re-keys, and both replay checks.
- The 189 trajectory files (choices and the depth-2 candidate logs with features and gains) are equal array by array, and the four cue trees are equal byte for byte.
- The build identity differs in exactly three entries: `oal`, the compiled `oal_engine` and `rstar.json`. The last changed only in its `rows_sha256` pin (the refrozen rule rows name the new binaries). Its rule and its 0.6795267 are unchanged.
- The manifest hash differed too, because the second run read the code from another directory and the generated manifest names the fleet file by absolute path. The merged `oal`, run from the first run's directory, reproduces all 189 manifest hashes. Since then the rows hash the manifest with the checkout's root replaced (`manifest_sha256`), so the field no longer depends on where the code lives.

## Interruption and resume

`run` (and `trial`) can be killed at any moment and resumed by repeating the same command. Nothing is lost or written twice:

- A task's row is appended to `rows.jsonl` and flushed to disk only after the task has finished and written its trajectory file. A rerun skips every key already written. A row half-written at the moment of the kill is dropped on resume and its task reruns. A complete line that is not a row, or a key written twice, is refused.
- `plan.json`, the cue trees and `analysis.json` are replaced atomically, and a resume under another plan or build is refused. One runner at a time holds the output directory (an exclusive lock that the kernel releases if the runner dies).
- The workers are spawned processes that die with the runner, so no orphan finishes a task behind a resume.
- Tasks start longest first, ordered by the measured mean cost of their kind (`TASK_CPU_HINT`: depth 2 at 30 minutes, A3 then A2 then A1, before depth 2 at 10 minutes, and so on). The longest tasks therefore do not start last and stretch the tail.
- Each row records its worker's peak resident memory. Progress lines show counts, elapsed whole minutes and that memory, never a share or any other outcome. The analysis is written only when every one of the 1,890 rows is present.

**Shown on trial parents.** The trial of parents 1000, 1001 and 1003 at 2 and 10 minutes, all seven policies, has 126 tasks. Each attempt ran in a cgroup of its own and was crashed by SIGKILL to the whole group, runner and workers at once. The first kill came at 21 rows, in the search phase, while workers were inside 10-minute depth-2 tasks. After a resume, the second came at 102 rows, in the middle of the `cue_A` replays. A third attempt finished before its kill. A final rerun found the matrix complete and ran nothing. The result has 126 rows, each once, all replaying. Compared with an uninterrupted run of the same matrix, it is identical in every field except timing and memory, and so are all 126 trajectory files and both cue trees. No temporary file was left behind. The repository test kills the runner alone and checks that its workers die with it.

## Cost

Measured on integration parents only, with the merged build, by `python -m oal.explore.placement cost` over the trial rows: parent 1002 in all nine cells, parents 1000, 1001 and 1003 at 2 and 10 minutes, and parents 1000 and 1001 at 30 minutes, all five search policies. That is 218 tasks. Each task of the matrix takes the CPU time of the same (cell, policy) task of a measured parent, cycling through the measured parents. The cue replays cost what they cost in the trial. One task runs on one thread, and the wall time is that of longest-first scheduling.

**One task was not measured and is not rerun.** The trial that measured parents 1000 to 1002 on the build before the merge stopped at its time limit with one task unfinished: parent 1001, `prereg_a3`, 30 minutes, depth 2, block A, then past 75 CPU-minutes. The projection uses block B's time for that task, the same parent and cell at the same depth (4,407 CPU-seconds on the merged build). The two blocks do the same work on other salts. The `cost` command lists the substitution (`substituted`) and substitutes only where the other block of the same parent and cell was measured. A run of that task alone on the build before the merge took 5,454 CPU-seconds against 4,296 for block B. If the merged build behaves alike, the substitution understates the projection by about 3 CPU-hours, since that parent stands for ten of the thirty.

| Projection for 30 parents × 9 cells × 7 policies (1,890 tasks) | |
|---|---|
| CPU time | 72.2 hours. Depth 2 at 30 minutes is 70.3 of them (34.8 block A, 35.5 block B), depth 2 at 10 minutes 1.7, everything else under 0.2 |
| Wall time at 8 / 12 / 16 / 22 threads | 9.0 / 6.0 / 4.5 / 3.3 hours |
| Longest single task | 1.22 hours (parent 1001, `prereg_a3`, 30 minutes, depth 2, block B: 4,407 CPU-seconds) |
| Peak memory per worker | 48 MiB on the heaviest tasks, at most 53 MiB for any process of any trial run |

**The merged engine costs the same here.** The same method over the rows measured before the merge gives 70.6 CPU-hours. To separate the engine from the load of the shared machine, the old engine (commit 639977b, the same source rebuilt) and the merged one ran six depth-2 tasks side by side on the same manifests, two rounds (10- and 30-minute cells of parents 1001 to 1003). The merged engine took 1.004 times the old one's CPU time (0.99 to 1.02 per task), with the same digests and continuation counts. The two optimization passes made ledger encoding, power settling, the sweep's retention and episode generation cheaper. The planner spends its time cloning and stepping engines in memory, which those passes did not change.

**Uncertainty.** Depth 2 at 30 minutes is 97% of the cost and varies tenfold between parents. If all 30 screen parents cost what parent 1002 does, the matrix would take 13 CPU-hours. Like parent 1000 it would take 61, and like parent 1001 it would take 142. A screen parent's longest task can exceed 1.22 hours. The measurements come from a shared machine with load averages between 5 and 30 on 24 cores. The same task's CPU time varied by up to about 15% between runs.

## Tests

`python/tests/test_explore_placement.py` (integration parents only) and `crates/oal-batch/tests/placement.rs`:

- **Replay identity.** Native depth-1 and depth-2 values equal the Python twin's, share and digest, at every eligible row of the first barriers of A2 and A3 parents, including rows that share a barrier. Every trial row replays; the last planned decision replans to the recorded values; a task run twice gives the same row.
- **Salt separation.** At a state whose values depend on the future (the two blocks see different shares), the planner's values are identical whatever future the planned state itself carries (salt 0, 77 or 3), at depth 1 and 2. A deliberately leaky twin whose outer continuation is not re-keyed changes with that future, so the test fails on a leak. Salt 0 in a block is refused.
- **Barrier order.** A later row of a barrier is planned with the earlier row's choice fixed, equal to the twin for every choice of the earlier row, and different earlier choices give different continuations; a fixed row that does not come first is refused.
- **Unsafe exclusion and the tie rule,** in Python and in Rust, including an unsafe rule choice on a tie and an empty safe menu.
- **Shortcuts.** Salt agreement and the rule's own path change no value and no logical count at either depth.
- **Cue model.** Each tree is replayed only on parents it was not fitted on, the halves are the keyed split of the sorted parents, a tree fitted on the replayed parent is refused, and a closed-loop replay continues from its own choices.
- **Interruption.** A trial runner started by the test is killed by its own PID while its workers are busy, with a row half-appended. Its workers die with it. The resumed matrix has every row once, keeps the rows written before the kill unchanged and equals an uninterrupted run in every field except timing. A torn last line is dropped, a damaged or duplicate row is refused, a second runner on the same directory is refused, tasks start longest first, and the manifest hash does not depend on the checkout.
- **Cost.** A search task a trial lacks takes the other block's time for the same parent and cell, and is listed.
- **Refusals.** The analysis refuses an incomplete matrix, a duplicate, another plan or build, an unlabelled row, a parent outside 10000–10029 and trial rows; the screen refuses every other parent; trial runs refuse every parent outside 1000–1999; the development plan is the fixed matrix only; a resume under another plan or build is refused.
- **Verdict logic.** Both blocks must pass; one block below five points, a local replay interval reaching 0, any scored hard violation, empty safe menu, replay failure, salt outside its block or unreconciled R\* level fails the screen.

## Commands

From `python/`, with the private wheel's `oal_engine` first on the import path and `OAL_BIN` pointing to the `oal` of the same build:

```sh
# Trial runs and the cost estimate: integration parents only.
python -m oal.explore.placement trial --parents 1000,1001 --out ../runs/placement-trial --workers 6
python -m oal.explore.placement cost --rows ../runs/placement-trial/rows.jsonl --threads 8,12,16,22

# The fixed matrix, once. Rerun the same command to resume after an interruption; it prints
# counts only, writes rows.jsonl first and analysis.json only when the matrix is complete.
python -m oal.explore.placement run --out ../runs/placement-screen --workers 16
```
