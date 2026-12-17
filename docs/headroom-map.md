# Headroom map: is any decision worth training a model for?

[Orbital Autonomy Lab](../README.md) · [Pre-registration](preregistration.md) · [Experiment F rulings](amendments-experiment-f.md) · [Network split](network-split.md) · [Lost receipt](lost-receipt.md) · [Mission study](mission-study.md)

**Status: exploratory, outside protocol OAL-CPU-01.** Every number on this page is simulated, from development parents only, and exploratory. Nothing here is a registered analysis, nothing was run on an evaluation, RL-evaluation or corpus parent, and no sentence should be read as a confirmatory claim. Code: `python/oal/explore/`. Engine, `oal` binary and the rest of the Python layer: commit `31d3dfd`. Row (d) was measured with a pre-release build of the judgment family; the released Experiment C build reproduces it (see row d). Row (f) quotes an earlier build. Both are described in their rows. Run on 14 December 2026.

## Answer

**None of the four decision families measured reached the bar on development parents, and the fifth (mission scheduling) could not be measured. On this evidence nothing should be trained on rented GPU time.** The bar is the one the [Experiment F rulings](amendments-experiment-f.md) set before a rental for a service question: at least five points of development oracle headroom against the tuned rule, reproducible across salt blocks, with locally visible cues and enough independent parents to resolve the gain. Here that is read as: on the experiment's own endpoint, after removing the winner's curse, with a 95% interval that excludes 0. The largest headroom measured after cross-fitting is 2.6 points (stale-advert judgment) and 2.4 points (placement over a whole episode, one step of lookahead). Both intervals exclude 0 on development parents and both are about half the bar.

"Did not reach the bar" means that 5 points were not demonstrated, not that they were ruled out. For placement (a) the gap between the two is wide. One step of lookahead is a lower bound on the oracle headroom the bar asks about, not an upper bound. Two levels of lookahead found 0.7 and 1.1 points more in the two places they could be afforded, and the scorer's capacity bound leaves up to 13.7 points. A deeper placement oracle on the 10- and 30-minute cuts is the one measurement that could still change the answer. For the lost-receipt response (c), 30 parents cannot exclude 5 points either: the hindsight interval reaches +10.8.

## The table

Gains are in points of the endpoint over the baseline, with paired-bootstrap 95% intervals over parents (10,000 resamples, `oal.stats.paired_difference`). All simulated, development, exploratory.

| | Decision | Endpoint | Baseline value | Hindsight oracle | Cross-fitted bound | Visible-cue bound | Parents | Verdict |
|---|---|---|---|---|---|---|---|---|
| a | Placement at every island decision, whole episode | Split share, nine ample conditions | R\* 0.642 | +2.24 [+1.74, +2.79] (one step of lookahead: a lower bound on the oracle headroom, not an upper bound) | +2.35 [+1.81, +2.93] | 0.00 at depth 3; +0.44 [+0.15, +0.77] at depth 6 | 30 (10000–10029) | Not reached |
| b | One of the six rules per condition | Split share, nine ample conditions | R\* 0.642 | +1.22 [+0.68, +1.87] | −0.23 [−0.38, −0.10] | +0.27 [−0.04, +0.64] | 30 (10000–10029) | Not reached |
| c | Lost-receipt response policy per condition | Six-part success, 48 cells | Best single policy on these rows (`query_deadline`, also the protocol's primary policy) 56.8% | +4.38 [0.00, +10.83] | +1.08 [−0.38, +3.20] | +0.68 [−0.67, +2.62] | 30 (200000–200029) | Not reached |
| d | Stale-advert judgment: run here, offer to D, offer to F or defer | Weighted split share, eight cells | R\*_age 0.895 (`earliest_delivery` 0.909, row d) | +3.23 [+2.60, +3.90] | +2.57 [+1.94, +3.25] | +1.96 [+1.34, +2.61] | 128 (300000–300127) | Not reached |
| e | Power-aware scheduling, tight-cooling mission arm | Split share of the affected cohort | R\* 0.667 (one arm) | at most +26.7 (ceiling, not an oracle) | not measured | not measured | 1 (500000) | Not measured |
| f | What the RL harness result implies | Split share, nine ample conditions | R\* 0.689 | – | – | – | 64 (1936–1999, earlier build) | Evidence about sample size, not headroom |

How to read the three bounds:

- **Hindsight oracle** is the best choice made with the realized future known, the future it is scored on. It bounds only the choice as the row defines it. For (b) and (c) it is the best of the existing rules or response policies for each parent and condition, so it bounds a choice among them, not a new policy. For (d) it is the best of the four actions at the one focal decision, with R\* deciding everything else. For (a) it is one step of lookahead repeated to the end of the episode, and a better placement policy can exceed it (row a).
- **Cross-fitted bound** never scores a choice on data that helped to make it. For (b) and (c) the best option per condition is chosen on half the parents and scored on the other half (200 keyed half splits, averaged). For (a) and (d) the action is chosen on re-keyed hidden futures (salt blocks 1–2 and 3–4) and scored on a future those forks did not see. The forks of (a) and (d) start from the true present state, including hidden quantities already fixed in the parent (a derated worker, service-time variation, F's actual backlog), so these bounds remove the winner's curse but not the knowledge of hidden state. The visible-cue bound addresses that.
- **Visible-cue bound** is a small regression tree (depth 2 or 3, and for (a) also 6 and 8; written by hand because scikit-learn is not installed) that sees only what the deciding node sees. It is fitted on half the parents and scored on the other half: for (b), (c) and (d) averaged over 20 keyed half splits, for (a) on one split, replayed closed-loop in the episodes of the held-out half.
- **Baselines.** R\* was itself selected on the same 30 `split_dev` parents, as the protocol prescribes. A baseline chosen as the best on the rows it is scored on gives the smallest hindsight oracle of any fixed baseline; row (c) shows how much that choice matters there.
- **Intervals.** Where a per-parent gain is an average over half splits, each parent's value depends on choices fitted on other parents, so the bootstrap over parents treats as independent values that are not quite independent. Read those intervals as approximate.

## What each row found

**a. Placement, whole episode.** At every focal decision (an island node with role D, E or F and at least two feasible actions, the eligibility of Experiment F) the oracle forks each candidate, lets R\* finish the episode, takes the best, and continues from it. This is one step of lookahead repeated to the end of the episode, so the number is a realized whole-episode split share and compounding is included.

- The oracle changed 182 of 41,272 focal decisions (0.44%) and caused no hard violation. It improved 106 of 270 episodes (39%) and made none worse. The last is guaranteed by construction, not found: each step keeps R\*'s action unless a fork with R\* finishing does strictly better on the same future, so when the forks replay the episode exactly the share can only rise. It confirms that the forks are faithful. The salted choices below do not see that future, and the one chosen on salts 1–2 made one episode worse.
- The gain is reproducible across salt blocks: +2.35 [+1.80, +2.96] choosing on salts 1–2 and +2.35 [+1.82, +2.93] choosing on salts 3–4. The hindsight number is not the larger one because all three are greedy: each takes the best next action, not the best plan. There is almost no winner's curse here because 227 of 270 episodes (84%) end at the same split share under all three choices; in A1 re-keying the future changes no outcome, so there the three coincide. The salted choices changed more decisions (462 and 477 of about 41,500) for the same gain.
- By family (cross-fitted): A1 +1.64 [+0.73, +2.79], A2 +2.04 [+1.44, +2.67], A3 +3.37 [+2.59, +4.17]. By cut: 2 minutes +0.56 [0.00, +1.30], 10 minutes +3.63 [+2.73, +4.65], 30 minutes +2.86 [+2.18, +3.58]. No slice reaches 5.
- The visible-cue tree found nothing. Of 99,467 logged alternatives to the rule's action, 496 (0.5%) improved the episode and 14,461 made it worse. A depth-3 tree on the observation row predicted a loss in every leaf, so it never left the rule: gain 0.00, 0 decisions changed. Two deeper trees were then tried, which is a small selection of its own: depth 6 changed 110 decisions for +0.44 [+0.15, +0.77], depth 8 changed 219 for +0.02 [−0.47, +0.49]. The best of the three recovers under a fifth of the cross-fitted bound.
- Other return conditions, hindsight oracle only: scarce +0.38 [+0.15, +0.63] over R\* 0.429, uncut +2.24 [+1.75, +2.79] over R\* 0.642. The impossible condition was not run: its split share is 0 for every rule by construction.
- One step of lookahead does not bound the best policy. The scorer's own capacity bound (`bound_split_share`, a maximum-flow count of what the island could finish and return) averages 0.779 on these episodes, 13.7 points above R\*, and no measured episode exceeded it. It ignores information and timing, so a placement policy that knows the present hidden state could gain somewhere between the +2.35 measured here and +13.7, and nothing here narrows that range. A policy that sees only its own record may gain less: the trees above recovered at most +0.44. Two checks of a deeper search were affordable, both with hindsight. Two levels of lookahead (each candidate valued by the one-step oracle's own continuation) gave +1.30 [+0.19, +2.78] on the 2-minute episodes of all 30 parents, where one level gave +0.56 [0.00, +1.30]. On the 10-minute episodes of the first five parents (15 episodes) two levels gave +4.72 [+3.06, +6.11] where one level gave +3.61 [+2.22, +5.28]. So one step understates the optimum, by 0.7 and 1.1 points where this was checked. The 30-minute cut, the rest of the 10-minute parents and any deeper search were not measured.

**b. Rule selection by context.** R\* is already the best of the six rules, or tied for best, in eight of the nine ample conditions; `greedy_pull` is ahead by 0.56 points in A3 at 2 minutes. Picking the best rule separately for each parent and condition gives +1.22, but that is a maximum over six noisy options. Chosen on other parents, the per-condition selector is worse than R\*: −0.23 on the nine ample conditions, and also below 0 on the scarce and uncut returns and on all 36 conditions. This is the same trap as the decisive sets that flipped between salt blocks. A tree on what a node can read at the cut (cohort size, cut length, input ratio, placement, advert age, return capacity, energy and thermal class, competing traffic) gives +0.27 with an interval that includes 0.

**c. Lost-receipt response.** The four policies do succeed at different rates by workload, and a per-condition choice (in effect: retry immediately under light load, query with a deadline under heavy load) is 2.4 points better in sample. Cross-fitted it is +1.08 with an interval that includes 0. The oracle's +4.4 comes from three parents, all with the hidden cause "late": when the result is late, immediate retry succeeds in 55% of cells against 43% for the deadline query; when only the receipt was lost, it is 44% against 63%.

- The cause is hidden in the job-42 fixture, where the local record at the fork is byte-identical across the three causes. This population study does not guarantee that: with short gaps, parts of the incident happen while the nodes are connected, and all of the oracle's gain is in cells with gaps of 0 to 60 minutes. The tree here saw only the condition (workload, relay regime, deadline mode and gap), not the node's record, so whether the record reveals the cause was not tested. A cue that revealed it could win at most the hindsight oracle, +4.4.
- The baseline is the best single policy on these same rows. It is also the protocol's primary policy, but on 30 parents it is not resolved from immediate retry (difference +2.2 [−6.2, +9.1]). Against immediate retry the hindsight oracle is +6.5 [+2.8, +11.0], of which 2.2 points are the difference between two fixed policies; the cross-fitted choice is +3.4 [−1.4, +8.1] and the tree +3.3 [−1.4, +7.9]. So with the winner's curse removed the verdict does not depend on which of the two is the baseline.
- Under light load immediate retry is the best single policy, and the oracle gain over it is exactly 0.

**d. Stale-advert judgment.** Measured with a pre-release build of the Experiment C judgment family: its `oal-judgment` row writer, its family file `prereg-c-judgment.toml` (family digest `2bbe33eb…`) and its frozen age-aware rule `rstar_age.json` (`edf_pull_age[b=0.5]`). The SHA-256 of the three files are under [Commands](#commands). The family file is byte-identical to the one now in `scenarios/families/`, and the rule is the one `rstar_age.json` freezes. Rerun with the released `oal-judgment` (which now takes `--rstar edf_pull`) on the same 128 parents, every scored field of every row is the same and `headroom.json` and `headroom_ed.json` come out byte-identical; only the per-run ledger digests differ, from engine fixes made since. The family has one focal decision per episode, so the best action is the whole-episode oracle.

- R\*_age is already 1.11 points above plain R\* [+0.84, +1.36].
- With hindsight the best action is worth +3.23. Chosen on one salt block and scored on the other it is +2.57; chosen on salts 1–4 and scored on the realized future it is +2.66 [+2.08, +3.31]. The best set of actions differs between the two salt blocks in 322 of 878 decisive rows (37%).
- A depth-3 tree on E's own view recovers +1.96, about three quarters of the cross-fitted bound. A table over what E can see about F alone (advert age and advertised backlog) recovers nothing (−0.17): R\*_age already ignores a stale F. What is left looks like mostly the choice between running here and offering to D: the oracle chosen on salts 1–4 moves 276 of 1,024 decisions to running here, which R\*_age never chooses, and E can estimate that from its own record.
- R\*_age is not the strongest rule on this family. `earliest_delivery` reaches 0.909, 1.37 points above R\*_age [+0.81, +1.98], and the hindsight oracle over it is only +1.86 [+1.54, +2.21]. Measured against the better rule the headroom is smaller still.
- The registered primary hypothesis of Experiment C asks for 5 points over R\*_age. On development parents the hindsight oracle itself is 3.2 points above it.

**e. Power-aware scheduling in the mission family.** Not measured. An E1 arm makes about 51,000 placement decisions and ends in one endpoint value over 15 cohort jobs, so an oracle by forks is out of reach. One tight arm and its nominal twin were run on parent 500000 at storage factor 1.00, one at a time. The tight arm delivered 10 of 15 cohort jobs (0.667); the nominal-cooling arm 14 of 15 (0.933). The ledger of the tight arm shows 51% of the island's compute time in the cut thermally throttled, 0 seconds at reserve and 0 joules of power deficit. So at this storage factor energy is not what binds: heat is. Moving work around the eclipse cannot add cooling. The most a scheduler could win is the whole cost of tight cooling, 26.7 points on this one parent, and the real prize is some unknown fraction of that. It is a ceiling from one parent, not an estimate.

**f. The RL harness result.** After 100,000 decisions the three learners were 2.7, 6.1 and 6.2 points below R\* (a harness check of Experiment D: unregistered trainer seed 3999, greedy evaluation on 64 integration parents, an earlier build; not rerun here). A learner that has not reached the rule says nothing about what lies above the rule, so this is evidence about sample size and optimisation, not about headroom. Row (a) supplies a number for comparison: a one-step oracle with full hidden state gains 2.4 points by changing about one decision in a hundred. A learner would have to find those few decisions from a signal that arrives once per episode, and 100,000 decisions is roughly 650 episodes at the 153 focal decisions an ample episode averages here. The gap the learners still have to close to reach the rule is as large as the one-step prize above it.

## If something were trained anyway

The best candidate is (d), and the honest model for it is a small one on CPU.

| | |
|---|---|
| Inputs | E's local record at the focal decision: both adverts with their ages and backlogs, the number of competing jobs, and the rule's own finish, staging and slack estimates for each action. All are in the `oal.obs/2` row. |
| Labels | The action with the highest mean split share over four salted forks with R\* deciding everything else; a tie keeps R\*_age's action. (The tree above was fitted on realized outcomes instead.) |
| Corpus | 128 development parents × 8 cells = 1,024 decisions; each fold of the tree above was fitted on half of them. The registered demonstration set of Experiment C (4,096 parents) is the natural size. |
| Baselines to beat | R\*_age (0.895 weighted share) and `earliest_delivery` (0.909). |
| Success test | On parents not used for fitting: a paired gain over the better of the two baselines with a 95% interval that excludes 0. A 5-point gain is not available: the cross-fitted oracle is +2.6. |
| GPU hours | 0. The tree fits in seconds. The registered three-member ranker of Experiment C trains on CPU. |

A language-model fine-tune on this decision would compete for the 0.6 points between the tree (+1.96) and the cross-fitted oracle (+2.57). For placement (a) the cross-fitted one-step prize is 2.4 points and the best small tree on the observation row captured 0.4 of it. A larger model might see cues the tree cannot, and the one-step oracle does not cap what a better policy could win, but nothing measured here shows that more than 2.4 points is there to be won. Neither is worth a rental on this evidence.

## What was not measured

- The best possible placement policy. Row (a) is one step of lookahead with R\* finishing. Two levels found more where they were tried (+1.30 against +0.56 on the 2-minute episodes, +4.72 against +3.61 on the 10-minute episodes of five parents), the capacity bound leaves up to 13.7 points unexplored, and nothing here says how much of that any policy could reach. A deeper oracle on all the 10- and 30-minute episodes costs hours of CPU and is the one measurement that could still change the verdict on (a). Its design, stop rule and cost are in [placement-screen.md](placement-screen.md); that screen recomputes R\* on the current manifests, where R\* is 0.680 rather than 0.642 (the reason is there). It has since been run once and fails its stop rule: depth 2 gains +3.96 and +3.84 points over R\* in its two salt blocks, below the bar of 5, and its local cue replay gains nothing.
- Scarce, impossible and uncut returns for the cross-fitted and visible-cue bounds of (a); only the hindsight oracle was run on scarce and uncut.
- New policies for (b) and (c). Their bounds cover a choice among the existing rules and response policies only.
- Whether the node's record reveals the hidden cause of (c) in the cells with short gaps. The tree saw only the condition.
- Evaluation parents, for anything. Thirty parents give wide intervals for (b) and (c); the oracle gain of (c) rests on three parents.
- The mission family (e): no oracle, one parent, one storage factor, and no arm converged at the incident in the earlier development runs.
- Row (d) under a different family or R\*_age. Its numbers will move if either changes.
- Hardware variants, the combined test-only configuration of Experiment A, and any decision other than placement and response policy (routing, retry timing, return scheduling).
- Whether a model larger than a small tree finds visible cues for (a). Three tree depths were tried; the best recovered +0.44 of +2.35.

## Commands

From the repository root, after `cargo build --release -p oal-cli` (the default `OAL_BIN` is then `target/release/oal`) and building the native module `oal_engine` as in [python/README.md](../python/README.md):

```sh
export OAL_PYTHON=python/.venv/bin/python   # the interpreter with oal and oal_engine
O=runs/headroom                             # git-ignored, beside the runners' runs/program
M="$OAL_PYTHON -m"
```

The runners write to `runs/program/` by default (`OAL_RUNS` unset).

| Row | Command | Output |
|---|---|---|
| a | `$M oal.explore.rollout run --seeds 10000:10030 --returns ample --workers 6 --out $O/rollout/ample.jsonl --decisions $O/rollout/decisions-ample` then `$M oal.explore.rollout summary --rows $O/rollout/ample.jsonl > $O/rollout/ample.summary.json` | `$O/rollout/ample.jsonl`, `ample.summary.json` |
| a, cue | `$M oal.explore.rollout cue --rows $O/rollout/ample.jsonl --decisions $O/rollout/decisions-ample --out $O/rollout/ample.cue.json` (and `--depth 6 --min-leaf 10 --out $O/rollout/ample.cue6.json`, `--depth 8 --min-leaf 5 --out $O/rollout/ample.cue8.json`) | `$O/rollout/ample.cue.json`, `ample.cue6.json`, `ample.cue8.json` |
| a, other returns | `$M oal.explore.rollout run --seeds 10000:10030 --returns scarce,uncut --modes clair --log-mode none --workers 5 --out $O/rollout/scarce_uncut_clair.jsonl` | `$O/rollout/scarce_uncut_clair.jsonl`, `scarce_uncut_clair.summary.json` |
| a, two levels | `$M oal.explore.rollout run --seeds 10000:10030 --cuts c02 --returns ample --modes clair,nested --log-mode none --workers 1 --out $O/rollout/c02_nested.jsonl`, and the same with `--seeds 10000:10005 --cuts c10 --out $O/rollout/c10_nested_5parents.jsonl` | `$O/rollout/c02_nested.jsonl`, `c02_nested.summary.json`, `c10_nested_5parents.jsonl`, `c10_nested_5parents.summary.json` |
| b | `experiments/program/run_a.sh dev --workers 6` (it stops with exit 3 after the sweep because its development means no longer match the frozen `rstar.json`, which an earlier build wrote; the rows are complete and R\* is still `edf_pull`), then `$M oal.explore.tables rules --rows runs/program/a/dev/rows.jsonl --parents runs/program/a/dev/parents.jsonl --rstar runs/program/a/dev/rstar.json --out $O/tables/rules.json` | `$O/tables/rules.json` |
| c | `experiments/program/run_b.sh dev --workers 6`, then `$M oal.explore.tables response --rows runs/program/b/dev/rows.jsonl --out $O/tables/response.json`, and the same with `--baseline retry_immediately --out $O/tables/response_retry.json` | `$O/tables/response.json`, `response_retry.json` |
| d | With a file `dev.items` of 128 lines `<parent> all` for parents 300000–300127: `oal-judgment rows --rstar edf_pull --items dev.items --salts 0 --rule edf_pull --rule 'edf_pull_age[b=0.5]' --family prereg-c-judgment.toml --out $O/judgment/rows_salt0.jsonl`, the same with `--salts 1,2,3,4 --out $O/judgment/rows_salts1234.jsonl`, then `$M oal.explore.judgment --salt0 $O/judgment/rows_salt0.jsonl --salts $O/judgment/rows_salts1234.jsonl --out $O/judgment/headroom.json`. For `earliest_delivery`: the salt-0 rows again with `--rule earliest_delivery` added (`--out $O/judgment/rows_salt0_ed.jsonl`), then `$M oal.explore.judgment --salt0 $O/judgment/rows_salt0_ed.jsonl --salts $O/judgment/rows_salts1234.jsonl --compare-rule earliest_delivery --out $O/judgment/headroom_ed.json` | `$O/judgment/headroom.json`, `headroom_ed.json` |
| e | `experiments/program/run_e.sh dev --parents 1 --arms E1-tight-1.00,E1-nominal-1.00 --workers 1 --max-rss-gb 4`, then `$M oal.explore.mission --rows runs/program/e/dev/rows.jsonl --out $O/mission_ledger.json` | `$O/mission_ledger.json` |
| f | `experiments/program/run_d.sh harness --decisions 100000 --eval-parents 64`, on an earlier build; not rerun here | – |

Every other `*.summary.json` is written the same way, by `rollout summary` on the rows of the same name.

SHA-256 of the pre-release judgment files used for row (d) (the released `oal-judgment` also needs `--rstar edf_pull` on every `rows` command):

```text
f29cd48363d6e9d8f81141f811b5f357138057f096f5288306fd2359a858f83e  oal-judgment
7654d0bcb36923a310c1ac769a944fef29a54766c4595ab97c071f9b9b2e8e8b  prereg-c-judgment.toml
4189b4bd299338f381711ae907be942bd7036d71c0d2a0c9ee0f1495d7b99746  rstar_age.json
```

Seeds used: `split_dev` 10000–10029, `incident_dev` 200000–200029, `judgment_dev` 300000–300127, `mission_dev` 500000. No held-out namespace was generated or run; `oal.explore.rollout`, `oal.explore.judgment` and `oal.explore.mission` refuse parents outside the development ranges.
