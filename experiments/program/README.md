# Experiment program (protocol OAL-CPU-01)

Protocol OAL-CPU-01, `docs/preregistration.md`. Every outcome number this directory produces
is **simulated**: engine episodes under declared synthetic scenario families. Cost figures read
from a run manifest are **measured** on the machine and commit that ran it.

## The runners

One runner per experiment, all with the same arguments, environment and output layout
(`common.sh`, sourced by each):

```sh
experiments/program/run_a.sh dev|eval [--workers N] [--parents N]   # Experiment A, section 2
experiments/program/run_b.sh dev|eval [--workers N] [--parents N]   # Experiment B, section 3
experiments/program/run_c.sh dev|eval [--workers N] [--parents N] [--tier T]   # Experiment C, section 4 (pilot only)
experiments/program/run_e.sh dev|eval [--workers N] [--parents N] [--arms SEL] [--max-rss-gb G]   # Experiment E
experiments/program/run_f.sh dev|eval [--workers N] [--parents N] [--tier T]   # Experiment F, section 7
```

- `dev` runs the development namespace, `eval` the held-out namespace, once, from a clean
  committed tree. `--workers` defaults to 8. `--parents N` (development only) runs the first N
  development parents.
- Parents come from the seed registry `seeds.toml` and nowhere else: the runners list them with
  `python -m oal.program.seeds --list NAME`, and the Rust generators compile the same file in
  (`crates/oal-scenario/src/seed_registry.rs`).
- B and E hold placement at the frozen strongest rule R* in `frozen/rstar.json` (its `rstar`
  spec), written by `run_a.sh dev`. They refuse to start without it.
- Output goes to `runs/program/<letter>/<dev|eval>/` (`a`, `b`, `e` or `f`), git-ignored through
  the repository's `/runs/` rule. Every run resumes: rerunning the same command skips the work
  already written.

Environment variables, the same for every runner:

- `OAL_PYTHON` sets the interpreter (with numpy). The default is `python/.venv/bin/python` of
  this checkout or, in a git worktree that has none, of the main checkout; the runner stops if
  it is missing.
- `OAL_BIN` sets a prebuilt `oal` binary; `oal-mission` is taken from the same directory. By
  default the runner builds both with `cargo build --release -p oal-cli` into
  `CARGO_TARGET_DIR` (default `target/`).
- `OAL_RUNS` moves the output root (default `runs/` of this checkout).
- `OAL_ALLOW_DIRTY=1` lets `eval` run on a dirty tree. The run is then recorded as not frozen.

Runner-specific extras: `run_a.sh` also has a `smoke` mode (the eval pipeline on 8 integration
seeds, written to `runs/program/a/smoke/`), `--dry-run` (print the plan, run nothing) and
`--refreeze` (replace a different frozen R*). A partial `--parents` run of A never freezes.

| Runner | Namespaces | Output files |
| --- | --- | --- |
| `run_a.sh` | `split_dev`, `split_eval` (smoke: `integration`) | `rows.jsonl`, `rows.jsonl.run.json`, `parents.jsonl`, `rstar.json` (dev), `freeze.json`, `traces/`, `analysis/` |
| `run_b.sh` | `incident_dev`, `incident_eval` | `rows.jsonl`, `rows.jsonl.run.json`, `report/` (Table B1, Figures B1-B3), `COMMIT` |
| `run_c.sh` | `judgment_dev`, `judgment_eval`; demonstrations from `demonstrations` (`demo_seeds`) | `rstar_age_rows.jsonl` (dev), `demo_rows.jsonl`, `models/`, `eval_rows.jsonl`, `policy_rows.jsonl`, `manifest.json`, `analysis.json`, `report.md` |
| `run_e.sh` | `mission_dev`, `mission_eval` | `rows.jsonl`, `run.json`, `invocations.jsonl`, trajectories and timing, `analysis.json`, `report.html` |
| `run_f.sh` | `integration` (dev), `demonstrations` (eval) | `rows.jsonl`, `ledger.jsonl`, `run.json`, `audit/`, `assembly-a/`, `freeze.json`, `dryrun.json`, `wall.json` |

## Experiment A (rule policies during a split)

```sh
experiments/program/run_a.sh dev   --workers 8   # 30 development parents; tune; freeze R*
experiments/program/run_a.sh eval  --workers 20  # 1,024 held-out parents, clean frozen commit
experiments/program/run_a.sh smoke --workers 8   # the eval pipeline on 8 integration seeds
experiments/program/run_a.sh eval --dry-run      # print the plan, run nothing
```

Every mode runs these steps, in order:

1. `python -m oal.program.seeds --check` expands every namespace of `seeds.toml` and proves
   they are pairwise disjoint. That includes the keyed demonstration stream and every RL
   training seed.
2. `python -m oal.program.a_families --check` confirms the family manifests match their
   generator table.
3. `oal parents` writes `parents.jsonl`, the resolved parent manifest. It holds the role map,
   every drawn value, the exogenous digests and the physics digest. It runs no engine.
4. `oal sweep` runs every policy on all 36 conditions of every parent, plus the uncut twin
   and the controls. The sweep is resumable: rerun the same command after an interruption
   and the rows already written are skipped.
5. In `dev` mode only, `python -m oal.program.a_rules tune` evaluates the nine-point
   resource-aware grid and selects R*. It writes `frozen/rstar.json` with the whole grid.
   If a different frozen choice already exists, it refuses (exit 3) unless `--refreeze` is
   given.
6. `python -m oal.program.a_rules analyse` produces Table A1, Figures A1-A3, the four-part
   rule, the role frequencies, the cost and the sample-size check.
7. The script writes `freeze.json`, which records:
   - the git revision and whether the tree was clean
   - lock-file hashes
   - the binary hash
   - family, policy, registry, R*, parents and rows hashes
   - the machine and worker count
   - start and stop times
8. It records one success trace and one failure trace for R* and both controls.

Outputs go to `runs/program/a/<mode>/`:

- `rows.jsonl` and `rows.jsonl.run.json`
- `parents.jsonl`
- `rstar.json` (`dev` only)
- `freeze.json`
- `traces/`
- `analysis/`, which contains `table_a1.{md,csv}`, `table_a1_aggregate.md`, `fig_a*.svg`,
  `summary.json` and `a_report.html`

## Inputs

| File | What it fixes |
| --- | --- |
| `seeds.toml` | Every seed namespace of the program, plus the identity mapping onto the split, incident and mission generators. |
| `a_policies.toml` | The six policies in protocol order, the resource-aware grid and the analysis constants: 50,000 resamples, seed 20261214, alpha 0.05 over 15 comparisons, 5 pp and 2 pp margins. |
| `frozen/rstar.json` | The tuned resource-aware point and R*, with the whole grid. Written by `dev`, read by `eval` and by Experiments B and E. |
| `../../scenarios/families/prereg-a/*.toml` | Families A1-A3 for development. Rendered by `python/oal/program/a_families.py`. |
| `../../scenarios/families/prereg-a/eval/*.toml` | The same families plus the test-only combined configuration. |

The family files are kept in a subdirectory so that the top-level conformance tests and the
default `oal sweep` family set are unchanged.

### Policy mapping (rule registry revision `rules/1`)

| Protocol | Spec |
| --- | --- |
| local-only (control) | `local_only` |
| static split (control) | `static_split` |
| greedy pull | `greedy_pull` |
| EDF pull | `edf_pull` |
| earliest predicted delivery | `earliest_delivery` |
| resource-aware earliest delivery | `resource_aware[soc_guard=0.1,soc_pen=60e,temp_guard=5000,temp_pen=60t]`, for e and t each in {0, 1, 4} |

### Seed namespaces used here

Seeds map onto the generator by identity. Each parent seed is passed to `oal sweep` as an
explicit list. `oal tune` is not used, because it accepts generator-dev seeds only.

- `split_dev`: 10,000 to 10,029. Development and tuning.
- `split_eval`: 100,000 to 101,023. Held out, `eval` only.
- `integration`: 1,000 to 1,999. `smoke`, plus the structural tests of the evaluation
  variant.

## Verdicts

`analyse` reads the seed namespace from the rows.

**Confirmatory verdict.** It prints one only when all of the following hold:

- every row is from `split_eval`
- all 1,024 × 36 × 6 cells are present

**Development mode.** Rows from `split_dev` get status `development` and no verdict. The
rule checks are printed as in-sample diagnostics.

**Pilot status.** A matrix with missing cells is a `pilot`. Its incomplete parents are left
out of the inference.

**Intervals.**

- Aggregate differences use the Bonferroni-adjusted level 1 − 0.05/15.
- Per-condition intervals are marginal 95% intervals, labelled descriptive.

## Tests

- `crates/oal-conformance/tests/prereg_a.rs` is gate G1. It checks:
  - every protocol number on all 30 development parents
  - different seeds give different scenarios
  - no parent uses the `split24` fixture
  - policy changes keep every exogenous digest and ledger event
  - eval = dev + combined, with exactly one combined parent per aligned block of four
- `python/tests/test_program_a.py` checks:
  - the families are in sync
  - the registry is disjoint
  - the bootstrap matches `oal.stats`
  - tuning ties
  - the four-part rule
  - development, pilot and confirmatory status

## Interpretations recorded for the deviation log

1. **Derating.** One island worker is derated at 1 s, after the first placement decisions,
   through a private `Throttle` fault of 40-70% speed. Each island worker's service time is
   60 s × U(0.85, 1.15).
2. **Return capacity.** The return contact is a fixed 30 s window. Its rate gives:
   - ample: 125% of the results
   - scarce: 50% of the results
   - impossible: the same 30 s window, at a rate too low to carry one complete result
   - uncut: no cut
3. **Ad ages.** Ages {2, 30, 90, 180} s are applied to the adverts of every island sender
   (`stale_all`). The generator delays the first 320 adverts of each sender. Receipt loss is
   drawn from {0, 5%, 15%}.
4. **Asymmetric links (A2).** Each direction of each island link draws a rate from
   0.2-2 MB/s.
5. **Interrupted edge (A2).** In half of the parents, a directed interruption becomes a
   whole-link `LinkEnable` fault at one drawn endpoint. The engine has no one-way link
   outage, so both directions go down. The fault applies from 1/3 to 2/3 of the cut.
   "Rejoining capacity" is that link coming back.
6. **A3 power and thermal values are this program's own declared numbers.** None come from
   the protocol:
   - payload reserve 20%
   - initial charge = reserve + U(0.25, 1.25) × the cut's nominal 135 kW draw over 99 kWh
   - per-node eclipse from the cut start to U(30%, 100%) of the cut
   - initial temperature 0.2-10 K below the 330 K hot limit, scaled with cut length
   - cooling factor U(0.78, 0.88)
   - radio 20 kW, following the `resource_treatment` precedent
7. **Finite relay (A3).** Results are returned through relay R. During the cut the island
   can reach R, and the cut closes R's gateway. Competing far traffic is released at the
   start and sized to 25% of the return window's capacity. FIFO order at R makes this share
   approximate.
8. **Return path in A1 and A2.** Both return directly to G. Only A3 uses the relay.
9. **Combined configuration** (evaluation families only). In exactly one parent per aligned
   block of four seeds, it applies all of these:
   - triangle topology
   - D-side return
   - broken E-F link
   - jobs released in three batches at 0, 1/3 and 2/3 of the cut, with keyed per-job
     assignment
10. **Decision delay.** A simulated 10 ms for every policy, with no cost.
11. **Resource-aware point (0, 0).** It keeps the rule's fixed exclusion of local work at or
    below the reserve or hot limit.
12. **Regime probabilities.** In the family files these are generator weights. The
    analysis applies its own 1/9 weights to the ample conditions.

## Experiment B (lost-receipt communication-gap endurance)

`run_b.sh` runs `oal gaps run` over every development or held-out parent (4 incident rules ×
6 gaps × 2 workloads × 2 relay regimes × 2 deadline modes) with placement held at R*, then
`python -m oal.program.b_gaps` (Table B1, Figures B1-B3, demonstrated ranges). The generator is
`crates/oal-scenario/src/incident_gen.rs`, the rules `crates/oal-policy/src/held.rs`, the
scorer `crates/oal-eval/src/endurance.rs`. Its success definition scores all offered value
(condition 1), not the split cohort.

## Experiment C (judgment about stale messages): pilot only

`run_c.sh dev [--parents N] [--demo-parents N] [--train-seeds a,b,c] [--epochs E]` refits
R*_age on the 128 `judgment_dev` parents × 8 cells and rewrites `frozen/rstar_age.json` (with
the family digest and the `oal-judgment` binary's sha256), builds a private demonstration set
(4,096 `demo_seeds` parents by default, one judgment focal decision each, four salts), trains
the three information treatments × seeds 2101-2103, picks one threshold triple per treatment on
the validation parents, and evaluates 15 policies on the first N development parents.
`run_c.sh eval [--tier 1024|512|256]` does the same on `judgment_eval` from a clean committed
tree, with the registered seeds, 60 epochs and the default 4,096 demonstration parents only, and
refuses a stale `rstar_age.json` (another family digest, binary or R*: rerun `dev` and commit).
Both read R* from `frozen/rstar.json` without a default, pass it to `oal-judgment` as
`--rstar`, and refuse any R* but `edf_pull`, the rule C's construction runs in every
continuation and builds R*_age on. Code: `python/oal/program/c_judgment.py`,
`crates/oal-cli/src/bin/oal-judgment.rs`, `crates/oal-scenario/src/judgment_gen.rs`,
`crates/oal-policy/src/age.rs`. **What the verdict can be.** Development output is
"development only". Every evaluation output is a **pilot** (`study_status = "pilot"` on every
policy row, table and the report): section 4 trains the rankers on identical 3,584 decisions of
the frozen, audited Experiment F corpus with a judgment stratum, which does not exist yet (F
ruling 6, deviation log entries 54-55), and tiers 512 and 256 are pilots in any case. The
verdict therefore names its blockers and never states "evidence for useful judgment", "no
evidence for useful judgment" or a ruled-out five-point advantage as a result; those readings
become reachable only when `verdict()` is given the provenance of that F corpus. The models and
thresholds are fitted inside the run that scores them, before any evaluation row exists;
`manifest.json` records their hashes, the binary, the family digest and the frozen rule files.

## Experiment E (battery storage and thermal limits on the 96-node parent)

`run_e.sh` runs `oal-mission run` over every parent's twelve arms with placement held at R*,
then `python -m oal.program.e_mission` (convergence matrix, confirmatory contrasts, cold-start
sensitivities, diagnostics). The generator is `crates/oal-scenario/src/mission_gen.rs`, the
driver `crates/oal-eval/src/mission.rs`. The study's frozen cohort is the jobs released to the
affected arc's compute nodes in [cut start, cut end): `Summary.cohort` less the island work
still pending at the cut start and less jobs released exactly at the cut end
(`crates/oal-conformance/tests/mission.rs` checks the relation).

- **Periodic rule (amendment 7).** One common 24-cycle warm-up for every arm; convergence is
  recorded from cycle 8 and judged on cycles 22-24 (charge, temperature, pending work, no
  growth at all of the unresolved count, no bus violation). A contrast is eligible only if all
  its arms converged on all eight development parents and has a verdict only if they converged
  on all 64 evaluation parents; parents are never dropped. The same differences after exactly 24
  cycles over every parent are always reported, 95% descriptive, as exploratory. The eval
  analysis reads `runs/program/e/dev/` of the same build for eligibility.
- **Tiers.** `--arms all|e1|E1-nominal-1.00,E1-nominal-1.25`: the drop order's tiers, the only
  selections a scored run accepts. The three-contrast correction (98.33%) is kept in every tier.
- **Memory.** An E1 arm holds about 2.4 GiB at peak. `oal-mission` runs the heaviest arm alone,
  measures its peak and admits at most `budget / peak` arms at once (`--max-rss-gb`, never more
  than the memory available at start less 5 GiB for the host).
- **Provenance.** Every row carries the run fingerprint; a resume refuses a row of another run.

## Experiment F (the frozen fork-v1/2 demonstration corpus)

`run_f.sh` builds, audits, freezes and verifies the simulator-labelled demonstration corpus
shared by the numerical ranker and the Qwen fine-tune, then runs the exact-resume dry run on its
rows. It is the CPU go/no-go gate for the GPU rental (`jobs/README.md`, "Go/no-go checklist").
Configuration: `f_corpus.toml` (schema 2), as amended by the binding ruling
`docs/amendments-experiment-f.md`. Code: `python/oal/program/f_corpus.py` (generation and assembly),
`f_audit.py` (leakage checks, regeneration, statistics, freeze, rental conditions), `f_score.py`
(baselines and answer scoring), `python/oal/ranker/demonstrations.py` (the teacher).

- `dev` uses the `integration` namespace and the development profile, so its freeze is always
  `development`. `eval` uses the `demonstrations` namespace and the production profile, from a
  clean tree only. The production corpus is generated once, by the program owner.
- `--tier full|half|quarter` (production; full is 3,584/768/768/512 train/dev/test/holdout) or
  `smoke|pilot|quarter|half|full` (development; smoke is the default). The tier is recorded in
  `run.json` and `freeze.json`. Only `full` can pass the rental gates.
- `--dry-run` prints the plan; `--skip-dryrun` skips the Qwen dry run; `--sample F` sets the
  regeneration sample.
- The teacher (`fork_v1_label`, revision `fork-v1/2`) forks each focal barrier into every valid
  action under salts 1-4 (salt 0 is the identity, kept for the identity check). It continues
  with R* and keeps, in order: no hard violation, best share, best receipt, least reserve
  crossing. The survivors are the optimal set O. The tie-break is then the rule's choice r if
  r is in O, then least input bytes, then lowest index. Every row stores r, O, the deciding step
  and the four forks' outcomes.
- R* (`frozen/rstar.json`) drives every continuation and the focal choice of strata A1-A3 and
  the hardware holdout. R*_age (`frozen/rstar_age.json`) is used only for the judgment
  stratum's focal behaviour and r.
- Regimes: return is ample:scarce:impossible:uncut = 4:3:1:4; cut start is c02/c10/c30 with
  equal probability. Both are independent keyed draws (`oal.f.regime/2`).
- Loss weight 3.0 on decisive training rows (at least one valid action outside O), 1.0 otherwise.
  The ranker is unweighted.
- `python -m oal.program.f_score baselines DIR` gives the four baselines (majority type, always
  `run_local`, r, exact uniform expectation): strict, set, share regret and receipt regret, on
  all, decisive and rule-out rows. `score DIR ANSWERS --model NAME` scores a model with
  parent-clustered bootstrap intervals (50,000 draws, seed 20261214) against the best baseline.
- The hardware holdout family is `scenarios/families/prereg-f/f-hardware.toml` on the
  `experiments/fleet/holdout.toml` fleet (asset IDs 1000-1999, disjoint from training). The
  judgment stratum reads `scenarios/families/prereg-c*.toml` when Experiment C writes it, and
  until then records a shortfall.

The engineer's departures W1-W12 (deviation log entries 58-69) as they stand after the ruling:

| W | Entry | Now |
| --- | --- | --- |
| W1 | 58 | Restated: the branch merges `engine/shared-event-loop` (families and R* included). R* is read from `frozen/rstar.json` with no default. The production corpus is refrozen on the final revision. |
| W2 | 59 | Partly fixed: the hardware holdout is built. Judgment (needs C's family and R*_age) and check 8 stay absent, so the freeze stays at `development` (ruling 6). |
| W3 | 60 | Kept: development uses integration seeds; `eval` uses the `demonstrations` stream. |
| W4 | 61 | Kept: salts exactly [1,2,3,4]; salt 0 is tested separately as the identity (`test_f_g4.py`). |
| W5 | 62 | Kept (entry 62, A†): island roles D/E/F with at least two valid actions; judgment focal only. |
| W6 | 63 | Fixed (superseded by entry 71): the keyed 4:3:1:4 and equiprobable cut draws. |
| W7 | 64 | Kept (A†): nominal input bytes, the job input size for an offer and zero otherwise, at tie-break step 6. |
| W8 | 65 | Kept: share equality within 1e-9 of the maximum. |
| W9 | 66 | Kept, made conservative: the byte screen uses the longest valid response. `oal.qwen.token_fit` is the token check on the GPU host. |
| W10 | 67 | Kept: salt exposure is audited per stratum, and the stochastic probe proves matched histories and changed future draws. |
| W11 | 68 | Fixed by `fork-v1/2` (entry 70). Index-decided labels are a rental gate (at most 5%). |
| W12 | 69 | Kept: relative times to three decimals and explicit unbounded durations. The selected-barrier probe compares prompts and tensors. |

## Experiment D (equal-interaction RL pilots)

`run_d.sh calibrate|harness|pilot` (its own modes; `--workers` is unused because the thread
budget is fixed at three trainers with two torch threads each) drives
`python -m oal.rl.pilot` and then `python -m oal.program.d_rl`. Training and evaluation
parents are drawn from the nine primary conditions of A (`scenarios/families/prereg-a/`,
`c02/c10/c30_ample` of A1-A3) by a keyed draw on the parent seed (`oal.rl.mixture`). The
learner decides for the island workers D, E and F; every other node runs R*.

| Mode | Seeds | Output |
| --- | --- | --- |
| `calibrate` | trainer 3999, integration parents | `runs/program/d/dev/calibrate/calibration.json` (weights discarded) |
| `harness` | trainer 3999, integration parents | `runs/program/d/dev/harness/` and `report/` (harness check) |
| `pilot [--tier full\|3101-3102\|3101] [--cap-min 60]` | trainers 3101-3103, `rl_eval_pilot` | `runs/program/d/eval/pilot/` and `report/` (frozen commit only) |

The pilot runs R* on the 256 RL-evaluation parents, the checkpoint restart check, then one
three-method block per trainer seed. Each run checkpoints every 50 waves and resumes on rerun
after its fingerprint is checked. A run still training at the cap is checkpointed, marked
incomplete and never evaluated on the 256 parents.

## The whole program and the evidence report

```sh
experiments/program/run_all.sh dev  --workers 8                      # development, every runner present
experiments/program/run_all.sh eval --workers 20 --budget-minutes 120 # held-out, the author's run plan
experiments/program/run_all.sh eval --workers 20 --dry-run            # print the plan, run nothing
python -m oal.program.report --runs runs/program --out runs/program/report.html   # from python/
```

`run_all.sh` runs, in priority order:

1. `freeze.sh` writes `runs/program/freeze.json` (`freeze-dev.json` for dev) before any scored
   row; every runner checks that one record again before it writes (`program_freeze` in
   `common.sh`, which binds its run directory in `freeze-binding.json` and refuses a held-out
   directory bound to another build): git revision, `Cargo.lock` and `uv.lock` hashes, native module and binary hashes, the
   `oal.obs` schema digest (native must equal `layout.json`), the seed registry, the frozen
   policy and family files, the protocol hash, the analysis-code hash and the machine. The
   evaluation freeze refuses a dirty tree, and refuses to resume against a different
   fingerprint (amendment 1). `OAL_DECISION_RECORD` adds the decision record's hash.
2. The entry gates (`python -m oal.program.gates`, G0-G6 of section 1.2: the conformance tests
   and Python tests that demonstrate each) write `gates.json`. Always for `eval`; `--gates` for
   `dev`. A held-out experiment whose gates did not pass on the frozen commit is **not run**.
3. `python -m oal.program.plan make` writes `plan.json` (`plan-dev.json`) before the first
   scored row; an evaluation plan is never re-planned once held-out rows exist.
4. A, then B, E, F, C, then D. An absent runner (`run_<x>.sh`) is skipped with the reason.
   Without `--budget-minutes` each runs at its full tier, one after another. With it they run
   concurrently, an experiment starting once its threads fit within `--workers`, each under
   `timeout` at the end of its window. A and B are protected: at their cap
   `python -m oal.program.plan archive` keeps complete consecutive 64-parent blocks
   (`archive.json`, `rows.archived.jsonl`). Finished steps are skipped on a rerun (`--fresh`
   reruns them); every runner resumes its own work. Step times go to `timings[-dev].json`.
5. The report.

**The run plan** (decision record, "Run plan" and "Drop order"). Offsets from the start, caps and
threads at 20 threads (scaled by `workers / 20`): A 0-25 min, 8 threads, protected (1,024 x
216); B 0-25, 4, protected (640 x 192); F 0-45, 8; E 10-55, up to 8; C 45-105, 6; D 45-105, 6;
the last 15 minutes are kept for the report. With a budget, each cap is min(author cap, budget -
15 - start). Each tier is the largest whose projected wall time (measured development CPU
seconds per unit x units / threads x 1.2) fits its cap; nothing held-out is read. Tiers:

| Exp | Tiers, in drop order | Passed to the runner as |
| --- | --- | --- |
| E | 64 x 12 arms; 64 x six E1 arms; 64 x E1 nominal 1.00 and 1.25; omit | `OAL_E_ARMS` (reduced tiers call `oal-mission run --arms` directly, because `run_e.sh` always runs every arm) |
| D | trainer blocks 3101-3103; 3101-3102; 3101; checkpoint and stop | `OAL_D_SEEDS` |
| C | 1,024; 512; 256 consecutive parents from 310000, x 8 cells x 15 runs; omit | `OAL_C_PARENTS` |
| F | 3584/768/768/512; 1792/384/384/256; 896/192/192/128 | `OAL_F_QUOTAS` |

E workers are also bounded by memory: (MemAvailable - 5 GiB host reserve - `--non-e-gib`) /
the measured peak RSS per concurrent arm (the `VmHWM` of each `oal-mission` batch over its
workers), at most 8. A budgeted experiment with no measured development cost is omitted, never
guessed; A and B run regardless. `OAL_TIER`, `OMP_NUM_THREADS`, `RAYON_NUM_THREADS` and the BLAS
thread variables are set to the planned values for every runner.

**The report** (`python/oal/program/report.py`) is one self-contained HTML file: no script, no
network reference, system fonts, light and dark, phone width, tabular numerals (the stylesheet
of `oal.report.html`). Its header gives the commit, the freeze manifest hash, the machine and
thread cap, and the four evidence labels. Then one section per experiment, A to F, in protocol
order: status first, the question, the pre-registered decision rule and its result, tables
and figures, and what it cannot establish (from the protocol). Then the engineering
measurements (measured), the deviation log rendered from section 12 of the protocol, and
everything not run. The loader refuses any run directory holding a row or run manifest whose
`backend` (or `evidence`) is `mock`, or with `is_mock: true`: the report is not built (exit 3).

Statuses follow the author's not-available table literally: no rows or an absent runner is
**not run**; held-out rows without the experiment's entry gates passed on the frozen commit are
**not run**; development seeds only are **development only**; missing assigned rows, a stale
analysis, or a run commit that differs from the freeze are **incomplete**. Only **complete**
shows a confirmatory verdict; every other state shows *not available* for every decision.

### The study interface (`python/oal/program/__init__.py`)

Each experiment is asked, by run directory (`runs/program/<x>/<dev|eval>`), for:

| Method | Returns |
| --- | --- |
| `status(run_dir)` | `Status(state, counts, reason, qualifiers)`; state is `not_run`, `development`, `incomplete` or `complete` |
| `tables(run_dir)`, `figures(run_dir)` | `Fragment(kind, html, caption, evidence, study_status)`: self-contained HTML or SVG with a caption |
| `claims(run_dir)` | `Claim(decision, rule, outcome, evidence, study_status, detail)`, one per pre-registered decision |
| `limits()` | the protocol's "Cannot establish" text |
| `cost(run_dir)` (optional) | measured development cost for the plan and the engineering section |

A, B, D, E and F are adapted by shims in `report.py` (`AStudy`, `BStudy`, `DStudy`,
`EStudy`, `FStudy`) that call their modules' own functions and constants (`a_rules`,
`b_gaps`, `d_rl.load`/`completeness`, `e_mission.provenance_problems`/`diagnostics_table`,
`f_audit`'s freeze record) over the files their runners write. C is imported as
`oal.program.c_judgment` when it exists and implements the interface; until then it is
reported as not run. A runner that wants a budgeted tier writes its measured development cost
to `runs/program/<x>/dev/cost.json` as `{"cpu_s_per_unit": ...}` in the plan's unit.
