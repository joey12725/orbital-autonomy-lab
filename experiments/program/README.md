# Experiment program (protocol OAL-CPU-01)

Protocol OAL-CPU-01, [`docs/preregistration.md`](../../docs/preregistration.md). Every outcome
number this directory produces is **simulated**: engine episodes under declared synthetic
scenario families. Cost figures read from a run manifest are **measured** on the machine and
commit that ran it.

The protocol's rulings and amendments of 14 December 2026 are in
[`docs/amendments.md`](../../docs/amendments.md) (cited below as "ruling N", "amendment N",
"entry N" and "the decision record") and
[`docs/amendments-experiment-f.md`](../../docs/amendments-experiment-f.md) (the Experiment F
ruling, entries 58 to 75).

**Status: under development.** This page describes the commands as they are built on this
commit, including the section 8 profile (`run_profile.sh`), the holdback list (`python -m
oal.program.f_seal holdback`) and stopping and resuming `run_all.sh`. They change without
notice. The registered evaluation ran once, on 17 December 2026, from the commit tagged
`oal-cpu-01-freeze`; its results are in [`docs/results.md`](../../docs/results.md), and this page
reports none. Its held-out seeds are spent: another evaluation needs a new registration. Some tests and
some of C's early development pilots used registered seeds before the freeze; entry 185 of
[`docs/amendments-before-freeze.md`](../../docs/amendments-before-freeze.md) records each use
and what changed in consequence.

## The runners

One runner per experiment, all with the same arguments, environment and output layout
(`common.sh`, sourced by each):

```sh
experiments/program/run_a.sh dev|eval [--workers N] [--parents N]   # Experiment A, section 2
experiments/program/run_b.sh dev|eval [--workers N] [--parents N]   # Experiment B, section 3
experiments/program/run_c.sh dev|eval [--workers N] [--parents N] [--tier T]   # Experiment C, section 4 (exclusion of a five-point gain)
experiments/program/run_e.sh dev|eval [--workers N] [--parents N] [--arms SEL] [--max-rss-gb G]   # Experiment E
experiments/program/run_f.sh dev|eval [--workers N] [--parents N] [--tier T]   # Experiment F, section 7
```

- `dev` runs the development namespace, `eval` the held-out namespace, once, from a clean
  committed tree. `eval` runs only as a study of `run_all.sh eval`: under its launcher while
  `run_all.sh` holds the program lock and counts the launch under the program's evaluation
  freeze (`python -m oal.program.launch under-lock`: the launch's start line records the
  fingerprint of `runs/program/freeze.json`); called by hand, by a launcher holding a lock of
  its own or by one without `--freeze`, it refuses (exit 2) before anything runs.
  `--workers` defaults to 8. `--parents N` (development only) runs the first N
  development parents.
- Exit status, the same for every runner, `run_all.sh` and the `oal.program` modules: 0 done;
  2 refused before doing anything (a bad argument, a missing or stale input, a dirty tree for
  `eval`, another build), with the reason on stderr; 3 a registered check failed or a gate
  blocks; anything else is an infrastructure failure, which `run_all.sh` retries at most twice
  with identical inputs, counted over every launch of the same frozen work. A refusal or a
  failed check is never retried. D's pilot exits 1 when a
  trainer crashed (the retry resumes it from its checkpoint), apart from a budget stop. The
  binaries the runners call (`oal`, `oal-judgment`, `oal-mission`) exit 2 on every error they
  report and 101 on a panic, and the dry run `oal.qwen.dryrun` exits 3 when it fails; no
  module lets a refusal leave as `SystemExit` text (exit 1). `python/tests/
  test_program_integration.py` holds the convention across the merged modules.
- Parents come from the seed registry `seeds.toml` and nowhere else: the runners list them with
  `python -m oal.program.seeds --list NAME`, and the Rust generators compile the same file in
  (`crates/oal-scenario/src/seed_registry.rs`). The registry is pinned to the reviewed one:
  `seeds --check`, the evaluation freeze and the checklist's `registry` item compare its
  SHA-256 with `oal.program.seeds.REVIEWED_SHA256` (`c0a1065c...`) and refuse any other file,
  even when the run and the checkout agree on it; `python/tests/test_program_seed_registry.py`
  compares it with the namespaces of sections 1.3 and 5 written out as literals and expands the
  demonstration and trainer streams against every held-out namespace.
- B and E hold placement at the frozen strongest rule R* in `frozen/rstar.json`, written by
  `run_a.sh dev`. Its `rstar` key is the full spec, the rule and every parameter as the
  engine ran it (`rstar_as_run` is the same rule as spelled in `a_policies.toml`). They refuse
  to start without it.
- Output goes to `runs/program/<letter>/<dev|eval>/` (`a` to `f`), git-ignored through
  the repository's `/runs/` rule. Every run resumes: rerunning the same command skips the work
  already written. A resume refuses any existing row whose run fingerprint differs from the
  one this build would write (another binary, family version, policy spelling, rules
  revision or row schema), and each run manifest keeps one
  entry per invocation with its start and stop times (see `crates/README.md`, "Runner
  provenance").

Environment variables, the same for every runner:

- `OAL_PYTHON` sets the interpreter (with numpy). The default is `python/.venv/bin/python` of
  this checkout or, in a git worktree that has none, of the main checkout; the runner stops if
  it is missing.
- `OAL_BIN` sets a prebuilt `oal` binary; `oal-mission` and `oal-judgment` are taken from the
  same directory. By default the runner builds all three with `cargo build --release -p oal-cli` into
  `CARGO_TARGET_DIR` (default `target/`), and the native module `oal_engine` (which D and F run
  and the freeze record hashes) as a private wheel put first on `PYTHONPATH` (`program_native`;
  `maturin` from `PATH` or beside the interpreter). A development run given `OAL_BIN` uses the
  environment's `oal_engine` as it is; `eval` always builds both.
  Both builds go through `program_cargo_env` (the same one `check.sh` uses): `--release` with
  CARGO_ENCODED_RUSTFLAGS and CFLAGS that remap the checkout, the target directory and the cargo home to
  fixed names, and no path compiled into any binary (the binaries find `scenarios/` and
  `experiments/` at run time, from `OAL_REPO`, which the runners and the `oal` Python package
  set to their own checkout). The same commit then builds byte-identical binaries and native extension in any
  checkout, so the SHA-256 pinned in a committed frozen file (C's `rstar_age.json`) matches a
  fresh clone. The freeze record names the scheme (`build_scheme`); an evaluation freeze
  refuses binaries built any other way.
- `OAL_RUNS` moves the output root (default `runs/` of this checkout).
- `OAL_ALLOW_DIRTY=1` lets `eval` run on a dirty tree. The run is then recorded as not frozen.

Runner-specific extras: `run_a.sh` also has a `smoke` mode (the eval pipeline on 8 integration
seeds, written to `runs/program/a/smoke/`), an `explore-forecast` mode (below), `--dry-run`
(print the plan, run nothing) and `--refreeze` (replace a different frozen R*). A partial
`--parents` run of A never freezes, and needs at least two parents: with one, its tuning
refuses after the sweep (exit 2), since the development sizing needs the spread of two.

| Runner | Namespaces | Output files |
| --- | --- | --- |
| `run_a.sh` | `split_dev`, `split_eval` (smoke: `integration`) | `rows.jsonl`, `rows.jsonl.run.json`, `parents.jsonl`, `rstar.json` (dev), `freeze.json`, `traces/`, `analysis/` |
| `run_b.sh` | `incident_dev`, `incident_eval` | `rows.jsonl`, `rows.jsonl.run.json`, `report/` (Table B1, Figures B1-B3), `COMMIT` |
| `run_c.sh` | `judgment_dev`, `judgment_eval`; fitting inputs from F's exports (eval, dev `--f-corpus`) or private `integration` demonstrations (dev pilot) | `rstar_age_rows.jsonl`, `demo_rows.jsonl` (dev pilot), `models/`, `check8_learner.json`, `learner_lock.json`, `fit_cost.json`, `eval_rows.jsonl`, `policy_rows.jsonl`, `manifest.json`, `analysis.json`, `report.md` |
| `run_e.sh` | `mission_dev`, `mission_eval` | `rows.jsonl`, `run.json`, `invocations.jsonl`, trajectories and timing, `analysis.json`, `report.html` |
| `run_f.sh` | `integration` (dev), `demonstrations` indices 4,096 to 99,999 (eval) | `rows.jsonl`, `ledger.jsonl`, `run.json`, `run_sealed.json`, `assembly-a/`, `exports/`, `parents.json`, `sealed/`, `freeze.json`, `dryrun.json`, `wall.json`, `c_admission.json`; under an evaluation freeze one line of `runs/program/f-decisions.jsonl` |

## Experiment A (rule policies during a split)

```sh
experiments/program/run_a.sh dev   --workers 8   # 30 development parents; tune; freeze R*
experiments/program/run_a.sh eval  --workers 20  # 1,024 held-out parents, clean frozen commit (run by run_all.sh eval only)
experiments/program/run_a.sh smoke --workers 8   # the eval pipeline on 8 integration seeds
experiments/program/run_a.sh eval --dry-run      # print the plan, run nothing
```

Every mode runs these steps, in order:

1. `python -m oal.program.seeds --check` expands every namespace of `seeds.toml` and proves
   they are pairwise disjoint. That includes the keyed demonstration stream and every RL
   training seed.
2. `python -m oal.program.a_families --check` confirms the family manifests match their
   generator table (a differing file is refused, exit 2).
3. `oal parents` writes `parents.jsonl`, the resolved parent manifest. It holds the role map,
   every drawn value, the exogenous digests and the physics digest. It runs no engine.
4. `oal sweep` runs every policy on all 36 conditions of every parent, plus the uncut twin
   and the controls. The sweep is resumable: rerun the same command after an interruption
   and the rows already written are skipped. Every row carries `binary_sha256`, the SHA-256
   of the `oal` binary that wrote it: the build's identity, the same digest the program
   freeze record holds (`binaries_sha256.oal`). With `--freeze` (the runner passes the
   program freeze record) the sweep refuses to write unless the record holds its digest;
   held-out parents need an evaluation record. `eval` builds `oal` from the clean tree and
   accepts a prebuilt `OAL_BIN` only when it is byte-identical to that build.
5. In `dev` mode only, `python -m oal.program.a_rules tune` evaluates the nine-point
   resource-aware grid and selects R*. It writes `frozen/rstar.json` with the whole grid.
   If a different frozen choice already exists, it refuses (exit 3) unless `--refreeze` is
   given.
   The frozen file also carries the development sizing (`sample_size`, section 2, "Held-out
   sample size") with each decision's underpowered flag, declared before any held-out parent
   is opened.
6. `python -m oal.program.a_rules analyse` produces Table A1, Figures A1-A3, the four-part
   rule, the role frequencies, the cost and the sample-size check. It evaluates every gate of
   A's verdict boundary (`docs/amendments.md`, "Conditions for not-available verdicts") and
   writes each result to `analysis/summary.json` (`gates`): the complete matrix, the complete
   development matrix behind the frozen choice, G1 matched draws (one exogenous digest per
   unit across the six policies) and distinct parents, the impossible floor (split share
   exactly 0), the frozen choice against the rows' rules revision and canonical specs, one
   build held by the freeze record (and, for eval, a clean evaluation freeze bound to the run
   directory), the frozen family files of the split, and the underpowered declaration. A
   held-out run with a failed gate is `invalid` and one with a gate it could not evaluate is
   `not confirmatory`; neither prints a verdict. A confirmatory verdict states the
   underpowered declaration.
7. The run is bound to the program's one freeze record (`program_freeze`,
   `runs/program/freeze.json` or `freeze-dev.json`, and `freeze-binding.json` in the run
   directory): git revision, clean tree, lock-file and binary hashes, frozen files, machine.
8. It records one success trace and one failure trace for R* and both controls.

Outputs go to `runs/program/a/<mode>/`:

- `rows.jsonl` and `rows.jsonl.run.json`
- `parents.jsonl`
- `rstar.json` (`dev` only)
- `freeze.json`
- `traces/`
- `analysis/`, which contains `table_a1.{md,csv}`, `table_a1_aggregate.md`, `fig_a*.svg`,
  `summary.json` and `a_report.html`

Figure A2 is the funnel of protocol amendment 5, one figure per stage: finished inside the
cut, staged by the cut end, staged by the deadline and accepted (the split value), each a
share of the cohort's full value and linked by attempt, plus all on-time value as a separate
figure that is not a funnel stage. `summary.json` holds `funnel_check`: whether accepted lies
within staged within finished for every rule, family, regime and parent, and every row where
an accepted result was first staged only after the cut end. Table A1 carries the stage shares.

### Exploratory forecast sensitivity

```sh
experiments/program/run_a.sh explore-forecast --workers 8
```

Protocol amendment 3 (deviation entry 12), exploratory only. The frozen six policies run on
the 30 development parents and the nine ample conditions of
`scenarios/families/explore-forecast/`: the A families with the return forecast (the direct
contact, or the relay's gateway in A3) shifted, opening and closing together, by -20%, 0 or
+20% of the cut length in one equiprobable draw per parent, and the same families with that
forecast omitted. Realized links, deadlines and other forecasts are unchanged; the sweep's
uncut twin, whose return is open from the epoch, keeps the exact forecast. Without its
forecast a live return contact is not used (a node routes to ground only along a forecast or an
advertised ETA), so the omit variant measures that routing limitation. Output goes to
`runs/program/a-explore/`: the sweep rows, `parents.jsonl`, and `analysis/rows_exploratory.jsonl`
(every row labelled `study_status = "exploratory"`) with `analysis/explore_summary.json`
(descriptive means per variant, policy and drawn shift). Nothing is tuned or frozen.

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

### Policy mapping (rule registry revision `rules/2`)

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
11. **Resource-aware point (0, 0).** It has no fixed exclusion (entry 22 removed it): with
    both penalties at zero, local work at or below the reserve or at or above the hot limit is
    not forbidden, and the point decides exactly as `earliest_delivery`. A positive penalty
    still forbids local work past its own limit (`local_penalty` in
    `crates/oal-policy/src/rules.rs`; tests
    `zero_penalties_decide_as_earliest_delivery_even_at_either_limit` there and
    `prereg_a::both_zero_penalties_reproduce_earliest_delivery_events_at_either_limit`).
12. **Regime probabilities.** In the family files these are generator weights. The
    analysis applies its own 1/9 weights to the ample conditions.

## Experiment B (lost-receipt communication-gap endurance)

`run_b.sh` runs `oal gaps run` over every development or held-out parent (4 incident rules ×
6 gaps × 2 workloads × 2 relay regimes × 2 deadline modes) with placement held at R*, then
`python -m oal.program.b_gaps` (Table B1, Figures B1-B3, demonstrated ranges; rows that are
missing, malformed, incomplete or of another namespace are refused with exit 2, and planning
checks that disagree with the protocol block with exit 3). The generator is
`crates/oal-scenario/src/incident_gen.rs`, the rules `crates/oal-policy/src/held.rs`, the
scorer `crates/oal-eval/src/endurance.rs`. Its success definition scores all offered value
(condition 1), not the split cohort.

## Experiment C (the stale-advertisement judgment family): exclusion of a five-point gain

Rulings A and D of `docs/amendments-before-freeze.md` (entries 76-80, 83, 86-92, 101). The
study asks whether a five-point weighted gain of the full-view ranker over R*_age at the
matched focal decision can be **excluded**. A scored run reads exactly "five-point gain
excluded" or "five-point gain not excluded"; development and pilot runs give no verdict.

`run_c.sh eval [--tier 1024|512|256]` runs from a clean committed tree with the registered
seeds and 60 epochs:

1. replays the R*_age development rows (128 `judgment_dev` parents x 8 cells, salt 0) and
   refuses a `frozen/rstar_age.json` they do not reproduce byte for byte, or one refitted with
   another R*, family digest or binary;
2. opens F's frozen corpus only through `f_export.open_split` (`python/oal/program/c_corpus.py`):
   the `exports/train` and `exports/dev` directories of `runs/program/f/eval`, production
   profile, full tier, 3,584 and 768 decisions of all four ordinary strata. No private
   demonstration is generated and nothing is split automatically. Each row is joined by
   example id and native decision key, its menu verified (record, valid mask, forked
   candidates), its three views built with `oal_engine.project_record` and
   `oal_engine.record_tensors`, its targets the same four-fork means for all views, its
   fallback the age rule (judgment stratum) or the base rule (other strata) on the view's
   projected record, equal on the full view to the rule action F stored;
3. trains 3 views x seeds 2101-2103 x 3 members (27 members), 60 epochs, uniform decision
   bootstraps and an unweighted loss; preprocessing is the contract's fixed scales, nothing is
   estimated from data;
4. scores the 18 threshold triples per view on the development decisions (equal decision
   means over four forks and three seeds) and selects among the triples with zero violations:
   highest mean share, lowest fallback rate, then smallest `std_max`, `margin_min`,
   `trouble_max`. An empty eligible grid blocks C (`blocked.json`, no evaluation);
5. runs the learner pass of check 8 on the development pairs (`check8_learner.json`, schema
   `oal.program.c.check8_learner/1`): age, advertised-load and actual-load pairs compared
   through tensors, preprocessed features, every member's predictions, locked decisions and
   forced fallback, the full view registering every manipulation and a leaky input caught on
   every age pair. It does not replace F's check 8, which the freeze record must hold;
6. writes `learner_lock.json` (schema `oal.program.c.learner_lock/1`, `python/oal/program/
   c_lock.py`): model files and weights, preprocessing, thresholds and selection tables,
   training and development ids and decision keys, F's freeze, commitment and export manifests,
   rules and build, each hashed, and `lock_sha256` over the whole. It is written once; a rerun
   resumes from it and refuses a changed lock, model, source or build. Evaluation rows are
   generated only after it verifies and are keyed to its hash;
7. evaluates the six rules (R*_age in R*'s slot) and 9 learned policies on every parent x 8
   cells, plain R* reported outside the 15, and analyses the five contrasts with two-sided 99%
   paired-parent intervals (50,000 resamples, seed 20261214). Each contrast reads its own cells
   (`CONTRAST_CELLS`: contrasts 1-3 all eight, 4 the stale misleading cells, 5 those and the
   fresh accurate ones) and is computed on its own complete parents, with its n of the
   registered parents. A contrast is **void** when a policy it compares has a hard violation
   (R*_age as much as the rankers), its ablation fails the forbidden-change check (no_fresh for
   contrast 2, no_msgs for 3), the full record registers the actual load, a rejected or errored
   cell it reads exists, its rows are not exactly one per parent, cell and applicable training
   seed, or it was not computed on exactly the registered parents (`contrast_void`). A void
   contrast keeps its estimate, interval and n but gets no endpoint sentence, no containment
   flag (printed "-") and no exclusion, and lists its reasons. The gain is excluded only when
   contrast 1 is not void, the comparator is age-capable, the lock verified and the upper
   endpoint of weighted full minus R*_age is strictly below +5 points; containment in
   [-2, +2] is reported only for a contrast that is not void and whose whole interval fits.
   A rejected or errored evaluation cell does not stop C: it is listed
   (`evaluation_cell_problems`, "Evaluation cells not scored" in `report.md`), voids the
   contrasts that read it, and the analysis is written. The headroom table is descriptive and
   in-sample (best actions chosen with hindsight on the evaluated rows) and bounds no contrast.
   `counts` keeps policy outcomes (122,880 at the full tier) apart from physical runs.

`python -m oal.program.c_judgment contender DIR` prints C's entry for F's model lock
(`f_seal lock`) from an intact learner lock: checkpoints, preprocessing, thresholds, decoding,
scoring and the declared seeds. C's lock alone does not open F while another contender is
pending.

C exits 0 when done, 2 when it refuses (a wrong input, a missing freeze, R*, R*_age or sealed
F corpus, the eval tier on private demonstrations, a lock from other fitting inputs) and 3 when
a registered check blocks (an empty eligible grid, the learner pass of check 8, a rejected or
errored development pair cell, k_effective of 1); never `SystemExit` text. A learner lock
written from other fitting inputs, or by another build or source, is refused before any row is
generated or `frozen/rstar_age.json` is rewritten, naming the run directory to archive (move it
aside, for example to `<out>.archived`).

`run_c.sh dev [--parents N] [--f-corpus DIR]` refits R*_age on the 128 development parents and
rewrites `frozen/rstar_age.json`, then either rehearses the evaluation path above on a
development F corpus (`--f-corpus runs/program/f/dev`, study status *development*) or, without
one, keeps the development **pilot** path: a private demonstration set of `integration` parents
(`--demo-parents N`, at most 1,000), one judgment focal decision each with four salts,
partitioned by F's assignment so no parent F seals is generated, labelled *pilot* on every
row, table and report. Both development paths fit, check and lock exactly as above.

Both modes read R* from `frozen/rstar.json` without a default, pass it to `oal-judgment` as
`--rstar`, and refuse any R* but `edf_pull`. The evaluation run also refuses, before anything is
generated, a program freeze record that is not an evaluation freeze holding this
`oal-judgment`'s sha256. Code: `python/oal/program/c_judgment.py`, `c_corpus.py`, `c_lock.py`,
`crates/oal-cli/src/bin/oal-judgment.rs`, `crates/oal-scenario/src/judgment_gen.rs`,
`crates/oal-policy/src/age.rs`.

The cost projection (`analysis.json` `projection`, ruling G) keeps the fixed serial part (fit at
3,584 decisions x 60 epochs x 9 models, selection at 768 decisions, the learner check and the
analysis) apart from the parallel episode runs, never divides it by threads and never scales it
by evaluation parents; F's labelling is charged to F. In the report, `CStudy` shows development
rows as *development* (a pilot flagged), an evaluation pilot or a stale analysis as
*incomplete*, and *complete* only for a scored full-tier run. Its contrast table has a void
column and n of the registered parents; it prints contrast 1's endpoint sentence only for a
contrast 1 that is not void and was computed on the registered set (an analysis written before
the void reasons existed is not trusted with one).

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
  cycles over every parent are always reported, 95% descriptive, as exploratory, with a
  transient-state warning, and as service evidence only after a passed G5.
- **Eligibility mask (ruling F).** A complete development run (all twelve arms on the eight
  `mission_dev` parents) locks its per-contrast mask in `runs/program/e/dev/eligibility.json`
  (`oal.program.e.eligibility/1`: mask, reasons, build fingerprint, rows, trajectories and
  run-record hashes, convergence matrix). `run_e.sh dev` locks it after its analysis; a relock
  over other rows never turns a failed contrast eligible. The lock also compares the run's
  `oal-mission` with this tree's build (`--lock-mask --binary`), so a prebuilt `OAL_BIN` of
  another build never locks this tree's mask. Every development row records the commit: after
  any new commit `run_e.sh dev` refuses its old directory ("records a different run (revision):
  use a fresh directory"); move `runs/program/e/dev` aside and rerun (step 3 of "From a clean
  commit to the report", below). `run_e.sh eval` refuses to run any arm
  without a current lock of this commit's clean `oal-mission`, and the eval analysis reads only
  the lock. An all-false mask is valid: the run then gives finite-duration and cold-start
  descriptions only. A thermal explanation also needs observed throttling or thermal trips.
- **Tiers.** `--arms all|e1|E1-nominal-1.00,E1-nominal-1.25`: the drop order's tiers, the only
  selections a scored run accepts. A reduced selection needs ruling E's tier lock
  (`tier-lock.json`, written at E's launch under a contingency); without a lock only `all`
  runs (exit 2 otherwise). The three-contrast correction (98.33%) is kept in every tier.
- **Memory.** Arms keep a lean ledger by default: an E1 arm peaked at 118 MiB, measured alone in
  a two-parent development run of this build (`per_arm_peak_mib` of `batches.jsonl`);
  `oal-mission run --full-ledger` keeps every record, about 2.4 GiB. `oal-mission` runs the heaviest arm alone,
  measures its peak and admits at most `budget / peak` arms at once (`--max-rss-gb`, never more
  than the memory available at start less 5 GiB for the host).
- **Provenance.** Every row carries the run fingerprint; a resume refuses a row of another run.
- **Order and invocations.** Once an invocation's arms are done, `oal-mission` rewrites
  `rows.jsonl`, `trajectories.jsonl` and `timing.jsonl` in canonical (seed, arm) order (each
  line unchanged, through a temporary file and a rename), and `e_mission` aggregates rows in
  that order with exactly rounded sums: an interrupted and resumed run and an uninterrupted one
  give the same files, the same `rows_sha256` and the same analysis, apart from the measured
  cost. `invocations.jsonl` holds a `start` line when an invocation begins (id, pid, time,
  arms to run and already done) and an `end` line with the same id when it finishes; a start
  without an end is an invocation that was killed, and the report lists it.

## Experiment F (the frozen fork-v1/2 demonstration corpus)

`run_f.sh` builds, audits, freezes and verifies the simulator-labelled demonstration corpus
shared by the numerical ranker and the Qwen fine-tune, then runs the exact-resume dry run on its
rows. It is the CPU go/no-go gate for the GPU rental (`jobs/README.md`, "Go/no-go checklist").
Configuration: `f_corpus.toml` (schema 2), as amended by the binding ruling
[`docs/amendments-experiment-f.md`](../../docs/amendments-experiment-f.md) and rulings A to C
of [`docs/amendments-before-freeze.md`](../../docs/amendments-before-freeze.md). Code:
`python/oal/program/f_corpus.py` (generation and assembly), `f_audit.py` (leakage checks,
regeneration, the sealed builder, rental conditions), `f_check8.py` (check 8), `f_seal.py`
(sealing, model lock, unsealing), `f_export.py` (split exports and their reader), `f_score.py`
(baselines and answer scoring), `python/oal/ranker/demonstrations.py` (the teacher).

- `dev` uses the `integration` namespace and the development profile, so its freeze is always
  `development`. The freeze records the build (`binaries_sha256` of `oal`, `oal-mission` and
  `oal-judgment`) and the program freeze record it was bound to; a production corpus is frozen
  only under an evaluation program freeze that holds this build. `eval` uses the `demonstrations` namespace and the production profile, from a
  clean tree only: indices 4,096 to 99,999 of the stream, in index order. Earlier C development
  pilots generated judgment outcomes for indices 0 to 4,095, so that whole prefix is excluded
  from every split (entry 185); a configuration with any other start, or another stop than the
  registered index cap, is refused, and the audit refuses a ledger entry below the start, past
  the last index, renumbered or after a skipped eligible parent, and any parent (or row) not
  in the eligible source, joined by parent seed. The production corpus is generated once.
- `--tier full|half|quarter` (production; full is 3,584/768/768/512 train/dev/test/holdout) or
  `smoke|pilot|quarter|half|full` (development; smoke is the default). The tier is recorded in
  `run.json` and `freeze.json`, with the profile's first eligible index (`index_start`, 4,096
  in production; absent from records written before it was added) and its index cap
  (`index_cap`). Only `full` can pass the rental gates.
- `--dry-run` prints the plan; `--skip-dryrun` skips the Qwen dry run; `--sample F` sets the
  regeneration sample.
- **The exact-resume dry run** (`oal.qwen.dryrun` on `RUN/exports/qwen`) runs after the freeze.
  Its JSON result, alone, is `RUN/dryrun.json` (`f_corpus dryrun-record`, which refuses output
  that is not one JSON object and its verdict line; the verdict goes to stderr). It is then read
  back as the rental condition "weighted 20 versus fresh-process 10+10 exact resume on the
  frozen rows" (`f_audit.dryrun_condition`): pass only when it passed with every check true,
  resumed in a fresh process and ran on the frozen Qwen export (the freeze record's
  `exports.qwen.dataset_sha256`); `run_f.sh` exits 3 otherwise. The freeze record, written
  before the dry run, still lists the condition as unverified; `dryrun.json` settles it.
- **A failed rental check alone never blocks C** (ruling C: "A failed rental gate alone leaves
  a valid full corpus usable for C"). A failed dry run, or a defect of the Qwen bundle alone,
  ends F blocked (recorded as failed) and makes the rental no-go. `run_all.sh` then asks the
  corpus itself: `python -m oal.program.f_corpus c-admission RUN` (exit 0 admits C, 3 blocks
  it; `--development` for a rehearsal) admits C when the released record, bound to its sealed
  decision and, under an evaluation freeze, to the program's decision record, passes every corpus
  check C relies on (production, full tier, status frozen, the ten leakage checks, integrity,
  quotas, strata, a clean tree, the commitment and the build binding), every verification of
  the stored inputs against it passes except the Qwen files and bundle, and the verifying
  reader opens both exports C reads. It writes its result whole to `RUN/c_admission.json`
  (`oal.f.c_admission/1`: whether C is admitted, the failing properties by name, the rental's
  state, the hash and commitment of the freeze record it read and the program's recorded
  decision) and prints the same JSON. `run_all.sh` admits C only on exit 0 with that record, as
  printed, saying so, and records it with its SHA-256 as a `c-admission` line of the steps file
  (`admitted` or `not admitted`), so the record shows on what C was admitted. A missing audit,
  a bad corpus, an edited record or a defect in an export C reads blocks C. A development run
  skips all of this: development C draws its own demonstrations, so `run_all.sh dev` asks for
  no admission and writes no `c-admission` line. To rehearse the admission, run
  `python -m oal.program.f_corpus c-admission --development runs/f/dev` by hand.
- **Regeneration.** The audit regenerates a keyed 1% parent sample on a reference path that
  shares none of the generator's fast paths (`f_audit.reference_parent`): the binaries' text
  manifests (`oal episode`, `oal-judgment manifest`), an engine of its own with one slot per
  (candidate, salt) continuation restored with `restore` and re-keyed with `reseed_future`,
  Python stepping with `rule_choices`, and outcomes read from `outcomes()`. The sample is drawn
  from every parent the generation considered, whatever it decided for them, by the parent's
  keyed hash (`oal.f.regen/2`, the rule stated in the sealed record as `regeneration.rule`):
  the shortest prefix of the hash order holding 1% of the parents considered, 1% of the parents
  processed and one parent with a row. First the whole ledger's bookkeeping is replayed
  (`ledger_replay`): the parents considered, their assignment, the order in which the quotas
  closed (which parents and decisions met a full quota or a repeated state) and the accepted
  decisions against `rows.jsonl`. Then, for every sampled parent the generator processed or
  rejected, every selected decision is recomputed with its status and reason (accepted, all
  candidates violating, oversize, ...) and compared with the ledger's entry field by field
  (records, r, O, labels, weights, every continuation's outcomes and digest, the applied
  actions, the physics digest and the barrier's snapshot, record and tensor hashes), as are the
  parent entry and the stored rows: a decision rejected, missing or extra, or a parent with no
  row, is a mismatch. A wrong multi-slot continuation, batched restore, fork-outcome mapping or
  in-process episode changes the generator's rows and is reported
  (`test_the_regeneration_catches_a_wrong_generator_fast_path`), and so is a defect that only
  rejects (`test_the_regeneration_catches_a_defect_that_only_rejects`). Every detail of the
  regeneration, rejections included, is sealed; only its pass or fail is released.
- **Tensors.** The builder and `f_corpus verify` recompute, for every row, the SHA-256 of its
  stored tensor blocks in `tensors.npz` and the contract encoding of its stored record, and
  compare both with the row (`f_audit.tensor_check`, integrity `tensors_match_rows`).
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
- `python -m oal.program.f_score baselines DIR --unseal` gives the four baselines (majority
  type, always `run_local`, r, exact uniform expectation): strict, set, share regret and receipt
  regret, on all, decisive and rule-out rows. `score DIR ANSWERS --model NAME --unseal` scores a
  locked contender with parent-clustered bootstrap intervals (50,000 draws, seed 20261214)
  against the best baseline. Both show sealed values, so on every profile both need `--unseal`,
  the model lock and a logged unsealing (below), under the frozen configuration only (a
  `--config` whose file does not hash to the freeze record's `config.sha256` is refused). Answers
  are keyed by example ID and training seed; the seed set is the one the lock declares
  (`--seeds`, if given, must equal it); an answer twice for one (example, seed) is refused
  before unsealing; an answer for an unknown example or under an undeclared seed is refused
  after the logged unsealing, since whether an example is in the corpus is itself sealed; an
  absent or invalid (example, seed) answer is a miss and withholds the verdict.
- The hardware holdout family is `scenarios/families/prereg-f/f-hardware.toml` on the
  `experiments/fleet/holdout.toml` fleet (asset IDs 1000-1999, disjoint from training).
- The judgment stratum is Experiment C's construction: each parent is built from
  `scenarios/families/prereg-c-judgment.toml` in one of C's eight cells, drawn by a keyed pick
  with the section 4 weights (0.225 for each accurate fresh cell, 0.025 for each inaccurate
  fresh cell, 0.125 for each stale cell). The generator builds it in process with the native
  module's `oal_engine.JudgmentFamily`, the same `judgment_gen` code as `oal-judgment
  manifest`; the identity of the code that built the rows is therefore the module's SHA-256
  (`native.module_sha256` in `freeze.json`). The `oal-judgment` binary is read by the audit's
  selected-barrier probe, its reference regeneration and check 8, and by C. Its focal decision
  is C's: worker E's decision on job 1 at its release (`focal` in `f_corpus.toml`). R*_age
  drives that decision and gives r; the forks continue with R*. F refuses an `oal-judgment`
  that does not accept the frozen R* (`oal-judgment identity`) and a native module whose
  judgment manifest does not name the frozen R* or differs from `oal-judgment manifest` for the
  same development parent and cell (`f_corpus.check_judgment_module`).
- The split strata's parents are built in process too (`oal_engine.SplitFamilies`, the text
  `oal episode` prints, resolved through the generator's TOML text path without a subprocess;
  `crates/oal-batch/src/generate.rs`). A row's physics digest does not depend on the checkout's
  path: the engine hashes the absolute fleet path as the scenarios-relative one the family files
  write, and the ledger's `manifest_sha256` hashes the text with the fleet written that way, so
  two clones at different paths give byte-identical rows, ledger and tensors.
- **Resuming.** `f_corpus run` renames each output into place whole (rows.jsonl last) and then
  writes `generation.json` (`oal.f.generation/1`): the outputs' SHA-256 and what they were
  generated under (the program freeze fingerprint the directory is bound to, the configuration
  and rule files, the profile, tier and parent cap). A rerun with the same binding skips
  generation; `run_f.sh` then resumes the audit (a completed decision is kept, below), the
  verification and the dry run unless its result is recorded. A directory
  without a complete record (an interrupted generation) restarts from nothing and gives the same
  bytes. The generation stops at the parent that fills the last quota, as a serial run would, so
  rows, tensors, ledger and counts are the same for any `--workers`. Another binding, or a file that no longer matches its record, is refused for `eval`
  (exit 2: a production corpus is generated once) and starts over for `dev`, as the program
  freeze rebinds a development directory. A corpus with `model_lock.json` or
  `sealed/unsealed.jsonl` is never regenerated or re-audited (exit 2), and the sealed builder
  refuses rows not bound to its own configuration and program freeze.
- **One decision per evaluation freeze.** Under an evaluation freeze the audit's decision
  exists once one line of `runs/program/f-decisions.jsonl` (`oal.f.decision/1`, beside the
  program freeze record, outside the corpus directory) holds its commitment, the SHA-256 of
  `freeze.json` and its pass bits. The builder stages `freeze.json` as `.freeze.json.tmp`,
  makes every held-back file owner-only, appends that line under a lock and only then renames
  `freeze.json` into place; a kill between any two writes leaves no decision (the next audit
  completes one; a line cut by the kill is kept apart and decides nothing) or exactly one,
  which the next audit keeps. With the line present, `f_corpus run` and `f_corpus audit`
  refuse (exit 2) a directory that does not hold that decision, whatever happened to it
  (deleted, moved, generated anew, cut or edited): the recorded decision stands and F is
  incomplete or failed under this freeze. Never move the corpus away to get past this
  refusal. A development freeze keeps no line, so development runs stay repeatable.
- **Progress** is one `{"elapsed_s": ...}` line per minute of wall time (`--progress-s`), from
  a clock thread: nothing per batch, no quota, parent or acceptance count.
- **Exit codes** (every F command, the dry run `oal.qwen.dryrun` and `run_f.sh`): 0 done; 2
  refused before anything was done; 3 a registered check failed, a stop condition was reached
  or the exact-resume dry run failed; anything else is an infrastructure failure, which
  `run_all.sh` retries with identical inputs: a retried `run_f.sh` resumes a complete generation
  and restarts an interrupted one. A completed audit decision (freeze.json, pass or fail, with
  its commitment) is never recomputed or replaced: the audit verifies it against its
  commitment and returns its result, the verification runs again and a recorded dry run is
  read back (`f_corpus dryrun-record RUN` without an output), never rerun; an audit
  interrupted before its decision existed is completed. The refusal of a directory that does
  not hold the recorded decision is exit 2 ("that decision stands"); `run_all.sh` records it
  as refused, never as a verdict (the next run is refused alike), and C's admission, bound to
  the recorded decision, blocks C. `f_audit`,
  `f_check8` and `f_export` have no command line and refuse `python -m` with exit 2.

### The sealed builder, schema `oal.f.freeze/3` (rulings A to C of the decisions before the freeze)

`f_corpus audit` (`f_audit.audit_and_freeze`, then `f_audit.finalize`) is the sealed builder.

- **Check 8** (`python/oal/program/f_check8.py`, scheme `oal.f.check8/1`) runs on every accepted
  judgment row of every split. For each row it regenerates the manifest of the row's cell and of
  three twins on the same parent: the age twin (the other information age, same advertised
  content), the advert twin (the other advertised load, same age and actual load) and the
  actual-load twin (the other hidden load). Each is run to the focal decision on the native
  engine, which gives the record, the tensors and the age rule's choices. The source must be the
  stored row byte for byte. The projection is `oal_policy::ablation::project`, the one function
  Experiment C uses, exposed as `oal_engine.project_record`. The checks are:
  - the age pair registers in the full view, and its `no_fresh` and `no_msgs` projections are
    identical;
  - the advert pair's `no_msgs` projections are identical;
  - the actual-load pair's full focal records are identical;
  - the projection keeps the physical menu and cuts history at the decision instant;
  - the projected fallback choices are equal.

  Compared exactly: the projected record JSON (dates, advertised content, own state, job,
  attempts, forecasts, history and its length, menu order, estimates, assigned delay), the
  tensor blocks with padding rows, the valid mask, and the projected fallback choice. Rendered
  fields are not compared, because the Qwen renderer reads full records only.

  A deliberately leaky estimate (each candidate's true information age put back into `no_fresh`)
  must be caught on every age pair. `oal-judgment rows` (C's own writer) must reproduce the
  treatment tensors and the ablated choices.

  Check 8 passes only if all of these hold:
  - there is at least one row;
  - no discrepancy was found;
  - the accepted rows cover both ages and all four advertised/actual combinations;
  - the negative control was caught on every age pair;
  - C's path agrees;
  - there is a judgment row in train, dev and test.

  A missing, vacuous or partial check 8 fails, which blocks the freeze. Twins are never added to
  the corpus. Pair counts, hashes and discrepancies are archived under seal.
- **Released versus sealed.** `freeze.json` (schema `oal.f.freeze/3`,
  `experiments/program/f_freeze.schema.json`) releases:
  - pass or fail for every leakage check, integrity check and rental gate (with its fixed
    threshold);
  - `quotas_met` by cell;
  - non-outcome provenance (configuration, rules, teacher, sampler, native build, renderer,
    input and output hashes);
  - the exports' hashes;
  - the planned contenders of the model lock;
  - wall time;
  - the commitment `SHA-256("oal.f.commit/1" 0 nonce 0 canonical(sealed))`.

  Everything else is in `sealed/sealed.json` under a private 32-byte nonce (`sealed/nonce`):
  - row and parent counts by split, shortfalls, stop measurements, rejection counts;
  - label statistics, rental-gate values, the baseline table;
  - the leakage, regeneration and check 8 details;
  - the held-out parent lists.

  The same holds for the console, `run.json` (`run_sealed.json` is sealed), both assemblies
  (`report.json` counts the train and dev splits only), the report (`FStudy`: pass, fail and
  thresholds; an older schema counts as no freeze) and the rental manifest. The sealed document
  also holds a copy of the released record (`freeze.json` without its `sealed` reference):
  every reader of the record (the resume path, `verify`, `c-admission`, the export reader C fits
  through and the model lock) refuses a released field that differs from it, naming the
  fields, never their values. F's held-back files are owner-only (mode 0600, directories
  0700), made so before the decision is published, again when a relaunch keeps it and when the
  dry run's result is recorded or read back: raw rows, ledger, tensors, `parents.json`,
  `run_sealed.json`, assemblies, audit logs, every export (the Qwen bundle included), the dry
  run's work (`dryrun/`, created owner-only), `dryrun.json`, the sealed files, the model lock
  and answers. `python -m oal.program.f_seal holdback` prints the one list
  (`f_seal.RELEASE_LIST`) that says of every path under `runs/program` whether it is
  releasable or held back and why; with `--runs runs/program` it classifies every file of a
  run and exits 3 for one the list does not name (in `attic/` the superseded freeze, gate and
  plan records and the freeze bindings are releasable, and every other file of the development
  runs and rehearsals set aside before the freeze is held back), and lists the releasable files
  that hold this machine's paths and what of this machine would remain after the scrub; `python -m
  oal.program.f_seal release --runs runs/program --out NEW_DIR` writes the scrubbed copy to
  publish, with `RELEASE_SCRUB.json` mapping each altered file's original SHA-256 (the one
  the records state) to its published one (step 14 of "From a clean commit to the report"). `python -m oal.program.f_seal verify RUN` checks the commitment.
- **Exports** (`python/oal/program/f_export.py`, schema `oal.f.export/1`) are what Experiment C
  and the rental fit on. `RUN/exports/train/` and `RUN/exports/dev/` each hold:
  - `rows.jsonl`: the split's corpus rows in corpus order;
  - `tensors.npz`: `self_job`, `peers`, `history`, `candidates`, `valid`, where row i is line i;
  - `numeric.npz`: the `DemoDataset` companion;
  - `manifest.json`: split; corpus protocol, profile, tier, config and rows hashes; row count;
    rows by stratum; the tier's quota; parents; example IDs in order; file hashes (the npz
    files by `f_corpus.arrays_sha256`).

  `freeze.json` holds each manifest's SHA-256 under `exports.<split>`. `RUN/exports/qwen/` is
  the rental bundle: `train.jsonl`, `dev.jsonl`, an empty `rejections.jsonl` and `report.json`
  with row counts only. No test or holdout file exists in any export. `parents.json` releases
  the train and dev parents only.

  `f_export.open_split(RUN, "train"|"dev", production=True)` is the reader. It refuses any other
  split. It verifies that the freeze record is schema /3, production, tier full and frozen, with
  all ten checks passed, every integrity check passed, quotas met, every stratum available, a
  clean tree and a sealed commitment. It also checks the build binding (the program freeze held
  these binaries under an evaluation freeze, and the caller runs the same binaries and native
  module), the manifest and file hashes, the per-stratum quotas, the parents against
  `f_corpus.assign` and `parents.json`, and the seed registry's other namespaces.
  `production=False` accepts a development rehearsal and nothing else changes.
- **Model lock and unsealing** (`python/oal/program/f_seal.py`). `python -m oal.program.f_seal
  lock RUN CONTENDERS.json --c-run C_RUN` writes `RUN/model_lock.json` (`oal.f.model_lock/1`),
  once. It binds the freeze record's SHA-256 and the commitment. Every contender the freeze
  record plans (`model_lock.planned_contenders`, written from `[model_lock]` of `f_corpus.toml`
  at the freeze: `c_ranker`, `qwen3.5-0.8b`, `qwen3.5-2b`, `qwen3.5-4b`) is either locked or
  withdrawn. The lock and every unsealing also refuse a record whose planned contenders are
  not the frozen configuration's, so editing that field of `freeze.json` opens nothing, and
  `f_corpus verify` reports such an edit.

  `CONTENDERS.json` is one JSON object, contender name to entry:

  ```json
  {
    "qwen3.5-0.8b": {"status": "withdrawn", "irrevocable": true, "reason": "no GPU rental"},
    "qwen3.5-2b": {"status": "withdrawn", "irrevocable": true, "reason": "no GPU rental"},
    "qwen3.5-4b": {
      "status": "locked",
      "checkpoints": {"adapter": "<sha256>"},
      "preprocessing": {"renderer": "<revision>"},
      "thresholds": "<choices>",
      "decoding": "<rule>",
      "scoring": "<rule>",
      "seeds": [1101, 1102, 1103]
    }
  }
  ```

  - locked: non-empty `checkpoints`, `preprocessing`, `thresholds`, `decoding` and `scoring`,
    and `seeds`, a declared list of distinct prediction seeds;
  - withdrawn: `"irrevocable": true` and a non-empty `"reason"` (a withdrawal without either
    is refused, naming both keys).

  `c_ranker` is never written by hand. `--c-run C_RUN` recomputes its entry from C's own
  learner lock (`C_RUN/learner_lock.json`, as `python -m oal.program.c_judgment contender
  C_RUN` prints it): the entry is taken from it when the file omits `c_ranker`, and any
  difference is refused, as is a learner lock fitted on another freeze (its
  `source.freeze_sha256` and commitment must be this record's). The lock records that learner
  lock (`c_ranker_source`: its path, `lock_sha256` and file SHA-256), and every unsealing
  recomputes the entry from it again: a learner lock changed or missing after the model lock
  opens nothing. A withdrawn `c_ranker` needs no C run.

  C's lock alone opens nothing. Unsealing (`f_score` for both scoring and baseline display, and
  `c_judgment answers`) refuses an older schema, any configuration but the frozen one, an
  incomplete or foreign lock, a lock that differs from the first unsealing's, and an unlocked
  model. It verifies the commitment and appends to `sealed/unsealed.jsonl` (with the
  configuration's SHA-256) before showing anything.
- **C's answers** (`python -m oal.program.c_judgment answers C_RUN F_RUN --out FILE`). The
  only producer of the `c_ranker` answers `f_score score --model c_ranker` scores. Before it
  unseals anything it refuses (exit 2): a learner lock in `C_RUN` that is broken or is not the
  file the model lock's `c_ranker_source` names; a `c_ranker` entry that differs from the one
  recomputed from it; a learner lock fitted on another freeze; a checkpoint whose file or
  weights hash differs from the locked one; full-view models whose seeds are not the declared
  seed set; preprocessing (projection, encoding layout, feature code) or a native module other
  than the locked ones; and `rows.jsonl` or `tensors.npz` other than the freeze record's. It
  then unseals through `f_seal` (command `answers`, logged) and writes, once and owner-only,
  one line `{"example_id", "answer", "seed"}` per offline test and holdout example and
  declared seed. The answer is the full section-4 ranker's applied choice, fallback included,
  under the locked full-view threshold triple. Its inputs come from `c_corpus.from_export`,
  the function C fits and selects thresholds with: the projected record, the contract tensors
  and the fallback (R*age on the judgment stratum, R* elsewhere, on the projected record). The
  choice comes from `c_judgment.ranker_act_blocks`, C's own decision. Rows that are not C's
  inputs block (exit 3). The test checks two things. The answers equal the locked policy
  applied to F's stored tensors with F's stored rule as the fallback. On the development rows,
  the same path reproduces C's selection-table share for the locked triple, seed by seed.
- **Rental.** `jobs/lambda/freeze.py` reads `RUN/exports/qwen` and `RUN/freeze.json` (schema
  /3). It needs all ten checks, integrity, quotas and the commitment on top of the earlier
  conditions. It refuses any directory holding a test or holdout file, rehearsal or not, and so
  do the preflight item "dataset holds no sealed split" and `launch.sh`, before anything is
  armed.

Implementation departures W1-W12 (deviation entries 58-69) and their status:

| W | Entry | Now |
| --- | --- | --- |
| W1 | 58 | Restated: the families and R* come from the engine. R* is read from `frozen/rstar.json` with no default. The production corpus is refrozen on the final revision. |
| W2 | 59 | Fixed: the hardware holdout and the judgment stratum are built, and check 8 runs on paired native records under ruling B. A missing, vacuous or failing check 8 blocks the freeze. |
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
| `pilot [--tier full\|3101-3102\|3101] [--cap-min M]` | trainers 3101-3103, `rl_eval_pilot` | `runs/program/d/eval/pilot/` and `report/` (frozen commit only) |

The pilot runs the checkpoint restart check, R* on the 256 RL-evaluation parents, then one
three-method block per trainer seed. A restart check that is not equivalent blocks the pilot
(exit 3) before R* or any registered trainer seed touches the 256 parents. R* rows, the plan
and the restart check carry the build (commit, native module, `oal` binary, families) and are
reused only from the same build, recomputed otherwise. Each run checkpoints every 50 waves and
resumes on rerun after its fingerprint is checked; a pilot-mode run trains to 1,000,000
decisions and refuses any other budget. A resumed run continues exactly as an uninterrupted
one: the trainer's random draws come only from its seeded NumPy generator, which each
checkpoint saves, and its networks are initialized from a private Torch stream; the global
Torch generator is saved and restored but never drawn from. Each process seeds it afresh, so it
is the one checkpoint value in which a resumed run differs from an uninterrupted one, as any two
runs do. The pilot is uncapped by default (ruling G: no
trainer deadline); only a contingency passes a positive `--cap-min`, and no block starts past
it. A retry with the same cap (the launcher's, after a crash) keeps the first launch's deadline
from `plan.json` instead of counting the cap again. A run still training at such a cap is checkpointed,
marked incomplete and never evaluated on the 256 parents. `oal.program.d_rl` prints the
section 5 caption and the pilot evidence label only for a complete matrix whose restart check
is present and equivalent, whose tree was clean and whose runs are all pilot-mode runs at the
registered budget; otherwise the output is labelled a harness check and says why. It refuses
mixed provenance across the plan, the R* rows, the restart check and the runs.

## The execution profile (section 8)

`run_profile.sh [--dry-run]` runs the engineering profile of section 8 of the
pre-registration (`python -m oal.program.profile`). It builds the release binaries and the
native module the program's one way, then runs the same workloads at 1, 6, 12 and 24 workers,
three warmed repetitions each. It uses the first 64 parents of the `integration` namespace and
refuses any other namespace (exit 2). It writes `runs/program/profile/profile.json` (schema
`oal.program.profile/1`, evidence **measured**) and `profile.md`, both bound to the commit
and to the SHA-256 of every binary and of the native module.

| Workload | Runner | What runs |
| --- | --- | --- |
| `a_sweep` | `oal sweep` | A's evaluation matrix: 36 conditions, six policies, uncut twins |
| `b_incident` | `oal gaps episode`, then one `oal run` per episode | both workloads, relays and deadline modes, gaps 0, 30 and 240 min, four incident rules |
| `c_judgment` | `oal-judgment rows` | every cell, salts 0 to 4 |
| `d_batch` | native batch path (`MixtureEnv`) | one slot per parent, R*'s choices submitted from Python |
| `e_cold` | `oal-mission run` | the six cold-start arms, first 32 parents |
| `e_warm` | `oal-mission run` | one warmed arm, `E1-nominal-1.00`, first 4 parents |
| `f_corpus` | `python -m oal.program.f_corpus run --profile development` | the corpus builder on the first 8 parents |

What was sized down, and why. The whole profile should take about 15 minutes or less on 24
threads, and the single-worker repetitions take most of that time. A warmed E arm costs about a
hundred times a cold arm, so E's warmed work is one arm on 4 parents, not six arms on 64. B
runs each episode as its own process, because `oal gaps run` accepts only B's own namespaces;
process start-up dominates, so B uses three of the six gaps. E's six cold arms per parent and
F's four forked salts per candidate make them the next largest, so they run on 32 and 8
parents. A one-repetition trial on the development host, while other work kept about 24 cores
busy, puts the whole plan at about 19 minutes under that load (**development** estimate) and
about 13 minutes on a quiet host (**projected**). These are sizing figures, not profile results.

Each record lists, per run, episodes, submitted decisions and simulated seconds per wall second;
process CPU time per parent and peak resident memory from `wait4`; written bytes; median and
p95 episode wall time; and the time breakdown. Where a runner does not measure a number, the
record says so ("not instrumented" or "not reported"). The first parents run again with capture
off and with a full trace (`oal run --trace`; E: `--full-ledger`). Event digests must be
identical across worker counts, repetitions, capture settings and between the batch path and
`oal sweep`. If any differs, the record is still written and the exit status is 3. Other load is
sampled for half a second before every run. If it exceeds two cores, the record is labelled not
quiet and the exit status stays 0. The worker recommendation is advisory: the fastest stable
count no larger than the physical cores, with room left. It changes no frozen setting.
Every profiled workload runs deterministic rules, so the profile shows no replay invariance for
seeded stochastic policies (entry 180). The profile's directory, `runs/program/profile/`, is
releasable in `f_seal.RELEASE_LIST`. No profile record is committed, and none is cited as a
result.

## The whole program and the evidence report

```sh
experiments/program/run_all.sh dev                                   # development, every runner present, 20 threads
experiments/program/run_all.sh eval                                  # held-out: the registered plan, 20 threads, uncapped
experiments/program/run_all.sh eval --budget-minutes 240 --constraint "host reclaimed at 18:00"  # documented contingency only
experiments/program/run_all.sh eval --dry-run                        # print the plan, run nothing
experiments/program/run_all.sh eval --prepare                        # freeze, gates and plan, then stop for the checklist
python -m oal.program.report --runs runs/program --out runs/program/report.html   # from python/
python -m oal.program.checklist --runs runs/program                  # the freeze checklist, item by item
```

`run_all.sh` runs, in order:

1. `freeze.sh` writes `runs/program/freeze.json` (`freeze-dev.json` for dev) before any scored
   row; every runner checks that one record again before it writes (`program_freeze` in
   `common.sh`, which binds its run directory in `freeze-binding.json` and refuses a held-out
   directory bound to another build): git revision, `rustc -vV` and the pinned
   `rust-toolchain.toml` channel, `Cargo.lock` and `uv.lock` hashes, native module and binary hashes, the
   `oal.obs` schema digest (native must equal `layout.json`), the seed registry, the frozen
   policy and family files, the protocol hash, the analysis-code hash and the machine. The
   evaluation freeze refuses a dirty tree, another Rust release than the pinned one, and
   a resume against a different fingerprint (amendment 1). It also compares every frozen pin
   with this tree's build: `frozen/rstar.json` must name A's development rows written by this
   `oal`, `frozen/rstar_age.json` this `oal-judgment`, and E's mask this `oal-mission` on this
   commit; a stale pin is refused (exit 2) with its refreeze command. `OAL_ALLOW_DIRTY=1` overrides the clean-tree refusal; the record
   (and the run's binding) then says `frozen: false`, also when only a resume was dirty, and the
   report gives no confirmatory verdict from it. The record binds the registration
   (`docs/preregistration.md`) and its three decision records (`docs/amendments.md`,
   `docs/amendments-experiment-f.md`, `docs/amendments-before-freeze.md`) by SHA-256:
   `decision_records_sha256` holds each file's hash and `decision_record_sha256` one digest
   over them, both inside the fingerprint, so a record edited after the freeze stops every
   resume and binding. The evaluation freeze refuses to be written while any of the four is
   absent. `OAL_DECISION_RECORD` adds one more file to both. The report's deviation section
   cites every bound hash and the digest and compares each with the file at the report's
   commit; the checklist's `history` item fails unless the evaluation freeze of this commit
   binds all four and each still matches.
2. The entry gates (`python -m oal.program.gates`, G0-G6 of section 1.2: the conformance tests
   and Python tests that demonstrate each) write `gates.json` (`oal.program.gates/2`). Always
   for `eval`; `--gates` for `dev`. They run with this tree's private native module, whose
   SHA-256 must equal the freeze record's, and record it beside the freeze fingerprint and
   `complete: true`. A gate passes only when its tests ran: a skipped test fails it, except the
   documented `tests/test_env_mock.py`; skips are counted from pytest's `SKIPPED [n]` lines,
   which `-q` twice (the gate's and pyproject's `addopts`) leaves in place of the summary line.
   A complete gates record of a freeze is final, pass or fail: a resumed `run_all.sh` never
   reruns it, and an evaluation record is never overwritten (development: `--fresh`); only a
   gates step that crashed before writing its verdict runs again. A crash is a test command
   killed by a signal, cargo reporting rustc or a test binary killed from outside (SIGKILL, as
   the out-of-memory killer sends, SIGTERM, SIGINT, SIGHUP; cargo itself exits 101), or pytest
   failing itself (exit 3 or 4, or 2 without a collection error); a fault of the code under
   test (SIGSEGV, SIGABRT) or a collection error fails the gate. `--only` is development only. A held-out experiment whose gates did not pass on the
   frozen build is **not run**; each study has its own entry gates, and C also needs F
   complete at its full tier.
3. `python -m oal.program.plan make` writes `plan.json` (`plan-dev.json`) before the first
   scored row; an evaluation plan needs the evaluation freeze record, records its fingerprint
   and commit, and is never re-planned once held-out rows exist. `--prepare` stops here.
4. A, B, F, E, C, D, one after another (ruling G). Each launch goes through
   `python -m oal.program.launch`, which retries an infrastructure failure (a crash, a kill, a
   missing program) at most twice with identical inputs, never a refusal (exit 2), a blocked
   check (exit 3) or a policy result. The two retries are counted over every launch of the
   same frozen work (the gates or a study: the same step name, freeze fingerprint and planned
   tier), crashed attempts of a run killed whole included, so at most three attempts that are
   not operator interruptions are made; a crash inside the first attempt leaves two. Under an
   evaluation freeze the launcher takes the tier and the retries from the plan (the gates at
   `G0-G6`, a study at its tier in `plan.json`, E at its locked tier, two retries) and refuses
   others (exit 2). A launch after the third starts nothing:
   it appends a `not run` line (exit 2, `classification: refused`, the retries spent and the
   reason) and exits 2, and the work stays **incomplete** under that freeze (see "When the
   retries are spent" below). Only `done` and `blocked` (exit 3) are final: every line records
   the freeze fingerprint, and work whose last launch under this freeze ended done or blocked
   is never launched again for that freeze (`python -m oal.program.launch final`; development
   `--fresh` reruns it and starts the count again; `--fresh` is refused under an evaluation
   freeze). A refusal (exit 2) is not final: it did nothing, so it spends no attempt and is
   never retried inside its launch, but its line stays in the record and the next
   `run_all.sh` launches the study again once the operator has removed the cause. An
   operator's SIGINT, SIGTERM or SIGHUP ends the running command's whole process tree (it
   runs in a session of its own; the tree is killed after 60 s). An attempt ended by any of
   the operator's signals (a second stop after a first the command ignored included) is
   recorded with the first as `operator_signal` (all of them in `operator_signals`), ends the
   launch with its end line and spends no retry; a signal the command did not end by (it
   finished first) leaves the attempt's own outcome, with `operator_signal_received` beside
   it. When an attempt's command has ended, the launcher ends every other process of its
   session and every live process carrying its launch id (`OAL_LAUNCH_ID`) in its
   environment, one that left the session included (SIGTERM, then SIGKILL 60 s later; after a
   stop, SIGKILL 60 s after the signal), before it records the attempt, so nothing of it runs
   after its end line or beside a retry; only a process that both left the session and
   cleared its environment would escape, and no study code does either. It appends a
   `started` line before the first attempt (a study counts as started from its launch) and,
   at the end, to `steps[-dev].jsonl`
   (`oal.program.step/2`) its tier, threads, wall and CPU seconds, peak RSS (the process's and
   a sampled process-tree peak), peak threads, the host's sampled 1-minute load and CPU count
   (`host_load_1m_max_sampled`, `host_cpus`), attempts, restarts and failures. Both lines
   carry the launcher's pid, a launch id and the freeze fingerprint; the launcher writes a
   heartbeat, `launches/<launch id>.json`, before the start line, at each attempt's start and
   every ten seconds, saying whether an attempt is running. A run killed whole (power loss, an
   out-of-memory kill of its cgroup, an operator's kill) leaves a start with no end: the next
   `run_all.sh`, before launching anything, first ends the attempt if it still runs (a kill
   of `run_all.sh`'s process group does not reach the study's own session; the heartbeat
   names the session and its leader's start time, and the attempt's processes carry the
   launch id, so no other process is ever signalled: SIGTERM, then SIGKILL after 60 s;
   processes of that session that cannot be shown to be the attempt's are left alone and the
   reconciliation refuses, exit 2), then records it as a `crashed` line (`python -m
   oal.program.launch reconcile`; a launch started by hand ends such an attempt the same way
   before its own): a crashed attempt with the wall time from its start to its
   last heartbeat (unknown without one), its CPU time unknown (a sampled lower bound kept apart
   as `cpu_s_sampled_lower_bound`), and the attempts its heartbeat had recorded; it counts as a
   restart. Killed between attempts or before the first (the heartbeat says none was
   running), it adds no crashed attempt (`between_attempts`). The report lists every crashed
   launch with that cost. C's admission after F did not end done (`f_corpus c-admission`) is
   recorded, under evaluation only, as its own `c-admission` line with its JSON. A final line cut short by a crash
   is removed before the next append, after it is kept, with the time and its byte offset,
   in an append-only side record beside the file (`steps[-dev].jsonl.torn`; likewise
   `invocations.jsonl.torn` and `batches.jsonl.torn` of `oal-mission` and
   `sealed/unsealed.jsonl.torn` of F's unsealing log), once however often it is reconciled.
   The tier is
   the one the runner states it ran when it says so (F's `freeze.json`, which every audit
   rewrites, so a launch that resumed F's generation still states its tier; C's
   `manifest.json`; D's `plan.json`; `tier_source`), beside the plan's (`tier_planned`): development F runs its
   smoke tier, development C its pilot and development D the calibration. `thread_total` is the
   plan's sum of the study's configured pools; the sampled peak of the process tree is
   recorded beside it, separately, and flagged when above it (`threads_over_plan`; the sample
   also counts idle pool and interpreter threads). Only A, B
   and E take `--parents`, so only their step names carry it (`a@2-parents`). An absent runner
   is recorded as not run. Steps done or blocked under this freeze are skipped on a rerun (a
   step done under another freeze, an earlier commit's, counts for nothing here; `--fresh`
   reruns them); every runner resumes its own work. `timings[-dev].json` (`oal.program.timings/2`) sums them per
   study, with `crashed_launches` and `cpu_s_complete: false` when a crashed launch's CPU time
   is missing from the sum or a stopped launch's is a lower bound (an attempt the operator's
   stop ended records the larger of `wait4`'s CPU time and the sampled process tree's, with
   `cpu_s_complete: false`: processes the stop killed are reaped by no ancestor).
5. The report.

**One run at a time.** `run_all.sh` holds `runs/program/program.lock` (`flock`) from before
the build to its end, the gates and `--prepare` included, and every launcher, `reconcile` and
`record` call takes it too, so one writer appends to the steps file. A second `run_all.sh`
on the same runs directory is refused (exit 2, "another run_all.sh, launch or reconcile of
... is running (program.lock): one at a time; nothing was started") before it builds or
appends anything. The kernel releases the lock when its
holder dies, however it dies, so a crashed run never leaves a stale lock.

**Stopping and resuming.** To stop, press Ctrl-C in the terminal, or send SIGTERM or SIGHUP
to `run_all.sh` (or to its process group, or to the launcher). The running study's whole
process tree is ended (SIGKILL after 60 s if it does not exit), its launch is recorded as one
interrupted attempt that spends no retry, and `run_all.sh` starts nothing else and exits
128 + the signal ("stopped by SIGINT: nothing else started; rerun the same command to
continue"). A stop that comes while no launch runs (during the build, the freeze, the
reconciliation, the plan, C's admission check, the timings or the report) takes effect when
that step ends: SIGTERM or SIGHUP to `run_all.sh` alone waits for it (a build can take
minutes), Ctrl-C also reaches the step itself; `run_all.sh` then starts nothing else, exits
128 + the signal and records no line for the stop. To resume, run the same command again: it
continues in the registered order A, B, F, E, C, D from the first study not yet done or
blocked, and each runner resumes its own work. Never resume a study by running its runner
with `eval` by hand: it refuses (exit 2) outside `run_all.sh`. A held-out run of many hours should be detached from the terminal so that closing it
is not a stop: `setsid -f experiments/program/run_all.sh eval > run_all.log 2>&1`. While it
holds the program lock, `run_all.sh` keeps its pid in `runs/program/run_all.pid` (removed when
it exits); stop it with
`flock -n runs/program/program.lock true || kill -TERM "$(cat runs/program/run_all.pid)"`,
which signals nothing when no run holds the lock (a file a kill -9 left behind is stale). Never
stop it by name (`pkill`, `killall`, `pgrep ... | xargs kill`): that can reach other processes.
(A shell ignores SIGINT in a job it starts in the background from a script, and `nohup`
ignores SIGHUP; SIGTERM always reaches it.)

**When the retries are spent** (entry 153). A study whose three
attempts under this freeze all failed is not run again for it: its `not run` line says so,
`run_all.sh` goes on with the next study, and the report shows that study **incomplete**. A
new commit after a held-out study has started never restarts the program: the evaluation
freeze refuses another fingerprint while a held-out directory is bound to it, and a new
evaluation freeze is refused (exit 2) whenever the runs directory records a held-out study
started, or a decision of F, under an earlier evaluation freeze (every `steps.jsonl` and
`f-decisions.jsonl` anywhere under `runs/program`, `attic/` or any other place it was moved
to included, also under another name that starts with `steps` and holds `.jsonl`, or starts
with `f-decisions.jsonl`; development steps files, `steps-dev*`, and `.torn` side records are
not read). A launch that ran no command (stopped before its first attempt, or `not run`)
starts nothing, and neither does a launch whose attempts all ended refused (exit 2) while no
freeze binding, row or decision of F for that study exists anywhere under `runs/program`,
`attic/` included; every other launch makes its freeze final. The entry
gates are the exception before any held-out row exists: when their retries are spent (three
crashes, never a verdict), a new commit is allowed, and with it a new freeze, gates and plan.
The new evaluation freeze record discloses it: `earlier_evaluation_freezes` lists, outside the
fingerprint, every earlier evaluation freeze of the same runs directory (its steps lines and
the records set aside in `attic/`) with its revision, what its gates came to (`retries
spent`, `verdict`, `incomplete` or `not run`), the studies it started (none here, or only
launches that started nothing as above) and the kind of restart. A gates record with a
verdict, pass or fail, is final for its freeze either way.

**The run plan** (`oal.program.plan/3`, ruling G). One uncapped, sequential plan at full
allocation: no outer timeout, no window, no trainer deadline. Ruling G's "20-thread total
ceiling including native and math pools" is read literally: every study's configured pools
together (its worker processes or threads plus each process's math pool, idle or busy) stay
at or below `--workers` (default 20, more is refused), and the plan states each sum
(`thread_total`). C runs the most evaluation workers whose sum with its torch pool
(`min(workers, 8)`) fits: 12 beside 8 at 20. F's generation and audit use `--workers`, and its
two-process dry run (six) follows them. D's fixed layout needs all 20: three trainers, each
with two torch threads, two engine step workers and one prefetch thread for each of its two
manifest sources, and the orchestrator's two-thread torch pool (`oal.rl.pilot.thread_layout`).
E at most 8 workers, also bounded by memory: (MemAvailable - 5 GiB host reserve -
`--non-e-gib`) / the measured peak RSS per concurrent arm. A layout above `--workers` or the
ceiling is refused (exit 2) before anything runs, so `--workers` below 20 is refused while D is
planned, and below 6 while F is; a kept evaluation plan that breaks the ceiling (or an older
schema) is refused too, and the checklist fails it. The plan
records the frozen development costs it read (`measured`) and a projection for information;
a projection never changes a tier. Beside each cost it records the host's load while that
cost was measured (`measured.host_load`, from the last done development launch), and it
warns, without refusing, when that load exceeded the CPU count: a cost measured under
contention overstates an unloaded run (`warnings`). `OAL_TIER`, `OMP_NUM_THREADS`, `RAYON_NUM_THREADS` and the
BLAS thread variables are set to the planned values for every runner.

**A contingency** (`oal.program.contingency/1`, `contingency[-dev].json`) exists only for a
documented loss of resources independent of outcomes: `--budget-minutes` and `--constraint`
together (either alone is refused). It is written once, never recomputed on resume, and
touches only studies not yet started (a launch, or in `eval` any held-out directory, marks a
study started). It applies the drop order one step at a time (E, then
D, then C, then F, each down one tier, twice) until the sequential projection fits, then omits
in the order E, D, C, F; A and B are protected and run to the end of the window. A study with
no measured development cost is omitted, never guessed. Reduced F blocks C. Each study runs
under coreutils `timeout` until its window ends; D gets the remainder less 3 minutes as
`--cap-min` and does not start without a positive remainder. E's tier is fixed once at its
actual launch (ruling E, `python -m oal.program.plan e-launch`): original window end minus the
launch time against the frozen warm and cold arm costs, memory-admitted workers, the solo arm
and the analysis, with 20% headroom, downward from the planned tier, then omit; the
calculation and the selection are locked in `runs/program/e/<split>/tier-lock.json`, and
`run_e.sh eval` refuses any other `--arms`. Without a contingency lateness has no effect.
Tiers:

| Exp | Tiers, in drop order | Passed to the runner as |
| --- | --- | --- |
| E | 64 x 12 arms; 64 x six E1 arms; 64 x E1 nominal 1.00 and 1.25; omit | `run_e.sh --arms` (`OAL_E_ARMS`) |
| D | matched blocks of all three registered trainer seeds; of the first two; of the first; omit | `OAL_D_SEEDS` |
| C | 1,024; 512; 256 consecutive parents from the first `judgment_eval` parent, x 8 cells x 15 runs; omit | `OAL_C_PARENTS` |
| F | 3584/768/768/512; 1792/384/384/256; 896/192/192/128; below quarter, harness only (no production corpus) | `OAL_F_QUOTAS` |

**The freeze checklist** (`python -m oal.program.checklist`) walks every item of the checklist
in `docs/amendments-before-freeze.md`. Each check observes something now (work tree, pinned
toolchain, private paths, seed registry, named tests) or reads a named record (gates, freeze
record, plan, eligibility mask, the R*age pin); it reports pass, fail or missing, a pass of
another commit is missing, and a requirement no check observes passes only through an
attestation `runs/program/checklist/<item>.json` of this commit with every provenance field
("From a clean commit to the report", step 7; one lacking any is refused). It builds
this tree's binaries (`--no-build` skips that) and compares every frozen pin with them, freeze
or none; gates count only when bound to the evaluation freeze of this commit (its fingerprint
and native module), and the plan only when it holds all six studies at their full tier bound
to that freeze. It prints "all items before the freeze pass" and exits 0 only when every item
required before the freeze was evaluated and passes; otherwise NOT READY, exit 3. `--only`
prints PARTIAL and is never a go-ahead (exit 3).

**The report** (`python/oal/program/report.py`) is one self-contained HTML file: no script, no
network reference, system fonts, light and dark, phone width, tabular numerals (the stylesheet
of `oal.report.html`). Its header gives the commit, the freeze manifest hash, the machine and
thread cap, and the four evidence labels. Then one section per experiment, A to F, in protocol
order: status first, the question, the pre-registered decision rule and its result, tables
and figures, and what it cannot establish (from the protocol). Then the engineering
measurements (measured), the deviation log rendered from section 12 of the protocol, and
everything not run. The report reads the launcher's and F's records (entry 181): it calls a run
registered only when the freeze record's and the checkout's seed registry are the reviewed pin
(`seeds.record_pin_problem`); it shows C's admission on F's corpus from the `c-admission`
lines; it lists, under Not run, every launch that started nothing, with its status and reason,
and says when a study is incomplete because its retries are spent; it labels each launch line
of an earlier freeze by fingerprint and lists the earlier evaluation freezes the freeze record
names; and it takes its holdback list from `f_seal.RELEASE_LIST`. The loader refuses any run directory holding a row or run manifest whose
`backend` (or `evidence`) is `mock`, or with `is_mock: true`: the report is not built (exit 2).
So are the other refusals that protect correctness or sealed data (an unsafe fragment, a
citation of no deviation-log entry, F's disclosure boundary, C's learner lock, D's refused
analysis). Nothing else stops the build after the run: a figure whose text leaves its box is
drawn with a plain note under it and a line on stderr, and a table, figure, note or whole
section that cannot be drawn (an unexpected record, an empty or void cell, a missing
interval) says in its place that it could not be drawn and which error was raised (the
message itself goes to stderr only), while every other section is drawn; a section whose
result could not be drawn shows no verdict, and its state reads **not drawn** in its status
line, Registered outputs and Not run (not *incomplete* or *not run*). `--strict` (or
`OAL_REPORT_STRICT=1`, as the test suite and `check.sh` build it) fails on all of these
instead.

**The report after the run.** A report built from a finished evaluation freeze by another
commit than the frozen one has, right after its opening (the findings table, which links to
it, the terms, the labels and the contents) and before the first study, **Changed after the
run**: the frozen experiment commit, the reporting commit, the original report's SHA-256 (from
`runs/program/report.html` while the frozen commit wrote it, else from the tracked record
`docs/results/report-history.json`), the entries written after the run and every correction,
one line each, and the statement that no number, interval, count or verdict changed. It also
tells the three report hashes apart: the original, the rebuilt page before path removal and
the published page, which `RELEASE_SCRUB.json` maps when the scrub altered the file. The
entries from 187 onward are read from `docs/amendments-after-run.md` into a dated section
**After the run** after the deviation log (none when the file is missing), never under the
statement that every entry precedes every held-out result; "entry N" on the page resolves
against both, and a citation of an entry neither holds refuses the page. The placement screen,
whose analysis was not in the registered run directory, is named as run separately with its
own record (`docs/placement-screen.md`). `python -m oal.program.report_numbers compare OLD NEW`
lists every number, interval, figure coordinate and identifier one build has and the other
lacks, over the whole page and per section; `... text REPORT` prints a report as plain text.

Statuses follow the protocol's not-available table literally: no rows or an absent runner is
**not run**; held-out rows without the experiment's entry gates passed on the frozen commit are
**not run**; before an evaluation freeze, development seeds only are **development only**;
missing assigned rows, a stale analysis, or a run commit that differs from the freeze are
**incomplete**. An evaluation freeze that is not frozen, a run directory that records no commit
or was bound by an unfrozen invocation, and a summary or analysis that does not record the
sha256 of the rows it was computed from, the freeze fingerprint of its run and the freeze's
analysis code digest (`oal.program.freeze.analysis_binding`, written by `a_rules`, `b_gaps` and
`e_mission`), or records other ones, are **incomplete** (`unverified` or `stale`), never a
result. Under an evaluation freeze a study whose held-out run left no row is **not run** with
what became of that run, from the last line of its step under this freeze: refused (exit 2) with
the line's reason, blocked by a registered check (exit 3) with the check named (C's from
`blocked.json` or `check8_learner.json`), not started or skipped by `run_all.sh` with its reason
(C not admitted on F's corpus named), stopped, crashed or failed before any row, or not started
under this freeze. The status, the findings table, Registered outputs and Not run say so, C's
decision and outputs read **unavailable**, and the development run appears only as labelled
development diagnostics (entry 181); a later launch under the same freeze that wrote rows
decides instead. The header says whether the freeze is frozen, its mode, work-tree state,
fingerprint and resumes. Only **complete** shows a confirmatory verdict; every other state shows
*not available* for every decision (C's *unavailable* when its held-out run left no row).

### The study interface (`python/oal/program/__init__.py`)

Each experiment is asked, by run directory (`runs/program/<x>/<dev|eval>`), for:

| Method | Returns |
| --- | --- |
| `status(run_dir)` | `Status(state, counts, reason, qualifiers)`; state is `not_run`, `development`, `incomplete` or `complete` |
| `tables(run_dir)`, `figures(run_dir)` | `Fragment(kind, html, caption, evidence, study_status)`: self-contained HTML or SVG with a caption |
| `claims(run_dir)` | `Claim(decision, rule, outcome, evidence, study_status, detail)`, one per pre-registered decision |
| `limits()` | the protocol's "Cannot establish" text |
| `cost(run_dir)` (optional) | measured development cost for the plan and the engineering section |

A to F are adapted by shims in `report.py` (`AStudy`, `BStudy`, `CStudy`, `DStudy`,
`EStudy`, `FStudy`) that call their modules' own functions and constants (`a_rules`,
`b_gaps`, the `analysis.json` and `manifest.json` that `c_judgment` writes, `d_rl.load`/`completeness`,
`e_mission.provenance_problems`/`diagnostics_table`, `f_audit`'s freeze record) over the
files their runners write. A runner that wants a budgeted tier writes its measured development cost
to `runs/program/<x>/dev/cost.json` as `{"cpu_s_per_unit": ...}` in the plan's unit. F's
unit is a planned corpus decision (the sum of its tier's quotas): its rate is the build's wall
time times its workers (`run.json` `jobs`) plus the audit's wall time times the audit's workers
(`freeze.json` `cost_measured.audit_jobs`; a resumed generation keeps the generation's wall
time and workers while its audit ran in the later launch), over the planned decisions of a
development run that met all its quotas, with the dry run as fixed serial time; without such
a run it has none. The audit's time includes the reference-path regeneration of its 1% sample.

## From a clean commit to the report

The operator sequence for the held-out run, in order. Commands run from the repository root;
`py` stands for `(cd python && PYTHONPATH="$NATIVE" "$OAL_PYTHON" -m ...)` with the interpreter
of "The runners", where `NATIVE` is the directory of the private native module the freeze
record names (from step 8 on; before it, `py` runs without it):

```sh
NATIVE=$(dirname "$(dirname "$("$OAL_PYTHON" -c 'import json, sys
print(json.load(open(sys.argv[1]))["native_module"]["path"])' runs/program/freeze.json)")")
```

Without it, `c_judgment answers` refuses (exit 2) because the module loaded is not the one that
made F's corpus. Each step says what it must show before the next one starts; every command
exits 0 when it is done, 2 when it refused before doing anything and 3 when a registered check
failed or a gate blocks.

1. **A clean commit.** Commit every change; `git status --short` prints nothing. Steps 4 and 5
   add commits that change frozen files only; no other commit follows.
2. **Find the stale pins.** `py oal.program.checklist --runs ../runs/program --only a,age,e
   --no-tests` builds this tree's binaries and compares each frozen pin with them:
   `frozen/rstar.json` must name A's development rows written by this `oal`,
   `frozen/rstar_age.json` this `oal-judgment`, and E's mask this `oal-mission` on this commit.
   Each stale pin is printed with its refreeze command (steps 4 to 6). Then `py
   oal.program.checklist --runs ../runs/program --only repairs` runs the checklist's own
   repair tests now, before any freeze, so a failure costs a commit here rather than a restart
   at step 9. Both print PARTIAL and exit 3: a partial checklist is never a go-ahead. `--runs`
   is the directory `run_all.sh` writes (`$OAL_RUNS/program`; a relative `OAL_RUNS` resolves
   from where `run_all.sh` is started, here the repository root, but `py` runs in `python/`,
   so pass that directory as here, or absolute).
3. **Set aside the development directories of another build.** No command archives a
   development directory (`plan archive` keeps an interrupted held-out A or B as 64-parent
   blocks and nothing else), so move it, never an `eval` directory:
   `mv runs/program/e/dev runs/program/e/dev.$(date -u +%Y%m%dT%H%M%SZ)`. E's always (its rows
   record the commit, and after any new commit `run_e.sh dev` refuses the old directory with
   "records a different run (revision): use a fresh directory"); A's when its rows came from
   another `oal` (a resume refuses them); C's when its learner lock names another build or
   source or other fitting inputs (`run_c.sh dev` refuses it with exit 2 before anything runs
   and names the directory to move, for example a `--f-corpus` rehearsal over a pilot's lock).
   An evaluation freeze of another build (`runs/program/freeze.json` from an earlier
   `--prepare`) is refused too; when no held-out run directory is bound to it (the refusal says
   which), move `freeze.json`, `gates.json` and `plan.json` together aside, for example to
   `runs/program/attic/<UTC>/`; once a held-out directory is bound to it, that freeze is final.
   Nothing reads a moved directory or record again.
4. **Refreeze R\*.** `experiments/program/run_a.sh dev --workers 8 --refreeze`, all 30
   parents (a `--parents` run never freezes). In `git diff experiments/program/frozen/rstar.json`
   only the rows' hash may move: another `rstar`, grid or contender list is a changed result,
   not a refreeze, and stops the sequence. Commit the file.
5. **Refreeze R\*age.** `experiments/program/run_c.sh dev --workers 8` on the clean tree of
   step 4's commit rewrites `frozen/rstar_age.json`. Only `binary.sha256` may move (the
   selected `rstar_age` and `rows_sha256` stay); anything else stops the sequence. Commit the
   file. This is the frozen commit.
6. **Relock E's mask.** Move `runs/program/e/dev` aside again if one was written before this
   commit, then `experiments/program/run_e.sh dev --workers 8` on the clean tree: twelve arms
   on the eight development parents, whose analysis locks `runs/program/e/dev/eligibility.json`
   to this commit and this `oal-mission`. Move `runs/program/c/dev` aside too: step 5 wrote it
   on step 4's commit, and its learner lock binds that commit's development freeze, so C would
   refuse it (exit 2, "the lock's build is not this run's"). For the development costs the plan
   freezes for a contingency, `experiments/program/run_all.sh dev --workers 20` then runs every
   study at development scale (steps done under this freeze are skipped; 20 because D's
   configured pools total 20, so a smaller cap is refused while D is planned, although D is
   launched with `--workers 6`, its torch threads, and its step line records 6 for `threads`
   beside `thread_total` 20); every study must end `done`, and `git status --short` must still print
   nothing (C rewrites `frozen/rstar_age.json` with the same bytes). Each plan warns when a
   development cost was measured on a host loaded beyond its CPUs: rerun that study on a quiet
   host before step 8 if the contingency may be needed. The warnings for A and E describe their
   last launch, which after steps 4 and 6 is a resume, not the run whose cost the plan freezes.
7. **Attestations.** For each requirement no check observes, the operator who did the work, or
   verified it directly from inspectable records, writes `runs/program/checklist/<slot>.json`
   of this commit: a person, or an identified agent, whose record is then agent-recorded (an
   agent never impersonates a person, claims another's work or supplies consent). Each file
   holds `status` (`pass` or `fail`), `git_revision` (the exact revision, HEAD), `scope` (what
   was done or verified and what was not), `commands` (every command, each `{"command": ...,
   "exit_status": N}`), `artifacts` (every artifact, each `{"path": ..., "sha256": ...}`),
   `results` (what was observed), `limitations`, `operator` (the responsible operator) and
   `recorded_by` (`person`, or `agent` when an agent did it), with `agent_id` (the agent's
   identity: model and run, never a person's) when an agent recorded it. Two fields are
   optional. `work_revisions` lists where the work was done when that commit is earlier than
   HEAD, each `{"revision": ..., "reason": ...}` with why the result still holds at HEAD. For
   example, A's development rows (step 4) were written at step 1's commit and the R*age refit
   (step 5) at step 4's, and both still hold at HEAD because only `frozen/rstar.json` and
   `frozen/rstar_age.json` changed since. The checklist
   requires each to be an ancestor of HEAD (else fail) and prints the files changed since
   beside the reason. `custodian_records` lists, for gaps outside the operator's own evidence,
   each `{"custodian": ..., "record": ...}`. The checklist refuses an attestation that lacks a
   required field (missing: a nonempty evidence string alone satisfies a parser only). It
   fails a pass recorded over a command that failed, unless that command states the failure
   as expected (`"expected_exit": N`, equal to its exit status), and one whose artifact no
   longer has its hash. An artifact not present here is unverified (missing).
   `py oal.program.checklist --runs ../runs/program --attestations` prints every slot, the file
   it goes in and a template. Seven slots are written now; `build` and `gate` follow step 8,
   on the build it freezes. The nine slots before the freeze:
   - `history`: public files and history scrubbed; every applicable dagger item of every
     decision record mapped to its test and artifact, or its scope explicitly blocked.
   - `build` (after step 8): the hashes of the three release executables and of the loaded
     private compiled extension, as the freeze record of step 8 names them, reproduced at a
     second clean location with locked dependencies.
   - `gate` (after step 8): the full repository gate (`check.sh`), native release conformance,
     unchanged goldens, invariant replay and full versus lean parity on both prescribed
     fixtures, on the build step 8 froze.
   - `repairs`: every review repair, refusal, genuine failure, interrupted resume, reduced
     launch and the uncapped trainer invocation, with C's partition membership, fixed versus
     scalable C costs, lean staging parity and the refusal rehearsals.
   - `a`: A's 15,120 development rows (30 x 36 x 14), grid, parity, guards, ties and the
     pre-opening 1.34 x SD flags for both decisions.
   - `b`: B's 5,760 development rows (30 x 192) under the rule and all twelve fixtures.
   - `age`: the 128 x 8 age refit and replay with a changed remote choice, direct fork parity,
     both ablations and the byte-identical replay.
   - `cdf`: D's calibration at 20,000 submitted decisions per method (weights discarded) and
     its exact restart on integration data; the actual F-export-to-C path with both check 8
     passes, the lock refusals and the disclosure tests; no protected statistic on a release
     surface. The F-to-C path runs in a runs directory of its own, so it never touches the
     `c/dev` that step 6 needs:
     `OAL_RUNS=$PWD/runs/rehearsal-fc experiments/program/run_f.sh dev --workers 20`, then
     `OAL_RUNS=$PWD/runs/rehearsal-fc experiments/program/run_c.sh dev --workers 8 --f-corpus
     runs/rehearsal-fc/program/f/dev`.
   - `registry`: the reviewed registry (its SHA-256 the checklist observes), verified
     disjointness and documented prior usage kept apart from any unverifiable claim about every
     possible past execution, and the archived mappings, scenarios, hardware, schemas,
     policies, capture, analysis and generation rules.
   The same standard applies later to `after-ab`, `after-f` and `after-c` (written after step
   11: "The after-freeze checklist items"). Gaps outside the
   operator's own evidence need the responsible custodian's record; an unsupported slot stays
   missing. No rehearsal stand-ins, inherited passes, attestations over failed machine checks
   or blanket "all clear". The E mask, the freeze, the gates and the plan have direct checks
   and no slot; publication consent, purchase authorization and an irrevocable withdrawal are
   decisions outside these slots.
8. **Freeze, gates and plan.** `experiments/program/run_all.sh eval --prepare` builds this
   tree's binaries and native module, writes `runs/program/freeze.json` (refused, exit 2, on a
   dirty tree, another Rust release or a stale pin), runs the entry gates once on that build
   (`gates.json`, final pass or fail) and writes `plan.json` bound to the freeze. It starts no
   study. Then write the `build` and `gate` attestations (step 7) on this build: the
   executables and the native module whose hashes `runs/program/freeze.json` holds, and
   `check.sh` run on this commit.
9. **The checklist.** `py oal.program.checklist --runs ../runs/program` (the directory step 8
   printed) with every item must print "freeze checklist: all items before the freeze pass"
   and exit 0. NOT READY (exit 3) names each failing or missing item. A failed gate is final
   for this freeze: a fix is a new commit, and the sequence starts again at step 1. Gates
   whose retries were spent without a verdict (three crashes) allow a new commit too, which
   the new freeze record discloses ("When the retries are spent", above).
10. **Run.** `experiments/program/run_all.sh eval`, detached from the terminal for a run of
    hours (`setsid -f ... > run_all.log 2>&1`): the same freeze (another fingerprint is
    refused), the final gates record and the kept plan, then A, B, F, E, C and D in order,
    uncapped, and the report `runs/program/report.html`. Only one `run_all.sh` runs at a time;
    a second is refused (exit 2) and starts nothing. To stop, send SIGTERM to the pid in
    `runs/program/run_all.pid`: `flock -n runs/program/program.lock true || kill -TERM
    "$(cat runs/program/run_all.pid)"` (or Ctrl-C when it runs in the terminal; "Stopping and
    resuming", above): the running study is ended and recorded as interrupted, with no retry
    spent, and nothing else starts.
11. **Resume after an interruption.** Rerun `experiments/program/run_all.sh eval` with nothing
    added: steps done or blocked under this freeze are skipped, a refused or interrupted study
    is launched again, each runner resumes its own work against the same freeze, the gates are
    not rerun, the plan is kept (its thread count decides) and a started study keeps its tier.
    No `--fresh`, no new commit, no moved or edited `eval` directory, and no runner run by
    hand (`run_x.sh eval` refuses outside `run_all.sh`). A study whose retries are spent stays
    incomplete under this freeze and is reported so.
    Only a documented loss of resources independent of outcomes adds `--budget-minutes M
    --constraint TEXT`, recorded once.

    **After the program, F's joint lock stays pending by default.** Steps 12 and 13 (the
    model lock, C's answers, the unsealing and the scoring) are done only when every contender
    planned in F's freeze record (`model_lock.planned_contenders`: C's ranker and every planned
    Qwen size) is trained and locked or irrevocably withdrawn; otherwise both are skipped and
    the sequence goes from step 11 to step 14. While no GPU rental is authorized the Qwen sizes
    stay pending, so the default path skips them: no partial model lock, no placeholder
    checkpoint, no answers file, no unsealing, no baseline display and no offline scoring. C's
    learner lock and checkpoints are kept, and C's own verdict is released from its own
    evaluation. A withdrawal is never made to complete this sequence.

    **The after-freeze checklist items (after step 11, before step 14).** The checklist
    checks directly what the run directory shows: A at 1,024 x 216 and B at 640 x 192, each
    complete with its analysis as the report reads it; F's production record (full tier, the
    quotas 3,584/768/768/512 met, bound to its sealed commitment); C's learner lock (intact,
    every model with its hash, fitted on that F corpus). The rest is attested to step 7's
    standard, in `runs/program/checklist/after-ab.json`, `after-f.json` and `after-c.json`,
    of the frozen commit: `after-ab`, A's 15 adjusted comparisons, B's two-sided exact bands,
    the 627/640 minimum and contiguous prefixes, the 50,000 whole-parent bootstrap draws,
    adverse outcomes, missingness, traces, worker counts and timings (from
    `a/eval/analysis/` and `b/eval/report/`); `after-f`, F's keyed mixtures, salts and
    salt-zero identity, stochastic and applied-action evidence, labels, the 3,008-byte
    screen and the loss limits, as F's released record states them (pass or fail only,
    never a sealed value); `after-c`, the ten leakage passes, the 1% regeneration, the
    double assembly, the split and companion hashes and intact seals (`py oal.program.f_seal
    verify ../runs/program/f/eval`). Name as artifacts files that the run no longer changes
    (the analyses, F's `freeze.json`, C's `learner_lock.json`), never `runs/program/freeze.json`,
    which every runner's re-check rewrites (a `build` attestation that named it fails after
    the run). Then `py oal.program.checklist --runs ../runs/program` prints, in the default
    state (F's joint lock pending), every item before the freeze `[PASS   ]`, `after-ab`,
    `after-f` and `after-c` `[PASS   ]` (each `[MISSING]` until its attestation is written,
    with the direct checks passing), `after-g6` as `gates.json` records G6, and "freeze
    checklist: all items before the freeze pass", exit 0: the items after the freeze are
    reported and never decide the exit status. The model lock is not checked here; it waits
    for steps 12 and 13.
12. **Model lock (only when every planned contender is trained or irrevocably withdrawn;
    skipped otherwise).** After C's evaluation, write every contender planned in F's freeze record
    (`runs/program/f/eval/freeze.json` `model_lock.planned_contenders`, not the program's
    `runs/program/freeze.json`) other than `c_ranker`, locked or withdrawn,
    into one JSON file (the format is under "Model lock and unsealing" above), then
    `py oal.program.f_seal lock ../runs/program/f/eval CONTENDERS.json --c-run
    ../runs/program/c/eval` writes `model_lock.json`, once, with C's entry recomputed from C's
    learner lock (`py oal.program.c_judgment contender ../runs/program/c/eval` prints the same
    entry).
13. **Answers, unsealing and scoring (only after step 12; skipped otherwise).**
    `py oal.program.f_score baselines ../runs/program/f/eval --unseal`, then
    `py oal.program.f_score score ../runs/program/f/eval ANSWERS --model NAME --unseal` for
    each locked contender, with the frozen configuration only (another `--config` is refused,
    exit 2). C's answers file is written first by `py oal.program.c_judgment answers
    ../runs/program/c/eval ../runs/program/f/eval --out ../runs/program/f/eval/answers/c_ranker.jsonl`
    (itself an unsealing) and scored with `--model c_ranker`. Each unsealing is logged in
    `sealed/unsealed.jsonl` with the configuration's hash before anything is shown.
14. **The report.** `py oal.program.report --runs ../runs/program --out
    ../runs/program/report.html` rebuilds the report with everything since step 10 (on the
    default path, with steps 12 and 13 skipped: the joint lock pending and nothing unsealed).
    Before anything leaves the machine, `py oal.program.f_seal holdback --runs
    ../runs/program` classifies every file as releasable or held back (exit 3 names a file the
    list does not cover; every record the report, the profile and the placement screen write is
    listed, and a test checks the files of a full run against the list) and lists, as
    `releasable, holds a path`, every releasable file that holds this machine's paths: most of
    them do (the freeze, gates, plan, steps and timings records, every run manifest and
    binding, the trace headers). Only releasable files are published, and only as the
    scrubbed copy `py oal.program.f_seal release --runs ../runs/program --out NEW_DIR` writes:
    every releasable file, at the same path, with these paths replaced, most specific first,
    as given and resolved: the runs root by `<runs-root>`, the checkout by `<checkout>`, the
    interpreter's environment by `<python-env>`, the cargo target and the native module's
    directory by `<target>` and `<native-module>`, the temporary directory by `<tmp>` and the
    home directory by `<home>`. They are taken from this process and from the run's own
    records (the gate, freeze and binding records, and paths that name a frozen file or a file
    of this run), so a release from another shell finds them too, and replaced in plain,
    JSON-escaped, URL-quoted and HTML-escaped form. The copy holds `RELEASE_SCRUB.json`: each
    altered file with the SHA-256 of its original bytes and of its published bytes, and the
    placeholders used. Every hash the report and the records state is of the original bytes;
    that record maps them to the published files. Release refuses (exit 2, nothing written) a
    directory that is not new, a file the list does not name, a releasable path that links to
    a held-back file, and any file that after the scrub still holds the home directory, the
    login name as a path component, the host name, a `<home>/` remainder or a path written
    from the home directory (`~/`, `$HOME/`), in any of those forms or inside a compressed
    file, naming each file and path (holdback lists them as `remains after the scrub`): an
    attestation or record naming such a path is rewritten before release. The host name is
    matched as a whole word anywhere, in any case, not only in a path: a file that names it,
    in prose too, is refused, and the remedy is to reword that file. The login name is
    refused only as a path component (after `/` or `\`, or as `~login/`), since a login can
    also be an ordinary word; holdback prints a warning, not a refusal, for each releasable
    text file that holds it as a whole word outside a path (`warning, names the login`), so
    the releaser can reword it if the name should not be published.
