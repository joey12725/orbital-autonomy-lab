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
experiments/program/run_e.sh dev|eval [--workers N] [--parents N]   # Experiment E, section 6
```

- `dev` runs the development namespace, `eval` the held-out namespace, once, from a clean
  committed tree. `--workers` defaults to 8. `--parents N` (development only) runs the first N
  development parents.
- Parents come from the seed registry `seeds.toml` and nowhere else: the runners list them with
  `python -m oal.program.seeds --list NAME`, and the Rust generators compile the same file in
  (`crates/oal-scenario/src/seed_registry.rs`).
- B and E hold placement at the frozen strongest rule R* in `frozen/rstar.json`, written by
  `run_a.sh dev`. Its `rstar` key is the full spec, the rule and every parameter as the
  engine ran it (`rstar_as_run` is the same rule as spelled in `a_policies.toml`). They refuse
  to start without it.
- Output goes to `runs/program/<letter>/<dev|eval>/` (`a`, `b` or `e`), git-ignored through
  the repository's `/runs/` rule. Every run resumes: rerunning the same command skips the work
  already written. A resume refuses any existing row whose run fingerprint differs from the
  one this build would write (another binary, revision, tree state, build profile, family
  version, policy spelling, rules revision or row schema), and each run manifest keeps one
  entry per invocation with its start and stop times (see `crates/README.md`, "Runner
  provenance").

Environment variables, the same for every runner:

- `OAL_PYTHON` sets the interpreter (with numpy). The default is `python/.venv/bin/python` of
  this checkout; the runner stops if it is missing.
- `OAL_BIN` sets a prebuilt `oal` binary; `oal-mission` is taken from the same directory. By
  default the runner builds both with `cargo build --release -p oal-cli` into
  `CARGO_TARGET_DIR` (default `target/`).
- `OAL_RUNS` moves the output root (default `runs/` of this checkout).
- `OAL_ALLOW_DIRTY=1` lets `eval` run on a dirty tree. The run is then recorded as not frozen.

Runner-specific extras: `run_a.sh` also has a `smoke` mode (the eval pipeline on 8 integration
seeds, written to `runs/program/a/smoke/`), an `explore-forecast` mode (below), `--dry-run`
(print the plan, run nothing) and `--refreeze` (replace a different frozen R*). A partial
`--parents` run of A never freezes.

| Runner | Namespaces | Output files |
| --- | --- | --- |
| `run_a.sh` | `split_dev`, `split_eval` (smoke: `integration`) | `rows.jsonl`, `rows.jsonl.run.json`, `parents.jsonl`, `rstar.json` (dev), `freeze.json`, `traces/`, `analysis/` |
| `run_b.sh` | `incident_dev`, `incident_eval` | `rows.jsonl`, `rows.jsonl.run.json`, `report/` (Table B1, Figures B1-B3), `COMMIT` |
| `run_e.sh` | `mission_dev`, `mission_eval` | `rows.jsonl`, `run.json`, trajectories and timing, `analysis.json`, `report.html` |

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

## Experiment E (battery storage and thermal limits on the 96-node parent)

`run_e.sh` runs `oal-mission run` over every parent's twelve arms with placement held at R*,
then `python -m oal.program.e_mission` (convergence matrix, confirmatory contrasts, cold-start
sensitivities, diagnostics). The generator is `crates/oal-scenario/src/mission_gen.rs`, the
driver `crates/oal-eval/src/mission.rs`. The study's frozen cohort is the jobs released to the
affected arc's compute nodes in [cut start, cut end): `Summary.cohort` less the island work
still pending at the cut start and less jobs released exactly at the cut end
(`crates/oal-conformance/tests/mission.rs` checks the relation). An E1 arm holds about 2.4 GiB
at peak, so size `--workers` to free memory.
