# Documents

[Orbital Autonomy Lab](../README.md) · [Engine contracts](../crates/README.md) · [Experiment program](../experiments/program/README.md)

This is an index of the pages under `docs/`, in reading order. Most of the design pages were written before the engine existed, and they have not been rewritten since. Each entry below is marked with what it is:

- **As built**: describes something that exists in this repository and is exercised by the gate.
- **Design intent**: describes what the project is meant to do. Parts may exist; do not read "will" or "should" as "does". The as-built contracts are in [crates/README.md](../crates/README.md).
- **Protocol**: the pre-registered experiment program and the rulings made on it.
- **Results**: the outcome of the registered run.
- **Background**: public sources, not a description of the software.
- **Exploratory**: a measurement made outside the registered protocol, on development parents only. It is not a registered analysis and makes no confirmatory claim.
- **Explainer**: a self-contained interactive HTML page. Open it from disk. Its numbers are illustrative unless the page says otherwise.

Where a page and the code disagree, the code and its tests are right.

## The results

| Page | Kind | What it is |
|---|---|---|
| [results.md](results.md) | Results | What the one registered run of OAL-CPU-01 found on 17 December 2026, what each result does not show, and how far to trust it. Simulated. |
| [results/report.html](results/report.html) | Results | The full report of that run: every registered table and figure, gates, costs and the deviation log. Open it from disk. |

## Start here

| Page | Kind | What it is |
|---|---|---|
| [public-record.md](public-record.md) | Background | The public plans and filings behind the scenarios, with a research cut-off of 14 December 2026, and which constraints they do and do not supply. |
| [incident-replay.html](incident-replay.html) | Explainer | Job 42 at minute 25: choose what E does about a missing receipt and see each hidden cause play out. |
| [lost-receipt.md](lost-receipt.md) | As built (the fixture), design intent (the benchmark) | The two-hour job 42 incident and its table of twelve prescribed outcomes. The fixture is `scenarios/job42.toml` and the conformance suite enforces every cell. The later sections plan the benchmark that became Experiment B. |
| [network-split.md](network-split.md) | As built (the fixture and the score), design intent (the comparisons) | The six-satellite split, the 24-job case with a known answer (`scenarios/split24.toml`), what a node may know, and the split delivery share. The comparison plan became Experiment A. |
| [return-window.html](return-window.html) | Explainer | The 24-job split's on-time counts as the return window changes. |

## The design

| Page | Kind | What it is |
|---|---|---|
| [environment.md](environment.md) | Design intent | One event loop from six spacecraft to a fleet: what defines a run, the shared event path, the decision boundary, slices. The kernel, the decision boundary, scripted and geometric contacts, power, heat and operations exist; [crates/README.md](../crates/README.md) states exactly what. Not built: refining one neighbourhood during a run, navigation, the external adapters and cross-checks it proposes, and anything at fleet scale. |
| [mission-study.md](mission-study.md) | Design intent | How to follow a battery change through all six subsystems in a paired run. Experiment E is the registered version of this study; it has [run](results.md) and gives no storage verdict, because periodic operation was not demonstrated in development. |
| [policy-comparison.md](policy-comparison.md) | Design intent | Which decision policies to compare and how to keep the comparison fair. The rules, the RL learners, the ranker, the language-model pipeline and the hosted-model client exist. The registered run scored the ranker and the RL pilots on held-out seeds ([results](results.md)); no language model has been fine-tuned and no hosted model has been called. Its prices and model names are planning figures from 14 December 2026. |
| [scale-and-validation.md](scale-and-validation.md) | Design intent, with measured component checks | How scale, fidelity and policy quality are to be measured separately, what the standalone probes measured on one desktop, the validation still owed against independent references, and the compute budget. No external validation has been done. |
| [presentation.md](presentation.md) | Design intent | Four views of one recorded mission and how capture stays passive. Mission control, incident reconstruction and a topology view exist in [`views/`](../views/README.md). The orbital globe and the results film do not. |
| [battery.html](battery.html) | Explainer | Which sampled satellites reach battery reserve in a constant-load eclipse, from the standalone [fleet sampler](../experiments/fleet/README.md). |
| [visibility.html](visibility.html) | Explainer | Timings of the standalone [visibility probe](../experiments/visibility/README.md), measured on one desktop. |

## The protocol

| Page | Kind | What it is |
|---|---|---|
| [preregistration.md](preregistration.md) | Protocol | **OAL-CPU-01**: six CPU-only experiments, A to F, with their seeds, gates, analyses, decision rules and stop rules, written before any scored run. Sections 1 to 11 are not edited. Section 12 is the deviation log. |
| [amendments.md](amendments.md) | Protocol | Rulings and amendments of 14 December 2026, made after a review of the first integrated build and before any registered evaluation: ten rulings, eight amendments, deviation entries 1 to 57, the run plan and drop order, and the conditions under which a verdict is not available. |
| [amendments-experiment-f.md](amendments-experiment-f.md) | Protocol | The same day's rulings on Experiment F: the amended teacher `fork-v1/2`, sampling, scoring, deviation entries 58 to 75 and the go/no-go gates for a GPU rental. |
| [amendments-before-freeze.md](amendments-before-freeze.md) | Protocol | Rulings A to J of 15 December 2026, deviation entries 76 to 186 and the checklist that must pass before the program is frozen. It withdraws the affirmative claim of Experiment C, restores every experiment to its full allocation and fixes one exploratory screen that could justify GPU time. Entries 105 to 143 record, on 16 December 2026 and before any registered evaluation, the program as built, including two decisions: ruling G's 20-thread ceiling read literally (entry 123) and the reading of Experiment B's primary hypothesis (entry 128). Entries 144 to 181, also of 16 December 2026 and before any registered evaluation, record later changes as built, among them the report's readings, B's empty-prefix convention disclosed before opening (entry 162), the section 8 profile (entries 178 to 180) the report's reading of the launcher's and F's records (entry 181) and the repairs from the program's rehearsal (entries 182 to 184). Entry 185, of 17 December 2026, records the earlier uses of registered seeds by two tests and by C's development pilots, and moves F's production corpus to demonstration indices 4,096 to 99,999; entry 186 records the wave D's trainer generates past the last it trains on. Ruling J's development screen was built and run later, outside the registered run; its stop rule fired ([placement-screen.md](placement-screen.md)). |
| [amendments-after-run.md](amendments-after-run.md) | Protocol | What was found after the registered run: entries 187 (a broken thread limit) and 188 (a design flaw in Experiment B), and how the report was corrected. No result changed. |

Section 12 of the protocol, the deviation log, points to the three amendment pages. They hold the entries.

## Exploratory

| Page | Kind | What it is |
|---|---|---|
| [headroom-map.md](headroom-map.md) | Exploratory | Whether any decision family has five points of development oracle headroom over its tuned rule, the bar the Experiment F rulings set before a GPU rental. None of the four measured did; mission scheduling could not be measured. Simulated, development parents only. Code: `python/oal/explore/`. |
| [placement-screen.md](placement-screen.md) | Exploratory | The one development screen of deeper placement search (depth-2 lookahead on salt blocks, a local cue model replayed closed-loop) with its stop rule, the reconciliation of R\*'s level between the headroom map and the development sweep, the exact savings and the measured cost. Run once: fails its stop rule (depth 2 +3.96 and +3.84 points against a bar of 5, local cue replay 0.00), no rental recommendation. Code: `python/oal/explore/placement.py`, `crates/oal-batch/src/placement.rs`. |

### How the code cites the protocol

| Citation in code or a README | Where it resolves |
|---|---|
| "section N", "§N" | [preregistration.md](preregistration.md) |
| "G0" to "G6" | The integration gates, [preregistration.md, section 1.2](preregistration.md#12-integration-gates) |
| "ruling N", "amendment N", "the decision record", "run plan", "drop order" | [amendments.md](amendments.md) |
| "deviation entry N", "entry N" | [amendments.md](amendments.md) for 1 to 57, [amendments-experiment-f.md](amendments-experiment-f.md) for 58 to 75, [amendments-before-freeze.md](amendments-before-freeze.md) for 76 to 186, [amendments-after-run.md](amendments-after-run.md) from 187 |
| "ruling A" to "ruling J", "the freeze checklist" | [amendments-before-freeze.md](amendments-before-freeze.md) |
| "the F rulings", "the Experiment F ruling", a ruling number next to `fork-v1/2`, W1 to W12 | [amendments-experiment-f.md](amendments-experiment-f.md) |
| "R\*", "R\*age" | The frozen strongest rule and its age-tuned counterpart. R\* is `experiments/program/frozen/rstar.json`, written by Experiment A; R\*age is `experiments/program/frozen/rstar_age.json`, written by Experiment C |

## As-built references outside this directory

| Page | What it fixes |
|---|---|
| [crates/README.md](../crates/README.md) | The contracts between the crates, the Python package and the views: time, event order, the decision boundary, the tensor layout, the ledger and digest, trace export, the invariants the suite enforces. |
| [crates/oal-orbit/README.md](../crates/oal-orbit/README.md) | The orbit, shadow, visibility and link model, and its limits. |
| [crates/oal-contract/fixtures/README.md](../crates/oal-contract/fixtures/README.md) | Machine-readable fixtures of the policy contract for consumers outside Rust. |
| [python/README.md](../python/README.md) | The Python environment boundary, the RL baselines, the ranker and the training entry points. |
| [experiments/program/README.md](../experiments/program/README.md) | Every runner of the program, its inputs, outputs and tests, and the report; the section 8 profile (`run_profile.sh`), the holdback list (`f_seal holdback`) and how to stop and resume `run_all.sh`. Under development. The registered run's results are in [results.md](results.md). |
| [jobs/README.md](../jobs/README.md) | The rented-GPU launch kit and the go/no-go checklist, currently no-go. |
| [views/README.md](../views/README.md) | The trace viewer and the `oal.trace/1` format. |
| [experiments/geometry/README.md](../experiments/geometry/README.md) | Measured cost of the geometric contact path. |
