# Orbital Autonomy Lab

[![check](https://github.com/joey12725/orbital-autonomy-lab/actions/workflows/check.yml/badge.svg?branch=main)](https://github.com/joey12725/orbital-autonomy-lab/actions/workflows/check.yml)

> **Status: under active development. Snapshot of December 2026.**
>
> This is a working research repository made public, not a release.
>
> - **No stable interfaces.** Command lines, file formats, schemas and Python names change without notice.
> - **One registered run, simulated results.** The six experiments ran once, on 17 December 2026, and the [results](docs/results.md) are in. They describe synthetic scenarios in this simulator. Separate programs within the project reproduced the main estimates and decisions; there has been no outside review. [Known caveats](#what-is-not-done-and-known-limitations) are listed below.
> - **Documents may lag the code.** Where a document and the code disagree, the code and its tests are right. The [documentation index](docs/README.md) says which pages describe what is built and which describe intent.

**How long can a distributed orbital data center maintain useful service without human intervention, and how much onboard intelligence does that require?**

Orbital Autonomy Lab is a research project building one headless Rust simulator for distributed spacecraft operations. The aim is to follow a decision from a single satellite's inbox to its effect on an entire fleet. A six-spacecraft incident and a fleet survey are meant to share the same rules for motion, communications, power, heat, compute and operations. Today the engine runs a six-spacecraft incident and a 96-satellite shell under those rules. Nothing larger has been run as a mission.

[SpaceX's Starmind proposal](https://new.spacex.com/spacexai/starmind) motivates the orbital data center. [Terafab](docs/public-record.md#manufacturing-and-timing), a proposed chip fabrication project, motivates studying successive generations of hardware. The [public record](docs/public-record.md) explains which constraints come from public plans. Fleet layouts, mission rules, outages and example hardware are independent research choices.

## What the first registered run found

In simulated outages where satellites knew when contact would return and had room to send results back, a simple plan fixed in advance captured most of the benefit of sharing work. It delivered 15.32 percentage points more of the job value on time than keeping every job local. The best rule that decided during the outage gained 18.68 points over local work, just 3.36 more than the plan. The target was five points over each.

Learned methods added little here. A learned ranker gained 1.72 points over the rule it was compared with, and nine untuned reinforcement-learning runs all finished below the simple rule they were compared with.

- **Registered** means that the questions, seeds and pass marks were fixed in a [written protocol](docs/preregistration.md) before the run.
- **Split share** is the share of the offered job value that earns credit. The work must start and finish on the cut-off satellites during the outage, and ground must receive and validate the result by its deadline. Each job counts once. One **point** is one percentage point.
- **The frozen rule** (`edf_pull`) is the best live rule of Experiment A, fixed before the run. **The age-aware rule** is the same rule with a penalty for old messages.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/results-dark.svg">
  <img alt="Chart of eight simulated differences in split share, in points. The best live placement rule gains 18.68 points over local-only and 3.36 over the fixed plan, below the five-point margin. The learned ranker gains 1.72 over its comparator. Three reinforcement-learning methods average 2.61 to 3.81 points below the frozen rule. After 24 scripted cycles, a battery of 125% differs from 100% by 0.31, and 100% from 75% by 13.75." src="docs/images/results-light.svg">
</picture>

*Experiment D, as the protocol words it: Native-engine RL pilot. Three trainer seeds per method, one million submitted decisions per run, no native-engine hyperparameter search. Intervals describe evaluation-scenario variability conditional on these trained models. Results do not establish an algorithm ranking.*

| Experiment | Registered outcome |
|---|---|
| **A** · Placement during a split | Not supported. The best live rule gained 3.36 points over the fixed plan; five were required |
| **B** · Lost receipts | Hypothesis not observed. Asking for status, with a retry deadline, had to demonstrate 95% success over longer gaps than both waiting and plain asking. None of the three passed even with no gap, and a design flaw found after the run made that outcome very likely |
| **C** · Learned ranker | A five-point gain over the age-aware rule is excluded in this single-decision task. The estimated gain was 1.72 points, with a 99% interval from 1.41 to 2.04. Two simple rules scored nearly as high as the ranker |
| **D** · Reinforcement learning | All nine pilot runs finished below the frozen rule. No ranking of the methods |
| **E** · Battery storage | No verdict. The protocol compares batteries only if the fleet's state stays within set limits from one cycle to the next, and the development runs never passed that check |
| **F** · Training data | 5,632 simulated decisions were built, checked and frozen. No language model was trained: four checks for renting a GPU were not attempted, so the rental stays no-go |

All outcomes are simulated: 1,024 random scenarios each for A and C, 640 for each case of B, 256 for D and 64 for E. The run compared decision rules in simulated outages and communication gaps of up to four hours; it does not say how long a real system could go unattended. [docs/results.md](docs/results.md) explains each result and its limits, including the design flaw in B, earlier use of some registered seeds and a broken thread limit. [docs/results/report.html](docs/results/report.html) is the full report; open it from a clone.

## Start with a decision

Three spacecraft lose every route to ground. E sends urgent work to D, then hears nothing. F has spare capacity. Should E spend energy on a second copy, wait for confirmation, or ask D for status while there is still time to retry?

![The job 42 explainer: what satellite E knows, what ground knows, and the timeline that neither of them can see. E asked D for status and waited, so the retry on F finished after the contact closed.](docs/images/incident-replay.png)

*The job 42 explainer, a hand-calculated case. Open [`docs/incident-replay.html`](docs/incident-replay.html) from a clone to make the decision yourself; GitHub shows only its source.*

[Check the timing](docs/lost-receipt.md) · [Render a 60-second illustration](experiments/replay/README.md)

The operator, the satellite and the person reviewing the incident have different evidence. Ground issues work and operating limits over real contacts. Each satellite acts on local state and messages it has received. No dispatcher can see every queue. A result earns credit once, when ground receives and validates it by the deadline.

The same incident runs in the engine. The [quick start](#quick-start) replays it under two rules.

## What is in the repository today

"Gated" means the repository's one check, [`check.sh`](check.sh), exercises it and passes. The states are: **works and gated**; **registered run done** (it ran once on held-out seeds, and its result is in [docs/results.md](docs/results.md)); **built, not run** (the code and its CPU checks exist, the real run has never happened); **planned**.

| Component | Where | State |
|---|---|---|
| Event loop with integer-microsecond time, ledger and run digest, node-local knowledge, result custody, power, heat, operations commands | [`crates/oal-contract`, `crates/oal-core`](crates/README.md) | Works and gated |
| Contact geometry: circular orbits with J2 drift, eclipse, ground visibility, line of sight, up to a 96-satellite shell | [`crates/oal-orbit`](crates/oal-orbit/README.md), `scenarios/geo-*.toml` | Works and gated |
| Manifests, the two acceptance fixtures (the 24-job split and job 42), randomized scenario families | `crates/oal-scenario`, `scenarios/` | Works and gated |
| Rule policies: placement rules and the four incident rules | `crates/oal-policy` | Works and gated |
| Scores from the ledger, trace export, verification and replay, the `oal` command line | `crates/oal-eval`, `crates/oal-cli` | Works and gated |
| Batch environment and its Python binding `oal_engine` | `crates/oal-batch`, `crates/oal-py` | Works and gated |
| Trace viewer: mission control, incident reconstruction, topology | [`views/`](views/README.md) | Works and gated (data and controls; appearance is not checked) |
| Statistics, experiment analyses, the evidence report builder | `python/oal/stats`, `python/oal/program`, `python/oal/report` | Works and gated |
| Experiments A, B and E | [`experiments/program/`](experiments/program/README.md) | Registered run done |
| Experiment F, the demonstration corpus built by counterfactual forks | `experiments/program/run_f.sh`, `python/oal/program/f_*.py` | Registered run done: the production corpus is complete and frozen, and its outcome-dependent values are sealed. The rental is no-go ([ruling](docs/amendments-experiment-f.md#gono-go-for-the-rental)): four preparation checks were not attempted |
| Experiment D, reinforcement-learning pilots (Double DQN, IPPO, recurrent IPPO) | `experiments/program/run_d.sh`, `python/oal/rl` | Registered run done: the nine-run pilot |
| Experiment C, the stale-message judgment test | `experiments/program/run_c.sh`, `python/oal/program/c_judgment.py`, `c_corpus.py`, `c_lock.py`, the `oal-judgment` binary | Registered run done |
| Numerical candidate ranker | `python/oal/ranker` | Registered run done as part of C, which fits it on F's corpus |
| Kit for fine-tuning a small language model on rented GPU time | [`jobs/lambda/`](jobs/README.md), `python/oal/qwen` | Built, not run. CPU dry run and a rehearsal against a local imitation of the provider only |
| Client for hosted reference models | `python/oal/hosted` | Built, not run. No paid API has been called |
| Interactive explainers | `docs/*.html` | Illustrative pages; open them from disk |
| The original standalone experiments: [fleet sampler](experiments/fleet/README.md), [visibility probe](experiments/visibility/README.md), [geometry cost](experiments/geometry/README.md), [replay film](experiments/replay/README.md) | `experiments/` | The fleet sampler is gated. The others run by hand |

## Quick start

Everything here runs on a CPU. No GPU, model download, credential or network service is needed once dependencies are fetched. Development and the gate have only been run on Linux x86-64.

**Prerequisites**

- Rust 1.85 or newer, with Cargo (the workspace's `rust-version`).
- For the Python side and the full gate: Python 3.12 to 3.14 and [uv](https://docs.astral.sh/uv/). The native module `oal_engine` is built from `crates/oal-py` with maturin, which uv installs. [python/README.md](python/README.md) has the details.
- Optional: Node.js and Chromium. The viewer's tests need them. Without them those tests pass without exercising the viewer, and the gate prints a note saying so.

**Build the command line.** Cargo fetches the locked dependencies on first use.

```sh
cargo build --locked --release -p oal-cli
```

**Run one incident.** This is job 42 from the section above, with the hidden cause set to "input lost and status delayed". Run it under the rule that queries D and waits, then under the rule that queries and retries at the last feasible minute.

```sh
cargo run --locked --release -p oal-cli --bin oal -- run scenarios/job42.toml --policy query-first --set hidden=late
cargo run --locked --release -p oal-cli --bin oal -- run scenarios/job42.toml --policy query-deadline --set hidden=late
```

Each run prints one JSON object:

- `digests` are the digests of the manifest's blocks: what was simulated.
- `summary.digest` is the head of the ledger's hash chain: what happened. The same manifest, seed and policy give the same digest on every run.
- `summary.split_share` is the share of the cut's work that ground credited on time. It is 0.0 under `query-first`, because the result is ready after the return contact, and 1.0 under `query-deadline`. These are **simulated** outcomes of a synthetic fixture with prescribed answers, not a finding.
- `incident` holds delivery, recovery, operator demand, reconciliation and cost for the same episode.

`--set hidden=receipt` and `--set hidden=lost` select the other two hidden causes. E's evidence at minute 25 is identical in all three. [docs/lost-receipt.md](docs/lost-receipt.md) has the full table.

**Record a trace and check it.** `runs/` is ignored by git.

```sh
cargo run --locked --release -p oal-cli --bin oal -- run scenarios/job42.toml --policy query-deadline --set hidden=late --trace runs/job42-late
cargo run --locked --release -p oal-cli --bin oal -- trace verify runs/job42-late
cargo run --locked --release -p oal-cli --bin oal -- trace bundle runs/job42-late
```

`trace verify` recomputes the hash chain from the exported records and checks every other file against it. `trace bundle` writes `runs/job42-late/trace.js`, one file a browser can load from disk.

**Open the viewer.** Open [`views/index.html`](views/index.html) in a browser, straight from disk. It shows the bundled sample, a simulated run of the 24-job split. To see your own run, use *choose files*, pick `runs/job42-late/trace.js`, then select it under *Trace*. Switch between what ground knew, what one satellite knew, and the after-action view. [views/README.md](views/README.md) explains each screen.

![Mission control in the trace viewer, set to what ground knew at 1:02. Every satellite except the relay reads unknown, because no message from it has reached ground.](docs/images/trace-viewer.png)

*The bundled sample at 1:02, from ground's side. A simulated run of the 24-job fixture.*

**Run the gate.** One script checks formatting, lints and tests the Rust workspace, builds the command line and the native module, then lints and tests the Python packages.

```sh
(cd python && uv sync --all-extras)
./check.sh
```

`./check.sh --fast` skips the release-mode conformance run. The script prints `all checks passed` at the end, and a timing table either way.

## The experiment program in one screen

Protocol **OAL-CPU-01** ([docs/preregistration.md](docs/preregistration.md)) was written before the runners existed. It fixes six CPU-only experiments, their seeds, their analyses and their decision rules. Rulings made after a review of the first integrated build, before any registered evaluation, are in [docs/amendments.md](docs/amendments.md), [docs/amendments-experiment-f.md](docs/amendments-experiment-f.md) and [docs/amendments-before-freeze.md](docs/amendments-before-freeze.md), which also records the program as built.

| | Question | Status today | Development command | Label on its numbers |
|---|---|---|---|---|
| **A** | Do adaptive local rules recover useful service after a surprise slowdown during a split, beyond local-only and static placement? | Registered run done: not supported | `experiments/program/run_a.sh dev` | Simulated |
| **B** | Across communication gaps, which recovery rule keeps service, verification and authority without human action? | Registered run done: not observed | `experiments/program/run_b.sh dev` | Simulated |
| **C** | Can a five-point gain of a learned ranker over a tuned age-aware rule be excluded when a peer's advertisement may be stale and misleading? | Registered run done: five-point gain excluded | `experiments/program/run_c.sh dev` | Simulated |
| **D** | Can three conventional RL methods train against the native engine under equal interaction budgets? No ranking is claimed | Registered pilot done: no ranking | `experiments/program/run_d.sh dev` | Simulated, pilot |
| **E** | Does more battery storage improve service after an outage in a periodically operated 96-node fleet, and does tighter cooling take the gain away? | Registered run done: periodic operation not demonstrated in development, so no verdict | `experiments/program/run_e.sh dev --parents 1` | Simulated |
| **F** | Can one frozen, simulator-labelled demonstration corpus support a fair comparison of the ranker and a small language model within the rental budget? | Registered run done: corpus complete, rental no-go | `experiments/program/run_f.sh dev` | Simulated labels; no model result |

Every runner takes `dev` or `eval`. `dev` uses development seeds and can be rerun freely. `eval` uses the held-out seeds and runs once from a clean committed tree. It ran on 17 December 2026 from commit `f2dc4e1`, tagged `oal-cpu-01-freeze`. Cost figures in any run manifest are **measured** on the machine that ran it. Outputs go to `runs/program/`, which git ignores. The committed products of runs are the two frozen rule files, `experiments/program/frozen/rstar.json` from A and `experiments/program/frozen/rstar_age.json` from C, and the report and headline numbers of the registered run under [`docs/results/`](docs/results.md).

Three of the commands need a note:

- `run_a.sh dev` retunes the strongest rule and compares the result with the committed frozen file. If the selection or its development means differ, it stops with exit code 3; `run_a.sh dev --refreeze` replaces the file and finishes the analysis. `run_c.sh dev` always rewrites `rstar_age.json`; commit it if it changes. Both committed files belong to the build of the tag `oal-cpu-01-freeze`. Later commits change the programs, so a new evaluation freeze and its checklist refuse them until both are selected again and committed (steps 2 to 5 of the [operator sequence](experiments/program/README.md#from-a-clean-commit-to-the-report)).
- `run_d.sh dev` is a cost calibration. Its weights are discarded.
- `run_e.sh dev` without `--parents` runs every development parent. Each arm keeps only the ledger records its scores read: an E1 arm peaked at 118 MiB in a development run on this build (measured), against about 2.4 GiB with `oal-mission run --full-ledger`. The runner measures that peak first and admits only as many arms at once as the free memory, less 5 GiB for the host, allows.

`experiments/program/run_all.sh` runs the whole program and builds one offline HTML report. The report prints a confirmatory verdict only for an experiment that is complete on held-out seeds; otherwise it says *development only*, *incomplete* or *not run*. On this build, `run_all.sh dev --parents 2 --workers 20` ran all six experiments end to end in about three and a half minutes (209 s, measured once on a shared 24-thread desktop; `--parents` cuts only A, B and E, and E admits fewer arms at once when free memory is low) and built a report in which each of A to F is *development only* and C is also labelled pilot. A cap below 20 is refused while D is planned. The launcher's count leaves out some thread pools: the registered run configured about 31 threads for D, 36 for C and 60 for F, above the protocol's ceiling of 20 ([entry 187](docs/amendments-after-run.md)). [experiments/program/README.md](experiments/program/README.md) has every flag, input and output.

Three more commands are built and, like the rest, under development:

- `experiments/program/run_profile.sh [--dry-run]` runs the engineering profile of section 8 on the first 64 parents of the `integration` namespace at 1, 6, 12 and 24 workers and writes `runs/program/profile/profile.json`. Any other namespace is refused. A mismatch of event digests across worker counts, repetitions or capture settings ends it with exit 3.
- `python -m oal.program.f_seal holdback [--runs runs/program]` prints the one list of what may leave the machine and what is held back, and with `--runs` classifies every file of a run, exiting 3 for a file the list does not name, and lists the releasable files that hold this machine's paths. `python -m oal.program.f_seal release --runs runs/program --out NEW_DIR` writes the copy to publish: every releasable file with this machine's paths (runs root, checkout, interpreter environment, build target, temporary and home directories) replaced by fixed placeholders, and `RELEASE_SCRUB.json`, which gives each altered file's original and published SHA-256: the hashes the report and the records state are of the original bytes. It is refused, writing nothing, when a held-back file would be copied or when a file would still hold the home directory, the login name or the host name.
- **Stop and resume.** Ctrl-C, SIGTERM or SIGHUP stops `run_all.sh` (a detached run: SIGTERM to the pid in `runs/program/run_all.pid`, never by process name; see the program README): the running study's process tree is ended, its launch is recorded as interrupted without spending a retry, and nothing else starts. Rerunning the same command resumes from the first study not yet done or blocked.

## How results are kept honest

- **Determinism.** Time is an integer count of microseconds. Event order is derived from event content, never from insertion order. Random draws are keyed by what they are for, so a retry cannot resample the weather. Every committed change appends one record to a ledger, and the run digest is a BLAKE3 chain over those records. Capture level, worker count, batching, and snapshot then continue must leave the digest unchanged; the conformance suite checks each and pins the digests of the fixtures.
- **The information boundary.** A policy receives one local record and returns one choice. The record is built only from what that node was provisioned with, sensed, did, and actually received. The policy crate depends on the contract crate alone, so it cannot name the engine's world state. Tests change hidden truth elsewhere in the world and require the node's records to stay byte-identical until a message could have carried the news.
- **Accounting.** One credit per job, when ground receives a valid result by the deadline. Every finished result is accounted for at every step: at ground, held, in flight, or dropped with a logged reason.
- **Pre-registration.** Scenario families, seeds, contrasts, intervals and decision rules were fixed in the protocol before any scored run. Departures go in its deviation log with the reason, and are never edited into the sections above it.
- **Labels.** Every number is *measured* (time, memory and throughput of the machine that ran it), *simulated* (engine episodes under declared synthetic scenarios), *illustrative* (arithmetic fixtures and planning figures) or carries *pilot* status. The program's report builder (`run_all.sh`, `python/oal/program/report.py`) refuses rows from the mock environment used in software tests.
- **Development versus held-out seeds.** Seed namespaces are disjoint and listed in one registry, [`experiments/program/seeds.toml`](experiments/program/seeds.toml). Tuning and debugging use development seeds; entry 185 of [docs/amendments-before-freeze.md](docs/amendments-before-freeze.md) records the earlier exceptions. The held-out namespaces were reserved for one run each from a frozen commit, and that run has been made.

## Repository map

| Path | Contents |
|---|---|
| [`crates/`](crates/README.md) | The Rust workspace: contract, kernel, orbit geometry, scenarios, rule policies, scoring, conformance suite, command line, batch environment, Python binding |
| `scenarios/` | Versioned manifests: fixtures, geometric shells, mission parents, and `families/` of randomized scenarios |
| [`python/`](python/README.md) | The `oal` package: environment boundary, statistics, experiment analyses and report, RL learners, ranker, language-model pipeline, hosted-model client, and tests |
| [`experiments/program/`](experiments/program/README.md) | The pre-registered program: one runner per experiment, the seed registry, frozen choices |
| `experiments/fleet`, `visibility`, `geometry`, `replay` | The original standalone experiments, each with its own README |
| [`jobs/`](jobs/README.md) | The rented-GPU launch kit and its go/no-go checklist |
| [`views/`](views/README.md) | The offline trace viewer, its sample and its tests |
| [`docs/`](docs/README.md) | Design documents, the protocol and its amendments, and the interactive explainers |
| [`check.sh`](check.sh) | The gate |

## What is not done, and known limitations

- **One run, one simulator.** The registered run is complete, and its [results](docs/results.md) are simulated. No outside party has repeated or reviewed them. Before the freeze some registered seeds had been used, as entry 185 of [docs/amendments-before-freeze.md](docs/amendments-before-freeze.md) records: one test ran A's first held-out parent in a family outside A's matrix, another drew the parameters of B's held-out parents without running them, and early development pilots of C generated the first 4,096 parents of the demonstration stream, which F's production corpus therefore leaves out.
- **The held-out seeds are spent, and the frozen rule files belong to one build.** A new evaluation needs a new registration with new seeds. `rstar.json` and `rstar_age.json` select R\* = `edf_pull` and R\*age = `edf_pull_age[b=0.5]`, and name the development rows and the `oal-judgment` program they were chosen with, which are those of the tag `oal-cpu-01-freeze`. Later changes to the engine or the programs make them stale, and the evaluation freeze then refuses them.
- **Experiment C can only exclude.** Under a ruling made before the freeze ([ruling D](docs/amendments-before-freeze.md)), its held-out run reads only "five-point gain excluded" or "five-point gain not excluded". It cannot support a claim that the ranker shows judgment or uses message age. Its comparator, R\*age, is the best rule of Experiment A with an added penalty for old messages. In C, three simple rules scored above that comparator, and two of them scored 0.9026 against the ranker's 0.9028.
- **B's design made support for its hypothesis highly unlikely.** The registered mix of lost and late messages and forecast errors left the policies compared almost no chance of the 95% target ([entry 188](docs/amendments-after-run.md)). A fair test needs a new design.
- **Experiment E has no verdict.** The protocol counts the storage contrasts only in periodic operation. That was not demonstrated in development, so the comparisons were ineligible before the run, and only finite-duration values are shown. This shows neither instability nor that the fleet would never settle.
- **The RL result is a pilot.** Three seeds per method and the checked-in default hyperparameters, with no tuning.
- **No model has been trained or run on a GPU, no GPU has been rented and no paid model API has been called.** The model repository and revision in the rental configurations are unpinned placeholders. Two standalone tools have used a local GPU: the optional CUDA path of the visibility probe, which is a geometry benchmark, and the replay film's renderer, which draws an illustration. Neither is part of the engine or the experiment program.
- **Scale.** The largest world run through the engine is a 96-satellite shell with its ground stations. Geometry-only contact screening, the hardware sampler and the visibility probe have been measured on larger populations, each as a separate component check. No fleet-scale mission has been run, and nothing here supports a claim about a million spacecraft.
- **Physics is deliberately simple and synthetic.** Circular orbits with secular J2 drift, a mean Sun, a cylindrical shadow, one first-order heat store per node, scripted or geometric contacts. Hardware parameters, outages and workloads are declared assumptions. No orbit, link, thermal or power model has been validated against an independent reference or flight data. Results cannot establish real outage frequencies, flight reliability or onboard model feasibility.
- **A known engine gap.** A ground forecast cannot yet describe a return path through a relay; one conformance test is ignored for it and the affected scenario family works around it.
- **The viewer** has no orbital globe. Its rendering, contrast and small-screen layout are not checked automatically.
- **Some pages are older than the code.** The design documents under `docs/` were written before the engine and say "will" about things that now exist. The [documentation index](docs/README.md) marks each one.
- **Platform.** Only Linux x86-64 has been exercised. Hardware sampling uses the platform's floating-point functions; a conformance test pins the resolved hardware so a platform that differs fails loudly.

## Contributing and reporting problems

[CONTRIBUTING.md](CONTRIBUTING.md) says how to build, what a change must keep deterministic, and how to report a failing seed so someone else can reproduce it. The project changes daily, so please open an issue before starting anything large.

## Licence

No licence has been chosen yet. Until one is added, the code is published for reading and evaluation and all rights are reserved. A licence will be added.
