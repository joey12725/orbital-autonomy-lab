# Results of the registered run

[Orbital Autonomy Lab](../README.md) · [Protocol](preregistration.md) · [Rulings and deviations](amendments-before-freeze.md) · [Full report (HTML)](results/report.html) · [Headline numbers (JSON)](results/headline.json)

**Status.** The six experiments of protocol OAL-CPU-01 were run once, in full, on 17 December 2026, from commit `f2dc4e1` (tag `oal-cpu-01-freeze`). Every number on this page is **simulated**: outcomes of synthetic scenarios in this repository's own simulator. Nothing here was measured on a spacecraft, and nobody outside the project has reviewed it.

## In short

- **Letting cut-off satellites share work helped a lot, but a fixed plan made in advance helped almost as much.** The best live rule beat doing everything locally by 18.7 points of delivered value. It beat a fixed assignment by only 3.4, short of the five points the protocol asked for.
- **A trained ranker found less than five more points.** It beat the tuned rule it was compared with by 1.7 points, and two simple untrained rules scored the same as the ranker in that setting.
- **Asking for status before retrying did not keep service at 95%,** even with no added gap in communications. Only sending a second copy at once did, under light load and short gaps, and it paid for that with duplicate work.
- **The storage question could not be answered as registered.** The simulated fleet never settled into a repeating daily pattern, so the protocol withholds the verdict.
- **The GPU rental stays no-go.** No result here argues for one.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/results-dark.svg">
  <img alt="Chart of eight measured differences in points of split share. Experiment A: best placement rule minus local-only, +18.68; minus static placement, +3.36, below the five-point bar. Experiment C: learned ranker minus age-aware rule, +1.72. Experiment D: three learned methods minus the frozen rule, between −3.81 and −2.61. Experiment E: battery 125% minus 100%, +0.31; battery 100% minus 75%, +13.75." src="images/results-light.svg">
</picture>

## The six verdicts

**Split share** is the main outcome of A, C, D and E: the part of the offered job value that ground credits on time for results computed on the cut-off satellites. A **point** is 0.01 of it. A **parent** is one randomly generated scenario. Brackets are intervals over parents.

| | Question | Registered verdict | Main number |
|---|---|---|---|
| **A** | Do adaptive placement rules beat both local-only and static placement by five points? | **Not supported** | Best rule minus static placement: +3.36 [+3.00, +3.74] points, 99.67%, 1,024 parents; minus local-only: +18.68 [+17.21, +20.20] |
| **B** | Does deadline-aware querying keep 95% success over a longer communication gap than waiting or ordinary querying? | **Not observed** | None of the three reaches 95% even with no gap. 640 parents per cell |
| **C** | Can a five-point gain of a learned ranker over an age-aware rule be excluded? | **Five-point gain excluded** | Ranker minus rule: +1.72 [+1.41, +2.04] points, 99%, 1,024 parents |
| **D** | Can three reinforcement-learning methods be trained against the native engine within one million decisions each? | **Pilot reported, no ranking** | 9 of 9 runs finished. They end 2.2 to 4.9 points below the frozen rule, 256 parents |
| **E** | Does more battery storage improve service in periodic operation? | **Not available** | No arm reached periodic operation, so no verdict is allowed. Descriptive values below |
| **F** | Is the demonstration corpus fit to justify a GPU rental? | **No-go** | All 13 corpus and pipeline checks pass. Four of five rental checks were not attempted |

## A. Placement during a split

Three satellites lose every route to ground for 2, 10 or 30 minutes while holding a batch of jobs. In some scenarios a processor slows down after work was placed on it, messages are late or lost, or power and cooling run short. Each rule decides where a job runs using only what its own satellite knows.

| Rule | Split share | Minus static placement, points |
|---|---|---|
| `edf_pull`: earliest deadline first, pull work to free neighbours | 0.659 | +3.36 [+3.00, +3.74] |
| `greedy_pull`: hand work to the first free neighbour | 0.656 | +3.03 [+2.56, +3.51] |
| static placement: fixed before the cut | 0.626 | |
| `resource_aware`: earliest delivery with battery and heat penalties | 0.601 | −2.51 [−3.26, −1.76] |
| `earliest_delivery`: where the predicted receipt is earliest | 0.578 | −4.74 [−5.67, −3.84] |
| local-only: never move work | 0.473 | −15.32 [−16.85, −13.81] |

Intervals are 99.67%, adjusted for 15 comparisons. No rule broke a safety limit. Two of the four adaptive rules did worse than the fixed plan.

**What it does not show.** Every rule knew exactly when contact would return, so this says nothing about a surprise reconnection.

## B. When a receipt goes missing

@@B@@

## C. A learned ranker and stale messages

A small learned model ranks the possible places to run one job, when a neighbour's last status message may be old and misleading. It was trained on Experiment F's corpus and compared with `R*age`, the frozen rule with a tuned penalty on old messages.

Before the run, a ruling limited this study to one claim: whether a five-point gain can be excluded. It can. The table adds what the other rules scored, which is descriptive.

| Policy | Weighted split share |
|---|---|
| Learned ranker, full view | 0.903 |
| `earliest_delivery` and `resource_aware` | 0.903 |
| `greedy_pull` | 0.888 |
| `R*age`, the registered comparator | 0.886 |
| local-only | 0.872 |
| static placement | 0.856 |

- **Two untrained rules match the ranker.** The comparator was the best rule of Experiment A, and it is not the best rule in C's scenarios. So the ranker's 1.7 points are a gain over that comparator, not over every simple rule.
- **The order of the rules changes with the scenario.** `earliest_delivery` is the weakest adaptive rule in A and among the best policies in C. A rule chosen in one population should be checked again before it is used in another.
- **Little was left to win.** Choosing the best action with hindsight scores 3.85 points above the comparator on average.
- **The gain depends on job values.** With all jobs worth the same, the ranker's advantage falls to +0.10 points [+0.02, +0.18].

**What it does not show.** It does not show judgment, a use of message age, or anything about language models.

## D. Reinforcement-learning pilots

Double DQN, IPPO and recurrent IPPO each trained three times on one million decisions, with default settings and no tuning. All nine runs finished, and none broke a safety limit.

| Method | Final split share, three seeds | Minus the frozen rule, points (95%, descriptive) |
|---|---|---|
| Double DQN | 0.634, 0.645, 0.643 | −2.61 [−3.34, −1.92] |
| IPPO | 0.633, 0.624, 0.627 | −3.81 [−4.48, −3.16] |
| Recurrent IPPO | 0.618, 0.642, 0.642 | −3.26 [−3.97, −2.57] |

The frozen rule scores 0.666 on the same parents. The learners approached it and did not reach it. The protocol allows no ranking of the three methods from three seeds.

**What it does not show.** It does not show that any method has converged, or that more training would not help.

## E. Battery storage in a 96-satellite fleet

The protocol asks about a fleet in **periodic operation**: charge and temperature repeat from one orbit to the next. After 24 warm-up cycles, no arm did so on any of the 8 development or 64 evaluation parents. Charge and temperature failed the test every time. The protocol then withholds the three storage verdicts, and only descriptive values remain:

| After 24 warm-up cycles | Difference in split share, points (95%, descriptive, 64 parents) |
|---|---|
| Battery 125% minus 100% | +0.31 [−0.78, +1.41] |
| Battery 100% minus 75% | +13.75 [+12.03, +15.52] |
| Effect of tighter cooling on the first difference | −0.31 [−2.08, +1.46] |

Read with that warning, the loss is all on the small side: cutting the battery to 75% cost a lot, and enlarging it beyond 100% changed little. These values may change with a longer warm-up.

**What it does not show.** It is not advice on battery sizing. Failing the test does not mean the fleet is unstable.

## F. The demonstration corpus

Each row is one real decision in a simulated episode, with every possible choice replayed under the same four simulated futures. 5,632 decisions were accepted, and the corpus is frozen. It passes all 13 corpus and pipeline checks, and two independent builds of it are byte-identical.

The rental decision is **no-go** because four preparation checks were not attempted on this computer: token length, model licences and versions, a launch rehearsal with a watchdog, and a fresh price. A pass would only have allowed a rental to be considered.

**Values that stay sealed.** Label statistics, gate values, baseline scores and test results of F are not published, because showing them would spoil the test set for any later model. They open only after every planned model is locked.

## Outside the protocol: is there room for a smarter planner?

A separate, exploratory study on 30 development parents asked how much a planner could gain with access to the full simulator state, looking two decisions ahead. It gained about four points over the frozen rule (+3.96 and +3.84 in two repeats) against a bar of five. A version limited to local information gained nothing. The study had a stop rule, and it fired: no rental is recommended. See [placement-screen.md](placement-screen.md) and [headroom-map.md](headroom-map.md).

## How far to trust this

- **Fixed in advance.** The questions, seeds, analyses and decision rules were [registered](preregistration.md) before the code that runs them was finished. Every departure is numbered in the [deviation log](amendments-before-freeze.md), 186 in all.
- **Run once.** One freeze, one run of all six experiments in 24 minutes on a 24-thread desktop computer, no restart and no failed step.
- **Recomputed.** @@R@@
- **Some registered seeds had been touched.** Before the freeze, some tests and early pilots had used registered seeds. [Entry 185](amendments-before-freeze.md) lists each use and what was changed because of it.
- **One simulator.** Its orbits, links, power and heat have not been checked against flight data or another simulator. A result here describes these rules in these scenarios.

## Reproduce it

The run is deterministic: the same commit, seeds and build give the same rows. From a clean checkout of the tag, follow the [operator sequence](../experiments/program/README.md#from-a-clean-commit-to-the-report). The [full report](results/report.html) is one offline HTML file with every registered table and figure, the gates, the costs and the deviation log. GitHub shows only its source, so open it from a clone.

The report in this repository is the published copy: paths of the computer that ran it were replaced by placeholders, and [`results/RELEASE_SCRUB.json`](results/RELEASE_SCRUB.json) gives its original hash.
