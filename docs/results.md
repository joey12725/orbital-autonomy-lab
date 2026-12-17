# Results of the registered run

[Orbital Autonomy Lab](../README.md) · [Protocol](preregistration.md) · [Found after the run](amendments-after-run.md) · [Full report (HTML)](results/report.html) · [Headline numbers (JSON)](results/headline.json)

**Status.** The six experiments of protocol OAL-CPU-01 were run once, in full, on 17 December 2026, from commit `f2dc4e1` (tag `oal-cpu-01-freeze`). Mission outcomes are **simulated**: synthetic scenarios in this repository's own simulator. Run times, resource use and software checks were **measured** on the computer that ran it. The results were checked by separate programs within the project. They have had no outside review and no outside replication.

## In short

> In these simulations, satellites gained much more from having a way to share work than from choosing a more sophisticated way to share it. A simple plan set in advance captured most of the benefit, and no learned method showed a large further advantage over the rules it was compared with.

- **A fixed assignment captured most of the gain from sharing work.** With enough capacity to send results back, the best adaptive rule gained 18.7 points over keeping every job local and 3.4 over the fixed assignment. The registered target was five points over each.
- **The learned ranker gained 1.72 points over its registered comparator.** The interval excludes a five-point gain in this task. Two other rules, with nothing learned in them, scored within 0.02 points of the ranker.
- **The recovery experiment had a design flaw, found after the run.** The method it set out to support had almost no chance of reaching the target, even with no added communication gap. Sending a second copy at once did reach it, for gaps up to 30 minutes under light load, at the cost of duplicate work.
- **The storage comparisons were ruled out before the run.** Development runs had failed the test for periodic operation, so the battery differences below are descriptive only.
- **The GPU rental stays no-go.** Four preparation checks were not attempted. No language model was tested.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/results-dark.svg">
  <img alt="Chart of eight simulated differences in split share, in points. Experiment A: best adaptive rule minus local-only, +18.68; minus the fixed assignment, +3.36, below the five-point target. Experiment C: learned ranker minus the age-aware rule, +1.72. Experiment D, averages over three training seeds: three learned methods minus the frozen rule, between −3.81 and −2.61. Experiment E, exploratory, after 24 scripted cycles: battery 125% minus 100%, +0.31; battery 100% minus 75%, +13.75." src="images/results-light.svg">
</picture>

## The six verdicts

**Split share** is the fraction of the offered job value earned by work that was finished on the cut-off satellites during the outage and received on the ground before its deadline. One **point** is one percentage point of it. A **parent** is one randomly generated world, reused across matched comparisons. Intervals, in brackets, describe variation across those worlds.

| | Question | Registered verdict | Main number |
|---|---|---|---|
| **A** | Does an adaptive placement rule beat both local-only and static placement by five points? | **Not supported** | Best rule minus static placement: +3.36 [+3.00, +3.74] points; minus local-only: +18.68 [+17.21, +20.20]. 99.67% intervals, 1,024 parents, nine equally weighted conditions with ample return capacity |
| **B** | Does deadline-aware querying keep 95% success over a longer gap than both waiting and ordinary querying, in the same setting? | **Not observed** | None of the three reaches the target even with no added gap. [The design made that nearly certain](#b-when-a-receipt-goes-missing). 640 parents per cell |
| **C** | Can a five-point gain of a learned ranker over an age-aware rule be excluded? | **Five-point gain excluded** | Ranker minus rule, in this single-decision task, averaged over three training seeds: +1.72 [+1.41, +2.04] points, 99%, 1,024 parents |
| **D** | Can three reinforcement-learning methods train against the native engine to one million decisions per run? | **Pilot reported, no ranking** | Nine of nine runs finished, 2.2 to 4.9 points below the frozen rule. 256 parents |
| **E** | Does more battery storage improve service in periodic operation? | **Not available** | Periodic operation was not demonstrated in development, so all three comparisons were ineligible before evaluation |
| **F** | Did the demonstration corpus and the rental preparations pass every required check? | **No-go** | Corpus and pipeline: 13 of 13 pass. Rental preparation: 1 of 5 passes, 4 not attempted |

## A. Placement during a split

Three satellites lose every route to ground for 2, 10 or 30 minutes while holding a batch of jobs. In some scenarios a processor slows down after work was placed on it, messages are late or lost, or power and cooling run short. Each rule decides where a job runs using only what its own satellite knows.

The headline averages nine conditions in which the return link has room for 125% of the offered results.

| Rule | Split share | Minus static placement, points |
|---|---|---|
| `edf_pull`: run here if a worker is free, otherwise send the job to the neighbour with the most free slots | 0.659 | +3.36 [+3.00, +3.74] |
| `greedy_pull`: when local workers are busy, send the job to the neighbour with a free slot that can pass the result on soonest | 0.656 | +3.03 [+2.56, +3.51] |
| static placement: a fixed assignment made before the cut | 0.626 | |
| `resource_aware`: earliest predicted delivery, with battery and heat penalties | 0.601 | −2.51 [−3.26, −1.76] |
| `earliest_delivery`: wherever the predicted receipt on the ground is earliest | 0.578 | −4.74 [−5.67, −3.84] |
| local-only: never move work | 0.473 | −15.32 [−16.85, −13.81] |

Intervals are adjusted for 15 comparisons. Two of the four adaptive rules did worse than the fixed assignment. No rule caused a registered hard violation; batteries did reach their reserve and processors did throttle for heat.

**What it does not show.** Every rule knew exactly when contact would return, so this says nothing about a surprise reconnection. Every rule was given the same decision delay and no extra power cost for thinking.

## B. When a receipt goes missing

A satellite hands a job to a neighbour, and no receipt comes back. The job, the receipt or the reply to a status query may have been lost or delayed. The rule must decide whether to wait, ask, or send a second copy.

**Hypothesis not observed, and the design is the reason.** After the run we found that the registered design left deadline-aware querying almost no chance of meeting the target. Even with no added communication gap, a late status reply together with a return forecast that is ten minutes late makes the retry too late. That limits expected success to about eight episodes in nine. The test needed 627 of 640.

| Recovery rule | Successes with no added gap, light load, fixed deadlines | When it fails |
|---|---:|---|
| Wait and trust the first transfer | 204 of 640 | the job itself was lost, about two in three |
| Ask for status, then copy | 438 of 640 | most of the time when the reply is late, about one in three |
| Ask, but copy at a computed deadline | 565 of 640 | mostly when the reply is late and the forecast is ten minutes late, about one in nine |
| Copy at once | 640 of 640 | never in this setting |

The raw rows show the cause. In 82 of the 640 scenarios the reply was late and the forecast ten minutes late. Deadline-aware querying failed in 75 of those, and in no other; a fast neighbour saved the remaining seven.

With fixed deadlines, only copying at once passed the test: at the tested gaps of 0, 10 and 30 minutes, under light load. It cost 22.5 duplicate worker-minutes per episode. Under heavy load it failed too, with no gap at all.

**What it does not show.** It does not show how well deadline-aware querying would work with a different forecast or a more careful retry time. The flaw was already present in the development runs, and we should have caught it before the freeze. [Entry 188](amendments-after-run.md) records it. A fair test needs a new registration and new scenarios.

## C. A learned ranker and stale messages

At one decision in a ten-minute outage, a learned model chose where to run a job worth 25% of the episode's total value. Every other decision followed the same fixed rule. The model was trained on Experiment F's training split and compared with `R*age`: the rule selected in A's development study, with an added penalty for old messages.

Before the run, the claim was restricted to excluding a five-point gain. The estimated gain is 1.72 points, with a 99% interval from 1.41 to 2.04. The upper end excludes five points for these trained models in this population.

| Policy | Weighted split share |
|---|---:|
| Learned ranker, full view | 0.9028 |
| `earliest_delivery` | 0.9026 |
| `resource_aware` | 0.9026 |
| `greedy_pull` | 0.8880 |
| `R*age`, the registered comparator | 0.8856 |
| `R*` without the age penalty | 0.8775 |
| local-only | 0.8720 |
| static placement | 0.8557 |

The points below are descriptive.

- **Two other rules scored nearly as high as the ranker.** The study tested the five-point margin against `R*age` alone, so this is not a test of equality.
- **The order of the rules changed with the task.** `earliest_delivery` had the lowest mean of A's adaptive rules and one of the highest in C. A tested repeated decisions; C changed a single one.
- **There was little room for improvement in this sample.** Choosing the best action after seeing the outcomes gained 3.85 points over `R*age` and 2.13 over the ranker. No satellite could have known those outcomes.
- **The size of the gain depends on the scoring.** When the same deliveries are rescored with every job worth the same, the advantage is 0.10 points [0.02, 0.18].

**What it does not show.** It cannot show that the ranker used message age well: the age treatment also changed later service, and removing age information removed other history too. No language model was tested.

## D. Reinforcement-learning pilots

Three training runs for each of three methods went on to the first complete training wave at or above one million decisions. The methods used their default settings without tuning. No run caused a registered hard violation.

| Method | Final split share, three seeds | Mean of the three seeds minus the frozen rule, points (descriptive 95% interval) |
|---|---|---|
| Double DQN | 0.634, 0.645, 0.643 | −2.61 [−3.34, −1.92] |
| IPPO | 0.633, 0.624, 0.627 | −3.81 [−4.48, −3.16] |
| Recurrent IPPO | 0.618, 0.642, 0.642 | −3.26 [−3.97, −2.57] |

The frozen rule scored 0.666 on the same 256 scenarios, and every trained policy scored below it. The intervals describe variation across scenarios for these trained models. Three training seeds do not support a ranking of the methods.

**What it does not show.** It does not show that any method had converged, or that more training would not help. Recurrent IPPO cleared its memory at every decision, so this is no test of long-term memory.

## E. Battery storage in a 96-satellite fleet

**Periodic operation was not demonstrated in development. All three periodic comparisons were ineligible before evaluation.**

The test asked whether charge, temperature, pending work and other conditions stayed within set tolerances at the same point of three successive cycles, after 24 cycles of 95 minutes. No warmed-up configuration passed on any of the 8 development or 64 evaluation scenarios. Charge and temperature failed every time.

So only descriptive differences remain, after exactly 24 scripted cycles. The outage hits four neighbouring satellites.

| After 24 scripted cycles | Difference in split share, points (descriptive 95% interval, 64 parents) |
|---|---|
| Battery 125% minus 100%, nominal cooling | +0.31 [−0.78, +1.41] |
| Battery 100% minus 75%, nominal cooling | +13.75 [+12.03, +15.52] |
| 125% minus 100% under tight cooling, less the same difference under nominal cooling | −0.31 [−2.08, +1.46] |

The 100% battery scored 13.75 points above the 75% battery. The estimated difference between 125% and 100% is small, and its interval includes both a loss and a gain. These differences may change with the starting charge, the timing of the outage or a longer warm-up.

**What it does not show.** It is not advice on battery sizing. Failing the test shows neither that the fleet is unstable nor that it would never settle.

## F. The demonstration corpus

Each row records one simulated decision with at least two valid choices. Every valid choice was replayed under four matched simulated futures. The frozen corpus holds 5,632 decisions. All 13 corpus and pipeline checks passed, and two assemblies from the same inputs were byte-identical.

Of the five rental preparations, the restart check on CPU passed. Four were not attempted on this computer: token length with the real tokenizer; pinned models with access and licences; a launch rehearsal with an independent watchdog; and a current price. The rental therefore stays no-go. A pass would only have allowed a rental to be considered.

**What stays sealed.** Label statistics, gate values, baselines and offline scores of F are not published, because showing them would spoil the test set for later models. They open only after every planned model is locked or withdrawn, and the unsealing is logged.

## Outside the protocol: is there room for a smarter planner?

A separate, exploratory study used 30 development scenarios. A planner that could see the simulator's hidden state gained 3.96 and 3.84 points over the frozen rule, using two sets of simulated futures. Both estimates are below the five-point bar, although both intervals include five. A small decision tree using only local information gained 0.00 in both. The study's stop rule gave no rental recommendation. See [placement-screen.md](placement-screen.md) and [headroom-map.md](headroom-map.md).

## How far to trust this

- **Registered in advance.** The [protocol](preregistration.md) was written before the runners were finished. 186 numbered decisions and disclosures were added before the run, and a [separate supplement](amendments-after-run.md) records what was found afterwards.
- **Run once.** All six experiments completed their planned size in about 24 minutes on a desktop computer with 24 logical processors, with no restart. Entry checks took extra time.
- **One resource rule was broken.** The protocol allows each experiment 20 configured threads. Counted that way, F came to about 60, C to 36 and D to 31, because the plan left out pools that libraries open themselves. From the code, at most about 20 computed at once. Tests show that A, B, E and F do not depend on the number of workers; no test covers C or D. We found this after the run ([entry 187](amendments-after-run.md)).
- **Recomputed.** Separate programs reproduced the main estimates, intervals and decisions of A to E from the recorded simulation rows, and checked F's public integrity records and its sealed commitment. They do not validate the simulator's physics, and they did not recompute every diagnostic and timing.
- **Some registered seeds had been touched before the freeze.** A test simulated one parent of A outside A's study matrix. Another drew the parameters of all 640 parents of B without running them. Early pilots of C used demonstration parents that F then left out. [Entry 185](amendments-before-freeze.md) records the known uses and what was changed.
- **One simulator.** Its orbits, links, power and heat have not been checked against flight measurements or another simulator. The results apply to these policies in these synthetic scenarios.

## What to test next

None of this is registered yet.

1. **Placement when the return time is uncertain.** Compare the fixed assignment with the adaptive rules under wrong or missing forecasts and tight return capacity, and register poor-case performance beside the average. That is where adapting could pay.
2. **Recovery with a target that can be met.** Keep the 95% target, but give the deadline-aware rule a retry time that allows for the earliest plausible return, and let it copy at once when that time has already passed. An exploratory check on 640 development scenarios suggests that a wider safety margin alone is not enough: it saves the cases lost here and loses others. Show first, on development scenarios, that the target is attainable.
3. **Storage over a fixed operating history.** Ask a finite question: several set warm-up lengths, several moments for the outage, and the starting energy stated.

Another comparison of learned policies should wait until a development study shows enough room for improvement with the information a satellite has.

## Reproduce it

The tag `oal-cpu-01-freeze` holds the code, configurations and seeds of the run, and the [operator sequence](../experiments/program/README.md#from-a-clean-commit-to-the-report) says how it was executed. Tests check that rows do not depend on the worker count for specified workloads. Timings and some build records depend on the computer.

The [full report](results/report.html) is one offline HTML file; GitHub shows only its source, so open it from a clone. It was built from the original run records by a later commit, and it opens with a list of everything that changed after the run, including the hash of the original report. [`RELEASE_SCRUB.json`](results/RELEASE_SCRUB.json) records the paths of the computer that were replaced before publication. Some registered outputs are separate files that are not in this repository, and F's protected material stays sealed.
