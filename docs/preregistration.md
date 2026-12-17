# CPU experiment pre-registration

**Protocol OAL-CPU-01 · 14 December 2026 · written before any scored run**

This is the protocol for the experiments that can run on a desktop CPU before
any rented-GPU work. It was written from the documentation and the code, before
any held-out episode was run, and committed before the runners existed. One
development sweep had already been run and seen when it was written: 30
development seeds over the 13 scenario families the generator shipped with,
rules only. No held-out seed had been run. The analysis choices below are
fixed. Anything done differently is recorded in the
[deviation log](#12-deviation-log) at the end, with the reason, and is never
edited into the sections above it.


The objective tonight is to establish what the integrated simulator can demonstrate about decentralized scheduling, recovery and hardware constraints, and to prepare a reproducible comparison with learned policies.

The highest-priority scientific result is the paired rule-policy comparison. The most interesting learning result is the controlled advertisement-age experiment. The most consequential methodological risk is accidentally treating a deterministic fixture, a mock environment, or a cold-start energy calculation as a population experiment.

This is a prospective protocol. I inspected the documentation and implementation without running experiments or modifying the repository. All compute estimates below are planning assumptions. The numerical confidence-bound examples are calculations, not observed mission results.

---

## 1. Common experimental contract

### 1.1 What counts as evidence

Use four clearly distinguished descriptions throughout the report.

| Label | Permitted interpretation |
|---|---|
| **Measured on this machine** | Actual elapsed time, throughput, memory, host latency and instrumented host energy |
| **Simulated** | Outcomes of completed native-engine episodes under the declared synthetic scenario distribution |
| **Illustrative** | Arithmetic fixtures, authored incidents, hypothetical resource assumptions and planning calculations |
| **Pilot / harness check** | Limited training, integration or feasibility experiments that do not support comparative performance claims |

The report schema currently recognizes `measured`, `simulated` and `illustrative`. Record pilot status in an additional field such as `study_status="pilot"` and display it prominently.

A native RL pilot is simulated evidence with pilot status. A mock run is a harness check only. Exclude mock outcomes entirely from performance tables, figures and policy selection.

### 1.2 Integration gates

The current checkout contains a three-rule registry, a probe-only Python extension, and placeholder portions of power and thermal behavior. The requested work anticipates the incoming implementations. Check their actual contracts after the merge.

Do not infer availability from a README or successful module import.

| Gate | Required before proceeding |
|---|---|
| G0 — kernel | Golden split counts for all 31 window lengths, conservation, deterministic replay, isolation and capture equivalence |
| G1 — randomized split | Different seeds produce genuinely different resolved scenarios. Changing policy preserves exogenous disturbances. All six rule implementations are available. |
| G2 — incident | All twelve incident cells reproduce the prescribed results. Minute-25 evidence is identical. Generation rejection, healthy command acceptance and reconciliation pass. |
| G3 — native learners | Native `BatchEnv` imports, runs complete randomized episodes, returns real applied actions and terminal outcomes, and agrees with an equivalent Rust-only run. |
| G4 — demonstrations | Snapshot restoration, `observe`, `decision_outcomes` and effective hidden-future reseeding work. Canonical local JSON and tensor rows can be joined without ambiguity. |
| G5 — mission | Eclipse, threshold scheduling, thermal evolution, recovery hysteresis, competing radio loads and 96-node parent binding are operational. |
| G6 — rental preparation | Dataset validation, CPU exact resume, frozen manifest verification and the local launch rehearsal succeed. |

The engine must pass G0 before scored work. Other gates apply independently. A missing G5 does not block rule or learning experiments.

Specifically test that abstaining invokes the intended continuation policy. The existing Rust fallback contract includes defer and local execution. Python's assumption that abstention executes a named strong rule must be verified explicitly. Supply the deterministic rule callable directly when necessary.

References — [Engine invariants and Python boundary](../crates/README.md), [Python environment and extensions](../python/README.md), [minimum reproducible release](environment.md#minimum-reproducible-release).

### 1.3 Freeze and seed allocation

Before scoring, archive the following together.

- Git revision, dependency locks, build profile and native module hash.
- Resolved scenario, population, fidelity, policy and capture manifests.
- Parent ID mappings, resolved hardware, exogenous intervention hashes and seed lists.
- Policy implementations, model weights, preprocessing, fallback and evaluation settings.
- Analysis revision, bootstrap settings, planned contrasts and this protocol.
- Machine information, actual worker counts and start/stop times.

Use the following **disjoint parent seed namespaces**. Ranges are half-open.

| Purpose | Parent seeds |
|---|---|
| Integration and throughput | 1,000–1,999 |
| Split rule development | 10,000–10,029 |
| Split rule evaluation | 100,000–101,023 |
| Incident development | 200,000–200,029 |
| Incident evaluation | 210,000–210,639 |
| Judgment development | 300,000–300,127 |
| Judgment evaluation | 310,000–311,023 |
| RL evaluation pilot | 400,000–400,255 |
| Mission development | 500,000–500,007 |
| Mission evaluation | 510,000–510,063 |
| Shared demonstration dataset | `demo_seeds(0:100000)` as a deterministic candidate stream |
| RL interactions | Existing `derive_seeds(trainer_seed, wave, slot)` namespace |

Check the expanded seed sets for overlap. Do not rely solely on the high bit because both demonstration and RL training seeds use it.

A parent may intentionally recur across factors within one experiment. That is the basis of pairing. Keep its exogenous environment matched across policy runs and physical interventions.

A parent must never cross training, validation and evaluation boundaries. All its observations, continuations, variants and held-out hardware cases inherit its assignment.

Use separate semantically keyed random streams for geometry, initial hardware, workload, advertisements, communication loss, faults, policy randomness and continuation salts. Exogenous draws must be invariant to the number of earlier policy decisions.

### 1.4 Common scoring and inference

For short splits, implement the cohort and attempt-level scoring rule in [Network split — How to score it](network-split.md#how-to-score-it).

For parent \(i\), condition \(c\) and policy \(p\),

\[
S_{icp} =
\frac{\sum_{j\in J_{ic}}v_j
      \mathbf1\{\text{qualifying distinct ground receipt for }j\}}
     {\sum_{j\in J_{ic}}v_j}.
\]

An attempt must start and finish inside the designated isolated group during the cut. Ground must receive and validate its result by its deadline. Dropped, expired, impossible and rejected work remains in the denominator.

For a declared aggregate with condition weights \(w_c\),

\[
D_i(A,B)=100\sum_c w_c(S_{icA}-S_{icB}).
\]

The primary estimator is the arithmetic mean of \(D_i\), in percentage points.

**Inference procedure**

1. Average independent training seeds within each parent and condition for the primary learned-configuration estimate.
2. Construct the paired parent difference, preserving every repeated condition of that parent.
3. Resample entire parent rows with replacement, 50,000 replicates, PCG64 seed `20261214`.
4. Report percentile intervals. Use 95% marginal intervals for descriptive tables.
5. Use the prespecified simultaneous intervals below for confirmatory decisions.
6. Report each training seed's mean and paired difference separately, together with their standard deviation and range.

The number of parent scenarios is the statistical sample size. Jobs, satellites, repeated policies and forked continuations are correlated observations.

Keep the statistical conventions in [decision.py](../python/oal/stats/decision.py), [paired.py](../python/oal/stats/paired.py) and [training.py](../python/oal/stats/training.py).

**Decision thresholds**

- A useful improvement requires an estimated gain of at least **5 percentage points**, a lower paired confidence bound strictly above zero, and zero hard violations.
- A candidate is within **2 points** of the best when the lower bound of candidate minus best is at least −2 points.
- The five-point criterion concerns the point estimate. It does not establish that the true improvement exceeds five points.
- The two-point rule is a separate noninferiority decision. It does not replace the improvement test.

These follow [Network split — Which comparisons would be convincing?](network-split.md#which-comparisons-would-be-convincing) and [Policy comparison — Training and measurement](policy-comparison.md#training-and-measurement).

For tonight, the performance experiments use equal simulated decision latency and cost per choice across policies, with the same application-time revalidation. Freeze the numerical values in the manifests after the integration check. Use 10 ms and zero incremental inference power for the decision-quality track. Preserve ordinary communications, processing, battery and thermal costs.

This is a deliberate hypothetical decision-quality comparison. It cannot establish onboard eligibility. Report actual CPU inference timing separately and mark unavailable energy measurements as unavailable. Do not select a cheapest flight-eligible policy without measured resource evidence.

### 1.5 Failures and stopping

Fix these rules before running held-out parents.

- Invalid simulator behavior, broken pairing, leakage or an empty cohort invalidates the affected experiment. Repair and rerun the complete affected comparison.
- A policy that times out, generates invalid choices, wastes work or triggers protection stays in the results.
- A failed episode receives its actual service outcome. Do not silently discard it.
- Hardware or process failures may be retried twice with identical inputs. Preserve the failure record.
- Any incomplete parent matrix is excluded from confirmatory inference until completed. Report missingness and downgrade the experiment to pilot status if the matrix remains incomplete.
- No early stopping for favorable effects or significance.
- No adding seeds after inspecting held-out means.
- No changing the primary family weights, thresholds or chosen baseline after unblinding.
- Once opened, a test set becomes historical evaluation data. Revisions motivated by its results require a new test namespace.

---

## 2. Experiment A — Rule-policy performance during a split

### Question and hypothesis

Can decentralized adaptive scheduling recover useful service under a surprise slowdown, beyond both local execution and static placement?

**Primary hypothesis:** At least one adaptive rule achieves the five-point criterion against both controls on feasible, stressed scenarios.

A separate question is whether additional rule complexity is justified when a simpler rule lies within two points of the best.

### Design

Use the six-worker configuration with three isolated workers, actual input transfers, ordinary result forwarding and a finite relay. Keep the arithmetic fixture unchanged as a regression test.

Run these six policies.

1. `local_only`
2. `static_split`
3. `greedy_pull`
4. EDF pull
5. Earliest predicted delivery
6. Resource-aware earliest delivery

Map these descriptions to the final registry names once, before running the experiment.

Hold job ordering, packet routing, retry protocol, message cadence, fallback, decision authority and tie-breaking fixed wherever the policy contract permits. If EDF changes job ordering, record EDF as a composite scheduling intervention and exclude it from any claim specifically attributing a difference to worker choice.

### Scenario matrix

Construct three randomized families.

| Family | Treatment |
|---|---|
| A1 — Compute surprise | Uneven initial placement, unexpected worker derating, reliable peer links and fresh advertisements |
| A2 — Communication uncertainty | Asymmetric links, stale advertisements, lost application receipts, a temporarily broken peer link and rejoining capacity |
| A3 — Coupled resources | Heterogeneous service rates, finite reserves, thermal headroom, competing relay traffic and post-placement derating |

Cross each with cut lengths of **2, 10 and 30 minutes**.

For each family and length, run four return conditions.

| Return condition | Construction | Use |
|---|---|---|
| Ample | Capacity for 125% of offered result bytes | Primary |
| Scarce | Capacity for 50% of offered result bytes | Secondary bottleneck test |
| Impossible | Zero usable qualifying return capacity | Scoring control |
| Uncut | Restore ordinary reachable ground service throughout | Matched degradation control |

This produces **36 conditions per parent**, of which nine form the primary aggregate.

Use equal weight \(1/9\) for the nine ample-return stressed conditions. Do not pool the floor and ceiling controls into the headline result.

The following numerical choices are preregistered additions where the documents leave distributions open.

- Hold the median reference service time at 60 seconds.
- Set the batch size to `max(6, round(2.4 × cut_minutes))`, yielding 6, 24 and 72 jobs.
- Draw worker service multipliers independently from 0.85–1.15.
- Derate one independently chosen worker to 40–70% of nominal service immediately after placement.
- Select a concentrated holder in half of parents and distributed input placement in the other half.
- Rotate holder, derated worker, bridge and first returning node independently. Record role frequencies.
- Draw input-to-result byte ratios from 2, 5 and 10 with equal probability.
- In A2 and A3, draw advertisement ages from 2, 30, 90 and 180 seconds, and transfer-receipt loss probability from 0%, 5% and 15% with equal probability.
- In A2, interrupt one randomly chosen directed peer edge during the middle third of the cut in half of parents.
- In A3, use the generated hardware profiles with selected reserves and thermal headroom. Include connected-side traffic using 25% of gross return capacity. Specify the ample/scarce conditions using the resulting nominal net capacity.
- Use 30 seconds of return opportunity and a common additional 600-second observation horizon for recovery diagnostics.

Use independently held-out topology and workload variants for evaluation. Specifically reserve a D-side return with a broken E-side link and mixed-size batch releases as a combined test-only configuration. Allocate that configuration to every fourth evaluation parent using an independent keyed assignment.

Treat these as requested generator parameters. Verify that the merged generator actually applies them. A silent fallback to the fixed fixture invalidates this experiment.

### Development and tuning

Run **30 paired development parents per condition**, as specified in the network-split document.

Freeze the first five policy implementations without an unrestricted tuning search. Tune the resource-aware rule with a nine-point grid.

- Energy penalty multiplier in `{0, 1, 4}`.
- Thermal penalty multiplier in `{0, 1, 4}`.

Define a unit penalty as one reference-job service time multiplied by the normalized shortfall below the declared resource safety margin. The zero-zero setting reduces to the unpenalized delivery score. Fix normalization and margin definitions in the policy manifest before development.

Select the resource-aware configuration with the highest mean split share on the nine primary conditions, subject to zero violations. Break ties by lower total penalty, then lexicographic parameter order.

Select the strongest overall rule \(R^*\) among the six frozen contenders by the same development mean. Break exact ties in the listed policy order. Use \(R^*\) as the baseline for the judgment experiment, demonstrations and mission study.

Report the entire tuning grid.

Development workload is \(30 \times 36 \times 14 = 15{,}120\) episode runs, accounting for five fixed implementations and nine resource-aware variants.

### Held-out sample size

**Recommendation: plan 1,024 independent held-out parents per condition, with a preregistered variance check on development data.**

The network-split document requests pilot-based sizing. Use the existing [sample-size implementation](../python/oal/stats/sample_size.py).

Calculate the standard deviation of the aggregate paired parent differences on development data. Multiply each estimated SD by 1.34 to allow for uncertainty from only 30 pilot parents.

Calculate the required sample size using:

- Assumed genuine improvement of seven points.
- Five-point decision margin.
- Power of 80%.
- Two matched controls.
- Two-sided alpha of \(0.05/15\).

Use the maximum requirement across the four adaptive methods. Also calculate the requirement to resolve a two-point noninferiority margin when the true difference is zero.

Use 1,024 as the fixed evaluation allocation. If development sizing indicates that more than 1,024 parents are required, retain the allocation and explicitly declare the corresponding decision underpowered before opening the test set.

For orientation, a paired SD of 15 points gives an approximate 95% marginal half-width of 0.92 points at 1,024 parents. With correction for 15 comparisons, the half-width is approximately 1.38 points.

The five-point decision threshold has an important consequence. If the true advantage is exactly five points, the point estimate will miss the threshold approximately half the time even with very large samples. Planning around seven points avoids claiming unrealistic power.

Total evaluation workload is:

\[
1{,}024 \times 36 \times 6=221{,}184
\]

episodes.

### Analysis and decision

Calculate all 15 pairwise comparisons of the six policies on the primary aggregate. Use Bonferroni-adjusted paired bootstrap intervals with confidence \(1-0.05/15\) for decisions. This protects both the control comparisons and the choice of the best observed rule.

A method qualifies as a useful near-best rule when:

1. Its mean gain is at least five points over local-only and static placement.
2. Both adjusted lower bounds exceed zero.
3. It has zero hard violations.
4. Its adjusted lower bound relative to the highest-mean eligible rule is at least −2 points.

Report all qualifying methods. If several qualify, report their measured CPU costs and simulated overhead independently. Do not declare an onboard cost winner.

For each regime, show marginal paired intervals and label them descriptive. A regime-specific exception discovered after evaluation is a hypothesis for the next study.

### Required outputs

**Table A1** — One row per policy and condition, plus the weighted aggregate.

Include parent count, mean split share, mean all-on-time share, difference from both matched controls and \(R^*\), adjusted intervals, fifth percentile, bottom-5% mean, violations, fallbacks, control bytes, duplicate compute, reserve crossings and throttling.

**Figure A1** — Forest plot of paired differences by family and outage duration, with zero, five-point and negative-two-point reference lines where applicable.

**Figure A2** — Finished, staged and accepted shares by return regime. This identifies whether compute, forwarding or return capacity limits the result.

**Figure A3** — Distribution of paired outcomes and the lower tail. Include the uncut comparison separately, omitting ratios where the uncut score is zero.

Retain one deterministic paired failure trace and one success trace. Choose the first parent in seed order matching each category.

### Cost, stop rule and limits

Assume 30 ms of single-core time per complete randomized episode.

\[
(15{,}120+221{,}184)\times0.030/60
=118.2\text{ core-minutes}.
\]

Reserve **250 core-minutes** including serialization, analysis and variability.

Stop at the full evaluation matrix or the allocated wall-clock limit. If incomplete, preserve balanced completed parent blocks and report the result as preliminary.

**Evidence:** Simulated.

**Cannot establish:** Natural outage frequency, orbital hardware performance, universal rule superiority, inference quality on real payloads, or the performance of a million-node fleet.

---

## 3. Experiment B — Lost-receipt communication-gap endurance

### Question and hypothesis

Across prescribed communication gaps, which decentralized recovery policy maintains service, verification and operational authority without human action?

**Primary hypothesis:** Deadline-aware querying maintains a longer demonstrated service range than unconditional trust or ordinary querying in at least one stressed regime.

Report immediate retry alongside it because immediate redundancy may preserve service while imposing higher costs. The primary statistical output is each policy's demonstrated range, with simultaneous coverage. An apparent difference between two ranges alone does not establish statistical superiority.

### Separate fixture and population experiment

First reproduce the deterministic job-42 table in [A fork at minute 25](lost-receipt.md#a-fork-at-minute-25).

All four policies and all three hidden causes must pass. The deadline-aware rule must retry at minute 43 in the prescribed delayed-status fixture.

These twelve cells are acceptance assertions. Repeating them with 640 nominal seed values would still provide one deterministic example per cell.

The endurance study requires genuinely randomized parent worlds.

### Design

Run all four incident policies:

- Trust the original transfer.
- Retry immediately.
- Query first.
- Query with a deadline.

Hold the worker-placement rule at \(R^*\).

Cross the policies with:

- Gaps of **0, 10, 30, 60, 120 and 240 minutes**.
- Two workloads.
- Two relay regimes.
- Two deadline modes.

This gives 192 policy-condition-gap cells.

**Timeline.** Use a common four-hour episode ending at a scheduled return opportunity at minute 240. The forced communication gap occupies \([240-g,240)\). Before the gap, ordinary communication follows the declared contact plan. At \(g=0\), no communication is suppressed.

Place the job-42 incident at minute 120 of this common timeline, preserving the documented relative event timings and nominal 120-minute return forecast. Its nominal deadline is minute 240 plus 30 seconds.

This construction preserves the incident's decision timing and makes the shorter gaps meaningful. It also avoids forcing a 70-minute computation to meet a ten-minute deadline simply because the tested outage was short.

For shorter gaps, portions of the incident can occur while connected. That is an intended treatment effect. The byte-identical minute-25 assertion applies to the original isolated fixture and to hidden-case comparisons with identical communication histories. It does not require the connected and disconnected regimes to have identical evidence.

Release background jobs every ten minutes from minute 0 through minute 230.

| Factor | Levels |
|---|---|
| Workload | One job per release, or three jobs per release |
| Relay | Reserved results and operations capacity, or shared finite capacity with 40% nominal competing demand |
| Fixed deadlines | Each background job is due 60 minutes after release. Job 42 retains its prescribed deadline. |
| Return-aligned deadlines | Background work released before the scheduled return is due by the end of that return opportunity. Job 42 retains its prescribed deadline. |

Offer all work through preloaded releases. Neither workload may disappear because communications are interrupted.

Size the nominal bulk-return capacity independently of the policy to carry 125% of the light workload's total result bytes. Preserve actual queueing and operational traffic. Publish the resulting capacity and offered-load ratio for every regime.

Draw the original three hidden causes independently with equal probabilities per parent. Reuse the selected hidden cause across gaps, policies and deadline modes for that parent. Apply independent ±10% multiplicative service-time variation and ±20% transfer-time variation around the documented values. Keep the fixture's reference timings unchanged.

Draw forecast errors independently of true return times. Use a symmetric discrete error of −10, 0 or +10 minutes with equal probabilities. Recompute retry deadlines from forecast and locally available transfer/service estimates.

### Success definition

The following thresholds are proposed engineering targets, because [Score service, health and supervision together](lost-receipt.md#score-service-health-and-supervision-together) leaves their numerical values to the experiment.

An episode succeeds only if all conditions hold:

1. At least **90% of offered value** is validly received by deadline.
2. Job 42 is delivered by its own deadline.
3. The affected worker reaches independently verified permitted service within 60 minutes of its fault, using two fresh independent measurements, a passing self-test and ten minutes of subsequent stable operation.
4. There is no hard physical, credit, command-authority or isolation violation.
5. No required review is missed.
6. No human action occurs.

For the incident, require a review request within five minutes of any repeated recovery failure, unreconciled command effect or failure to verify service by the recovery deadline. A queued request counts even when disconnected. Require its transmission by the end of the first available operations window.

Record requests, unresolved incidents, false recoveries, censored verification times, stale-command outcomes, duplicate worker-minutes, operator-visible delay and displaced customer work separately.

Use a fixed additional two-hour follow-up period after the scheduled return for reconciliation and censored recovery measurements. Never add late results to deadline credit.

### Sample size and simultaneous inference

Set the target probability of unassisted success to **95%**.

Use **640 independent parent seeds per gap and regime**, paired across policies, gaps and modes.

Total scored episodes:

\[
640\times6\times4\times2\times2\times2
=122{,}880.
\]

Run 30 separate development parents across the same matrix for integration and timing only, adding 5,760 episodes.

Use [simultaneous_bands and longest_demonstrated_gap](../python/oal/stats/gaps.py).

For each cell calculate a two-sided exact Clopper–Pearson interval using **family size 192**, covering all policies, gaps, regimes and deadline modes simultaneously at 95% familywise confidence.

The lower bound for \(k\) successes in \(n\) parents is

\[
L = \operatorname{Beta}^{-1}
\left(\frac{0.05}{2\times192}; k,n-k+1\right).
\]

Exact planning calculations give:

| Successes | Observed proportion | Simultaneous lower bound | Clears 95% |
|---:|---:|---:|---|
| 640/640 | 100% | 98.61% | Yes |
| 627/640 | 97.97% | 95.09% | Yes |
| 626/640 | 97.81% | 94.86% | No |

With this design, a genuinely 99%-reliable cell has approximately 99.4% probability of clearing the 95% target. If each of six gaps has true success of 99%, a union-bound calculation gives at least 96.4% probability that all six clear, without assuming independence between paired gap outcomes.

By comparison, even 30 successes in 30 trials have a simultaneous lower bound of only about 83.3% when correcting for six gaps alone. Thirty parents are appropriate for development and inadequate for the intended endurance claim.

### Longest demonstrated gap

Within each policy, workload, relay regime and deadline mode:

\[
G^*=\max\{g:\ L(h)\ge0.95
\text{ for every tested } h\le g\}.
\]

Walk from zero upward. Stop the demonstrated range at the first failure.

- If zero fails, report **no demonstrated range**.
- If 30 minutes fails and 60 passes, 60 remains outside the demonstrated range.
- Untested durations remain unclassified.
- A failing confidence-bound test means insufficient demonstration at the declared target. It does not prove the true success probability is below 95%.

Publish the fixed-deadline service curves as the principal result. Keep return-aligned survivability curves visually separate.

### Outputs, cost and limits

**Table B1** — Every cell's success count, denominator, simultaneous bounds, component failures, review demand and duplicate effort.

**Figure B1** — Four workload/relay panels for fixed deadlines, one curve per policy, a horizontal 95% target and markers for the end of the demonstrated range.

**Figure B2** — Equivalent return-aligned panels.

**Figure B3** — Failure components by gap, permitting multiple causes per failed parent.

Assume 75 ms of CPU time per randomized long-incident episode.

\[
128{,}640\times0.075/60
=160.8\text{ core-minutes}.
\]

Reserve **350 core-minutes**.

Stop after the full fixed matrix. If the randomized incident generator is unavailable, execute only the fixture and retain the endurance experiment as blocked. Do not manufacture uncertainty from repetitions of prescribed outcomes.

**Evidence:** Simulated endurance under specified fault injections.

**Cannot establish:** A general maximum safe blackout duration, real-world reliability, human labor savings, an outage distribution, flight certification or performance between the six tested durations.

---

## 4. Experiment C — Does a numerical ranker exercise useful judgment about stale messages?

### Question and hypothesis

Does a learned candidate ranker improve placement when an apparently available worker's advertisement can be misleading?

**Primary hypothesis:** The full ranker improves mean split delivery share by at least five points over the frozen strongest rule in the controlled stale-information population.

**Mechanistic hypothesis:** Its relative advantage is greater under stale, misleading evidence and decreases when freshness information is removed.

The comparison is against a tuned rule explicitly allowed to use age. A comparison against a deliberately age-blind rule would be weak evidence.

### Controlled scenario

Use ten-minute splits and an ample result-return window. At the focal decision, E can execute locally, offer to D, offer to F or defer.

D has a moderately loaded queue advertised two seconds ago. E has a locally observable feasible alternative. F is the manipulated advertiser.

Cross three factors within every parent.

| Factor | Levels |
|---|---|
| F advertisement age | 2 seconds, 90 seconds |
| F actual backlog at decision | Empty, three reference service times |
| F advertised backlog | Empty, three reference service times |

This produces eight matched potential scenarios per parent.

The most informative example is F advertising an empty queue despite its actual backlog being high. The reverse mismatch is equally important because a stale report may hide newly freed capacity.

Generate the advertisement by a valid sampled state and subsequent local workload changes. Use an independent background task arrival or completion to produce the prescribed state at decision time. Preserve message delivery and provenance. Do not inject a false payload into the policy record or overwrite a scheduler's internal state after dispatch.

The age intervention cannot alter the realized backlog, sampled job, local queue, link rates, posted job value, service-time draws, forecast, permitted action set or hidden future disturbances.

The intended task distribution uses an equal mixture of ages and true loads. Conditional advertisement accuracy is 90% for two-second messages and 50% for 90-second messages. Weight the eight cells accordingly:

- Each accurate fresh cell receives weight 0.225.
- Each inaccurate fresh cell receives weight 0.025.
- Each stale cell receives weight 0.125.

The weights sum to one. The actual load distribution remains independent of age.

This makes age potentially useful as a reliability cue. Equalizing advertisement accuracy across ages would remove its predictive value by construction. Also publish the uniformly weighted eight-cell result as a diagnostic placebo.

Rotate the roles of E, D and F across underlying asset IDs. Keep the semantic decision owner consistent.

Use one learned decision owner in the primary comparison. Other workers and all continuation decisions use \(R^*\). Give the focal job 25% of offered episode value, evenly distribute the remaining value among background jobs, and require the job and competing work to be present in every treatment.

The focal job's larger weight is a declared stress treatment designed to expose the consequences of one placement. Publish ordinary equal-value split results separately.

### Strong-rule preparation

On the 128 judgment-development parents, compare the original frozen \(R^*\) with four freshness-penalty extensions.

Add an estimated service-time penalty of \(b \min(\text{age}/90\text{s},1)\) to a remote placement score, with \(b\) equal to 0, 0.5, 1 or 2 reference service times.

Select the best development mean under the prescribed eight-cell weights, with smaller penalty breaking ties. Freeze it as \(R^*_{\text{age}}\).

This is a stronger, task-specific control. Report its relation to the original \(R^*\). Use \(R^*_{\text{age}}\) as the primary rule comparator for the judgment experiment.

### Demonstration protocol

Use the shared dataset defined in Experiment F. Generate exactly one teacher record per selected decision, saving the full candidate-target arrays and the matching canonical local record.

Use the deterministic \(R^*\) behavior policy for ordinary split demonstrations and \(R^*_{\text{age}}\) for judgment demonstrations. The continuation policy remains fixed within each family.

At each selected barrier:

1. Capture one nonterminal native-engine snapshot.
2. Save the canonical local record and valid menu.
3. Restore that same snapshot for every valid candidate and each of **four** hidden-future salts.
4. Apply the candidate only to the sampled node and decision. Apply identical deterministic policies to other simultaneous requests.
5. Re-key hidden future disturbances using the salt, preserving all past observations, commitments and the focal hidden load already realized.
6. Run to terminal state without further learner decisions.
7. Extract qualifying receipt, executor reserve trouble and episode split share.
8. Average each target across the four matched continuations.

Every candidate sees the same four possible future disturbance streams. Policy-dependent queues and resource states evolve independently.

Require a synthetic reseeding check in which at least two salts demonstrably change a future exogenous draw. Identical outcomes are allowed when different disturbances have no consequence. Merely exposing a `reseed_future` function does not establish effective reseeding.

Any dataset with `k_effective=1` fails the planned four-continuation experiment.

The reference implementation is [demonstrations.py](../python/oal/ranker/demonstrations.py).

### Ranker training

Use the existing three-member bootstrapped candidate MLP.

- Two 64-unit hidden layers.
- Three output heads for receipt, reserve trouble and split share.
- Learning rate 0.001.
- Batch size 64.
- 60 fixed epochs.
- Three independent ensemble-training seeds, `2101`, `2102`, `2103`.
- Three members per ensemble, independently resampled at the decision level.

Use identical demonstrations and training budgets across the full and ablated configurations. The three ensemble members are internal model components and do not count as three independent training runs.

Use validation parents to select the following fallback thresholds only:

- `std_max` in `{0.025, 0.05, 0.10}`.
- `margin_min` in `{0, 0.01}`.
- `trouble_max` in `{0.10, 0.25, 1.0}`.

Choose the configuration with highest validation mean share among zero-violation configurations, breaking ties by lower fallback rate and then smaller `std_max`. Freeze one threshold configuration per input treatment using mean validation performance across the three training seeds.

### Ablations

Train three distinct ranker configurations.

| Configuration | Information available |
|---|---|
| Full | Complete permitted local record |
| No freshness | Peer contents retained, with message ages, sampled/received times and freshness-derived features removed |
| No neighbor messages | Self state, local job, physically available links and provisioned peer identities retained, with received peer-state evidence removed |

The ablations require more than setting an age column to zero. The engine's candidate estimator can encode age indirectly through terms such as `advert.sampled + backlog`.

For the no-freshness treatment, recompute dependent estimates using a fixed nominal age of 30 seconds. Remove corresponding history timestamps and message-age proxies. For the no-message treatment, recompute remote estimates using fixed provisioned conservative service priors and unknown backlog.

The physical protocol, actual menu validity and required receipt checks remain operational. The menu may reveal that a worker exists. Describe this treatment as removing neighbor-state content while retaining the common action interface.

Use the same redacted information for the ablated models' fallback. A full-information fallback would invalidate the attribution.

Verify with paired records that forbidden age changes cannot alter the no-freshness input, and that forbidden advertised-load changes cannot alter the no-message input.

### Evaluation and analysis

Evaluate 1,024 held-out parents, all eight cells per parent.

Run the six rule policies and three ranker configurations with three independent training seeds each:

\[
1{,}024\times8\times(6+3\times3)
=122{,}880
\]

scored episodes. The age-tuned rule occupies the relevant rule slot and is identified separately in the output.

Use five prespecified paired contrasts:

1. Full ranker minus \(R^*_{\text{age}}\), weighted aggregate.
2. Full minus no freshness, weighted aggregate.
3. Full minus no neighbor messages, weighted aggregate.
4. Full ranker minus the rule, stale and misleading cells.
5. Difference in the full-ranker-versus-rule advantage between stale misleading and fresh accurate cells.

Use simultaneous paired bootstrap intervals with confidence 99% per contrast, giving 95% familywise confidence across the five.

**Evidence for useful judgment requires all of the following:**

- Contrast 1 meets the five-point improvement rule.
- Contrasts 2 and 3 have lower bounds above zero.
- Contrast 4 is positive with its lower bound above zero.
- Contrast 5 is positive with its lower bound above zero.
- No hard violations occur.

Report a beneficial overall ranker result without claiming a freshness mechanism if the mechanistic contrasts fail.

If the upper bound for full minus rule is below five points, the experiment rules out the prespecified practically important advantage in the tested population, subject to the declared training-seed limitation. If the entire interval lies within ±2 points, describe service as matched within the chosen tolerance.

A wide interval crossing zero and five points is inconclusive.

Publish each training seed separately, the frequency of selecting F in each cell, the first-action distribution, fallback causes, calibration by ten fixed equal-width probability bins, individual-outcome Brier score for receipt and reserve predictions, and error of predicted split share.

Use the calibration implementation's `targets="fraction"` mode with `continuations=4`. The Brier score against averaged targets is an additional diagnostic.

### Cost, stop rule and limits

Charge labeling entirely to Experiment F.

At 60 ms of CPU time per evaluation episode:

\[
122{,}880\times0.060/60=122.9
\]

core-minutes.

Allow 120 CPU seconds for each of 27 member models:

\[
27\times120/60=54
\]

core-minutes.

With validation, ablation checks and analysis, reserve **350 core-minutes**.

Stop at 60 epochs and the complete held-out matrix. Do not extend training after examining evaluation performance.

**Evidence:** Simulated decision quality for a supervised numerical ranker, with three training seeds.

**Cannot establish:** General intelligence, language-model advantages, persistent memory, general orbital autonomy, or the ability to infer hidden load when the available evidence contains no predictive information.

---

## 5. Experiment D — Equal-interaction RL pilots

### Question and hypothesis

Can Independent Double DQN, IPPO and recurrent IPPO train against the native simulator, preserve their intended credit assignment and complete a comparable interaction budget on the available CPU?

There is **no preregistered ordering hypothesis** among the three methods tonight.

The experiment establishes whether the integrated training harness is usable and whether a larger controlled RL study is worthwhile.

### Design

Use the same equal-weight mixture of randomized A1–A3 primary split conditions used in Experiment A. Draw families, gaps and parent disturbances independently of policy actions.

Use all three island nodes with shared weights, separate local observations and no shared conversational or recurrent state.

Follow [Python conventional RL and interaction budgets](../python/README.md#conventional-rl).

| Setting | Fixed value |
|---|---|
| Methods | Independent Double DQN, IPPO, recurrent IPPO |
| Trainer seeds | 3101, 3102, 3103 |
| Budget | **1,000,000 submitted decisions per trainer run** |
| Total target | 9,000,000 submitted decisions |
| Episodes per wave | 16 |
| Torch intra-op threads | 2 per trainer |
| Concurrent runs | Three, one per method, with matched trainer-seed blocks |
| Reward | Terminal split delivery share, zero intermediate reward |
| Discount | 1 |
| Evaluation | Greedy masked action, 256 independent shared evaluation parents |
| Hyperparameter search | None |
| Checkpoint selected | Final complete wave reaching the interaction budget |

Use the checked-in configurations for an integration pilot. Record their full resolved settings. They currently originate from mock-learning tests and should not be interpreted as optimized native-engine baselines.

Maintain Double DQN's five-step targets along a node's own transition chain. Preserve PPO's training epochs and clipping. Recurrent IPPO uses the same eight-event history window as IPPO, resetting the GRU for each observation.

Persistent memory is outside this experiment.

Check proposed and applied actions. An environment lacking reliable applied-action reporting cannot support a valid Double DQN comparison when actions may be rejected or replaced.

### Budget rationale

At 20,000 native environment decisions per second in aggregate, nine million raw interactions require:

\[
9{,}000{,}000/20{,}000=450\text{ seconds}.
\]

An hour allows an eightfold slowdown from Python conversion, barrier synchronization, replay, gradients, checkpointing and evaluation.

The required end-to-end training throughput is about 2,500 decisions per second across all runs.

That is a reasonable pilot target given the stated native throughput, subject to measurement. Environment throughput alone does not establish trainer throughput.

Before starting the budgeted runs, measure 20,000 interactions per method on integration seeds with the full training path. Count the measurement as setup and discard its weights. If the projected full nine-run matrix exceeds the hour, retain the fixed one-million-decision target and report unfinished runs as incomplete harness checks. Do not silently reduce one method's budget.

A transition is one submitted node decision. Stop at the first complete wave reaching or exceeding the target. Record exact count and overshoot, as required by the existing trainer.

The number of training episodes is intentionally variable. Record realized counts. An additional episode cap would violate equal-interaction accounting.

Evaluate both the randomly initialized and final policy on the same 256 evaluation parents. This gives \(9\times2\times256=4{,}608\) learned-policy evaluation episodes. Run \(R^*\) once on these same parents.

### Reporting

Report separately for every algorithm and trainer seed:

- Training decisions, episodes, waves and gradient updates.
- Overshoot, elapsed time, CPU time and peak RSS.
- End-to-end decisions per second and time spent in environment, inference, optimization and serialization.
- Training reward by interaction count.
- Initial and final greedy evaluation share.
- Difference from initialization and \(R^*\), with descriptive paired parent intervals.
- Worst-5% episode mean and fifth percentile.
- Applied-action mismatch, invalid proposals, fallback, stale choices and violations.
- Across-training-seed standard deviation and range.
- Checkpoint restart equivalence.

Plot training curves against submitted decisions. Do not use differences in episode lengths, optimization updates or elapsed time to imply equal sample efficiency.

**Mandatory figure caption**

> Native-engine RL pilot. Three trainer seeds per method, one million submitted decisions per run, no native-engine hyperparameter search. Intervals describe evaluation-scenario variability conditional on these trained models. Results do not establish an algorithm ranking.

### Minimum evidence for a later ranking

The documents require at least three independent training seeds as a starting point. For an algorithm-ranking claim, adopt this stronger preregistered minimum:

1. Ten independent final training seeds per configuration.
2. Equal tuning budgets on separate development parents, with at least eight configurations evaluated per method.
3. Identical environment distributions, observations, authority, interaction accounting and checkpoint-selection rules.
4. A separate held-out evaluation set sized from observed native variance, with at least 1,024 paired parents.
5. Evaluation on at least two whole held-out scenario families, including a hardware mix excluded from tuning.
6. Uncertainty that includes retraining variability, using a paired crossed bootstrap over training-seed blocks and parent scenarios.
7. A five-point estimated advantage over the competing RL method, simultaneous lower bound above zero across the three algorithm pairs, and zero hard violations.
8. No demonstrated material deterioration of lower-tail service and explicit reporting of policy resource costs.

Use the pilot to plan interaction counts for that later experiment. Freeze the final training budget before launching it.

**Tonight cannot meet this standard.** Even perfect completion of the nine proposed runs supports a pilot report only.

### Cost and stop rule

Reserve 12 physical-core equivalents for one hour:

\[
12\times60=720\text{ core-minutes}.
\]

Run with bounded native workers and BLAS/OpenMP threads. Do not let each trainer independently allocate all 24 logical CPUs.

Stop at the complete target or the one-hour allocation, export resumable checkpoints, and classify partial runs as harness checks.

**Evidence:** Native-engine RL pilot.

**Cannot establish:** Algorithm superiority, convergence, benefit from long-term memory, universal learning efficiency or an operational advantage over tuned rules.

---

## 6. Experiment E — Battery storage, thermal limits and useful mission service

### Question and hypothesis

Does additional storage improve useful service after a periodically operated fleet encounters a forced outage?

**Primary hypothesis:** Increasing battery storage from 100% to 125% improves split delivery share in a periodically warmed 96-node parent under the declared nominal thermal family.

**Secondary hypothesis:** Reduced cooling attenuates that storage advantage by shifting the limiting resource.

### Address the energy and heat criticism first

The [mixed hardware specification](../experiments/fleet/mixed.toml) gives compute satellites 190 kW solar generation, 10 kW bus demand, 115–135 kW payload demand, 160 kW cooling and a 20% reserve.

For a representative worker at 63% illumination:

\[
\overline P_{\rm solar}=190\times0.63=119.7\text{ kW}.
\]

Representative continuous full-load draw is:

\[
10+125=135\text{ kW},
\]

before radio and policy demand. The energy deficit is approximately 15.3 kW.

The maximum nominal bus-plus-payload draw is 145 kW. It lies below 160 kW cooling. Under the simplified constant-rejection model, nominal compute load alone cannot cause a thermal crossing.

These are structural properties of the proposed inputs. A full-load cold-start experiment primarily measures time until protection acts. It does not demonstrate long-run sustainable service.

### Population and operating schedule

Use 64 independent full 96-node parents generated from the existing 7:3 compute-to-relay mixture. Resolve each parent's hardware once using stable asset IDs.

Apply battery factors **0.75, 1.00 and 1.25** to each sampled capacity. Hold other hardware fixed, including reserve fraction, peak discharge limits, solar generation and thermal parameters.

Use the complete 96-node world with active shared relays. Do not use a slice tonight.

For this first coupled experiment, use a synthetic periodic illumination schedule of 60 minutes illuminated and 35 minutes eclipsed, with fixed orbital phase offsets by parent slot. Feed these opportunities through the shared kernel. Label them scripted periodic illumination unless independently derived orbital geometry is actually active.

Use a nominal offered compute duty of **70%** averaged across each 95-minute cycle, with a repeated 30-minute high-demand burst spanning eclipse entry. Assign the remainder of offered work to preserve the 70% total.

At the representative 125 kW payload, the resulting average baseline draw is approximately

\[
10+0.70\times125=97.5\text{ kW},
\]

leaving approximately 22.2 kW average generation headroom before radios and controller costs.

This creates a recharge opportunity while maintaining an eclipse-time storage constraint.

Schedule the scored forced cut for the 35-minute eclipse interval of the selected affected neighborhood. Select the neighborhood deterministically from parent slots before policy execution. Retain competing external traffic and all other nodes. Ensure that all intended alternate routes are explicitly suppressed during the forced cut.

Use a five-minute finite shared return window, with nominal service sufficient to carry 90% of offered cohort result bytes after fixed nominal background reservations. Keep packet scheduling and placement at \(R^*\).

### Initial charge and warm-up

Use three distinct starting-state treatments. The first is primary.

**E1 — Periodic operation.** Initialize the fleet at 90% of each installed capacity. Run the repeated pre-incident workload and illumination cycle independently under each battery factor and cooling family.

Warm for at least eight cycles. At the same phase boundary, require three consecutive cycles satisfying all of:

- Maximum per-node charge change below 0.5% of installed capacity.
- Maximum per-node temperature change below 0.5 K.
- Aggregate pending workload change below 1% of one cycle's offered work.
- No growing unresolved transaction backlog.
- No persistent bus violations.

Carry all queues, attempts, thermal states, controller states, reservations and pending messages forward.

Stop warm-up after 24 cycles. If an arm fails convergence, report the reason and mark the paired periodic comparison unavailable for that parent. Report the full convergence matrix. Require all primary pairs to converge for the preregistered periodic-state claim.

Do not reset charge immediately before the scored incident.

**E2 — Equal fractional cold start.** Begin the scored episode at 90% of each installed capacity with the same declared initial thermal conditions. This reproduces the basic convention in [Mission study — Establish the population](mission-study.md#establish-the-population).

**E3 — Equal absolute energy cold start.** Begin every factor at \(0.675 B_i\) kWh, where \(B_i\) is the asset's original sampled capacity. This corresponds to 90%, 67.5% and 54% of the three installed capacities.

The E3 comparison holds stored energy fixed but preserves the original reserve fraction. The absolute reserve therefore still changes with capacity. Publish starting usable energy above reserve to make that distinction explicit.

Cold-start results are sensitivity experiments. Do not average them into the periodically warmed outcome.

### Thermal families

Cross the primary E1 treatment with two thermal families.

| Family | Compute cooling | Purpose |
|---|---:|---|
| Nominal | 160 kW | Existing hardware assumption |
| Tight | 110 kW | Declared synthetic thermal stress |

Keep relay cooling unchanged. Preserve the same temperature limits, thermal capacitance, controller logic, hysteresis and absorbed external load across the two families.

Choose the thermal time constant and thresholds on development parents before scoring. Require a deterministic high-load check that enters throttling under tight cooling and recovers after the load is removed. Require the nominal constant-load calculation to agree with independent energy and heat balances.

If the thermal model interprets `cooling_kw` as a dissipation reference at a particular temperature, verify the actual rejection curve before freezing. Merely changing a parameter in a manifest does not prove a thermal intervention.

For E2 and E3, run nominal cooling only. The design contains twelve arms per parent:

- E1, nominal and tight cooling × three battery factors = six.
- E2, nominal cooling × three factors = three.
- E3, nominal cooling × three factors = three.

Total held-out simulations:

\[
64\times12=768.
\]

Run eight additional development parents for numerical integration, warm-up and timing checks.

### Primary outcome and inference

Use **split delivery share of the frozen affected cohort** for the scored eclipse-time cut, following [Mission study — Decide what the result means](mission-study.md#decide-what-the-result-means).

The primary estimand is

\[
100\,E[S_{\rm E1,nominal,1.25}
       -S_{\rm E1,nominal,1.00}].
\]

Prespecify three confirmatory contrasts:

1. Nominal periodic 1.25 minus 1.00.
2. Nominal periodic 1.00 minus 0.75.
3. Storage-by-cooling interaction, defined as the 1.25-minus-1.00 benefit under tight cooling minus the corresponding benefit under nominal cooling.

Use 98.33% paired parent bootstrap intervals for the three contrasts. Report nominal 95% intervals alongside them.

A positive storage effect requires a positive adjusted lower bound. Report whether its estimate also reaches five points, as an engineering relevance benchmark.

A negative upper bound for the interaction supports attenuation under tighter cooling. Mechanistic interpretation additionally requires observed thermal throttling or lost thermal service in that family.

With 64 parents and a paired SD of 15 points, the approximate unadjusted half-width is 3.7 points. This is a moderate-precision mission pilot. It cannot establish that small effects are absent.

### Diagnostics

Record:

- Delivered, completed and staged value.
- All on-time value across the 96-node parent.
- Displaced work outside the affected neighborhood.
- Time at reserve and time thermally throttled, separately.
- Curtailment, harvested energy, power deficit and energy-balance residual.
- Work lost to interruptions and failed transfers.
- Minimum reserve, peak temperature and duplicate attempts.
- Relay occupancy and outstanding validated value at the horizon.
- Periodic convergence, cycle count and trajectory.
- Intervention and review outcomes where implemented.

Publish a paired storage-factor plot, a battery/temperature trajectory over warm-up and the scored incident, and a bottleneck decomposition. Include an asset-level example where additional storage changes the outcome and one where it does not.

### Cost, stopping and limits

Assume 30 CPU seconds per complete 96-node treatment including warm-up.

\[
(64+8)\times12\times30/60
=432\text{ core-minutes}.
\]

Reserve **650 core-minutes**.

Benchmark the complete warm-up path on development seeds before committing to evaluation. Stop the mission experiment if the gate cannot show correct threshold handling, real thermal stress, periodic convergence or a feasible completion time.

If it cannot finish all twelve arms, prioritize the six periodically warmed arms. Record cold-start sensitivity experiments as incomplete.

**Evidence:** Simulated 96-node mission pilot under synthetic engineering assumptions.

**Cannot establish:** Battery sizing for a spacecraft, a thermally validated hardware design, natural eclipse conditions, actual fleet-service endurance or the feasibility of continuous full-load operation.

---

## 7. Experiment F — Frozen demonstration corpus and Qwen rental readiness

### Question and hypothesis

Can one reproducible, simulator-verified decision corpus support a fair numerical-ranker and small-Qwen comparison within the later rental budget?

There is no model-performance hypothesis tested by the CPU preparation itself.

### Teacher

Use a **local planner with four matched, native-engine fork continuations**, identified as `fork-v1`.

Do not use hosted teachers or call any hosted API.

Build the dataset from the behavior policies and continuation protocol in Experiment C. Use the simulator to score available actions under multiple plausible futures.

Define the categorical Qwen training label deterministically:

1. Exclude candidates with any hard violation in a continuation.
2. Prefer the highest mean split delivery share.
3. Break equal-share ties using higher qualifying-receipt probability for the focal job.
4. Then prefer lower executor reserve-crossing probability.
5. Then prefer fewer transferred input bytes.
6. Then prefer the lowest valid menu index.

If every candidate violates a hard constraint, reject the row and retain it in the diagnostic ledger.

An abstention target is not representable by the existing Qwen pipeline. Reject it explicitly. A valid defer menu entry remains representable.

Store candidate-level numeric targets for the ranker and the selected menu ID for Qwen alongside the same local observation. The methods share the decision states, continuation samples and underlying scoring. Disclose that the ranker receives richer candidate-level supervision than the language model's categorical target.

This teacher is defensible because it ranks actual feasible actions using the shared engine, preserves matching across futures and avoids dependence on a paid external model. It remains a simulation-derived training signal. It can inherit errors in the continuation policy and simulator.

### Dataset size

Produce one shared frozen corpus with the following accepted-row targets:

| Split | Accepted decisions |
|---|---:|
| Train | 3,584 |
| Development | 768 |
| Test | 768 |
| Separate held-out hardware family | 512 |
| **Total** | **5,632** |

The first three splits have the exact 70/15/15 proportions at the target counts. Use whole parents to enforce separation.

For the ordinary train, development and test sets, allocate:

- 25% A1 compute-surprise examples.
- 25% A2 communication-uncertainty examples.
- 25% A3 coupled-resource examples.
- 25% controlled judgment examples.

Within judgment examples, use the prescribed age/load/reliability mixture. The separate 512-row hardware holdout uses an unseen type mixture and the tighter thermal family.

Require at least 896 distinct training parents, 192 development parents, 192 test parents and 128 holdout parents. Sample at most four decisions from any parent.

Use deterministic keyed selection of eligible decisions with at least two feasible actions. Sample uniformly within parent and declared stratum using keyed priorities. Never select examples based on whether the preferred action succeeded.

Keep the full selected-state audit trail, including oversize and rejected examples.

### Parent assignment and leakage prevention

Use the implemented [Qwen dataset splitter](../python/oal/qwen/dataset.py).

It computes the first eight bytes of:

```text
SHA256("oal.split/1:" + parent)
```

as a big-endian integer modulo 10,000.

- Below 7,000 goes to training.
- From 7,000 to 8,499 goes to development.
- Otherwise goes to test.

Named held-out family membership takes precedence for the entire parent.

Process `demo_seeds` in deterministic index order, assign each parent before creating any fork, and fill the declared quotas within its assigned split. Never move a parent between splits to meet a quota.

Use the same split assignment for the numerical ranker. The current ranker CLI's automatic validation split is a separate convention. Supply the frozen training and validation partitions explicitly instead of allowing that CLI to repartition the corpus.

Keep both offline test partitions sealed from all training, threshold fitting, feature normalization, prompt tuning, debugging and checkpoint selection. Their fork-derived reference labels may be generated and sealed by the dataset builder. They do not enter teacher training or student error collection.

The separate 1,024-parent native judgment evaluation has no overlap with the demonstration corpus, including its offline test rows.

### Required leakage checks

All must pass.

1. Zero overlap of expanded parent IDs across training, validation, test, hardware holdout and scientific evaluation sets.
2. Zero shared snapshots or continuation descendants across partitions.
3. Zero routing keys, asset IDs, seeds, global counters, hidden faults, future contact truths, rewards or post-decision outcomes in rendered inputs.
4. Every target is in the valid menu, and menu IDs equal their indices.
5. Canonical local records agree with the native barrier that produced the row.
6. Record the hash intersection of normalized visible observations across splits. Audit exact duplicates. Reject duplicate examples copied from the same physical state. Report naturally repeated identical observations separately.
7. Swapping hidden future outcomes leaves pre-decision prompts, tensors, candidate ordering and inference-delay assignments unchanged.
8. The assigned age treatment cannot be reconstructed from a supposedly freshness-redacted estimate field.
9. No test or held-out rows contribute to normalization statistics, prompt examples or balancing decisions.
10. All preprocessing is fitted on the training split and frozen.

Check the actual native JSON structure against [render.py](../python/oal/qwen/render.py). The renderer expects a `menu` and specific field conventions. A generic serializer of the Rust `LocalRecord` is not automatically a compatible or fair projection.

For any eventual claim of identical model information, compare every text-rendered fact and precision against the numerical view. The existing renderer explicitly warns that native tensors use a different scaling convention.

### Hashing and freezing

Build the JSONL corpus using the existing Qwen dataset tooling with maximum length 3,072 and template overhead 64.

Store:

- Canonical input and selected-action row SHA-256 hashes.
- Dataset and split SHA-256 hashes.
- Parent lists and hash-assignment scheme.
- Manifest and resolved-scenario digests.
- Native engine schema and build digest.
- Teacher revision, continuation policy and salt schedule.
- Demonstration snapshot and outcome audit hashes.
- Companion numerical-target dataset hash.
- Sampler version and row selection priorities.
- Rejection logs, counts by reason and visible-record duplicate audit.
- Exact configuration, tokenizer revision and renderer revision.

Regenerate a deterministic 1% sample independently and require identical canonical records, candidate targets and labels. Verify that two complete dataset assembly passes over the same stored inputs produce identical hashes.

Inspect action balance, menu-size distribution, input-length distribution, family composition, examples per parent and teacher tie frequency.

Reject oversized records without truncation. If more than 5% of eligible sampled records exceed the byte bound, or any mandatory stratum loses over 10% of candidates to formatting or length, stop the production freeze and repair the representation. This prevents silent selection for unusually short or easy observations.

### Later GPU configuration

Prepare the existing Qwen3.5 **0.8B and 2B** configurations on this shared dataset. Prioritize 0.8B first.

Prepare the 4B manifest and retain it as a later expansion. Do not assume all three model sizes can be completed within one $20 compute allocation.

Use the existing configuration's:

- Rank-8 LoRA, alpha 16, dropout 0.05.
- Learning rate 0.0002.
- Effective batch size 32.
- Two complete training epochs.
- BF16 on the later CUDA run.
- Seeds 1101, 1102 and 1103.
- Untuned checkpoint evaluation for each trained size.
- The pinned Transformers backend specified in the current configurations.

This last choice follows the actual job configuration. It differs from the earlier document's preference to begin with Unsloth. Changing the backend should be a separately validated configuration change.

For 3,584 training examples:

\[
3{,}584\times2/32=224
\]

optimizer updates per training seed.

There are 7,168 example exposures per seed and 21,504 exposures per size across three seeds.

At a measured mean length of 1,000 tokens, that would be approximately 21.5 million training tokens per size. At 2,000 tokens it would be 43 million. The maximum sequence-length bound gives about 66.1 million tokens per size before padding and evaluation.

These are workload projections. The actual token-length distribution must be measured before committing to the rental plan.

### CPU go/no-go gate

The rental is eligible for consideration only after all the following pass.

**Dataset and model**

- Required row and parent quotas met.
- No leakage, unsupported labels or unverified continuation behavior.
- Independent regeneration passes.
- Exact model repository and immutable 40-character revision pinned.
- Appropriate checkpoint access and license verified.
- Actual tokenizer behavior checked, including the chat template, single end-of-turn token and representative menu outputs.
- All accepted records fit the intended tokenizer and template.
- Required LoRA target modules are present in the selected model architecture.
- Locked GPU dependency manifest matches the source lockfile.

**Pipeline**

- Existing tiny-model CPU dry run passes.
- Twenty uninterrupted updates exactly match ten updates plus a fresh-process restart plus ten updates, including sampled examples, losses, adapter tensors, optimizer state and decoded actions.
- Dataset collator, supervised target masking and evaluation parsing tests pass.
- Production dataset paths can be consumed by the training and evaluation loaders.
- Clean-tree production freeze and subsequent verification pass for each proposed size.

**Rental controls**

- Local mock launch rehearsal succeeds, including failure recovery, independent watchdog arming before launch, early export and confirmed termination.
- Prior spend and maximum possible new spend are reconciled.
- A fresh at-launch quote, including taxes and fees, fits both the **$20 compute ceiling** and the **$25 all-in monthly ceiling**.
- Startup, checkpoint export, evaluation and teardown are included in reserved minutes.
- The independent termination watchdog has a host expected to remain awake and connected throughout the job.
- No persistent volume is allocated.

Follow [Rented GPU jobs — Freeze before renting](../jobs/README.md#freeze-before-renting) and [the compute budget](scale-and-validation.md#one-month-compute-budget).

The checked-in model identifiers currently contain `TODO-PIN`. A production freeze with these placeholders is a **no-go**. A successful rehearsal manifest does not satisfy the production gate.

### Later rental stop rule

Tonight's allocation is zero GPU dollars and zero paid API calls.

For the eventual rental, use the first ten updates and early export to measure actual useful tokens per second, peak memory, billed setup and checkpoint time.

Project the remaining complete run using measured throughput with a 25% time contingency. Continue only if the measured projection fits the remaining deadline and both spending ceilings. Otherwise export and terminate.

Finish the three 0.8B seeds before considering the 2B configuration, subject to the shared monthly ceiling. Each rental uses the kit's one-configuration contract.

Validation exact match and action validity may select a pipeline checkpoint. Final comparative evidence requires native closed-loop delivery outcomes on sealed parents under the common decision contract.

### CPU cost, stop rule and limits

At four continuations and at most eight valid candidates, the conservative ceiling for selected rows is:

\[
5{,}632\times8\times4=180{,}224
\]

forked terminal continuations, plus behavior runs.

Allow 80 ms of CPU time per fork and approximately one behavior-episode equivalent per selected row:

\[
5{,}632\times33\times0.080/60
=247.8\text{ core-minutes}.
\]

Reserve **500 core-minutes** for selection, reruns, rejection logging, serialization, calibration data, CPU gates and rehearsals.

Stop generation at completed quotas or 100,000 candidate parent indices. Report any shortfall instead of relaxing leakage or formatting requirements.

**Evidence:** Measured local pipeline readiness and a synthetic, simulator-labeled dataset.

**Cannot establish:** Qwen performance, BF16 numerical stability, GPU memory sufficiency, CUDA exact resume, Unsloth correctness, actual rental throughput, flight deployment viability or the usefulness of language models.

---

## 8. Validation and execution measurements

The initial integration session should produce an independent engineering record.

Use release builds and the first 64 integration parents of each available family. Profile identical workloads at 1, 6, 12 and 24 workers, as requested by [Scale and validation — Execution plan](scale-and-validation.md#execution-plan).

For each setting, record three warmed repetitions covering:

- Episodes per second.
- Actual submitted decisions per second.
- Simulated seconds per wall second.
- Single-core CPU time per parent.
- Median and p95 episode wall time.
- Peak resident memory and written bytes.
- Geometry, event processing, policy conversion, inference and scoring time where instrumented.
- Capture-off versus full-trace timing.

Require identical event digests across worker counts, batching, replay and capture settings. For seeded stochastic policies, replay recorded choices and delays when checking engine digest invariance.

Use the fastest stable worker count that leaves room for concurrent builds and the operating system. Begin with 12 physical cores. The 24 logical threads should not be budgeted as 24 independent physical cores.

Start with an 8 GiB experiment working-set target per the documented plan. Measure actual available memory before starting multiple Torch processes.

Keep summary and diagnostic counters for all episodes. Store complete traces only for:

- Acceptance fixtures.
- The first two development parents of each family.
- One success and one failure per headline experiment, chosen in seed order.
- Every hard violation or invariant discrepancy.

Set a 10 GiB detailed-trace ceiling for tonight. Preserve seeds, manifests, hashes and invariant failures before optional captures.

Recompute the execution forecast from measured development costs. The allocation below includes headroom. A throughput shortfall changes what can be completed, never the statistical decision rule.

---

## 9. Threats to validity and required disclosures

| Reviewer concern | Response and remaining limitation |
|---|---|
| **Synthetic scenario distributions** | Publish all distributions, weights, imposed outages and hardware parameters. Results are conditional on them. No population-frequency interpretation is available. |
| **The same team designs the simulator and rules** | Publish the complete tuning grid, fixed policy source, strongest development rule and failed cases. Check performance on withheld combinations. Independent scheduler implementations remain valuable future work. |
| **A weak baseline makes learning look good** | Include resource-aware and age-aware controls with development tuning. Preserve all control results. Compare learning against the strongest frozen rule. |
| **The fixture leaks its answer** | Rotate asset roles, separate deterministic acceptance checks from randomized populations, reserve combined topology/workload families and test hidden-state invariance. |
| **Teacher hindsight** | Fork multiple matched conditional futures from a common local observation and keep privileged scoring separate. Report continuation policy and target uncertainty. The teacher remains simulation-dependent. |
| **Selective demonstration sampling** | Use keyed sampling before outcomes are known, cap examples per parent and publish eligibility and rejection rates. |
| **Different model information** | Audit canonical text/tensor semantics, age-derived estimates, menu order, masks and history. Stop comparisons when equivalence is unproven. |
| **Native versus mock environment** | Require an explicit native backend for scored pilots and scientific results. Retain mock data solely for software tests. |
| **Multiple comparisons** | Freeze aggregate weights, confirmatory contrasts and simultaneous interval families. Mark exploratory subgroup analysis. No post-hoc winner selection. |
| **Seed reuse and pseudoreplication** | Maintain a global parent registry, deterministic namespaces and whole-parent bootstrap. Keep fork, job, satellite and trainer replication distinct. |
| **Training instability** | Publish training-seed spread and individual outcomes. Three seeds are enough for a first signal and insufficient for broad algorithm superiority. |
| **Policy computation cost** | Equal-delay simulation answers decision quality. Host timings and measured resource budgets belong in separate tables. Missing energy evidence remains unavailable. |
| **Thermal and energy assumptions** | Publish energy balances, periodic convergence, baseline and tight cooling cases, and equal-energy sensitivities. A synthetic stress family cannot validate real hardware. |
| **Floor and ceiling effects** | Keep impossible, scarce, ample and uncut conditions separate. Report acceptance, staging and compute diagnostics. No claimed optimization when all policies saturate the same bound. |
| **Numerical inaccuracies** | Verify boundary-time handling, partial transfers, resource conservation and repeated digests. Flag any episode whose feasibility changes within numerical uncertainty. |
| **Incomplete overnight runs** | Freeze complete parent blocks, retain missingness and label incomplete comparisons as pilots. Never retain only successful arms. |

Do not pool the four scientific questions into a global significance claim. The split policy, gap, judgment and mission studies have separate prespecified hypotheses and multiplicity families. Report them separately even when their operational narratives overlap.

---

## 10. Recommended README framing

> Orbital Autonomy Lab studies decentralized spacecraft operations in a deterministic, synthetic mission simulator. Its acceptance fixtures check timing, local information boundaries, resource accounting and ground-receipt scoring. Randomized experiments compare policies on matched parent scenarios under explicitly imposed workloads, outages and hardware assumptions. Reported mission outcomes are simulated. Host throughput and resource measurements describe the machine used for each experiment. The current studies cannot establish real outage frequencies, flight reliability, onboard model feasibility or million-spacecraft endurance. Learned-policy pilots and software rehearsals are identified separately from completed held-out comparisons, and every performance claim is accompanied by its scenario definition, sample size, uncertainty and known limitations.

---

## 11. Prioritized six-hour run order

Budget conservatively against 12 physical cores:

\[
12\times360=4{,}320\text{ physical core-minutes}.
\]

The 24-thread machine has a theoretical 8,640 logical-thread-minutes. Use measured SMT gains as contingency rather than assuming twice the throughput.

### Execution schedule

| Elapsed time | Work | Reserved core-minutes | Completion requirement |
|---|---|---:|---|
| 00:00–00:45 | Integration builds, fixtures, conformance, native parity and throughput | 540 | G0 plus applicable experiment gates |
| 00:45–01:10 | Rule development, freeze \(R^*\), judgment rule development, split evaluation | 250 | Complete rule matrix and frozen teaching policies |
| 01:10–02:00 | Shared demonstration generation, dataset audits and Qwen CPU preparation | 500 | Verified corpus and rental-readiness checklist |
| 02:00–02:35 | Ranker training, ablations and controlled judgment evaluation | 350 | Complete paired judgment matrix |
| 02:35–03:10 | Randomized lost-receipt gap study | 350 | Full 192-cell matrix and exact bands |
| 03:10–04:10 | Nine native RL pilot runs | 720 | Equal interaction budgets or explicit incomplete status |
| 04:10–05:15 | Periodic mission and storage sensitivities | 650 | Warmed paired arms prioritized |
| 05:15–05:45 | Statistical analysis, report, selected traces and independent checks | 240 | Reproducible evidence package |
| 05:45–06:00 | Final contingency | — | No new scientific comparisons |

Total reserved experiment and engineering work is **3,600 physical core-minutes**, leaving 720 core-minutes of theoretical capacity for contention, delays and builds, including the final contingency.

These are scheduling reservations. Move independent eligible experiments forward whenever their prerequisites finish early.

### What to drop first

If measured throughput or merge timing threatens completion, remove work in this order:

1. Optional visual rendering, large captures and extra profiling repetitions.
2. Cold-start mission sensitivities E2 and E3.
3. The mission experiment as a whole if periodic-state or thermal integration is incomplete.
4. Additional RL evaluation diagnostics, followed by unfinished RL pilot runs. Preserve checkpoints and mark the pilot incomplete.
5. Judgment evaluation if native fork reseeding or ablation integrity cannot be demonstrated. Retain a verified dataset if possible.

Protect the complete rule-policy matrix, correct incident statistics, dataset integrity and CPU rental gates. Never save time by relabeling mock results, dropping poor policy episodes, weakening confidence bounds or treating a partial comparison as complete.

### Definition of a successful night

The desired morning deliverable contains:

- A verified native-engine build and conformance record.
- Frozen scenario, parent and policy manifests.
- A complete held-out six-rule comparison with uncertainty and bottleneck accounting.
- A communication-gap report with simultaneous bounds and explicit demonstrated ranges, if the randomized incident implementation passes.
- A shared fork-labeled corpus with independently verified hashes.
- A controlled ranker judgment test with both information ablations, if the native demonstration contract passes.
- Clearly labeled RL pilots and resumable checkpoints.
- A periodically warmed battery study or a precise account of the missing physical capability.
- A CPU-verified GPU rental readiness checklist, including outstanding no-go items.
- Reproducible raw summaries, failure traces and an HTML report.

**No GPU rental and no paid API calls are part of tonight's program.** The later GPU run should begin only after the production dataset, immutable model pins, spend controls and termination rehearsal all pass.

---

## 12. Deviation log

Entries are appended in order. Each names the section it departs from, what was
done instead, why, and whether it was decided before or after the affected
results were seen.

Entries 1 to 57, with the rulings and amendments behind them, are recorded in
[amendments.md](amendments.md). Entries 58 to 75 cover Experiment F and are
recorded in [amendments-experiment-f.md](amendments-experiment-f.md). Those were
written on 14 December 2026. Entries 76 to 186, rulings A to J and the freeze
checklist are in [amendments-before-freeze.md](amendments-before-freeze.md),
written from 15 to 17 December 2026. All precede every registered evaluation.
Tests and development pilots used some registered seeds earlier; entry 185
records each use and what changed in consequence.
