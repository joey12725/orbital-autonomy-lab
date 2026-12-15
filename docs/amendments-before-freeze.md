# OAL-CPU-01 · Decisions before the evaluation freeze

15 December 2026 · [Registration](preregistration.md) · [Decisions and entries 1–57](amendments.md) · [Experiment F and entries 58–75](amendments-experiment-f.md)

These decisions precede every held-out result. The numerical evidence considered here comes from simulated development episodes and measurements of the development build. A review of parent assignments identified a prospective leak before evaluation. The integrated build passed its general test suite but **is not cleared for evaluation**. The checklist below distinguishes freezing the program from subsequently sealing the corpus and locking the learners.

Append these decisions to §12. Preserve §§1–11 and the earlier records. Letters A–J identify rulings. Experiment letters retain their meanings in the registration. These rulings supersede only the provisions they name. The mission decision in the first record is ruling **4** and amendment **7**. Ruling 5 there concerns incident recovery and remains in force.

## Rulings A–J

### A. The demonstrations for Experiment C

**Ruling.** Train all three treatments on exactly the same 3,584 accepted training decisions from the full frozen F corpus, across all four ordinary strata. Use only its 768 development decisions to select fallback thresholds.

**Claims.** Private demonstrations support development pilots only. A separate stream or a filtered prefix would lose the shared-training comparison. Without the full audited corpus, keep the native judgment evaluation closed.

**Implementation.** Remove private generation and automatic splitting from evaluation. Applying the ordinary split hash alone to 4,096 proposed parents would place 241 assigned to hardware holdout in training and 56 in validation. Enforce F’s whole-parent assignment with hardware precedence, including every variant and descendant. Check the actual loader IDs against the sealed assignment and the scientific evaluation registry. Verify the production profile, full tier, frozen status, ten passes, build binding, hashes and quotas before fitting. Export split-specific inputs so the fitter never opens a combined file containing offline test or hardware examples.

Join by example ID and native decision key, verify the menu, and use the same four-fork candidate means for all views. Keep uniform decision bootstraps and unweighted loss. Fit preprocessing on training alone. Use 27 members in total (three treatments × seeds 2101–2103 × three members), 60 epochs and 18 threshold triples per treatment. Among triples with zero violations across validation seeds and forks, maximize mean share, minimize fallback rate, then minimize `std_max`, `margin_min`, `trouble_max` in order. An empty eligible grid blocks C. Use the age rule for judgment fallback and the base rule for ordinary split fallback, each on the treatment’s projected record. Score validation by equal decision means over the four forks and three training seeds. Hash and lock weights, preprocessing, thresholds, selection tables, training IDs and source hashes before generating any judgment evaluation cell. Resume from that lock. Defer offline test calibration until the separate unsealing in ruling C. Report ten-bin calibration, individual-outcome Brier scores from the four-fork fractions and split-share error.

### B. Freshness leakage check 8

**Ruling.** Check 8 applies. Use the actual `no_fresh` projection from C on the judgment stratum and prove invariance on matched records.

**Claims.** Missing, vacuous or failed evidence blocks F’s production freeze and therefore C. A pass excludes the tested leakage paths. It cannot establish that age is causally isolated in the simulator.

**Implementation.** Inside the sealed builder, pair every accepted judgment row in every split with the opposite age at the same parent, advertised load and actual-load assignment. Regenerate the native release barrier for the audit only. Verify the source row, the changed dates, unchanged advertised content and common menu. Never add a twin to the dataset or move it across splits. Exercise both ages and all load combinations on development fixtures, including a deliberately leaky estimate that must fail.

Recompute estimates after replacing message dates with the nominal 30-second convention, including last-heard, evidence and forecast dates. Both ablations retain only non-advertisement events at the decision instant to prevent history-window leakage. Compare projected records, rendered fields where used, tensors, padding, masks, order, history lengths, derived estimates, assigned delay and projected fallback choices exactly. Verify that full inputs register the manipulation. For `no_msgs`, also pair changed advertised content and remove neighbor-state evidence. Verify separately that changing the hidden actual-load assignment with the same advertisement leaves the full focal record unchanged. Keep the physical menu and revalidation. Use the same projection on every stratum in fitting, validation and inference. Archive pair counts, hashes and discrepancies under seal. Before C evaluation repeat the checks through fitted preprocessing, predictions, decisions and forced fallback on development pairs. This second check cannot substitute for the builder’s check.

### C. Sealing F’s statistics

**Ruling.** Require `oal.f.freeze/3`. Until model lock, release only pass/fail for outcome-dependent gates, together with non-outcome provenance, fixed quotas, integrity status and commitments to the sealed files.

**Claims.** On decisive rows, the rule’s set accuracy equals one minus the rule-out count divided by the decisive count. Premature disclosure forfeits untouched offline evidence for any result-informed revision. A failed rental gate alone leaves a valid full corpus usable for C.

**Implementation.** Lock procedures before assembly. Compute the four baselines and rental tests once. Seal raw gate values, per-split and pooled label statistics, action balance, ties, agreement, outcomes and reconstructible subtotals with the baseline table. Commit to canonical sealed contents with SHA-256 using a private random nonce for small enumerable summaries. Keep raw rows, answer labels and detailed audit logs access-restricted. Apply the same disclosure boundary to both assemblies, dataset reports, console and error output, program reports and rental bundles. Never ship sealed answers to a training process.

Update the builder, verifier, C loader, report, scoring commands, rental manifest, preflight and launch checks together. Refuse old production schemas, changed commitments and invalid bindings. Test that fixtures with different protected counts and identical pass bits reveal no count differences. Before release, record final checkpoints, preprocessing, thresholds, decoding and scoring choices for each planned contender, or record its irrevocable withdrawal. C’s own lock alone does not open F while another contender is pending. Require the lock and explicit logged unsealing for both scoring and baseline display. Verify commitments and publish values with results. Require declared seed sets, reject unexpected or duplicate answers, and count each absent or invalid example–seed answer as a miss blocking primary superiority. Never refill or tune from a gate.

### D. What the judgment study can establish

**Ruling.** Keep the family and register C for exclusion of the five-point advantage only. Retire the affirmative useful-judgment and freshness-mechanism claims for this version.

**Claims.** On 128 development parents even the best realized focal action gained only 3.23 points over `R*age`, and selection on separate future draws gained 2.57. These observations do not bound the held-out population. In advertised-busy cells the second worker at F retains roughly 356 versus 180 seconds of work. The busy top-up arrives 100 microseconds after release. The treatment controls the wait faced by an incoming offer, without matching the entire physical state at release. An age contrast can therefore include a change in subsequent service. The stricter history cuts also remove some local context.

**Implementation.** Keep all 1,024 parents, eight cells, original focal value and weights, six rule slots including `R*age`, and nine learned policies. Use E’s release of job 1 at 450 seconds as the sole intervention, the same four actions and 10 ms delay, the common 120-second delay for later F advertisements and explicit `R*` everywhere else. Trace the physical construction and verify all other matched inputs. Require parity of native candidate forks with direct execution, including applied actions, continuation and scoring. Count 122,880 policy outcomes separately from physical runs. Report plain `R*` outside the 15. Re-score equal values on the same trajectories and report uniform cell weighting separately.

Retain all five §4 contrasts, averaging seeds within parent and cell and both mismatch directions equally. Use two-sided 99% paired intervals for each. **Exclude the registered gain only if the upper endpoint for weighted full minus `R*age` is strictly below +5 points.** Otherwise report “five-point gain not excluded,” even on a large positive estimate. Require exact coverage of every parent, cell, policy and applicable training seed, both valid ablations and an age-capable comparator before issuing even an exclusion. Publish all estimates, violations and §4 diagnostics. Any invalid simulation or broken pairing voids the affected comparison. Describe containment in [−2,+2] only when the whole interval fits. No smaller target, new comparator, subgroup rescue or causal interpretation. A redesigned family requires a new registration and fresh evaluation parents.

### E. A late mission launch

**Ruling.** In a fixed window, reduce E once before its first arm to the largest permitted tier that still fits. With the uncapped plan in G, lateness has no effect.

**Claims.** Omitted arms make their contrasts unavailable. No partial parent set earns a verdict.

**Implementation.** Use the original end time minus actual launch time, the frozen development costs for warm and cold arms, memory-admitted concurrency, serial work and analysis, with 20% time headroom. Search downward from the planned tier through 64 × 12, 64 × six E1, 64 × nominal E1 at 1.00 and 1.25, then omit. Record the calculation and lock the selection. Never reset the clock on resume or shrink after seeing an arm. Invoke the executable `run_e.sh --arms` path under any timeout and pass the same-build development evidence to analysis. A shell function passed directly to `timeout` cannot launch the reduced tiers. A and B remain protected at full size.

### F. Mission duration and eligibility

**Ruling.** Keep the common 24-cycle warm-up, unchanged tolerances and existing tier list. Schedule all 64 × 12 arms if the physical gate passes, even if only finite-duration and cold-start results are available.

**Claims.** A development arm took roughly 10 CPU seconds and 111 MiB with reduced ledger retention. That makes the full matrix affordable. Development has not demonstrated periodic operation under `edf_pull`. A longer warm-up cannot be presumed to remove genuine aperiodicity. A failed development contrast loses its periodic claim permanently for this run. No search over later cycles, favorable phases or stable parents.

**Implementation.** On the final build run precisely `mission_dev` 500000–500007, all 12 arms per parent, at frozen `R*`. Test the six E1 arms independently after carrying all state forward. Record first eligibility from cycle 8. At the same phase in **each** of cycles 22, 23 and 24 require maximum absolute per-node charge change <0.005 of installed capacity, maximum absolute temperature change <0.5 K, absolute aggregate pending-work change <0.01 of one cycle’s offered work, nonincreasing unresolved count and zero bus violations. Lock the following eligibility mask before opening mission evaluation.

| Periodic contrast | Required on every one of the eight development parents |
|---|---|
| Nominal 1.25 minus 1.00 | The two named nominal arms pass |
| Nominal 1.00 minus 0.75 | The two named nominal arms pass |
| Tight minus nominal 1.25–1.00 benefit | Both factors pass in both cooling families |

Require every corresponding arm on all 64 evaluation parents to pass again. Missing evidence blocks the contrast. Keep confidence 1−0.05/3 plus marginal 95% even for one eligible contrast. A storage effect requires adjusted lower bound >0, attenuation adjusted upper bound <0, and a thermal explanation additionally requires observed thermal service loss or throttling. Publish trajectories and all failures. Independently show unconditional 24-cycle differences for complete assigned pairs across all parents with descriptive 95% intervals and a transient-state warning. Keep E2 and E3 nominal cold starts separate. Failed physics, isolation or custody blocks even these diagnostics as service evidence.

### G. Allocation and stopping

**Ruling.** Retire the expired two-hour schedule, its offsets and experiment caps, including D’s one-hour default. Freeze one uncapped, sequential CPU plan in order A, B, F, E, C, D at full allocation, subject to independent entry gates and the F-to-C dependency.

**Claims.** The deadline expired before evaluation. This restores the planned sample sizes without changing a population, hypothesis threshold or multiplicity family. Completion never upgrades an exploratory study or pilot.

**Implementation.** Persist the plan before scoring. Use no outer timeout or implicit trainer deadline. Keep the 20-thread total ceiling including native and math pools, E at most eight workers, and the 5 GiB host reserve plus measured concurrent demand. Record actual workers, peak memory, wall and CPU times, failures and restarts. Preserve the trace budget and violation evidence. Measure C’s fixed serial fit, validation and analysis separately from parallel evaluation. Charge shared labeling once to F. Never divide serial time by worker count or scale fixed work by evaluation parents.

Stop at the fixed matrices, quotas, epochs and decision counts. Retry infrastructure failures at most twice with identical inputs. Preserve genuine policy failures. Only a documented loss of resources independent of outcomes can activate the earlier drop order for **unstarted** work. Record the constraint and use frozen costs before inspecting results. Drop optional work first, then reduce mission arms under ruling E, D to matched blocks 3101–3102 then 3101, C to the first 512 then 256 parents, F to half then quarter quotas, otherwise omit the affected study. Reduced C is a pilot only. F’s half and quarter quotas are 1,792/384/384/256 and 896/192/192/128 respectively. Below quarter is harness only. Reduced F blocks C evaluation. In a bounded contingency reserve three minutes from D’s remaining window for checkpointing and analysis, and do not start training without a positive remainder. Retain every analysis threshold and interval family for a reduced run, with descriptive labels for pilot estimates.

Never reclassify a started matrix by its completed subset. Archive interrupted A/B consecutive 64-parent blocks from the registered start, residual rows and missingness without verdicts. No post-result resizing, seed substitution, model changes or early stopping for effects. Keep unopened results inaccessible to scheduling decisions. Result-informed revisions require fresh namespaces.

### H. Native reinforcement learning

**Ruling.** Run all nine training runs at one million submitted decisions each as a **native-engine pilot**. Keep the §5 descriptive analysis and its caption only for a complete, valid pilot.

**Claims.** Estimates condition on these trained models. Three seeds, no native tuning and one evaluation population cannot establish an algorithm ranking, convergence, persistent memory or equal learning efficiency.

**Implementation.** Calibrate the full path for 20,000 submitted decisions per method on integration parents and discard the weights. Verify exact checkpoint restart before touching the pilot parents, then score frozen `R*` once, then train matched blocks 3101, 3102, 3103 in order. Run Independent Double DQN, IPPO and recurrent IPPO together, two Torch threads each. Keep the equal nine-condition mixture, observation and credit contracts, terminal reward, discount, five-step node chains and per-observation recurrent reset. Refuse other budgets. Stop each run at the first complete 16-episode wave reaching at least 1,000,000 submitted node decisions. Report overshoot. No episode cap or best-checkpoint selection.

Evaluate the initial and final policies greedily with action masks on the same 256 parents (400000–400255), yielding 4,608 learned episodes plus 256 rule episodes. Verify exact parent keys before pairing. Show each seed’s initial and final shares, final minus initial and final minus rule, descriptive paired 95% intervals, seed SD and range, and method summaries averaging seeds within parent first. Report lower tails, proposals versus applied actions, violations, training curves by submitted decision, updates, resource and restart measurements. Refuse missing or mixed build identities across plan, restart, rule, runs and analysis. Unknown cleanliness, dirty or wrong-mode runs, short training or failed restart carry harness status only. A complete matched prefix is an incomplete pilot without the full caption.

### I. Uncut twins in A

**Ruling.** Do not introduce cross-condition twin reuse for this freeze. Keep the existing reuse of an uncut episode as its own twin.

**Claims.** Identical event digests in 216 of 324 development twins do not establish interchangeable inputs, diagnostics or failure records. The time saving no longer justifies changing the execution record.

**Implementation.** Execute each requested cut condition’s twin, keep actual `engine_runs`, simulated time and per-row provenance, and retain one statistical contribution per scheduled control under entry 24. Keep 221,184 scored rows distinct from engine invocations. A future cache would need prospective input identity and complete equivalence proof.

### J. A development screen before considering GPU time

**Ruling.** Run one separate CPU study of deeper placement search using development parents only. **No rental is justified now.**

**Claims.** One-step placement recovered about 2.4 points with separate future draws. The 13.7-point capacity gap ignores timing and information. Two-level hindsight gained 1.30 versus 0.56 points at two minutes on 30 parents and 4.72 versus 3.61 at ten minutes on five. None establishes a five-point gain from local information. Even cross-fitted future draws leave the oracle access to hidden present state.

**Implementation and stop rule.**

1. Use only `split_dev` 10000–10029, all three A families × 2, 10 and 30 minutes, ample return only. Recompute the rule and both depths on the same final build. Reconcile the earlier map’s rule mean of 0.642 with the newer development sweep’s 0.680 by checking resolved manifests, policy and scorer before interpreting gains. Never splice old cells into new rows.
2. The sole decision endpoint is the mean over 30 parents of 100 times the equally weighted nine-cell **whole-episode split share difference from frozen `R*`**. At every eligible D/E/F decision with at least two valid actions, value each candidate by a continuation that itself uses one-step rollout to terminal, with `R*` beyond that inner choice. Keep earlier choices at a simultaneous barrier fixed. Exclude unsafe forks, prefer the rule within 1e−9 then lowest index, and record any empty safe menu as a failed screen.
3. Run two separate selection policies using matched future salts {1,2} and {3,4}. Re-key the **outer continuation itself** before advancing, use only that block for inner planning, and never use the realized future for selection. Average candidate terminal shares within block. Apply the selected action to the untouched scoring trajectory (salt 0) and repeat. Verify replay, salt separation and hard-violation accounting at both levels. The existing hindsight-only nested mode cannot decide this screen.
4. For each block fit one fixed local cue model on its nested candidate gains over the rule. Use the existing regression tree with depth 3, minimum leaf 30, eight quantile cuts, local candidate, candidate-minus-rule and self/job features only. Split sorted parents into the two keyed halves with seed 20261214. Train on one half and replay the other closed-loop, then reverse. Choose the largest strictly positive predicted gain, lowest index on ties, otherwise the rule. No privileged data at inference.
5. Finish the fixed matrix once, with no interim efficacy looks. Report both blocks, the local replays, depth increments and all failures. Use paired 95% percentile intervals over whole parents under §1.4. The intervals for fitted policies are approximate because training folds overlap across predictions. For **each** salt block require an oracle gain ≥5 points with lower bound >0 and a local replay gain with lower bound >0, complete pairing and zero hard violations in scored trajectories. Require both blocks to pass. A slice, block average or hindsight score cannot rescue failure. Stop on failure or incompleteness with no rental recommendation. No deeper search, new parent, feature search or alternative endpoint in this screen.

A pass justifies considering a separately registered rental to investigate whether a learner can recover the demonstrated placement opportunity. It gives no five-point claim for a learner. Require matching decision authority, a frozen CPU comparator, locally available inputs and fresh sealed native evaluation for any delivery study. The proposed Experiment F rental remains limited to offline imitation. All §7, F and G6 gates and separate spending authorization still apply. This CPU program spends zero on GPUs and paid APIs.

## Deviation log · entries 76 onward

Each row is a decision made **before any held-out result**. “Before” in the Class column records that timing for each entry. A = amendment, D = disclosure, R = reduced scope, F = defect correction. † requires verification on the final build and does not certify that a repair has landed.

| # | Section | Registered → implementation and reason | Effect on claims | Class |
|---|---|---|---|---|
| 76 | §§4,7 | Pending a shared corpus, C used private demonstrations and fitted models and thresholds inside the scoring command. Development now uses up to 1,000 integration parents. | Development pilot only. | D · Before |
| 77 | §§1,4,7 | The proposed 4,096-parent evaluation prefix used ordinary hashing alone, crossing hardware assignments. Remove it and require F’s accepted train and development IDs under A. | Prevents training or selection on sealed parents. | F† · Before |
| 78 | §§4,7 | Require a separate immutable learner lock before native evaluation and on resume. Reject an empty safe threshold grid. | No valid lock, no C evaluation. | A† · Before |
| 79 | §§4,7 | C requires sealed full production F. The earlier missing judgment and hardware strata now exist in development, but check 8 remains mandatory. | A rehearsal or missing check leaves C closed. | R · Before |
| 80 | §§4,7 | Use native judgment manifests, one keyed §4 cell per F parent and E’s job 1 release as the focal barrier. Use the age rule there and the base rule elsewhere. | Shared focal population, one sampled cell per demonstration parent. | D · Before |
| 81 | §§1,7 | Bind F production and every runner to the evaluation freeze, three executable hashes and this build’s compiled extension. The package shim could hide a stale module. | Mixed builds invalid. | F† · Before |
| 82 | §§1,4 | Absolute build paths changed the judgment executable hash. Remove checkout dependence and repeat rule freezes. | Fresh checkouts must verify unchanged pins. | F† · Before |
| 83 | §§4,7 | Replace unavailable check 8 with paired native projections and fallback tests under B. | Ten actual passes required. | F† · Before |
| 84 | §7 | Raw gate values and split statistics exposed sealed baselines indirectly. Adopt schema /3 and seal all equivalent disclosures under C. | Pass/fail only until model lock. | F† · Before |
| 85 | §7 | Require explicit prediction seeds, example–seed accounting, logged unsealing and full production proof in rental tooling. | Missing answers block superiority. Rehearsals cannot authorize launch. | F† · Before |
| 86 | §4 | Backlog implemented as access to one of two workers. Work conservation leaves age-dependent residual work on the second worker and a post-release top-up for busy cells. | No isolated age effect. | D · Before |
| 87 | §4 | Keyed feasible E or D alternative, transfer delays and receipt losses leave little measured headroom. Keep the family and original margin under D. | Exclusion only. Affirmative judgment and mechanism claims withdrawn. | R · Before |
| 88 | §4 | Delay later F advertisements 120 seconds in every cell to prevent immediate revelation on defer. | Conditional on delayed updates. | D · Before |
| 89 | §§4,7 | Native judgment forks and a common action cache replace separate Python executions for C. F supplies production demonstrations. | Require direct parity and distinguish policy counts from runs. | D · Before |
| 90 | §4 | Equal-value sensitivity reweights the same realized receipts. | No inference about behavior under changed posted values. | D · Before |
| 91 | §§4,7 | Both ablations retain only current non-advert events because window occupancy leaked dates. | Broader history removal limits attribution. | A · Before |
| 92 | §4 | The age rule fills its base rule’s slot. Show plain `R*` separately for reference. | Fifteen counted policies and five contrasts unchanged. | D · Before |
| 93 | §5 | Check restart before rule evaluation, then run training blocks. Refuse any pilot budget other than one million. | Protects the pilot parents and equal interaction target. | F† · Before |
| 94 | §§1,5 | Refuse missing or mixed build fields. Treat old plans without a clean-tree indicator as harness checks. | No pilot caption for unverifiable runs. | F† · Before |
| 95 | §§5,8,11 | Bounded D used remaining time less three minutes. Remove the implicit 60-minute deadline in uncapped mode under G and H. | Full nine-run target, still pilot only. | A† · Before |
| 96 | §§7,8,11 | Below-quarter F remains harness only. Half and quarter are rehearsals. Require full tier explicitly in C. | No native C run or rental on reduced F. | R · Before |
| 97 | §§6,8,11 | Late E previously kept its tier. Apply E’s downward-only launch calculation in a bounded contingency and execute reduced tiers through the runner. | No selected parent subsets. | F† · Before |
| 98 | §6 | Lower memory and CPU cost permit all 768 arms. Retain the 24-cycle test and lock eligibility per contrast under F. | Failed convergence permits finite-duration and cold-start descriptions only. | A · Before |
| 99 | §§1,6 | Lean retention omitted result retransmission and receipt used for staging. Retain both and compare full diagnostics on a retransmission case. | Equal digests alone cannot validate the funnel. | F† · Before |
| 100 | §§1,3 | Re-evaluate armed retry timers after denial even when no attempt remains unknown. Development event digests changed without changing scored fields. | Verify both cancellation and the feasible minute-43 retry. | F† · Before |
| 101 | §§4,8,11 | Separate fixed serial C work from parallel episode cost to avoid understating time at reduced tiers. | Correct planning only. | F† · Before |
| 102 | §§1,8,11 | Deadline expired before evaluation. Restore full allocations with no wall window under G and retain only failure contingencies. | No outcome-dependent allocation. | A · Before |
| 103 | §§1,2,8 | Decline prospective cross-condition twin caching under I because event digests alone are insufficient. | Execution counts and statistical weights stay distinct. | D · Before |
| 104 | §§1,7,9 | The headroom map and J’s fixed two-level follow-up use development data outside the registered analyses. | Exploratory funding screen only. No spend or delivery verdict. | D · Before |

## Freeze checklist

**Before freezing the commit or opening any evaluation namespace**

- [ ] Finalize publication history and remove private identifiers from files and commit messages before pinning the revision. Archive the unchanged registration, both earlier decisions and this record with explicit hashes. Resolve every applicable † item, including earlier entries, with evidence or mark its scope blocked. Preserve the decisions and the actual implementation record separately.
- [ ] Build from a clean committed tree with locked dependencies, release settings and the private native wheel first on the import path. No dirty override. Hash `oal`, `oal-mission`, `oal-judgment` and the loaded compiled `oal_engine` extension. Remove embedded checkout paths, resolve resources at runtime and reproduce the pinned identity from a second clean location under the same toolchain. Refuse mismatched prebuilt artifacts.
- [ ] Pass the full repository gate, native release conformance and G0 on that build. Preserve pinned golden and power digests. Prove replay, conservation, isolation, worker, capture and batching invariance, including applied choices and delays. Compare lean and full ledgers on a nonvacuous retransmission fixture and a 96-node development arm, including every stage, deadline, diagnostic and trajectory. Separate deliberate semantic fixes from performance changes.
- [ ] Verify the five review repairs on the merged build. Test C partition membership and holdout precedence, portable binary identity, both reduced mission launches through a real timeout, fixed versus scalable C costs, and lean staging parity. Rehearse stale, dirty, missing, tampered and mixed input refusals, interrupted resume, and failure reporting. Ensure the uncapped D invocation reaches the trainer with no deadline.
- [ ] Repeat A’s 30 × 36 × 14 development sweep and complete grid selection with zero-penalty parity, guards, tie rules and 1.34× SD sizing for improvement and noninferiority. Declare underpowered decisions before opening. Freeze the full rule specification and grid evidence. Verify G1, randomized exposure, pairing, impossible floor and attempt-linked staging. Require B and E to load the same rule with no default.
- [ ] Repeat B’s 30 × 192 development matrix under that rule. Pass G2 including all twelve fixtures, matched minute-25 evidence, retry timing after denial, real transfers and hidden causes, command authority, reconciliation, six-component scoring and a positive missed-review case.
- [ ] Refit the age grid on 128 × 8 judgment development cells. Verify zero-penalty parity, a changed remote action at positive penalty, supported base rule, physical histories, native fork parity and both ablations. Commit both rule records and verify byte-identical development replay without editing the frozen tree. Regenerate dependent artifacts after any relevant change.
- [ ] Pass G3 for C and D and G4 for F and C on the actual native backend. Verify D’s full-path calibration and restart on integration parents. Rehearse the entire F-to-C handoff on development data, including check 8, schema /3, split-only loaders, threshold selection, lock and unsealing refusals. Demonstrate absence of protected statistics from every release surface.
- [ ] Pass G5 for E with independent energy and heat balance, tight throttle and recovery, unchanged relays, actual 96-node binding, suppressed alternate paths, custody and cohort checks. Complete the eight-parent test in ruling F and save the eligibility mask and trajectories. A valid all-false mask permits the descriptive run.
- [ ] Verify disjoint expanded registry assignments, including demonstration candidates, RL waves, prior development use and descendants. Archive seed mappings, scenarios, hardware, exogenous hashes, schemas, policies, capture settings, analysis code, machine and measured costs. Commit to deterministic generation rules before opening and bind resolved inputs before each execution.
- [ ] Freeze an evaluation fingerprint, passing gate evidence and immutable full plan in fresh output directories. Require matching bindings for all runners, analyses and resumed shards. G0 failure stops the program. A failed study gate blocks that path and its dependents. Record any unavailable scope before proceeding with independent eligible studies. A passed general suite alone grants no study verdict.

**After the program freeze, before dependent work or release**

- [ ] Enforce A at 1,024 × 216 and B at 640 × 192. Keep A’s 15 adjusted comparisons and B’s two-sided exact 192-cell bands, 627/640 minimum and contiguous walk from zero. For paired bootstrap analyses use 50,000 whole-parent percentile draws with PCG64 20261214 and each study’s original correction. Preserve complete matrices, adverse outcomes, missingness, traces, actual worker counts and timing records in the offline report.
- [ ] Generate F only under the evaluation freeze. Keep index order and the 100,000-index ceiling, hardware precedence, four equal ordinary strata, keyed mixtures, at most four choices per parent and full counts 3,584/768/768/512 with at least 896/192/192/128 distinct parents. Verify `fork-v1/2`, exact salts [1,2,3,4], salt-zero identity, effective stochastic reseeding, matched histories, requested/applied actions and every label. Report deterministic exposure separately. Enforce the 3,008-byte longest-response screen without truncation, ≤5% oversized overall and ≤10% formatting or length loss in each mandatory stratum.
- [ ] Require all ten leakage passes, independent 1% regeneration, identical double assembly, verified split and companion hashes and intact seals. Only then freeze F production, fit and lock C under ruling A, and release C’s 1,024 × 8 × 15 native matrix. Hold offline tests and disclosure until the separate model lock under ruling C. Require E’s eligibility record and D’s restart evidence before their respective evaluations. Apply ruling D’s exclusion rule in every verdict and report. Never promote a private-data run by changing its label.
- [ ] Record G6 separately. Require the four F rental gates (≤5% index-decided, ≤70% largest target type, ≥150 decisive and ≥75 rule-out ordinary test rows), all six machine checks, immutable model and tokenizer pins, license and access, template and 3,072-token fit for every valid response, LoRA and dependency checks, real loaders, masking and parsing, tiny CPU run, exact weighted 20 versus fresh-process 10+10 resume, production verification and launch, export and termination rehearsal. Require an independent watchdog, no persistent volume and a fresh all-in quote within $20 compute and $25 monthly before any later rental. Missing or failed evidence means **no-go**. G6 does not gate the CPU comparisons. **No GPU rental or paid API call is authorized by this freeze.**
