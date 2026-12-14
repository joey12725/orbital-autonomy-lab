> **Rulings and amendments to protocol OAL-CPU-01 for Experiment F** ([preregistration.md](preregistration.md), sections 4 and 7), made on 14 December 2026 after an independent review of the first integrated build, before any held-out seed was run.
> The deviation entries (58 to 75, continuing [amendments.md](amendments.md)) are being folded into [section 12 of the protocol](preregistration.md#12-deviation-log).
> Code and READMEs cite this file as "the F rulings" or "the Experiment F ruling"; the text below is the author's, unchanged.

# Rulings

OAL-CPU-01 · 14 December 2026 · After simulated development pilots (1,152 A1–A3 rows, provisional `edf_pull`, no judgment or hardware), before corpus freeze, model fitting on this corpus or held-out evaluation. Append these overrides to §12 and retain the original registration.

1. **Adopt `fork-v1/2` with rule preference before bytes.** Putting bytes first would override an outcome-optimal rule on 13.1% of pilot rows. Rule preference first cut index decisions from 82.6% to 1.0% in development. The nominal payload is a genuine cost proxy. Accept that trade, quantify it and relinquish any minimum-traffic claim. C’s three numeric target definitions remain unchanged.
2. **Adopt 4:3:1:4 for F’s A-family draws.** Impossible returns seldom distinguish actions, while uncut decisions often do. Keep both controls. F estimates performance on its own mixture. No requirement ties it to A’s or C’s evaluation population.
3. **Allow 3× decisive training loss only for Qwen.** Either learner could use training labels without leakage, but weighting changes C’s registered objective and amplifies unstable A2 labels. A weighted ranker would be a separate, unregistered exploratory model. Compare training procedures with unequal supervision.
4. **Require decisive-set superiority and protect all-row share.** Uniform choice already attains 86.2% all-row set accuracy in development. A pass supports offline choice quality only. C’s five contrasts and native delivery requirements stand.
5. **Do not rent for delivery evidence on this distribution.** Better labels remove arbitrary disagreements without creating service headroom. Passing the gates permits consideration for imitation research alone.
6. **Keep the incomplete build at development status.** Judgment, hardware and check 8 are missing. Even a complete quarter rehearsal leaves C a pilot. GPU-only gates do not block C with a full audited corpus.
7. **Require end-to-end audit evidence.** Short seed strings collide with ordinary values, grouped digests miss shared descendants and sampled barriers can miss selected decisions. A reproducible hash alone cannot certify eligibility.

# Amended text for section 7 and section 4

These paragraphs supersede only the named provisions. All other gates and earlier amendments remain in force.

Replace §7’s categorical procedure and storage instructions. Retain the local `fork-v1` teacher, revision `fork-v1/2`. Let M be the valid menu of IDs and r the frozen behavior rule’s choice from the pre-decision local record.

1. Remove any candidate with a hard violation in any of four matched forks. Log and reject an empty remainder.
2. Retain mean split shares within 1e−9 of the remaining maximum.
3. Retain maximum mean focal qualifying receipt among survivors.
4. Retain minimum mean executor reserve crossing among survivors. Save these IDs as O, including singleton sets.
5. If r belongs to O, select r.
6. Otherwise minimize nominal input bytes within O, charging the job input size for an offer and zero otherwise.
7. Resolve any remaining tie by lowest menu index.

Store r, O, exclusions, costs, per-salt outcomes, numeric targets and selected ID alongside the canonical record. Record the first step leaving one candidate as the deciding step. Reject abstention targets and allow valid defer. Report the fraction of rows where rule preference adds nominal bytes and the mean excess over the cheapest member of O across all rows. Keep teacher metadata outside model inputs. Bind the teacher revision, both rule specifications, sampler, renderer, numeric companion, labels and audit fields to the freeze.

Replace §4’s behavior instruction and supplement §§4,7. Repeat A’s rule selection and the 128 × 8 age refit per earlier amendment 4. Regenerate every label and fit. Use frozen `R*` for ordinary and hardware decisions and `R*_age` for judgment’s common focal choice only, including r. Explicitly apply `R*` to every other simultaneous and subsequent choice. Never substitute abstention.

| Provision | Binding text |
|---|---|
| Sampling | Before forks, key each A1–A3 parent independently to ample, scarce, impossible, uncut with weights 4, 3, 1, 4 and independently to 2, 10, 30 minutes equiprobably wherever these families occur, including hardware variants. Apply these draw probabilities in every split. Report realized counts. Retain §7 quotas, hardware shift, §4 judgment mixture and whole-parent assignments. Uniform keyed priorities among D/E/F decisions with ≥2 feasible actions, judgment focal only, ≤4 per parent. No filtering by predicted difficulty, outcome selection, tie removal, synthetic noise or extra training salts. |
| Training | All C treatments use identical 3,584 training decisions, uniform decision bootstraps and unweighted four-fork candidate means for receipt, trouble and share. Preserve §4 seeds, architecture, epochs, ablations and projected fallback. Qwen predicts the selected ID. Multiply response-token cross-entropy by 3 on decisive training rows, 1 otherwise. Divide by summed response-token weights per effective batch. Preserve two epochs and 224 updates per seed. No additional resampling. Use unit row weights throughout F development, test and holdout. Preserve C’s §4 evaluation weights. |
| Integrity | Require exact ordered salts [1,2,3,4] per candidate. Verify salt 0 reproduces unsalted continuation under identical actions separately. Prove matched histories, four streams and changed future draws on a stochastic probe. Audit exposure by stratum. Verify each requested/applied pair. Retain documented revalidation failures with actual outcomes. Block unexplained substitutions, join errors and replay mismatches. |
| Leakage | Check individual descendant identities across partitions and distinguish repeated observations from repeated physical states. Allowlist source fields and perturb forbidden metadata including short seeds with the observation fixed. Compare complete prompts, tensors, order and assigned delays at actual selected barriers. Require paired invariance through both ablations and fallbacks. Trace fitted preprocessing, balancing weights and prompt examples to training IDs. Test that changing held-out labels leaves all three unchanged. Validate r, O, label, cost and weight on every row and independently regenerate them on the audit sample. |
| Length and freeze | Screen at 3,008 UTF-8 bytes using the longest valid response to avoid target-dependent selection. Never truncate. Stop freeze above 5% oversized overall or 10% formatting/length loss in any mandatory stratum. For each rental size verify every accepted prompt with every valid response, pinned template and single end token fits 3,072 tokens. Never trim a sealed split. Require production status, all ten checks, matching build and hashes, double assembly, 1% regeneration and weighted 20 versus fresh-process 10+10 exact resume for rental. A successful reassembly of a development manifest cannot pass. |

Add to §7 before the CPU gate. Report development, test and hardware separately, for all rows, decisive rows (O a proper subset of M) and rule-out rows (r outside O). Show row and parent counts, all metrics for each learner, untuned checkpoint and baseline, plus rule agreement. Report fully tied (O=M), index-decided and rule-out rates separately. Among four-salt decisive rows of stochastic parents report how often O differs between salts 1–2 and 3–4, by family. The development A2 flip rate of 24.6% compared two four-salt blocks. The two-salt diagnostic estimates a different quantity.

| Measure | Definition |
|---|---|
| Prediction | Use constrained greedy Qwen and the frozen ranker’s applied choice including fallback. Report free decoding validity separately. Count invalid choices as misses, report failures and withhold superiority if any primary prediction is missing, invalid or incurs a hard violation. |
| Accuracy | Strict means exact selected ID. Set accuracy means membership in O. Average indicators equally over rows. |
| Regrets | Separately for share and focal receipt, average the best step-1 survivor’s four-fork mean for that metric minus the chosen action’s mean. Receipt uses its own maximum irrespective of share. Retain unsafe choices at observed outcomes and flag them separately. Missing choices make regret unavailable. |
| Four baselines | Unweighted training-majority target action type (lexical tie), always `run_local`, r, and exact uniform expectation over M. For constant types choose lowest matching ID, else lowest valid ID. |
| Interval | Average three training seeds within decision, also reporting §1.4 seed summaries. Resample whole test parents with replacement within strata, retaining all paired rows, 50,000 draws, PCG64 20261214. Recompute decisive row means and subtract the highest of four baseline means anew each draw. Use the paired 2.5th and 97.5th percentiles as the 95% interval. Empty decisive denominator precludes a verdict. |

Use the full §4 ranker and each completed Qwen size separately. Only call a prespecified complete model configuration better than the rule **on decisive offline test choices** if its decisive set-accuracy advantage over the best baseline is positive with lower bound strictly above zero and its all-test mean share regret is no greater than the rule’s. Require zero hard violations. This offline criterion neither replaces §1.4’s five-point service threshold nor demonstrates a freshness mechanism. Report marginal results per configuration without winner selection. A failed comparison cannot establish equivalence.

# Deviation log entries 58 onward

W numbers follow the engineer’s list. D disclosure, R reduced scope, A pre-evaluation amendment, F defect correction. † requires merged-build verification.

| # | Section | Registered → implementation and reason | Effect on claims | Class |
|---|---|---|---|---|
| 58 | §§1,7 | W1 fast-forward to `a249aa3` for families and rule. | Refreeze final revision. | D |
| 59 | §§4,7 | W2 judgment and hardware absent, check 8 unavailable. | Harness only. | R |
| 60 | §§1,7 | W3 integration parents for pilot. | Production requires demo stream. | D |
| 61 | §§4,7 | W4 salts 1–4 reserve zero for identity. | Four matched forks. | D |
| 62 | §7 | W5 restrict to island roles D/E/F with ≥2 choices. | Island decisions only. | A† |
| 63 | §7 | W6 pilot drew family-file probabilities because F left regimes open. | Superseded by 71. | D |
| 64 | §7 | W7 actual bytes → nominal offer payload for reproducible cost. | No wire-cost inference. | A† |
| 65 | §7 | W8 implement share equality within 1e−9 of maximum. | Numerical tolerance only. | D |
| 66 | §7 | W9 byte screen pending tokenizer pins. | Token fit unverified. | D |
| 67 | §§4,7 | W10 correct deterministic A3 assertion. Salts changed episode digests in 49.7% of A3 rows through receipt loss. A1 and zero-loss A2/A3 can be deterministic. | Audit actual exposure. | D |
| 68 | §7 | W11 index decided 82.6% under original pilot teacher. | Label imbalance diagnostic. | D |
| 69 | §7 | W12 relative times to three decimals, explicit unbounded duration. | Audit text/tensor precision. | D |
| 70 | §§4,7 | Prefer stratum rule before payload to preserve outcome ties. Store O and r. | Revised imitation target. | A† |
| 71 | §7 | Key 4:3:1:4 to retain informative controls. | F mixture only. | A† |
| 72 | §§4,7 | Triple decisive Qwen training loss to emphasize consequential choices. | C unchanged. | A† |
| 73 | §7 | Add set scoring, comparisons and rental floors given pilot imbalance. | Offline only. | A† |
| 74 | §§4,7 | Repair partial leakage, fork and freeze checks. | Block until verified. | F† |
| 75 | §7 | Screen longest response to prevent outcome-dependent length rejection. | Regenerate before freeze. | A† |

# Go/no-go for the rental

**No-go today.** Retain all §7 and G6 gates, full 5,632 rows, $20 compute and $25 monthly ceilings, zero spend tonight. Require all four additional gates.

| Frozen denominator | Required |
|---|---|
| All 5,632 accepted rows | ≤5% decided at step 7 |
| All 5,632 accepted rows | ≤70% in the largest target action type |
| 768 ordinary test rows | ≥150 decisive |
| Same 768 | ≥75 rule-out |

Lock analysis and training choices first. The builder computes gates once and seals the four-baseline table before training. Release only pass/fail until model lock, then publish the table with results. No refilling, rebalancing or tuning on these gates. A result-informed redesign requires a fresh test namespace. These counts give no precision guarantee.

**Save the rental for a family with consequential, predictable mistakes.** On the simulated development sample, even perfect one-step share choices recover only about 0.0018 share (0.18 percentage points) on average over the rule. This ceiling need not transfer to the final corpus. A rental could compare Qwen and ranker imitation and test whether either recognizes the rule’s mistakes. Closed-loop gains require separate sealed native episodes. For a five-point one-choice service question, first demonstrate at least five points of development oracle headroom against the tuned rule, reproducible across salt blocks, with locally visible cues and enough independent parents to resolve the gain.
