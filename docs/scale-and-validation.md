# Scaling and validating the shared engine

[Orbital Autonomy Lab](../README.md) · [Engine](environment.md) · [Mission study](mission-study.md) · [Local measurement](visibility.html) · [Presenting the evidence](presentation.md)

**Validation plan.** Measurements below apply to individual components. End-to-end speed, accuracy and mission outcomes remain open.

Spend detail where it might change a decision. A more precise trajectory matters if it moves a pass across the last feasible retry time. A more accurate processor model matters if it changes which jobs survive a thermal limit. Test the effect on the outcome before carrying the cost through every run.

## Keep scale separate from fidelity

Measure three effects independently. Increase the population at fixed fidelity and policy to measure scaling. Repeat one parent at increasing fidelity to measure numerical error. Compare policies on the same validated setting to measure decision quality. Repeat with capture enabled to test overhead and verify that the committed event digest stays the same. Time offline rendering separately.

At each size, record which of the six subsystems were exercised, the precision used, the number of detailed agents and the time simulated. A hardware sample, a visibility query and an autonomous mission have different denominators.

## What has been measured on one desktop

The [standalone Rust and CUDA probe](../experiments/visibility/README.md) classified station visibility at 64 instants in three regular circular shells. In the largest synthetic case, 1,000 planes × 1,000 slots, the serial scan, parallel scan and compact intervals agreed, including the CUDA implementations. The [trial data](../experiments/visibility/samples.csv) separate common preparation, GPU-resident timing and transfers back to the host. The CPU can solve this screening problem by itself. An alternative GPU path is worthwhile when it returns intervals that the next step can consume directly.

The [population probe](../experiments/fleet/README.md) also resolved a million hardware records with the same sampler used for small fleets. Its [eclipse outputs](../experiments/fleet/million.csv) count reserve crossings under constant load. The [renderer](../experiments/replay/README.md) separately produced 60 seconds of authored footage in 50.26 seconds at 3840 × 1920 with cached maps. The rendering budget and the simulated time interval are independent.

The next measurement should be **seconds of simulated service per wall second at a fixed error tolerance**, including contact refinement, contention, decisions and scoring. A thousandfold improvement in an inexpensive predicate might have no measurable impact there. No million-agent run has been performed.

## Execution plan

1. **Get a trustworthy answer at six nodes.** Run the [split](network-split.md) and [recovery](lost-receipt.md) as CPU-only deterministic tests. Use one Rust event queue per independent episode. Run different seeds concurrently before parallelizing a single world. Require the same event digest with one and many workers. Start at 12 physical cores and profile 1, 6, 12 and 24 workers.
2. **Find when the approximation fails.** Run complete 24- and 96-node worlds and their slices using the same disturbances. Apply the [slice acceptance tests](environment.md#how-to-cut-a-slice-without-inventing-an-outage). Preserve the effect of external queues. Expand the slice when its actions shift congestion. Include clear-sky controls and working relay bypasses.
3. **Increase population without changing the rules.** At 10k, 100k and eventually 1M, build a rolling horizon of potential contact changes. Group regular slots by plane, keep exceptions in spatial bins and search adjacent regions conservatively. Include cross-plane encounters, polar convergence and the orbit seam. Refine only candidates that survive cheap bounds. The ground visibility shortcut does not solve peer discovery. Check a subset against exhaustive pairs. Keep potential links separate from terminals actually assigned.
4. **Validate the neighborhood before testing a policy.** Start before the incident, including queue warmup, pending acknowledgments and battery state. Refine the affected subsystem while keeping the same agents. Once that comparison passes, hold fidelity fixed and test one learned node among rule-based neighbors, then the whole affected group. Batch the same model across independent episodes with isolated memories. Account for a separate onboard cost for every simulated decision. GPU batching on the desktop must never reduce the simulated latency charged to an individual spacecraft.
5. **Measure again under load.** Split wall time into geometry, events, routing, policy conversion, inference, logging and scoring. Publish median and slow runs, maximum resident memory, peak VRAM, bytes written and number of full-detail agents. Repeat once with all replay output disabled. Include startup for an end-user run. Use warmed repetitions for algorithm choices.

### Memory and throughput

The test machine has a 12-core Ryzen 9 7900X, about 30.5 GiB of usable physical RAM and a GeForce RTX 3080 reporting 9.67 GiB to CUDA. At inspection about 15 GiB RAM and 8.35 GiB device memory were available. Recheck before each run. Begin with an 8 GiB host and 6 GiB GPU working budget. Expand on an idle desktop after observing peak usage, page faults and swap. The operating system and display still need headroom.

A proposed packed allocation at one million nodes is 256 MB for 256-byte node records, 128 MB for four million directed 32-byte neighbor entries, and 256 MB for eight million 32-byte future events. That is **640 MB of array payload** before queues, candidate generation, policy state, indices, alignment, history and runtime overhead. Track actual sizes. Store payload size and content ID, generate bytes only for specific validation tests. Keep model weights shared and memory private. Bound pending work with explicit admission or drops. Never silently truncate a queue to make a test fit.

Keep hot fields in contiguous arrays. Use dense integer IDs, immutable shared profiles and sparse mailboxes. Integrate power, thermal and resource state between changes, inserting threshold events. Use local heaps until profiling demonstrates a scheduling bottleneck. Prefer batched Rust/Python arrays over a Python callback per satellite. Use the GPU for model training and large regular batches. Measure transfers and CPU contention. Keep the CPU implementation as the reference.

At one million nodes, recording only three 64-bit coordinates every second would write **86.4 GB per simulated hour** before timestamps. Regenerate display positions from orbit segments, save narrow event records and stream aggregate counters. Impose a per-run disk limit, retaining seeds, manifests and violations before optional detail.

## How to earn realism

| Decision | Fast representation | Independent challenge and evidence |
|---|---|---|
| Is a contact possible? | Synthetic circular elements, Earth rotation, secular J2 drift and bounded search | Use [Brahe](https://github.com/duncaneddy/brahe) with explicit epoch, Earth orientation, units and frame conventions. Compare rise, set and eclipse times with matched [Orekit event detection](https://test.orekit.org/site-orekit-tutorials-13.0/tutorials/propagation.html). Test grazing passes and convergence when step size is halved. |
| Will it remain possible? | Separate estimated state and truth, age and forecast error | Perturb clock, drag, attitude constraints and station masks. Recompute contacts when motion changes. Use [CelesTrak GP data](https://celestrak.org/NORAD/documentation/gp-data-formats.php) with SGP4 as an independent population exercise. A public catalog supplies a test case, not truth for a hypothetical shell. |
| Can the job arrive? | Finite terminal scheduling and byte queues with acquisition, interruption and propagation delay | Reproduce a few bottlenecks in a packet model such as [Hypatia with ns-3](https://github.com/snkas/hypatia). Compare delivery time, queue tails, losses and expiry under the same contact plan. Distinguish a command path from a bulk return path. |
| Can the processor finish? | Empirical service curves indexed by input, output, batch and concurrent control activity | Run a real small inference workload while the policy is idle and again while it competes for the device. Fit on one set of traces and report residuals on another. Treat flight hardware as a sensitivity sweep. |
| Will the bus and payload stay available? | Separate reserves, eclipse, solar incidence, heat storage and radiator rejection | Verify Wh and joule balances. Test cold start, eclipse, saturated storage, stuck sensors, delayed readings and correlated worker resets. Use [NASA thermal guidance](https://www.nasa.gov/smallsat-institute/sst-soa/thermal-control/) for model structure. Publish every assumed parameter range. |
| Has service recovered? | Versioned actions, independent telemetry, self-tests and timeouts | Replay a held-out telemetry segment for detection, then test interventions in synthetic worlds with known counterfactuals. Require evidence of useful output after recovery. A receipt alone cannot prove a fault cleared. |

**Validation rule.** On small matched worlds require no missed feasible bypasses and no new physical or authority violations. For each accepted link, propagate the measured boundary-time error through the byte budget. If that uncertainty can reverse success, refine both endpoints or flag the episode as sensitive. Keep the original paired delivery and ranking tests. Report rejected slices. Never infer an outage rate from forced faults.

## One-month compute budget

These planning figures were recorded on 14 December 2026. Recheck availability and rates before allocating resources. No remote allocation is needed to reproduce the local component checks.

1. **Local first.** Run geometry, all baseline sweeps, Double DQN, recurrent IPPO, the numerical ranker and Qwen3.5 0.8B / 2B pilots here. [Unsloth estimates](https://unsloth.ai/docs/models/qwen3.5/fine-tune) about 3, 5, 10 and 22 GB for BF16 LoRA at 0.8B, 2B, 4B and 9B. Measure actual peaks with the chosen sequence lengths. Start with short structured observations, length bucketing, a small microbatch, gradient accumulation and checkpointing as needed. Train and render at different times. The 4B run is a natural first remote job.
2. **Prepare the job locally.** Freeze the dataset, evaluation cases and training configuration. Test a short training run, checkpoint export and restart, including optimizer state, random streams and data position. Profile sequence packing, batching, precision and host-to-device transfers. Keep 9B optional until the smaller models justify it.
3. **Use Lambda for remaining GPU needs.** Rent one GPU only for a measured local bottleneck. Start with the 48 GB A6000 for the 4B run if needed. Measure useful training tokens or completed evaluations per dollar in a short pilot before extending it. Count the pilot, setup and export against the same budget. At [listed single-GPU rates](https://lambda.com/instances), 18 hours of A6000 at $1.09/h cost $19.62, or 10 hours of A100 40 GB at $1.99/h cost $19.90 before tax. These are alternative ceilings. The A100 needs roughly 1.83× the useful throughput for equal compute cost if both fit and setup is equal.
4. **Hard limit of $25 total including all charges.** Requote at launch. Subtract previous spend, tax, startup, teardown and any other fees. Reduce runtime to stay below both the all-in limit and a $20 compute ceiling. Require a tested external termination timer independent of the training process, early artifact export and termination confirmation. Skip rental if those controls are unavailable. [Lambda bills running instances by the minute until termination](https://docs.lambda.ai/public-cloud/billing/), including idle time. Avoid persistent volumes. No model API charges are assumed in this plan.

**Colab is optional.** Budget zero compute units. No experiment depends on them.

The population checks, visibility timings and cinematic exports used local hardware. No remote training, rental or paid inference contributed to these results.
