# Service during a network split

[Orbital Autonomy Lab](../README.md) · [Mission study](mission-study.md) · [Worked example](return-window.html) · [Public evidence](public-record.md) · [Environment](environment.md) · [Recovery challenge](lost-receipt.md)

**Which decisions can six satellites make locally to preserve useful work when three of them lose all contact with ground?** First test whether peers can adapt. Then ask whether a learned decision policy improves on ordinary scheduling at the same cost. This is the first acceptance test for the shared engine. The [calculator](return-window.html) gives the expected counts for a controlled case. No policy has earned those results in a mission simulation.

The six labels A–F describe roles in this test. Record the mapping from roles to parent asset IDs before a run. For the fixed case, choose six compute-capable peers and an external relay service. Drawing a new six-node fleet from the [mixed example](../experiments/fleet/mixed.toml) would change the test population.

## The incident

Ground uploads a batch of independent inference requests before the split. Each has an immutable ID, input, model version, deadline, result check and value. The payload model is resident on all six workers. The onboard decision policy is a separate workload. Ground supplies the workload and operating limits. It cannot assign the next worker, see a live fleet queue or override an isolated node.

```text
Normally     Ground ⇄ relay ⇄ A ⇄ B ⇄ C ⇄ D ⇄ E ⇄ F
During cut   Ground ⇄ relay ⇄ A ⇄ B ⇄ C   ×   D ⇄ E ⇄ F
Recovery     D, E or F regains a time-limited relay path to ground
```

The relay is a communications service with a finite queue and a gateway. A–F are compute satellites. A–C keep handling ordinary traffic, including traffic competing for the relay after reconnection. In the simple example the isolated group has a reserved return rate. Remove the reservation in the challenge runs.

1. **Stage inputs.** Before the cut, get the bytes onto the satellites. Record the workload and placement once for all competing policies. No results exist yet. Hide the impending failure and actual reconnection time.
2. **Cut every route.** For the reference case, isolate D–E–F for ten minutes. Suppress other peer, relay, gateway and backup paths across the cut in both directions. Expire or explicitly buffer in-flight packets. No live information can arrive from the other side. Inside the island links still work.
3. **Change the situation after the cut.** Release the staged batch locally and throttle one worker using a fault drawn after placement. Only the affected node senses the change at first. Its neighbors can learn via messages or timeouts. Ground cannot have supplied a correct fault-specific plan.
4. **Trade work.** A worker with spare capacity can request a task from a neighbor. A holder can keep, transfer, defer or decline it. Move the actual input and count its bytes, latency, storage and energy. All nodes can initiate exchanges. No leader election is needed.
5. **Reconnect briefly.** In the reference case the group has 30 seconds to return results. Ground accepts each valid ID once. An old request, a duplicate or an unreturned result earns no extra credit. Reconcile unacknowledged transfers and stale ownership records.
6. **Check the logs.** Show a particular job whose worker changed in response to a post-cut event, trace every message that made that decision possible and locate its receipt on ground. Then compare many paired trials.

These are deliberately severe fault injections. The [proposed Starlink relay network](public-record.md) may make natural total isolation uncommon. Report natural, forced, degraded and fully connected cases separately. A gap in direct ground visibility does not establish a network split.

## A tiny case with a known answer

Use this to catch mistakes in the scoring and message accounting. All numbers are synthetic. The 24 equal-value jobs start at E at time zero. At second 600 record completed jobs first, then open the only permitted ground contact for D–E–F. The deadline is second 630, inclusive.

| Quantity | Value for this check |
|---|---|
| E after the surprise slowdown | One serial worker, 95 s/job |
| D and F | One serial worker each, 60 s/job |
| E to each peer | Independent simultaneous links. Allow 5 s per input, including control messages. Each peer can buffer the next job. |
| Peer to E | Full duplex, 1 s per result. E can compute and communicate concurrently. |
| E through relay to ground | One complete result per second, after overhead. No partial credit. |

E can finish six jobs by second 570. A peer that receives its first input by second 5 can finish nine by second 545 and send the last result back by second 546. No worker can finish another job before second 600. With an equal split, two of E's eight jobs miss the cutoff. With repeated local pulls, a feasible allocation is 9 on D, 6 on E and 9 on F. All 24 can be staged for return. **This is a feasibility calculation. It says nothing about the quality of an untested model.**

For a usable return window of W whole seconds, the calculated on-time counts from the isolated period are `min(6, W)`, `min(22, W)` and `min(24, W)` for no transfers, equal allocation and the feasible allocation respectively. At W = 20 the two peer strategies tie. At W = 6 even the no-transfer baseline ties. A good benchmark needs both compute-limited and link-limited cases. [Change W interactively](return-window.html).

E is a convenient input holder in this accounting check. In scored trials, rotate the input holders, bottleneck, bridge and first returning node independently. Include inputs spread across D, E and F, a broken E link and a case where the return is through D. Otherwise a policy can memorize E's role.

## What an agent can know

| Component | Permitted | Excluded |
|---|---|---|
| Ground | Originate jobs, policies, forecasts and commands over contacts. Receive, validate and acknowledge results. | Out-of-band access, live job placement for the fleet, an always-connected cloud model |
| Compute node | Own clock, estimates, buffers, model inventory, power, thermal state, measured links, dated neighbor advertisements, received messages and locally derivable contact forecasts | Other queues by reference, membership of the true partition, realized fault schedule or perfect forecasts |
| Relay | Carry bytes, queue, drop and acknowledge under declared link rules | Choose who runs a job or publish fleet state |
| Simulator and scorer | Advance time and physics, deliver messages, inject faults, record ground truth and score after the run | Feed global state, rewards, completed-job lists or the best action into an agent |

Shared model weights are fine. Conversation history, inference caches, observations and random streams belong to each node. If one GPU hosts multiple agents, account for queuing and per-node budgets. Model calls take simulated time. A timeout invokes the local fallback. No isolated node can contact a remote model during the operational test. The [hosted comparison](policy-comparison.md) runs separately and cannot establish onboard feasibility.

**Test isolation directly.** Replay a run changing only hidden ground traffic after the cut. With equal local random seeds the isolated action traces must match until a causal message or observable effect arrives. Repeat in reverse. Trace all traffic including control and acknowledgments. An impossible packet or a pre-contact change invalidates the experiment.

### Minimum peer protocol

Advertise bounded, expiring capacity estimates to current neighbors. Use an offer, acceptance, input transfer and receipt with job ID and attempt number. A sender keeps a recoverable copy until receipt. After timeout it can retry. Local leases limit retries, but disconnected peers can still execute duplicates. Record the extra work. Ground deduplicates durable receipts by job ID and checks model version and output. A result stored onboard can be lost before delivery.

For the first trial use deterministic, independently checkable jobs or fixed service traces with checksums. In a trace model the checksum tests protocol integrity only. Before claiming real inference, repeat with a pinned model, fixed inputs, measured service and result sizes, and a declared quality test. If quality varies, hold it fixed or disclose it next to delivery.

## How to score it

Freeze the cohort **J** at the cut. It contains every job scheduled for release during this episode with complete inputs on the isolated side and no finished result at the cut. In the first test each job has value 1. Later use ground-assigned values fixed before execution. Keep dropped, rejected, impossible and expired jobs in the denominator. An empty cohort makes the trial invalid.

**Primary outcome — useful work completed during isolation and returned on time.**

```text
                       sum of values of qualifying distinct job IDs
split delivery share = --------------------------------------------
                                  sum of values in J
```

A qualifying result must come from an attempt started and completed inside the isolated group during the cut, be valid and reach ground by its deadline. Track the attempt ID at receipt. Also report all on-time deliveries from J regardless of completion time, so waiting for reconnection cannot masquerade as autonomy and late recovery is still visible. For different outage lengths compare policies within each length. Use a common observation horizon when comparing recovery over time.

| Diagnostic | What it distinguishes |
|---|---|
| Value finished in isolation, value staged for return, value accepted on time | Compute shortage, lost results and a congested return link |
| Split share minus matched no-transfer share, in percentage points | Benefit of peer reassignment with identical result forwarding |
| Split share minus matched static assignment, and learned minus strongest local rule | Adaptation to surprise and the incremental contribution of learning |
| On-time share relative to a paired uncut run, plus lowest-performing island and 5th percentile | Degradation, starvation and bad tails. Omit the ratio if the uncut case scores zero. |
| Time to first receipt, time to return 90% of outstanding valid value, unrecovered value at horizon | Recovery speed. Count nonrecoveries explicitly. |
| Wasted compute-seconds from duplicates, expired work and discarded partial transfers, plus control bytes per useful result | Cost of retries and gossip. Show raw totals if there are no deliveries. |
| Minimum energy reserve, peak temperature, throttle time, decision p50/p99, timeouts, joules and displaced payload service | Whether autonomy fits onboard under load |

Never trade forbidden communication, duplicate credit or a resource-limit violation for a higher score. Record bad proposals, protective interventions and failed episodes. An invalid evaluation setup must be repaired and rerun. A poor policy stays in the results. A small offline optimization with future information may bound feasibility after the fact. It sends no messages and never acts as a dispatcher.

## Which comparisons would be convincing?

1. **Local execution only.** Permit ordinary result forwarding for every variant. This control prohibits moving jobs.
2. **Static allocation.** Use deterministic hashing or round-robin based on pre-cut knowledge. Include transfer costs.
3. **Local rules.** Test earliest deadline first with neighbor pulls and earliest predicted delivery including input, queue, service and return time. Add a resource-aware rule inspired by [Equinox](https://arxiv.org/abs/2604.19958) with penalties near battery and temperature limits.
4. **Learned policies.** Compare the [Qwen size series, numerical ranker, conventional RL agents and hosted references](policy-comparison.md) under the same local information and candidate rules. Hold routing, messaging and fallback behavior fixed. Remove neighbor messages and then remove freshness fields to test what the model actually uses.

Use the same seeded orbit, arrivals, placement, exogenous fault process and capacity traces across variants. Recompute endogenous queues, loads and temperatures separately. Randomize 2, 10 and 30 minute outages, input-to-result size ratios, stale advertisements, lost receipts, sudden compute derating, asymmetric links, rejoining nodes and competing traffic. Sweep return capacity from scarce to ample. Include an uncut control and a physically impossible return. Both should expose scoring bugs.

Start with an illustrative 30 paired development episodes per condition to estimate variance. Before evaluation, lock the scenario families, strongest baseline, resource budgets and a minimum useful improvement. Size the held-out set from pilot variance. Use paired differences and 95% intervals resampling whole independent scenario seeds, never individual jobs. Report each regime and the predeclared aggregate. Hold out whole geometries, fault combinations and workload families.

**Provisional decision rule.** In the feasible but stressed scenarios, look for at least five percentage points over both local-only and static placement with the lower paired confidence bound above zero and no hard violations. For learning, ask for the same margin over the strongest local rule or convincingly lower cost at matched service. Verify tail behavior on the held-out cases. Freeze these provisional thresholds before scoring held-out trials. If rules saturate the bound, keep the rules and identify what actually constrained service.

## How six spacecraft connect to a million

Use the [same event order and resource accounting](environment.md#the-shared-path) throughout. First embed the six roles in a larger parent with no causal path to unrelated assets. Require the same receipts and attempts. Next add competing traffic and usable bypasses. Keep parent IDs, pending transfers, local histories and policy assignments intact when selecting a [detailed slice](environment.md#how-to-cut-a-slice-without-inventing-an-outage).

The arithmetic fixture deliberately fixes the contact schedule. In orbital trials, a contact needs line of sight, an available terminal, acquisition time and sufficient capacity. A missed direct pass may have a relay bypass. A clipped network can create a false outage.

When comparing worker choice, freeze routing and job ordering. For a communications experiment, freeze the worker rule instead. Compare direct store-and-forward, locally predicted earliest arrival and a queue-aware alternative with expiring neighbor updates. Include a control with the true capacity curve but deliberately stale forecasts. Count failed attempts, control traffic and bytes stranded at link closure. Do not let a route score consult the realized future.

## Connect the split to the mission study

Keep the 24-job arithmetic unchanged as a regression check. In a separate [power experiment](mission-study.md), let a reserve crossing slow a worker or interrupt a transfer. Recompute completion times, usable link capacity and subsequent traffic. Record whether the lost delivery came from an energy limit, a thermal limit, a duplicate, or the return window. A worker that saves energy by offloading its work may still displace a more valuable job elsewhere.

Repeat with a [lost acknowledgment and a stale ground command](lost-receipt.md). The short case isolates worker placement. The longer test adds recovery, authority changes and eventual reconciliation. Keep the scores separate. A controller that wins by completing more jobs but leaves the spacecraft in an unverified state has an unresolved operational failure.
