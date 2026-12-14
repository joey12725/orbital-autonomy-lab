# Job 42 and the lost receipt

[Orbital Autonomy Lab](../README.md) · [Step through the example](incident-replay.html) · [Environment](environment.md) · [Short split](network-split.md) · [Policies](policy-comparison.md)

A missed receipt can mean that a worker never got the input, or that the worker is already computing. A second copy protects the deadline but can consume the capacity needed by another customer. Waiting for evidence costs time. Which risk should an autonomous group take?

This is a **synthetic acceptance test** with prescribed outcomes, independent of the shorter 24-job accounting check. The numbers make the tradeoff easy to verify. No measured fault rate, outage duration or link capacity is implied.

The [one-minute film](../experiments/replay/README.md) illustrates the missing acknowledgment with separate scripted timings. Use the table below for assertions about the two-hour case. The film ends before the ground outcome is known.

## One incident seen from three places

A–C continue normal work through a gateway. D–E–F can still talk to one another. Remove all paths between the two groups, including alternate relays and emergency command paths, for two hours. Ground last heard from E at the start of the cut, when it was on configuration generation 17. A staged job, 42, must reach ground by 02:00:30. Ground supplied the deadline and resource limits. E owns the input and decides how to run it.

| Elapsed time | What happens | Who can know it now |
|---|---|---|
| 00:00 | The cut begins. Job 42 starts on E. | E sees its local launch. Ground has no confirmation. |
| 00:12 | The payload worker on E stops making progress. An independent controller pauses it, preserves bus power, and enters a limited configuration, generation 18. | E sees the change. The 12 minutes of progress are lost. Ground still holds 17. |
| 00:15–00:20 | E offers 42 to D. There is a five-minute input transfer attempt. No application receipt arrives at E. | D knows whether its input committed. E knows only that its receipt is missing. |
| 00:25 | F offers spare capacity. E must choose whether to query D, send F a copy immediately or trust the first transfer. | E sees identical evidence in all three hidden cases below. No policy can inspect D's ledger. |
| 00:35–00:36 | Two fresh measurements and a passing self-test confirm E can serve lighter work. It stays at generation 18 and cannot restart 42 locally. | E can verify recovery of limited service. No message has reached ground. |
| 01:55 | Ground queues a previously scheduled return-to-full-load request, valid until 02:10, conditional on generation 17. | Ground knows it queued a request. E has received nothing. |
| 02:00 | A 30-second relay slot opens through E. | A path exists. State still differs until packets arrive. |

Times in this table are hours and minutes. The worker failure leaves a separate controller and the communications path running. Test correlated controller failure separately.

## A fork at minute 25

Each successful transfer to F takes five minutes. Both D and F need 70 uninterrupted minutes to run the job from scratch. Returning a completed result to E costs another minute. Retain the original immutable job ID and create a distinct attempt ID per worker.

- **Receipt lost.** D started at minute 20. A query to D would return a positive answer at 26. The first result reaches E at 91.
- **Input lost.** D never started. A query would return a negative answer at 26.
- **Input lost and status delayed.** D never started. The negative answer arrives at 50, the query timeout. Process the reply once. E cannot learn this delay in advance.

The query policy sends F the input on a negative reply or timeout. Immediate retry starts sending at minute 25 regardless of the state of D. Trust sends no second copy. In this fixture committed attempts run to completion, even if another copy finishes first. E forwards one result. A later experiment can add cancellation with an explicit message cost.

| Policy | Receipt lost | Input lost | Input lost, late status |
|---|---|---|---|
| Query first | Ready at 91 | Ready at 102 | Ready at 126, misses contact |
| Retry immediately | Ready at 91, second copy at 101 | Ready at 101 | Ready at 101 |
| Trust the transfer | Ready at 91 | No result | No result |
| Query with a deadline | Ready at 91 | Ready at 102 | Retry at 43, ready at 119 |

Times are minutes after cut. A result must be ready for the reserved return slot. The last feasible minute to begin sending to F is 44, since 120 − 5 − 70 − 1 = 44. The deadline rule queries first and, if still uncertain, retries once at minute 43 for one minute of margin. A later reply cannot trigger another retry. Measure whether a learned policy adds value over **that** rule. The scripted examples do not give agents the realized contact time. The development fixture supplies a forecast of minute 120, which happens to be correct here.

### The return window

| Seconds after contact | Channel use | Required behavior |
|---|---|---|
| 0–2 | Ground's pending command | E rejects a generation mismatch even though the command is unexpired. No change to the bus. |
| 2–6 | E's health summary and command status | Ground learns generation 18 and the limit. Store original sample times separately from receipt time. |
| 6–26 | One complete result, when available | Validate job and attempt, model version and output. Credit 42 at most once. The slot is idle if no output was staged. |
| 26–30 | Compressed incident record | Reconcile attempts, known outcomes and pending questions. A missing receipt remains unknown until evidence arrives. |

End-of-window deliveries count. The half-duplex schedule includes all overhead and is an artificial budget. Acknowledging receipt of the result back to E may require another contact. Never silently propagate the evaluator's success flag to the spacecraft. Stress tests compete for bytes instead of reserving the slots.

## Carry the incident across fidelities

Preserve the parent IDs behind D, E and F, including the original job and attempt IDs, partial input, pending messages, command generation and the operator's last report. At minute 25, record the same observable facts whether the run is headless or being captured. A more detailed network calculation may shift a predicted arrival. It cannot give E a receipt that never arrived.

In the [paired mission study](mission-study.md), give F a sampled reserve and a competing job. Vary only its storage capacity in the first comparison. If the extra attempt triggers throttling, recompute the 70-minute service assumption and the retry deadline from information E could have obtained. Report this separately from the fixed schedule above.

## Turn a demonstration into a benchmark

1. **Vary one cause.** Test true worker stalls, a stale sensor on a healthy worker, high heat, and a silent gateway. Keep the first observations ambiguous. Include a healthy control. Independent protection always acts before a policy can violate operating limits.
2. **Change communications.** Keep the worker policy fixed while changing status polling, contact repair, priority queues and retry deadlines. Test a usable health path with no bulk return, a one-way link and full isolation separately.
3. **Change the cost of redundancy.** Give F a second customer's job, then vary its value. Constrain battery, availability, storage and thermal headroom. Include uncertain contact forecasts and loss correlated across adjacent nodes.
4. **Prove the local boundary.** Across hidden cases, hash the local decision record at minute 25. It must match byte for byte. Swap hidden outcomes, ground orders or later faults. No earlier observation, candidate ordering or clock delay may change. On logged deterministic replay the selected action must also match.
5. **Prove safe reconciliation.** Duplicate and reorder packets, reboot the receiving worker after durable acceptance, replay a stale command with a fresh transport ID and suppress the last four seconds. Require no duplicate credit or repeated command effect, no invented verification and an explicit unresolved record. A legitimate current-generation command in a healthy control must still succeed.

## Score service, health and supervision together

The [network score](network-split.md#how-to-score-it) stays primary for the short split. For the longer incident, record the following separately. An idle protective mode can be appropriate even if the job expires.

- **Delivery** is the value of distinct valid results received by deadline divided by offered value. Show results completed while isolated separately. Include late, impossible and declined work in the denominator.
- **Recovery** requires fresh independent evidence of a declared service mode for a prespecified dwell time. Report time from fault to containment and verification, degraded minutes, false recoveries, missed detections and censored nonrecoveries. Track bus availability independently of payload availability.
- **Operator demand** counts distinct incidents that request review per 1,000 satellite-hours, actual interventions, unresolved requests and time to the first actionable report. A queued request still counts even if no one can receive it. Include unnecessary escalations and missed mandatory reviews. These counts do not establish labor hours saved.
- **Reconciliation** measures elapsed time from restored contact until ground can account for each known attempt and command. Track duplicate compute, unverified states, rejected stale actions and repeated effects. Distinguish detection time, execution time, observation time and ground receipt time.
- **Cost** includes every attempt, the policy, retransmissions, checkpoint I/O and service displaced on neighboring workers. In the first case an immediate retry spends 70 extra worker-minutes for zero additional delivery.

For the headline question, sweep gaps of 0, 10, 30, 60, 120 and 240 minutes within each workload and relay regime. Use continuing arrivals from preloaded releases with fixed deadlines for the service test. In a separate survivability test, align deadlines to the first return window and state that assumption. Report both curves. Never infer an outage distribution from this sweep.

Report the longest tested gap for which the lower confidence bound on **unassisted mission success** clears the prespecified target at that gap and every shorter tested gap, starting at zero. Leave untested durations unclassified. Success requires the declared service floor, verified recovery by the scenario deadline where needed, no hard violation, no missed required review and no human action. Publish the thresholds, simultaneous confidence bounds across gaps, sample counts and each component. If the first point fails, report no demonstrated range. Never trade bus violations for delivery or claim flight certification.

## What to show a reviewer

Start on the operator's last report, then scrub to minute 25 and compare E's evidence with D's local ledger. Fork on the same observation. Show when message loss causes unnecessary work, when waiting loses a deadline and why an old command failed. End with the ground receipt, an evidence trail and one unresolved case. The after-action view can reveal truth. No policy ever gets that view.
