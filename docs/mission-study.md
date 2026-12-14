# From battery capacity to unassisted service

[Orbital Autonomy Lab](../README.md) · [Engine](environment.md) · [Validation](scale-and-validation.md) · [Policy comparison](policy-comparison.md)

**Does extra storage keep useful work moving during an outage, or does it move the bottleneck to heat rejection or the return link?** This is the first study that ties all six subsystems together. Today the [population sampler](../experiments/fleet/README.md) supplies the hardware and a simple energy check. The operational outcomes below require the integrated simulator.

## Establish the population

Start with the [editable example](../experiments/fleet/mixed.toml). It assigns compute and relay classes in a 7 to 3 ratio. Each hardware characteristic can be fixed, sampled uniformly or drawn from a bounded normal distribution. Hold the input file, generator revision, type order and seed fixed. A satellite's asset ID identifies the same hardware in a survey, a detailed run and a replay.

The [existing calculation](battery.html) compares 75%, 100% and 125% of each sampled battery capacity over 30 minutes of darkness at constant demand. All units start at 90% of their respective capacities. A larger battery therefore starts with more stored energy. Repeat with equal starting kWh where feasible to separate extra initial charge from storage headroom. The current calculator implements the fixed-fraction case only.

## Design a paired run

For every independent parent seed, save the following records. These describe the target experiment. Only the hardware and constant-load calculation are accepted by the current TOML reader.

| Record | Keep with each run |
|---|---|
| Parent fleet | Generator revision, source hash, seed, class counts, resolved characteristics, asset and orbital slot IDs |
| Scenario | Epoch, initial conditions, jobs and deadlines, station availability, fault process, permissions and the single intervention being tested |
| Fidelity | Per-subsystem error limits, regions refined, checkpoint and boundary conditions |
| Policy | Decision owner, observation schema, version, local memory rules, latency, resource charges and fallback |
| Capture | Recorded event range, perspective, trace digest, rendering instructions and any redactions |

Sample hardware once. Apply the battery multiplier to the same IDs. Keep geometry, job releases, outside disturbances, operating rules and initial charge convention matched. Start before the intervention and recompute the rest of the episode. An old transfer schedule or a saved action from a different observation would erase the effect being tested.

## Follow one consequence

1. **Orbital mechanics** determines eclipse entry, illumination and candidate contact windows. A change in estimated position can shift a forecast without changing the true orbit.
2. **Power** accounts for bus, payload, radio and decision loads. Record the first reserve crossing, including one that happens during a transfer.
3. **Thermal behavior** determines whether a worker with spare energy can sustain the requested load. Record a thermal limit separately from a power limit.
4. **Compute** updates completed work, remaining attempts and the next feasible finish time. Preserve partial progress according to the declared checkpoint rules.
5. **Communications** resolves reserved terminals, transferred bytes, incomplete inputs and competing return traffic. A visible gateway can still be unusable.
6. **Operations** checks the authority to retry, selects a worker using dated evidence and verifies recovery. Ground may learn what happened much later.

These are dependencies in one event stream. They can feed back on each other. For instance, a retry draws more power, adds heat and delays other traffic. The [24-job test](network-split.md#a-tiny-case-with-a-known-answer) and [lost receipt](lost-receipt.md) supply fixed checks before these interactions are enabled.

## Separate the comparisons

| Question | Vary | Control |
|---|---|---|
| Does battery capacity help? | Storage in kWh | Generation, peak discharge, other hardware, placement and policy |
| Is the power supply the limit? | Solar generation in kW or peak discharge in kW, one at a time | Storage and the other power limits. Include sunlight for the generation trial |
| Does heterogeneity matter? | Spread within a class or placement of the same low-reserve units | Class counts and total resources. Use the same resolved units for a placement test |
| Is more intelligence useful? | One local decision policy | Matched populations and information at each decision, with costs charged per node |
| Can a slice support the claim? | Region and numerical resolution | Parent identity, external traffic, active policies and the scoring rule |

The most informative placement test keeps total capacity constant. Compare weak units spread across orbital planes with those same units concentrated behind a shared relay. A full fleet may have ample spare energy while an isolated neighborhood cannot reach it.

## Decide what the result means

Use the [split delivery share](network-split.md#how-to-score-it) for the initial placement test. For endurance, fix the minimum service level, recovery requirements, risk limits and confidence target before evaluation. Compare the [tested contact gaps](lost-receipt.md#score-service-health-and-supervision-together) within each workload. Report the least costly eligible local policy that meets the target and identify the first failing condition. If none qualifies, report that directly.

Report per-class and fleet outcomes, including displaced work, reserve crossings, thermal throttling, duplicate attempts, operator interventions and late results. Estimate uncertainty across independent parent seeds. A million correlated spacecraft in one scenario do not supply a million independent trials.

Inspect one success and one failure through the [same capture workflow](presentation.md). Re-rendering may change the perspective. A changed decision starts a new simulation branch with a new outcome record.
