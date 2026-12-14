# One event loop from six spacecraft to a fleet

[Orbital Autonomy Lab](../README.md) · [Mission study](mission-study.md) · [Population](../experiments/fleet/README.md) · [Network split](network-split.md) · [Recovery challenge](lost-receipt.md) · [Policies](policy-comparison.md)

**Architecture specification.** The population library runs today. This document defines the common Rust engine that will connect the existing components.

The same Rust event loop owns causality at every scale. A **parent fleet** is the complete generated population for a scenario. A **slice** selects an interval and assets from that parent, retaining everything outside the selection that can affect it. The [population library](../experiments/fleet/src/lib.rs) resolves individual hardware by parent configuration and asset ID. Its current charge, temperature, inbox and commitments belong to the simulated world. Python handles experiment design, training, inference and analysis. Visual clients read recorded state. A fast rule and an expensive model can occupy the **same decision point**.

**A change in population size alone must never select a different algorithm, policy, timestep or set of physical laws.** A million-node run may be slow. It should remain possible to run the exact same choices on six nodes to debug it. A benchmark can adopt an explicitly named accuracy budget and log every approximation it chooses.

## What defines a run

The mission specifies initial conditions, jobs, faults, external contacts and operating limits. Within that mission, vary **population**, **fidelity**, **policy** and **capture** independently. Assign each a version and a digest. The [paired study](mission-study.md#design-a-paired-run) describes how to compare runs without changing two inputs by accident.

- A **different fleet** changes the population. Reading six IDs from an existing fleet leaves their physical characteristics intact.
- A **refinement** spends more computation to resolve the same process. A switch that removes a physical constraint defines a new scenario.
- A **policy change** gives a different decision maker the same observation and action contract. All resulting state changes must be recomputed.
- A **capture change** selects recorded detail. Playback may change time scale, camera or perspective. A counterfactual action requires a new branch of the simulation.

## The shared path

1. Load the resolved parent, initial state and scenario. Load the selected local policies, observation permissions, numerical accuracy plan and capture request. The renderer cannot enter the simulation dependency graph.
2. Each asset or link predicts its next discontinuity or threshold. Advance to the first scheduled event or conservative crossing bound. Integrate **all** active loads up to that instant. A queued transmission, a policy evaluation and a payload job can all draw power at once.
3. Commit each change once in the common event order below. An activity claims time, capacity and resources, then reports progress, completion or interruption. Energy, heat, bytes, attempts and authority checks belong to this same path. A batch implementation may combine independent updates while preserving their observable order.
4. Invalidate dependent predictions whenever the inputs change. For example, a power limit may slow compute, move its completion past a pass, free a terminal and change a peer's queue. Superseded events carry stale versions and cannot complete a job twice. Iterate simultaneous consequences to a stable state or report an invalid zero-time cycle.
5. Deliver only dated observations and actual messages to decision makers. Record accepted decisions, their effects and independent verification. A passive observer receives the same committed events whether it writes a digest, an operator view or a film export.

For an eclipse experiment, the first interesting event may be a battery hitting reserve **halfway through a transfer**. Both coarse and refined runs must retain bytes already sent, cancel outdated forecasts and follow the same rules for incomplete transfers and retries. Compare the eventual ground receipt in both runs. That is a better test of shared logic than matching a position at one instant.

## Configure accuracy by subsystem

These are intended controls for the engine. The runnable [TOML example](../experiments/fleet/mixed.toml) implements a smaller hardware sampler and energy check today.

| Subsystem | Scenario and hardware choices | Lower cost → more detail | Always enforced |
|---|---|---|---|
| Orbital mechanics | Epoch, shells, phasing, ephemeris error, mass, drag, attitude | Bounded orbital segments → refined propagation near contact and eclipse boundaries | State continuity, dated estimates and invalidation after motion changes |
| Communications | Peer limits, radios, acquisition, masks, duplex, bandwidth, loss, storage | Transfer progress between rate changes → frames, queues and retransmissions | Terminal exclusivity, finite bytes, delay, expiry and explicit receipt |
| Power | Solar array kW, storage kWh, discharge kW, efficiencies, initial charge, reserves | Interval energy balance → changing illumination and battery curves | Cumulative energy, power caps, load shedding and reserve crossings |
| Thermal | Heat capacity, external flux, radiator area, conductance, thresholds | One heat store → coupled bus, processor and radiator temperatures | Heat accounting, throttling and recovery hysteresis |
| Compute | Workers, model versions, memory, service curves, checkpoint and policy costs | Progress between service changes → measured batches and contention | Capacity, progress, restart semantics and resource costs |
| Operations | Telemetry sampling, message age, response limits, escalation, roles, local policy | Timed procedures → detailed instrument, diagnosis and verification events | Local knowledge, authority, command generations and verification |

Distinguish **turning off a feature** from **approximating it**. Disabling a radio, making a battery unlimited or removing thermal constraints changes the scenario. Record a separate experimental treatment. Disabling rendering or detailed logging must have zero physical effect. A conservative shortcut can skip thermal integration only while a bound certifies that no relevant limit or observation can change, and must reconstruct the accumulated heat before the next read. A relay-only profile can have no compute worker. It still runs the same bus, link and command rules.

### Refining one neighborhood

Keep the same node IDs and state. Apply accuracy changes at a synchronized event boundary. Resolve outstanding resource debits and preserve pending messages, timeouts, stochastic process IDs and future commitments. Do not synthesize a detailed internal history from a coarse average. If a new calculation needs unavailable history, restore an earlier checkpoint and warm up the affected region, including contending neighbors. Without a sufficient checkpoint, rerun from the start. Coarsen only after fine state can be summarized without losing unresolved effects.

Promote a calculation when plausible error spans a decision threshold. For example, if the arrival range is 118–121 minutes and the window closes at 120, refine the link and the worker. If both bounds miss, further precision may have no value for that choice. A shared link has one owner and one transfer record, even if its two endpoints request different detail. Resolve it to the stricter requirement. Trigger refinement from information available to the numerical solver. Never expose the reason for refinement or its wall time to a policy.

**Regression checks.** Verify identical state and event digests under changes in rendering, batching or worker count at fixed fidelity. Compare physics refinements with tolerances and publish decisions that flip. Place the six-node fixture in a larger parent with unrelated background nodes. The local trace must match when no physical or informational path connects them. Add one competing relay and require an observable effect when it consumes scarce capacity. Repeat a refinement during a partial transfer and compare with a fully detailed reference.

## What a decision means

A satellite can see the resources and estimates on its own bus, the state of its payload, dated instructions, and messages it actually received. It can predict a future opportunity from old information and be wrong. No prompt, action mask, task ID or reward may reveal the hidden fault label, a peer's actual capacity, the world's event queue or when ground really returns.

| Boundary | Contract |
|---|---|
| Scenario → Rust | Versioned manifest, epoch, clock units, random seeds, asset profiles, scheduled opportunities, workloads, fault process and authority limits. Keep interventions in a private section. |
| Rust → one policy | Node-local decision ID, observation time, decision deadline, typed observations with age and provenance, eligible candidate IDs and the recent local event history. |
| Policy → Rust | Decision ID, candidate ID or abstention, optional confidence and references to observed evidence. The engine measures or assigns delay. Text cannot issue arbitrary commands. |
| Command executor → device model | Recheck authority, age, state generation, resource margins and outstanding attempts. Record rejection, acceptance, start, completion and independently verified effect separately. |
| Rust → evaluator | Append-only events with causes, observed time, receipt time, actor, version, bytes, resource deltas and outcome. Truth, operator records and policy input are separate projections. |

For a concrete decision, E can observe that it sent task 42 to D and has no receipt. Its menu can include query D, wait, or offer a second copy to F if permitted. D starting work cannot silently remove the third option from E's menu. A stale action may become invalid between inference and application.

Expose reset, advance to the next decision or terminal state, submit, snapshot and restore. Use a batch boundary for Python inference across independent episodes. Within one world, expose simultaneous observations from the same pre-action state. Apply explicit local resource arbitration on contention. No model sees another model's answer before the corresponding message arrives.

Use integer time and stable tie ordering. Resolve transfers and work finishing at a boundary before closing their old intervals, then apply faults and state changes, deliver due messages, recheck commands and expose decisions. No new work enters a closed interval. Give randomness separate streams by process, asset and event identity so one retry cannot resample the weather. Record model responses, delays and timeouts to reproduce a trace even when a backend is nondeterministic. A fork can reuse a response only if its full observation and policy version still match.

## Example configurations

These combinations illustrate uses of the same engine. Each row is a research choice. A six-node run can use the survey settings, and a fleet survey can refine only the radio links near an uncertain pass. None of these choices is selected automatically by fleet size.

| Experiment | Choices for this run | What it can answer |
|---|---|---|
| Accounting fixture | Fixed six-node schedule, exact service durations, complete packet and attempt histories | Are receipts, expiration, isolation and scoring correct? |
| Fleet survey | Earth geometry, finite terminals, gateway schedules, batched independent work, local rules, bounded energy and thermal updates | Where do handoffs, congestion and loss of reachable service occur under specific assumptions? |
| Local episode | Detailed queues, attempts, clocks, sensors, workload placement, power, cooling and local policies for the selected neighborhood | Which decisions change the outcome, and at what cost? |
| Hardware replay | Same isolated observations sent to one measured inference host under concurrent payload load | Do latency, memory and power assumptions survive contention? |

A million is a **population target** for a synthetic fleet, never a requirement to instantiate a million language models. First run 6, 24 and 96 nodes in full detail. Increase survey size in measured steps, publishing peak memory, simulated hours per wall hour, contact-generation time, and host specification. Separate propagation, packet simulation and model time. Do not claim scale from linear extrapolation.

At one million nodes there are 499,999,500,000 unordered pairs. Index nearby orbital planes and positions and refine possible contacts over time. Validate candidates against exhaustive small runs. A million nodes with four active peers each would have at most two million simultaneous undirected links under that **assumed** degree cap. This bound says nothing about how many candidates need screening.

### How to cut a slice without inventing an outage

1. Generate parents across plane counts, phasing, gateway availability, load and mixed hardware. Begin at 560 km / 30° and 575 km / 97.7° from the [published bands](public-record.md). Include rotation, oblateness, eclipse geometry and local solar time. Treat the number of planes and occupants as uncertain.
2. Choose windows **before** model evaluation. Sample ordinary traffic proportionally and keep a separate stress set for handoffs, stale orbit estimates, crowded gateways, long command gaps, eclipse and faults. Record inclusion probabilities, incident family and parent seed. Hold out entire parents across train and test.
3. Start from a job, decision and deadline. Inspect time-ordered paths backward for earlier messages that could affect the decision, then forward for deliveries and alternate gateways. Include all resources that can contend for those paths. Warm up the queues, battery, local histories, pending packets and reservations from a pre-incident snapshot.
4. Keep the surrounding world active at the lowest validated resolution. Boundary links carry dated offers, finite service, contention and outside traffic in both directions. A fixed trace works only if changed decisions cannot materially change the exterior. When a diversion changes an outside queue or route, recompute the affected neighbor or expand the detailed area. Never treat the cut edge as free storage or a dead end.
5. Hold policy assignments fixed while validating a slice. In a separate policy experiment, replace one local rule, then a cluster, then every participant in a small episode. Report these separately. An expensive model at one node cannot establish how it behaves against copies of itself across the fleet.
6. On fleets small enough to simulate in full, compare both runs for alternate routes, earliest possible receipt, queue delays, delivery, fault outcomes and policy ranking. For a fixed scripted comparison, provisionally require zero false partitions, no reversal of an otherwise decisive ranking, and a paired delivery difference within ±2 percentage points including uncertainty. Expand or reject biased slices. Report exclusions.

Only frequency-weighted samples from a specified parent support fleet-rate estimates. A forced two-hour gap answers a resilience question. It cannot estimate how often a particular operator loses contact.

## Ground, network and device models

**Contacts.** Distinguish geometric visibility, scheduled use, acquisition, usable bytes and confirmed receipt. Model a relay and a gateway as separate resources. Send jobs, receipts, forecasts, telemetry and commands over explicit queues. Each hop pays acquisition as needed, propagation, serialization, queue delay, retries and finite storage. Declare whether transfers can resume. An emergency control path never carries customer output. Schedule ground contacts using only received state, forecasts, station calendars and mission priorities. A local node learns of a rebooking only when the update arrives.

**Power and heat.** Track bus reserves independently from the payload. Integrate harvested energy less bus, payload, autonomy and link loads over each interval. Use thermal capacitance, absorbed external heat, internal dissipation and radiator rejection for a first-order temperature model. Schedule threshold crossings between discrete events. Know which heat and power limits are synthetic, and sweep them. An independent local controller can shed payload load when a model stalls. Include a test that disables the model's own worker.

**Operations.** Separate external task intent, spacecraft authority and payload execution. Ground supplies approved procedure versions and resources. A payload request cannot change a bus limit. Peers can advertise capacity, accept work or decline. They cannot command each other's spacecraft. Recovery procedures define entry conditions, expiry, expected evidence, timeouts, retries and a safe fallback. Keep the operator's last observation visibly dated. Unknown health is a legitimate status.

**Integration test.** Give two synthetic bus types different names, units and packet layouts for the same observation. Decode both into the same typed record and test delayed, missing and out-of-order samples. A useful external validation is a simulator-only adapter into [OpenC3 COSMOS](https://docs.openc3.com/docs/configuration/telemetry) with separate sample and receipt timestamps. For independent trajectory checks, compare [Brahe's Rust and Python interfaces](https://github.com/duncaneddy/brahe) against an independent propagation reference such as [Orekit](https://test.orekit.org/site-orekit-latest/architecture/propagation.html) under matched assumptions. Use [CCSDS orbit ephemeris messages](https://ccsds.org/Pubs/502x0b3e1.pdf#page=39) as an interchange option. These are proposed integration tests, with no claim of standards compliance.

## Navigation belongs in the same environment

First let a stale orbit estimate shift a predicted contact. Test whether a node requests a fresh estimate, waits for a better link or stages a result on a peer. Then add recovery to a virtual assigned orbital slot while meeting a service deadline. A conventional controller computes feasible corrections. Learned agents choose among hold, defer, correct or protect, subject to independent limits.

Measure position and relative-speed errors, continuous time within tolerance, delta-v, lost link time and completed work. Tighten margins around a validated feasible reference. If a decision changes motion, regenerate affected contacts. Never replay a precomputed pass that no longer occurs. Separate guidance quality from orbit-estimation error.

## Minimum reproducible release

A reviewer should be able to run a small offline case without GPU access or API keys, inspect one local observation, fork at the lost receipt and compare the resulting ledgers. Publish the versioned scenario, manifest, seed, test expectations, trace and one failed policy alongside the successful example. Before training, verify capacity conservation, duplicate handling, stale command rejection, isolation under hidden changes, and replay equivalence. Compare the [visibility probe](../experiments/visibility/README.md) with independent contact predictions. Verify that the [four views](presentation.md#one-recording-four-views) can read one trace without changing it. Test recorded policy costs against a measured host. Keep these checks in the regression suite.
