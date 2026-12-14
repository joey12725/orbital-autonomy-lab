# Orbital Autonomy Lab

**How long can a distributed orbital data center maintain useful service without human intervention, and how much onboard intelligence does that require?**

Orbital Autonomy Lab is a research project building one headless Rust simulator for distributed spacecraft operations. The aim is to follow a decision from a single satellite's inbox to its effect on an entire fleet. A six-spacecraft incident and a million-spacecraft survey share the same rules for motion, communications, power, heat, compute and operations.

[SpaceX's Starmind proposal](https://new.spacex.com/spacexai/starmind) motivates the orbital data center. Terafab motivates studying successive generations of hardware. The [public record](docs/public-record.md) explains which constraints come from public plans. Fleet layouts, mission rules, outages and example hardware are independent research choices.

## Start with a decision

Three spacecraft lose every route to ground. E sends urgent work to D, then hears nothing. F has spare capacity. Should E spend energy on a second copy, wait for confirmation, or ask D for status while there is still time to retry?

[Try the decision at minute 25](docs/incident-replay.html) · [Check the timing](docs/lost-receipt.md) · [Render a 60-second illustration](experiments/replay/README.md)

The operator, the satellite and the person reviewing the incident have different evidence. Ground issues work and operating limits over real contacts. Each satellite acts on local state and messages it has received. No dispatcher can see every queue. A result earns credit once, when ground receives and validates it by the deadline.

## What runs today

The working components are independent. The shared event loop, closed-loop mission trials and trained policy comparisons are still to be built. **The million-node results cover population generation and geometric screening.** They establish no fleet endurance or model performance.

| Try it | What it establishes |
|---|---|
| [Generate a mixed fleet](experiments/fleet/README.md) and [vary battery storage](docs/battery.html) | Stable hardware draws, weighted satellite types and a constant-load eclipse calculation |
| [Run the visibility benchmark](experiments/visibility/README.md) and [explore the timings](docs/visibility.html) | CPU and CUDA agreement on which slots clear one site's elevation mask, before contention or routing |
| [Change the return window](docs/return-window.html) and [inspect the lost receipt](docs/incident-replay.html) | Hand-checkable outcomes for two synthetic tests of the future engine |
| [Render an event window](experiments/replay/README.md) | On-demand 3D camera moves and symbolic messages from an authored timeline |

Open the HTML files locally for the interactive examples. With stable Rust and Cargo installed, run these from the repository root. Cargo fetches the locked dependencies on first use. Both checks run on the CPU without a viewer.

```sh
cargo run --locked --release --manifest-path experiments/fleet/Cargo.toml -- experiments/fleet/mixed.toml
./experiments/visibility/run.sh
```

## One engine, four independent choices

| Choice | What changes | What stays fixed when testing that choice |
|---|---|---|
| **Population** | Satellite types, mix, individual characteristics and placement | The event rules, numerical accuracy plan, decision policies and capture settings |
| **Fidelity** | Resolution of each physical or operational calculation, by region and time | The same spacecraft, constraints, pending work, messages and decision authority |
| **Policy** | A rule, numerical model, RL agent or language model at a named decision | The information boundary, action permissions, physics and scoring |
| **Capture** | Summary, trace, operator view, incident reconstruction or cinematic export | The scored trajectory, event order and outcome |

A slice selects original IDs and a time window in a parent fleet. Outside relays, competing traffic and reservations continue to matter. Increasing the population never silently changes the policy or the physics. Changing the camera never changes the run. See the [engine design](docs/environment.md) and [validation criteria](docs/scale-and-validation.md).

## The research sequence

1. **Preserve service through a split.** Reproduce the [six-spacecraft accounting test](docs/network-split.md). Trace each accepted result back to the local decisions and messages that made it possible.
2. **Connect hardware to operations.** In the [paired mission study](docs/mission-study.md), vary one hardware assumption at a time. Follow its effects through task placement, relay congestion, recovery and ground receipts.
3. **Find the minimum useful intelligence.** Compare [local rules, conventional RL, a compact ranker and fine-tuned Qwen](docs/policy-comparison.md) under measured resource limits. Hosted frontier models provide separate reference trials. Only local execution counts during isolation.
4. **Establish how long service holds.** Sweep contact gaps and report [unassisted mission success](docs/lost-receipt.md#score-service-health-and-supervision-together), costs, interventions and failure cases. Verify representative slices against tractable full fleets before extending a conclusion.
5. **Make each claim inspectable.** Use one recorded episode for the [orbital globe, mission control, incident reconstruction and cinematic export](docs/presentation.md). Publish the inputs, raw receipts, uncertainty and a reproducible failure alongside the result.

The first integrated release should let someone run a CPU-only incident, inspect E's evidence, change one decision, and explain the difference in deliveries, spacecraft health and operator workload.
