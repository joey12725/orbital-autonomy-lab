# Generate a fleet and test battery reserve

[Orbital Autonomy Lab](../../README.md) · [Mission study](../../docs/mission-study.md) · [Shared engine design](../../docs/environment.md) · [Editable population](mixed.toml) · [Reserve comparison](../../docs/battery.html)

This Rust library is the first part of a scenario loader. It resolves physical characteristics by parent ID at any requested scale. The executable applies one analytic eclipse calculation to those records. It does not implement orbital dynamics, workload scheduling or end-to-end operations.

## What stays the same in a slice

Use the parent configuration, seed and original asset IDs to recover each physical profile. A parent is the complete population, even when a run only queries a handful of members. **Changing the population size creates a different parent.** The sampler resolves hardware. Preserving charge, heat, queued work and messages requires a simulation checkpoint.

Use weights for distinct designs. Use distributions for variation within a design. To isolate the effect of storage, change the battery factor after sampling. To test how composition affects service, change the weights in a separate population experiment. Fidelity, policy and rendering never enter the sampling key.

## Try it

From this directory with stable Rust and Cargo, run the following. The first run retrieves the packages pinned in [Cargo.lock](Cargo.lock).

```sh
cargo test --locked
cargo run --locked --release -- mixed.toml
cargo run --locked --release -- mixed.toml 999 7 113 410 42 0
```

The second command reproduces [small.csv](small.csv). The last prints six members of the 1,000-node parent. To reproduce [million.csv](million.csv), copy [mixed.toml](mixed.toml), change only `population` to `1000000` and run the same executable with the copy. Pass six IDs to that copy to inspect members of the larger fleet. The [battery plot](../../docs/battery.html) embeds the two saved CSV snapshots. Running the CLI does not overwrite the plot.

## Build a population

Each `[[types]]` block defines a class. Weights 7 and 3 assign 70% compute and 30% relay. The allocator takes the integer shares, gives remaining places to the largest fractional remainders in configuration order on ties, and shuffles once with the seed. A six-node parent gets four and two. A six-node slice may have any mix. Inspect rare classes explicitly.

Use a number for a fixed characteristic, `{ min = 22.0, max = 38.0 }` for uniform variation or `{ mean = 99.0, sigma = 10.0, min = 65.0, max = 135.0 }` for a truncated normal. The mean and sigma describe the distribution before truncation. Sampling rejects out-of-range values instead of piling probability at the endpoints. The mean must lie inside the bounds. For a single procedurally varied swarm, keep one class and give each field a distribution. Use multiple classes for distinct designs or manufacturing batches. Unknown keys and invalid ranges fail loading.

The executable samples altitude, link rate, array output, battery energy, cooling capacity, bus load, payload draw and reserve fraction. These fields are independent within a class. Only battery, bus, payload and reserve enter today's eclipse calculation. Altitude variation is a capability for synthetic experiments. A later orbital compiler must check shell constraints before interpreting those values as admissible slots.

[The library](src/lib.rs) keeps a two-byte type assignment per ID and materializes the selected fields on demand. The class shuffle and the draws for each ID and field use separate keyed streams. Keep the parent manifest, field identifiers and generator revision fixed. Different rejection counts, iteration orders and battery treatments leave unrelated draws unchanged. Preserve the resolved parent for cross-platform comparisons where floating point library differences matter.

## What the battery sweep means

At the beginning of a synthetic 30-minute eclipse, all units have 90% charge. At constant full demand with no generation or losses, each member has

```text
minutes to reserve = 60 × battery kWh × capacity factor
                     × (initial charge fraction − reserve fraction)
                     ÷ (bus kW + payload kW)
```

Count a member only if it would hit reserve strictly before the eclipse ends. Hitting reserve means full load would have to change to preserve that reserve. It does not establish a fault or a missed job. A capacity increase at fixed initial charge fraction also increases starting energy. A fixed initial kWh treatment answers a different question. These are illustrative inputs for a threshold test. Neither parent estimates the hardware distribution of an actual fleet.

## From hardware draws to mission outcomes

The [paired mission study](../../docs/mission-study.md#follow-one-consequence) connects this calculation to the other five subsystems. The steps below describe follow-up tests once those interactions are available.

1. Keep the same sampled hardware, orbit, job releases, weather, command history up to the intervention and disturbance innovations. Vary storage kWh, generation kW and peak discharge kW in separate treatments. Recompute all consequences, including communications and temperature.
2. Compare uniform hardware with the same mean and a range of spreads. For a paired comparison, preserve each unit's latent percentile. Change the number of weak units independently from whether they are clustered in one plane. Test loss of a shared gateway separately from a weak battery.
3. Model plausible correlations using class-specific design bundles first. Later add shared batch effects and residuals for array efficiency, mass, panel area, cooling and power. Distinguish fixed manufacturing variation from aging and transient faults. Record joint constraints and rejection rates. A controlled capacity sweep may deliberately hold mass constant. A realizable redesign should propagate mass and area changes.
4. Report distinct on-time deliveries, time in limited mode, power reserved for the bus, handoffs, traffic diverted onto healthy neighbors, interventions and verified recovery per class and fleet-wide. Pair by independent parent seed. Test whether extra storage just moves the bottleneck to the radiator or return link.

**Critical comparison.** Give two fleets the same total power and storage. Spread low-reserve units across planes in one, and concentrate them behind the same relays in the other. If spare capacity becomes unreachable during a cut, total fleet capacity will hide the failure. This is where procedural populations can change which policy wins.
