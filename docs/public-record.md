# Public evidence behind the orbital compute scenarios

[Orbital Autonomy Lab](../README.md) · [Engine](environment.md) · [Mission study](mission-study.md) · Research cut-off 14 December 2026

Orbital Autonomy Lab uses public orbital compute plans to define plausible scenarios for one simulation engine. The sources supply orbit families, possible relay paths, hardware targets and some operating constraints. They leave per-plane deployment, the scheduler, terminal allocation and actual performance open.

**How to use the evidence.** Give each physical input a source and date, a local measurement or an explicit synthetic label. Keep the reference case and uncertainty range with the scenario. A quoted power rating can inform a hardware class. It cannot determine the onboard policy, the fidelity of the solver or the success of a mission.

The [7 to 3 population mix](../experiments/fleet/mixed.toml), [regular visibility shell](../experiments/visibility/README.md), [ten-minute split](network-split.md), [two-hour recovery test](lost-receipt.md) and [authored film](../experiments/replay/README.md) are separate synthetic examples. The million-slot visibility probe does not establish how the proposed constellation would operate.

## Four things to keep separate

| Project | What it supplies | Use in the shared simulator |
|---|---|---|
| Terafab | Proposed fabrication, memory and packaging capacity. The project lists D3 for space and AI5 and AI6 for terrestrial applications. [Terafab](https://www.terafab.ai/) | Treat accelerator capability as a variable. A fab production goal cannot set the inference rate on a satellite. |
| Starmind / AI1 | SpaceX's orbital compute constellation and initial spacecraft design. [SpaceX overview](https://new.spacex.com/spacexai/starmind) | The compute nodes, their power draw, thermal limits and outbound traffic. |
| Starlink | A separate communications network providing optical relay paths and gateways. [SpaceX prospectus, pp. 151–154](https://www.sec.gov/Archives/edgar/data/1181412/000162828026042639/spaceexplorationtechnologi.htm) | Give relays finite capacity, contact windows and failures. A missing direct ground pass alone cannot establish a partition. |
| Starship and Gigasat | Intended transport and satellite production in Bastrop. [SpaceX on production](https://new.spacex.com/spacexai/starmind) | Deployment rate and replacement determine the population we should sample. Sweep sparse, partial and dense scenarios. |

## Why test operations during a split?

The public architecture creates a practical scheduling problem even if every processor works as designed. The accelerator doing the work, the relay carrying the result and the gateway accepting it may all be different assets. A plan can fail between computation and delivery.

| Public evidence | Independent experiment | Evidence to collect |
|---|---|---|
| SpaceX's [prospectus](https://www.sec.gov/Archives/edgar/data/1181412/000162828026042639/spaceexplorationtechnologi.htm) discusses placing work across Earth and orbit, retaining redundancy and assigning lighter work to older hardware. | Mix worker generations. Hold job quality fixed. Give each worker a capability list, service curve and measured cost. Let neighbors negotiate transfers. | Useful results, rejected placements, repeat work and energy per delivered unit |
| The same [risk disclosures](https://www.sec.gov/Archives/edgar/data/1181412/000162828026042639/spaceexplorationtechnologi.htm) describe how ground infrastructure failures can affect commanding, planning and telemetry. | Remove a gateway, rebook the next viable contact, then distinguish late telemetry from a stalled processor. | Missed contacts, time to repair the plan, stale commands refused and time for ground records to converge |
| [NVIDIA](https://nvidianews.nvidia.com/news/nvidia-launches-vera-rubin-nvl72-space-computing-platform-in-partnership-with-spacex) describes recovery from transient hardware errors. | Inject a worker interruption, a misleading sensor reading and a cooling constraint separately. Check for continued spacecraft service while the payload is limited. | Detection delay, false interventions, independent proof of recovery and lost capacity |
| [SpaceX's AI1 description](https://new.spacex.com/spacexai/starmind) couples compute to optical relay. The [FCC order](https://eu-assets.contentstack.com/v3/assets/blt23eb5bbc4124baa6/bltf4cdf2af47159e12/6b071c5f5506bb38bca5b0ec/FCC_report_and_order_on_SpaceX_Starmind_AI_constellation_11-25-2026.pdf) treats backup radio separately. | Distinguish a health report getting through from a viable payload route. Compare transfer, checkpoint, retry and wait under contention. | Queue delay and delivery by traffic class, contact capacity wasted, duplicate attempts and verified receipts |

No public measurement here supports a typical multi-hour blackout for this proposed mesh. Long cuts are stress conditions. No public claim about a particular onboard model, operator staffing level or scheduling algorithm is needed to motivate these tests.

### Manufacturing and timing

[SpaceX and Tesla announced Terafab in March and Intel joined in April](https://www.sec.gov/Archives/edgar/data/1181412/000162828026041013/japanfwp_06042026.htm). SpaceX described a framework with separate agreements still needed for individual projects in its [SEC correspondence](https://www.sec.gov/Archives/edgar/data/1181412/000162827926000584/filename1.htm). The [August 6 SpaceX update](https://new.spacex.com/updates) distinguishes the Austin research line from the planned Grimes County production site and estimates about $16.8 billion in first-phase investment across SpaceX and Tesla.

The [October earnings call, pp. 4 and 7–8](https://docs.publicnow.com/viewDoc?filename=28442%5CEXT%5CD2382E66D06B2CAD0252E23426FEE3F569C3482C_7A6291CA6B33DCE0B66186B170E415BE35AF695C.PDF) targeted an Austin SRAM test in May or June 2027 and volume production in the second half of 2028, with considerable uncertainty. A test circuit is several steps short of a qualified space processor. The call also targeted initial Starmind flights in 2027. The [earlier prospectus](https://www.sec.gov/Archives/edgar/data/1181412/000162828026042639/spaceexplorationtechnologi.htm) spoke of deployment as early as 2028. Record first flight, sustained production and commercial service separately.

On December 1, [NVIDIA announced Kyber Galaxy with SpaceX](https://nvidianews.nvidia.com/news/nvidia-launches-vera-rubin-nvl72-space-computing-platform-in-partnership-with-spacex), a space-oriented Vera Rubin NVL72 design with fault recovery. SpaceX describes a modular payload. Early hardware can therefore be modeled independently of D3. A partner reference design gives no measured AI1 duty cycle, spare accelerator time or autonomy allocation.

## What the FCC actually authorized

The [January application as summarized by the FCC on February 4](https://docs.fcc.gov/public/attachments/DA-26-113A1.pdf) sought up to one million satellites across 500–2,000 km. The [November 25 order DA 26-1273, S00798, pp. 1–5 and paragraphs 5 and 11–12](https://eu-assets.contentstack.com/v3/assets/blt23eb5bbc4124baa6/bltf4cdf2af47159e12/6b071c5f5506bb38bca5b0ec/FCC_report_and_order_on_SpaceX_Starmind_AI_constellation_11-25-2026.pdf) grants in part and defers in part. It describes a 500–1,002 km envelope for up to one million spacecraft. Its radio authorization covers backup and emergency telemetry, tracking and command (TT&C).

| Nominal altitude | Inclination in the grant | Suggested use |
|---|---|---|
| 550–568 km | 26–32° | First Earth scenario at 560 km and 30°, with eclipse cycles |
| 565–585 km | 97.7° | Second Earth scenario at 575 km, varying local solar time |
| 686–718 km | 30° | Later sensitivity test |
| 707–744 km | 97.2° | Later sensitivity test |
| 946–978 km | 30° | Later sensitivity test |
| 967–1,002 km | 99.4° | Later sensitivity test |

These are the nominal bands as printed. Verify nodal precession before labeling a particular simulated trajectory Sun-synchronous. Neither band occupancy nor equal division among bands follows from the table.

- **Ordinary traffic** uses optical links, including links into Starlink. The underlying application also contemplates links between compute satellites. Exact peer degree, capacity and topology remain open. Test peer links, relay-only paths and combinations.
- **Emergency traffic** can use 18.8–19.3 GHz down and 28.6–29.1 GHz up on an unprotected, non-interference basis with appropriate gateways. Treat this path as unavailable for jobs. Log whether emergency access is enabled in each experiment.
- **Debris and reporting** matter. Above 600 km a modification filing with the final mitigation plan is required before deployment. Alternative disposal to atmospheric re-entry was deferred. The order calls for reports covering conjunctions, actions, removals, reentries, orbital parameters and backup radio use.
- **Deployment milestones** fall on November 25 in 2033, 2035, 2038 and 2040 for one operating satellite, 10%, 50% and completion respectively. These are regulatory milestones. The agency did not verify that a million spacecraft will be manufactured or flown.

The [American Astronomical Society](https://aas.org/press/spacex-data-center-fcc-approval) raised visibility and interference concerns. A [Rubin Observatory simulation](https://arxiv.org/abs/2610.31772) found strongly seasonal exposure contamination under its assumed constellation. There is also [reported opposition to the grant](https://www.space.com/space-exploration/satellites/pollution-and-collision-risks-opponents-look-to-overturn-approval-of-1-million-spacex-data-center-satellites). A small test of routing cannot resolve constellation-wide collision, disposal, re-entry, astronomy or environmental impacts.

## Hardware numbers and their limits

SpaceX has published two AI1 envelopes: a 30 m deployed height, 75 m span and up to 250 kW peak / 175 kW average compute payload, and 150 / 120 kW with 20 m by 70 m. [Both were served at once on different SpaceX hosts in August 2026](https://www.supercomputing.news/emerging/nvidia-nvl72-starmind-spacex-ai1-spec-sheets-diverge), and which one is current cannot be told from outside. Keep both as dated design cases. No power number alone establishes useful tokens per second, available memory, communication bandwidth or radiator performance.

Three scale checks help prevent mistakes.

1. One million identical nodes at the larger published average would imply **175 GW** of simultaneous payload power. This multiplication assumes a uniform, fully deployed fleet.
2. SpaceX's [annual ambition of 100 GW deployed](https://www.sec.gov/Archives/edgar/data/1181412/000162828026042639/spaceexplorationtechnologi.htm) assumes 100 kW per tonne and 100 tonnes per flight in its example. Those assumptions imply **10,000 flights per year**. This is a sensitivity calculation. Terafab's [1 TW per year](https://www.terafab.ai/) is a separate manufacturing target.
3. At 175 kW, even 0.01% is **17.5 W**. At one million continuously active nodes that allocation would sum to 17.5 MW. Treat it as a candidate budget and measure marginal energy and displaced payload work separately.

[Starlink publishes](https://starlink.com/technology) three optical terminals and up to 200 Gbps for its own satellites. Do not assign these figures to AI1. The fraction available to a particular job after pointing, contention, retransmission and other traffic matters more than peak line rate.

Sun-synchronous geometry alone does not ensure uninterrupted sun. The [NASA treatment of shadow fraction and beta angle](https://ntrs.nasa.gov/api/citations/20020001443/downloads/20020001443.pdf#page=19) explains why local solar time and season matter. Vacuum removes external convective cooling. Heat still needs a path from chips to radiators, whose net rejection depends on temperature, emissivity, orientation and absorbed sunlight, reflected light and Earth infrared. See [NASA thermal control](https://www.nasa.gov/smallsat-institute/sst-soa/thermal-control/).

SpaceX itself describes launch, serviceability and commercial risks in its [prospectus](https://www.sec.gov/Archives/edgar/data/1181412/000162828026042639/spaceexplorationtechnologi.htm). Independent analyses couple array area, storage, thermal rejection, utilization, launch cost, lifetime and bytes returned per unit of compute. Compare [Orbital Data Centers, spacecraft constraints and economic viability](https://arxiv.org/abs/2604.27197) and the [November ICEF roadmap](https://icef.go.jp/wp-content/themes/icef_new/pdf/roadmap/2026/ICEF%20Space-Based%20Data%20Centers%20Roadmap%20Nov%202026.pdf). A successful split experiment establishes a property of a scheduler under stated assumptions. It cannot establish commercial viability.

## What others have already demonstrated

| Evidence | What to carry into the experiment |
|---|---|
| [NASA Starling and Distributed Spacecraft Autonomy](https://www.nasa.gov/centers-and-facilities/ames/what-is-nasas-distributed-spacecraft-autonomy/) and [flight results](https://ntrs.nasa.gov/citations/20240006994) | Four spacecraft demonstrated shared decisions and mesh networking. Replanning among peers has flight precedent. Our question is how much deadline-bound compute survives a split with a scarce return link. |
| [Starcloud-1](https://www.starcloud.com/starcloud-1) | The operator reports H100 execution in orbit, including small training and inference demonstrations. Running a model on a single satellite leaves distributed delivery untested. |
| [Google Project Suncatcher](https://research.google/blog/exploring-a-space-based-scalable-ai-infrastructure-system-design/) | Its compact formation study couples dense links, radiation and orbital dynamics. The cited 800 Gbps each way was a bench test. Start with complete, independent jobs. |
| [NASA contact graph routing](https://ntrs.nasa.gov/citations/20140001448) and [IETF Bundle Protocol v7](https://www.rfc-editor.org/rfc/rfc9171.html) | Buffer data across outages, plan for time-dependent contacts, track expiration. Give all policies the same causal contact information. |
| [Orbit-aware scheduling](https://link.springer.com/article/10.1007/s10586-025-05663-9) and [Equinox](https://arxiv.org/abs/2604.19958) | Compare against explicit resource-aware decisions. Equinox trades work using local battery, temperature and queue pressure. Its results concern simulated Earth observation, with different workloads from this proposal. |
| [Queue-aware multi-agent routing](https://arxiv.org/abs/2605.04448) and [large–small model collaboration in LEO](https://arxiv.org/abs/2605.04565) | Existing simulations already study decentralized routing and offloading with reinforcement learning. Keep routing fixed when comparing worker choice, then vary routing by itself. This separates placement gains from a better path. |
| [Disaggregated inference study](https://arxiv.org/abs/2611.20893) and [AstraLLM](https://arxiv.org/abs/2611.40049) | Model splitting, long-lived session state and cache migration create distinct network problems. After independent batches, test whether to keep, move or recompute session state. |

### Adjacent experiments worth reproducing in part

- The [OPS-SAT telemetry benchmark](https://www.nature.com/articles/s41597-025-05035-3) provides a way to challenge detection on real, labeled telemetry. Use it separately from the synthetic model of recovery. A telemetry segment cannot establish what would have happened under a different action.
- [COMET](https://digitalcommons.usu.edu/smallsat/2026/all2026/179/) grounds advisory diagnoses in spacecraft records. Extend this idea by requiring an evidence reference, applying a permitted response and verifying its effect. Include cases where more than one cause fits the observations.
- [OrbitWeaver](https://arxiv.org/abs/2610.29183) studies inference interrupted by power, thermal or system events. Compare restart, checkpoint restore and transfer only once independent jobs work. Charge storage and transfer time to the same ledger as the payload.

The [policy study](policy-comparison.md) tests how local decisions under partial knowledge affect delivery and recovery once inference consumes the same scarce resources as customer work. No source reviewed establishes how SpaceX intends to dispatch jobs or whether it uses onboard language models for navigation. The ban on a central dispatcher is a deliberate research constraint here.
