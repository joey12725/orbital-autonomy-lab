# Four views of one recorded mission

[Orbital Autonomy Lab](../README.md) · [Mission study](mission-study.md) · [Worked incident](incident-replay.html) · [Measured geometry](visibility.html) · [Validation and budget](scale-and-validation.md)

**How long can a distributed orbital data center maintain useful service without human intervention, and how much onboard intelligence does that require?**

Open with the moment an operator loses contact. Ground's last report is still green, but it is getting older. An isolated worker has no receipt for an urgent transfer. Someone watching should be able to predict the next action, see the consequences and challenge the policy that chose it.

## What can be viewed today

- [The return window](return-window.html) and [the lost receipt](incident-replay.html) let a reader change a calculation and inspect the consequences. The first covers a ten-minute split. The second covers a two-hour outage.
- [Battery reserve](battery.html) and [geometric visibility](visibility.html) display results from separate component checks. Their fleet sizes do not imply a shared run.
- [The missing receipt](../experiments/replay/README.md) is a 60-second authored film with three spacecraft, panning cameras and symbolic links. It demonstrates the rendering path. Its clock is independent of the two-hour acceptance test.

The [trace viewer](../views/README.md) replays an episode the engine recorded: ground's view, one satellite's view and the after-action view. Attach the run ID, observation permissions and time range to every derived view. Only a new simulation branch can change an outcome.

## One recording, four views

| View | Primary question | What to show |
|---|---|---|
| Orbital globe | Where is the problem? | Shell density, active paths, geometric opportunities, eclipse and uncertainty at the selected time |
| Mission control | What could an operator know? | Last received telemetry, sample ages, planned contacts, permissions, deadlines and unresolved work |
| Incident reconstruction | Why did the outcome change? | Local evidence, hidden state after the fact, time-aligned alternative runs and causal event IDs |
| Cinematic export | What happened during these few seconds? | One event window with panning cameras, real geometry where available and explicitly symbolic communications |

An export request selects actor IDs, a window with lead-in and aftermath, camera keyframes, perspective, time mapping, overlays, frame rate and quality. The job is independent of the solver. For a maneuver, show the previous predicted path as a dashed forecast and the actual path from recorded motion segments. Track attitude and velocity in the local orbital frame. Never smooth a burn across the wrong instant. If the maneuver is represented by an impulse, label it and avoid inventing a finite engine firing.

**Communications legend.** Use a dim dashed line for an opportunity and endpoints for acquisition. Show the direction and message type on the active hop, a changing byte count for bulk service, a separate reverse path for receipts, a cross for known loss and an open marker for unknown outcome. A lost receipt can be visible to the after-action viewer while the sender still sees only silence. A pulse may be stretched for legibility with an explicit symbolic label. Never interpret its screen speed as propagation delay. At fleet scale bundle traffic by route, with line width proportional to bytes per interval. Zooming in reveals the original hop events.

## How capture works

**Batch mode is the default.** No renderer dependencies in the engine, graphics context, frame clock, continuous position export or display callback. Write the manifest, per-episode summaries, aggregate counters, safety failures, event digest and the local policy responses needed for replay. Record exact versions, seeds and external inputs. Keep hosted response logs separate from public, sanitized artifacts. Avoid per-event disk writes.

**Capture one episode on demand.** Rerun a selected seed with recorded decisions and compare its digest with the batch result. Export orbit segments, event deltas, occasional state snapshots, causes and timestamps only for the relevant neighborhood. Give the replay a schema version, units, coordinate frame, time origin, segment validity, trace hash and a description of the population outside the slice. In a divergent fork, recompute decisions after observations change. Do not splice in an old future.

**Render offline.** The browser viewer and cinematic renderer consume the same exported events and orbit segments. It cannot change the engine clock or send commands into a scored run. Default to a timeline and the local network. Offer a 3D globe for geographic context. For a short film, replay the same camera and annotations at fixed frame times, then encode the frames offline. Time compression is explicit. An expensive frame cannot change a simulated delivery. Confirm that rendering on a different machine reproduces event order and timestamps.

### What to draw

- **Fleet scale.** Plot density or representative orbital tracks and the actual gateway windows. Label the number of assets simulated in detail, the coarse population and the fraction displayed. Use [CesiumJS point collections](https://cesium.com/learn/cesiumjs/ref-doc/PointPrimitiveCollection.html) for groups and [explicit rendering](https://cesium.com/learn/cesiumjs/ref-doc/Scene.html) when paused. Use local imagery with attribution or a procedural globe. No API key should be needed for the small replay.
- **Neighborhood.** Track six nodes, show active links with direction and remaining usable capacity, and highlight one attempted transfer. Use separate symbols for predicted contact, acquired link, in-flight bytes and confirmed receipt. Draw the job's path only after events support it. Display a topology diagram for a scripted case without physical coordinates.
- **Spacecraft.** Synchronize four lanes for jobs, messages, health and ground observations. Selecting an event reveals its cause, age, allowed actions and local decision. Show the forecast next to realized contact only after the fact. Use text and patterns as well as color. Include captions and a reduced-motion mode.
- **Perspective.** Let viewers switch between what ground knew, what the selected satellite knew and what an after-action analyst can reconstruct. The first two must come from the same filtered records the actors received. Keep the last view visibly labeled. Stale status changes to unknown, even when the analyst knows the spacecraft is healthy.

Interpolate position only between valid samples or reconstruct it from the orbit model. Regenerate segments after a trajectory change. Treat discrete events as steps. A twelve-minute processing job should never look like a packet crossing a link. Annotate any deliberately exaggerated marker sizes or path widths.

## Storyboard for a future results film

This 75-second storyboard extends the [two-hour test](lost-receipt.md) through reconnection and comparison across trials. It is a plan for the first results release. The existing 60-second illustration stops at a local decision. Keep the demonstration labeled as scripted until a recorded run supports it.

| Time | Picture | What the viewer learns |
|---|---|---|
| 0–8 s | Show the operator's last update. Let its age advance. Pull back to six nodes and a severed route. | Three spacecraft have lost every path to Earth. The remaining peers can still communicate. |
| 8–20 s | Follow job 42. E's worker stops. D receives an attempted transfer. Pause on the empty receipt field at minute 25. | E has a choice with incomplete information. A missing receipt has two plausible causes. |
| 20–37 s | Hold the same local view. Fork the delayed-status case into two synchronized timelines. Mark the last feasible retry. | Waiting until minute 50 gives a result at 126. Retrying at 43 gives one at 119. |
| 37–48 s | Play the other hidden cause. D is already running. Show F's work competing for the same slot. | Immediate duplication can consume 70 extra worker-minutes. A rule that queries early is a serious comparison. |
| 48–61 s | Contact returns. The old command arrives before the new health summary. Reveal the generation mismatch, then the receipt. | The satellite can reject an obsolete request and explain its current state. |
| 61–75 s | Pull back to the held-out curves, the compute budget and the reproducible scenario ID. | Show the cheapest policy meeting the service target and one regime where it fails. Until data exists, close on the open question and test specification. |

Open on the operator’s last report just before reconnection, then rewind to the fault. Keep a persistent simulation clock and make the fork point obvious. Publish a captioned version that works muted. Use no fabricated mission scores in a teaser.

## A result somebody can challenge

A single trace explains causality. The following three views establish how broadly the result holds.

1. **Service versus contact gap.** Use the [predeclared success rule](lost-receipt.md#score-service-health-and-supervision-together). Plot the probability of unassisted success with simultaneous confidence bands at tested durations, including zero. Separate fixed service deadlines from deadlines tied to the next return. Show failure counts by reason. Leave untested gaps blank.
2. **Value versus onboard cost.** Plot distinct on-time delivered value against incremental energy or accelerator time per satellite-hour, with memory and latency limits visible. Compare the strongest tuned rule, small ranker, RL and Qwen sizes. Mark policies exceeding limits. Hosted models are a separate hypothetical reference and never appear as measured onboard energy points.
3. **Operational burden.** Show interventions and missed mandatory reviews per 1,000 satellite-hours, time to verified recovery and unresolved incidents. Split by fault type and traffic intensity. A controller that never asks for help can still fail.

Keep the primary chart legible at phone width. Attach the independent scenario count, training seeds, paired uncertainty, policy revision and the exact population being represented. Publish a representative successful trace selected by a fixed rule and a failure case. Identify a deliberately selected dramatic example. If the rule wins, quantify where training stopped paying off.

## Release package

- **First 15 seconds.** Lead the README with the question, one measured claim with its limits, the captioned clip and a link that opens the incident without installing anything.
- **Next three minutes.** Let the viewer predict a decision, fork it and inspect the underlying evidence. Link every plotted point to its scenario family and summary rows. Keep the small replay offline-capable.
- **Engineering review.** Provide a CPU-only reproduction command, fixed manifest, raw or appropriately redacted logs, validation errors, negative results, resource profiles and a short methods report. A clean checkout should exercise the fixture without model downloads, credentials or a GPU.

Before release, rerun the offline case in a clean environment, compare hashes for headless and captured runs, sample claims against raw rows and verify every displayed result is labeled **measured**, **simulated** or **illustrative**. A reviewer should be able to locate the evidence for a claim without watching a video.
