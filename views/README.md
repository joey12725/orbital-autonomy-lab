# Views of one recorded episode

[Orbital Autonomy Lab](../README.md) · [Presentation plan](../docs/presentation.md) · [Engine contracts](../crates/README.md)

[index.html](index.html) is one offline page. It reads one exported `oal.trace/1` recording and nothing else, and it cannot change a run. It needs no server, no build step, no network and no external script or font. Open it from disk and it shows the bundled sample, a **simulated** run of the [24-job split](../docs/network-split.md) with the GreedyPull rule on every node.

Every screen shows the run's label, the trace digest (the ledger chain head) and the six manifest block digests.

## Three views and three perspectives

| View | What it shows |
|---|---|
| Mission control | Last received telemetry per node with the sample time, receipt time and age at the scrubber; planned contacts; job deadlines; unresolved work; the perspective's observation permission. A sample older than the stale limit, or never received, shows as unknown. |
| Incident reconstruction | Four lanes for one node (jobs, messages, health, ground observations) on one time axis. Selecting an event shows its kind, information age, observers and cause chain, and for a decision the record's peers and attempts, the allowed actions (the menu), the response and what was applied. Choose a second loaded trace under *Compare with* to stack two runs on one clock and mark the first record where they differ. |
| Topology | Nodes and links for a scripted-contact run, with predicted contacts, acquired links, bytes on the air with direction and type, confirmed receipts, known losses and outcomes unknown to the sender. Choosing a job draws only the hops its recorded events support. |

The perspective switch applies to all three:

- **What ground knew**: records a ground station observed, plus the contact plan and job plan ground issued.
- **What a satellite knew**: records that satellite observed and its own observation stream, folded into its knowledge the same way the engine folds it. This is the information its policy received.
- **After-action**: every record, including losses and faults no node observed. It carries a dashed banner and a dashed run badge. No policy ever receives it.

Discrete events are steps at their recorded instants. Nothing is interpolated: a transfer shows its recorded start and end, never a moving dot or an estimated byte count. Many control messages in the sample have zero airtime and appear only at their instant; the *Event* buttons step to each recorded instant visible in the current perspective.

## Loading a trace

Write a trace with

```sh
cargo run -p oal-cli -- run scenarios/split24.toml --policy greedy_pull --trace /tmp/run
cargo run -p oal-cli -- trace verify /tmp/run
```

then drop the folder on the page or choose it with *choose a folder*. A browser refuses to read sibling files of a page opened from disk, so a trace can also be bundled into one script, which the page reads with *choose files*:

```sh
cargo run -p oal-cli -- trace bundle /tmp/run      # writes /tmp/run/trace.js
```

A bundle holds each file gzip-compressed and base64-encoded; the page decompresses it with the browser's `DecompressionStream`. `oal trace verify` accepts a directory that holds only `header.json` and `trace.js`.

## The trace format

| File | Contents |
|---|---|
| `header.json` | Schema, label `simulated`, units, time origin, manifest block digests, chain head, counts, capture level, role-to-asset map, and the population outside the slice |
| `events.jsonl` | Every ledger record: seq, time, round, phase, kind, actor, peer, subject, cause, sampled and received times, bytes, deltas, outcome, observers. A field equal to its default is omitted. |
| `decisions.jsonl` | Key, engine job ID, the records that raised and applied the decision, delay, the canonical local record with its menu, its BLAKE3 hash, the response, the action, and applied, fallback or stale with the reason |
| `observations.jsonl` | Every observation folded into a node's knowledge, with its position between ledger records |
| `provision.json` | Each node's knowledge before the first event |
| `jobs.json` | The job plan ground issued |
| `kinds.json` | Each record kind, its canonical code and what `bytes` and `delta` mean for it |
| `topology.json` | Scripted-contact runs: nodes, links, rates, delays, windows and forecasts |

`oal trace verify DIR` decodes every exported record, re-encodes it canonically, recomputes the BLAKE3 chain and compares it with `header.json`. It also checks each decision record against its hash and its ledger records.

## Cinematic hand-off

```sh
cargo run -p oal-cli -- trace window views/samples/split24-pull --from 0 --to 120 --actors E,D,F --out /tmp/window.json
```

writes the `window.json` that [render.py](../experiments/replay/render.py) reads, without changing the renderer. Links come from recorded message events between the actors and caption cues from recorded decisions. Orbit, positions, camera and the stretch of short messages are symbolic and listed under `symbolic`. Messages the renderer cannot label correctly are listed under `omitted_links`, and `renderer_changes` says what would need to change: a presentation length other than 60 s, tags for advert, accept, deny, receipt, result and reply messages and a loss mode per type, the trace label and simulated clock instead of the film's fixed caption, framing for more than three actors, and removal of the cue colour reserved for the original film's 19 s mark. The window export has not been rendered here: the renderer needs an OpenGL 3.3 EGL device, Cairo and FFmpeg.

## The sample

[samples/split24-pull](samples/split24-pull) holds `header.json` and `trace.js`, about 90 kB. [samples/regenerate.sh](samples/regenerate.sh) rebuilds it; the conformance test `committed_sample_matches_a_fresh_export` fails if it is out of date.

## Checks

- `crates/oal-conformance/tests/capture.rs`: export and verify round trip, digest equality at capture off, records and full, the perspective fold, the passive sink, oal-core's dependency closure, the committed sample and the window export.
- `views/test/data-layer.test.mjs` (`node --test views/test/`, also run by `capture_viewer.rs`): the page's data layer against the sample, including a JavaScript knowledge fold that agrees with every exported decision record, and checks that the page loads nothing from the network.

Not checked automatically: rendering, colour contrast, legibility at phone width and in dark mode, and screen-reader behaviour in a real browser.
