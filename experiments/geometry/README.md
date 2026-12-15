# Geometric path: scale measurements

`oal scale` measures what the geometric contact path costs. Each case and repetition runs in a fresh child process, so the peak resident set (`VmHWM`) belongs to that run alone. [runs.jsonl](runs.jsonl) holds one line per run, preceded by an environment header. [runs-w8.jsonl](runs-w8.jsonl) holds the 96-node case repeated 24 times with 8 concurrent workers.

```sh
cargo build --release -p oal-cli
target/release/oal scale --reps 3 --out experiments/geometry/runs.jsonl
target/release/oal scale --cases shell96-full --reps 24 --workers 8 --out experiments/geometry/runs-w8.jsonl
```

Repetition `r` uses seed `1000 + r`, from the protocol's integration and throughput namespace (1,000–1,999). Engine cases run `greedy_pull` on every node for the manifest's full horizon, with the manifest's capture.

## Measured, this machine, this commit

AMD Ryzen 9 7900X (24 hardware threads), rustc 1.100.0, release profile, commit `a72727c`, clean tree, 2026-12-14. Load average 5.55 at the start, because other runs were sharing the machine. Each value is the median of 3 repetitions with 1 worker.

| case | what runs | size | wall s | sim s / wall s | events / s | events | peak RSS MiB |
|---|---|---|---|---|---|---|---|
| split24 | scripted six-role split, 700 s | 8 nodes | 0.001 | 924,302 | 783,016 | 593 | 6.4 |
| shell96-roles | geometric 96-satellite parent, role core with stubs and stations, 7,200 s | 26 nodes | 0.005 | 5,623,651 | 1,160,659 | 1,486 | 7.2 |
| shell24-full | geometric 24-satellite parent, all full nodes, 10,800 s | 27 nodes | 0.008 | 1,926,801 | 1,001,401 | 5,613 | 9.9 |
| shell96-full | geometric 96-satellite parent, all full nodes, 7,200 s | 99 nodes | 0.420 | 18,935 | 886,311 | 337,010 | 222.5 |
| geo-1000 | 25 × 40 shell, geometry only, 7,200 s | 1,000 assets | 0.009 | – | – | – | 8.5 |
| geo-10000 | 100 × 100 shell, geometry only, 7,200 s | 10,000 assets | 0.071 | – | – | – | 21.3 |

Wall time includes manifest resolution, which compiles the geometry. "sim s / wall s" and "events / s" use only the engine's run time. In shell96-full, resolution takes 5.1–5.4 ms and the run takes 378–382 ms. The engine cases commit the same number of events and end with the same digest for all three seeds, because none of these manifests draws from the seed.

Geometry-only cases compile the parent with 8 geometry threads: the plus-grid topology, every inter-satellite and ground window, forecasts for the core, the role slice and its certificates. They also time the Earth-shadow windows of every parent asset. They build no engine. The medians of 3 repetitions were:

| case | compile ms | of which links / ground ms | parent shadow ms | ISL windows | ground windows | shadow windows | slice nodes (ghosts) |
|---|---|---|---|---|---|---|---|
| geo-1000 | 7.8 | 4.2 / 1.4 | 0.7 | 2,000 | 1,574 | 1,614 | 455 (429) |
| geo-10000 | 65.7 | 34.1 / 11.1 | 5.3 | 20,000 | 15,766 | 16,147 | 4,435 (4,409) |

Geometry-only cases drop the incident, because its placement guard is tied to the 96-satellite geometry. They keep the chain roles, the quarantine outage and the three stations. With 1,000 or more satellites, station G0 is contended, so most of the slice consists of ghost contenders.

### Eight concurrent workers (measured)

The command ran 24 shell96-full episodes in 1.34 s of real time. The median episode took 0.433 s (range 0.422–0.444 s), compared with 0.420 s for 1 worker. That works out to 0.056 s of real time per episode at 8 workers, including process start-up.

## Cost per episode and projections

Measured cost per complete 96-node geometric episode (2 h horizon, release build, 1 worker): **0.42 s wall, 223 MiB peak**. The ledger has about 1.0 million records with full capture.

The following times are projected, not measured. They assume linear scaling across independent processes, which the 8-worker run supports up to 8 workers. The 20-worker figure extrapolates beyond what was measured.

| run | episodes | 8 workers | 20 workers |
|---|---|---|---|
| this benchmark (`--reps 3`, all six cases) | 18 | 1.6 s measured at 1 worker | – |
| 96-node geometric episodes, one per held-out parent of the split rule matrix (1,024 parents × 8 cells) | 8,192 | ≈ 7.4 min | ≈ 3.0 min |

Peak memory at 20 concurrent 96-node episodes is about 4.4 GiB (20 × 223 MiB).

## Evidence labels

All numbers above are **measured** on this machine at this commit, except those in the projection table, which are **projected** from them. Split counts printed by the engine cases are **simulated**. Geometric parents are synthetic constellations with circular J2 orbits; they describe no real fleet.
