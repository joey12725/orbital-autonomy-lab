# oal-orbit

[Engine contracts](../README.md) · [Engine design](../../docs/environment.md) · [Validation plan](../../docs/scale-and-validation.md) · [Visibility probe](../../experiments/visibility/README.md)

Geometry for the shared engine: circular orbits with secular J2 drift, ground visibility, a cylindrical Earth shadow and inter-satellite line of sight. Every generator returns sorted windows with integer microsecond edges. The crate depends on `libm` and `serde` only. It has no dependency on the kernel.

## Model

| Quantity | Value or rule |
|---|---|
| Earth | Sphere, R = 6378.137 km, rotating at 7.292115e-5 rad/s about inertial z. Rotation angle `earth_angle0_rad + ω t`. |
| Gravity | μ = 398600.4418 km³/s². With `Gravity::J2` (J2 = 1.08262668e-3), Ω̇ = −3/2 n J2 (R/a)² cos i and u̇ = n [1 + 3/4 J2 (R/a)² (8 cos² i − 2)] for e = 0. |
| Orbits | Circular. Ω and the argument of latitude u advance linearly from their epoch values. |
| Sun | Mean ecliptic longitude at a constant rate, obliquity 23.4392911°. No equation of centre, so shadow timing can be off by the Sun's true-minus-mean longitude (up to about 1.9°). |
| Shadow | Cylinder of radius R behind the Earth. |
| Ground visibility | g·s ≥ k cos²e + sin e √(1 − k² cos²e), k = R/a, the threshold of `experiments/visibility/probe.rs`. |
| Link | Separation ≤ `max_range_km` and the segment between the spacecraft at least `min_grazing_km` above the sphere. |
| Time | `i64` microseconds since the scenario epoch. Constants are those of the probe. |

## Public API

| Item | Purpose |
|---|---|
| `Elements`, `Gravity`, `Orbit::new` | Epoch elements and their true motion |
| `Shell::{delta, star}`, `Constellation::{new, asset_id, irregular_id, locate, elements, assets}` | Regular shells plus irregular elements with a dense, stable `u32` asset ID. IDs never change when shells or irregular assets are appended. |
| `EstimatedElements::{from_truth, orbit, sigma_km, timing_sigma_us}` | A dated forecast whose along-track error is `e0 + e1 · (t − t_est)`. The truth is never stored in it. |
| `Station`, `Env`, `Sun` | Ground nodes (IDs ≥ `0xF000_0000`) and frame conventions |
| `ground_visible`, `elevation_rad`, `in_shadow`, `link_clear`, `visibility_threshold` | The point predicates the window finder uses |
| `ground_windows`, `shadow_windows`, `link_windows`, `link_windows_exhaustive` | One-shot generators over `[from, to)`: pure functions of (assets, stations, parameters, interval) |
| `pair_ground_windows`, `pair_shadow_windows`, `pair_link_windows` | The same for one pair |
| `Rolling::new(Source, Refine, from, to, chunk_us)` with `advance(horizon)` or `Iterator` | The same windows, in the same order, a chunk at a time |
| `Window { kind, a, b, open, close, err, clip, peak, peak_range_km, peak_elevation_rad }` | Half-open `[open, close)`. Ground: `a` asset, `b` station. Link: `a < b`. Shadow: `a = b`. |
| `Refine { tol_us, threads }`, `LinkParams { max_range_km, min_grazing_km, bucket_us }` | Edge tolerance, worker count, link geometry and index bucket |

An engine `ContactSource` can wrap `Rolling` directly: `advance(horizon)` returns every not-yet-returned window that opens before `horizon`. Each window is complete. A window still open at the end of a chunk is followed on the true predicate until it closes.

## Guarantees

- **Edges.** The finder steps by intervals certified by value, slope and curvature bounds, on a power-of-two grid `q ≤ tol_us`, then bisects on grid points. Any window or gap longer than `q` is found. Each edge lies within `q` of a true crossing, rounded against the benefit. Contacts open late and close early. Shadows begin early and end late. `err = q`.
- **Same answer by any route.** Samples lie on the absolute grid, so the one-shot, rolling, indexed and exhaustive generators report identical edges. The tests check this exactly.
- **No missed links.** The index bins mid-bucket positions in a cubic grid whose cell is the maximum range plus twice the largest sweep radius. Each sweep radius is a speed bound times half the bucket. Pairs within range plus both radii in the same or adjacent cells become candidates. No plane structure is assumed, and no candidate is capped by an assumed peer degree.
- **Determinism.** Results do not depend on thread count, chunk size, bucket length or horizon sequence. Transcendentals come from `libm`.

Features shorter than `q` may be dropped or merged. At a tangency the crossing time is ill-conditioned, so floating-point error in the predicate can exceed `q`.

## Tests

`cargo test -p oal-orbit` runs these checks, each independent of the code under test where possible.

| File | Check |
|---|---|
| `tests/physics.rs` | Period at 560 km = 5751.42 s (`experiments/replay/window.json`). Nodal rate at 560 km / 30° is −6.43°/day. At 575 km / 97.7° it is +0.987°/day, within 0.005 of the Sun-synchronous 0.9856. Eclipse at β = 0 lasts 35.585 min, matching the analytic arc. None occurs at β = 66.9°, above the critical 66.82°. Velocity is checked against finite differences. The ID mapping is tested. |
| `tests/probe.rs` | The probe's `inputs`/`scan`, copied verbatim with standard-library trigonometry, against this crate at the probe's 64 epochs (J2 off). Shells are 37 × 71 and 100 × 100. The 100 × 100 total matches `visible = 20348` in `experiments/visibility/samples.csv`. |
| `tests/windows.rs` | Ground, shadow and link windows on 24-asset fleets against 1-second brute-force scans. Edges move by less than the tolerance when it is halved (1 s, 50 ms, 3 ms). The rolling form equals the one-shot form for four chunk sizes and irregular horizons. Results are the same on 1 and 5 threads. |
| `tests/links.rs` | Indexed against exhaustive generation on 96 assets over 2.1 orbits: an 8 × 12 Walker star at 97.7° (seam, polar convergence), an 8 × 12 delta at 30° (index wrap, crossing planes), an 8 × 12 delta at 97.7° with 10 s and 300 s buckets, and two 4 × 12 shells plus irregular assets (cross-shell). Ranges run from 1000 to 5000 km. Window lists must be identical. Also 64 random pairs check symmetry. |
| `tests/estimate.rs` | The forecast along-track offset equals `e0 + e1 · age`. A perfect estimate reproduces the true windows. Over 24 random orbits and stations, 44 passes are checked. Each predicted pass is the true pass shifted by −e(T)/v, within 0.1 s + 10%; the largest residual measured is 83 ms. The truth predicate stays false at the shifted edge. |

Two deliberate faults were caught: removing the sweep radii from the index, and stretching certified steps 30-fold. The first failed every test in `tests/links.rs`. The second failed every link test and five of six window tests.

## Benchmark

```sh
cargo run --release -p oal-orbit --example contact_bench -- 300            # 1k, 10k, 100k
cargo run --release -p oal-orbit --example contact_bench -- 1000 1000 10000
```

The population is synthetic and illustrative. 49.5% of assets are in a 560 km / 30° Walker delta shell and 49.5% in a 575 km / 97.7° one. The remaining 1% have seeded random elements. There are 12 stations with a 10° mask, J2 on, a 600 s horizon, a 1 ms tolerance, 30 s buckets and an 80 km grazing height. Peak heap is counted by a global allocator in the example: the largest number of live heap bytes during each run.

**Measured** 14 December 2026. Ryzen 9 7900X, 24 hardware threads, all used. These are single runs while other jobs loaded the machine (load average 10 to 12). Window and candidate counts are deterministic. Times are not.

| Assets | Max range | Ground ms | Ground windows | Bucket pairs | Link candidates | Link windows | Link ms | Wall ms | Peak heap MiB |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,000 | 300 km | 1.1 | 488 | 14,105 | 4,037 | 2,815 | 9.2 | 11.0 | 0.6 |
| 10,000 | 300 km | 3.6 | 4,979 | 1,793,422 | 467,905 | 246,428 | 97.2 | 103.0 | 32.3 |
| 100,000 | 300 km | 27.0 | 49,621 | 183,151,028 | 46,987,714 | 26,306,661 | 6,266.2 | 6,305.0 | 3,226.5 |
| 1,000 | 1000 km | 1.0 | 488 | 68,282 | 12,122 | 9,871 | 13.1 | 14.7 | 1.7 |
| 10,000 | 1000 km | 3.1 | 4,979 | 8,899,697 | 1,344,675 | 1,069,813 | 219.2 | 224.3 | 133.0 |

At this density the link window count grows with the square of the population, not linearly. Most of the time and memory at 100k goes to storing and sorting 26 million link windows. The 100k / 1000 km case was not run, because roughly ten times as many windows would not fit the shared memory budget. Nothing here supports an extrapolation to a million assets.

## Not modelled

Eccentricity, drag, higher zonal terms, Earth orientation (precession, nutation, polar motion), station altitude or obstructions, atmospheric refraction, the equation of centre, penumbra, link acquisition, pointing limits and terminal counts. A visible pair is a geometric opportunity. Whether a terminal, schedule or route exists is decided elsewhere.
