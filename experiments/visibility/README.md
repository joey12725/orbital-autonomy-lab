# Screen candidate ground contacts

[Orbital Autonomy Lab](../../README.md) · [Engine](../../docs/environment.md) · [Open the plot](../../docs/visibility.html) · [Raw trial medians](samples.csv)

The visibility probe measures one geometric calculation for one synthetic ground station. Its CPU and CUDA implementations encode the same set of candidate slots. A satellite above the site’s elevation mask still needs a free terminal, acquisition time, capacity and a route before it can receive a job.

## Where this fits

The [common event loop](../../docs/environment.md#the-shared-path) will consume candidate contacts, refine their boundaries and decide when a transmission can actually proceed. The probe runs independently today. Its regular shell has no mapping to the [mixed hardware example](../fleet/README.md). Sharing a population count does not associate the records.

For an integrated run, retain the mapping from plane and slot to parent asset ID. An interval is a compact way to name candidates. It cannot merge their queues, batteries or decisions. If per-asset variation breaks the uniform-spacing assumption, screen conservatively and check individual trajectories. Validate candidates against exhaustive checks on small fleets before using this optimization in the [mission study](../../docs/mission-study.md).

## Reproduce

With stable Rust installed, run from this directory on Linux. The optional CUDA test also needs nvcc, libcudart and a working CUDA device. Set CUDA_HOME and CUDA_ARCH if autodetection is unsuitable. The script builds in a temporary directory. It needs no data download, service, Python environment or crate dependencies.

```sh
./run.sh
./run.sh --cuda
PROBE_COUNTS=1 ./run.sh --cuda
```

The last variant prints per-sample counts on stderr. CSV goes to stdout. Each row covers **all 64 samples together**. Each timing is a wall-clock median of 11 calls after one warmup, on reused buffers except for setup. The [recorded results](samples.csv) add a trial index for three independent program invocations. The plot takes the median of those three medians for each field. Individual trial medians show run-to-run variation. They do not estimate tails.

Hardware on 14 December 2026 was a Ryzen 9 7900X and a GeForce RTX 3080 on Linux x86-64 with Rust 1.100.1 and CUDA toolkit 13.5. The GPU executed and returned correct data. The host monitoring utility reported an NVIDIA driver/library mismatch, so no power or utilization claims are made. These are warm measurements on an active desktop. Recheck after changes to drivers or workload.

## What was timed

- **setup_ms** builds the shared station and plane projections, plus a slot angle table. Plane and epoch rotations are factored to reuse trigonometry. This cost is separate from every classifier. Cold start, device allocations, plotting, verification and file I/O are excluded.
- **scan_ms**, **parallel_ms** and **arcs_mask_ms** write one byte per satellite and epoch on the CPU. The parallel version includes spawning and joining up to 12 threads. The other two use one thread. The last version constructs intervals and expands them.
- **arcs_ms** produces only a cyclic start and count per plane per epoch, two 32-bit integers. It runs on one CPU thread.
- **gpu_resident_ms** and **gpu_arcs_resident_ms** include a kernel launch and synchronization with device buffers already present. **gpu_host_ms** and **gpu_arcs_host_ms** independently measure uploading the required input tables, classifying and downloading the complete respective representation into pageable host memory. CUDA uses double precision without fused multiply-add. No overlapping transfers. Compare algorithms that return what the next stage actually consumes.

## Geometry and checks

The sphere has radius 6,378.137 km. A site at latitude 25° and initial longitude 0° rotates at a constant rate. Use a 10° elevation mask. Slots orbit at 560 km and 30° inclination, with equally spaced ascending nodes and one slot of accumulated phase offset across the planes. This synthetic population is a compute stress case. Occupancy, orbital separation and viability are outside scope. Samples are 83 seconds apart. No claim is made about continuity between samples.

For station unit vector g and circular position unit vector s, the mask is a bound on their dot product. In each plane, g·s takes the form x cos(u) + y sin(u). For uniform slots above a fixed positive threshold the intersection is empty or one circular interval. Compute its center with atan2 and its half-width with acos. Store the first slot and count, handling wraparound. At one million slots in 1,000 planes the full batch takes 64,000,000 output bytes as a byte mask or 512,000 bytes as intervals. This 125× factor applies to these outputs alone. A bit-packed mask would take 8,000,000 bytes before padding.

Each invocation compares the parallel scan and expanded intervals byte for byte against the serial scan. CUDA also checks its dense result against the CPU and its interval pairs against the CPU pairs. A separate test checks direct Cartesian line-of-sight elevation for 37 × 71 slots across 64 epochs. These are consistency checks of a spherical model. Near tangencies, irregular slots, station obstructions and perturbed trajectories need conservative candidate bounds and a precise second pass before use. Sampling alone misses brief passes. A visible spacecraft may have no usable terminal or route.

**Decision.** Pass compact intervals to the next stage when the assumptions hold. Measure the cost of enumerating actually contending terminals, refining crossings, routing, and delivering receipts next. A dense GPU result read back by a CPU scheduler can cost more than a CPU scan. Reconsider the GPU split if the next stage can stay on the device.
