# Contributing

[Orbital Autonomy Lab](README.md) is under active development. Interfaces, file formats and documents change daily. A small fix or a reproducible bug report is welcome at any time. **Anything large should start as an issue**, so it is not written against code that is about to move.

No licence has been chosen yet; the [README](README.md#licence) says what that means. If it matters for your contribution, raise it in the issue first.

## Build and run the gate

Prerequisites are in the [README quick start](README.md#quick-start): Rust 1.85 or newer, and for the full gate Python 3.12 to 3.14 with uv.

```sh
(cd python && uv sync --all-extras)   # once: numpy, CPU torch, pytest, ruff, maturin
./check.sh                            # the whole gate
./check.sh --fast                     # the same without the release-mode conformance run
```

`check.sh` is the only gate. It runs `cargo fmt --check`, `cargo clippy` with warnings as errors, the Rust tests, the standalone fleet sampler's tests, the conformance suite again in release mode, builds the native module `oal_engine`, then runs `ruff` and `pytest`. It needs no GPU, model download, credential or network service once dependencies are fetched. A change is ready when the full gate prints `all checks passed`.

In a second checkout that has no `python/.venv`, point the gate at an existing interpreter with `OAL_PYTHON=/path/to/python ./check.sh`. The header of `check.sh` explains what it then builds and where.

The gate and the experiment runners build the same way: `program_cargo_env` in [experiments/program/common.sh](experiments/program/common.sh) sets CARGO_ENCODED_RUSTFLAGS and CFLAGS (path remapping of the checkout, the target directory and the cargo home) for every cargo and maturin step. A build is identified by the SHA-256 of its binaries and of the native extension, and with those flags the same commit gives the same bytes wherever it is checked out. To build the release binaries by hand the same way:

```sh
source experiments/program/common.sh && program_cargo_env
cargo build --release -p oal-cli --bins
```

A plain `cargo build` works too, but its binaries carry the checkout's path and are not the ones a frozen file pins. Shipped code must not compile a build path in (`env!("CARGO_MANIFEST_DIR")`, `file!()` of an absolute path): the binaries find `scenarios/` and `experiments/` at run time (`oal_scenario::repo_dir`, `OAL_REPO`). Tests may use `CARGO_MANIFEST_DIR`.

## What a change must keep

The engine's contracts are in [crates/README.md](crates/README.md). Read "Time, identity and randomness", "Event order", "The decision boundary" and "Invariants the suite enforces" before changing anything under `crates/`. In short:

- **Integer time and conserved quantities.** Event times are integer microseconds from the scenario epoch. Bytes, work and energy are integers.
- **Content-derived order.** The event key is built from the event itself. No insertion counter, thread schedule or hash-map iteration order may reach the ledger.
- **Keyed randomness.** A random draw is a pure function of the seed and what the draw is for. One process must not shift another's draws, and a retry must not resample.
- **Portable arithmetic.** Transcendental functions come from `libm`, never the platform, inside the kernel.
- **The information boundary.** A policy sees one `LocalRecord` built from its node's own knowledge. Nothing in a record, a menu, a mask or a reward may reveal hidden state. `oal-policy` depends on `oal-contract` only; keep it that way.
- **Capture is passive.** Capture level, worker count, batching, and snapshot then restore must not change the run digest.
- **Rounding goes against the benefit.** Protective edges fire early, beneficial edges fire late.

## A behaviour change must say which digests move

The run digest is the correctness oracle, so several values are pinned on purpose:

- the fixture digests and resolved fleet hardware in `crates/oal-conformance/tests/golden.rs` and `power_digest.rs`;
- the contract fixtures and the tensor layout under `crates/oal-contract/fixtures/` (rewritten with `OAL_BLESS=1`, as that directory's README says);
- the viewer's sample trace, `views/samples/split24-pull` (rebuilt with `views/samples/regenerate.sh`);
- the frozen rule file `experiments/program/frozen/rstar.json`, which the other experiments read.

If your change moves any of these, say so in the description: which pins moved, from what to what, and why the new behaviour is the right one. A change meant only to make something faster or tidier must leave every digest, score and analysis output exactly as it was. Never re-pin a digest to make a failing test pass without that explanation.

A change to the experiment program has two more rules. Do not edit sections 1 to 11 of [docs/preregistration.md](docs/preregistration.md); a departure from the protocol is recorded in its deviation log ([docs/amendments.md](docs/amendments.md) until the entries are folded in). Do not run or publish the held-out `eval` splits: they are reserved for one run each from a frozen commit.

Any number you add to a document carries its label: measured, simulated, illustrative, or pilot, and "development" when it comes from development seeds.

## Reporting a failing seed

A report is useful when someone else can replay it. Please include:

1. **The commit**: the output of `git rev-parse HEAD`, and whether the tree had local changes.
2. **The exact command**, with the manifest, `--seed`, `--policy` and every `--set` override. For example:

   ```sh
   cargo run --locked --release -p oal-cli --bin oal -- run scenarios/job42.toml --seed 7 --policy query-deadline --set hidden=late
   ```

3. **The digests it printed**: `summary.digest`, and the `digests` block, so a reader can tell at once whether they ran the same thing and got a different history.
4. **What you expected and what happened**: the field of the summary that is wrong, a failed invariant, a panic message, or a test name.
5. **Your platform**: operating system, CPU architecture and `rustc --version`.

If you can, attach a trace. Add `--trace DIR` to the command, check it with `oal trace verify DIR`, and bundle it into one file with `oal trace bundle DIR`. For an episode driven through the Python batch environment, attach the `oal.choices/1` file instead; `oal trace replay` rebuilds the episode from it and refuses to write a trace whose digest differs ([crates/README.md](crates/README.md), "Ledger, digest and capture").

For a failure in an experiment runner, give the runner command, the split (`dev`), the parent seed and the `freeze-dev.json` it wrote under `runs/program/`.

Please do not attach credentials, API keys or anything from a rental configuration. Nothing in a bug report needs them.
