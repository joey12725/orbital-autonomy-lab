#!/usr/bin/env bash
# One gate for the whole repository: format, lint, Rust tests, Python lint and tests.
# CPU only. No GPU, model download, credential or network service is needed once
# dependencies are fetched. Pass --fast to skip the release-mode and slow suites.
set -euo pipefail
cd "$(dirname "$0")"
export PATH="$HOME/.cargo/bin:$PATH"
fast=0
[[ ${1:-} == --fast ]] && fast=1

step() { printf '\n== %s\n' "$*"; }

step 'rust: format'
cargo fmt --all -- --check

step 'rust: lint'
cargo clippy --workspace --exclude oal-py --all-targets -- -D warnings

step 'rust: tests'
cargo test --workspace --exclude oal-py

step 'fleet sampler: tests (standalone package, own lockfile)'
cargo test --locked --manifest-path experiments/fleet/Cargo.toml

if (( ! fast )); then
    step 'rust: release tests (fixtures and digests must not depend on the profile)'
    cargo test --release -p oal-conformance
fi

if [[ -x python/.venv/bin/python ]]; then
    step 'python: native module'
    if [[ -f crates/oal-py/src/lib.rs ]] && grep -q pymodule crates/oal-py/src/lib.rs; then
        (cd python && .venv/bin/maturin develop --release --quiet \
            --manifest-path ../crates/oal-py/Cargo.toml)
    else
        echo 'oal-py has no module yet; skipping'
    fi
    step 'python: lint'
    (cd python && .venv/bin/ruff check . && .venv/bin/ruff format --check .)
    step 'python: tests'
    (cd python && .venv/bin/pytest)
else
    echo 'python/.venv missing: run `uv sync --all-extras` in python/ to enable the Python checks' >&2
    exit 1
fi

printf '\nall checks passed\n'
