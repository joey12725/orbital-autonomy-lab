#!/usr/bin/env bash
# One gate for the whole repository: format, lint, Rust tests (workspace, fleet sampler and
# release conformance), the native Python module, Python lint and tests.
# CPU only. No GPU, model download, credential or network service is needed once
# dependencies are fetched. Pass --fast to skip the release-mode suite.
#
# The native module is built into python/.venv, which is shared by every checkout of this
# repository on the machine: run the full gate from the checkout whose module you mean to test.
set -euo pipefail
cd "$(dirname "$0")"
export PATH="$HOME/.cargo/bin:$PATH"
fast=0
[[ ${1:-} == --fast ]] && fast=1

step() { printf '\n== %s\n' "$*"; }

py="$PWD/python/.venv/bin/python"
if [[ ! -x $py ]]; then
    echo 'python/.venv missing: run `uv sync --all-extras` in python/ to enable the Python checks' >&2
    exit 1
fi

step 'rust: format'
cargo fmt --all -- --check

step 'rust: lint'
cargo clippy --workspace --exclude oal-py --all-targets -- -D warnings

step 'rust: lint the Python binding (oal-py, against python/.venv)'
PYO3_PYTHON="$py" cargo clippy -p oal-py --all-targets -- -D warnings

step 'rust: tests'
cargo test --workspace --exclude oal-py

step 'fleet sampler: tests (standalone package, own lockfile)'
cargo test --locked --manifest-path experiments/fleet/Cargo.toml

if (( ! fast )); then
    step 'rust: release tests (fixtures and digests must not depend on the profile)'
    cargo test --release -p oal-conformance
fi

step 'python: native module (oal_engine, installed into python/.venv)'
(cd python && PYO3_PYTHON="$py" .venv/bin/maturin develop --release --quiet \
    --manifest-path ../crates/oal-py/Cargo.toml)

step 'python: lint'
(cd python && .venv/bin/ruff check . ../jobs/lambda && .venv/bin/ruff format --check . ../jobs/lambda)

step 'python: tests (the whole suite in one process)'
(cd python && .venv/bin/python -m pytest -q)

printf '\nall checks passed\n'
