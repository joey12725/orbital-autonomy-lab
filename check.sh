#!/usr/bin/env bash
# One gate for the whole repository: format, lint, Rust tests (workspace, fleet sampler and
# release conformance), the native Python module, Python lint and tests.
# CPU only. No GPU, model download, credential or network service is needed once
# dependencies are fetched. Pass --fast to skip the release-mode suite.
#
# The native module is built into this checkout's python/.venv. Git worktrees that use the main
# checkout's environment share it: run the full gate from the checkout whose module you mean to
# test.
# OAL_PYTHON=<interpreter> runs the Python steps with another environment (for example the main
# checkout's venv from a git worktree, which has none). The module is then never installed
# there: it is built as a wheel into the target directory, unpacked into pyext/ beside it and
# put first on PYTHONPATH for the tests.
#
# One build per profile. Every cargo step runs with the same environment (PYO3_PYTHON and the
# path-remapping CARGO_ENCODED_RUSTFLAGS and CFLAGS of experiments/program/common.sh are set once, for the
# whole script), and clippy runs once over the whole workspace with oal-py included. Two clippy runs, one without oal-py and one of oal-py alone, resolve dependency
# features differently (pyo3's macros need more of syn than serde's do), so the second run
# re-checked serde and every oal crate. No crate has features of its own, so one run lints
# exactly the same code. The release conformance run and the native module still build
# separately: they are the release profile, the tests are the test profile.
#
# Temporary files of the Rust and Python tests go to $OAL_TEST_TMPDIR (default: tmp/ in the
# cargo target directory), not /tmp, which can be a small RAM disk.
#
# A summary of every step's wall time and CPU time (user + system of the step's processes)
# prints at the end, also when a step fails.
set -euo pipefail
cd "$(dirname "$0")"
export PATH="$HOME/.cargo/bin:$PATH"
fast=0
[[ ${1:-} == --fast ]] && fast=1

own_py="$PWD/python/.venv/bin/python"
py="${OAL_PYTHON:-$own_py}"
if [[ ! -x $py ]]; then
    echo "no Python at $py: run \`uv sync --all-extras\` in python/, or set OAL_PYTHON" >&2
    exit 1
fi
bin="$(dirname "$py")"  # maturin and ruff come from the same environment
export PYO3_PYTHON="$py"
# Every cargo and maturin step builds the way the experiment runners do (program_cargo_env in
# experiments/program/common.sh): the release binaries and the native module come out
# byte-identical whatever this checkout's path, and every step shares the one set of flags.
# shellcheck source=experiments/program/common.sh
source experiments/program/common.sh
program_cargo_env
target="$(realpath -m "$CARGO_TARGET_DIR")"
TMPDIR="${OAL_TEST_TMPDIR:-$target/tmp}"
mkdir -p "$TMPDIR"
export TMPDIR

# ---- step timing ------------------------------------------------------------------------
names=()
walls=()
cpus=()
current=""
t_wall=0
t_cpu=0
cpu_now=0
times_file="$TMPDIR/check-times.$$"

# Sets cpu_now to the user + system seconds of every waited-for child so far. Call it
# directly, never inside $(...): `times` in a subshell sees only the subshell's children.
children_cpu() {
    times >"$times_file"
    cpu_now=$(awk 'NR == 2 {
        n = split($0, f, " "); s = 0
        for (i = 1; i <= n; i++) { split(f[i], p, "m"); s += p[1] * 60 + p[2] }
        printf "%.2f", s
    }' "$times_file")
}

finish_step() {
    [[ -n $current ]] || return 0
    names+=("$current")
    walls+=("$(awk -v a="$t_wall" -v b="$EPOCHREALTIME" 'BEGIN { printf "%.1f", b - a }')")
    children_cpu
    cpus+=("$(awk -v a="$t_cpu" -v b="$cpu_now" 'BEGIN { printf "%.1f", b - a }')")
    current=""
}

step() {
    finish_step
    current="$*"
    t_wall=$EPOCHREALTIME
    children_cpu
    t_cpu=$cpu_now
    printf '\n== %s\n' "$*"
}

summary() {
    local rc=$?
    local failed=$current
    finish_step
    rm -f "$times_file"
    printf '\n== step timing (wall s, CPU s; load average now %s)\n' "$(cut -d' ' -f1-3 /proc/loadavg)"
    local i
    for i in "${!names[@]}"; do
        printf '%8s %8s  %s\n' "${walls[$i]}" "${cpus[$i]}" "${names[$i]}"
    done
    if ((rc != 0)); then
        printf '\nFAILED in step: %s\n' "${failed:-setup}"
    fi
}
trap summary EXIT

# experiments/fleet is a standalone package (own lockfile) that the workspace uses as a path
# dependency. Inside a checkout nested in another one (for example a nested git worktree), cargo
# resolves its manifest to the outer workspace and refuses it. Its format and test steps then
# run on a copy outside the tree: the same sources, lockfile and commands.
fleet="$PWD/experiments/fleet"
if ! cargo metadata --manifest-path "$fleet/Cargo.toml" --format-version 1 --no-deps \
    >/dev/null 2>&1; then
    copy="$TMPDIR/fleet-standalone"
    mkdir -p "$copy"
    # rsync keeps modification times, so cargo reuses the copy's build on the next run.
    rsync -a --delete --exclude /target "$fleet/" "$copy/"
    fleet="$copy"
    echo "note: experiments/fleet resolves to an enclosing workspace; using a copy at $fleet"
fi

step 'rust: format'
cargo fmt -- --check
cargo fmt --manifest-path "$fleet/Cargo.toml" -- --check

step "rust: lint (the whole workspace, oal-py against $PYO3_PYTHON)"
cargo clippy --workspace --all-targets -- -D warnings

step 'rust: tests'
cargo test --workspace --exclude oal-py

step 'fleet sampler: tests (standalone package, own lockfile)'
cargo test --locked --manifest-path "$fleet/Cargo.toml"

if ((!fast)); then
    step 'rust: release tests (fixtures and digests must not depend on the profile)'
    cargo test --release -p oal-conformance
fi

# The Python tests that drive the command line skip themselves when it is not built.
step 'rust: release command line (the Python tests run it)'
cargo build --release -p oal-cli

if [[ $py == "$own_py" ]]; then
    step 'python: native module (oal_engine, installed into python/.venv)'
    (cd python && "$bin/maturin" develop --release --quiet \
        --manifest-path ../crates/oal-py/Cargo.toml)
else
    step "python: native module (oal_engine, a private wheel on PYTHONPATH; $py untouched)"
    rm -rf "$target/wheels" "$target/pyext"
    "$bin/maturin" build --release --quiet --manifest-path crates/oal-py/Cargo.toml \
        -o "$target/wheels"
    wheels=("$target"/wheels/*.whl)
    "$py" -m zipfile -e "${wheels[0]}" "$target/pyext"
    export PYTHONPATH="$target/pyext${PYTHONPATH:+:$PYTHONPATH}"
fi

step 'python: lint'
(cd python && "$bin/ruff" check . ../jobs/lambda && "$bin/ruff" format --check . ../jobs/lambda)

# The evidence report builds strictly here: a figure whose text leaves its box, or any part
# that cannot be drawn, fails (a normal build draws it with a note and a line on stderr).
step 'python: tests (the whole suite in one process)'
(cd python && OAL_REPORT_STRICT=1 OAL_BIN="${OAL_BIN:-$target/release/oal}" "$py" -m pytest -q -rs)

finish_step
for tool in "${NODE:-node}" "${CHROMIUM:-chromium}"; do
    command -v "$tool" >/dev/null || echo "note: $tool is not installed; the viewer tests that need it did not exercise the viewer"
done
printf '\nall checks passed\n'
