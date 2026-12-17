# Shared by run_a.sh to run_f.sh: one argument convention, one environment
# and one output layout for every experiment runner of protocol OAL-CPU-01. Sourced, not
# executed.
#
# Arguments (every runner):
#   dev|eval              the seed split; the parents come from experiments/program/seeds.toml
#   --workers N           parallel workers (default 8)
#   --parents N           development only: the first N parents of the dev namespace
# Runner-specific flags are left in PROGRAM_REST for the runner to parse.
#
# Environment (every runner):
#   OAL_PYTHON        interpreter with numpy (default: python/.venv/bin/python of this checkout;
#                     in a git worktree without one, the main checkout's python/.venv. Python
#                     always runs from this checkout's python/, so `oal` imports from here)
#   OAL_BIN           the `oal` binary; `oal-mission` and `oal-judgment` are taken from the same directory
#                     (default: cargo build --release -p oal-cli into CARGO_TARGET_DIR)
#   CARGO_TARGET_DIR  build directory when OAL_BIN is unset (default: target/ of this checkout)
#   OAL_RUNS          root of all run outputs (default: runs/ of this checkout, git-ignored)
#
# Output: $OAL_RUNS/program/<letter>/<split>/ for experiment <letter> (a to f).
#
# The held-out (eval) split refuses a dirty work tree in every runner, so the scored commit is
# the one recorded, and runs only as a study of run_all.sh (program_require_clean). Every runner checks the one program freeze record (program_freeze) before it
# writes a row.

PROGRAM_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
PROGRAM_FROZEN=$PROGRAM_ROOT/experiments/program/frozen/rstar.json
# The binaries and the native module read scenarios/ and experiments/ of this checkout,
# resolved at run time (oal_scenario::repo_dir), never a path compiled into them.
export OAL_REPO=$PROGRAM_ROOT

# The one way the release binaries (oal, oal-mission, oal-judgment) and the native module
# oal_engine are built, by program_build and program_native here and by check.sh: cargo (or
# maturin) --release with RUSTFLAGS that remap the checkout, the target directory and the cargo
# home to fixed names, and CFLAGS that do the same for the C and assembly a dependency's build
# script compiles (blake3). A build's identity is the SHA-256 of its bytes (freeze.py BINARIES,
# native_sha256), so it must not depend on where the checkout is: the same commit built in two
# checkouts at different paths gives byte-identical binaries and extension (amendment 1 of
# docs/amendments.md binds runs to the build). The rustc flags go to cargo as
# CARGO_ENCODED_RUSTFLAGS (one flag per 0x1f-separated field), which cargo reads before
# RUSTFLAGS and never splits on whitespace; RUSTFLAGS is unset and any CFLAGS already set are
# replaced, for the same reason. CFLAGS has no reliable escaping, so a checkout, target
# directory or cargo home whose path holds whitespace is refused with a clear message.
# OAL_BUILD_SCHEME names this scheme in the freeze record; an evaluation freeze refuses
# binaries built any other way.
PROGRAM_BUILD_SCHEME=release-remapped/1
program_cargo_env() {
    export CARGO_TARGET_DIR=${CARGO_TARGET_DIR:-$PROGRAM_ROOT/target}
    local root target home from rust=() c=()
    root=$(cd "$PROGRAM_ROOT" && pwd -P)
    target=$(realpath -m "$CARGO_TARGET_DIR")
    home=$(realpath -m "${CARGO_HOME:-$HOME/.cargo}")
    for from in "$PROGRAM_ROOT" "$root" "$target" "$home"; do
        if [[ $from =~ [[:space:]] ]]; then
            echo "cannot build at '$from': the path holds whitespace, which the path-remapping" \
                "build flags cannot carry (CFLAGS has no escaping). Use a checkout, target" \
                "directory (CARGO_TARGET_DIR) and cargo home (CARGO_HOME) without spaces." >&2
            exit 2
        fi
    done
    # A checkout inside the target directory or the cargo home would be remapped under /target
    # or /cargo instead of /oal, so its binaries would differ from every other checkout's.
    for from in "$target" "$home"; do
        if [[ $root/ == "$from"/* || $PROGRAM_ROOT/ == "$from"/* ]]; then
            echo "cannot build at '$root': the checkout lies inside '$from', so the build would" \
                "not be the same as any other checkout's. Use a checkout outside the target" \
                "directory (CARGO_TARGET_DIR) and the cargo home (CARGO_HOME)." >&2
            exit 2
        fi
    done
    # rustc and gcc use the last prefix that matches, so the most specific comes last.
    local -a map=("$home=/cargo")
    [[ $PROGRAM_ROOT != "$root" ]] && map+=("$PROGRAM_ROOT=/oal")
    map+=("$root=/oal" "$target=/target")
    for from in "${map[@]}"; do
        rust+=("--remap-path-prefix=$from")
        c+=("-ffile-prefix-map=$from")
    done
    unset RUSTFLAGS
    CARGO_ENCODED_RUSTFLAGS=$(IFS=$'\x1f'; echo "${rust[*]}")
    export CARGO_ENCODED_RUSTFLAGS
    export CFLAGS="${c[*]}"
    export OAL_BUILD_SCHEME=$PROGRAM_BUILD_SCHEME
}

# program_init LETTER EXTRA_SPLITS "$@": parses the common arguments and sets PROGRAM_SPLIT,
# PROGRAM_WORKERS, PROGRAM_PARENTS (empty for all), PROGRAM_REST (array), PROGRAM_PY,
# PROGRAM_OUT. EXTRA_SPLITS is a space-separated list of runner-specific modes besides dev and
# eval (for example "smoke"), or "".
program_init() {
    local letter=$1 extra=$2
    shift 2
    PROGRAM_LETTER=$letter
    PROGRAM_SPLIT=${1:-}
    case " dev eval $extra " in
    *" $PROGRAM_SPLIT "*) [[ -n $PROGRAM_SPLIT ]] || program_usage ;;
    *) program_usage ;;
    esac
    shift
    PROGRAM_WORKERS=8
    PROGRAM_PARENTS=
    PROGRAM_REST=()
    while [[ $# -gt 0 ]]; do
        case $1 in
        --workers) PROGRAM_WORKERS=$2; shift 2 ;;
        --parents) PROGRAM_PARENTS=$2; shift 2 ;;
        *) PROGRAM_REST+=("$1"); shift ;;
        esac
    done
    [[ $PROGRAM_WORKERS =~ ^[1-9][0-9]*$ ]] || { echo "--workers needs a positive integer" >&2; exit 2; }
    if [[ -n $PROGRAM_PARENTS ]]; then
        [[ $PROGRAM_PARENTS =~ ^[1-9][0-9]*$ ]] || { echo "--parents needs a positive integer" >&2; exit 2; }
        [[ $PROGRAM_SPLIT == dev ]] || { echo "--parents is for development runs only" >&2; exit 2; }
    fi
    PROGRAM_PY=${OAL_PYTHON:-$(program_default_python)}
    if [[ ! -x $PROGRAM_PY ]] && ! command -v "$PROGRAM_PY" >/dev/null; then
        echo "no Python at $PROGRAM_PY: create python/.venv or set OAL_PYTHON" >&2
        exit 2
    fi
    PROGRAM_OUT=${OAL_RUNS:-$PROGRAM_ROOT/runs}/program/$letter/$PROGRAM_SPLIT
}

# This checkout's python/.venv interpreter; in a git worktree that has none, the main
# checkout's (the worktree's common git directory's parent).
program_default_python() {
    local own=$PROGRAM_ROOT/python/.venv/bin/python common main
    if [[ -x $own ]]; then echo "$own"; return; fi
    common=$(git -C "$PROGRAM_ROOT" rev-parse --path-format=absolute --git-common-dir 2>/dev/null) || common=
    main=${common%/.git}
    if [[ -n $common && -x $main/python/.venv/bin/python ]]; then
        echo "$main/python/.venv/bin/python"
    else
        echo "$own"
    fi
}

# Refuses a held-out run from a dirty work tree (OAL_ALLOW_DIRTY=1 overrides; the run is then
# recorded as not frozen), and a held-out run that is not a study of run_all.sh: it runs only
# under its launcher while run_all.sh holds the program lock (python -m oal.program.launch
# under-lock), so every held-out attempt is counted and one writer runs at a time. Call before
# running anything.
program_require_clean() {
    if [[ $PROGRAM_SPLIT == eval ]]; then
        program_py -m oal.program.launch under-lock \
            --steps "$(realpath -m "${OAL_RUNS:-$PROGRAM_ROOT/runs}")/program/steps.jsonl" || exit 2
    fi
    PROGRAM_DIRTY=$(git -C "$PROGRAM_ROOT" status --porcelain | wc -l)
    if [[ $PROGRAM_SPLIT == eval && $PROGRAM_DIRTY -ne 0 && ${OAL_ALLOW_DIRTY:-0} != 1 ]]; then
        echo "eval runs on a frozen commit; the work tree has uncommitted changes" >&2
        exit 2
    fi
}

# The one freeze record of the program (python/oal/program/freeze.py), checked by every runner
# before it writes a row: writes or resumes $OAL_RUNS/program/freeze.json (freeze-dev.json for
# dev, smoke and other development modes) and binds the run directory (default PROGRAM_OUT) to
# its fingerprint in freeze-binding.json. eval refuses a different build. Call after
# program_build. Sets PROGRAM_FREEZE_RECORD to the record's path: the record holds the SHA-256
# of each binary (binaries_sha256), the build identity every `oal sweep` row carries and checks
# with --freeze.
program_freeze() {
    local dir=${1:-$PROGRAM_OUT} mode=dev runs
    [[ $PROGRAM_SPLIT == eval ]] && mode=eval
    runs=$(realpath -m "${OAL_RUNS:-$PROGRAM_ROOT/runs}")/program
    PROGRAM_FREEZE_RECORD=$runs/freeze-dev.json
    [[ $mode == eval ]] && PROGRAM_FREEZE_RECORD=$runs/freeze.json
    local extra=()
    if [[ -n ${OAL_DECISION_RECORD:-} ]]; then extra=(--decision-record "$(realpath "$OAL_DECISION_RECORD")"); fi
    program_py -m oal.program.freeze --mode "$mode" --runs "$runs" --oal-bin "$OAL_BIN" \
        --workers "$PROGRAM_WORKERS" --bind "$PROGRAM_LETTER" --run-dir "$(realpath -m "$dir")" \
        "${extra[@]+"${extra[@]}"}"
}

program_usage() {
    sed -n '2,8p' "$0" | sed 's/^# \{0,1\}//' >&2
    exit 2
}

# Runs Python from python/ so `oal` imports from this checkout.
program_py() { (cd "$PROGRAM_ROOT/python" && "$PROGRAM_PY" "$@"); }

# The parents of a registry namespace, comma-separated, cut to PROGRAM_PARENTS when set.
program_seeds() {
    local s
    s=$(program_py -m oal.program.seeds --list "$1")
    if [[ -n $PROGRAM_PARENTS ]]; then s=$(echo "$s" | cut -d, -f"1-$PROGRAM_PARENTS"); fi
    echo "$s"
}

# Sets OAL_BIN and PROGRAM_MISSION_BIN, building them (program_cargo_env) when OAL_BIN is unset.
# A build is identified by the SHA-256 of its binary (the freeze record holds it), so a held-out
# (eval) run accepts a prebuilt OAL_BIN only when its binaries are the ones this clean tree
# builds: the frozen binary is then known to come from the frozen commit. That build does not
# depend on the checkout's path, so a binary pinned in a committed frozen file matches it in
# any fresh clone of the commit.
program_build() {
    local given=${OAL_BIN:-}
    if [[ -z $given || $PROGRAM_SPLIT == eval ]]; then
        [[ -d $HOME/.cargo/bin ]] && PATH="$HOME/.cargo/bin:$PATH"
        program_cargo_env
        (cd "$PROGRAM_ROOT" && cargo build --release -q -p oal-cli --bins)
        OAL_BIN=$CARGO_TARGET_DIR/release/oal
    fi
    if [[ -n $given && $given != "$OAL_BIN" ]]; then
        local name
        for name in oal oal-mission oal-judgment; do
            program_same_binary "$(dirname "$given")/$name" "$(dirname "$OAL_BIN")/$name" || {
                echo "eval: OAL_BIN $given is not the build of this tree ($name differs from" \
                    "the one cargo builds from the frozen commit); unset OAL_BIN" >&2
                exit 2
            }
        done
    fi
    PROGRAM_MISSION_BIN=$(dirname "$OAL_BIN")/oal-mission
    [[ -z $given || $PROGRAM_SPLIT == eval ]] && program_native
    return 0
}

# program_tree_build: builds this tree's release binaries the program's one way and prints their
# directory (what program_build compares a given OAL_BIN with).
program_tree_build() {
    [[ -d $HOME/.cargo/bin ]] && PATH="$HOME/.cargo/bin:$PATH"
    program_cargo_env
    (cd "$PROGRAM_ROOT" && cargo build --release -q -p oal-cli --bins) >&2
    echo "$CARGO_TARGET_DIR/release"
}

# Builds the native module oal_engine (crates/oal-py) from this tree as a private wheel and puts
# it first on PYTHONPATH, as check.sh does, so D and F run (and the freeze record hashes, as
# native_module) the engine of this build rather than whatever the interpreter has installed.
# Called by program_build whenever it builds the binaries (always for eval). The unpacked module
# goes to CARGO_TARGET_DIR/program-pyext/<sha256 prefix of the module's files>/, so concurrent
# runners share it and never replace a module another runner has loaded. maturin is taken from
# PATH or from beside the interpreter. It is built once per run: a runner started by a run that
# built it from the same clean commit (run_all.sh, then freeze.sh and each study) finds it first
# on PYTHONPATH and builds nothing (PROGRAM_NATIVE_SOURCE names that commit). Uncommitted build
# inputs always build again.
program_native() {
    local maturin wheels tmp sha src
    program_cargo_env
    src=$(program_native_source)
    if [[ -n $src && ${PROGRAM_NATIVE_SOURCE:-} == "$src" && -n ${PROGRAM_NATIVE_SHA:-} &&
        -d $CARGO_TARGET_DIR/program-pyext/$PROGRAM_NATIVE_SHA &&
        ${PYTHONPATH:-}: == "$CARGO_TARGET_DIR/program-pyext/$PROGRAM_NATIVE_SHA:"* ]]; then
        return 0
    fi
    maturin=$(command -v maturin || true)
    [[ -n $maturin ]] || maturin=$(dirname "$PROGRAM_PY")/maturin
    [[ -x $maturin ]] || { echo "maturin not found (PATH or beside $PROGRAM_PY): cannot build oal_engine" >&2; exit 2; }
    wheels=$CARGO_TARGET_DIR/program-wheels.$$
    tmp=$CARGO_TARGET_DIR/program-pyext/tmp.$$
    rm -rf "$wheels" "$tmp"
    (cd "$PROGRAM_ROOT" && "$maturin" build --release --quiet \
        --manifest-path crates/oal-py/Cargo.toml -o "$wheels") >&2
    "$PROGRAM_PY" -m zipfile -e "$(ls "$wheels"/*.whl | head -n 1)" "$tmp"
    rm -rf "$wheels"
    sha=$("$PROGRAM_PY" - "$tmp" <<'PY'
import hashlib, pathlib, sys
# The module's own files only: the wheel's metadata carries a fresh SBOM serial number per build.
pkg = pathlib.Path(sys.argv[1]) / "oal_engine"
h = hashlib.sha256()
for p in sorted(pkg.rglob("*")):
    if p.is_file() and "__pycache__" not in p.parts:
        h.update(str(p.relative_to(pkg)).encode() + b"\0" + p.read_bytes())
print(h.hexdigest()[:16])
PY
)
    if [[ -d $CARGO_TARGET_DIR/program-pyext/$sha ]]; then
        rm -rf "$tmp"
    else
        mv -T "$tmp" "$CARGO_TARGET_DIR/program-pyext/$sha" 2>/dev/null || rm -rf "$tmp"
    fi
    export PYTHONPATH="$CARGO_TARGET_DIR/program-pyext/$sha${PYTHONPATH:+:$PYTHONPATH}"
    export PROGRAM_NATIVE_SHA=$sha PROGRAM_NATIVE_SOURCE=$src
}

# program_native_source: the commit the native module is built from when its build inputs
# (crates/, the cargo manifests and toolchain files) are clean; empty otherwise.
program_native_source() {
    local rev
    rev=$(git -C "$PROGRAM_ROOT" rev-parse --verify -q HEAD 2>/dev/null) || return 0
    [[ -z $(git -C "$PROGRAM_ROOT" status --porcelain -- crates Cargo.toml Cargo.lock \
        rust-toolchain rust-toolchain.toml .cargo 2>/dev/null) ]] && echo "$rev"
    return 0
}

# program_same_binary A B: succeeds when both files exist and have the same SHA-256.
program_same_binary() {
    [[ -f $1 && -f $2 ]] || return 1
    "$PROGRAM_PY" - "$1" "$2" <<'PY'
import hashlib, sys
a, b = (hashlib.sha256(open(p, "rb").read()).hexdigest() for p in sys.argv[1:3])
sys.exit(0 if a == b else 1)
PY
}

# The frozen strongest rule R* (the `rstar` spec of experiments/program/frozen/rstar.json,
# written by run_a.sh dev). Fails when it is missing.
program_rstar() {
    [[ -f $PROGRAM_FROZEN ]] || { echo "$PROGRAM_FROZEN is missing: run run_a.sh dev first" >&2; exit 2; }
    "$PROGRAM_PY" - "$PROGRAM_FROZEN" <<'PY'
import json, sys
try:
    d = json.load(open(sys.argv[1]))
except (OSError, ValueError) as e:
    d = {"error": str(e)}
if d.get("schema") != "oal.program.a.rstar/1" or not isinstance(d.get("rstar"), str):
    print(f"{sys.argv[1]}: expected schema oal.program.a.rstar/1 with an `rstar` spec",
          file=sys.stderr)
    sys.exit(2)
print(d["rstar"])
PY
}
