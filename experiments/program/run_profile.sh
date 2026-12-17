#!/usr/bin/env bash
# The execution profile of protocol OAL-CPU-01 (docs/preregistration.md, section 8).
#
#   experiments/program/run_profile.sh [--dry-run] [options of python -m oal.program.profile]
#
# Builds the release binaries and the native module the program's one way (common.sh
# program_build, unless OAL_BIN is given) and profiles identical workloads of every runner at
# 1, 6, 12 and 24 workers, three warmed repetitions each, on the first 64 parents of the
# `integration` namespace of seeds.toml (any other namespace is refused). Writes
# $OAL_RUNS/program/profile/profile.json (schema oal.program.profile/1, evidence measured) and
# profile.md. --dry-run prints the plan and runs nothing. Run it on a quiet host: the record says
# when other load exceeded two cores. Exit 0 done, 2 refused, 3 an event digest differs between
# worker counts, repetitions, capture settings or the batch path, 1 a runner failed.
#
# Environment (OAL_PYTHON, OAL_BIN, CARGO_TARGET_DIR, OAL_RUNS) as for every runner: see
# experiments/program/common.sh.
set -euo pipefail
# shellcheck source=experiments/program/common.sh
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

DRY=0
ARGS=()
for a in "$@"; do
    case $a in
    --dry-run) DRY=1 ;;
    -h | --help) sed -n '2,16p' "$0" | sed 's/^# \{0,1\}//' >&2; exit 2 ;;
    --oal-bin | --out | --oal-bin=* | --out=*)
        echo "run_profile.sh sets --oal-bin and --out itself (use OAL_BIN and OAL_RUNS)" >&2
        exit 2
        ;;
    *) ARGS+=("$a") ;;
    esac
done

# The profile is not one of the six experiments: it writes no row any analysis reads, so it
# needs no freeze record, and program_build treats it as a development build.
PROGRAM_LETTER=profile
PROGRAM_SPLIT=profile
PROGRAM_WORKERS=1
PROGRAM_PARENTS=
PROGRAM_PY=${OAL_PYTHON:-$(program_default_python)}
if [[ ! -x $PROGRAM_PY ]] && ! command -v "$PROGRAM_PY" >/dev/null; then
    echo "no Python at $PROGRAM_PY: create python/.venv or set OAL_PYTHON" >&2
    exit 2
fi
OUT=${OAL_RUNS:-$PROGRAM_ROOT/runs}/program/profile

if [[ $DRY == 1 ]]; then
    program_py -m oal.program.profile --plan "${ARGS[@]+"${ARGS[@]}"}"
    exit $?
fi
# Refuses a bad argument (another namespace included) before building anything.
program_py -m oal.program.profile --plan "${ARGS[@]+"${ARGS[@]}"}" >/dev/null

program_build
echo "== execution profile: $OUT (binaries beside $OAL_BIN)" >&2
mkdir -p "$OUT"
program_py -m oal.program.profile --oal-bin "$OAL_BIN" --out "$OUT" "${ARGS[@]+"${ARGS[@]}"}"
