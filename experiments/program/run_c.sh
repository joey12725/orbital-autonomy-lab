#!/usr/bin/env bash
# Experiment C (protocol OAL-CPU-01, section 4): does a numerical ranker exercise useful
# judgment about stale messages?
#
#   experiments/program/run_c.sh dev  [--workers N] [--parents N] [--demo-parents N]
#                                     [--train-seeds 2101[,2102,2103]] [--epochs N]
#   experiments/program/run_c.sh eval [--workers N] [--tier 1024|512|256]
#
# One command runs the whole experiment: the R*age comparison on the 128 judgment-development
# parents (dev only; it rewrites experiments/program/frozen/rstar_age.json), the four-salt focal
# demonstrations, 3 information treatments x training seeds, the validation threshold choice,
# the evaluation of 15 policies on every parent x 8 cells, and the analysis (analysis.json,
# report.md). Development output never carries a verdict; an eval tier below 1,024 parents is a
# pilot. eval runs from a clean, committed tree with the protocol's demonstrations (4,096
# parents), seeds (2101-2103) and epochs (60), and needs the frozen rstar_age.json.
#
# Arguments and environment (OAL_PYTHON, OAL_BIN, CARGO_TARGET_DIR, OAL_RUNS) are common to
# every runner: see experiments/program/common.sh. `oal-judgment` is taken from OAL_BIN's
# directory. --workers caps both the native workers and the torch threads (at 8).
set -euo pipefail
# shellcheck source=experiments/program/common.sh
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

program_init c "" "$@"
extra=()
set -- "${PROGRAM_REST[@]+"${PROGRAM_REST[@]}"}"
while [[ $# -gt 0 ]]; do
    case $1 in
    --demo-parents | --train-seeds | --epochs)
        [[ $PROGRAM_SPLIT == dev ]] || { echo "$1 is for development runs only" >&2; exit 2; }
        extra+=("$1" "$2"); shift 2 ;;
    --tier)
        [[ $PROGRAM_SPLIT == eval ]] || { echo "--tier is for eval runs only" >&2; exit 2; }
        case $2 in 1024 | 512 | 256) ;; *) echo "--tier is 1024, 512 or 256" >&2; exit 2 ;; esac
        extra+=(--parents "$2"); shift 2 ;;
    *) program_usage ;;
    esac
done
program_require_clean
program_rstar >/dev/null

case $PROGRAM_SPLIT in
dev)
    [[ -n $PROGRAM_PARENTS ]] && extra+=(--parents "$PROGRAM_PARENTS")
    ;;
eval)
    [[ -f $PROGRAM_ROOT/experiments/program/frozen/rstar_age.json ]] || {
        echo "experiments/program/frozen/rstar_age.json is missing: run run_c.sh dev first" >&2
        exit 2
    }
    extra+=(--scored)
    ;;
esac

echo "== experiment C, $PROGRAM_SPLIT, $PROGRAM_WORKERS workers, output $PROGRAM_OUT" >&2
program_build
JUDGMENT_BIN=$(dirname "$OAL_BIN")/oal-judgment
[[ -x $JUDGMENT_BIN ]] || { echo "no oal-judgment next to $OAL_BIN" >&2; exit 2; }
mkdir -p "$PROGRAM_OUT"
program_py -m oal.program.c_judgment run --split "$PROGRAM_SPLIT" --out "$PROGRAM_OUT" \
    --bin "$JUDGMENT_BIN" --threads "$PROGRAM_WORKERS" "${extra[@]+"${extra[@]}"}"
echo "== done: $PROGRAM_OUT/report.md" >&2
