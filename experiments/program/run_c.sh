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
# report.md, manifest.json). Development output never carries a verdict.
#
# Every C run is a PILOT (study_status "pilot" on every row and table): the rankers are trained
# on a private demonstration set this run builds (one judgment focal decision per parent), not
# on the frozen, audited Experiment F corpus with a judgment stratum that section 4 requires
# (F ruling 6, deviation log entries 54-55). An eval tier below 1,024 parents is a pilot for
# that reason too. The models and thresholds are fitted inside the run that scores them;
# manifest.json records their hashes. A rerun resumes: it reads back rows and loads rankers it
# already produced from the same inputs, and a held-out rerun refuses to refit models or
# thresholds once its evaluation rows exist. A dev run draws its private demonstrations from the
# integration namespace (1000-1999, at most 1,000 parents), never from the shared
# demonstrations stream, whose parents are F's production corpus. Either way C takes its
# partition from F's own assignment: it trains on F-train parents, chooses thresholds on F-dev
# parents and never generates a parent F assigns to its test split or hardware holdout; eval
# reads F's frozen train and dev partitions (parents.json of the sealed corpus).
#
# Like every runner, C binds its run directory to the one program freeze record
# (program_freeze), which must hold this oal-judgment's SHA-256. eval runs from a clean,
# committed tree with the registered training seeds (2101-2103), 60 epochs and the default
# private demonstration set; it refuses to start without Experiment F's sealed, audited
# production corpus ($OAL_RUNS/program/f/eval/freeze.json at status frozen, with a judgment
# stratum and sealed partitions: the run plan seals the corpus before C), and needs a frozen
# rstar_age.json refitted (run_c.sh dev, committed) with the same family and oal-judgment
# binary; it refuses a stale one. The frozen R* (frozen/rstar.json) is passed to oal-judgment
# as --rstar; both refuse an R* other than edf_pull, the rule C's construction is built on.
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
program_freeze
if [[ $PROGRAM_SPLIT == eval ]]; then
    extra+=(--f-corpus "$(realpath -m "${OAL_RUNS:-$PROGRAM_ROOT/runs}")/program/f/eval")
fi
program_py -m oal.program.c_judgment run --split "$PROGRAM_SPLIT" --out "$PROGRAM_OUT" \
    --bin "$JUDGMENT_BIN" --threads "$PROGRAM_WORKERS" --freeze "$PROGRAM_FREEZE_RECORD" \
    "${extra[@]+"${extra[@]}"}"
echo "== done: $PROGRAM_OUT/report.md" >&2
