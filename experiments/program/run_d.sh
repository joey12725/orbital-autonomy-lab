#!/usr/bin/env bash
# Experiment D: equal-interaction RL pilots (protocol OAL-CPU-01, section 5).
#
#   experiments/program/run_d.sh dev|eval [--workers N]                # the unified form (below)
#   experiments/program/run_d.sh calibrate [--decisions 20000]        # setup measurement
#   experiments/program/run_d.sh harness [--decisions N] [--eval-parents N]   # harness check
#   experiments/program/run_d.sh pilot [--tier full|3101-3102|3101] [--cap-min M]
#
# calibrate: 20,000 submitted decisions per method (Independent Double DQN, IPPO, recurrent
#   IPPO) through the full training path on integration parents, the three methods running
#   concurrently as in the pilot, unregistered trainer seed 3999; weights discarded (ruling 7).
#   Prints decisions per second, the time split and the projected wall time of the nine runs.
# harness: a shortened end-to-end check (train, checkpoint, evaluate, R*, restart check,
#   analysis) on integration parents with trainer seed 3999. Never touches the registered
#   trainer seeds 3101-3103 or the 256 RL-evaluation parents. Labelled a harness check.
# pilot: the registered pilot, on a frozen commit only. R* on the 256 RL-evaluation parents
#   400000-400255, then matched three-method blocks of trainer seeds 3101, 3102, 3103 in that
#   order, three runs at a time (two torch threads each), 1,000,000 submitted decisions per run,
#   initial and final greedy evaluation on the same 256 parents, then the analysis. --tier picks
#   a reduced tier of the drop order (3101-3102 or 3101; smaller tiers are incomplete pilots).
#   The pilot is uncapped: without --cap-min no deadline reaches a trainer (rulings G and H).
#   --cap-min, a documented contingency's training cap (positive; run_all.sh passes its window
#   less 3 minutes), stops the training blocks: a run still training at the cap is
#   checkpointed, marked incomplete and never evaluated, and a later block is not started. Rerunning the same command resumes
#   every run from its checkpoint after checking its fingerprint. The checkpoint restart check
#   runs first; one that is not equivalent blocks the pilot (exit 3) before R* or any trainer
#   seed touches the 256 parents. R* rows and the restart check are reused only from the same
#   build (commit, native module, oal binary, families) and recomputed otherwise. The analysis
#   labels a directory a harness check, without the section 5 caption, unless the restart check
#   is equivalent, the tree was clean and every run is a pilot run at 1,000,000 decisions, and
#   refuses mixed provenance across the plan, R* rows, restart check and runs.
#
# dev and eval are the arguments every runner takes (run_all.sh calls them): dev is calibrate
# (the development measurement the run plan sizes D from), eval is pilot, at the tier
# OAL_D_SEEDS names (3101,3102,3103 full; 3101,3102; 3101) unless --tier is given.
#
# Output: $OAL_RUNS/program/d/dev/<calibrate|harness>/ and $OAL_RUNS/program/d/eval/pilot/
# (default runs/, git-ignored). Environment as for every runner (experiments/program/common.sh):
# OAL_PYTHON, OAL_BIN, CARGO_TARGET_DIR, OAL_RUNS. --workers is not used: the thread budget is
# fixed by the protocol (three trainers, two torch threads each).
set -euo pipefail
# shellcheck source=experiments/program/common.sh
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

program_init d "calibrate harness pilot" "$@"
mode=$PROGRAM_SPLIT
case $mode in
dev) mode=calibrate ;;
eval)
    mode=pilot
    if [[ " ${PROGRAM_REST[*]-} " != *" --tier "* && -n ${OAL_D_SEEDS:-} ]]; then
        # The tier whose registered trainer seeds these are (oal.rl.pilot.TIERS, read from the
        # seed registry).
        tier=$(program_py -c 'import sys
from oal.rl.pilot import TIERS
print(next((k for k, v in TIERS.items() if ",".join(map(str, v)) == sys.argv[1]), ""))' \
            "$OAL_D_SEEDS")
        [[ -n $tier ]] || {
            echo "OAL_D_SEEDS=$OAL_D_SEEDS is not a tier of the drop order" >&2
            exit 2
        }
        PROGRAM_REST+=(--tier "$tier")
    fi
    ;;
esac
case $mode in
calibrate | harness) PROGRAM_SPLIT=dev ;;
pilot) PROGRAM_SPLIT=eval ;;
*) program_usage ;;
esac
[[ -z $PROGRAM_PARENTS ]] || { echo "--parents does not apply to experiment D" >&2; exit 2; }
program_require_clean

root=${OAL_RUNS:-$PROGRAM_ROOT/runs}/program/d/$PROGRAM_SPLIT/$mode
mkdir -p "$root"
commit=$(git -C "$PROGRAM_ROOT" rev-parse HEAD 2>/dev/null || echo unknown)
echo "== experiment D $mode, commit $commit, output $root" >&2

program_build
export OAL_BIN
program_freeze "$root"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 RAYON_NUM_THREADS=1

case $mode in
calibrate)
    program_py -m oal.rl.pilot calibrate --out "$root" --oal-bin "$OAL_BIN" \
        "${PROGRAM_REST[@]+"${PROGRAM_REST[@]}"}" | tee "$root/calibration.txt"
    ;;
harness)
    program_py -m oal.rl.pilot harness --out "$root" --oal-bin "$OAL_BIN" \
        "${PROGRAM_REST[@]+"${PROGRAM_REST[@]}"}"
    program_py -m oal.program.d_rl "$root" --out "$root/report"
    ;;
pilot)
    program_py -m oal.rl.pilot pilot --out "$root" --oal-bin "$OAL_BIN" \
        "${PROGRAM_REST[@]+"${PROGRAM_REST[@]}"}"
    program_py -m oal.program.d_rl "$root" --out "$root/report"
    ;;
esac
echo "commit $commit" >"$root/COMMIT"
echo "== done: $root" >&2
