#!/usr/bin/env bash
# Experiment E (protocol OAL-CPU-01, section 6): battery storage, thermal limits and useful
# mission service on the 96-node parent under scripted periodic illumination.
#
#   experiments/program/run_e.sh dev  [--workers N] [--parents N]   # 8 development parents
#   experiments/program/run_e.sh eval [--workers N]                 # 64 held-out parents, once
#
# Twelve arms per parent. Parents come from the seed registry (namespaces mission_dev and
# mission_eval of experiments/program/seeds.toml). eval runs only from a clean, committed tree
# and with the committed configuration: `oal-mission run --scored` refuses otherwise.
#
# Placement is held at the frozen strongest rule R* of experiments/program/frozen/rstar.json
# (written by run_a.sh dev); the runner refuses to start without it, and `oal-mission` records
# the rule and its source in run.json.
#
# Resumable: finished arms are kept in the output directory and skipped on a rerun. Output goes
# to $OAL_RUNS/program/e/<split>/ (default runs/, git-ignored), then the analysis writes
# analysis.json and report.html there. Development output never carries a confirmatory verdict.
#
# Memory: an E1 arm keeps its whole ledger in memory, about 2.4 GiB at peak for the 24-cycle
# warm-up (measured); choose --workers so that workers x 2.4 GiB fits in free memory.
#
# Arguments and environment (OAL_PYTHON, OAL_BIN, CARGO_TARGET_DIR, OAL_RUNS) are common to
# every runner: see experiments/program/common.sh.
set -euo pipefail
# shellcheck source=experiments/program/common.sh
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

program_init e "" "$@"
[[ ${#PROGRAM_REST[@]} -eq 0 ]] || program_usage
program_require_clean
program_rstar >/dev/null

case $PROGRAM_SPLIT in
dev) seeds=$(program_seeds mission_dev); extra=() ;;
eval) seeds=$(program_seeds mission_eval); extra=(--scored) ;;
esac

echo "== experiment E, $PROGRAM_SPLIT parents $seeds, $PROGRAM_WORKERS workers, output $PROGRAM_OUT" >&2
program_build
# oal-mission reads experiments/program/frozen/rstar.json of its own source tree by default, and
# the scored run accepts only that path.
"$PROGRAM_MISSION_BIN" run --seeds "$seeds" --arms all --workers "$PROGRAM_WORKERS" \
    --out "$PROGRAM_OUT" "${extra[@]+"${extra[@]}"}"

program_py -m oal.program.e_mission "$PROGRAM_OUT"
echo "== done: $PROGRAM_OUT/report.html" >&2
