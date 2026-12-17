#!/usr/bin/env bash
# Experiment C (protocol OAL-CPU-01, section 4, under rulings A and D of
# docs/amendments-before-freeze.md): can a five-point gain of a learned ranker over R*age at
# the matched focal decision be excluded?
#
#   experiments/program/run_c.sh dev  [--workers N] [--parents N] [--f-corpus DIR]
#                                     [--demo-parents N] [--train-seeds 2101[,2102,2103]]
#                                     [--epochs N]
#   experiments/program/run_c.sh eval [--workers N] [--tier 1024|512|256]
#
# One command runs the whole experiment: the R*age comparison on the 128 judgment-development
# parents (dev rewrites experiments/program/frozen/rstar_age.json; eval replays the same rows and
# refuses a frozen file they do not reproduce byte for byte), the fitting inputs, 3 views x
# training seeds (27 members), the threshold choice on development decisions, the learner pass of
# check 8 and the learner lock, then 15 policies on every parent x 8 cells and the analysis
# (analysis.json, report.md, manifest.json, learner_lock.json).
#
# eval trains only on Experiment F's frozen production full corpus through its train and dev
# exports ($OAL_RUNS/program/f/eval, read by oal.program.f_export.open_split): no private
# demonstrations, no automatic split. It refuses a corpus that is missing, development, reduced,
# unsealed, built by another build, or without ten leakage passes. The only verdicts are
# "five-point gain excluded" and "five-point gain not excluded" (ruling D); an eval tier below
# 1,024 parents is a pilot with no verdict.
#
# dev never gives a verdict. With --f-corpus DIR (a development F corpus, run_f.sh dev) it
# rehearses the whole F-to-C handoff on development data; without it, it keeps the development
# PILOT path: private demonstrations from the integration namespace (1000-1999), partitioned by
# F's assignment, labelled pilot on every row and table.
#
# The learner lock is written once, before any evaluation cell is generated. A rerun resumes from
# it and refuses a changed lock, model file, source or build (exit 2, naming the run directory to
# archive: for example a dev --f-corpus rehearsal over an earlier pilot's lock in the same
# output directory). A registered check that fails or blocks exits 3; neither is retried. A
# rejected or errored evaluation cell voids the contrasts that read it and is listed in the
# analysis, which is still written. Like every runner, C binds its run
# directory to the one program freeze record (program_freeze), which must hold this
# oal-judgment's SHA-256; eval runs from a clean, committed tree with the registered training
# seeds (2101-2103) and 60 epochs. The frozen R* (frozen/rstar.json) is passed to oal-judgment as
# --rstar; both refuse an R* other than edf_pull, the rule C's construction is built on.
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
    --demo-parents | --train-seeds | --epochs | --f-corpus)
        [[ $PROGRAM_SPLIT == dev ]] || { echo "$1 is for development runs only" >&2; exit 2; }
        [[ $1 == --f-corpus ]] && set -- "$1" "$(realpath -m "$2")" "${@:3}"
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
# A refusal changes nothing in the run directory: program_freeze binds it (a development run of
# another build rebinds it, keeping the old binding beside), and when C then refuses (exit 2,
# for example a learner lock of another build) the bindings are put back as they were.
bindings=$(cd "$PROGRAM_OUT" && ls -1 freeze-binding*.json 2>/dev/null || true)
binding_was=
[[ -f $PROGRAM_OUT/freeze-binding.json ]] && binding_was=$(cat "$PROGRAM_OUT/freeze-binding.json")
program_freeze
if [[ $PROGRAM_SPLIT == eval ]]; then
    extra+=(--f-corpus "$(realpath -m "${OAL_RUNS:-$PROGRAM_ROOT/runs}")/program/f/eval")
fi
rc=0
program_py -m oal.program.c_judgment run --split "$PROGRAM_SPLIT" --out "$PROGRAM_OUT" \
    --bin "$JUDGMENT_BIN" --threads "$PROGRAM_WORKERS" --freeze "$PROGRAM_FREEZE_RECORD" \
    "${extra[@]+"${extra[@]}"}" || rc=$?
if [[ $rc == 2 ]]; then
    for f in "$PROGRAM_OUT"/freeze-binding*.json; do
        if [[ -e $f ]] && ! grep -qxF "$(basename "$f")" <<<"$bindings"; then rm -f "$f"; fi
    done
    if [[ -n $binding_was ]]; then
        printf '%s\n' "$binding_was" >"$PROGRAM_OUT/freeze-binding.json.tmp"
        mv -f "$PROGRAM_OUT/freeze-binding.json.tmp" "$PROGRAM_OUT/freeze-binding.json"
    fi
    echo "   (the run directory's freeze binding is as it was before this run)" >&2
fi
[[ $rc == 0 ]] || exit "$rc"
echo "== done: $PROGRAM_OUT/report.md" >&2
