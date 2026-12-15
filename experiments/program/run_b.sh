#!/usr/bin/env bash
# Experiment B: lost-receipt communication-gap endurance (protocol OAL-CPU-01, section 3).
#
#   experiments/program/run_b.sh dev  [--workers N] [--parents N]   # 30 development parents
#   experiments/program/run_b.sh eval [--workers N]                 # 640 held-out parents, once
#
# One command runs the whole sweep (4 incident rules x 6 gaps x 2 workloads x 2 relay regimes
# x 2 deadline modes per parent) and then the analysis (Table B1, Figures B1-B3, ranges).
# Rerunning the same command resumes: rows already written are skipped. Parents come from the
# seed registry (namespaces incident_dev and incident_eval of experiments/program/seeds.toml).
#
# Worker placement is held at the frozen strongest rule R* of experiments/program/frozen/
# rstar.json (written by run_a.sh dev). `oal gaps run --rstar` reads the full specification from
# its `rstar` key itself, with no default; the runner refuses to start without the file, and
# records the rule, the file and its sha256 in the run manifest. Output goes to $OAL_RUNS/program/b/<split>/
# (default runs/, git-ignored): rows.jsonl, rows.jsonl.run.json, report/ and COMMIT.
#
# Arguments and environment (OAL_PYTHON, OAL_BIN, CARGO_TARGET_DIR, OAL_RUNS) are common to
# every runner: see experiments/program/common.sh. The held-out run refuses a dirty tree.
set -euo pipefail
# shellcheck source=experiments/program/common.sh
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

program_init b "" "$@"
[[ ${#PROGRAM_REST[@]} -eq 0 ]] || program_usage
split=$PROGRAM_SPLIT
out=$PROGRAM_OUT
program_require_clean

placement=$(program_rstar)
source="frozen R* from experiments/program/frozen/rstar.json (sha256 $(sha256sum "$PROGRAM_FROZEN" | cut -c1-16))"

case $split in
dev) seeds=$(program_seeds incident_dev); held_out=() ;;
eval) seeds=$(program_seeds incident_eval); held_out=(--confirm-held-out) ;;
esac
partial=()
[[ -n $PROGRAM_PARENTS ]] && partial=(--allow-incomplete)

mkdir -p "$out"
commit=$(git -C "$PROGRAM_ROOT" rev-parse HEAD 2>/dev/null || echo unknown)
echo "== experiment B, $split parents, $PROGRAM_WORKERS workers, placement $placement ($source), commit $commit" >&2

program_build
program_freeze
"$OAL_BIN" gaps run \
    --seeds "$seeds" \
    --rstar "$PROGRAM_FROZEN" \
    --placement-source "$source" \
    --workers "$PROGRAM_WORKERS" \
    --out "$out/rows.jsonl" \
    "${held_out[@]+"${held_out[@]}"}"

program_py -m oal.program.b_gaps "$out/rows.jsonl" --out "$out/report" \
    "${partial[@]+"${partial[@]}"}"
echo "commit $commit" >"$out/COMMIT"
echo "== done: $out/report" >&2
