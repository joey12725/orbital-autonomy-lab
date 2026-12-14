#!/usr/bin/env bash
# Experiment E (protocol OAL-CPU-01, section 6): battery storage, thermal limits and useful
# mission service on the 96-node parent under scripted periodic illumination.
#
#   experiments/program/run_e.sh [dev|eval] [--workers N]
#
# dev   the eight development parents (seeds 500000-500007), twelve arms each.
# eval  the 64 held-out parents (seeds 510000-510063). Runs only from a clean, committed tree
#       and with the committed configuration: `oal-mission run --scored` refuses otherwise.
#
# Resumable: finished arms are kept in the output directory and skipped on a rerun. Results
# go to experiments/program/out/e-<split>/ (git-ignored; override with OAL_E_OUT), then the
# analysis writes analysis.json and report.html there. Development output never carries a
# confirmatory verdict.
#
# Memory: an E1 arm keeps its whole ledger in memory, about 2.3 GiB at peak for the 24-cycle
# warm-up (measured); choose --workers so that workers x 2.4 GiB fits in free memory.
#
# Environment: CARGO_TARGET_DIR (build directory), OAL_PYTHON (interpreter with numpy; by
# default python/.venv/bin/python, else python3).
set -euo pipefail

split="${1:-dev}"
[[ $# -gt 0 ]] && shift
workers=8
while [[ $# -gt 0 ]]; do
  case "$1" in
    --workers) workers="$2"; shift 2 ;;
    *) echo "usage: $0 [dev|eval] [--workers N]" >&2; exit 2 ;;
  esac
done
case "$split" in
  dev) extra=() ;;
  eval) extra=(--scored) ;;
  *) echo "usage: $0 [dev|eval] [--workers N]" >&2; exit 2 ;;
esac

repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export PATH="$HOME/.cargo/bin:$PATH"
target="${CARGO_TARGET_DIR:-$repo/target}"
out="${OAL_E_OUT:-$repo/experiments/program/out/e-$split}"

(cd "$repo" && cargo build --release -p oal-cli --bin oal-mission)
"$target/release/oal-mission" run --seeds "$split" --arms all --workers "$workers" \
  --out "$out" "${extra[@]}"

py="${OAL_PYTHON:-}"
if [[ -z "$py" ]]; then
  if [[ -x "$repo/python/.venv/bin/python" ]]; then py="$repo/python/.venv/bin/python"; else py=python3; fi
fi
(cd "$repo/python" && "$py" -m oal.program.e_mission "$out")
