#!/usr/bin/env bash
# Experiment F of protocol OAL-CPU-01 (docs/preregistration.md, sections 4 and 7), one command:
# the frozen fork-v1 demonstration corpus and the CPU go/no-go checks for the GPU run.
#
#   experiments/program/run_f.sh development [--jobs N] [--sample F] [--max-parents N]
#   experiments/program/run_f.sh production  [--jobs N] [--sample F]
#   add --skip-dryrun to stop after the freeze, --dry-run to print the plan only
#
# Steps: seed registry check; build the `oal` generator (unless OAL_BIN is set); generate the
# corpus (`f_corpus run`: parents in index order, split by the SHA-256 rule before any fork,
# fork-v1 labels); audit and freeze (`f_corpus audit`: ten leakage checks, regeneration of a
# keyed sample, two assembly passes, freeze.json); `f_corpus verify`; then the exact-resume
# dry run of the LoRA pipeline on the corpus rows (`oal.qwen.dryrun --data`).
#
# development: parents from the integration namespace (1000-1999), quotas 128/32/32 + 16.
# production:  parents from stream `demonstrations` (demo_seeds 0..100000), quotas
#              3,584/768/768 + 512; refuses a dirty work tree unless OAL_ALLOW_DIRTY=1 (the
#              freeze is then recorded as not frozen). Neither mode touches held-out
#              evaluation seeds.
# Output under runs/program/f/<mode>/ (git-ignored).
#
# Environment: OAL_PYTHON (default python/.venv/bin/python, then python3), OAL_BIN,
# CARGO_TARGET_DIR, OAL_THREADS for the dry run (default 4 per process, two processes).
set -euo pipefail

usage() {
    sed -n '2,8p' "$0" | sed 's/^# \{0,1\}//'
    exit 2
}

[[ $# -ge 1 ]] || usage
MODE=$1
shift
JOBS=8
SAMPLE=0.01
MAXP=()
DRYRUN=1
PLAN=0
while [[ $# -gt 0 ]]; do
    case $1 in
    --jobs) JOBS=$2; shift 2 ;;
    --sample) SAMPLE=$2; shift 2 ;;
    --max-parents) MAXP=(--max-parents "$2"); shift 2 ;;
    --skip-dryrun) DRYRUN=0; shift ;;
    --dry-run) PLAN=1; shift ;;
    *) usage ;;
    esac
done
case $MODE in development | production) ;; *) usage ;; esac

ROOT=$(cd "$(dirname "$0")/../.." && pwd)
cd "$ROOT"
PY=${OAL_PYTHON:-}
if [[ -z $PY ]]; then
    if [[ -x python/.venv/bin/python ]]; then PY=$ROOT/python/.venv/bin/python; else PY=python3; fi
fi
export PYTHONPATH=$ROOT/python${PYTHONPATH:+:$PYTHONPATH}
OUT=$ROOT/runs/program/f/$MODE
THREADS=${OAL_THREADS:-4}

echo "== experiment F, mode $MODE, $JOBS jobs, regeneration sample $SAMPLE" >&2
if [[ $PLAN == 1 ]]; then
    echo "would write $OUT (run, audit, freeze, verify$([[ $DRYRUN == 1 ]] && echo ', dry run'))"
    exit 0
fi

DIRTY=$(git status --porcelain | wc -l)
if [[ $MODE == production && $DIRTY != 0 && ${OAL_ALLOW_DIRTY:-0} != 1 ]]; then
    echo "refusing a production corpus on a dirty work tree (OAL_ALLOW_DIRTY=1 records it as not frozen)" >&2
    exit 1
fi
if [[ -e $OUT/rows.jsonl ]]; then
    echo "refusing to overwrite $OUT; move it away first" >&2
    exit 1
fi

(cd python && "$PY" -m oal.program.seeds --check >/dev/null)

if [[ -z ${OAL_BIN:-} ]]; then
    export CARGO_TARGET_DIR=${CARGO_TARGET_DIR:-$ROOT/target}
    cargo build --release -q -p oal-cli
    export OAL_BIN=$CARGO_TARGET_DIR/release/oal
fi

T0=$(date +%s)
rc=0
"$PY" -m oal.program.f_corpus run --profile "$MODE" --out "$OUT" --jobs "$JOBS" "${MAXP[@]}" || rc=$?
if [[ $rc != 0 && $rc != 3 ]]; then exit "$rc"; fi
[[ $rc == 3 ]] && echo "stop condition reached; see $OUT/run.json (audited, not frozen)" >&2
T1=$(date +%s)
"$PY" -m oal.program.f_corpus audit "$OUT" --jobs "$JOBS" --sample "$SAMPLE"
"$PY" -m oal.program.f_corpus verify "$OUT"
T2=$(date +%s)
if [[ $DRYRUN == 1 ]]; then
    rm -rf "$OUT/dryrun"
    "$PY" -m oal.qwen.dryrun --work "$OUT/dryrun" --threads "$THREADS" \
        --data "$OUT/assembly-a/qwen" > "$OUT/dryrun.json"
    tail -n 1 "$OUT/dryrun.json" >&2
fi
T3=$(date +%s)
echo "{\"corpus_s\": $((T1 - T0)), \"audit_s\": $((T2 - T1)), \"dryrun_s\": $((T3 - T2))}" \
    > "$OUT/wall.json"
echo "== experiment F done: $OUT/freeze.json $(cat "$OUT/wall.json")" >&2
exit "$rc"
