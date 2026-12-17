#!/usr/bin/env bash
# Experiment F of protocol OAL-CPU-01 (docs/preregistration.md, sections 4 and 7, as amended).
#
#   experiments/program/run_f.sh dev  [--workers N] [--parents N] [--tier T] [--sample F]
#   experiments/program/run_f.sh eval [--workers N] [--tier full|half|quarter]   # production
#   add --skip-dryrun to stop after the freeze, --dry-run to print the plan only
#
# The frozen, simulator-labelled demonstration corpus shared by the numerical ranker and the
# Qwen fine-tuning run, and the CPU go/no-go gate for the rented-GPU run. One command: seed
# registry check; build `oal` (unless OAL_BIN is set); generate the corpus (`f_corpus run`:
# parents in index order, stratum, regime and split keyed on the parent before any fork,
# fork-v1/2 labels); audit and freeze (`f_corpus audit`: the ten leakage checks with check 8 on
# native paired records, regeneration of a keyed sample with probes at the actual selected
# barriers, two assembly passes, the train/dev exports, every value sealed under a nonce
# commitment, the released freeze.json of schema oal.f.freeze/3); `f_corpus verify`; then the
# weighted exact-resume dry run of the LoRA pipeline on the rental bundle (`oal.qwen.dryrun
# --data RUN/exports/qwen`, train and dev rows only), its JSON result alone in RUN/dryrun.json
# and read back (`f_corpus dryrun-record`: exit 3 unless it passed on the frozen export).
#
# dev:  development profile, parents from the integration namespace (1000-1999); tier smoke
#       (128/32/32/16) unless --tier pilot|quarter|half|full; --parents N caps the parents.
# eval: the production corpus, parents from stream `demonstrations`, indices 4,096 to 99,999 in
#       order (index cap 100,000; entry 185 excludes the prefix earlier C pilots generated), tier
#       full (3,584/768/768/512) unless --tier half|quarter; needs a clean work tree
#       (OAL_ALLOW_DIRTY=1 records it as not frozen). Neither split touches a held-out
#       evaluation namespace; F's own test split and hardware holdout are part of the corpus.
#
# Resuming (`f_corpus run`, `prepare_generation`): the generation's files are renamed into place
# whole and bound by $OUT/generation.json to the program freeze, the configuration, the rules,
# the profile, tier and parent cap. A rerun with the same binding skips generation. Once the
# audit has completed a decision (freeze.json, pass or fail, with its sealed commitment) no
# rerun recomputes or replaces it: `f_corpus audit` verifies it against its commitment and
# returns its result, and only unfinished work resumes: the verification, and the dry run unless
# its result is recorded (dryrun.json is read back, never rerun). An audit interrupted before
# its decision existed is completed. A rerun under another binding is refused (exit 2)
# for eval and starts over for dev. A directory without a complete generation (an interrupted
# one) restarts from nothing, which gives the same bytes. A corpus with a model lock or a logged
# unsealing is never regenerated or re-audited (exit 2). Under an evaluation freeze the decision
# exists once runs/program/f-decisions.jsonl holds its line (written before freeze.json is
# renamed into place): from then on a run or audit of a directory that does not hold that
# decision is refused (exit 2: the recorded decision stands, F is incomplete or failed under
# this freeze); moving or regenerating the corpus never buys a second decision. F's held-back
# files are owner-only (python -m oal.program.f_seal holdback lists them).
#
# Exit codes: 0 done; 2 refused before anything was done; 3 a registered check failed or a stop
# condition was reached (a result, never retried); anything else is an infrastructure failure.
#
# Arguments and environment (OAL_PYTHON, OAL_BIN, CARGO_TARGET_DIR, OAL_RUNS) are common to
# every runner: see experiments/program/common.sh. OAL_THREADS sets the dry run's threads per
# process (default 3, two processes). R* is read from experiments/program/frozen/rstar.json
# with no default. Output: $OAL_RUNS/program/f/<dev|eval>/.
set -euo pipefail
# shellcheck source=experiments/program/common.sh
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

program_init f "" "$@"
SAMPLE=0.01
TIER=()
DRYRUN=1
PLAN=0
rest=("${PROGRAM_REST[@]+"${PROGRAM_REST[@]}"}")
i=0
while [[ $i -lt ${#rest[@]} ]]; do
    case ${rest[$i]} in
    --tier) TIER=(--tier "${rest[$((i + 1))]}"); i=$((i + 2)) ;;
    --sample) SAMPLE=${rest[$((i + 1))]}; i=$((i + 2)) ;;
    --skip-dryrun) DRYRUN=0; i=$((i + 1)) ;;
    --dry-run) PLAN=1; i=$((i + 1)) ;;
    *) program_usage ;;
    esac
done
case $PROGRAM_SPLIT in
dev) PROFILE=development ;;
eval) PROFILE=production ;;
esac
MAXP=()
[[ -n $PROGRAM_PARENTS ]] && MAXP=(--max-parents "$PROGRAM_PARENTS")

ROOT=$PROGRAM_ROOT
cd "$ROOT"
OUT=$PROGRAM_OUT
THREADS=${OAL_THREADS:-3}
# The math and native pools run_all.sh gives F's worker processes (plan.pools: single-threaded),
# also when this runner is called directly; the dry run sets its own torch threads (THREADS).
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1} MKL_NUM_THREADS=${MKL_NUM_THREADS:-1}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1} RAYON_NUM_THREADS=${RAYON_NUM_THREADS:-1}

echo "== experiment F, $PROGRAM_SPLIT ($PROFILE profile${TIER[1]:+, tier ${TIER[1]}}), $PROGRAM_WORKERS workers, regeneration sample $SAMPLE" >&2
echo "   output: $OUT; python: $PROGRAM_PY" >&2
if [[ $PLAN == 1 ]]; then
    echo "   (dry run: nothing executed) would run: generate, audit, freeze, verify$([[ $DRYRUN == 1 ]] && echo ', exact-resume dry run')" >&2
    exit 0
fi
program_require_clean
program_rstar >/dev/null

program_py -m oal.program.seeds --check >/dev/null
# A refusal above leaves no output directory behind.
mkdir -p "$OUT"
program_build
export OAL_BIN
# After program_build: the native module a run built from this commit is first on PYTHONPATH,
# where program_native finds it and builds nothing; this checkout's python/ comes before it.
export PYTHONPATH=$ROOT/python${PYTHONPATH:+:$PYTHONPATH}
program_freeze

T0=$(date +%s)
rc=0
program_py -m oal.program.f_corpus run --profile "$PROFILE" "${TIER[@]}" --out "$OUT" \
    --jobs "$PROGRAM_WORKERS" "${MAXP[@]+"${MAXP[@]}"}" || rc=$?
if [[ $rc != 0 && $rc != 3 ]]; then exit "$rc"; fi
[[ $rc == 3 ]] && echo "stop condition reached; see $OUT/run.json (audited, not frozen)" >&2
T1=$(date +%s)
program_py -m oal.program.f_corpus audit "$OUT" --jobs "$PROGRAM_WORKERS" --sample "$SAMPLE"
program_py -m oal.program.f_corpus verify "$OUT"
T2=$(date +%s)
if [[ $DRYRUN == 1 && -f $OUT/dryrun.json ]]; then
    # A result an earlier launch recorded on this frozen export is read back, never rerun.
    echo "   the exact-resume dry run is recorded ($OUT/dryrun.json): read back, not rerun" >&2
    program_py -m oal.program.f_corpus dryrun-record "$OUT"
elif [[ $DRYRUN == 1 ]]; then
    # dryrun.json holds the dry run's JSON object alone (`f_corpus dryrun-record`), read back
    # as the rental condition: exit 3 unless it passed, resumed in a fresh process and ran on
    # the frozen Qwen export. The verdict line goes to stderr.
    # Its work and output are held back (f_seal.RELEASE_LIST): owner-only from their creation,
    # before dryrun-record restricts them again.
    rm -rf "$OUT/dryrun" "$OUT/dryrun.out"
    drc=0
    (umask 077 && program_py -m oal.qwen.dryrun --work "$OUT/dryrun" --threads "$THREADS" \
        --data "$OUT/exports/qwen" >"$OUT/dryrun.out") || drc=$?
    if [[ $drc != 0 && $drc != 3 ]]; then exit "$drc"; fi
    tail -n 1 "$OUT/dryrun.out" >&2
    program_py -m oal.program.f_corpus dryrun-record "$OUT" "$OUT/dryrun.out"
    rm -f "$OUT/dryrun.out"
fi
T3=$(date +%s)
echo "{\"corpus_s\": $((T1 - T0)), \"audit_s\": $((T2 - T1)), \"dryrun_s\": $((T3 - T2))}" \
    >"$OUT/wall.json"
echo "== experiment F done: $OUT/freeze.json $(cat "$OUT/wall.json")" >&2
exit "$rc"
