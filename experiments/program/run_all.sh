#!/usr/bin/env bash
# The whole program of protocol OAL-CPU-01, one command, then the evidence report.
#
#   experiments/program/run_all.sh dev|eval [--workers N] [--budget-minutes M] [--parents N]
#                                  [--gates] [--non-e-gib G] [--fresh] [--dry-run]
#
# Steps, in priority order: freeze, entry gates, run plan, then A, B, F, E, C and D (the plan's
# order: amendment 8 runs F early), then the report (runs/program/report.html). A step whose
# runner (experiments/program/run_<x>.sh) is absent is skipped and the reason recorded. Every
# step resumes: rerun the same command after an interruption; finished steps are skipped
# (--fresh reruns them; the runners themselves skip work already written).
#
#   --workers N          total threads for the whole program (default 8; the plan never exceeds it)
#   --budget-minutes M   run concurrently under the protocol's timeline and wall caps, with tiers
#                        frozen from measured development throughput (+20% headroom) before any
#                        scored row; without it every experiment runs at its full tier, in order.
#                        An experiment never starts before its planned start offset and its window
#                        ends at start + cap; offsets count from the run's first start, kept in
#                        runs/program/start[-dev].json, so a resumed run keeps its original windows
#                        (and the kept evaluation plan's budget and threads, whatever this command
#                        line says)
#   --parents N          development only: the first N parents of A, B and E
#   --gates              development only: run the entry gates too (always run for eval)
#   --non-e-gib G        measured memory demand of the non-E work running beside E (default 0)
#   --fresh              rerun finished steps (dev also restarts the clock of the windows)
#   --dry-run            print the plan and the commands, run nothing
#
# eval needs a clean committed tree, a passing G0 and the experiment's own gates; a failed gate
# makes that experiment not run. A and B are protected: on their cap they archive complete
# consecutive 64-parent blocks (python -m oal.program.plan archive). Step times go to
# runs/program/timings[-dev].json (measured). Environment: see experiments/program/common.sh.
set -euo pipefail
# shellcheck source=experiments/program/common.sh
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

program_init all "" "$@"
MODE=$PROGRAM_SPLIT
WORKERS=$PROGRAM_WORKERS
BUDGET=
GATES=0
DRY=0
FRESH=0
NON_E=0
set -- "${PROGRAM_REST[@]+"${PROGRAM_REST[@]}"}"
while [[ $# -gt 0 ]]; do
    case $1 in
    --budget-minutes) BUDGET=$2; shift 2 ;;
    --gates) GATES=1; shift ;;
    --non-e-gib) NON_E=$2; shift 2 ;;
    --fresh) FRESH=1; shift ;;
    --dry-run) DRY=1; shift ;;
    *) program_usage ;;
    esac
done
[[ $MODE == eval ]] && GATES=1
RUNS=$(realpath -m "${OAL_RUNS:-$PROGRAM_ROOT/runs}")/program
export OAL_RUNS=${RUNS%/program}
SUFFIX=$([[ $MODE == eval ]] && echo "" || echo "-$MODE")
STEPS=$RUNS/steps$SUFFIX.jsonl
HERE=$PROGRAM_ROOT/experiments/program
PARENTS=()
KEY=${PROGRAM_PARENTS:+@$PROGRAM_PARENTS-parents} # a step is "done" only for the same parent count
[[ -n $PROGRAM_PARENTS ]] && PARENTS=(--parents "$PROGRAM_PARENTS")
budget=()
[[ -n $BUDGET ]] && budget=(--budget-minutes "$BUDGET")

plan() { program_py -m oal.program.plan "$@"; }
pget() { plan get --mode "$MODE" --runs "$RUNS" "$@"; }
calc() { awk "BEGIN { print $* }"; }
elapsed() { calc "$(date +%s.%N) - $1"; }

# record NAME EXIT WALL_S THREADS STATUS REASON
record() {
    mkdir -p "$RUNS"
    "$PROGRAM_PY" - "$STEPS" "$@" <<'PY'
import json, sys
path, name, code, wall, threads, status, reason = sys.argv[1:8]
row = {"name": name, "exit": int(code), "wall_s": float(wall), "threads": int(threads or 0),
       "status": status, "reason": reason, "evidence": "measured"}
open(path, "a").write(json.dumps(row) + "\n")
PY
}

done_before() {
    [[ $FRESH == 1 || ! -f $STEPS ]] && return 1
    grep -Eq "\"name\": \"$1\", \"exit\": 0, .*\"status\": \"(done|passed)\"" "$STEPS"
}

echo "== OAL-CPU-01 program, mode $MODE, $WORKERS threads${BUDGET:+, budget $BUDGET min}" >&2
echo "   output $RUNS" >&2

# ---- freeze, gates, plan ----------------------------------------------------------------
if [[ $DRY == 1 ]]; then
    plan make --mode "$MODE" --runs "$RUNS" --workers "$WORKERS" "${budget[@]+"${budget[@]}"}" \
        --non-e-gib "$NON_E" --dry-run
    if [[ -f $RUNS/start$SUFFIX.json ]]; then
        echo "   windows would count from the first start recorded in $RUNS/start$SUFFIX.json" >&2
    fi
    echo "   (dry run: nothing executed; steps would be freeze, gates, plan, the experiments in" \
        "the plan's order, each not before its start offset, then the report)" >&2
    exit 0
fi
[[ -n ${OAL_BIN:-} ]] || program_build
export OAL_BIN
"$HERE/freeze.sh" "$MODE" --workers "$WORKERS"
if [[ $GATES == 1 ]] && ! done_before gates; then
    t0=$(date +%s.%N)
    set +e
    program_py -m oal.program.gates --mode "$MODE" --runs "$RUNS"
    code=$?
    set -e
    record gates "$code" "$(elapsed "$t0")" "$WORKERS" \
        "$([[ $code == 0 ]] && echo passed || echo failed)" "entry gates G0-G6"
fi
replan=()
[[ $MODE == dev ]] && replan=(--replan)
plan make --mode "$MODE" --runs "$RUNS" --workers "$WORKERS" "${budget[@]+"${budget[@]}"}" \
    --non-e-gib "$NON_E" "${replan[@]+"${replan[@]}"}"
# A kept evaluation plan is the schedule: its budget decides concurrency and windows.
PLANNED=$(pget budget_minutes)
if [[ $PLANNED != "$BUDGET" ]] &&
    ! [[ -n $PLANNED && -n $BUDGET && $(calc "($PLANNED == $BUDGET) ? 1 : 0") == 1 ]]; then
    echo "   the plan was made with budget '${PLANNED:-none}' minutes," \
        "not '${BUDGET:-none}': following the plan" >&2
fi
BUDGET=$PLANNED
PLANNED=$(pget workers)
if [[ $PLANNED != "$WORKERS" ]]; then
    echo "   the plan was made for $PLANNED threads, not $WORKERS: following the plan" >&2
    WORKERS=$PLANNED
fi

gate_ok() { # gate_ok G0 G1 ...: eval needs every named gate passed on the frozen commit
    [[ $MODE == dev ]] && return 0
    "$PROGRAM_PY" - "$RUNS/gates.json" "$@" <<'PY'
import json, sys
try:
    g = json.load(open(sys.argv[1]))["gates"]
except (OSError, KeyError, ValueError):
    sys.exit(1)
sys.exit(0 if all(g.get(n, {}).get("status") == "passed" for n in sys.argv[2:]) else 1)
PY
}

# A reduced E tier (drop order: six E1 arms, then E1 nominal 1.00 and 1.25). run_e.sh always
# runs every arm, so the reduced tiers call oal-mission with the planned --arms directly, with
# the same checks: clean tree for eval, frozen R*, --scored for eval.
run_e_tier() (
    program_init e "" "$@"
    program_require_clean
    program_rstar >/dev/null
    case $PROGRAM_SPLIT in
    dev) seeds=$(program_seeds mission_dev); extra=() ;;
    eval) seeds=$(program_seeds mission_eval); extra=(--scored) ;;
    esac
    program_build
    program_freeze
    "$PROGRAM_MISSION_BIN" run --seeds "$seeds" --arms "$OAL_E_ARMS" --workers "$PROGRAM_WORKERS" \
        --out "$PROGRAM_OUT" "${extra[@]+"${extra[@]}"}"
    program_py -m oal.program.e_mission "$PROGRAM_OUT"
)

# ---- one experiment ----------------------------------------------------------------------
# launch LETTER: runs the experiment at its planned tier and threads, under its cap.
launch() {
    local x=$1 tier threads cap start tmo=() cmd=() gates left= dcap=()
    tier=$(pget "$x" tier)
    threads=$(pget "$x" threads)
    cap=$(pget "$x" cap_minutes)
    start=$(pget "$x" start_minutes)
    case $x in a) gates="G0 G1" ;; b) gates="G0 G2" ;; c) gates="G0 G3 G4" ;; d) gates="G0 G3" ;;
    e) gates="G0 G5" ;; f) gates="G0 G4" ;; esac
    if [[ $tier == "not run" || $tier == omit ]]; then
        record "$x" 0 0 0 skipped "$(pget "$x" reason)"
        echo "-- $x: skipped ($(pget "$x" reason))" >&2
        return 0
    fi
    # shellcheck disable=SC2086
    if ! gate_ok $gates; then
        record "$x" 0 0 0 "not run" "entry gate ($gates) not passed"
        echo "-- $x: not run (entry gate $gates not passed)" >&2
        return 0
    fi
    if [[ -n $BUDGET && -n $cap ]]; then
        left=$(calc "$start + $cap - ($(date +%s) - $T0) / 60")
        if [[ $(calc "($left <= 0) ? 1 : 0") == 1 ]]; then
            record "$x" 0 0 0 "not run" "window passed before it could start"
            return 0
        fi
        tmo=(timeout --signal=INT --kill-after=60 "$(printf '%.0f' "$(calc "$left * 60")")")
        # D checkpoints at its cap and stops (run plan; drop order 3): its training cap is
        # what is left of its window, less 3 minutes for the checkpoint and the analysis.
        [[ $x == d && $MODE == eval ]] && dcap=(--cap-min "$(calc "($left > 4) ? $left - 3 : 1")")
    fi
    export OMP_NUM_THREADS=$threads OPENBLAS_NUM_THREADS=$threads MKL_NUM_THREADS=$threads
    export RAYON_NUM_THREADS=$threads OAL_TIER=$tier
    OAL_C_PARENTS=$(pget "$x" OAL_C_PARENTS) OAL_D_SEEDS=$(pget "$x" OAL_D_SEEDS)
    OAL_F_QUOTAS=$(pget "$x" OAL_F_QUOTAS) OAL_E_ARMS=$(pget "$x" OAL_E_ARMS)
    export OAL_C_PARENTS OAL_D_SEEDS OAL_F_QUOTAS OAL_E_ARMS
    case $x in
    a | b | c | d | f)
        # Every runner takes the unified arguments (dev|eval, --workers N); A and B also take the
        # development --parents; F's production tier is the plan's (development stays smoke);
        # D reads its tier from OAL_D_SEEDS.
        local extra=()
        [[ $x == a || $x == b ]] && extra=("${PARENTS[@]+"${PARENTS[@]}"}")
        [[ $x == f && $MODE == eval ]] && extra=(--tier "$tier")
        [[ $x == c && $MODE == eval ]] && extra=(--tier "$OAL_C_PARENTS")
        [[ $x == d ]] && extra=("${dcap[@]+"${dcap[@]}"}")
        cmd=("$HERE/run_$x.sh" "$MODE" --workers "$threads" "${extra[@]+"${extra[@]}"}") ;;
    e)
        if [[ ${OAL_E_ARMS:-all} == all ]]; then
            cmd=("$HERE/run_e.sh" "$MODE" --workers "$threads" "${PARENTS[@]+"${PARENTS[@]}"}")
        else
            cmd=(run_e_tier "$MODE" --workers "$threads" "${PARENTS[@]+"${PARENTS[@]}"}")
        fi ;;
    esac
    echo "-- $x: tier $tier, $threads threads${tmo:+, cap ${cap} min}: ${cmd[*]}" >&2
    local t0 code
    t0=$(date +%s.%N)
    set +e
    "${tmo[@]+"${tmo[@]}"}" "${cmd[@]}"
    code=$?
    set -e
    local wall status=done
    wall=$(elapsed "$t0")
    if [[ $code == 124 || $code == 130 || $code == 137 ]]; then
        status="capped"
        if [[ $x == a || $x == b ]]; then
            plan archive --exp "$x" --run-dir "$RUNS/$x/$MODE" || true
            status="capped; archived complete 64-parent blocks"
        fi
    elif [[ $code != 0 ]]; then
        status="failed"
    fi
    record "$x$KEY" "$code" "$wall" "$threads" "$status" "tier $tier"
}

# The run's first start: start offsets and windows count from it. A resumed run keeps it, so a
# resume never grants a fresh window. An evaluation run always keeps it; a development run
# restarts it with --fresh, without a budget, or once its whole budget has passed (that run is
# over: this is a new one).
START=$RUNS/start$SUFFIX.json
T0=
if [[ -f $START && ! ($FRESH == 1 && $MODE == dev) ]]; then
    T0=$("$PROGRAM_PY" -c 'import json, sys; print(int(json.load(open(sys.argv[1]))["t0_epoch"]))' \
        "$START")
    if [[ $MODE == dev ]] &&
        [[ -z $BUDGET || $(calc "($(date +%s) - $T0 > $BUDGET * 60) ? 1 : 0") == 1 ]]; then
        T0=
    else
        echo "   resuming: windows count from the first start, $(date -d "@$T0" '+%F %T')" >&2
    fi
fi
if [[ -z $T0 ]]; then
    T0=$(date +%s)
    "$PROGRAM_PY" - "$START" "$T0" "$MODE" "${BUDGET:-}" <<'PY'
import json, sys
from datetime import UTC, datetime
path, t0, mode, budget = sys.argv[1:5]
json.dump({"schema": "oal.program.start/1", "t0_epoch": int(t0), "mode": mode,
           "utc": datetime.fromtimestamp(int(t0), UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
           "budget_minutes": float(budget) if budget else None}, open(path, "w"), indent=2)
PY
fi
read -r -a ORDER <<<"$(pget order)" # the plan's priority order: A, B, F, E, C, D
if [[ -z $BUDGET ]]; then
    for x in "${ORDER[@]}"; do
        done_before "$x$KEY" && { echo "-- $x: done in an earlier run" >&2; continue; }
        launch "$x"
    done
else
    # Concurrent, in priority order: an experiment starts once its planned start offset has
    # passed and its threads fit in --workers (or nothing else runs); it never starts early.
    declare -A PID=() USED=()
    pending=()
    for x in "${ORDER[@]}"; do
        if done_before "$x$KEY"; then echo "-- $x: done in an earlier run" >&2; else pending+=("$x"); fi
    done
    while ((${#pending[@]} + ${#PID[@]} > 0)); do
        for x in "${!PID[@]}"; do
            if ! kill -0 "${PID[$x]}" 2>/dev/null; then
                wait "${PID[$x]}" || true
                unset "PID[$x]" "USED[$x]"
            fi
        done
        busy=0
        for x in "${!USED[@]}"; do busy=$((busy + USED[$x])); done
        if ((${#pending[@]} > 0)); then
            # oal.program.plan.launchable: the plan's order, start offsets and threads
            read -r -a due <<<"$(plan due --mode "$MODE" --runs "$RUNS" --busy "$busy" \
                --workers "$WORKERS" --elapsed-minutes "$(elapsed "$T0" | awk '{ print $1 / 60 }')" \
                --pending "${pending[*]}")"
            for x in "${due[@]+"${due[@]}"}"; do
                launch "$x" &
                PID[$x]=$!
                USED[$x]=$(pget "$x" threads)
            done
            rest=()
            for x in "${pending[@]}"; do
                [[ " ${due[*]+"${due[*]}"} " == *" $x "* ]] || rest+=("$x")
            done
            pending=("${rest[@]+"${rest[@]}"}")
        fi
        sleep 5
    done
fi

# ---- timings and the report --------------------------------------------------------------
"$PROGRAM_PY" - "$STEPS" "$RUNS/timings$SUFFIX.json" "$MODE" "$WORKERS" "${BUDGET:-}" <<'PY'
import json, sys
steps_path, out, mode, workers, budget = sys.argv[1:6]
steps = [json.loads(l) for l in open(steps_path) if l.strip()]
json.dump({"schema": "oal.program.timings/1", "mode": mode, "workers": int(workers),
           "budget_minutes": float(budget) if budget else None, "evidence": "measured",
           "steps": steps}, open(out, "w"), indent=2)
PY
program_py -m oal.program.report --runs "$RUNS" --out "$RUNS/report.html"
