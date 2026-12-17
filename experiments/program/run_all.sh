#!/usr/bin/env bash
# The whole program of protocol OAL-CPU-01, one command, then the evidence report.
#
#   experiments/program/run_all.sh dev|eval [--workers N] [--parents N] [--gates]
#                                  [--budget-minutes M --constraint TEXT] [--non-e-gib G]
#                                  [--fresh] [--dry-run] [--prepare]
#
# The registered plan (ruling G of docs/amendments-before-freeze.md): freeze, entry gates, the
# plan (persisted before the first scored row), then A, B, F, E, C and D one after another,
# each at its full allocation, with no outer timeout and no implicit trainer deadline, then the
# report (runs/program/report.html). Each study needs its own entry gates; C's evaluation also
# needs F's full production run (the F-to-C dependency). A runner that is absent is skipped
# and the reason recorded. Every step resumes: rerun the same command after an interruption;
# a step done or blocked under this freeze is final and skipped (development --fresh reruns
# it; the runners themselves skip work already written). A refusal is not final: a refused
# study is launched again by the next run. An infrastructure failure is retried at most twice
# with identical inputs, counted over every launch of the same frozen work (the gates or a
# study, under the same freeze fingerprint and tier), crashed attempts of a killed run
# included; a refusal or a blocked check is not retried (python -m oal.program.launch). Once
# the retries are spent the launch appends a "not run" line saying so and the work stays
# incomplete under that freeze.
#
# One run_all at a time: it holds runs/program/program.lock (flock) from before the build to
# its end, gates and --prepare included, and a second one is refused (exit 2) before it does
# anything. The kernel releases the lock when the holder dies, however it dies.
#
# To stop: Ctrl-C, or SIGTERM or SIGHUP to run_all (or to its process group, or to the
# launcher). The running study's whole process tree is ended (killed after 60 s), the launch
# is recorded as one interrupted attempt that spends no retry, and run_all starts nothing else
# and exits 128 + the signal. A stop while no launch runs (the build, the freeze, reconcile,
# the plan, C's admission check, the timings, the report) takes effect when that step ends and
# records no line. To resume, rerun the same command: it continues in the
# registered order from the first study not yet done. For a long run detach it from the
# terminal (setsid -f ... > log 2>&1) so a closed terminal is not a stop, and stop it with
# SIGTERM (a job a script starts in the background ignores SIGINT) to the pid it writes, while
# it holds the lock, to runs/program/run_all.pid (removed when it exits).
#
#   --workers N          the cap on each study's configured threads, every native and math
#                        pool counted, idle or busy (ruling G's 20-thread total ceiling read
#                        literally; default and most 20). C runs the most evaluation workers
#                        whose sum with its torch pool fits (12 beside 8 at 20); D's fixed
#                        layout needs 20, so a smaller cap is refused while D is planned. E
#                        runs at most 8 workers, admitted by measured peak memory within what
#                        is available less 5 GiB. The plan states each study's sum and refuses
#                        a layout above the cap before anything runs.
#   --parents N          development only: the first N parents of A, B and E
#   --gates              development only: run the entry gates too (always run for eval)
#   --budget-minutes M --constraint TEXT
#                        the contingency only: a documented loss of resources independent of
#                        outcomes leaves M minutes from now. The drop order then applies to
#                        unstarted studies, from the plan's frozen development costs (python -m
#                        oal.program.plan contingency); E's tier is fixed once at its launch
#                        (ruling E); D trains to its window less 3 minutes, and not at all
#                        without a positive remainder. The window's end is recorded once and
#                        never reset on resume. Neither flag works without the other.
#   --non-e-gib G        measured memory demand of other work beside E (default 0)
#   --fresh              rerun finished steps (development also drops a recorded contingency)
#   --dry-run            print the plan and the commands, run nothing
#   --prepare            stop after the build, the freeze, the entry gates and the plan, before
#                        any study: the freeze checklist (python -m oal.program.checklist) then
#                        reads them, and the same command without --prepare runs the studies
#                        against the same freeze, gates record and plan
#
# eval needs a clean committed tree, a passing G0 and the study's own gates; a failed gate
# makes that study not run. A and B are protected: interrupted at a contingency's end they
# archive complete consecutive 64-parent blocks (python -m oal.program.plan archive). Each step
# is recorded in runs/program/steps[-dev].jsonl with its attempts, wall and CPU times, peak
# memory, actual threads, failures and restarts (measured), gathered in timings[-dev].json.
# The build and the native module are always this tree's (program_build, program_native), so
# the freeze record, the gates and every study load the same binaries and oal_engine.
# Exit status: 0 done (a study that did not run is recorded, not an error), 2 refused before
# anything ran (another run_all holds the lock, a bad argument, a stale input), 128 + n when
# stopped by signal n. The operator sequence from a clean commit to the report is in
# experiments/program/README.md ("From a clean commit to the report").
# Environment: see experiments/program/common.sh.
set -euo pipefail
# shellcheck source=experiments/program/common.sh
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

given_workers=0
for a in "$@"; do [[ $a == --workers ]] && given_workers=1; done
program_init all "" "$@"
MODE=$PROGRAM_SPLIT
WORKERS=$PROGRAM_WORKERS
[[ $given_workers == 0 ]] && WORKERS=20
BUDGET=
CONSTRAINT=
GATES=0
DRY=0
PREPARE=0
FRESH=0
NON_E=0
set -- "${PROGRAM_REST[@]+"${PROGRAM_REST[@]}"}"
while [[ $# -gt 0 ]]; do
    case $1 in
    --budget-minutes) BUDGET=${2:?--budget-minutes needs a value}; shift 2 ;;
    --constraint) CONSTRAINT=${2:?--constraint needs a value}; shift 2 ;;
    --gates) GATES=1; shift ;;
    --non-e-gib) NON_E=$2; shift 2 ;;
    --fresh) FRESH=1; shift ;;
    --dry-run) DRY=1; shift ;;
    --prepare) PREPARE=1; shift ;;
    *) program_usage ;;
    esac
done
if ((WORKERS > 20)); then
    echo "--workers $WORKERS exceeds the 20-thread ceiling of the plan (ruling G)" >&2
    exit 2
fi
if [[ -n $BUDGET && -z $CONSTRAINT ]] || [[ -z $BUDGET && -n $CONSTRAINT ]]; then
    echo "--budget-minutes and --constraint go together: only a documented loss of resources" \
        "independent of outcomes activates the drop order (ruling G); without both the" \
        "registered plan runs uncapped" >&2
    exit 2
fi
if [[ $PREPARE == 1 && -n $BUDGET ]]; then
    echo "--prepare records no contingency: give --budget-minutes and --constraint to the run" >&2
    exit 2
fi
[[ $MODE == eval ]] && GATES=1
# --fresh resets the launcher's retry count too, in development only.
LFRESH=()
[[ $FRESH == 1 && $MODE == dev ]] && LFRESH=(--fresh)
RUNS=$(realpath -m "${OAL_RUNS:-$PROGRAM_ROOT/runs}")/program
export OAL_RUNS=${RUNS%/program}
SUFFIX=$([[ $MODE == eval ]] && echo "" || echo "-$MODE")
STEPS=$RUNS/steps$SUFFIX.jsonl
HERE=$PROGRAM_ROOT/experiments/program
PARENTS=()
KEY=${PROGRAM_PARENTS:+@$PROGRAM_PARENTS-parents} # a step is "done" only for the same parent count
# step_name LETTER: the step's name; --parents applies to A, B and E only, so only theirs carry it.
step_name() { case $1 in a | b | e) echo "$1$KEY" ;; *) echo "$1" ;; esac; }
[[ -n $PROGRAM_PARENTS ]] && PARENTS=(--parents "$PROGRAM_PARENTS")

plan() { program_py -m oal.program.plan "$@"; }
pget() { plan get --mode "$MODE" --runs "$RUNS" "$@"; }
calc() { awk "BEGIN { print $* }"; }

# record NAME EXIT STATUS REASON [DETAIL_JSON]: a step that did not run a command, with the
# freeze it was decided under (appended whole, after a final line a crash cut short).
record() {
    program_py -m oal.program.launch record --steps "$STEPS" --name "$1" --exit "$2" \
        --status "$3" --reason "$4" --freeze "$FREEZE_RECORD" ${5:+--detail "$5"}
}

# final_of NAME: prints done or blocked when the step's last launch under this freeze ended for
# good (python -m oal.program.launch final, which says so on stderr), nothing otherwise
# (--fresh: nothing). A line of another freeze (an earlier commit's development run) or one cut
# short by a kill is never this freeze's result.
final_of() {
    [[ $FRESH == 1 || ! -f $STEPS ]] && return 0
    program_py -m oal.program.launch final --steps "$STEPS" --name "$1" \
        --freeze "$FREEZE_RECORD" || true
}

# ---- an operator's stop ------------------------------------------------------------------
# SIGINT (Ctrl-C), SIGTERM or SIGHUP (a closed terminal), to this script, its process group or
# the running launcher, stops the program: the launcher passes the signal on to its command's
# tree (and kills the tree if it does not end), records one interrupted launch that spends no
# retry, and this script then exits without starting anything else (128 + the signal). Rerun
# the same command to continue: the order A, B, F, E, C, D resumes at the interrupted study.
STOP=
LAUNCHER=
stopped() {
    echo "== stopped by SIG$STOP: nothing else started; rerun the same command to continue" >&2 ||
        true
    exit $((128 + $(kill -l "$STOP")))
}
on_signal() {
    STOP=${STOP:-$1}
    # A launch: pass the signal on and let it record its end; run_launcher then stops.
    if [[ -n $LAUNCHER ]]; then kill -s "$1" "$LAUNCHER" 2>/dev/null || true; else stopped; fi
}
trap 'on_signal INT' INT
trap 'on_signal TERM' TERM
trap 'on_signal HUP' HUP

# run_launcher ARGS...: python -m oal.program.launch ARGS, run in the background so that a
# signal to this script reaches it at once (bash runs a trap only between foreground commands),
# with SIGINT restored (bash starts a background command with SIGINT ignored). Sets
# LAUNCH_CODE. Stops the program after a launch the operator stopped: a signal this script
# received, a launch line holding operator_signal, or a launcher that itself ended by SIGHUP,
# SIGINT or SIGTERM (a signal after its end line).
run_launcher() {
    local before name=$1
    shift
    before=$( (wc -l <"$STEPS") 2>/dev/null || echo 0)
    (trap - INT && cd "$PROGRAM_ROOT/python" && exec "$PROGRAM_PY" -m oal.program.launch "$@") &
    LAUNCHER=$!
    while :; do
        LAUNCH_CODE=0
        wait "$LAUNCHER" || LAUNCH_CODE=$?
        # A trap ended the wait while the launcher still runs: wait for it to end.
        ((LAUNCH_CODE > 128)) && kill -0 "$LAUNCHER" 2>/dev/null && continue
        break
    done
    LAUNCHER=
    [[ -n $STOP ]] && stopped
    # The end line of this launch among the lines it appended: its status (crashed when there is
    # none: the launcher was killed before or while writing it, and the next run_all records the
    # crash) and whether the operator stopped it. A line cut short is never read as a status.
    # Tab-separated: a status may hold a space ("not run").
    IFS=$'\t' read -r LAUNCH_STATUS stop_by < <(tail -n +"$((${before:-0} + 1))" "$STEPS" 2>/dev/null |
        "$PROGRAM_PY" -c 'import json, sys
name, code = sys.argv[1], int(sys.argv[2])
end = {}
for line in sys.stdin:
    try:
        r = json.loads(line)
    except ValueError:
        continue
    if isinstance(r, dict) and r.get("name") == name and r.get("status") != "started":
        end = r
e = end.get("exit")
own = e if isinstance(e, int) and 0 <= e < 256 else 128 + abs(e) if isinstance(e, int) else None
sig = end.get("operator_signal")
if not sig and code in (129, 130, 143) and code != own:
    sig = {129: "HUP", 130: "INT", 143: "TERM"}[code]
print(end.get("status") or "crashed", str(sig or "-").removeprefix("SIG"), sep="\t")' "$name" "$LAUNCH_CODE")
    if [[ $stop_by != - ]]; then
        STOP=$stop_by
        stopped
    fi
}

# Ruling G's ceiling, read literally, before anything runs: every study's configured pools at or
# below --workers (python -m oal.program.plan make refuses a layout above it, exit 2).
if ! why=$(plan make --mode "$MODE" --runs "$RUNS" --workers "$WORKERS" --non-e-gib "$NON_E" \
    --dry-run 2>&1 >/dev/null); then
    echo "$why" >&2
    exit 2
fi

echo "== OAL-CPU-01 program, mode $MODE, $WORKERS threads${BUDGET:+, contingency of $BUDGET min}" >&2
echo "   output $RUNS" >&2

# ---- freeze, gates, plan ----------------------------------------------------------------
if [[ $DRY == 1 ]]; then
    plan make --mode "$MODE" --runs "$RUNS" --workers "$WORKERS" --non-e-gib "$NON_E" --dry-run
    if [[ -n $BUDGET ]]; then
        echo "   (a contingency of $BUDGET minutes would then be recorded: $CONSTRAINT)" >&2
    fi
    echo "   (dry run: nothing executed; steps would be freeze, gates, plan, then A, B, F, E," \
        "C and D in that order, each at its full allocation unless a contingency is recorded," \
        "then the report)" >&2
    exit 0
fi
# One run_all at a time, for its whole run (the build, the freeze, the gates, --prepare and every
# study): an exclusive lock on program.lock beside the steps files. A second run_all (or a
# launch or reconcile of the same runs started by hand) refuses, exit 2. The kernel releases the
# lock when this script and the launches it hands it to (OAL_PROGRAM_LOCK_FD) have ended, also
# after a kill; a study's command never holds it. A study's command killed with neither (it
# runs in a session of its own) is ended by the reconcile below before its crash is recorded.
mkdir -p "$RUNS"
exec {LOCK_FD}>>"$RUNS/program.lock"
if ! flock -n "$LOCK_FD"; then
    echo "another run_all.sh, launch or reconcile of $RUNS is running (program.lock): one at a" \
        "time; nothing was started" >&2
    exit 2
fi
export OAL_PROGRAM_LOCK_FD=$LOCK_FD
# The operator's handle for a stop: this script's pid in run_all.pid beside the lock, written
# under it and removed when this script exits (a kill -9 leaves it, stale, and the lock free:
# README, "Stopping and resuming").
PID_FILE=$RUNS/run_all.pid
echo "$$" >"$PID_FILE.tmp" && mv -f "$PID_FILE.tmp" "$PID_FILE"
trap 'rm -f "$PID_FILE"' EXIT
# A launch that started and never wrote its end (the whole run was killed: power loss, an
# out-of-memory kill of its cgroup, an operator's kill) is recorded now, before any new launch,
# as a crashed attempt that counts as a restart (python -m oal.program.launch reconcile).
program_py -m oal.program.launch reconcile --steps "$STEPS"
# The build: eval always builds from the clean tree (a given OAL_BIN must be byte-identical);
# development keeps a given OAL_BIN. The native module is always this tree's private build
# (program_native), so the freeze record, the gates and every study load the same oal_engine.
program_build
program_native # once: nothing when program_build has just built it
export OAL_BIN PROGRAM_NATIVE_SHA PROGRAM_NATIVE_SOURCE
"$HERE/freeze.sh" "$MODE" --workers "$WORKERS"
FREEZE_RECORD=$RUNS/freeze$SUFFIX.json
GATES_RECORD=$RUNS/gates$SUFFIX.json

# gates_final: the gates record of this freeze is complete. It is final, pass or fail: only a
# gates step that crashed before writing its verdict runs again (development: --fresh reruns).
gates_final() {
    "$PROGRAM_PY" - "$GATES_RECORD" "$FREEZE_RECORD" <<'PY'
import json, sys
try:
    g, f = (json.load(open(p)) for p in sys.argv[1:3])
except (OSError, ValueError):
    sys.exit(1)
sys.exit(0 if g.get("complete") is True and g.get("freeze_fingerprint") == f.get("fingerprint") else 1)
PY
}
if [[ $GATES == 1 ]]; then
    if gates_final && ! [[ $FRESH == 1 && $MODE == dev ]]; then
        echo "-- gates: the record of this freeze is complete and final ($GATES_RECORD)" >&2
    else
        run_launcher gates --steps "$STEPS" --name gates --threads "$WORKERS" \
            --tier "G0-G6" --reason "entry gates G0-G6" --freeze "$FREEZE_RECORD" \
            "${LFRESH[@]+"${LFRESH[@]}"}" -- \
            "$PROGRAM_PY" -m oal.program.gates --mode "$MODE" --runs "$RUNS"
    fi
fi
replan=()
[[ $MODE == dev ]] && replan=(--replan)
plan make --mode "$MODE" --runs "$RUNS" --workers "$WORKERS" --non-e-gib "$NON_E" \
    "${replan[@]+"${replan[@]}"}"
# A kept evaluation plan is the schedule: its threads decide.
PLANNED=$(pget workers)
if [[ $PLANNED != "$WORKERS" ]]; then
    echo "   the plan was made for $PLANNED threads, not $WORKERS: following the plan" >&2
    WORKERS=$PLANNED
fi
if [[ $PREPARE == 1 ]]; then
    echo "== prepared: $FREEZE_RECORD, $([[ $GATES == 1 ]] && echo "$GATES_RECORD, ")and the" \
        "plan; no study started." >&2
    echo "   next: python -m oal.program.checklist --runs $RUNS (from python/), then this" \
        "command without --prepare" >&2
    exit 0
fi
CONT=$RUNS/contingency$SUFFIX.json
[[ $FRESH == 1 && $MODE == dev ]] && rm -f "$CONT" "$RUNS/e/dev/tier-lock.json"
if [[ -n $BUDGET ]]; then
    plan contingency --mode "$MODE" --runs "$RUNS" --budget-minutes "$BUDGET" \
        --constraint "$CONSTRAINT"
elif [[ -f $CONT ]]; then
    echo "   a contingency is recorded ($CONT): following it, its window end unchanged" >&2
fi

gate_ok() { # gate_ok G0 G1 ...: eval needs every named gate passed on the frozen build
    [[ $MODE == dev ]] && return 0
    "$PROGRAM_PY" - "$GATES_RECORD" "$FREEZE_RECORD" "$@" <<'PY'
import json, sys
try:
    rec, f = (json.load(open(p)) for p in sys.argv[1:3])
    g = rec["gates"]
except (OSError, KeyError, ValueError):
    sys.exit(1)
same = (
    rec.get("complete") is True
    and rec.get("freeze_fingerprint") == f.get("fingerprint")
    and rec.get("native_module_sha256") == f.get("native_module_sha256")
)
sys.exit(0 if same and all(g.get(n, {}).get("status") == "passed" for n in sys.argv[3:]) else 1)
PY
}

# dep_ok LETTER: eval needs each study the plan names (C needs F's full production run, ruling
# G and the F-to-C dependency); development C draws its own demonstrations. F done (every
# check passed, the rental's dry run included) admits C. So does an F that ended otherwise when
# its production corpus admits C on its own evidence: audit decision, leakage, integrity,
# quotas, commitment and the exports C reads all verify (python -m oal.program.f_corpus
# c-admission). A failed check that concerns only the language-model rental (the exact-resume
# dry run, the Qwen bundle) leaves F blocked and the rental no-go, never C; a bad corpus, a
# defect in an export C reads or a missing audit blocks C.
dep_ok() {
    [[ $MODE == dev ]] && return 0
    local deps
    deps=$(pget "$1" depends_on | tr -d "[]',\"")
    local adm code
    for dep in $deps; do
        [[ $(pget "$dep" tier) == full ]] || return 1
        [[ $(final_of "$dep" 2>/dev/null) == done ]] && continue
        [[ $dep == f ]] || return 1
        # The basis of C's admission (or refusal) is F's own record, f/<mode>/c_admission.json,
        # which the command writes whole and prints: C is admitted only on exit 0 with that
        # record, as printed, saying so. Its content and hash go into the steps file.
        code=0
        adm=$(program_py -m oal.program.f_corpus c-admission "$RUNS/f/$MODE" 2>&1 >/dev/null) ||
            code=$?
        echo "$adm" >&2
        local ok detail
        { read -r ok && read -r detail; } < <(printf '%s' "$adm" | "$PROGRAM_PY" -c 'import hashlib, json, sys
path, code = sys.argv[1], int(sys.argv[2])
lines = [l for l in sys.stdin.read().splitlines() if l.strip()]
try:
    printed = json.loads(lines[-1])
except (IndexError, ValueError):
    printed = None
try:
    raw = open(path, "rb").read()
    doc = json.loads(raw)
except (OSError, ValueError):
    raw, doc = b"", None
out = {"admission_record": path}
if code in (0, 3) and isinstance(doc, dict) and doc == printed \
        and doc.get("schema") == "oal.f.c_admission/1":
    out |= {"admission": doc, "admission_record_sha256": hashlib.sha256(raw).hexdigest()}
    ok = code == 0 and doc.get("c_admitted") is True
else:
    out |= {"admission": None, "output": lines[-20:],
            "admission_problem": "this check wrote no c_admission.json matching its output"}
    ok = False
print(int(ok))
print(json.dumps(out))' "$RUNS/f/$MODE/c_admission.json" "$code")
        [[ $code == 0 && $ok != 1 ]] && code=3
        record c-admission "$code" "$([[ $code == 0 ]] && echo admitted || echo "not admitted")" \
            "C's dependency on F read from F's production corpus (f_corpus c-admission, f/$MODE/c_admission.json): F did not end done under this freeze" \
            "$detail"
        [[ $code == 0 ]] || return 1
    done
    return 0
}

# ---- one study ---------------------------------------------------------------------------
# launch LETTER: runs the study at its tier and threads; under a contingency, until its window.
launch() {
    local x=$1 tier threads cmd=() gates until= left= dcap=() arms
    tier=$(pget "$x" tier)
    threads=$(pget "$x" threads)
    gates=$(pget "$x" gates | tr -d "[]',\"")
    if [[ $tier == "not run" || $tier == omit ]]; then
        record "$x" 0 skipped "$(pget "$x" reason)"
        echo "-- $x: skipped ($(pget "$x" reason))" >&2
        return 0
    fi
    # shellcheck disable=SC2086
    if ! gate_ok $gates; then
        record "$x" 0 "not run" "entry gate ($gates) not passed"
        echo "-- $x: not run (entry gate $gates not passed)" >&2
        return 0
    fi
    if ! dep_ok "$x"; then
        record "$x" 0 "not run" "needs $(pget "$x" depends_on) complete at its full tier"
        echo "-- $x: not run (F's full production corpus does not admit it: C is blocked)" >&2
        return 0
    fi
    until=$(pget "$x" window_end_epoch)
    if [[ -n $until ]]; then
        left=$(calc "($until - $(date +%s.%N)) / 60")
        if [[ $(calc "($left <= 0) ? 1 : 0") == 1 ]]; then
            record "$x" 0 "not run" "window passed before it could start"
            echo "-- $x: not run (its contingency window has passed)" >&2
            return 0
        fi
        # D: what is left of its window less 3 minutes for the checkpoint and the analysis;
        # no training without a positive remainder (ruling G).
        if [[ $x == d ]]; then
            local cap
            cap=$(calc "$left - 3")
            if [[ $(calc "($cap <= 0) ? 1 : 0") == 1 ]]; then
                record "$x" 0 "not run" "no positive remainder of D's window after the 3-minute reserve"
                echo "-- d: not run (no positive training remainder in its window)" >&2
                return 0
            fi
            dcap=(--cap-min "$cap")
        fi
    fi
    # The study's pools: worker processes single-threaded, C's training up to 8, D its own.
    local kv
    for kv in $(pget "$x" pools); do export "${kv?}"; done
    export OAL_TIER=$tier
    OAL_C_PARENTS=$(pget "$x" OAL_C_PARENTS) OAL_D_SEEDS=$(pget "$x" OAL_D_SEEDS)
    OAL_F_QUOTAS=$(pget "$x" OAL_F_QUOTAS) OAL_E_ARMS=$(pget "$x" OAL_E_ARMS)
    export OAL_C_PARENTS OAL_D_SEEDS OAL_F_QUOTAS OAL_E_ARMS
    case $x in
    a | b | c | d | f)
        # Every runner takes the unified arguments (dev|eval, --workers N); A and B also take the
        # development --parents; F's production tier is the plan's (development stays smoke);
        # D reads its tier from OAL_D_SEEDS and has no cap unless a contingency gives one.
        local extra=()
        [[ $x == a || $x == b ]] && extra=("${PARENTS[@]+"${PARENTS[@]}"}")
        [[ $x == f && $MODE == eval ]] && extra=(--tier "$tier")
        [[ $x == c && $MODE == eval ]] && extra=(--tier "$OAL_C_PARENTS")
        [[ $x == d ]] && extra=("${dcap[@]+"${dcap[@]}"}")
        cmd=("$HERE/run_$x.sh" "$MODE" --workers "$threads" "${extra[@]+"${extra[@]}"}") ;;
    e)
        # E's tier is fixed once, before its first arm, and locked (ruling E): the registered
        # tier, or in a contingency the largest that fits its window from the actual launch.
        # Every tier runs through run_e.sh --arms, a program a real `timeout` can run.
        arms=$(plan e-launch --mode "$MODE" --runs "$RUNS" --non-e-gib "$NON_E")
        if [[ $arms == omit ]]; then
            record "$x" 0 skipped "ruling E: no tier fits its window from the actual launch"
            echo "-- e: omitted at launch (ruling E; see $RUNS/e/$MODE/tier-lock.json)" >&2
            return 0
        fi
        tier=$("$PROGRAM_PY" -c 'import json, sys; print(json.load(open(sys.argv[1]))["tier"])' \
            "$RUNS/e/$MODE/tier-lock.json")
        cmd=("$HERE/run_e.sh" "$MODE" --workers "$threads" --arms "$arms"
            "${PARENTS[@]+"${PARENTS[@]}"}") ;;
    esac
    echo "-- $x: tier $tier, $threads threads${until:+, window ends $(date -d "@${until%.*}" '+%F %T')}: ${cmd[*]}" >&2
    # What the runner reports it ran is recorded beside the plan's tier: development F runs its
    # smoke tier, development C its pilot, development D the calibration. F states it in its
    # freeze record, which every audit rewrites: a resumed generation keeps the run.json of the
    # launch that generated it, so run.json would not show what this launch ran.
    local report=()
    case $x in
    f) report=(--tier-report "$RUNS/f/$MODE/freeze.json") ;;
    c) report=(--tier-report "$RUNS/c/$MODE/manifest.json") ;;
    d) [[ $MODE == eval ]] && report=(--tier-report "$RUNS/d/eval/pilot/plan.json") ||
        tier="calibration (development)" ;;
    esac
    run_launcher "$(step_name "$x")" --steps "$STEPS" --name "$(step_name "$x")" \
        --threads "$threads" --thread-total "$(pget "$x" thread_total)" --tier "$tier" \
        --freeze "$FREEZE_RECORD" "${report[@]}" ${until:+--until-epoch "$until"} \
        "${LFRESH[@]+"${LFRESH[@]}"}" -- "${cmd[@]}"
    # Exit 2: refused (by the runner, or by the launcher before it started anything: the work's
    # retries are used, recorded as not run); nothing was capped. A refusal is not final: the
    # next run_all launches the study again, once the cause is removed.
    [[ $LAUNCH_CODE == 2 ]] && return 0
    if [[ $LAUNCH_STATUS == capped && ($x == a || $x == b) ]]; then
        plan archive --exp "$x" --run-dir "$RUNS/$x/$MODE" || true
        echo "-- $x: capped at the window's end; complete 64-parent blocks archived" >&2
    fi
    return 0
}

read -r -a ORDER <<<"$(pget order)" # the registered order: A, B, F, E, C, D
for x in "${ORDER[@]}"; do
    # Done, or blocked (exit 3: a registered check failed; a genuine result, final like a
    # completed gates record), under this freeze: never launched again for this freeze
    # (development --fresh reruns it). A refused, failed, interrupted or crashed study runs.
    [[ -n $(final_of "$(step_name "$x")") ]] && continue
    launch "$x"
done

# ---- timings and the report --------------------------------------------------------------
"$PROGRAM_PY" - "$STEPS" "$RUNS/timings$SUFFIX.json" "$MODE" "$WORKERS" "$CONT" <<'PY'
import json, os, sys
steps_path, out, mode, workers, cont = sys.argv[1:6]
lines = [l for l in open(steps_path).read().splitlines() if l.strip()]
rows = []
for i, l in enumerate(lines):
    try:
        rows.append(json.loads(l))
    except ValueError:
        if i < len(lines) - 1:
            raise
        # A final line cut short by a crash is skipped, as the report's read_rows does.
# A launch's `started` line marks it started (plan.started); its measured line follows.
starts = [s for s in rows if s.get("status") == "started"]
steps = [s for s in rows if s.get("status") != "started"]
per = {}
for s in starts:
    p = per.setdefault(s["name"].split("@")[0], {})
    p["launches_started"] = p.get("launches_started", 0) + 1
for s in steps:
    name = s["name"].split("@")[0]
    p = per.setdefault(name, {})
    for k, v in {"launches": 0, "attempts": 0, "restarts": 0, "failures": [], "wall_s": 0.0,
                 "cpu_s": 0.0, "peak_rss_mib_tree_sampled": None, "peak_threads_sampled": None,
                 "crashed_launches": 0, "cpu_s_complete": True, "wall_s_complete": True,
                 "last_status": None}.items():
        p.setdefault(k, v)
    p["launches"] += 1
    p["attempts"] += len(s.get("attempts") or [])
    p["restarts"] += int(s.get("restarts") or 0)
    p["failures"] += list(s.get("failures") or [])
    p["wall_s"] += float(s.get("wall_s") or 0)
    p["cpu_s"] += float(s.get("cpu_s") or 0)
    # A crashed launch (python -m oal.program.launch reconcile): wall time to its last
    # heartbeat, CPU time unknown, so the sums are lower bounds.
    if s.get("status") == "crashed":
        p["crashed_launches"] += 1
        p["cpu_s"] += float(s.get("cpu_s_recorded_attempts") or 0)
        p["cpu_s_complete"] = False
    if s.get("cpu_s_complete") is False:  # an operator's stop: a lower bound
        p["cpu_s_complete"] = False
    if s.get("wall_s") is None:
        p["wall_s_complete"] = False
    for k in ("peak_rss_mib_tree_sampled", "peak_threads_sampled"):
        if s.get(k) is not None:
            p[k] = max(p[k] or 0, s[k])
    p["last_status"] = s.get("status")
# A resumed run_all adds a launch: every launch after the first that ran is a restart.
# A study whose only launch has no end yet (its launcher died; the next run_all records it as
# crashed) has a start and no measured row.
for p in per.values():
    p["restarts_across_launches"] = max(0, p.get("attempts", 0) - 1)
json.dump({"schema": "oal.program.timings/2", "mode": mode, "workers": int(workers),
           "contingency": json.load(open(cont)) if os.path.exists(cont) else None,
           "evidence": "measured", "per_study": per, "steps": steps}, open(out, "w"), indent=2)
PY
program_py -m oal.program.report --runs "$RUNS" --out "$RUNS/report.html"
