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
# finished steps are skipped (--fresh reruns them; the runners themselves skip work already
# written). An infrastructure failure is retried at most twice with identical inputs, counted
# over every launch of the same frozen work (the gates or a study, under the same freeze
# fingerprint and tier), crashed attempts of a killed run included; a refusal or a blocked
# check is not retried (python -m oal.program.launch), and a study blocked under this freeze is
# never launched again (development --fresh reruns it and starts the count again).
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
# anything ran. The operator sequence from a clean commit to the report is in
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

# record NAME EXIT STATUS REASON: a step that did not run a command.
record() {
    mkdir -p "$RUNS"
    program_py - "$STEPS" "$@" <<'PY'
import sys
from pathlib import Path
from oal.program.launch import append_rows
path, name, code, status, reason = sys.argv[1:6]
row = {"name": name, "exit": int(code), "wall_s": 0.0, "threads": 0, "status": status,
       "reason": reason, "evidence": "measured"}
append_rows(Path(path), [row])  # after a final line a crash cut short, never glued onto it
PY
}

done_before() {
    [[ $FRESH == 1 || ! -f $STEPS ]] && return 1
    # A last line with no newline after it was cut short by a kill: it is no result.
    if [[ -z $(tail -c 1 "$STEPS") ]]; then cat "$STEPS"; else sed '$d' "$STEPS"; fi |
        grep -E "\"name\": \"$1\", \"exit\": 0, .*\"status\": \"(done|passed)\"" >/dev/null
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
# A launch that started and never wrote its end (the whole run was killed: power loss, an
# out-of-memory kill of its cgroup, an operator's kill) is recorded now, before any new launch,
# as a crashed attempt that counts as a restart (python -m oal.program.launch reconcile).
program_py -m oal.program.launch reconcile --steps "$STEPS"
# The build: eval always builds from the clean tree (a given OAL_BIN must be byte-identical);
# development keeps a given OAL_BIN. The native module is always this tree's private build
# (program_native), so the freeze record, the gates and every study load the same oal_engine.
program_build
[[ -n ${PROGRAM_NATIVE_SHA:-} ]] || program_native
export OAL_BIN PROGRAM_NATIVE_SHA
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
        program_py -m oal.program.launch --steps "$STEPS" --name gates --threads "$WORKERS" \
            --tier "G0-G6" --reason "entry gates G0-G6" --freeze "$FREEZE_RECORD" \
            "${LFRESH[@]+"${LFRESH[@]}"}" -- \
            "$PROGRAM_PY" -m oal.program.gates --mode "$MODE" --runs "$RUNS" || true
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
    for dep in $deps; do
        [[ $(pget "$dep" tier) == full ]] || return 1
        done_before "$dep" && continue
        [[ $dep == f ]] || return 1
        program_py -m oal.program.f_corpus c-admission "$RUNS/f/$MODE" || return 1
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
    local code=0 status
    program_py -m oal.program.launch --steps "$STEPS" --name "$(step_name "$x")" \
        --threads "$threads" --thread-total "$(pget "$x" thread_total)" --tier "$tier" \
        --freeze "$FREEZE_RECORD" "${report[@]}" ${until:+--until-epoch "$until"} \
        "${LFRESH[@]+"${LFRESH[@]}"}" -- "${cmd[@]}" || code=$?
    # Exit 2: refused (by the runner, or by the launcher before it started anything: the work's
    # retries are used or it ended for good); nothing was capped.
    [[ $code == 2 ]] && return 0
    # A launcher killed before or while writing its own end row has no result: it is a crash,
    # which the next run_all records (reconcile), and the cut line is never read as a status.
    status=$(tail -n 1 "$STEPS" | "$PROGRAM_PY" -c 'import json, sys
try: r = json.load(sys.stdin)
except ValueError: r = {}
print(r.get("status") if r.get("name") == sys.argv[1] else "crashed")' "$(step_name "$x")")
    if [[ $status == capped && ($x == a || $x == b) ]]; then
        plan archive --exp "$x" --run-dir "$RUNS/$x/$MODE" || true
        echo "-- $x: capped at the window's end; complete 64-parent blocks archived" >&2
    fi
    return 0
}

read -r -a ORDER <<<"$(pget order)" # the registered order: A, B, F, E, C, D
for x in "${ORDER[@]}"; do
    done_before "$(step_name "$x")" && { echo "-- $x: done in an earlier run" >&2; continue; }
    # A study blocked under this freeze (exit 3: a registered check failed) is a genuine result
    # and final, like a completed gates record: never launched again for this freeze
    # (development --fresh reruns it).
    if ! [[ $FRESH == 1 && $MODE == dev ]] &&
        program_py -m oal.program.launch blocked --steps "$STEPS" --name "$(step_name "$x")" \
            --freeze "$FREEZE_RECORD"; then
        continue
    fi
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
