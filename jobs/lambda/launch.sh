#!/usr/bin/env bash
# Rent one Lambda GPU, run the frozen job, export artifacts and confirm termination.
#
#   export LAMBDA_API_KEY=...          # in this shell only; never in a file
#   jobs/lambda/launch.sh jobs/lambda/rental.json jobs/lambda/frozen/<name>.json
#
# Order of operations (each step must succeed before the next):
#   1. verify the frozen manifest       5. wait for the instance and ship the frozen tree
#   2. preflight checklist and budget    6. start run_job.sh (training deadline from the plan)
#   3. arm the watchdog, BEFORE launch   7. pull artifacts early and every export_every_seconds
#   4. launch one instance by name       8. final export, terminate, confirm, report
#
# Any failure after step 4, and SIGHUP, SIGINT or SIGTERM to this script or its whole
# process group (terminal closed, ^C, logout), still runs the final export (bounded)
# and terminate-confirm from the EXIT trap. The trap ignores further signals, and the
# log tee runs in its own session so a hangup cannot take the log pipe down with it.
# SIGKILL, power loss or a sleeping machine skip the trap; the watchdog covers those.
#
# The watchdog is a separate session (setsid) on this machine and terminates the
# instance at the plan's deadline even if this script, the instance or the training
# process hangs or dies. It targets the run name and the instance id once known. This
# script stops it only after the API has confirmed the termination of an instance it
# actually returned. If the launch request failed and no instance appears within the
# grace period, the watchdog stays armed until its deadline, because the provider can
# still create the instance late. Keep this machine awake and online until the summary
# prints "termination confirmed".
#
# Every run appends its planned and its estimated final cost to EXPORT_DIR/ledger.jsonl;
# the preflight adds runs not yet reconciled in rental.json's prior spend.
#
# --rehearsal runs the identical sequence against the local mock API (mock_lambda.py),
# with a local directory standing in for the instance and the CPU venv instead of a
# GPU environment, and refuses any API base that is not on loopback. Used by
# python/tests/test_qwen_launch_rehearsal.py. Rehearsal-only knobs for the failure
# tests: OAL_REHEARSAL_API_TIMEOUT, OAL_REHEARSAL_GRACE_S, OAL_REHEARSAL_WATCHDOG_FIRE_S.
# Rehearsal-only knobs that keep the tests independent of the host: OAL_PYTHON, the CPU
# interpreter for the stand-in instance (default python/.venv/bin/python of this checkout,
# which a git worktree does not have), and OAL_REHEARSAL_EXPORT_FREE_BYTES, the free space
# the preflight's export check sees (see preflight.py). A real launch ignores both.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
cd "$REPO"

[[ $# -ge 2 ]] || { echo "usage: $0 RENTAL_JSON MANIFEST_JSON [--rehearsal]" >&2; exit 2; }
RENTAL="$(realpath "$1")"
MANIFEST="$(realpath "$2")"
MODE=real
[[ "${3:-}" == "--rehearsal" ]] && MODE=rehearsal

: "${LAMBDA_API_KEY:?export LAMBDA_API_KEY in this shell first}"

jget() {  # jget FILE dotted.key -> scalar or JSON
  python3 - "$1" "$2" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
for k in sys.argv[2].split("."):
    d = d[int(k)] if isinstance(d, list) else d[k]
print(json.dumps(d) if isinstance(d, (list, dict)) or d is None else d)
PY
}
now() { python3 -c 'import time; print(f"{time.time():.3f}")'; }
add() { python3 -c "import sys; print(f'{float(sys.argv[1]) + float(sys.argv[2]):.3f}')" "$1" "$2"; }
log() { printf '%s [launch] %s\n' "$(date -u +%H:%M:%SZ)" "$*"; }

CONFIG_REL="$(jget "$RENTAL" config)"
CONFIG_NAME="$(jget "$CONFIG_REL" name)"
API_BASE="$(jget "$RENTAL" api_base)"
API_AUTH="$(jget "$RENTAL" api_auth)"
EXPORT_ROOT="$(jget "$RENTAL" export_dir)"
[[ "$EXPORT_ROOT" = /* ]] || EXPORT_ROOT="$REPO/$EXPORT_ROOT"
EXPORT_EVERY="$(jget "$RENTAL" export_every_seconds)"
SEEDS="$(python3 -c 'import json,sys; print(" ".join(map(str, json.load(open(sys.argv[1]))["seed_indices"])))' "$RENTAL")"
RUN_NAME="oal-${CONFIG_NAME}-$(date -u +%Y%m%dT%H%M%SZ)"
RUN_DIR="$EXPORT_ROOT/$RUN_NAME"
mkdir -p "$RUN_DIR/export" "$RUN_DIR/watchdog"
# tee in its own session: a hangup or ^C to this process group must not kill the log
# pipe, or the first log line in finish() would die of SIGPIPE before terminate-confirm.
exec > >(exec setsid tee -p -a "$RUN_DIR/launch.log") 2>&1
TEE_PID=$!
log "run $RUN_NAME mode=$MODE"
LEDGER="$EXPORT_ROOT/ledger.jsonl"

PF_FLAGS=(--online)
FZ_FLAGS=()
LEDGER_FLAGS=()
WD_POLL=30
REQUEST_TIMEOUT=20
GRACE_S=300
API_POLL=5
WAIT_POLL=10
WD_EXIT_WAIT=60   # seconds the watchdog gets to see a confirmed termination itself
if [[ $MODE == rehearsal ]]; then
  PF_FLAGS+=(--rehearsal); FZ_FLAGS+=(--rehearsal); LEDGER_FLAGS+=(--rehearsal); WD_POLL=1
  EXPORT_EVERY="${OAL_REHEARSAL_EXPORT_EVERY:-2}"
  REQUEST_TIMEOUT="${OAL_REHEARSAL_API_TIMEOUT:-20}"
  GRACE_S="${OAL_REHEARSAL_GRACE_S:-10}"
  API_POLL=0.2; WAIT_POLL=0.2; WD_EXIT_WAIT=5
fi
API=(python3 "$HERE/lambda_api.py" --api-base "$API_BASE" --auth "$API_AUTH"
     --request-timeout "$REQUEST_TIMEOUT")
[[ $MODE == rehearsal ]] && API+=(--require-loopback)
"${API[@]}" check-base >/dev/null || { log "refusing API base $API_BASE (https only; a rehearsal needs a loopback host)"; exit 2; }

log "1/8 verify frozen manifest"
# A real launch also re-reads Experiment F's freeze record of the dataset and refuses any corpus
# that is not production, full tier and frozen with every rental condition true (freeze.py).
python3 "$HERE/freeze.py" verify --manifest "$MANIFEST" "${FZ_FLAGS[@]}"
# Ruling A: nothing that ships may hold a sealed split (test or held-out rows), rehearsal or not.
# Checked here as well as in freeze.py, before anything is armed or launched.
SHIP_DIR="$(jget "$MANIFEST" dataset.path)"
[[ "$SHIP_DIR" = /* ]] || SHIP_DIR="$REPO/$SHIP_DIR"
SEALED_FILE="$(find "$SHIP_DIR" -type f \( -name 'test*' -o -name 'holdout*' \) -print -quit)"
if [[ -n "$SEALED_FILE" ]]; then
  log "refusing: $SEALED_FILE is a sealed split; ship Experiment F's RUN/exports/qwen only"
  exit 1
fi
cp "$MANIFEST" "$RUN_DIR/manifest.json"

log "2/8 preflight checklist and budget plan"
python3 "$HERE/preflight.py" --rental "$RENTAL" --manifest "$MANIFEST" --run-dir "$RUN_DIR" "${PF_FLAGS[@]}"
PLAN="$RUN_DIR/plan.json"
# Recorded before anything is armed or launched, at the plan's maximum, so a run that
# dies without a summary still counts against the month's limits.
python3 "$HERE/budget.py" ledger-append --ledger "$LEDGER" --run "$RUN_NAME" --event planned \
  --plan "$PLAN" --minutes "$(jget "$PLAN" max_billable_minutes)" "${LEDGER_FLAGS[@]}"

log "3/8 arm watchdog before launch"
T0="$(now)"   # taken before the launch request, so every deadline is early, never late
WD_FIRE_OFFSET="$(jget "$PLAN" offsets_s.watchdog_fire)"
if [[ $MODE == rehearsal && -n "${OAL_REHEARSAL_WATCHDOG_FIRE_S:-}" ]]; then
  WD_FIRE_OFFSET="$OAL_REHEARSAL_WATCHDOG_FIRE_S"
fi
FIRE_AT="$(add "$T0" "$WD_FIRE_OFFSET")"
TRAIN_DEADLINE="$(add "$T0" "$(jget "$PLAN" offsets_s.training_deadline)")"
setsid nohup python3 "$HERE/watchdog.py" arm --api-base "$API_BASE" --auth "$API_AUTH" \
  --instance-name "$RUN_NAME" --deadline-unix "$FIRE_AT" --state-dir "$RUN_DIR/watchdog" \
  --poll-seconds "$WD_POLL" </dev/null >"$RUN_DIR/watchdog/stdout.log" 2>&1 &
WD_PID=$!
for _ in $(seq 1 30); do
  [[ -f "$RUN_DIR/watchdog/watchdog.json" ]] && grep -q '"phase": "armed"' "$RUN_DIR/watchdog/watchdog.json" && break
  kill -0 "$WD_PID" 2>/dev/null || { log "watchdog exited before arming; nothing launched"; exit 1; }
  sleep 0.5
done
grep -q '"phase": "armed"' "$RUN_DIR/watchdog/watchdog.json" || { log "watchdog did not arm; nothing launched"; exit 1; }
log "watchdog pid $WD_PID fires at $(date -u -d "@${FIRE_AT%.*}" +%FT%TZ)"

INSTANCE_ID=""
IP=""
REMOTE_ROOT=""
SSH_USER=""
SSH_OPTS=()
JOB_STARTED=0

remote() {  # run a shell command in the instance's job root
  if [[ $MODE == rehearsal ]]; then (cd "$REMOTE_ROOT" && bash -c "$1"); else
    ssh "${SSH_OPTS[@]}" "$SSH_USER@$IP" "cd '$REMOTE_ROOT' && $1"; fi
}
pull() {  # copy job outputs off the instance; tolerate files vanishing mid-copy
  local rc=0
  if [[ $MODE == rehearsal ]]; then
    rsync -a --exclude '*.tmp' --exclude '*.tmp/' "$REMOTE_ROOT/out/" "$RUN_DIR/export/" || rc=$?
  else
    rsync -a --partial --timeout=120 --exclude '*.tmp' --exclude '*.tmp/' -e "ssh ${SSH_OPTS[*]}" \
      "$SSH_USER@$IP:$REMOTE_ROOT/out/" "$RUN_DIR/export/" || rc=$?
  fi
  [[ $rc == 0 || $rc == 24 ]] || log "export pull returned $rc"
  date -u +%FT%TZ >"$RUN_DIR/export/.last_pull"
}

finish() {
  local rc=$?
  trap '' HUP INT TERM PIPE   # a second hangup or ^C must not cut the teardown short
  set +e
  trap - EXIT
  kill -0 "$TEE_PID" 2>/dev/null || exec >>"$RUN_DIR/launch.log" 2>&1
  if [[ $JOB_STARTED == 1 ]]; then log "8/8 final export"; pull; fi
  log "8/8 terminate and confirm"
  "${API[@]}" terminate-confirm --name "$RUN_NAME" ${INSTANCE_ID:+--id "$INSTANCE_ID"} \
    --timeout-seconds 900 --grace-seconds "$GRACE_S" --poll-seconds "$API_POLL" \
    >"$RUN_DIR/termination.json"
  local trc=$?
  T_END="$(now)"
  local wd_armed=0
  if [[ $trc == 0 ]]; then
    # Confirmed for instances the API actually returned: the watchdog normally sees
    # them gone and exits by itself; stop it deliberately if it has not.
    for _ in $(seq 1 "$WD_EXIT_WAIT"); do kill -0 "$WD_PID" 2>/dev/null || break; sleep 1; done
    if kill -0 "$WD_PID" 2>/dev/null; then
      log "termination confirmed by API; stopping the watchdog deliberately (SIGKILL)"
      kill -KILL "$WD_PID" 2>/dev/null
    fi
  elif kill -0 "$WD_PID" 2>/dev/null; then
    wd_armed=1
    log "watchdog stays armed (pid $WD_PID) until $(date -u -d "@${FIRE_AT%.*}" +%FT%TZ); do not stop it"
  fi
  python3 - "$RUN_DIR" "$T0" "$T_END" "$trc" "$rc" "$wd_armed" <<'PY'
import json, math, sys
from pathlib import Path
run, t0, t_end = Path(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3])
trc, rc, wd_armed = int(sys.argv[4]), int(sys.argv[5]), sys.argv[6] == "1"
plan = json.loads((run / "plan.json").read_text())
term = json.loads((run / "termination.json").read_text() or "{}")
wd = json.loads((run / "watchdog" / "watchdog.json").read_text())
minutes = math.ceil((t_end - t0) / 60)
rate = float(plan["rate_usd_per_hour"])
summary = {
    "termination_confirmed": bool(term.get("confirmed")) and trc == 0,
    "nothing_observed": bool(term.get("nothing_observed")),
    "instances": term.get("instances"),
    "watchdog_phase": wd.get("phase"),
    "watchdog_left_armed": wd_armed,
    "launch_exit_code": rc,
    "estimated_billed_minutes_upper_bound": minutes,
    "estimated_compute_usd": round(minutes * rate / 60, 2),
    "plan_max_billable_minutes": plan["max_billable_minutes"],
    "note": "estimate from local clocks; the provider invoice is authoritative",
}
(run / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary, indent=2))
PY
  python3 "$HERE/budget.py" ledger-append --ledger "$LEDGER" --run "$RUN_NAME" --event finished \
    --plan "$PLAN" --minutes "$(jget "$RUN_DIR/summary.json" estimated_billed_minutes_upper_bound)" \
    --termination-confirmed "$([[ $trc == 0 ]] && echo true || echo false)" "${LEDGER_FLAGS[@]}" \
    || log "LEDGER NOT UPDATED: add this run to $LEDGER by hand before the next rental"
  if [[ $trc == 0 ]]; then log "termination confirmed"
  elif [[ $trc == 3 ]]; then
    log "NO INSTANCE OBSERVED for $RUN_NAME${INSTANCE_ID:+ (id $INSTANCE_ID)}: termination is NOT confirmed."
    log "The launch request may still have created one. The watchdog stays armed; check the Lambda dashboard now."
    rc=1
  else
    log "TERMINATION NOT CONFIRMED: terminate $RUN_NAME in the Lambda dashboard now"; rc=1
  fi
  exit "$rc"
}
trap finish EXIT
# Catch the terminating signals explicitly and turn each into an ordinary exit, which runs
# finish(). Left to bash's default handling, a signal that lands while a foreground child is
# being reaped can kill the shell without its EXIT trap (seen under heavy load), skipping the
# final export and terminate-confirm.
trap 'exit 129' HUP
trap 'exit 130' INT
trap 'exit 143' TERM

log "4/8 launch $(jget "$RENTAL" instance_type) as $RUN_NAME"
LAUNCH_JSON="$("${API[@]}" launch --name "$RUN_NAME" --region "$(jget "$RENTAL" region)" \
  --instance-type "$(jget "$RENTAL" instance_type)" --ssh-key-name "$(jget "$RENTAL" ssh_key_name)")"
INSTANCE_ID="$(python3 -c 'import json,sys; print(json.loads(sys.argv[1])["instance_ids"][0])' "$LAUNCH_JSON")"
printf '%s\n' "$INSTANCE_ID" >>"$RUN_DIR/watchdog/instance_ids"   # the watchdog targets it too
log "instance $INSTANCE_ID"

log "5/8 wait for active and ship the frozen tree"
STARTUP_S="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["minutes"]["startup"] * 60)' "$PLAN")"
ACTIVE_JSON="$("${API[@]}" wait-active --id "$INSTANCE_ID" --expect-name "$RUN_NAME" \
  --timeout-seconds "$STARTUP_S" --poll-seconds "$WAIT_POLL")"
IP="$(python3 -c 'import json,sys; print(json.loads(sys.argv[1])["ip"])' "$ACTIVE_JSON")"
REVISION="$(jget "$MANIFEST" git.revision)"
DATA_DIR="$(jget "$MANIFEST" dataset.path)"
[[ "$DATA_DIR" = /* ]] || DATA_DIR="$REPO/$DATA_DIR"
if [[ $MODE == rehearsal ]]; then
  REMOTE_ROOT="$RUN_DIR/instance"
  mkdir -p "$REMOTE_ROOT/python" "$REMOTE_ROOT/jobs" "$REMOTE_ROOT/out"
  rsync -a --exclude __pycache__ --exclude .venv --exclude '*.egg-info' "$REPO/python/oal" "$REPO/python/pyproject.toml" "$REPO/python/uv.lock" "$REMOTE_ROOT/python/"
  rsync -a --exclude __pycache__ --exclude frozen --exclude runs "$REPO/jobs/lambda" "$REMOTE_ROOT/jobs/"
  cp "$REPO/Cargo.lock" "$REMOTE_ROOT/"
else
  SSH_USER="$(jget "$RENTAL" ssh_user)"
  KEY="$(python3 -c 'import os,sys; print(os.path.expanduser(sys.argv[1]))' "$(jget "$RENTAL" ssh_private_key_path)")"
  SSH_OPTS=(-i "$KEY" -o StrictHostKeyChecking=accept-new -o "UserKnownHostsFile=$RUN_DIR/known_hosts"
            -o ConnectTimeout=15 -o ServerAliveInterval=30 -o BatchMode=yes)
  REMOTE_ROOT="/home/$SSH_USER/oal"
  for _ in $(seq 1 30); do ssh "${SSH_OPTS[@]}" "$SSH_USER@$IP" true && break; sleep 10; done
  ssh "${SSH_OPTS[@]}" "$SSH_USER@$IP" "mkdir -p '$REMOTE_ROOT/out'"
  git archive --format=tar "$REVISION" python jobs Cargo.lock \
    | ssh "${SSH_OPTS[@]}" "$SSH_USER@$IP" "tar -x -C '$REMOTE_ROOT'"
fi
printf '%s\n' "$REVISION" >"$RUN_DIR/REVISION"
if [[ $MODE == rehearsal ]]; then
  cp "$RUN_DIR/REVISION" "$REMOTE_ROOT/REVISION"
  mkdir -p "$REMOTE_ROOT/frozen"
  rsync -a "$DATA_DIR/" "$REMOTE_ROOT/frozen/data/"
  cp "$MANIFEST" "$REMOTE_ROOT/frozen/manifest.json"
  cp "$RENTAL" "$REMOTE_ROOT/frozen/rental.json"
else
  rsync -a -e "ssh ${SSH_OPTS[*]}" "$RUN_DIR/REVISION" "$SSH_USER@$IP:$REMOTE_ROOT/REVISION"
  rsync -a -e "ssh ${SSH_OPTS[*]}" "$DATA_DIR/" "$SSH_USER@$IP:$REMOTE_ROOT/frozen/data/"
  rsync -a -e "ssh ${SSH_OPTS[*]}" "$MANIFEST" "$SSH_USER@$IP:$REMOTE_ROOT/frozen/manifest.json"
  rsync -a -e "ssh ${SSH_OPTS[*]}" "$RENTAL" "$SSH_USER@$IP:$REMOTE_ROOT/frozen/rental.json"
fi

RESUME_FROM="$(jget "$RENTAL" resume_from 2>/dev/null || echo null)"
if [[ -n "$RESUME_FROM" && "$RESUME_FROM" != null ]]; then
  [[ "$RESUME_FROM" = /* ]] || RESUME_FROM="$REPO/$RESUME_FROM"
  log "resume: shipping checkpoints from $RESUME_FROM"
  for d in "$RESUME_FROM"/seed-*/; do
    if [[ $MODE == rehearsal ]]; then rsync -a "$d" "$REMOTE_ROOT/out/$(basename "$d")/"; else
      rsync -a -e "ssh ${SSH_OPTS[*]}" "$d" "$SSH_USER@$IP:$REMOTE_ROOT/out/$(basename "$d")/"; fi
  done
fi

log "6/8 start run_job.sh; training deadline $(date -u -d "@${TRAIN_DEADLINE%.*}" +%FT%TZ)"
JOB_ENV=""
[[ $MODE == rehearsal ]] && JOB_ENV="OAL_REHEARSAL=1 OAL_PYTHON='${OAL_PYTHON:-$REPO/python/.venv/bin/python}' OAL_THREADS=2"
remote "$JOB_ENV setsid nohup bash jobs/lambda/run_job.sh --manifest frozen/manifest.json \
  --rental frozen/rental.json --config '$CONFIG_REL' --data frozen/data --out out \
  --train-deadline-unix $TRAIN_DEADLINE --seed-indices '$SEEDS' </dev/null >out/run_job.log 2>&1 &"
JOB_STARTED=1

log "7/8 export loop every ${EXPORT_EVERY}s (first pull early)"
EXPORT_STOP="$(add "$TRAIN_DEADLINE" "$(( $(jget "$PLAN" minutes.export) * 30 ))")"
sleep "$([[ $MODE == rehearsal ]] && echo 1 || echo 60)"
pull
while :; do
  if remote "test -f out/JOB_DONE"; then log "job reports done"; break; fi
  if python3 -c "import sys,time; sys.exit(0 if time.time() > float(sys.argv[1]) else 1)" "$EXPORT_STOP"; then
    log "training deadline passed without JOB_DONE; stopping the job for export"
    remote 'kill -TERM -- "-$(cat out/run_job.pid)" 2>/dev/null || true' || true
    break
  fi
  sleep "$EXPORT_EVERY"
  pull
done
# finish() runs from the EXIT trap: final export, terminate, confirm, summary.
