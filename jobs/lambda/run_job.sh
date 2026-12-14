#!/usr/bin/env bash
# On the rented instance: verify the frozen inputs, set up the GPU environment,
# train each requested seed until the training deadline, evaluate on dev, and
# mark the job done. Started by launch.sh; outputs go to OUT, which launch.sh
# pulls off the instance periodically. Never terminates the instance itself:
# termination belongs to launch.sh and the independent watchdog.
#
#   run_job.sh --manifest M --rental R --config C --data D --out OUT \
#              --train-deadline-unix T --seed-indices "0 1 2"
#
# Environment for the rehearsal only: OAL_REHEARSAL=1 OAL_PYTHON=<venv python>
# OAL_THREADS=<n> (skips GPU setup and the CUDA check, accepts a rehearsal manifest).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --manifest) MANIFEST="$2"; shift 2 ;;
    --rental) RENTAL="$2"; shift 2 ;;
    --config) CONFIG="$2"; shift 2 ;;
    --data) DATA="$2"; shift 2 ;;
    --out) OUT="$2"; shift 2 ;;
    --train-deadline-unix) DEADLINE="$2"; shift 2 ;;
    --seed-indices) SEEDS="$2"; shift 2 ;;
    *) echo "unknown argument $1" >&2; exit 2 ;;
  esac
done
: "${MANIFEST:?}" "${RENTAL:?}" "${CONFIG:?}" "${DATA:?}" "${OUT:?}" "${DEADLINE:?}" "${SEEDS:?}"
mkdir -p "$OUT/env"
echo $$ >"$OUT/run_job.pid"
log() { printf '%s [run_job] %s\n' "$(date -u +%H:%M:%SZ)" "$*"; }
status() {  # status KEY VALUE: append one event to OUT/status.jsonl
  python3 -c 'import json,sys,time; print(json.dumps({"t": round(time.time(),3), "event": sys.argv[1], "detail": sys.argv[2]}))' "$1" "$2" >>"$OUT/status.jsonl"
}
done_marker() {
  python3 -c 'import json,sys,time; json.dump({"status": sys.argv[1], "t": round(time.time(),3)}, open(sys.argv[2],"w"))' "$1" "$OUT/JOB_DONE"
}
trap 'rc=$?; [[ -f "$OUT/JOB_DONE" ]] || { status failed "exit $rc"; done_marker failed; }' EXIT

REHEARSAL="${OAL_REHEARSAL:-0}"
FZ=(--manifest "$MANIFEST" --root "$ROOT" --on-instance --config "$CONFIG" --data "$DATA")
[[ $REHEARSAL == 1 ]] && FZ+=(--rehearsal)
log "verify frozen manifest on the instance"
python3 jobs/lambda/freeze.py verify "${FZ[@]}"
status verified "$(cat REVISION)"
CONFIG_SHA="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["config"]["canonical_sha256"])' "$MANIFEST")"

if [[ $REHEARSAL == 1 ]]; then
  PY="${OAL_PYTHON:?}"
  THREADS=(--threads "${OAL_THREADS:-2}")
  LAUNCH_FLAG=()
else
  log "set up GPU environment"
  bash jobs/lambda/setup_instance.sh "$RENTAL" "$CONFIG" "$OUT/env"
  PY="$ROOT/.venv-gpu/bin/python"
  THREADS=()
  LAUNCH_FLAG=(--for-launch)
  "$PY" -c 'import torch, sys; sys.exit(0 if torch.cuda.is_available() else "CUDA not available")'
fi
export PYTHONPATH="$ROOT/python" HF_HOME="$ROOT/hf-cache" TOKENIZERS_PARALLELISM=false
export CUBLAS_WORKSPACE_CONFIG=":4096:8" PYTHONHASHSEED=0
status environment_ready "$("$PY" -c 'import torch; print(torch.__version__)')"

time_left() { python3 -c 'import sys,time; sys.exit(0 if time.time() + float(sys.argv[2]) < float(sys.argv[1]) else 1)' "$DEADLINE" "$1"; }

OVERALL=complete
FIRST=1
for i in $SEEDS; do
  if ! time_left 120; then status skipped "seed index $i: deadline"; OVERALL=deadline; break; fi
  log "train seed index $i"
  rc=0
  "$PY" -m oal.qwen.train_lora --config "$CONFIG" --data "$DATA" --out "$OUT/seed-$i" \
    --seed-index "$i" --resume auto --deadline-unix "$DEADLINE" \
    --expect-config-sha256 "$CONFIG_SHA" "${THREADS[@]}" "${LAUNCH_FLAG[@]}" \
    >"$OUT/seed-$i.train.log" 2>&1 || rc=$?
  status trained "seed index $i exit $rc"
  if [[ $rc == 3 ]]; then OVERALL=deadline; break; fi
  if [[ $rc != 0 ]]; then OVERALL=failed; break; fi
  FINAL="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["final_checkpoint"])' "$OUT/seed-$i/DONE.json")"
  if time_left 120; then
    "$PY" -m oal.qwen.evaluate --config "$CONFIG" --data "$DATA" --split dev \
      --adapter "$OUT/seed-$i/$FINAL/adapter" --deadline-unix "$DEADLINE" "${THREADS[@]}" \
      "${LAUNCH_FLAG[@]}" --out "$OUT/seed-$i/eval-dev.json" \
      --predictions "$OUT/seed-$i/eval-dev.jsonl" >"$OUT/seed-$i.eval.log" 2>&1 \
      && status evaluated "seed index $i" || status eval_failed "seed index $i"
  fi
  if [[ $FIRST == 1 ]] && time_left 120; then
    "$PY" -m oal.qwen.evaluate --config "$CONFIG" --data "$DATA" --split dev \
      --deadline-unix "$DEADLINE" "${THREADS[@]}" "${LAUNCH_FLAG[@]}" \
      --out "$OUT/eval-dev-untuned.json" --predictions "$OUT/eval-dev-untuned.jsonl" \
      >"$OUT/untuned.eval.log" 2>&1 && status evaluated untuned || status eval_failed untuned
  fi
  FIRST=0
done
status finished "$OVERALL"
done_marker "$OVERALL"
log "done: $OVERALL"
