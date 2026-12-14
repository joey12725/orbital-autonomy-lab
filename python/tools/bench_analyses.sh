#!/usr/bin/env bash
# Times the three program analyses end to end at the size of the held-out runs, on synthetic
# timing fixtures (python/tools/analysis_fixtures.py; never results).
#
#   python/tools/bench_analyses.sh OUT_DIR [RUNS]
#
# Environment:
#   OAL_BIN         the `oal` binary (default: $CARGO_TARGET_DIR/release/oal, else target/release/oal)
#   OAL_PYTHON      interpreter with numpy (default: python/.venv/bin/python of this checkout)
#   OAL_E_TEMPLATE  an `oal-mission run` development directory; without it Experiment E is skipped
#
# Writes OUT_DIR/templates (two small real development runs), OUT_DIR/fixtures, the analysis
# outputs under OUT_DIR/runs and one JSON line per analysis to OUT_DIR/rusage.jsonl: CPU
# seconds, peak resident memory and the load average of every run, then the minimum. Keep
# OUT_DIR under the build cache: the A fixture alone is about 600 MB.
set -euo pipefail
OUT=${1:?usage: bench_analyses.sh OUT_DIR [RUNS]}
RUNS=${2:-5}
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
PY=${OAL_PYTHON:-$ROOT/python/.venv/bin/python}
BIN=${OAL_BIN:-${CARGO_TARGET_DIR:-$ROOT/target}/release/oal}
mkdir -p "$OUT"
OUT=$(cd "$OUT" && pwd)
cd "$ROOT/python"
T=$OUT/templates
F=$OUT/fixtures
mkdir -p "$T" "$F" "$OUT/runs"
RSTAR=$ROOT/experiments/program/frozen/rstar.json

if [[ ! -s $T/a.jsonl ]]; then
    POL=$("$PY" -m oal.program.a_rules specs --mode eval --rstar "$RSTAR")
    "$BIN" sweep --families "$ROOT/scenarios/families/prereg-a" --policies "$POL" \
        --seeds 10000,10001 --workers 2 --out "$T/a.jsonl" --manifest-out "$T/a.run.json" >&2
fi
if [[ ! -s $T/b.jsonl ]]; then
    "$BIN" gaps run --seeds 200000,200001 --workers 2 --out "$T/b.jsonl" >&2
fi
[[ -s $F/a/a_rows.jsonl ]] || "$PY" tools/analysis_fixtures.py a --template "$T/a.jsonl" --out "$F/a"
[[ -s $F/b/b_rows.jsonl ]] || "$PY" tools/analysis_fixtures.py b --template "$T/b.jsonl" --out "$F/b"

time_it() {
    local label=$1
    shift
    "$PY" tools/rusage.py --runs "$RUNS" --label "$label" --json "$OUT/rusage.jsonl" -- "$@" \
        >"$OUT/runs/$label.log" 2>&1 || { cat "$OUT/runs/$label.log" >&2; exit 1; }
    grep "min of" "$OUT/runs/$label.log"
}

time_it A-1024 "$PY" -m oal.program.a_rules analyse --rows "$F/a/a_rows.jsonl" --rstar "$RSTAR" \
    --out "$OUT/runs/a"
time_it B-640 "$PY" -m oal.program.b_gaps "$F/b/b_rows.jsonl" --out "$OUT/runs/b"
if [[ -n ${OAL_E_TEMPLATE:-} ]]; then
    [[ -s $F/e/rows.jsonl ]] || "$PY" tools/analysis_fixtures.py e --template "$OAL_E_TEMPLATE" \
        --out "$F/e"
    rm -rf "$OUT/runs/e"
    cp -r "$F/e" "$OUT/runs/e"
    time_it E-64 "$PY" -m oal.program.e_mission "$OUT/runs/e"
else
    echo "E-64: skipped (set OAL_E_TEMPLATE to an oal-mission development directory)"
fi
for d in "$OUT/runs/a" "$OUT/runs/b"; do
    cp "$F/a/SYNTHETIC_TIMING_FIXTURE" "$d/"
done
echo "load average now: $(cut -d' ' -f1-3 /proc/loadavg)"
