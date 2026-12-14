#!/usr/bin/env bash
# Experiment B: lost-receipt communication-gap endurance (protocol OAL-CPU-01, section 3).
#
#   experiments/program/run_b.sh dev  [--workers N] [--out DIR]   # 30 development parents
#   experiments/program/run_b.sh eval [--workers N] [--out DIR]   # 640 held-out parents, once
#
# One command runs the whole sweep (4 incident rules x 6 gaps x 2 workloads x 2 relay regimes
# x 2 deadline modes per parent) and then the analysis (Table B1, Figures B1-B3, ranges).
# Rerunning the same command resumes: rows already written are skipped.
#
# Worker placement is held at R* from experiments/program/frozen/rstar.json when that file
# exists, else at greedy_pull; the choice and its source are recorded in the run manifest.
# The held-out run refuses a dirty tree, so the scored commit is the one recorded.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root="$(cd "$here/../.." && pwd)"

split="${1:-}"
case "$split" in
  dev | eval) shift ;;
  *)
    echo "usage: $0 dev|eval [--workers N] [--out DIR]" >&2
    exit 2
    ;;
esac
workers=8
out="$here/b-out/$split"
while [ $# -gt 0 ]; do
  case "$1" in
    --workers) workers="$2"; shift 2 ;;
    --out) out="$2"; shift 2 ;;
    *) echo "unknown option $1" >&2; exit 2 ;;
  esac
done

python="${OAL_PYTHON:-}"
if [ -z "$python" ]; then
  if [ -x "$root/python/.venv/bin/python" ]; then
    python="$root/python/.venv/bin/python"
  else
    python="python3"
  fi
fi

# Placement: frozen R* if present. The file may hold a bare string or an object with one of
# the keys spec, policy, rule or name.
rstar="$here/frozen/rstar.json"
placement="greedy_pull"
source="default: no experiments/program/frozen/rstar.json"
if [ -f "$rstar" ]; then
  placement="$("$python" - "$rstar" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
if isinstance(d, dict):
    for k in ("spec", "policy", "rule", "name"):
        if isinstance(d.get(k), str):
            d = d[k]
            break
if not isinstance(d, str) or not d:
    sys.exit("rstar.json: expected a string or an object with spec, policy, rule or name")
print(d)
PY
)"
  source="frozen R* from experiments/program/frozen/rstar.json (sha256 $(sha256sum "$rstar" | cut -c1-16))"
fi

held_out=()
if [ "$split" = eval ]; then
  if [ -n "$(git -C "$root" status --porcelain)" ]; then
    echo "eval: the working tree has uncommitted changes; commit first so the scored run is reproducible" >&2
    exit 1
  fi
  held_out=(--confirm-held-out)
fi

mkdir -p "$out"
commit="$(git -C "$root" rev-parse HEAD 2>/dev/null || echo unknown)"
echo "Experiment B, $split parents, $workers workers, placement $placement ($source), commit $commit"

cd "$root"
cargo build --release -q -p oal-cli
target="${CARGO_TARGET_DIR:-$root/target}"
"$target/release/oal" gaps run \
  --seeds "$split" \
  --placement "$placement" \
  --placement-source "$source" \
  --workers "$workers" \
  --out "$out/rows.jsonl" \
  "${held_out[@]}"

cd "$root/python"
"$python" -m oal.program.b_gaps "$out/rows.jsonl" --out "$out/report"
echo "commit $commit" >"$out/COMMIT"
