#!/usr/bin/env bash
# Experiment A of protocol OAL-CPU-01 (docs/preregistration.md, section 2), one command.
#
#   experiments/program/run_a.sh dev   [--workers N] [--parents N] [--refreeze]   # 30 dev parents
#   experiments/program/run_a.sh eval  [--workers N]      # 1,024 held-out parents, frozen commit
#   experiments/program/run_a.sh smoke [--workers N]      # eval pipeline on 8 integration seeds
#   experiments/program/run_a.sh explore-forecast [--workers N]  # exploratory, dev parents
#   add --dry-run to print the plan without running anything
#
# Every mode: checks the seed registry and the family manifests, writes the resolved parent
# manifest, runs the full 36-condition matrix through `oal sweep` (resumable: rerun the same
# command after an interruption), then the analysis. Output goes to
# $OAL_RUNS/program/a/<mode>/ (default runs/, git-ignored). `dev` also runs the nine-point
# resource-aware grid and writes the frozen choice to experiments/program/frozen/rstar.json; it
# refuses to overwrite a different frozen choice unless --refreeze is given, and never freezes
# from a partial (--parents) run. `eval` requires that frozen file and a clean work tree.
#
# Arguments and environment (OAL_PYTHON, OAL_BIN, CARGO_TARGET_DIR, OAL_RUNS) are common to
# every runner: see experiments/program/common.sh. OAL_ALLOW_DIRTY=1 runs eval on a dirty tree
# (the run is then recorded as not frozen).
#
# `explore-forecast` is the exploratory forecast sensitivity of protocol amendment 3 (deviation
# entry 12): the frozen six policies on the 30 development parents and the nine ample
# conditions of scenarios/families/explore-forecast/ (return forecast shifted by -20%, 0 or
# +20% of the cut length, or omitted). It writes to $OAL_RUNS/program/a-explore/, labels every
# row exploratory and runs no tuning, freezing or confirmatory analysis.
set -euo pipefail
# shellcheck source=experiments/program/common.sh
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

program_init a "smoke explore-forecast" "$@"
MODE=$PROGRAM_SPLIT
WORKERS=$PROGRAM_WORKERS
DRY=0
REFREEZE=0
for a in "${PROGRAM_REST[@]+"${PROGRAM_REST[@]}"}"; do
    case $a in
    --dry-run) DRY=1 ;;
    --refreeze) REFREEZE=1 ;;
    *) program_usage ;;
    esac
done

ROOT=$PROGRAM_ROOT
cd "$ROOT"
PY=$PROGRAM_PY
pyrun() { program_py "$@"; }

FROZEN=$PROGRAM_FROZEN
OUT=$PROGRAM_OUT
case $MODE in
dev) NS=split_dev; FAMS=$ROOT/scenarios/families/prereg-a ;;
eval) NS=split_eval; FAMS=$ROOT/scenarios/families/prereg-a/eval ;;
smoke) NS=integration; FAMS=$ROOT/scenarios/families/prereg-a/eval ;;
explore-forecast)
    NS=split_dev
    FAMS=$ROOT/scenarios/families/explore-forecast
    OUT=${OAL_RUNS:-$ROOT/runs}/program/a-explore
    ;;
esac

echo "== experiment A, mode $MODE, $WORKERS workers" >&2
pyrun -m oal.program.seeds --check >/dev/null
pyrun -m oal.program.a_families --check
SEEDS=$(program_seeds "$NS")
if [[ $MODE == smoke ]]; then SEEDS=$(echo "$SEEDS" | cut -d, -f1-8); fi
NSEEDS=$(echo "$SEEDS" | tr ',' '\n' | wc -l)
NCOND=36
if [[ $MODE == explore-forecast ]]; then NCOND=18; fi

if [[ $MODE == dev ]]; then
    POLICIES=$(pyrun -m oal.program.a_rules specs --mode dev)
else
    if [[ ! -f $FROZEN ]]; then
        echo "run_a.sh: $FROZEN is missing; run the dev mode first" >&2
        exit 2
    fi
    POLICIES=$(pyrun -m oal.program.a_rules specs --mode eval --rstar "$FROZEN")
fi
NPOL=$(echo "$POLICIES" | sed 's/\[[^]]*\]//g' | tr ',' '\n' | wc -l)


echo "   parents: $NSEEDS from namespace $NS; policies: $NPOL; families: $FAMS" >&2
echo "   units: $((NSEEDS * NCOND)); scored rows: $((NSEEDS * NCOND * NPOL)); output: $OUT" >&2
if [[ $DRY == 1 ]]; then
    echo "   (dry run: nothing executed)" >&2
    echo "   policies: $POLICIES" >&2
    exit 0
fi
program_require_clean
DIRTY=$PROGRAM_DIRTY

program_build
mkdir -p "$OUT/sweeps"
START=$(date -u +%Y-%m-%dT%H:%M:%SZ)

"$OAL_BIN" parents --families "$FAMS" --seeds "$SEEDS" --out "$OUT/parents.jsonl" >&2
STAMP=$(date -u +%Y%m%dT%H%M%SZ)
# The sweep refuses to resume onto rows another build or family version wrote, and its run
# manifest keeps one entry per invocation; a snapshot of it is kept per invocation.
"$OAL_BIN" sweep --families "$FAMS" --policies "$POLICIES" --seeds "$SEEDS" \
    --workers "$WORKERS" --out "$OUT/rows.jsonl" --manifest-out "$OUT/rows.jsonl.run.json"
cp "$OUT/rows.jsonl.run.json" "$OUT/sweeps/run-$STAMP.json"

if [[ $MODE == explore-forecast ]]; then
    pyrun -m oal.program.a_rules explore --rows "$OUT/rows.jsonl" \
        --parents "$OUT/parents.jsonl" --rstar "$FROZEN" --out "$OUT/analysis"
    echo "== done (exploratory): $OUT/analysis/explore_summary.json" >&2
    exit 0
fi

if [[ $MODE == dev ]]; then
    pyrun -m oal.program.a_rules tune --rows "$OUT/rows.jsonl" --out "$OUT/rstar.json"
    if [[ -n $PROGRAM_PARENTS ]]; then
        echo "   partial development run ($PROGRAM_PARENTS parents): $FROZEN left unchanged" >&2
    elif [[ -f $FROZEN && $REFREEZE != 1 ]]; then
        if ! "$PY" - "$OUT/rstar.json" "$FROZEN" <<'EOF'; then
import json, sys
a, b = (json.load(open(p)) for p in sys.argv[1:3])
keys = ("resource_aware", "rstar", "grid", "contenders")
sys.exit(0 if all(a[k] == b[k] for k in keys) else 1)
EOF
            echo "run_a.sh: the new choice differs from $FROZEN; pass --refreeze to replace it" >&2
            exit 3
        fi
    else
        mkdir -p "$(dirname "$FROZEN")"
        cp "$OUT/rstar.json" "$FROZEN"
        echo "   froze $FROZEN" >&2
    fi
fi

EXPECT=()
case $MODE in dev) EXPECT=(--expect dev) ;; eval) EXPECT=(--expect eval) ;; esac
pyrun -m oal.program.a_rules analyse --rows "$OUT/rows.jsonl" --rstar "$FROZEN" \
    --parents "$OUT/parents.jsonl" --run-manifest "$OUT/rows.jsonl.run.json" \
    "${EXPECT[@]}" --out "$OUT/analysis"

# Freeze record (protocol section 1.3).
STOP=$(date -u +%Y-%m-%dT%H:%M:%SZ)
"$PY" - "$OUT" "$MODE" "$WORKERS" "$START" "$STOP" "$OAL_BIN" "$FAMS" "$DIRTY" <<'EOF'
import hashlib, json, os, platform, subprocess, sys
out, mode, workers, start, stop, binary, fams, dirty = sys.argv[1:9]
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 16), b""):
            h.update(c)
    return h.hexdigest()
root = os.getcwd()
rev = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
files = [os.path.join(fams, f) for f in sorted(os.listdir(fams)) if f.endswith(".toml")]
rec = {
    "schema": "oal.program.a.freeze/1",
    "mode": mode,
    "git_revision": rev,
    "work_tree_clean": dirty == "0",
    "cargo_lock_sha256": sha(os.path.join(root, "Cargo.lock")),
    "uv_lock_sha256": sha(os.path.join(root, "python", "uv.lock")),
    "oal_binary_sha256": sha(binary),
    "build_profile": "release",
    "family_manifests": {os.path.relpath(f, root): sha(f) for f in files},
    "policy_manifest_sha256": sha(os.path.join(root, "experiments/program/a_policies.toml")),
    "seed_registry_sha256": sha(os.path.join(root, "experiments/program/seeds.toml")),
    "rstar_sha256": sha(os.path.join(root, "experiments/program/frozen/rstar.json")),
    "parents_sha256": sha(os.path.join(out, "parents.jsonl")),
    "rows_sha256": sha(os.path.join(out, "rows.jsonl")),
    "machine": {"platform": platform.platform(), "cpus": os.cpu_count(), "python": platform.python_version()},
    "workers": int(workers),
    "start_utc": start,
    "stop_utc": stop,
}
open(os.path.join(out, "freeze.json"), "w").write(json.dumps(rec, indent=2) + "\n")
EOF

# One success and one failure trace for R* and its controls, first parent in seed order.
"$PY" - "$OUT" "$OAL_BIN" "$FAMS" "$FROZEN" <<'EOF'
import json, os, subprocess, sys
out, binary, fams, frozen = sys.argv[1:5]
s = json.load(open(os.path.join(out, "analysis", "summary.json")))
rstar = json.load(open(frozen))["rstar"]
for cat, t in (s.get("traces") or {}).items():
    if not t:
        continue
    d = os.path.join(out, "traces", cat)
    os.makedirs(d, exist_ok=True)
    m = os.path.join(d, "manifest.toml")
    with open(m, "w") as fh:
        subprocess.run([binary, "episode", "--families", fams, "--family", t["family"],
                        "--regime", t["regime"], "--seed", str(t["seed"])], stdout=fh, check=True)
    for pol in dict.fromkeys([rstar, "local_only", "static_split"]):
        tdir = os.path.join(d, pol.split("[")[0])
        if os.path.exists(tdir):
            continue
        r = subprocess.run([binary, "run", m, "--policy", pol, "--seed", str(t["seed"]),
                            "--trace", tdir], capture_output=True, text=True)
        open(tdir + ".summary.json", "w").write(r.stdout)
EOF
echo "== done: $OUT/analysis/a_report.html" >&2
