#!/usr/bin/env bash
# Experiment E (protocol OAL-CPU-01, section 6): battery storage, thermal limits and useful
# mission service on the 96-node parent under scripted periodic illumination.
#
#   experiments/program/run_e.sh dev  [--workers N] [--parents N] [--arms SEL] [--max-rss-gb G]
#   experiments/program/run_e.sh eval [--workers N] [--arms TIER] [--max-rss-gb G]
#
# SEL: all (twelve arms per parent, the default), e1 (the six periodic arms) or a list of arm
# labels. An eval run takes one tier of the drop order, fixed before results: all, e1, or
# E1-nominal-1.00,E1-nominal-1.25 (the minimum tier, 128 arms). Never a shortened warm-up.
#
# Parents come from the seed registry (namespaces mission_dev and mission_eval of
# experiments/program/seeds.toml). eval runs only from a clean, committed tree and with the
# committed configuration: `oal-mission run --scored` refuses otherwise.
#
# Placement is the frozen strongest rule R*: the full specification under the `rstar` key of
# experiments/program/frozen/rstar.json (written by run_a.sh dev). There is no default; the
# runner refuses to start without it, and every row records the rule and its record's digest.
#
# Memory: an arm keeps only the record kinds its scorers read (about 0.11 GiB at peak for a
# 24-cycle E1 nominal arm, 2.4 GiB with every record). `oal-mission` runs the heaviest arm alone
# first, measures its peak, and then runs at most budget / peak arms at once, never more than
# --workers. The budget is --max-rss-gb, never more than the memory available at start less
# 5 GiB reserved for the host; give --max-rss-gb when other studies share the machine.
#
# Resumable: finished arms are kept in the output directory and skipped on a rerun, after the
# runner has checked each against the run's fingerprint (revision and dirty flag, binary,
# configuration, rule, schema, scenario digest); a mismatched row is refused. Output goes to
# $OAL_RUNS/program/e/<split>/ (default runs/, git-ignored), then the analysis writes
# analysis.json and report.html there. The eval analysis reads the development run of the same
# build ($OAL_RUNS/program/e/dev/) for periodic eligibility. Development output never carries a
# confirmatory verdict.
#
# Eligibility mask (ruling F): a complete development run (all twelve arms on the eight
# mission_dev parents) locks its per-contrast mask in e/dev/eligibility.json. eval refuses to
# run any arm without a current lock of this commit's clean build, and refuses --arms other than
# the tier recorded in e/eval/tier-lock.json (written once by run_all.sh, ruling E); without
# that lock it runs only the registered tier (all), never a reduced one.
#
# Arguments and environment (OAL_PYTHON, OAL_BIN, CARGO_TARGET_DIR, OAL_RUNS) are common to
# every runner: see experiments/program/common.sh.
set -euo pipefail
# shellcheck source=experiments/program/common.sh
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

program_init e "" "$@"
arms=all
memory=()
set -- "${PROGRAM_REST[@]+"${PROGRAM_REST[@]}"}"
while [[ $# -gt 0 ]]; do
    case $1 in
    --arms) arms=${2:?--arms needs a value}; shift 2 ;;
    --max-rss-gb) memory=(--max-rss-gb "${2:?--max-rss-gb needs a value}"); shift 2 ;;
    *) program_usage ;;
    esac
done
program_require_clean
program_rstar >/dev/null

case $PROGRAM_SPLIT in
dev) seeds=$(program_seeds mission_dev); extra=(); analysis=() ;;
eval)
    seeds=$(program_seeds mission_eval); extra=(--scored)
    analysis=(--dev "$(dirname "$PROGRAM_OUT")/dev")
    ;;
esac

echo "== experiment E, $PROGRAM_SPLIT parents $seeds, arms $arms, up to $PROGRAM_WORKERS workers, output $PROGRAM_OUT" >&2
given_bin=${OAL_BIN:-}
program_build
if [[ $PROGRAM_SPLIT == eval ]]; then
    # Ruling E: the tier locked before the first arm is the only tier this run may take.
    program_py -m oal.program.plan check-e-arms --lock "$PROGRAM_OUT/tier-lock.json" \
        --arms "$arms" || exit 2
    # Ruling F: the development eligibility mask is locked before any evaluation parent runs.
    program_py -m oal.program.e_mission "$(dirname "$PROGRAM_OUT")/dev" --check-mask \
        --binary "$PROGRAM_MISSION_BIN" --revision "$(git -C "$PROGRAM_ROOT" rev-parse HEAD)" ||
        exit 2
fi
program_freeze
# oal-mission reads experiments/program/frozen/rstar.json of this checkout (OAL_REPO, set by
# common.sh; no path is compiled into the binary), and the scored run accepts only that path.
"$PROGRAM_MISSION_BIN" run --seeds "$seeds" --arms "$arms" --workers "$PROGRAM_WORKERS" \
    --out "$PROGRAM_OUT" "${memory[@]+"${memory[@]}"}" "${extra[@]+"${extra[@]}"}"

program_py -m oal.program.e_mission "$PROGRAM_OUT" "${analysis[@]+"${analysis[@]}"}"
if [[ $PROGRAM_SPLIT == dev ]]; then
    # Only the complete eight-parent, twelve-arm run of this tree's own oal-mission can be
    # locked (a prebuilt OAL_BIN of another build never locks it); any other says why not.
    tree_mission=$PROGRAM_MISSION_BIN
    [[ -z $given_bin ]] || tree_mission=$(program_tree_build)/oal-mission
    program_py -m oal.program.e_mission "$PROGRAM_OUT" --lock-mask --binary "$tree_mission" ||
        echo "== the eligibility mask was not locked (see above)" >&2
fi
echo "== done: $PROGRAM_OUT/report.html" >&2
