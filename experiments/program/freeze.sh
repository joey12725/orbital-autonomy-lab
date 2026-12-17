#!/usr/bin/env bash
# The program freeze record (protocol OAL-CPU-01, section 1.3; decision record, amendment 1).
#
#   experiments/program/freeze.sh dev|eval [--workers N]
#
# Writes $OAL_RUNS/program/freeze.json (eval) or freeze-dev.json (dev) before any scored run:
# git revision, Cargo.lock and uv.lock hashes, native module and binary hashes, the schema
# digest, the seed registry hash, the frozen policy files, the protocol hash, the analysis code
# hash and the machine. eval refuses a dirty work tree (OAL_ALLOW_DIRTY=1 overrides; the record
# then says frozen: false) and refuses to overwrite a freeze made from a different build: a
# held-out run is only ever resumed against the fingerprint it started with.
#
# Environment: see experiments/program/common.sh. The freeze always binds the registration
# and its three decision records by SHA-256; OAL_DECISION_RECORD names one more file to bind.
set -euo pipefail
# shellcheck source=experiments/program/common.sh
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

program_init freeze "" "$@"
[[ ${#PROGRAM_REST[@]} -eq 0 ]] || program_usage
RUNS=$(realpath -m "${OAL_RUNS:-$PROGRAM_ROOT/runs}")/program
program_build
extra=()
if [[ -n ${OAL_DECISION_RECORD:-} ]]; then extra=(--decision-record "$(realpath "$OAL_DECISION_RECORD")"); fi
program_py -m oal.program.freeze --mode "$PROGRAM_SPLIT" --runs "$RUNS" --oal-bin "$OAL_BIN" \
    --workers "$PROGRAM_WORKERS" "${extra[@]+"${extra[@]}"}"
