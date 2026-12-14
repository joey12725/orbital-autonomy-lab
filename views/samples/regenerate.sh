#!/usr/bin/env bash
# Regenerates the committed sample trace: scenarios/split24.toml, GreedyPull on every node,
# seed 0. Writes the full oal.trace/1 directory, bundles it into trace.js for views/index.html,
# then keeps only header.json and trace.js. `oal trace verify` reads the bundle directly.
set -euo pipefail
cd "$(dirname "$0")/../.."
out=views/samples/split24-pull
oal() { cargo run --quiet -p oal-cli --bin oal -- "$@"; }
rm -rf "$out"
oal run scenarios/split24.toml --policy greedy_pull --seed 0 --trace "$out" > /dev/null
oal trace bundle "$out" --name split24-pull
find "$out" -type f ! -name header.json ! -name trace.js -delete
oal trace verify "$out"
