#!/usr/bin/env bash
# No package downloads. Requires an installed rustc, plus nvcc for --cuda.
set -euo pipefail
cd "$(dirname "$0")"
if (( $# > 1 )) || [[ ${1:-} != '' && ${1:-} != --cuda ]]; then
    echo 'usage: ./run.sh [--cuda]' >&2
    exit 2
fi
out="$(mktemp -d)"
trap 'rm -rf -- "$out"' EXIT
opts=(--edition=2021 -O -Ctarget-cpu=native)
rustc "${opts[@]}" --test probe.rs -o "$out/test"
"$out/test" >&2
if [[ ${1:-} == --cuda ]]; then
    nvcc -O3 -arch="${CUDA_ARCH:-native}" --fmad=false -c visibility.cu -o "$out/visibility.o" >&2
    opts+=(--cfg cuda -C "link-arg=$out/visibility.o" -C link-arg=-lstdc++
        -C "link-arg=-L${CUDA_HOME:-$(dirname "$(dirname "$(command -v nvcc)")")}/lib64" -C link-arg=-lcudart)
fi
rustc "${opts[@]}" probe.rs -o "$out/probe"
"$out/probe"
