#!/usr/bin/env bash
# Usage: bash tools/check-prefill.sh MODEL MTP [tokens] [build-dir]
set -euo pipefail
cd "$(dirname "$0")/.."
model=${1:?expected model GGUF}
mtp=${2:?expected MTP GGUF}
count=${3:-8192}
dir=${4:-parity-build}
lib=${NEMOCHONK_GGML_LIB_DIR:-"$PWD/hip/bin"}
src=${NEMOCHONK_LLAMA_DIR:-"$PWD/llama.cpp"}
export LD_LIBRARY_PATH="$lib:${LD_LIBRARY_PATH:-}"
mkdir -p "$dir"
"${HIPCXX:-hipcc}" -std=c++20 --offload-arch=gfx1151 -O3 -DNANO_HIP_MASK -DNANO_PARITY_PROBE \
    -I"$src/ggml/include" -I"$src/include" tools/prefill-parity.cpp nano.cpp mask.hip \
    -L"$lib" -lllama -lggml -lggml-base -lamdhip64 -o "$dir/probe"
out=$(mktemp -d "$dir/results.XXXXXXXX")
echo "Results: $out"
for run in base repeat mask reuse both both_repeat; do
    export NANO_GPU_MASK=0 NANO_REUSE_PREFILL=0
    case "$run" in
        mask) export NANO_GPU_MASK=1 ;;
        reuse) export NANO_REUSE_PREFILL=1 ;;
        both*) export NANO_GPU_MASK=1 NANO_REUSE_PREFILL=1 ;;
    esac
    echo "$run"
    "$dir/probe" "$model" "$mtp" "$count" "$out/$run.bin"
    sha256sum "$out/$run.bin"
    if [[ $run != base ]]; then
        cmp "$out/base.bin" "$out/$run.bin"
        rm -- "$out/$run.bin"
    fi
done
echo "PASS: recorded logits are byte-identical"
