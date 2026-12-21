#!/usr/bin/env bash
set -euo pipefail
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
output=${1:?Usage: build_metax_gptq.sh /absolute/output/libmetax_gptq.so}
maca=${MACA_PATH:-/opt/maca}
mkdir -p -- "$(dirname -- "$output")"
"$maca/mxgpu_llvm/bin/mxcc" -O3 -shared -fPIC -I"$maca/include" \
    "$repo/csrc/layers/quantization/metax_gptq.maca" \
    -L"$maca/lib" -lmcruntime -o "$output"
