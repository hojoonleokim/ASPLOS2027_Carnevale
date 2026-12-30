#!/usr/bin/env bash
# Compile the timing programs of the Tensor Core kernels.
# usage: [EXACT=1] bash hw/sim/timing_kernels/build.sh OUT [program ...]
#   EXACT=1   programs OUT/*_check, which compare all outputs with the software kernels (linear: 16 rows with 64-bit products)
set -uo pipefail
[ $# -gt 0 ] || { sed -n '3,4s/^# //p' "${BASH_SOURCE[0]}"; exit 2; }
mkdir -p "$1"
OUT=$(realpath "$1")
shift
cd "$(dirname "${BASH_SOURCE[0]}")"
SW=$(realpath ../../../sw)
CUTLASS=${CUTLASS_PATH:-$SW/third_party/cutlass}
export OUT SW CUTLASS EXACT=${EXACT:-0}
NAMES=("$@")
[ $# -gt 0 ] || NAMES=($(basename -s .cu -- *.cu))

compile() {
  local out=$OUT/$1 sources=("$1.cu" "$SW/cutlass/maskedml_knobs.cpp")
  [ "$EXACT" = 0 ] || out+=_check
  [ "$1" != linear ] || sources+=("$SW"/cutlass/gemm_s8limb_wgmma{,_tma}.cu)
  local flags=(-O3 -std=c++20 --expt-relaxed-constexpr --expt-extended-lambda)
  flags+=(-gencode=arch=compute_90a,code=sm_90a "-DEXACT=$EXACT")
  flags+=(-I. -I"$SW/cutlass" -I"$CUTLASS"/{include,tools/util/include})
  if nvcc "${flags[@]}" "${sources[@]}" -o "$out" > "$out.log" 2>&1; then
    echo "OK: $out"
  else
    echo "FAILED: $out, see $out.log"
    return 1
  fi
}
export -f compile
printf '%s\n' "${NAMES[@]}" | xargs -P "${JOBS:-6}" -I{} bash -c 'compile {}'
