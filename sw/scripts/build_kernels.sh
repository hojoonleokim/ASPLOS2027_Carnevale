#!/usr/bin/env bash
# Compile the CUDA modules in sw/cutlass.
# usage: bash sw/scripts/build_kernels.sh [--arch A] [--jobs N] [module ...]
#   --arch   90: H100, 120: RTX 5090, 87: Jetson Orin NX, 110: Jetson Thor (default: the GPU of this machine)
#   --jobs   modules that are compiled at the same time
set -euo pipefail
usage() { sed -n '3,5s/^# //p' "${BASH_SOURCE[0]}"; exit "$1"; }
ARCH=; JOBS=; NAMES=()
while [ $# -gt 0 ]; do
  case "$1" in
    --arch) ARCH="$2"; shift 2 ;;
    --jobs) JOBS="$2"; shift 2 ;;
    -h | --help) usage 0 ;;
    -*) usage 2 ;;
    *) NAMES+=("$1"); shift ;;
  esac
done

cd "$(dirname "${BASH_SOURCE[0]}")/../cutlass"
export PY="${PYTHON:-python3}" CUTLASS_PATH="${CUTLASS_PATH:-$PWD/../third_party/cutlass}"
if [ ! -f "$CUTLASS_PATH/include/cutlass/cutlass.h" ]; then
  echo "no CUTLASS headers in $CUTLASS_PATH: run python sw/scripts/prepare_assets.py --all" >&2; exit 1
fi
if [ -z "$ARCH" ]; then
  ARCH="$("$PY" -c 'import torch; print("%d%d" % torch.cuda.get_device_capability())' 2> /dev/null)" ||
    { echo "no GPU is visible here (login node?): pass --arch 90 for the H100 or --arch 120 for the RTX 5090" >&2; exit 1; }
fi
[ ${#NAMES[@]} -gt 0 ] || NAMES=($("$PY" -c "from kernels import names; print(*names('$ARCH'))"))
export ARCH MAX_JOBS="${MAX_JOBS:-3}"   # sources of one module at the same time
JOBS="${JOBS:-8}"

compile() {
  if "$PY" setup.py "$1" "$ARCH" > "build/logs/$1.log" 2>&1; then
    echo "[build_kernels] OK: $1"
  else
    echo "[build_kernels] FAILED: $1, see $PWD/build/logs/$1.log"; grep -m5 -iE "error|killed" "build/logs/$1.log" | cut -c1-300; return 1
  fi
}
export -f compile
mkdir -p build/logs tuned_sw/build
echo "[build_kernels] sm_$ARCH: ${#NAMES[@]} modules, $JOBS at a time"
compile maskedml_knobs
printf '%s\n' "${NAMES[@]}" | xargs -P "$JOBS" -I{} bash -c 'compile {}'
echo "[build_kernels] Done."
