#!/usr/bin/env bash
# Recompute the results of the paper from the logs (CPU only, about 15 s).
# usage: bash check_records.sh        (PYTHON=... selects another interpreter)
set -uo pipefail
cd "$(dirname "$0")" || exit 1
PY="${PYTHON:-python3}"
export PYTHONDONTWRITEBYTECODE=1
"$PY" -c "import numpy" || { echo "NumPy is missing: $PY -m pip install numpy"; exit 1; }
for d in sw/logs/h100 sw/logs/rtx5090 tvla/jetson/logs hw/sim/logs; do
  [ -d "$d" ] || { echo "$d is missing: download the logs (README.md) and run python3 scripts/unpack_logs.py carnevale-logs.tar.xz"; exit 1; }
done
bad=0
T="$(mktemp -d)"
trap 'rm -rf "$T"' EXIT

check() {  # name, expected text, command...
  local name="$1" want="$2"
  shift 2
  if "$@" > "$T/out" 2>&1 && grep -qF -- "$want" "$T/out"; then
    echo "[PASS] $name: $want"
  else
    echo "[FAIL] $name"
    tail -n 10 "$T/out"
    bad=1
  fi
}

from_logs() {
  cp -r "sw/logs/$1" "$T/" &&
    "$PY" sw/run_ae.py --suite all --from-logs --arch "$2" --out-dir "$T/$1" &&
    "$PY" sw/expected/compare_expected.py "$T/$1" "sw/expected/expected_$1.csv" 0.01
}

table2() {
  "$PY" scripts/table2.py > "$T/table2.txt" && diff "$T/table2.txt" sw/expected/table2.txt && echo "equal to the paper"
}

check "E1 Carnevale-SW on H100 (Fig. 2, 8, additional prompt lengths)" "156 values compared, 0 differ" \
  from_logs h100 sm_90
check "E1 Carnevale-SW on RTX 5090 (Fig. 9, 10)" "96 values compared, 0 differ" \
  from_logs rtx5090 sm_120
check "E1 prior gadgets on H100 (Table 2)" "equal to the paper" \
  table2
check "E2 leakage (Table 3)" "cells that differ from the table: 0" \
  "$PY" tvla/jetson/scripts/recompute_table.py
check "E3 Carnevale-HW (Fig. 2, 8; Sec. 7.4.2)" "32 of 32 printed values equal" \
  "$PY" hw/sim/tables/recompute_hw.py
check "E3 cycle counts from simulator logs" "1512 of 1512 rows" \
  "$PY" hw/sim/tables/check_logs.py
check "E3 Tensor Core timing ratios" "164 of 164 kernel rows" \
  "$PY" hw/sim/tables/tensor_core.py
check "E3 simulator accuracy (Fig. 7)" "n=304  within10= 96.7%  within20= 99.7%  mean|e|= 3.82%  median|e|= 3.10%" \
  "$PY" hw/sim/tables/accuracy.py
check "E3 trace converter self-tests" "ALL PASS" \
  "$PY" hw/sim/xform/run_selftests.py
check "E4 hardware cost (Table 1; Sec. 7.3.2)" "OK" \
  "$PY" hw/rtl/results/recompute_tables.py

[ "$bad" = 0 ] && echo "all records agree with the paper"
exit "$bad"
