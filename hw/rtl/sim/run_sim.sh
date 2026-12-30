#!/usr/bin/env bash
# usage: bash run_sim.sh [suite ...]      simulates the RTL units with Verilator (default: all 15 suites)
# JOBS=N sets the number of compile jobs (default: 4), BUILD the build folder (default: build)
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; R="$HERE/../rtl"; T="$HERE/../tb"; B="${BUILD:-$HERE/build}"
SB="$R/aes_sbox_lut.sv $R/aes_sbox_tower.sv $R/aes_sbox_bp.sv $R/aes_sbox.sv"; PK=$R/pkg_carnevale.sv; K=$R/pini
AESP="$SB $R/aes_round.sv $R/aes_keyexp_step.sv $PK $R/csprng_aes128_pipe.sv $R/csprng_keyexpand.sv $R/csprng_keystore.sv"
PINI="$K/pini_logic_lane64.sv $K/pini_arith_lane64.sv $K/pini_exec_subpart.sv $K/pini_rng_fifo.sv $K/pini_rng_latch_ctrl.sv $K/pini_subpart_top.sv"
# suite | testbench | generator | vectors | sources
table() { cat <<TAB
latc|tb_latc_acc64_lane|gen_carnevale_vectors.py|latc|$R/latc_acc64_lane.sv
acc32|tb_tc_acc32_lane|gen_carnevale_vectors.py|acc32|$R/tc_acc32_lane.sv
sbox|tb_aes_sbox|gen_prng_vectors.py|sbox|$SB
aes|tb_csprng_aes128_pipe|gen_carnevale_vectors.py|aesp_kat|$SB $R/aes_round.sv $PK $R/csprng_aes128_pipe.sv
aesavs|tb_csprng_aes_kat|gen_carnevale_vectors.py|aesavs_kat|$AESP
keyexp|tb_csprng_keyexpand|gen_carnevale_vectors.py|keyexp|$SB $R/aes_keyexp_step.sv $PK $R/csprng_keyexpand.sv $R/csprng_keystore.sv
latch|tb_csprng_latch_pool|gen_carnevale_vectors.py|latch|$PK $R/csprng_latch_pool.sv
ctx|tb_csprng_context_ctrl|gen_carnevale_vectors.py|ctx|$R/csprng_context_ctrl.sv
drbg|tb_ctr_drbg|gen_prng_vectors.py|drbg|$SB $R/aes_round.sv $R/aes_keyexp_step.sv $R/aes128_iter.sv $R/ctr_drbg_central.sv
csprng|tb_csprng_sm_core|gen_carnevale_vectors.py|csm_e4|$AESP $R/csprng_ctr.sv $R/csprng_fifo.sv $R/csprng_latch_pool.sv $R/csprng_sm_core.sv
pini_logic|tb_pini_logic_lane64|gen_pini_vectors.py|pini|$PINI
pini_arith|tb_pini_arith_lane64|gen_pini_vectors.py|pini|$PINI
pini_exec|tb_pini_exec_subpart|gen_pini_vectors.py|pini|$PINI
pini_storage|tb_pini_rng_latch_ctrl|gen_pini_vectors.py|pini|$PINI
pini_all|tb_pini_cores|gen_pini_vectors.py|pini|$PINI
TAB
}
command -v verilator > /dev/null || { echo "ERROR: verilator not found in PATH" >&2; exit 1; }
for s in "$@"; do table | cut -d'|' -f1 | grep -qxF -- "$s" || { echo "ERROR: no suite $s" >&2; exit 1; }; done
mkdir -p "$B"; bad=0
while IFS='|' read -r s top gen vec src; do
  [ $# -gt 0 ] && ! printf '%s\n' "$@" | grep -qxF -- "$s" && continue
  V="$B/vectors/$vec"; L="$B/$s.log"; t0=$SECONDS; : > "$L"
  python3 -B "$T/$gen" "$vec" "$B/vectors" >> "$L" 2>&1 || { echo "[FAIL] $s: vector generation, see $L"; bad=1; continue; }
  verilator --binary --timing -sv -j "${JOBS:-4}" -Wno-fatal -Wno-lint -Wno-MULTIDRIVEN -CFLAGS -std=gnu++20 -MAKEFLAGS "CFG_CXXFLAGS_PCH_I=-include OPT_FAST=-O0 OPT_SLOW=-O0 OPT_GLOBAL=-O0" \
    -I"$V" -I"$R" "+define+VEC_DIR=\"$V\"" --top-module "$top" --Mdir "$B/$s" -o sim $src "$T/$top.sv" >> "$L" 2>&1 && "$B/$s/sim" "+VECD=$V" >> "$L" 2>&1
  if [ $? = 0 ] && grep -qE '^\[PASS\]|\] PASS' "$L" && ! grep -qE '^\[FAIL\]|\] FAIL' "$L"; then echo "[PASS] $s ($((SECONDS-t0)) s)"; else echo "[FAIL] $s, see $L"; bad=1; fi
done < <(table)
exit $bad
