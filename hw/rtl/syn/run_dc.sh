#!/usr/bin/env bash
# usage: bash run_dc.sh [unit ...]                              ASAP7: minimum clock period (default: six units)
#        LIBRARY="/path/to/cells.db" bash run_dc.sh [unit ...]  your library (.db files of one corner): area at 2 ns
#                                                               (default: units of Table 1; PERIOD=<ps> sets another clock)
# DC_CORES=N sets the number of cores (default: 8). Reports: work/<unit>_<clock period>/
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
export DC_CORES=${DC_CORES:-8}
SBOX="aes_sbox_lut aes_sbox_tower aes_sbox_bp aes_sbox"
CSPRNG="$SBOX pkg_carnevale aes_round aes_keyexp_step csprng_aes128_pipe csprng_keyexpand csprng_keystore csprng_ctr csprng_fifo csprng_latch_pool csprng_sm_core"
# unit | ASAP7 cells | first clock period (ps) | parameters | files in ../rtl
UNITS="latc_acc64_lane|RVT|378||latc_acc64_lane
csprng_aes128_pipe|SLVT|420|SBOX_IMPL=2, TAG_W=12|$SBOX pkg_carnevale aes_round csprng_aes128_pipe
csprng_ctr|RVT|274.5|STREAMS=1, SP_BASE=0, TAG_W=12|pkg_carnevale csprng_ctr
csprng_latch_pool|RVT|260|LATCH_ENTRIES=4|pkg_carnevale csprng_latch_pool
pini_arith_lane64|SLVT|380|OPT_DUAL_RAND_MUL=0|pini/pini_arith_lane64
pini_logic_lane64|RVT|250|FULL_CONFIG_A=1|pini/pini_logic_lane64
tc_acc32_lane||||tc_acc32_lane
csprng_sm_core|||AES_ENGINES=4, FIFO_BLOCKS=32, LATCH_ENTRIES=4, SBOX_IMPL=2|$CSPRNG
ctr_drbg_central|||SBOX_IMPL=2|$SBOX aes_keyexp_step aes_round aes128_iter ctr_drbg_central
csprng_context_ctrl|||N_SM=132|csprng_context_ctrl
pini_exec_subpart|||FULL_CONFIG_A=1, OPT_DUAL_RAND_MUL=0|pini/pini_logic_lane64 pini/pini_arith_lane64 pini/pini_exec_subpart"
TABLE1="latc_acc64_lane tc_acc32_lane csprng_sm_core ctr_drbg_central csprng_context_ctrl pini_exec_subpart"
TIMING="latc_acc64_lane csprng_aes128_pipe csprng_ctr csprng_latch_pool pini_arith_lane64 pini_logic_lane64"

calc() { awk "BEGIN { printf \"%.10g\", int(1e6 * ($1) + 0.001) / 1e6 }"; }
is() { awk "BEGIN { exit !($1) }"; }
synth() { # clock period in ps; sets slack (ps) and area (um2)
  local out="$HERE/work/${unit}_$1ps"
  mkdir -p "$out"; rm -f "$out/slack_ps.txt"
  (cd "$out"; DESIGN=$unit PARAMS=$params RTL_FILES=$rtl CLOCK_PS=$1 dc_shell -f "$HERE/synth.tcl") > "$out/dc.log" 2>&1 < /dev/null || true
  [ -s "$out/slack_ps.txt" ] || { echo "ERROR: see $out/dc.log" >&2; exit 1; }
  slack=$(cat "$out/slack_ps.txt"); area=$(awk '/Total cell area/ { print $NF }' "$out/area.rpt")
}
walk() { # raises the clock period until the slack is about 0
  local t=$start up=0
  for _ in $(seq 12); do
    synth "$t"; printf '%s: clock %.1f ps, slack %.1f ps\n' "$unit" "$t" "$slack"
    if is "$slack < -5"; then t=$(calc "1.02 * ($t - $slack)"); up=1
    elif [ $up = 1 ] && is "$slack <= 0.02 * $t"; then
      printf '%s: minimum clock period %.0f ps\n' "$unit" "$(calc "$slack < 0 ? $t - $slack : $t")"; return
    else t=$(calc "0.85 * $t"); up=0; fi
  done
  echo "$unit: no result after 12 steps"; bad=1
}

command -v dc_shell > /dev/null || { echo "ERROR: dc_shell not found in PATH" >&2; exit 1; }
if [ $# = 0 ]; then if [ -n "${LIBRARY:-}" ]; then set -- $TABLE1; else set -- $TIMING; fi; fi
bad=0
for unit in "$@"; do
  IFS='|' read -r _ cells start params files < <(awk -F"|" -v u="$unit" '$1 == u' <<< "$UNITS") || { echo "ERROR: unknown unit $unit" >&2; exit 1; }
  rtl=""; for f in $files; do rtl+=" $HERE/../rtl/$f.sv"; done
  if [ -n "${LIBRARY:-}" ]; then
    LIBS=$(realpath -e $LIBRARY | xargs)
    export LIBS DONT_USE="" TRANSITION_PS=80 LOAD_FF=30 AREA_RECOVERY=1
    synth "${PERIOD:-2000}"; echo "$unit: area $area um2, slack $slack ps"
  elif [ -n "$start" ]; then
    compgen -G "$HERE/asap7/db/*_${cells}_*.db" > /dev/null || { echo "ERROR: run prepare_asap7.sh first" >&2; exit 1; }
    LIBS=$(realpath -e "$HERE"/asap7/db/*_"${cells}"_*.db | xargs)
    # without cells of fractional drive strength and scan flip-flops, as in the OpenROAD flow
    export LIBS DONT_USE="*/*x1p*_ASAP7* */*xp*_ASAP7* */SDF*" AREA_RECOVERY=0
    # the same FO4 delays and inverter loads at the ports as 80 ps and 30 fF at 40 nm
    if [ "$cells" = RVT ]; then export TRANSITION_PS=48.0 LOAD_FF=27.24; else export TRANSITION_PS=32.96 LOAD_FF=29.34; fi
    walk
  else echo "$unit: needs LIBRARY"; bad=1; fi
done
exit $bad
