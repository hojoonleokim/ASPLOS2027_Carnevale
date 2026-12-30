#!/usr/bin/env bash
# usage: bash prepare_asap7.sh        writes asap7/lib/*.lib and asap7/db/*.db
# Downloads the ASAP7 cell libraries (7.5 tracks, NLDM, TT, 0.7 V, 25 C, RVT and SLVT) and compiles them with Library Compiler.
# Source (BSD-3-Clause): https://github.com/The-OpenROAD-Project/OpenROAD-flow-scripts, flow/platforms/asap7/lib/NLDM
set -euo pipefail
URL=https://raw.githubusercontent.com/The-OpenROAD-Project/OpenROAD-flow-scripts/58710a4b342a6f8b3e4b1a87b51def0e2121bcc6/flow/platforms/asap7/lib/NLDM
command -v lc_shell > /dev/null || { echo "ERROR: lc_shell not found in PATH" >&2; exit 1; }
cd "$(dirname "$0")"
mkdir -p asap7/lib asap7/db
cd asap7
for vt in RVT SLVT; do
  for f in AO_${vt}_TT_nldm_211120.lib.gz INVBUF_${vt}_TT_nldm_220122.lib.gz OA_${vt}_TT_nldm_211120.lib.gz \
           SIMPLE_${vt}_TT_nldm_211120.lib.gz SEQ_${vt}_TT_nldm_220123.lib; do
    f=asap7sc7p5t_$f
    [ -s "lib/${f%.gz}" ] && continue
    curl -fsSL -o "lib/$f" "$URL/$f"
    [ "${f%.gz}" = "$f" ] || gunzip "lib/$f"
  done
done
cat > compile.tcl <<'TCL'
foreach lib [glob lib/*.lib] {
  set f [open $lib]
  while {[gets $f line] >= 0 && ![regexp {^\s*library\s*\(\s*"?([A-Za-z0-9_.]+)} $line -> name]} {}
  close $f
  read_lib $lib
  write_lib -format db $name -output db/[file rootname [file tail $lib]].db
  remove_lib $name
}
exit
TCL
lc_shell -f compile.tcl > lc_shell.log 2>&1 && [ "$(ls db/*.db | wc -l)" = 10 ] || { echo "ERROR: see $PWD/lc_shell.log" >&2; exit 1; }
echo "10 libraries in $PWD/db"
