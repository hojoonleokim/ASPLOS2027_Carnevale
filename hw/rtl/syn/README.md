# Synthesis

This needs Synopsys Design Compiler (`dc_shell`) and, for ASAP7, Library Compiler (`lc_shell`). We used Y-2026.03-SP1; other versions give slightly different numbers.

## Area (Table 1)

`LIBRARY` is the `.db` file of your 40 nm library at its typical corner:

```bash
LIBRARY="/path/to/cells.db" bash hw/rtl/syn/run_dc.sh       # 40 minutes on 8 cores
```

This prints the areas of the six units of Table 1 at a clock of 2 ns. Our commercial 40 nm library gives the areas in `hw/rtl/results/area_power_40nm_2ns.csv`. The raw 40 nm synthesis logs and reports are omitted under the library NDA, and the peak power also needs a gate-level simulation, which is not included.

## Critical paths (Section 7.3.2)

```bash
bash hw/rtl/syn/prepare_asap7.sh         # downloads ASAP7 from OpenROAD-flow-scripts and compiles it
bash hw/rtl/syn/run_dc.sh                # raises the clock period until the slack is about 0, 1 hour on 8 cores
```

| Unit | Cells | Minimum clock period (ps) |
| --- | --- | --- |
| `latc_acc64_lane` | RVT | 443 |
| `csprng_aes128_pipe` | SLVT | 489 |
| `csprng_ctr` | RVT | 291 |
| `csprng_latch_pool` | RVT | 342 |
| `pini_arith_lane64` | SLVT | 466 |
| `pini_logic_lane64` | RVT | 276 |

`run_dc.sh` also takes the names of single units. Reports are in `hw/rtl/syn/work/`. Our ASAP7 synthesis logs and timing, area, and QoR reports are in `hw/rtl/logs/asap7/` once `carnevale-logs.tar.xz` is unpacked.
