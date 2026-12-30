# Carnevale RTL

SystemVerilog of LATC, the CSPRNG Core, and the PINI Core, their testbenches, and their synthesis results.

| Row of Table 1 | Files in `rtl/` | Per SM |
| --- | --- | --- |
| LATC | `latc_acc64_lane.sv`, minus the existing `tc_acc32_lane.sv` | 128 |
| CSPRNG Cores + ctrl. | `csprng_sm_core.sv` | 1 |
| | `ctr_drbg_central.sv`, `csprng_context_ctrl.sv` | 1/132 |
| PINI Cores | `pini/pini_exec_subpart.sv` | 4 |

`pini/pini_subpart_top.sv` is a PINI Core with its own random-word FIFO and latches, for simulation only.

## Table 1 and critical paths

```bash
python3 hw/rtl/results/recompute_tables.py       # eight lines end with OK
```

`results/` holds the area and peak power of each unit in a commercial 40 nm library at 2 ns, and the minimum clock periods. Once unpacked from `carnevale-logs.tar.xz`, `logs/` holds the Verilator simulation logs and the ASAP7 Design Compiler synthesis logs and reports (`logs/asap7/`); the commercial 40 nm synthesis logs and reports are omitted under the library NDA.

[`syn/`](syn/README.md) repeats the synthesis with your own 40 nm library or with ASAP7:

```bash
LIBRARY="/path/to/cells.db" bash hw/rtl/syn/run_dc.sh
```

## Simulation

This needs Python 3, Verilator 5.020 or newer (we used 5.054), and a C++20 compiler:

```bash
conda create -y -n carnevale-rtl --override-channels -c conda-forge verilator gxx_linux-64 make
conda activate carnevale-rtl
# or, on Ubuntu 24.04: sudo apt-get install -y verilator g++ make python3
```

```bash
bash hw/rtl/sim/run_sim.sh                       # 15 lines with [PASS], 2 minutes
bash hw/rtl/sim/run_sim.sh latc                  # one suite
```

The testbenches compare each unit with the Python models in `tb/` and with NIST test vectors (`tb/vectors/cavp/`).
