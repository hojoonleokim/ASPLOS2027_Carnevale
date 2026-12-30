# Carnevale

Artifact of the ASPLOS 2027 paper on Carnevale.

| Folder | Experiment | Results |
| --- | --- | --- |
| [`sw/`](sw/README.md) | E1: Carnevale-SW | Figs. 2, 5, 8, 9, 10, Table 2 |
| [`tvla/`](tvla/README.md) | E2: leakage | Fig. 11, Table 3 |
| [`hw/sim/`](hw/sim/README.md) | E3: Carnevale-HW | Figs. 2, 7, 8 |
| [`hw/rtl/`](hw/rtl/README.md) | E4: hardware cost | Table 1 |

## Logs

Download `carnevale-logs.tar.xz` (30 MB, 700 MB unpacked) from [Google Drive](https://drive.google.com/file/d/1cw-d4jyAjQDiWC06jv4IrGmV0HYRth8W/view?usp=sharing) and unpack it into the `logs` folders:

```bash
python3 scripts/unpack_logs.py carnevale-logs.tar.xz
```

## Results from the logs (no GPU)

Python 3.9 or newer with NumPy and Matplotlib is enough.

```bash
python3 -m pip install "numpy>=1.24" matplotlib
bash check_records.sh          # only lines with [PASS], then "all records agree with the paper"
```

Each script prints the values of one figure or table. The figures are saved as `fig2.pdf` and so on.

```bash
python3 scripts/fig2.py        # slowdown on H100
python3 scripts/fig5.py        # bits of the weights
python3 scripts/fig7.py        # simulated and measured cycles
python3 scripts/fig8.py        # prompt lengths on H100
python3 scripts/fig9.py        # slowdown on RTX 5090
python3 scripts/fig10.py       # batch sizes on RTX 5090
python3 scripts/fig11.py       # leakage: t-values over the number of traces
python3 scripts/table1.py      # area and power of the hardware extension
python3 scripts/table2.py      # prior gadgets on H100
python3 scripts/table3.py      # leakage tests on Jetson
```

## Running the experiments

The repository also includes the code, kernels, RTL, and scripts to run each experiment directly:

- [`sw/README.md`](sw/README.md): Carnevale-SW models, CUDA kernels, and benchmarks (H100 / RTX 5090)
- [`tvla/README.md`](tvla/README.md): power-trace capture and TVLA scripts (Jetson Orin NX / Thor)
- [`hw/sim/README.md`](hw/sim/README.md): Tensor Core timing kernels with LATC (H100)
- [`hw/sim/xform/README.md`](hw/sim/xform/README.md): marked kernels and trace-conversion tools
- [`hw/rtl/README.md`](hw/rtl/README.md): SystemVerilog RTL, Verilator testbenches, and synthesis scripts

## License

MIT ([`LICENSE`](LICENSE)), except:

- `sw/cryptorch/` is based on CrypTorch, and `sw/cutlass/conv2d_int.*` is from CrypTorch (Microsoft Research and Penn State, MIT, [`sw/cutlass/LICENSE`](sw/cutlass/LICENSE)).
- `sw/cutlass/conv2d_int.cu` contains parts of NVIDIA CUTLASS (BSD-3-Clause, [`sw/cutlass/LICENSE-CUTLASS`](sw/cutlass/LICENSE-CUTLASS)).
- `hw/rtl/tb/vectors/cavp/`: NIST CAVP test vectors (public domain).
