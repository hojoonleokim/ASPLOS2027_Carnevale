# Carnevale-HW

Unpack the logs first (see the top `README.md`). Python 3 is enough.

| Command | Output |
| --- | --- |
| `python3 hw/sim/tables/recompute_hw.py` | slowdowns of Carnevale-HW (Figs. 2 and 8, Section 7.4.2) |
| `python3 hw/sim/tables/accuracy.py` | simulator error (Fig. 7) |
| `python3 hw/sim/tables/check_logs.py` | cycle counts from the simulator logs |
| `python3 hw/sim/tables/tensor_core.py` | time ratios of the Tensor Core kernels |
| `python3 hw/sim/xform/run_selftests.py` | tests of the trace converter |

- `logs/`: Accel-Sim logs and kernel profiles. The units `PRNG` (CSPRNG Cores), `LOGIC`, and `MASKMUL` (PINI Cores) belong to our simulator extension.
- `tables/data/`: kernel times on H100, simulated cycles, and timings of the Tensor Core kernels.
- `timing_kernels/`: programs that time the Tensor Core kernels, see below.
- `xform/`: finds our instructions in SASS and Accel-Sim traces and writes rewrite rules. Its [`README.md`](xform/README.md) shows how to build and run the simulated kernels with marks for our instructions.

The simulator patches are not included. The latency of Carnevale-HW is the latency of Carnevale-SW with Philox minus the time that each kernel saves. A kernel saves time according to its simulated cycles with and without the extension, or, for most Tensor Core kernels, according to its timed ratio on H100.

## Timings of the Tensor Core kernels

Each program in `timing_kernels/` times the software kernel of Carnevale-SW and the same kernel with limb-accumulate MMAs on an H100, and prints the table of the same name in `tables/data/timings/` (`weight_gradient` also prints `weight_gradient_sum.csv`). The H100 has no limb-accumulate MMA. Two MMAs with K = 32, issued back to back, stand for one with K = 64, and the 64-bit accumulators stay in registers.

After the setup in `sw/README.md`:

```bash
bash hw/sim/timing_kernels/build.sh build             # 3 minutes
build/linear > linear.csv                             # all programs: 1 minute
EXACT=1 bash hw/sim/timing_kernels/build.sh build
build/linear_check                                    # shifts and adds with ordinary instructions, checks the outputs
```

| Program | Kernels |
| --- | --- |
| `linear`, `embedding` | linear layers and token embedding of the LLM prefill |
| `attention_qk`, `attention_pv` | QK^T and PV of the LLM prefill |
| `attention_decode` | QK^T and PV of a decode step |
| `bert_linear`, `bert_attention` | BERT-Base |
| `convolution`, `weight_gradient` | ResNet-20 inference and training |

We measured on an H100 SXM, the LLM kernels at 1830 MHz (`sudo nvidia-smi -lgc 1830,1830`). On an H100 PCIe, which has fewer SMs, the ratios differ. `softmax_max.csv` comes from the profiles of complete LLM runs.
