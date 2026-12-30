# Marked kernels and trace converter

`python3 hw/sim/xform/run_selftests.py` runs the tests (Python 3 only). All commands are for the root of the repository.

| File | Purpose |
| --- | --- |
| `k_fin_ts.cu` | the one simulated kernel that is not in `sw/cutlass/`: sum and truncation after a GEMM |
| `synth_trace.py` | makes an Accel-Sim trace from a SASS listing |
| `detect_hwfifo.py` | finds the random-number instructions of a marked kernel |
| `detect_hwlower.py` | finds all our instructions of a marked kernel |
| `xspec.py` | reads, checks, and writes the resulting rewrite rules |
| `sass_static_view.py`, `sass_to_view.py` | read SASS listings and traces |

## Marked kernels

The kernels with our instructions are compiled from the same sources as those of Carnevale-SW (`sw/cutlass/`). The H100 does not have our instructions, so `IMAD` instructions with fixed constants mark their places (`sw/cutlass/mask_stream.cuh`): one for each random word and up to three for an instruction of the PINI Cores. The compiler allocates their registers as usual. The scripts here find the marks in a trace and write rules, with which the simulator executes our instructions instead.

| Build with | Marked instructions |
| --- | --- |
| `MASKEDML_ENABLE_HWFIFO=1` | CSPRNG Cores |
| `MASKEDML_ENABLE_HW_LOWERING=1` | CSPRNG and PINI Cores |

On an H100, after the setup in `sw/README.md`:

```bash
MASKEDML_ENABLE_HW_LOWERING=1 bash sw/scripts/build_kernels.sh     # 2 minutes, replaces the kernels in sw/cutlass
export CARNEVALE_NO_GRAPH=1                                        # the tracer does not support CUDA graphs
python sw/run_resnet20.py --mode hwfifo --images 1 --seconds 0.001
python sw/run_bert.py --mode hwfifo --sentences 1 --seconds 0.001
python sw/run_train.py --mode hwfifo --batch 128 --steps 2
python sw/run_llm.py --model meta-llama/Meta-Llama-3-8B --mode hwfifo --seq-len 128 --steps 3 --repeats 0
bash sw/scripts/build_kernels.sh                                   # the usual kernels again
```

For traces, run these programs with the NVBit tracer of Accel-Sim (`LD_PRELOAD=tracer_tool.so`) and convert its output with `post-traces-processing`. `--mode philox` gives the traces without our instructions. Rules for a trace:

```bash
python3 hw/sim/xform/detect_hwlower.py kernel-N.traceg --out kernel-N.xspec --kid N
python3 hw/sim/xform/detect_hwfifo.py --trace kernel-N.traceg --out kernel-N.xspec --kid N      # MASKEDML_ENABLE_HWFIFO=1
```

## Example without a GPU

```bash
mkdir -p build
nvcc -std=c++17 -gencode=arch=compute_90,code=sm_90 -DMASKEDML_ENABLE_HW_LOWERING=1 -I sw/cutlass \
  hw/sim/xform/k_fin_ts.cu sw/cutlass/maskedml_knobs.cpp -o build/k_fin_ts
cuobjdump -sass build/k_fin_ts > build/k_fin_ts.sass
python3 hw/sim/xform/synth_trace.py --sass build/k_fin_ts.sass --func k_fin_ts_hwfifo --out build/k_fin_ts.traceg --warps 2
python3 hw/sim/xform/detect_hwlower.py build/k_fin_ts.traceg --out build/k_fin_ts.xspec --sass build/k_fin_ts.sass --kid 1
```
