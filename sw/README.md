# Carnevale-SW

- `run_ae.py`: runs the workloads and computes the slowdowns.
- `run_table2.py`: compares our gadgets with prior ones (Table 2).
- `run_llm.py`, `run_resnet20.py`, `run_bert.py`, `run_train.py`, `networks/`: one program per workload, and its model.
- `cryptorch/`: compiler (`compiler/`) and runtime (`runtime/`) of Carnevale-SW.
- `cutlass/`: CUDA kernels.

## Requirements

Linux (x86-64), Conda, Git, and one of these GPUs:

| | H100 80 GB | RTX 5090 |
| --- | --- | --- |
| Driver | for CUDA 12.6 | 580 or later (CUDA 13.0) |
| Disk | 65 GB | 35 GB |
| Host memory with swap | 160 GB (70 GB without Qwen3-14B) | 70 GB |
| Setup | 30 min and 46 GB of downloads | 15 min and 16 GB of downloads |
| `--suite smoke` | 12 min | 7 min |
| `--suite all` | 4 h | 55 min |

## Setup

From the root of the repository:

```bash
bash sw/scripts/setup_env.sh
conda activate carnevale
hf auth login                       # an account with access to meta-llama/Meta-Llama-3-8B
python sw/scripts/prepare_assets.py --all --retrain
bash sw/scripts/build_kernels.sh
```

Without access to Llama-3-8B, set `export CARNEVALE_UNGATED_LLAMA=1` for `prepare_assets.py`, `run_ae.py`, and `run_table2.py`. They then use `NousResearch/Meta-Llama-3-8B`, a public copy with the same weight files.

## Run

```bash
python sw/run_ae.py --suite smoke --out-dir smoke      # short test
python sw/expected/check_smoke.py smoke                # last line: smoke run agrees with the paper

python sw/run_ae.py --suite all --out-dir results      # all workloads of the paper
```

Figures from this run, and all slowdowns beside those of the paper, on H100:

```bash
python scripts/fig2.py --logs results
python scripts/fig8.py --logs results
python sw/expected/compare_expected.py results sw/expected/expected_h100.csv
```

The bars of Carnevale-HW and FHE always come from our records.

On RTX 5090:

```bash
python scripts/fig9.py --logs results
python scripts/fig10.py --logs results
python sw/expected/compare_expected.py results sw/expected/expected_rtx5090.csv
```

Figure 5 from the downloaded models (no GPU, 4 minutes):

```bash
python scripts/fig5.py --from-models
```

Table 2 on H100 (20 minutes):

```bash
python sw/run_table2.py --all --smoke --out-dir smoke_table2      # short test
python sw/run_table2.py --all --out-dir results_table2            # or --gemm, --truncation, --next-token
python scripts/table2.py --logs results_table2
```

The first run of `--next-token` also compiles our LLM kernels with each of the three prior truncations (7 of the 20 minutes).

Single workloads:

```bash
python sw/run_ae.py --model llama3-8b --seq-len 128,1024 --mode plaintext,philox      # H100
python sw/run_ae.py --model bert-base --batch 1,16 --mode all                          # RTX 5090
```

| Option | Values |
| --- | --- |
| `--suite` | `smoke`, `llm`, `nonllm`, `all` |
| `--model` | `llama3-8b`, `qwen3-14b` (H100), `resnet20`, `bert-base`, `resnet20-train` |
| `--seq-len` | prompt length of the LLMs: 128, 256, 512, 1024, 2048, 4096 (RTX 5090: 128) |
| `--batch` | batch size of the other models, on RTX 5090 a power of two: `resnet20` to 256, `bert-base` to 64, `resnet20-train` 8 to 128 (H100: 1, and 128 for `resnet20-train`) |
| `--mode` | `plaintext`, `philox`, `chacha`, `aes`, `all` |
| `--out-dir` | folder for logs, `summary.json`, and `summary.csv`; several calls can share it, and finished runs are not repeated |
| `--from-logs` | only summarize the logs in `--out-dir`; also needs `--arch sm_90` (H100) or `--arch sm_120` (RTX 5090) |

For the LLMs and Table 2 on H100, the paper locks the GPU clock to 1,830 MHz. Use `--lock-clocks` as root, or:

```bash
sudo nvidia-smi -lgc 1830,1830 && python sw/run_ae.py --suite llm --out-dir results; sudo nvidia-smi -rgc
python sw/run_ae.py --suite nonllm --out-dir results
```

Without enough memory for Qwen3-14B:

```bash
python sw/run_ae.py --model llama3-8b --seq-len 128,256,512,1024,2048,4096 --out-dir results
python sw/run_ae.py --suite nonllm --out-dir results
```
