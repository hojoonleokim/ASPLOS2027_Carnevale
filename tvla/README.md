# Leakage

Power traces of Jetson Orin NX (CNN, ResNet-20, BERT-Base) and Jetson Thor (Qwen3-0.6B, Qwen3-8B).

## Results from the recorded traces

Unpack the logs first (see the top `README.md`). Python 3 with NumPy and Matplotlib is enough.

```bash
python3 scripts/fig11.py       # t-values over the number of traces
python3 scripts/table3.py      # last line: cells that differ from the table: 0
```

`jetson/logs/orin/*.npz` and `jetson/logs/thor/*.npz` hold, for each trace, the variant (plaintext or Carnevale-SW), the input class, the energy, and the sampled power or current.

## New traces

On a board with PyTorch and torchvision for its CUDA version, Transformers 4.56 or later, and Datasets:

```bash
python sw/scripts/prepare_assets.py --retrain            # CUTLASS, CIFAR-10, SST-2, ResNet-20, and BERT-Base
bash sw/scripts/build_kernels.sh
echo 1 | sudo tee /sys/class/hwmon/hwmon*/samples        # power sensors without averaging

python tvla/capture.py --model qwen3-8b --inputs two_prompts --out new.npz
python scripts/table3.py --traces new.npz
```

`capture.py` measures plaintext and Carnevale-SW with AES. As in Table 3, the absolute t-value of plaintext should exceed 4.5, and that of Carnevale-SW should stay below 4.5.

| Board in the paper | `--model` | `--inputs` |
| --- | --- | --- |
| Orin NX | `cnn` | `two_images`, `1_vs_other_digits` |
| Orin NX | `resnet20` | `two_images`, `airplane_vs_frog` |
| Orin NX | `bert-base` | `two_reviews`, `length_8_vs_28`, `length_4_vs_45` |
| Thor | `qwen3-0.6b` | `two_prompts` |
| Thor | `qwen3-8b` | `two_prompts`, `review_vs_math` |

- `--traces N`: traces of each variant (default: 800 or 1,000, as in the paper).
- `--prompt-a TEXT --prompt-b TEXT`: own prompts for the LLMs.
