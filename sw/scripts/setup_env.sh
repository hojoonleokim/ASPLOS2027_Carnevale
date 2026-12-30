#!/usr/bin/env bash
# Create the Conda environment "carnevale" for the local GPU.
# usage: bash sw/scripts/setup_env.sh [12.6 | 13.0]        CUDA version: 12.6 for H100, 13.0 for RTX 5090 (default: detect the GPU)
set -euo pipefail
command -v conda > /dev/null || { echo "conda is missing" >&2; exit 1; }
CUDA="${1:-}"
if [ -z "$CUDA" ]; then
  case "$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2> /dev/null | head -n 1)" in
    12.*) CUDA=13.0 ;;
    *) CUDA=12.6 ;;
  esac
fi
case "$CUDA" in
  12.6)
    PACKAGES="python=3.11 cuda-toolkit=12.6"
    WHEELS=https://download.pytorch.org/whl/cu126
    TORCH=torch==2.13.0+cu126
    TRANSFORMERS=transformers==5.13.0
    FLASH="https://github.com/mjun0812/flash-attention-prebuild-wheels/releases/download/v0.9.47/flash_attn-2.8.3%2Bcu126torch2.13-cp311-cp311-manylinux_2_24_x86_64.manylinux_2_28_x86_64.whl" ;;
  13.0)
    PACKAGES="python=3.12 cuda-toolkit=13.0.3"
    WHEELS=https://download.pytorch.org/whl/cu130
    TORCH=torch==2.12.1+cu130
    TRANSFORMERS=transformers==5.12.1
    FLASH="https://github.com/mjun0812/flash-attention-prebuild-wheels/releases/download/v0.9.17/flash_attn-2.8.3%2Bcu130torch2.12-cp312-cp312-manylinux_2_24_x86_64.manylinux_2_28_x86_64.whl" ;;
  *) echo "CUDA version: 12.6 or 13.0" >&2; exit 2 ;;
esac

BIN="$(conda info --base)/envs/carnevale/bin"
[ -x "$BIN/python" ] || conda create -y -n carnevale --override-channels -c nvidia -c conda-forge $PACKAGES pip ninja
PIP="$BIN/python -m pip install --no-cache-dir"
$PIP --extra-index-url "$WHEELS" "$TORCH" torchvision
$PIP "$TORCH" --extra-index-url "$WHEELS" "$TRANSFORMERS" datasets accelerate evaluate "huggingface_hub[hf_transfer]" safetensors sentencepiece protobuf einops \
  numpy scipy tqdm pyyaml requests packaging psutil scikit-learn matplotlib
$PIP --no-deps "$FLASH"
"$BIN/python" -c "import torch, transformers; print('torch', torch.__version__, 'transformers', transformers.__version__, 'GPU:', torch.cuda.is_available() and torch.cuda.get_device_name())"
