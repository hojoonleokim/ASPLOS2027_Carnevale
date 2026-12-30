#!/usr/bin/env python3
"""Download the CUTLASS headers, CIFAR-10, and the LLMs, write the prompt, and train ResNet-20 and BERT-Base.

python sw/scripts/prepare_assets.py --all --retrain
python sw/scripts/prepare_assets.py --llm llama3-8b
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

SW = Path(__file__).resolve().parents[1]
LLMS = json.loads((SW / "ae_config.json").read_text())["models"]
MODELS = {"resnet20_cifar10.pt": "retrain_resnet20.py", "bert_base_sst2/config.json": "retrain_bert_sst2.py"}
PROMPT = SW / "prompts/long_en.txt"


def gpu():
    """CUDA capability and memory in GB (without a GPU: those of an H100)"""
    import torch

    if not torch.cuda.is_available():
        return 9.0, 80.0
    major, minor = torch.cuda.get_device_capability()
    return major + minor / 10, torch.cuda.get_device_properties(0).total_memory / 2**30


def cutlass():
    folder = SW / "third_party/cutlass"
    if not (folder / "include/cutlass/cutlass.h").is_file():
        tag = "v3.6.0" if gpu()[0] < 10 else "v3.9.2"
        url = "https://github.com/NVIDIA/cutlass.git"
        subprocess.run(["git", "clone", "--depth", "1", "--branch", tag, url, str(folder)], check=True)


def cifar10():
    from torchvision.datasets import CIFAR10

    CIFAR10(str(SW / "data/CIFAR10"), download=True)


def prompt():
    """the first 9,000 words of the SST-2 training sentences"""
    if PROMPT.is_file():
        return
    from datasets import load_dataset

    parts, words = [], 0
    for row in load_dataset("nyu-mll/glue", "sst2", split="train"):
        sentence = row["sentence"].split()
        parts += [" ".join(sentence)] if sentence else []
        words += len(sentence)
        if words >= 9000:
            break
    PROMPT.parent.mkdir(exist_ok=True)
    PROMPT.write_text(" ".join(parts) + "\n")


def wikitext():
    """the prompts of run_table2.py"""
    from datasets import load_dataset

    load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="validation")


def train():
    for file, script in MODELS.items():
        if not (SW / "models" / file).is_file():
            print("running", script, flush=True)
            subprocess.run([sys.executable, SW / "scripts" / script], check=True)


def llm(names):
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import GatedRepoError

    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
    files = ["*.json", "*.safetensors", "*.txt", "LICENSE*", "USE_POLICY*"]
    ungated = os.environ.get("CARNEVALE_UNGATED_LLAMA") == "1"
    for name in names:
        repo = LLMS[name].get("ungated" if ungated else "hf_id", LLMS[name]["hf_id"])
        print("downloading", repo, flush=True)
        try:
            snapshot_download(repo, allow_patterns=files, ignore_patterns=["original/*"])
        except GatedRepoError:
            print(f"No access to {repo}: request it on https://huggingface.co/{repo} and run `hf auth login`,")
            sys.exit("or export CARNEVALE_UNGATED_LLAMA=1 to use a copy that needs no request.")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--all", action="store_true", help="everything below that is not there yet")
    p.add_argument("--retrain", action="store_true", help="train ResNet-20 and BERT-Base (6 to 20 minutes)")
    p.add_argument(
        "--llm", help=f"LLMs to download: {','.join(LLMS)} (default with --all: those that fit into the GPU)"
    )
    args = p.parse_args()
    if not (args.all or args.retrain or args.llm):
        p.error("nothing to do: use --all --retrain")
    if args.all or args.retrain:
        cutlass()
        cifar10()
        prompt()
        wikitext()
    if args.retrain:
        train()
    names = args.llm.split(",") if args.llm else []
    if args.all and not args.llm:
        names = [m for m in LLMS if m != "qwen3-14b" or gpu()[1] > 60]
    if set(names) - set(LLMS):
        p.error(f"LLMs: {', '.join(LLMS)}")
    llm(names)


if __name__ == "__main__":
    main()
