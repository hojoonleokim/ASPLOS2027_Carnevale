"""The CUDA modules of cutlass/ and their options."""

import importlib
import os
import sys
from pathlib import Path

import torch

from cryptorch.runtime import rng

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "cutlass"))
if _override := os.environ.get("CARNEVALE_KERNEL_DIR"):
    sys.path.insert(0, _override)
_options = importlib.import_module("maskedml_knobs")

HOPPER = torch.cuda.get_device_capability() == (9, 0)
# hwfifo: kernels with marks for the instructions of Carnevale-HW, only for traces (hw/sim/xform/README.md)
GENERATORS = {"philox": "philox", "chacha": "chacha20", "aes": "aes_4k", "hwfifo": "hwfifo"}
GENERATOR = "aes"
LLM = False  # kernels for the shapes of LLMs, or of smaller models


def configure(generator, llm=False):
    """Select the generator of the masks and the kernels"""
    global GENERATOR, LLM
    if generator == "hwfifo":
        if b"HwFifoStream" not in Path(ts.__file__).read_bytes():
            sys.exit("--mode hwfifo needs kernels with marks, see hw/sim/xform/README.md")
        set_option("SM_HW_E2", 1)
    GENERATOR, LLM = generator, llm
    set_option("MASK_RNG", GENERATORS[generator])
    if HOPPER and llm:
        set_option("S8_WG_TMA", 1)


def set_option(name, value):
    _options.set(f"MASKEDML_{name}", str(value))


def _load(name):
    return rng.register(importlib.import_module(name))


aes_rng = _load("aes_rng_cuda")
amax = _load("amax_cuda")
argmax = _load("argmax_cuda")
bmm_pini = _load("bmm_pini_cuda")
bmm_tc = _load("bmm_tc_cuda")
bn_chain = _load("bn_chain_cuda")
conv2d_int = _load("conv2d_int")
dlin_tc = _load("dlin_tc_cuda")
embed = _load("embed_cuda")
exp = _load("exp_cuda")
gelu_ltz = _load("gelu_ltz_cuda")
gemm_int = _load("gemm_int")
invsqrt_chain = _load("invsqrt_chain_cuda")
layernorm_nt = _load("layernorm_nt_cuda")
loss_chain = _load("loss_chain_cuda")
ltz = _load("ltz_cuda")
pini_mul = _load("pini_mul_cuda")
recip_np2 = _load("recip_np2_cuda")
relu = _load("relu_cuda")
rmsnorm_nt = _load("rmsnorm_nt_cuda")
rope = _load("rope_cuda")
silu_poly = _load("silu_poly_cuda")
softmax = _load("softmax_cuda")
ts = _load("ts_cuda")
wgrad = _load("wgrad_cuda")
if HOPPER:
    bmm_tc_dec = _load("bmm_tc_dec_cuda")
    bmm_tc_wgmma_packed = _load("bmm_tc_wgmma_packed_cuda")
    gemm_wgmma = _load("gemm_wgmma_cuda")
    llm_sw_tc = _load("llm_sw_tc_cuda")
    nonllm_tc = _load("nonllm_tc_cuda")
