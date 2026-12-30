"""Linear layers of the prefill: kernels compiled for single shapes (prompts of up to 512 tokens on the H100)."""

import ctypes
import functools
import os
from ctypes import c_int, c_longlong, c_ulonglong, c_void_p
from pathlib import Path

import torch

from cryptorch.runtime import cuda, rng

KERNELS = os.environ.get("CARNEVALE_KERNEL_DIR") or Path(__file__).resolve().parents[2] / "cutlass"
FOLDER = Path(KERNELS) / "tuned_sw/build"
# rows, inputs, outputs, with residual: stages of the pipeline (0: chosen by the kernel), parts of the inputs
SHAPES = {
    (256, 4096, 4096, True): (1, 2),
    (256, 14336, 4096, True): (0, 2),
    (256, 17408, 5120, True): (0, 4),
    (512, 5120, 5120, True): (1, 4),
    (512, 17408, 5120, True): (0, 4),
    (1024, 4096, 1024, False): (1, 2),
    (1024, 5120, 1024, False): (1, 2),
    (1024, 17408, 5120, True): (0, 2),
}
BAND = 11  # tiles of 128 outputs that are processed together


class _Library:
    def __init__(self, generator):
        library = ctypes.CDLL(str(FOLDER / f"libtsw_sk_lv2_nt128_wgs2_{generator}.so"))
        self.set_key, self.launch = library.tsw_set_root_hex, library.tsw_launch
        self.set_key.argtypes = [ctypes.c_char_p]
        self.launch.argtypes = [c_void_p] * 6 + [c_int] * 7 + [c_ulonglong] + [c_void_p, c_longlong] * 2 + [c_void_p]

    def _set_rng_root(self, key):
        if self.set_key(key.encode()):
            raise RuntimeError("the library did not take the key")


@functools.cache
def _library(generator):
    return rng.register(_Library(generator))


def multiply(limbs, w, out, k, bias, residual, seed, buffer, index):
    """See limbs._multiply. False: no library for this shape and mask generator"""
    (M, N), K = out.shape, limbs.shape[1]
    shape = SHAPES.get((M, K, N, residual is not None))
    if shape is None or cuda.GENERATOR in ("aes", "hwfifo") or w.levels != 2 or k != 16:
        return False
    stages, parts = shape
    library = _library(cuda.GENERATOR)
    workspace = torch.empty(M * N * parts, dtype=torch.int64, device="cuda")
    pointers = [None if t is None else t.data_ptr() for t in (limbs, w.planes, w.offset, out, bias, residual)]
    seeds = seed, None if buffer is None else buffer.data_ptr(), index
    memory = workspace.data_ptr(), workspace.nbytes, torch.cuda.current_stream().cuda_stream
    error = library.launch(*pointers, M, K, N, k, stages, parts, BAND, *seeds, *memory)
    if error:
        raise RuntimeError(f"the kernel for {M} x {K} x {N} failed with error {error}")
    return True
