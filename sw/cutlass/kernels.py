"""The CUDA modules of this folder. The longest compilations stand first."""

_GEMM = ["gemm_s8limb_aes_4k.cu", "gemm_s8limb_chacha20.cu", "gemm_s8limb_philox.cu"]
_WGMMA = [f"gemm_s8limb_wgmma{s}.cu" for s in ("_aes4k", "_tma", "_chacha", "", "_sk")]
_NONLLM = [f"{s}_tc_wgmma.cu" for s in ("conv", "wgrad", "bert_bmm_h64", "bert_main_kouter")]
_SOFTMAX = [f"softmax_{s}.cu" for s in ("aes_4k", "chacha20", "philox", "cuda")]
_PACKED = [f"bmm_tc_wgmma_packed{s}" for s in ("_wrapper.cpp", ".cu", "_general.cu")]
_SMALL = "bn_chain argmax gelu_ltz loss_chain rmsnorm_nt layernorm_nt ts wgrad embed silu_poly exp recip_np2".split()
_SMALL += "pini_mul relu ltz invsqrt_chain aes_rng rope".split()

# name, sources, needs the headers of CUTLASS, only for the H100
KERNELS = [
    ("bmm_tc_cuda", ["bmm_tc_wrapper.cpp", *_GEMM, "bmm_tc_pipeline.cu", "gemm_bmm_dispatch.cu"], True, False),
    ("gemm_int", ["gemm_int_wrapper.cpp", *_GEMM, "gemm_int.cu"], True, False),
    ("softmax_cuda", ["softmax_cuda_wrapper.cpp", *_SOFTMAX], False, False),
    ("gemm_wgmma_cuda", ["gemm_s8limb_wgmma_wrapper.cpp", *_WGMMA], True, True),
    ("nonllm_tc_cuda", ["nonllm_tc_wrapper.cpp", *_NONLLM], True, True),
    ("amax_cuda", ["amax_cuda_wrapper.cpp", "amax_cuda.cu"], False, False),
    ("bmm_pini_cuda", ["bmm_pini_cuda_wrapper.cpp", "bmm_pini_direct.cu"], False, False),
    ("bmm_tc_wgmma_packed_cuda", _PACKED, True, True),
    ("llm_sw_tc_cuda", ["llm_sw_tc_wrapper.cpp", "llm_sw_pv_kouter.cu", "llm_sw_attn_opt.cu"], True, True),
    ("prior_gemm_cuda", ["prior_gemm_wrapper.cpp", "prior_gemm.cu"], False, True),
    ("prior_trunc_cuda", ["prior_trunc_wrapper.cpp", "prior_trunc.cu"], False, True),
    ("conv2d_int", ["conv2d_int_wrapper.cpp", "conv2d_int.cu", "conv2d_direct.cu"], True, False),
    ("dlin_tc_cuda", ["dlin_tc_wrapper.cpp", "dlin_tc.cu"], False, False),
    ("bmm_tc_dec_cuda", ["bmm_tc_dec_wrapper.cpp", "bmm_tc_dec.cu"], False, True),
    *((f"{m}_cuda", [f"{m}_cuda_wrapper.cpp", f"{m}_cuda.cu"], False, False) for m in _SMALL),
]

# modules without marks for the instructions of Carnevale-HW (hw/sim/xform/README.md)
UNMARKED = {"bmm_tc_cuda", "bmm_pini_cuda", "bmm_tc_wgmma_packed_cuda"}
UNMARKED |= {"prior_gemm_cuda", "prior_trunc_cuda", "conv2d_int"}

# bmm_tc_cuda compiles the sources of gemm_int for a product of two shared operands
NVCC_FLAGS = {"bmm_tc_cuda": ["-DMASKEDML_MASKED_BMM"]}

# libraries of tuned_sw/ and their generator (1: Philox, 2: ChaCha20)
TUNED = {"tsw_sk_lv2_nt128_wgs2_chacha": 2, "tsw_sk_lv2_nt128_wgs2_philox": 1}


def names(arch):
    """What scripts/build_kernels.sh compiles for a GPU"""
    h100 = arch == "90"
    return [k[0] for k in KERNELS if h100 or not k[3]] + (list(TUNED) if h100 else [])
