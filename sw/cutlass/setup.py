"""setup.py MODULE ARCH: compile one CUDA module (called by scripts/build_kernels.sh)"""

import ctypes
import os
import subprocess
import sys
import sysconfig

from setuptools import setup
from torch.utils.cpp_extension import CUDA_HOME, BuildExtension, CppExtension, CUDAExtension

from kernels import KERNELS, NVCC_FLAGS, TUNED, UNMARKED

OPTIONS = "maskedml_knobs"  # the table of options, which all modules share
CUTLASS = os.environ.get("CUTLASS_PATH", "../third_party/cutlass") + "/include"
H100 = "-gencode=arch=compute_90a,code=sm_90a"


def extension(name, arch):
    if name == OPTIONS:
        return CppExtension(name, ["maskedml_knobs_module.cpp", "maskedml_knobs.cpp"])
    _, sources, cutlass, h100 = next(k for k in KERNELS if k[0] == name)
    # Kernels with marks for the instructions of Carnevale-HW, for the instruction traces
    marked = name not in UNMARKED
    lowering = marked and os.environ.get("MASKEDML_ENABLE_HW_LOWERING") == "1"
    fifo = lowering or (marked and os.environ.get("MASKEDML_ENABLE_HWFIFO") == "1")
    variant = os.environ.get("MASKEDML_TRUNC_VARIANT", "0")
    build_out = os.environ.get("MASKEDML_BUILD_OUT", "")
    flags = ["-DMASKEDML_ENABLE_HWFIFO=1"] * fifo + ["-DMASKEDML_ENABLE_HW_LOWERING=1"] * lowering
    if variant != "0":
        flags.append(f"-DMASKEDML_TRUNC_VARIANT={variant}")
    nvcc = [*flags, *["-lineinfo"] * lowering, *NVCC_FLAGS.get(name, [])]
    nvcc += [H100] if h100 else [f"-gencode=arch=compute_{arch},code={kind}_{arch}" for kind in ("sm", "compute")]
    if arch == "90" and not lowering:
        nvcc += ["--split-compile", "4"]
    rpath = os.path.relpath(".", build_out) if build_out else "."
    rpath = "$ORIGIN" if rpath == "." else f"$ORIGIN/{rpath}"
    link = ["-L.", f"-l:{OPTIONS}{sysconfig.get_config_var('EXT_SUFFIX')}", f"-Wl,-rpath,{rpath}"]
    compile_args = {"cxx": ["-Ofast", *flags], "nvcc": nvcc}
    return CUDAExtension(
        name, sources, include_dirs=[CUTLASS] * cutlass, extra_compile_args=compile_args, extra_link_args=link
    )


def tuned(name):
    variant = os.environ.get("MASKEDML_TRUNC_VARIANT", "0")
    build_out = os.environ.get("MASKEDML_BUILD_OUT", "")
    folder = os.path.join(build_out, "tuned_sw/build") if build_out else "tuned_sw/build"
    os.makedirs(folder, exist_ok=True)
    library = os.path.join(folder, f"lib{name}.so")
    options = ["-O3", "-std=c++17", "--expt-relaxed-constexpr", "--expt-extended-lambda", H100, "-I.", f"-I{CUTLASS}"]
    if variant != "0":
        options.append(f"-DMASKEDML_TRUNC_VARIANT={variant}")
    options += [
        "-shared",
        "-Xcompiler=-fPIC",
        "-Xlinker=-Bsymbolic",
        "--cudart=shared",
        f"-DTSW_RNG_KIND={TUNED[name]}",
    ]
    subprocess.run([f"{CUDA_HOME}/bin/nvcc", *options, "tuned_sw/tsw_wgmma_splitk.cu", "-o", library], check=True)
    ctypes.CDLL(library)


if __name__ == "__main__":
    name, arch = sys.argv[1:]
    if name in TUNED:
        tuned(name)
    else:
        variant = os.environ.get("MASKEDML_TRUNC_VARIANT", "0")
        build_out = os.environ.get("MASKEDML_BUILD_OUT", "")
        build_base = f"build/v{variant}/{name}" if variant != "0" else f"build/{name}"
        if build_out:
            os.makedirs(build_out, exist_ok=True)
            script_args = ["build_ext", f"--build-lib={build_out}"]
        else:
            script_args = ["build_ext", "--inplace"]
        command = dict(cmdclass={"build_ext": BuildExtension}, script_args=script_args)
        setup(
            name=name,
            ext_modules=[extension(name, arch)],
            options={"build": {"build_base": build_base}},
            **command,
        )
        if not build_out:
            __import__(name)
