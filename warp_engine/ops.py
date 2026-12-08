"""JIT/AOT loader for `warp_kernels.cu` CUDA C++ extension."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import torch
from torch.utils.cpp_extension import load

_EXT_CACHE: Any = None


def load_warp_ext(verbose: bool = False) -> Any:
    """Compile (once, cached on disk) and load the native CUDA C++ warp_kernels extension."""
    global _EXT_CACHE
    if _EXT_CACHE is not None:
        return _EXT_CACHE

    csrc = Path(__file__).resolve().parent / "csrc"
    build_dir = Path(__file__).resolve().parent / "build"
    build_dir.mkdir(parents=True, exist_ok=True)

    # sccache breaks nvcc fatbinary generation on CUDA 12.8+ (signal 1 on .cubin); bypass compiler wrapper by default.
    os.environ.setdefault("TORCH_NO_COMPILER_WRAPPER", "1")
    # Detect GPU arch (default to native GPU)
    if "TORCH_CUDA_ARCH_LIST" not in os.environ and torch.cuda.is_available():
        major, minor = torch.cuda.get_device_capability(0)
        os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}"

    extra_cuda_cflags = [
        "-O3",
        "--use_fast_math",
        "-lineinfo",
        "--expt-relaxed-constexpr",
    ]
    _EXT_CACHE = load(
        name="warp_kernels_ext",
        sources=[str(csrc / "warp_bindings.cpp"), str(csrc / "warp_kernels.cu")],
        build_directory=str(build_dir),
        extra_cuda_cflags=extra_cuda_cflags,
        extra_cflags=["-O3"],
        verbose=verbose,
    )
    return _EXT_CACHE
