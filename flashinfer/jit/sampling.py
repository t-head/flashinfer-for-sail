"""
Copyright (c) 2025 by FlashInfer team.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

  http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""

import os

from .._ppu_env import ppu_sdk_root
from . import env as jit_env
from .core import JitSpec, gen_jit_spec


def gen_sampling_module() -> JitSpec:
    cuda_cflags = []
    if "PPU_SDK" in os.environ and ppu_sdk_root() is None:
        cuda_cflags = [
            "-DFLASHINFER_PPU_BUILD=1",
            "-include",
            str(jit_env.FLASHINFER_INCLUDE_DIR / "flashinfer/ppu_cccl_compat.cuh"),
        ]
    return gen_jit_spec(
        "sampling",
        [
            jit_env.FLASHINFER_CSRC_DIR / "sampling.cu",
            jit_env.FLASHINFER_CSRC_DIR / "renorm.cu",
            jit_env.FLASHINFER_CSRC_DIR / "flashinfer_sampling_binding.cu",
        ],
        extra_cuda_cflags=cuda_cflags,
    )
