// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 by FlashInfer team.

#ifndef FLASHINFER_PPU_CCCL_COMPAT_CUH_
#define FLASHINFER_PPU_CCCL_COMPAT_CUH_

#if defined(FLASHINFER_PPU_BUILD)
#include <cuda/std/__cccl/dialect.h>

// PPU hgcc reports CUDA 13 but does not support static call operators.
#undef _CCCL_HAS_STATIC_CALL_OPERATOR
#define _CCCL_HAS_STATIC_CALL_OPERATOR() 0
#undef _CCCL_STATIC_CALL_OPERATOR
#define _CCCL_STATIC_CALL_OPERATOR(...) operator()(__VA_ARGS__) const
#endif

#endif
