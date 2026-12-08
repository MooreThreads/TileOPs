---
name: writing-tilelang-musa-kernels
description: Write TileLang kernels for MUSA from scratch or by adapting existing CUDA/TileLang patterns. Use when creating a new TileLang MUSA operator, writing `@tilelang.jit(target="musa")`, `T.prim_func`, `T.Kernel`, `T.Tensor`, `T.copy`, `T.alloc_shared`, `T.alloc_fragment`, `T.gemm`, `T.Pipelined`, `T.Parallel`, swizzle, SQMMA/TME kernels, quant kernels, attention kernels, or porting GEMM, elementwise, reduction, softmax, normalization, or fused operators to MUSA.
---

# Writing TileLang MUSA Kernels

## Pre-flight Checklist

1. Identify shapes, dtypes, layout, invalid-index behavior, and output conventions.
1. Write or locate the PyTorch/local reference first.
1. Search the repo for the closest MUSA example before porting a CUDA pattern.
1. Choose a conservative kernel pattern and validate a tiny shape before adding pipeline complexity.
1. Use `@tilelang.jit(target="musa")` unless an existing local path deliberately relies on target inference.

## Read Path

- Core MUSA kernel patterns: `references/kernel-patterns.md`
- SQMMA/TME/barrier/swizzle pipelines: `references/kernel-pipeline-patterns.md`
- Kernel/test locations: `references/kernel-repo-map.md`
- Backend/template anchors: `references/tilelang-musa-repo-map.md`
- Templates still to be filled: `references/kernel-templates.md`
- SGLang/DeepSeek V4 no-fallback replacement, StridedTensor/dynamic-stride, and CUDA/JIT contract guidance: `references/sglang-deepseek-v4-workflow.md`

## Minimal GEMM Skeleton

```python
import tilelang
import tilelang.language as T


@tilelang.jit(target="musa", out_idx=[-1])
def matmul_musa(
    M,
    N,
    K,
    block_M=128,
    block_N=128,
    block_K=32,
    dtype=T.float16,
    accum_dtype=T.float32,
):
    @T.prim_func
    def kernel(
        A: T.Tensor((M, K), dtype),
        B: T.Tensor((K, N), dtype),
        C: T.Tensor((M, N), dtype),
    ):
        with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=128) as (
            bx,
            by,
        ):
            A_shared = T.alloc_shared((block_M, block_K), dtype)
            B_shared = T.alloc_shared((block_K, block_N), dtype)
            C_local = T.alloc_fragment((block_M, block_N), accum_dtype)
            T.clear(C_local)
            for ko in T.Pipelined(T.ceildiv(K, block_K), num_stages=2):
                T.copy(A[by * block_M, ko * block_K], A_shared)
                T.copy(B[ko * block_K, bx * block_N], B_shared)
                T.gemm(A_shared, B_shared, C_local)
            T.copy(C_local, C[by * block_M, bx * block_N])

    return kernel
```

## Authoring Rules

- Expose independent axes in `T.Kernel(...)`; do not serialize obvious block/head dimensions inside a CTA.
- Prefer logical indexing helpers or `T.StridedTensor` for BHND/BNHD instead of duplicating whole kernels.
- Treat shared-memory swizzle and SQMMA/TME descriptors as part of correctness when tensor-core paths consume the data.
- Split packed/quantized kernels into byte layout parsing, scale/dequant math, and store mapping.
- Keep the first version simple; add TME, deeper stages, warp specialization, or custom barriers only after the simple path is correct.

## Done Criteria

- Correctness is validated on the intended MUSA environment before performance claims.
- The source of truth and comparator are named.
- Shape, dtype, layout, warmup/rep, timing backend, and environment are recorded for benchmarks.
- Generated MUSA code is inspected when a claim depends on SQMMA, TME, barriers, warp intrinsics, or vectorized memory.
- Missing reference material is called out explicitly instead of guessed.
