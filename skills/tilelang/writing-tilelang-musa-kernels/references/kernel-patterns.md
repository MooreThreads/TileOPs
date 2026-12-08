## TileLang MUSA kernel patterns

Use this file when writing or refactoring TileLang kernels in `musa_tests/` or related repo code.

## Core authoring pattern

Typical structure:

```python
import tilelang
import tilelang.language as T

@tilelang.jit(target="musa")
def kernel_builder(...):
    @T.prim_func
    def main(...):
        with T.Kernel(...) as (...):
            ...
    return main
```

Default rules:

- keep one canonical kernel builder unless the algorithm is genuinely different
- keep indexing helpers and layout mapping outside the hot loop when possible
- if the kernel has a PyTorch reference, keep it close to the test entry

## Launch design

The first performance question is usually whether the launch exposes the right parallelism.

Prefer:

- launch dimensions that match independent logical work
- small serial inner loops

Avoid:

- using one kernel block to serialize many independent blocks or heads
- hiding a parallel axis inside `for` loops when it can be represented in `T.Kernel(...)`

Example pattern from this repo:

- move `block_idx` into `T.Kernel(..., num_blocks, ...)` rather than iterating it inside the kernel body

## Layout handling with `StridedTensor`

When the same kernel must support BHND and BNHD, prefer one logical view backed by `T.StridedTensor`.

Recommended approach:

- flatten to `(B, H * N, D)` or another shared logical space
- pass explicit stride interpretation
- centralize the mapping from logical index to physical layout

For the common mapping described in this repo:

- BHND: `head_stride_m = N`, `seq_stride_m = 1`
- BNHD: `head_stride_m = 1`, `seq_stride_m = H`

Do not fork the whole kernel for layout alone unless the memory path truly differs.

## Shared memory and swizzle

Shared-memory layout is part of kernel design.

- `T.use_swizzle(...)` is often a structural choice, not a last-mile tweak
- SQMMA kernels may require a specific shared-memory layout to be both legal and fast
- if a kernel writes and rereads tiles from shared memory, always question bank conflict

Repo anchors:

- `tilelang/primitives/gemm/gemm_mma.py`
- `src/layout/gemm_layouts.cc`
- `musa_tests/benchmark/test_tme_mma_perf.py`

## `T.gemm` usage

When a kernel is mostly tiled GEMM:

- keep the load, accumulate, and writeback structure obvious
- prefer one clear accumulation buffer such as `C_local`
- use explicit transpose policy or warp policy rather than relying on hidden convention

If the kernel relies on tensor-core lowering:

- validate shape legality first
- then validate layout
- then benchmark thread count or stage count

## Reduction guidance

Before changing reduction math, inspect whether the kernel is launch-limited or synchronization-limited.

Good reduction changes:

- reduce serialization
- preserve correctness reference clarity
- do not add shape-specific deadlock risk

Bad reduction changes:

- pass tiny tests but hang at realistic sizes
- add barrier complexity without measured benefit
