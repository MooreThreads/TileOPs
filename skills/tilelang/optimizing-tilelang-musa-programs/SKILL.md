---
name: optimizing-tilelang-musa-programs
description: Optimize correct TileLang MUSA kernels. Use when improving latency, TFLOPS, bandwidth, tile sizes, `block_M/N/K`, `num_stages`, thread count, launch shape, swizzle, vectorized load/store, SQMMA, TME, barrier pipelines, warp specialization, quant store paths, cache locality, occupancy, or when porting CUDA TileLang optimizations to MUSA.
---

# Optimizing TileLang MUSA Programs

## Prerequisites

1. Correctness is verified.
1. A baseline measurement exists.
1. The bottleneck has a hypothesis backed by benchmark or profiler evidence.
1. The generated MUSA path is known when using SQMMA, TME, barriers, or vectorization.

## Read Path

- Generic optimization workflow and checklist: `references/optimization-checklist.md`
- MUSA performance model: `references/musa-performance-debugging.md`
- SQMMA/TME/barrier pipelines: `references/kernel-pipeline-patterns.md`
- Autotuning TODO: `references/autotuning-guide.md`
- Generated-code audit TODO: `references/generated-code-audit.md`
- TileLang env vars for MUSA source/ASM dumps, replacement flows, autotune controls, cache behavior, and compile flags: `references/env-usage.md`
- SGLang/DeepSeek V4 hot-path anti-patterns, pass configs, INT64 address rules, and domain optimization notes: `references/sglang-deepseek-v4-workflow.md`

## Change-One-Thing Method

1. Measure baseline.
1. Change one parameter or one structural feature.
1. Re-run correctness.
1. Re-measure.
1. Keep the change only if it improves the real target shape.
1. Record the result in a table.

## Common Levers

- Launch shape: expose independent axes in `T.Kernel(...)`.
- Tile sizes: improve arithmetic intensity but watch shared memory and registers.
- `block_K`: increase only when memory, SQMMA layout, and pipeline legality hold.
- `num_stages`: start with 2; deeper stages need measured overlap and correct barriers.
- Threads: test 128 versus 256; do not chase occupancy blindly.
- Swizzle: use only when the consuming path and cache/locality model justify it.
- TME/SQMMA: inspect that the intended path is actually generated.
- Vectorized stores: verify generated code; logical contiguity alone is not enough.
- Fusion: fuse epilogues when it removes global traffic without changing reference semantics.

## Results Table Template

```text
| Config | Correct | Latency ms | TFLOPS/GB/s | Notes |
|---|---|---:|---:|---|
| baseline | yes | ... | ... | ... |
| change block_K=64 | yes/no | ... | ... | ... |
```

## Done Criteria

- Correctness is validated on the intended MUSA environment before performance claims.
- The source of truth and comparator are named.
- Shape, dtype, layout, warmup/rep, timing backend, and environment are recorded for benchmarks.
- Generated MUSA code is inspected when a claim depends on SQMMA, TME, barriers, warp intrinsics, or vectorized memory.
- Missing reference material is called out explicitly instead of guessed.
