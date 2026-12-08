## MUSA architecture notes for TileLang MUSA work

This file is a curated summary of the material in `~/workspace/gpu-musa` that matters most for `tilelang_musa` development. Use it when a task depends on MUSA hardware behavior rather than pure TileLang syntax.

Primary source files used for this summary:

- `2.1 MUSA 硬件架构介绍/2.1.3 MUSA processor核心架构_MP简述.md`
- `2.1 MUSA 硬件架构介绍/2.1.4 存储系统概述.md`
- `2.1 MUSA 硬件架构介绍/2.1.5 张量核心架构.md`

## Mental model

- One kernel launch is partitioned into thread blocks.
- A thread block runs on one MP. Do not assume a block can span MPs.
- An MP is the scheduling and resource ownership unit. MPEs are sub-units inside an MP.
- The MUSA memory path is hierarchical: registers -> shared memory or L1 -> L2 -> L3 -> device memory. PCIe host memory is much slower and should not be on the hot path.

## MP and MPE details that matter in practice

- An MP contains four MPEs plus shared resources such as scheduler, LSU, tensor engine, and shared memory.
- The `gpu-musa` notes describe one MP as having 128 FP32 SIMT cores, 64 INT32 SIMT cores, one tensor engine, 32 LSU lanes, about 512 KB vector register file, and about 192 KB shared memory on the described architecture.
- Warp scheduling and instruction issue happen per MPE; block-level resource limits happen at MP scope.

Implications for TileLang work:

- Occupancy is limited by registers, shared memory, and barrier usage, not just thread count.
- If a kernel shape increases tile sizes, verify whether the extra shared memory or register footprint is acceptable before assuming larger tiles are faster.
- When a TileLang kernel uses many software-pipeline buffers, barriers, or large fragments, assume occupancy may drop sharply.

## Memory hierarchy guidance

- Registers are fastest and private per thread.
- Shared memory is MP-local and low latency; bank behavior matters.
- L1, L2, and L3 progressively trade latency for capacity and sharing scope.
- Device memory is large but expensive relative to on-chip storage.
- MTLink is for fast inter-GPU communication; PCIe is mainly for host-device transfer.

Practical guidance:

- Prefer reuse from registers or shared memory whenever data can be tiled.
- Treat global-memory bandwidth as precious. Coalescing and vectorization are first-order issues.
- Shared-memory bank conflict is a real performance limiter. Padding can fix it, but swizzle is the preferred long-term answer when supported by the kernel path.

## S5000 cache guidance for kernel tuning

Known capacity information and observed effective knees should be treated separately.

Known nominal cache information for S5000:

- a small near-core cache level is visible to latency-sensitive microbenchmarks at about `64 KB`
- a mid-level cache is visible around `1.5 MB ~ 2 MB`
- the shared last-level cache `L3` is `60 MB`

Microbenchmark interpretation rule:

- pointer-chase or similar latency tests reveal effective capacity knees, not exact architectural constants
- a knee usually appears slightly after the nominal size because of replacement policy, set conflict, line size, address mapping, and benchmark overhead

Observed pointer-chase knees from `musa_tests/bandwidth/benchmark_tilelang_cache.py` on this repo setup:

- first visible knee: between `64 KB` and `96 KB`
- second visible knee: between `1.5 MB` and `2 MB`
- third visible knee: around the `60 MB` L3 region; practical degradation started after `64 MB` and became clear by `96 MB`

How to use this in optimization work:

- if a reused working set can stay under the first knee, treat it as near-core-cache friendly
- if it spills past `64 KB` but stays under about `1.5 MB`, expect a moderate latency increase but still on-chip reuse
- if it stays below the `60 MB` L3 scale, CTA ordering and inter-CTA locality can still matter a lot
- once the effective working set clearly exceeds the L3 region, prioritize reducing traffic volume, not just improving locality

## CTA ordering and swizzle from a cache-hierarchy view

For TileLang GEMM and other tiled kernels, `T.use_swizzle(panel_size=..., order=...)` should be understood as a block-ordering optimization, not just a shared-memory layout choice.

Practical meaning on S5000:

- swizzle changes which neighboring CTAs run close together in time
- that changes whether A or B tiles are reused while they are still hot in the cache hierarchy
- on S5000 this affects not just L2 behavior but the whole visible cache chain up to the `60 MB` L3

Rule of thumb:

- `order='col'` tends to help reuse of B-side tiles across CTAs with the same `bx`
- `order='row'` tends to help reuse of A-side tiles across CTAs with the same `by`
- `panel_size` controls how large the local CTA cluster is; tune it with cache knees in mind instead of treating it as a magic constant

Kernel-tuning implications:

- for large GEMM, swizzle can be worthwhile even when shared-memory tiling is already correct, because it targets inter-CTA cache reuse
- if a kernel's per-panel reused tile footprint is comfortably below the L3-scale working-set limit, swizzle is more likely to help
- if the panel working set obviously exceeds the L3 region, swizzle may still help somewhat, but traffic reduction and tile-shape changes usually dominate

## TME

TME is the tensor memory engine for bulk tensor movement between global memory and shared memory.

Key points:

- Supports up to 5D descriptors.
- Supports TILE mode and IM2COL mode.
- Handles address generation and bounds handling in hardware, reducing software-side address arithmetic.
- Can place data in swizzled shared-memory layouts to reduce bank conflict.

TileLang MUSA implications:

- If a kernel is dominated by tensor movement into shared memory, look for an existing TME path before hand-writing many scalar or vector loads.
- TME is a natural fit for staged GEMM or attention pipelines that repeatedly feed shared memory.
- Descriptor or layout mistakes can look like numeric bugs but are often layout or swizzle mismatches.

## Swizzle

- Swizzle changes how data is laid out in shared memory so accesses from multiple rows map to different banks.
- In the source notes, swizzle is controlled by parameters like `SG`, `SS`, and `SL`.

TileLang MUSA implications:

- If a kernel reads matrix tiles from shared memory and scales poorly, inspect swizzle before tuning arithmetic.
- Keep the layout choice explicit and centralized. Hidden swizzle assumptions are hard to debug.
- When comparing to CUDA or another backend, do not assume the same shared-memory layout policy applies.
- Distinguish shared-memory swizzle from CTA-order swizzle. They optimize different levels of the memory system.

## TCE, WMMA, SQMMA

TCE is the tensor compute engine.

- WMMA is warp-level MMA. Inputs are primarily register based.
- SQMMA uses a four-warp squad, sharing data across MPEs and reducing register-bandwidth pressure.
- For SQMMA, shared-memory descriptors and layout are part of correctness, not just performance.

TileLang MUSA implications:

- If a kernel is intended for MP31 tensor-core throughput, check whether it is on the SQMMA path or a fallback path.
- SQMMA shapes are constrained. When changing tile sizes, validate legality before spending time on tuning.
- A shared-memory layout that is harmless for SIMT code can be invalid or slow for SQMMA code.

## Async barrier

MUSA async barrier separates `arrive` from `wait`.

- `arrive` can be issued earlier by producers.
- `wait` blocks consumers until the expected arrivals or transactions complete.
- Barrier state may also track TME transaction progress.

TileLang MUSA implications:

- Barrier bugs often appear as deadlocks, silent hangs, or partial numeric corruption.
- For pipelined kernels, reason in terms of producer-consumer ownership of each shared-memory stage.
- Check three things first when debugging:
  1. barrier initialization and expected participant count
  1. parity or phase-bit progression
  1. whether `arrive` is tied to launch of async work or actual data availability

## What to inspect in this repo

After reading this file, inspect the matching repo code:

- `src/tl_templates/musa/barrier.h`
- `src/tl_templates/musa/gemm_mp31.h`
- `src/tl_templates/musa/gemm_mma.h`
- `src/layout/gemm_layouts.cc`
- `musa_tests/basic/`
- `musa_tests/ldsm_sqmma/`
- `musa_tests/tme_sqmma/`
- `musa_tests/new_features/test_tme_copy_barrier.py`
- `musa_tests/bandwidth/`
