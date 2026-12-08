## MUSA performance and debugging notes for TileLang MUSA work

Use this file for optimization, profiling, and low-level debugging.

Primary source files used for this summary:

- `9. MUSA性能优化/9.1 体系结构的量化研究方法与Roofline模型.md`
- `9. MUSA性能优化/9.2.1-9.2.4.md`
- `9. MUSA性能优化/9.2.5 减少warp divergence.md`
- `9. MUSA性能优化/9.2.6 指令级并行.md`
- `9. MUSA性能优化/9.2.7 warp specialization.md`
- `11. MUSA性能分析工具（Moore Perf）/11.1 Moore Perf Tools.md`
- `11. MUSA性能分析工具（Moore Perf）/11.3 Moore Perf Compute.md`
- `6. MUSA 调试/MUSA-GDB.md`

## Start with a bottleneck model

Do not optimize blindly. Classify the kernel first:

- memory-bandwidth bound
- compute bound
- latency bound
- synchronization or launch-structure bound

Use Roofline as the first mental model:

- low arithmetic intensity tends toward memory-bandwidth limits
- high arithmetic intensity tends toward compute limits
- improving occupancy alone is not always useful if the kernel is already compute-bound

## Core kernel heuristics

### Occupancy

- Higher occupancy helps hide latency and increase memory concurrency.
- Lower occupancy can still be fine for compute-heavy kernels with strong instruction-level parallelism.
- Never chase occupancy blindly if it requires shrinking tiles enough to destroy arithmetic intensity.

### Coalescing

- Continuous per-thread access that packs into aligned 128B transactions is the goal.
- Bad thread-to-data mapping can waste most of each transaction.

### Vectorized memory access

- Vectorized load/store reduces instruction count even when transaction count is unchanged.
- This matters when LSU throughput, not just memory bandwidth, is limiting progress.

### Shared-memory bank conflict

- Bank conflict serializes accesses that should be parallel.
- Padding can help, but swizzle is usually the better structural fix.

### Warp divergence

- Divergent branches serialize paths within a warp.
- Prefer uniform work assignment or predicated expressions when practical.
- In reductions, iteration order and control structure can change divergence a lot without changing math.

### Instruction-level parallelism

- Hide long-latency dependencies by interleaving unrelated instructions.
- For tiled kernels, try to keep load, transform, and compute overlapped rather than tightly serialized.

### Warp specialization

- Split warp roles into producer, consumer, or scheduler-style responsibilities when the kernel justifies it.
- This works best when combined with TME and async barrier.
- It is easy to overcomplicate. Keep it only if profiling proves the overlap benefit.

## Moore Perf workflow

Use Moore Perf for top-down triage:

1. Run the real workload or a focused reproducer.
1. Inspect high-level throughput first.
1. Use Roofline and throughput views to determine whether to attack memory, compute, or control overhead.
1. Filter to the relevant kernel instead of inspecting the entire application blindly.

Working rules:

- Start with one kernel name if the app launches many kernels.
- Compare before and after changes using the same shape and data type.
- If SOL throughput is already high in one dimension, look elsewhere for wins.

## musa-gdb workflow

Use `musa-gdb` only after the issue is reduced to a small reproducible case.

Setup requirements from the source notes:

- build with `-g -gD` for host and device debug info
- set pending breakpoints if the device code is not loaded yet
- inspect current focus and switch focus with `musa ...` commands

Practical debugging guidance:

- When a device breakpoint hits, confirm which thread or lane triggered it.
- Disable noisy breakpoints after the first useful hit if many threads keep re-hitting them.
- Use `info musa threads` to understand which execution context is stopped.
- Print device variables and builtins directly when narrowing index or data-path bugs.

## Review checklist for optimization work

- Is the launch structure exposing parallelism or hiding it in serial loops?
- Is the kernel actually on the expected SQMMA or TME path?
- Is shared-memory layout aligned with the intended access pattern?
- Are barriers doing useful overlap work or only adding synchronization?
- Is register pressure undoing an occupancy gain or a tile-size change?
- Did the benchmark use the same shape, dtype, and synchronization policy before and after?

## What to inspect in this repo

- `musa_tests/benchmark/`
- `musa_tests/basic/warp_specialize_copy_0_gemm_1.py`
- `musa_tests/basic/addk_tme.py`
- `musa_tests/basic/sqmma_trans_b.py`
- `musa_tests/flash_attention/`
- `musa_tests/linear_attention/`
- `src/tl_templates/musa/barrier.h`
- `src/tl_templates/musa/gemm_mp31.h`
