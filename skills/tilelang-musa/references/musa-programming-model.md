## MUSA programming model notes for TileLang MUSA work

Use this file when the task involves launch semantics, streams, memory movement, synchronization, or host-device coordination.

Primary source files used for this summary:

- `2.2 MUSA 编程模型概述/2.2.1 内核函数.md`
- `2.2 MUSA 编程模型概述/2.2.4 内存管理.md`
- `2.2 MUSA 编程模型概述/2.2.5 任务类型与同步方式.md`
- `5. MUSA编程基础/任务流管理.md`

## Kernel launch model

- MUSA kernel functions use `__global__` and launch with `<<<grid, block, shared_mem, stream>>>`.
- `gridDim * blockDim` defines total thread count.
- Dynamic shared memory is part of the launch configuration.
- Stream choice affects ordering and overlap.

TileLang mapping:

- `with T.Kernel(...) as ...:` defines launch-space structure on the TileLang side.
- If performance is poor, inspect whether a logical dimension is serialized inside the kernel body instead of exposed in `T.Kernel(...)`.

## Task categories

At the runtime level, most work falls into:

- kernel launch
- memory allocation and free
- memory copy or memset
- event and stream synchronization

When debugging a failure, identify which category is wrong before editing kernel math.

## Memory model

- Registers are private per thread.
- Local memory is per-thread backing storage when data spills or needs a local addressable space.
- Shared memory is visible within a block and is the main on-chip collaboration space.
- Global memory is visible device-wide.
- Constant and texture memory are specialized read-mostly spaces.

Optimization implications:

- If the kernel is bandwidth-bound, prioritize reducing global-memory traffic and improving access structure.
- If registers spill, performance can collapse even when arithmetic is unchanged.
- Shared-memory use is beneficial only if reuse or synchronization benefit outweighs occupancy and bank-conflict cost.

## Streams

- Operations in one stream are ordered.
- Different streams may overlap.
- Default stream behavior can unintentionally serialize work.
- `musaMemcpyAsync` and kernel launches can overlap if the data path and synchronization are set up correctly.

Practical rules:

- Prefer explicit streams in host-side benchmarks or integration code.
- Avoid `musaDeviceSynchronize()` in hot paths unless measuring or isolating failures.
- Use events for timing and dependency edges instead of broad device-wide sync when possible.

## Synchronization scopes

Host-side:

- `musaStreamSynchronize(stream)`
- `musaEventSynchronize(event)`
- `musaDeviceSynchronize()`

Device-side:

- block-wide sync via `__syncthreads()`
- finer-grained sync via cooperative groups when supported
- async barrier for pipeline-style producer-consumer coordination

TileLang implications:

- If the kernel uses only one producer-consumer stage, simpler synchronization may be more robust than a deep barrier graph.
- If a pipeline spans multiple stages, name and separate barrier responsibilities clearly.

## Overlap and double buffering

The source notes emphasize overlapping transfer and compute through streams and chunking.

Repo implications:

- In host benchmark code, do not insert unnecessary sync points between copies and kernel launches.
- In kernel code, the analogous principle is software pipelining: overlap load, transform, and compute across stages.

## Common failure patterns

- Wrong launch shape: numerically correct on tiny shapes, wrong or slow on real ones.
- Over-synchronization: correctness holds but performance collapses.
- Hidden default-stream usage: expected overlap never happens.
- Shared-memory overuse: occupancy loss outweighs reuse benefit.
- Device-wide sync in a benchmark path: timing becomes misleading.

## What to inspect in this repo

- `tilelang/language/`
- `tilelang/jit/`
- `tilelang/engine/`
- `tilelang/transform/__init__.py`
- `musa_tests/basic/`
- `musa_tests/benchmark/`
- `musa_tests/python/jit/`
