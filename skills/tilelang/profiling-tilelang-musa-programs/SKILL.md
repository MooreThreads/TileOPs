---
name: profiling-tilelang-musa-programs
description: Benchmark and profile TileLang MUSA kernels. Use when measuring latency, throughput, TFLOPS, bandwidth, comparing against PyTorch/CUDA/FlashMLA/existing MUSA baselines, using TileLang `get_profiler` or `do_bench`, running event/kineto benchmarks, using Moore Perf or Roofline, investigating occupancy, memory bandwidth, vectorization, launch overhead, or asking why a MUSA kernel is slow.
---

# Profiling TileLang MUSA Programs

## Rule 1: Correctness First

Do not profile a kernel until a focused correctness case passes against the intended reference.

## Read Path

- MUSA performance triage and Moore Perf: `references/musa-performance-debugging.md`
- Validation and benchmark workflow: `references/kernel-validation-workflow.md`
- Moore Perf guide to fill: `references/moore-perf-guide.md`
- Benchmark templates to fill: `references/benchmark-templates.md`
- TileLang env vars for cache control, compile verbosity, autotune CPU/cache controls, and perf regression JSON output: `references/env-usage.md`
- SGLang/DeepSeek V4 benchmark reporting, E2E clean-run, dispatch-vs-runtime-vs-device-body timing, and roofline/SOL guidance: `references/sglang-deepseek-v4-workflow.md`

## Basic Measurement Pattern

```python
profiler = kernel.get_profiler(tensor_supply_type=tilelang.TensorSupplyType.Normal)
profiler.assert_allclose(ref_program, rtol=1e-2, atol=1e-2)
latency_ms = profiler.do_bench(warmup=25, rep=100, return_mode="median")
```

If `get_profiler` is unsuitable, use the repo's event/kineto benchmark harness. Keep synchronization policy identical between baseline and candidate.

## Reporting Checklist

- kernel path and exact dispatch branch
- comparator: PyTorch, existing MUSA path, CUDA/FlashMLA, or previous TileLang baseline
- shape, dtype, layout, batch/head semantics
- warmup, rep, timing backend, synchronization policy
- median/min/p95 if available
- TFLOPS or bandwidth formula
- generated-code assumptions if relevant

## Bottleneck Triage

1. Use the real workload or a focused reproducer.
1. Separate compile time, first-call overhead, launch overhead, and steady-state kernel time.
1. Classify compute-bound, memory-bound, latency-bound, sync-bound, or launch-structure-bound.
1. Use Moore Perf/Roofline for top-down evidence before broad rewrites.
1. Profile one kernel at a time.

## Done Criteria

- Correctness is validated on the intended MUSA environment before performance claims.
- The source of truth and comparator are named.
- Shape, dtype, layout, warmup/rep, timing backend, and environment are recorded for benchmarks.
- Generated MUSA code is inspected when a claim depends on SQMMA, TME, barriers, warp intrinsics, or vectorized memory.
- Missing reference material is called out explicitly instead of guessed.
