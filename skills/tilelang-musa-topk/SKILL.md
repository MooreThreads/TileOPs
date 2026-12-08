---
name: tilelang-musa-topk
description: Optimize and benchmark DeepSeek V4 MUSA topk kernels implemented with TileLang. Use when working on `topk_transform_512_musa`, TileLang MUSA warp primitives, graph-safe torch fallback replacement, MUSA codegen audits, or benchmark-driven topk kernel dispatch decisions.
---

# TileLang MUSA Topk

## Workflow

1. Ground the shape first. For DeepSeek V4 long-context topk512, use `rows=16`, `seq_len=262208`, `topk=512`, `page_size=64`. Do not confuse model batch with `scores.shape[0]`.
1. Do not write throwaway kernels that are merely "able to run" but knowingly use a poor structure. Before implementing, inspect the best available reference path (TileKernels, mate/NV, existing SGLang kernel, or generated MUSA code) and choose a defensible structure.
1. Keep new kernels env-gated until benchmark proves an advantage. Do not switch default dispatch from a speculative experiment.
1. Compare against `select_pc`, not only torch. The current best TileLang baseline is the pass-config select path.
1. Run correctness against the torch reference before trusting any timing.
1. Use codegen audit for every variant and record lines, loops, syncs, atomics, and warp intrinsics.

## Current Conclusions

- Short/prefill `rows2048_s64_k512` already beats torch through the sequential TileLang path.
- Exact TileLang long `rows16_s262208_k512` is still slower than torch; optimization should focus there if exact semantics are required.
- The NV/mate-compatible approximate long path can be much faster: `tie_capacity=8192, threads=1024` measured about `0.313 ms` vs mate `.mu` about `0.480 ms` and torch about `1.26 ms` on the real long shape.
- `select_pc` reduced sync count and is the best current TileLang long-path baseline.
- Split histogram, chunk merge, direct-copy refine, warp-aggregated histogram, and exact split-radix prototypes were correct or partially correct experiments but did not beat `select_pc` for exact semantics.
- `__match_any_sync + popcount` is valid TileLang/MUSA syntax through `T.call_extern`, but it regressed topk histogram on the real distribution.
- `TL_DISABLE_THREAD_STORAGE_SYNC=True` disables TileLang's automatic thread-storage sync pass; remaining syncs in the mate-compatible kernel are explicit `T.sync_threads()`.

## TileLang MUSA Patterns

For SGLang/DeepSeek V4 integration policy, exact/non-exact dispatch rules, clean-run criteria, and broader kernel replacement workflow, also read [references/sglang-deepseek-v4-workflow.md](references/sglang-deepseek-v4-workflow.md).

Read [references/topk.md](references/topk.md) before editing topk kernels. It contains:

- Supported warp primitive syntax.
- Safe `match_any` usage constraints.
- Lessons from porting the mate/NV topk path into TileLang.
- Topk benchmark commands and shape mapping.
- Known failed paths and why they should not be repeated.
- Recommended next experiments.

## Guardrails

- If a first implementation is not expected to be competitive, stop and redesign before coding. Prototypes are acceptable only when they answer a concrete unknown that cannot be resolved from references or codegen inspection.
- Keep graph-safety: torch fallback must not be used during MUSA graph capture.
- Keep exact topk semantics unless the user explicitly accepts approximation.
- Do not use `.item()`, `.cpu()`, or host sync in graph-enabled MUSA paths.
- Preserve existing lru-cache on TileLang kernel factories.
- Update benchmark markdown when adding or rejecting an optimization path.
