---
name: tilelang-musa
description: General TileLang MUSA suite entry point. Use for broad or ambiguous TileLang MUSA work, repo orientation, MUSA architecture or programming-model questions, and for deciding whether to use the writing, debugging, profiling, optimizing, testing-fwd-bwd, or topk-specific TileLang MUSA skills. Also trigger for `tilelang_musa`, `target="musa"`, SQMMA, TME, async barriers, Moore Perf, torch_musa, and porting CUDA TileLang patterns to MUSA.
---

# TileLang MUSA Suite

Use this as the general entry point. Prefer a narrower skill when the user's intent is specific:

- Writing kernels: `$writing-tilelang-musa-kernels`
- Debugging compile/runtime/correctness failures: `$debugging-tilelang-musa-programs`
- Profiling and measuring latency/throughput: `$profiling-tilelang-musa-programs`
- Optimizing a correct kernel: `$optimizing-tilelang-musa-programs`
- Forward/backward/autograd kernels: `$testing-tilelang-musa-fwd-bwd-kernels`
- DeepSeek V4 topk512: `$tilelang-musa-topk`

## Reference Selection

Open only the matching reference:

- MUSA architecture, MP/MPE, memory hierarchy, cache, SQMMA/TME implications: `references/musa-architecture.md`
- Runtime model, launch dimensions, streams, memory, synchronization: `references/musa-programming-model.md`
- Generic kernel authoring patterns: `references/kernel-patterns.md`
- SQMMA/TME/swizzle/barrier/warp-specialized pipeline design: `references/kernel-pipeline-patterns.md`
- Correctness, docker validation, quant workflow, benchmark order: `references/kernel-validation-workflow.md`
- Moore Perf, Roofline, low-level debugging, bottleneck triage: `references/musa-performance-debugging.md`
- Kernel/test/benchmark locations: `references/kernel-repo-map.md`
- Compiler/backend/template locations: `references/tilelang-musa-repo-map.md`
- Cross-cutting CUDA-to-MUSA workflow notes: `references/tilelang-workflows.md`
- SGLang/DeepSeek V4 kernel replacement, no-fallback, E2E, pass-config, and domain optimization notes: `references/sglang-deepseek-v4-workflow.md`
- TileLang environment variables for cache, compile/debug dumps, MUSA source/ASM replacement, autotune, and perf regression output: `references/env-usage.md`

## Suite Workflow

1. Classify the task: write, debug, profile, optimize, test fwd/bwd, topk, or repo/backend orientation.
1. Load the narrow skill and only the reference files it names.
1. Find the source of truth: local MUSA test, PyTorch reference, CUDA/FlashMLA reference, generated MUSA code, or benchmark table.
1. Make the smallest coherent change.
1. Validate correctness before performance.
1. Document missing MUSA-specific references as TODOs instead of inventing details.
