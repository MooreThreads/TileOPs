---
name: testing-tilelang-musa-fwd-bwd-kernels
description: Write and validate TileLang MUSA kernels with forward and backward passes. Use for custom autograd operators, attention forward/backward, linear attention, gradients, dQ/dK/dV, `torch.autograd.Function`, `ctx.save_for_backward`, backward preprocess kernels, `T.atomic_add`, postprocess/cast kernels, gradient mismatches, and MUSA fwd/bwd correctness or benchmark tests.
---

# Testing TileLang MUSA Forward/Backward Kernels

## Architecture Pattern

Use the CUDA skill's structure as the target organization, adapted to MUSA:

1. Forward kernel: main output plus intermediates such as `lse` or scales.
1. Backward preprocess: small reductions such as `Delta = rowsum(O * dO)`.
1. Main backward kernel: compute dQ/dK/dV or equivalent gradients.
1. Backward postprocess: cast/reformat accumulated gradients.
1. `torch.autograd.Function` wrapper: save tensors and invoke kernels safely.

## Read Path

- Validation/docker workflow: `references/kernel-validation-workflow.md`
- Fwd/bwd detailed workflow TODO: `references/fwd-bwd-workflow.md`
- Autograd testing TODO: `references/autograd-testing.md`
- Layout/atomic TODO: `references/gradient-layouts.md`
- SGLang/DeepSeek V4 runtime-shape regression backfill, no-fallback coverage, clean-run criteria, and test matrix rules: `references/sglang-deepseek-v4-workflow.md`

## Testing Rules

- Test forward outputs and auxiliary outputs independently.
- Keep reference conventions for `lse`, masks, scales, invalid rows, and causal behavior explicit.
- Use deterministic tiny cases before full-size tests.
- Use float32 accumulation for atomic gradient accumulation unless a narrower type is proven safe.
- Test each gradient tensor separately and report which one mismatches.
- Validate both layout variants when a kernel supports BHND and BNHD.
- Avoid graph-unsafe host synchronization in runtime paths.

## Done Criteria

- Correctness is validated on the intended MUSA environment before performance claims.
- The source of truth and comparator are named.
- Shape, dtype, layout, warmup/rep, timing backend, and environment are recorded for benchmarks.
- Generated MUSA code is inspected when a claim depends on SQMMA, TME, barriers, warp intrinsics, or vectorized memory.
- Missing reference material is called out explicitly instead of guessed.
