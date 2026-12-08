---
name: debugging-tilelang-musa-programs
description: Diagnose and fix TileLang MUSA failures. Use when a TileLang MUSA kernel fails to compile, crashes, hangs, produces wrong results, has numerical mismatches, emits MUSA backend/TVM/TIR errors, has SQMMA/TME/swizzle/barrier/vectorization issues, generated MUSA code looks wrong, `target="musa"` fails, docker tests fail, or the user reports vague problems like "MUSA kernel doesn't work".
---

# Debugging TileLang MUSA Programs

## Classify The Failure

| Category        | Symptoms                                            | First move                                                  |
| --------------- | --------------------------------------------------- | ----------------------------------------------------------- |
| Build/codegen   | Python traceback, TVM/TIR error, MUSA compile error | shrink to minimal compile case and inspect generated source |
| Runtime crash   | launch failure, illegal access, timeout             | run tiny shape, check masks and global reads                |
| Hang/deadlock   | larger shapes hang, no output                       | audit barriers, waits, parity, stage ownership              |
| Wrong results   | garbage, zeros, NaN/inf, large mismatch             | compare tiny-shape intermediates against reference          |
| Numerical drift | small tolerance failure                             | check accumulation dtype, order, tolerance, and conventions |

## Read Path

- MUSA debugging and bottleneck triage: `references/musa-performance-debugging.md`
- Correctness/docker workflow: `references/kernel-validation-workflow.md`
- Common failures to fill: `references/common-failures.md`
- Generated-code audit TODOs: `references/generated-code-audit.md`
- TileLang env vars for dumping MUSA source/ASM, replacing MUSAC/ASM, disabling cache, and printing compile commands: `references/env-usage.md`
- SGLang/DeepSeek V4 clean-run failure rules, runtime-shape-to-UT backfill, generated-code inspection, and no-fallback debugging: `references/sglang-deepseek-v4-workflow.md`
- Kernel/backend repo anchors: `references/kernel-repo-map.md`, `references/tilelang-musa-repo-map.md`

## First Response

1. Reproduce the exact command in the intended docker/container environment when possible.
1. Reduce to the smallest shape and one targeted invocation.
1. Validate the PyTorch/local reference independently.
1. Check obvious TileLang issues: missing `T.clear`, missing final `T.copy`, bad `T.gemm` shapes, invalid global reads before masking.
1. If the issue involves SQMMA/TME/barriers/vector stores, inspect generated MUSA code before rewriting the algorithm.

## Debugging Rules

- Do not silence compiler warnings by changing semantics unless the warning identifies a real bug.
- For all-invalid rows, masks, `lse`, scales, and optional inputs, test auxiliary outputs separately.
- For barrier hangs, separate stage index from parity and verify every arrive has a matching wait contract.
- For layout bugs, centralize logical-to-physical mapping and test both BHND and BNHD if supported.
- For graph-sensitive paths, do not introduce `.item()`, `.cpu()`, broad host sync, or torch fallback inside capture-sensitive code.

## Done Criteria

- Correctness is validated on the intended MUSA environment before performance claims.
- The source of truth and comparator are named.
- Shape, dtype, layout, warmup/rep, timing backend, and environment are recorded for benchmarks.
- Generated MUSA code is inspected when a claim depends on SQMMA, TME, barriers, warp intrinsics, or vectorized memory.
- Missing reference material is called out explicitly instead of guessed.
