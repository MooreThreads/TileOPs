# TileLang MUSA workflows migrated from CUDA TileLang skills

Use this file for common TileLang workflows that were adapted from the CUDA TileLang skills to the MUSA backend. Pair it with the MUSA-specific references when hardware, docker, or backend details matter.

## Authoring a kernel

Start with a reference and a minimal MUSA TileLang skeleton:

```python
import tilelang
import tilelang.language as T


@tilelang.jit(target="musa", out_idx=[-1])
def matmul_musa(
    M,
    N,
    K,
    block_M=128,
    block_N=128,
    block_K=32,
    dtype=T.float16,
    accum_dtype=T.float32,
):
    @T.prim_func
    def kernel(
        A: T.Tensor((M, K), dtype),
        B: T.Tensor((K, N), dtype),
        C: T.Tensor((M, N), dtype),
    ):
        with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=128) as (
            bx,
            by,
        ):
            A_shared = T.alloc_shared((block_M, block_K), dtype)
            B_shared = T.alloc_shared((block_K, block_N), dtype)
            C_local = T.alloc_fragment((block_M, block_N), accum_dtype)
            T.clear(C_local)
            for ko in T.Pipelined(T.ceildiv(K, block_K), num_stages=2):
                T.copy(A[by * block_M, ko * block_K], A_shared)
                T.copy(B[ko * block_K, bx * block_N], B_shared)
                T.gemm(A_shared, B_shared, C_local)
            T.copy(C_local, C[by * block_M, bx * block_N])

    return kernel
```

Authoring checklist:

- Define shapes, dtypes, layout, and invalid-index semantics first.
- Write or locate the PyTorch/reference program before writing the TileLang variant.
- Start with conservative tiling: GEMM `128x128x32`, elementwise `64x64`, reductions with a small fixed row tile.
- Use `T.clear` before accumulation and a final `T.copy` to global output.
- Use explicit `target="musa"`; inspect existing repo patterns before relying on CUDA-only idioms.

## Debugging failures

Classify the failure before editing:

| Category        | Symptoms                                                      | First action                                                                  |
| --------------- | ------------------------------------------------------------- | ----------------------------------------------------------------------------- |
| Build/codegen   | Python traceback, TVM/TIR error, MUSA backend compile failure | inspect generated source and minimal compile case                             |
| Runtime crash   | launch failure, illegal memory access, hang/deadlock          | shrink to one tile, check masks/barriers, then use docker/musa-gdb if needed  |
| Wrong result    | large mismatch, NaN/inf, random output                        | compare intermediates to reference at tiny shape                              |
| Numerical drift | small tolerance failure                                       | check accumulation dtype, order, tolerance, and dtype-specific expected error |

Quick checks:

- Missing `T.clear` on accumulators usually causes garbage or NaN.
- Missing final `T.copy` leaves output uninitialized.
- `T.gemm` shape must be `(BM,BK) x (BK,BN) -> (BM,BN)`.
- Clamp or mask invalid indices before any global read.
- Barrier hangs often come from mismatched arrive/wait, wrong parity, or confusing stage index with parity.
- For SQMMA/TME paths, confirm the shared-memory layout and descriptors match the consuming primitive.

Use `T.print` only on tiny cases and guard output volume. Inspect generated MUSA code with `kernel.get_kernel_source()` or the repo's existing codegen inspection pattern when vectorization, sync count, atomics, or warp intrinsics matter.

## Correctness validation

Validation order:

1. `python -m py_compile` for changed Python files.
1. Tiny direct invocation with a deterministic seed and reduced shapes.
1. `torch.testing.assert_close` against PyTorch/local reference.
1. File-level pytest or benchmark script in the MUSA docker container.
1. Wider shape/layout sweep only after the focused case passes.

Recommended tolerances depend on dtype and algorithm. Typical starting points:

| Dtype/path                 | Starting tolerance                                    |
| -------------------------- | ----------------------------------------------------- |
| fp32 elementwise/reduction | `rtol=1e-5, atol=1e-5`                                |
| fp16 GEMM/fused math       | `rtol=1e-2, atol=1e-2`                                |
| bf16 GEMM/fused math       | `rtol=2e-2, atol=2e-2`                                |
| long reductions/softmax    | validate exact conventions first; then tune tolerance |

For autograd-style kernels, keep these phases explicit: forward outputs and intermediates, backward preprocess, main backward, postprocess/cast, and `torch.autograd.Function` wrapper. Test each gradient separately and make `T.atomic_add` accumulation dtype explicit.

## Profiling and benchmarking

Correctness comes first. Then benchmark with a stable harness:

```python
profiler = kernel.get_profiler(tensor_supply_type=tilelang.TensorSupplyType.Normal)
profiler.assert_allclose(ref_program, rtol=1e-2, atol=1e-2)
latency_ms = profiler.do_bench(warmup=25, rep=100, return_mode="median")
```

If `get_profiler` is unsuitable, use the repo's event/kineto benchmark harness. Keep synchronization policy identical across variants. For MUSA, prefer Moore Perf/Roofline triage before broad rewrites when a focused benchmark shows a real bottleneck.

Report derived metrics with the formula and assumptions:

```python
tflops = 2 * M * N * K / latency_ms * 1e-9
bandwidth_gb_s = bytes_moved / latency_ms * 1e-6
```

Benchmark rules:

- Benchmark the canonical path, not a throwaway experiment.
- Compare against PyTorch, existing MUSA path, CUDA/FlashMLA reference, or known TileLang baseline as appropriate.
- Record shape, dtype, layout, warmup/rep, timing backend, and environment.
- Re-run baseline and candidate in the same process when possible.
- If profiler-based timing times out, separate direct execution, event timing, and kineto timing.

## Optimization workflow

Use the change-one-thing method:

1. Measure baseline.
1. Form a bottleneck hypothesis.
1. Change one parameter or structure.
1. Re-run correctness.
1. Re-measure.
1. Keep only improvements that survive realistic shapes.

Common levers:

- Tile sizes: start near `128x128` for GEMM; larger tiles may improve arithmetic intensity but raise shared-memory/register pressure.
- `block_K`: increase only when shared memory and SQMMA/TME path remain legal.
- `num_stages`: `2` is a safe starting point; deeper pipelines need barrier and shared-memory justification.
- Thread count: test `128` vs `256`; avoid occupancy-only reasoning.
- Launch shape: expose independent axes through `T.Kernel(...)`.
- Swizzle: use `T.use_swizzle(...)` or SQMMA swizzled layouts when the consuming path expects them.
- Vectorized memory: verify generated code for intended vector load/store, especially FP8 and packed quant paths.
- Fusion: fuse epilogues only when it avoids global-memory traffic without obscuring semantics.

## Generated-code audit checklist

Inspect generated MUSA when a change claims a low-level win. Look for:

- expected SQMMA/TME helper calls or fallback path
- global load/store vector width and alignment
- shared-memory layout and bank-conflict-sensitive access pattern
- sync count and placement
- barrier arrive/wait/parity pattern
- atomics and warp intrinsics
- unexpected scalarization, local-memory spills, or serial loops

## Common pitfalls

| Symptom                        | Likely cause                                   | Fix                                                  |
| ------------------------------ | ---------------------------------------------- | ---------------------------------------------------- |
| Garbage/NaN output             | Missing `T.clear`                              | Clear fragment/local accumulator before accumulation |
| Output unchanged/random        | Missing writeback                              | Add final `T.copy(..., Output[...])`                 |
| Shape check failure            | Bad `T.gemm` operand shape                     | Use `(BM,BK)`, `(BK,BN)`, `(BM,BN)`                  |
| Fast tiny case, slow real case | Serialized logical axis or cache/regime change | expose axis in launch, benchmark realistic shape     |
| Hang on larger shapes          | barrier parity/order bug or OOB read           | shrink, audit arrive/wait, mask before read          |
| Vector store not emitted       | non-contiguous region or scalarized copy       | write contiguous innermost slice and inspect source  |
| BNHD/BHND mismatch             | duplicated layout assumptions                  | centralize logical-to-physical mapping               |
