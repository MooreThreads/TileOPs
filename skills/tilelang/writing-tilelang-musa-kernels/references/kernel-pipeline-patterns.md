## TileLang MUSA pipeline and tensor-core patterns

Use this file when the kernel depends on SQMMA, TME, swizzled shared-memory tiles, async barrier, or warp-specialized execution.

## SQMMA and TME mindset

- SQMMA is shape- and layout-sensitive.
- TME is useful when the kernel repeatedly stages tensor tiles from global memory to shared memory.
- Shared-memory descriptors and swizzle choices are part of correctness for these paths, not just performance.

Practical rule:

- if you are not sure whether the kernel is actually on the intended tensor-core path, inspect the existing repo path before editing arithmetic

## Swizzled shared-memory layout

Watch for these patterns:

- `T.use_swizzle(...)`
- `tilelang.layout.make_sqmma_swizzled_layout(...)`

Use them when:

- the kernel feeds MMA or SQMMA from shared memory
- bank conflict is likely from multi-row access
- an existing path already assumes a swizzled tile contract

Do not:

- add swizzle in one place and forget the consuming path
- assume a SIMT-friendly layout is also SQMMA-friendly

## Barrier-based pipeline guidance

Watch for these patterns:

- `T.alloc_barrier(...)`
- `T.barrier_arrive(...)`
- `T.barrier_wait(...)`
- `T.create_list_of_mbarrier(...)`
- `T.mbarrier_wait_parity(...)`
- `T.mbarrier_arrive(...)`

Design rules:

- each barrier should have one obvious producer-consumer meaning
- name barriers by resource or stage ownership, not vague terms
- keep parity progression easy to inspect
- verify that `arrive` signals the right event: launch of async work, completion of a software step, or release of a buffer
- for multi-stage rings, stage index and parity are different concepts; stage can be `ko % num_stages`, parity must remain binary

Failure signatures:

- deadlock or hang on larger shapes
- correctness only on tiny cases
- performance loss from too many waits
- backend compile failure from invalid parity formulas such as `(ko // num_stages) % num_stages`

## Warp specialization

Use warp specialization only when there is a clear producer-consumer split.

It works best when combined with:

- TME for bulk movement
- async barrier for stage ownership

Keep it only if profiling shows overlap is real. If the code becomes harder to validate and the benchmark gain disappears on larger cases, back it out.

## GEMM optimization notes from recent MUSA tuning

For large fp16 GEMM on this repo's MUSA path, a useful comparison setup is:

- baseline: `T.Pipelined(..., num_stages=...)`
- handwritten path: WS producer-consumer split + TME copy + stage-ring barriers
- fixed tile first: `BLOCK_M=256`, `BLOCK_N=256`, `BLOCK_K=64`
- compare under identical shapes before changing tile shapes or policies

Practical implementation notes:

- keep `T.use_swizzle(panel_size=4, order='col')` on the MMA path
- for a tid-split WS GEMM, `threads=640` with `tid < 512` as consumer and `tid >= 512` as producer is a viable reference shape in this repo
- for the handwritten path, stage-buffer rings work well as:
  - `A_shared = T.alloc_shared((num_stages, block_M, block_K), dtype)`
  - `B_shared = T.alloc_shared((num_stages, block_K, block_N), dtype)`
- a compact barrier manager is worth using for multi-stage kernels; integer mbarrier ids scale better than trying to dynamically select `alloc_barrier` buffers
- for mbarrier counts in this GEMM split, producer-ready barriers need `128` arrivals and consumer-free barriers need `512` arrivals
- when extending from 2-stage to 3-stage, use:
  - stage: `ko % num_stages`
  - parity: `(ko // num_stages) % 2`
  - not `(ko // num_stages) % num_stages`

TME and lowering notes:

- `T.copy(..., barrier=...)` is the right hook when you need explicit TME copy-to-barrier semantics
- `T.create_list_of_mbarrier(...)` lowers through barrier init; seeing one sync after barrier allocation is acceptable if it belongs to init ordering
- when both TMA/TME and explicit mbarrier are present, TileLang may disable auto warp specialization and leave the handwritten structure as the source of truth

Benchmark guidance from this tuning pass:

- validate correctness first on one shape, then run the full K sweep
- realistic comparison shapes used here were `M=8192`, `N=7168`, `K in [2048, 4096, 8192, 16384]`
- on these shapes, a good handwritten WS+TME pipeline can land close to the auto-pipelined kernel; recent 3-stage results were within roughly `97%~99%` of auto 3-stage throughput
- if a source rewrite makes the generated kernel look more canonical but does not improve throughput, prefer the simpler validated version
- `tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True` was an important optimization for the handwritten GEMM path and should be considered during WS pipeline benchmarking

Validation order for this class of kernel:

1. `python -m py_compile ...`
1. one focused correctness case
1. generated MUSA kernel inspection if the structure matters
1. side-by-side benchmark versus the auto path
1. only then wider K or stage sweeps

## FlashAttention WS/TME notes

Use these when tuning `musa_tests/flash_attention/example_mha_fwd_bhsd.py` or related FA kernels on the MUSA path.

### K and V should not be forced into one copy model

- `K` is not the same kind of producer load as `V` in this kernel shape.
- In the validated path here:
  - `K` stays closer to `make_k_perm_layout(...)` plus LSU / `cp_async` fallback behavior
  - `V` stays closer to descriptor-backed TME copy behavior
- If you abstract them into one generic `kv_ready` pattern too early, you can lose the intended lowering or even drop producer-side code from generated MUSA output.

### Match the auto kernel's thread-role split first

- Keep the producer-consumer partition aligned with the generated reference kernel:
  - consumer: `tid < 512`
  - producer: `tid >= 512`
- Preserve the launch shape as `threads=512, producer_threads=128` so the final launch stays `640` threads.
- If a rewrite silently collapses the launch back to `512`, treat that as a structural regression before chasing math or barrier details.

### Remove steady-state block sync before micro-tuning barriers

- For the handwritten FA WS path, the biggest performance win came from removing the steady-state loop's `T.sync_threads()` and restructuring producer and consumer into separate long loops.
- That change removed the loop-local `__syncthreads_lm()` from generated MUSA code and was enough to move `ws_tme` from slower-than-baseline to slightly faster-than-baseline on large-shape benchmarks.
- Prefer this order of work:
  1. make the generated kernel structurally match the auto path
  1. confirm producer and consumer overlap is no longer serialized
  1. only then fine-tune barrier names, phases, or shared-memory layout

### Inspect generated MUSA code before trusting benchmark conclusions

For this class of kernel, inspect the generated code for:

- launch shape, especially `dim3(640, 1, 1)`
- whether the producer branch still exists as `if (512 <= ((int)threadIdx.x))`
- whether `K` still lowers through LSU / `cp_async`
- whether `V` still lowers through descriptor / TME load
- whether steady-state loops still contain `__syncthreads_lm()`

If the code structure regresses, numerical correctness alone is not enough evidence that the optimization survived lowering.

### Dynamic-shape benchmark guidance

- Do not keep `tilelang.disable_cache()` enabled when the goal is to sweep different FA shapes through one logical kernel.
- Instead, switch sequence dimensions to `T.dynamic(...)`, then make sure any profiling path supplies explicit concrete input tensors.
- In this repo, the `kernel.get_profiler()` path needs `input_tensors=[q, k, v]` once shapes become symbolic, otherwise it tries to synthesize random tensors from symbolic extents and fails.
- A healthy dynamic-shape run should show kernel-cache reuse on later shapes instead of recompiling each case from scratch.

## Repo anchors

- `musa_tests/basic/addk_tme.py`
- `musa_tests/basic/mm_mma_stage_num1.py`
- `musa_tests/basic/mm_mma_stage_num3.py`
- `musa_tests/new_features/test_tme_copy_barrier.py`
- `musa_tests/dsa_test/sparse_mla_decode_fwd_pipelined_v2.py`
- `musa_tests/dsa_test/sparse_mla_fwd_pipelined_v2.py`
- `musa_tests/dsa_test/sparse_mla_fwd_sglang_v1.py`
- `musa_tests/ldsm_sqmma/`
- `musa_tests/tme_sqmma/`
- `musa_tests/benchmark/test_tme_mma_perf.py`
