# DeepSeek V4 MUSA Topk Reference

## Real Shapes

Use these labels when benchmarking:

| Scenario                  | Topk input                                              | Expected path       |
| ------------------------- | ------------------------------------------------------- | ------------------- |
| Prefill flattened routing | `rows=2048`, `seq_len=64`, `topk=512`, `page_size=64`   | sequential TileLang |
| Long-context paged load   | `rows=16`, `seq_len=262208`, `topk=512`, `page_size=64` | long topk512 select |

`rows` is `scores.shape[0]` at the operator boundary. It is not always the model batch.

## Baseline Snapshot

Representative TileLang/MUSA docker data:

| Path                                                | Kernel ms | Torch ms | Result                                              |
| --------------------------------------------------- | --------: | -------: | --------------------------------------------------- |
| sequential short                                    |    0.0661 |   0.5446 | wins                                                |
| default long select                                 |    3.0931 |   1.2749 | loses                                               |
| direct select                                       |    2.9821 |   1.2404 | loses                                               |
| `select_pc`                                         |    2.5262 |   1.2705 | best TileLang long baseline                         |
| `select_pc_v2` direct-copy refine                   |      2.75 |     1.25 | loses                                               |
| `select_warp_hist` with `match_any` histogram       |    5.5270 |   1.2901 | loses                                               |
| `streaming_refine_v2` fp16 coarse + fp32 sub-bin    |    2.9920 |   1.2640 | correct but loses                                   |
| mate-compatible TileLang `cap8192_t512`             |    0.5896 |   1.3832 | approximate, faster than torch but slower than mate |
| mate-compatible TileLang `cap8192_t1024`            |    0.3126 |   1.2629 | approximate, faster than mate and torch             |
| `split_radix_kth` 4x byte-radix kth + prefix gather |   10.9424 |   1.2758 | value-correct but loses badly                       |
| split histogram                                     |   24.0843 |   1.2352 | loses                                               |
| chunk merge                                         | 3030.3389 |   1.3415 | unusable                                            |

Use `select_pc` as the TileLang baseline for new long-shape experiments.
Use mate-compatible TileLang only when NV/mate approximate semantics are explicitly acceptable.

## Mate/NV Porting Lessons

- Separate semantics from performance. The mate/NV long path is approximate under random long-shape stress because candidate/tie storage is bounded; it is not a torch-exact topk replacement. Keep it env-gated unless the caller explicitly accepts NV-compatible approximate behavior.
- Match the algorithm first, then tune the schedule. The winning TileLang path mirrors mate: fp16 8-bit coarse histogram, threshold-bin scatter, ping-pong tie buffers, and four byte-radix refine rounds.
- Do not assume the hand-written `.mu` block size is optimal for TileLang. Mate uses 512 threads, but TileLang `threads=1024` reduced the long-shape runtime from about 0.59 ms to about 0.31 ms.
- Preserve enough tie storage for comparable semantics. `tie_capacity=8192` matches mate's `s_input_idx[2][8192]` layout. `tie_capacity=4096` was faster than `8192_t512` but changed mismatch behavior more; avoid presenting it as a mate-equivalent setting.
- Use true ping-pong buffers rather than copy-back between refine rounds. This removes avoidable shared-memory traffic and matches mate's `s_input_idx[round % 2]` pattern.
- Use mate-style parallel suffix cumsum for 256-bin threshold lookup. A serial `tx == 0` threshold scan is easy to write but leaves performance on the table.
- The final-round mate trick `atomicAdd(last_remain, -1)` is worth matching for semantic/layout parity, but it was not the measured bottleneck by itself.
- TileLang may not unroll every control-flow pattern even when written as `T.unroll`. In this kernel, changing the outer four-round refine loop from `T.serial(0, 4)` to `T.unroll(4)` did not change the generated loop count or runtime. Always verify codegen.
- `TL_DISABLE_THREAD_STORAGE_SYNC=True` is necessary for manual sync control, but it only disables automatic thread-storage sync insertion. Remaining `__syncthreads` may come directly from explicit `T.sync_threads()`, so count generated syncs before blaming the pass.
- Prefer codegen facts over source intuition. Track source lines, `for (` count, `__syncthreads`, atomics, and warnings after every variant; small-looking TileLang source changes can be no-ops after lowering.
- Compare against mate, torch, and `select_pc`. Torch is the exact fallback, mate is the approximate performance target, and `select_pc` is the current exact TileLang long baseline.

## Useful TileLang Syntax

Warp reduce:

```python
for i in T.serial(5):
    mask = T.int32(16) >> i
    other_val = T.shfl_xor(best_val, mask)
    other_idx = T.shfl_xor(best_idx, mask)
```

Broadcast from lane:

```python
other = T.shfl_sync(0xFFFFFFFF, value, src_lane)
```

Warp match and popcount:

```python
lane_id = tx % 32
lane_mask = T.uint32(1 << lane_id) + T.uint32(1 << lane_id) - T.uint32(1)
lane_mask_rev = ~lane_mask
key = T.Select(valid, bin_id, -1)
mask = T.call_extern(T.uint32, "__match_any_sync", 0xFFFFFFFF, key)
count = T.popcount(mask)
if key >= 0 and (mask & lane_mask_rev) == 0:
    T.atomic_add(histogram[key], T.Cast("int32", count))
```

Important: every lane in the warp must execute `__match_any_sync`. Use an invalid key such as `-1` for inactive lanes; do not call it only inside a divergent `if valid` branch.

Warp-local prefix for same-key lanes:

```python
rank_in_key = T.popcount(mask & lane_mask)
```

This is useful when one leader lane reserves a contiguous range with `atomic_add(..., count)` and other lanes write at `base + rank_in_key - 1`.

## Pass Configs

The local aggressive MUSA pass config that helped `select_pc`:

```python
{
    tilelang.PassConfigKey.TL_ENABLE_MUSA_BURST: True,
    tilelang.PassConfigKey.TL_ENABLE_REDUCE_BURST: True,
    tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
    tilelang.PassConfigKey.TL_DISABLE_SAFE_MEMORY_ACCESS: True,
    tilelang.PassConfigKey.TL_ENABLE_LOWER_LDGSTG: True,
    tilelang.PassConfigKey.TL_ENABLE_LOWER_LDGSTG_PREDICATED: True,
    tilelang.PassConfigKey.TL_DISABLE_INDEX_TYPE_PROMOTION: True,
}
```

Do not assume a pass helps. Confirm with generated MUSA source and benchmark.

For topk select-style kernels, `TL_DISABLE_THREAD_STORAGE_SYNC=True` should be enabled before manually reasoning about sync placement. If generated code still contains `__syncthreads`, inspect whether it comes from explicit `T.sync_threads()` in the source.

## Known Failed Paths

- `split_hist`: correct but multi-kernel overhead and scatter/refine cost dominate.
- `chunk_merge`: exact but repeated-select inside chunks is orders of magnitude too slow for `k=512`.
- `select_pc_v2`: direct-copy refine fast path did not remove histogram scans or atomics.
- `select_warp_hist`: `__match_any_sync + popcount` was correct but slower because same-bin warp collisions were too sparse.
- `single_hist12`: 4096-bin single histogram is not exact with a small shared threshold buffer. For random float32 scores in `[0, 1)`, the top exponent/mantissa bin can contain far more than 2048 elements at `seq_len=262208`; exact refine would need max-seq-sized threshold storage or another refinement stage.
- `streaming_refine`: the first NV-style fp16 12-bit coarse histogram with a bounded threshold-tie buffer can overflow on random long-shape inputs and write invalid `-1` outputs. It is unsafe unless explicitly enabled with `SGLANG_DEEPSEEK_V4_MUSA_ALLOW_UNSAFE_STREAMING_REFINE_TOPK512=1`.
- `streaming_refine_v2`: fp16 12-bit coarse histogram plus fp32 sub-bin exact refine passes correctness, but generated code is 231 lines / 11 loops / 9 syncs / 4 atomics and measured 2.9920 ms on `rows16_s262208_k512`, slower than the latest `select_pc` rerun at 2.4973 ms.
- `split_radix_kth`: graph-safe muDNN-style radix-select prototype that stores selected bytes as int32 digits to avoid signed uint reinterpret issues. It is value-correct on the long benchmark, but it launches 11 kernels and scans the long row five times, measuring 10.9424 ms. Do not route default dispatch to it unless the radix rounds are fused or rewritten below TileLang.
- `candidate_capacity=512`: failed correctness on real long shape; use at least `2 * topk` for candidate/refine experiments.
- `T.unroll(4)` on the outer byte-radix refine loop: safe but ineffective in the current lowering; codegen stayed at 157 lines / 6 loops / 6 syncs / 3 atomics and runtime stayed around 0.31 ms for `cap8192_t1024`.

## Recommended Next Experiments

1. For approximate/NV-compatible dispatch, keep `cap8192_t1024` as the candidate and focus on integration, graph safety, and semantic gating.
1. For exact dispatch, try asymmetric two-level histograms, such as 11-bit coarse + 9-bit sub-bin, to reduce threshold-bin pressure while keeping shared memory bounded. Do not repeat fp16 12-bit coarse + fp32 sub-bin as-is; it was correct but slower than `select_pc`.
1. Keep total radix bits near 20 so refine candidate counts stay comparable to `select_pc`; avoid single-stage histograms unless threshold storage moves out of shared memory or a second exact refine is present.
1. Consider warp-prefix scatter only after thresholding, where same-key/contiguous allocation may amortize `match_any` better than histogram.
1. Keep every experiment env-gated and document both wins and losses.

## Benchmark Commands

Run on the TileLang/MUSA docker environment:

```bash
cd <sglang>
PYTHONPATH=<sglang>/python \
SGLANG_RUN_DEEPSEEK_V4_MUSA_BENCHMARK=1 \
pytest -s python/sglang/jit_kernel/tests/deepseek_v4_musa/benchmarks/test_topk_benchmarks.py::<case>
```

Dump generated MUSA code:

```bash
PYTHONPATH=<sglang>/python \
SGLANG_DEEPSEEK_V4_MUSA_DUMP_TOPK_CODEGEN=1 \
SGLANG_RUN_DEEPSEEK_V4_MUSA_BENCHMARK=1 \
pytest -s python/sglang/jit_kernel/tests/deepseek_v4_musa/benchmarks/test_topk_benchmarks.py::test_p3_topk_transform_codegen_audit_dump
```

Generated sources go to `/tmp/topk_codegen_audit`.
