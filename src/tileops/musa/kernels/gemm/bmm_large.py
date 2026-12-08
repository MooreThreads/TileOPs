"""MP31 large BMM with a bounded shared-memory epilogue.

The 64-row epilogue keeps a two-stage K64 pipeline within 192 KiB even
for 512x128 or 256x256 output tiles. The input ring and epilogue
use separate storage while the producer and consumer squads overlap.
"""

from collections.abc import Callable

import tilelang
import tilelang.language as T

__all__ = ["musa_bmm_large_kernel"]


def musa_bmm_large_kernel(batch: int, m: int, n: int, k: int, dtype: str = "bfloat16") -> Callable:
    """Return an exact-tile NN BMM factory, accumulating in FP32.

    Measured BF16 configurations on MP31:
      * B8/M1024/N1024/K1024: 256x256, K64, stages3, Square policy, direct store.
      * B8/M2048/N2048/K2048: 256x256, K64, stages3, Square policy, direct store.
      * B4/M4096/N4096/K4096: 256x256, K64, stages2, Square policy, direct store.
      * B128/M512/N512/K2048: 256x256, K64, stages3, Square policy, direct store.
      * B8/M2048/N2048/K2048 FP16: 256x256, K64, stages3, Square policy, direct store.

    ``threads`` counts compute threads; the producer adds 128 threads.
    The optional persistent path uses ``PersistentTileScheduler`` with the
    HIR-6 four-column panel order and serpentine M traversal.
    FP16 is supported for correctness; the 2k FP16 case uses the same
    large-tile schedule because it is faster than the general kernel.
    """
    if dtype not in ("float16", "bfloat16"):
        raise ValueError("Large MP31 BMM requires float16 or bfloat16")

    @tilelang.jit(
        out_idx=[-1],
        pass_configs={
            "tl.disable_warp_specialized": True,
            "tl.disable_shared_memory_reuse": True,
            "tl.disable_thread_storage_sync": True,
        },
        compile_flags=["-O3", "-DENABLE_BF16"],
    )
    def factory(
        block_m: int = 256,
        block_n: int = 256,
        block_k: int = 64,
        num_stages: int = 2,
        threads: int = 512,
        direct_store: bool = False,
        persistent: bool = False,
        persistent_workers: int = 60,
        persistent_scheduler: bool = True,
    ) -> Callable:
        assert block_m % 64 == 0 and block_n % 32 == 0 and block_k % 32 == 0
        assert m % block_m == n % block_n == k % block_k == 0
        assert threads % 128 == 0 and 128 <= threads <= 896
        assert 1 <= num_stages <= k // block_k
        shared_bytes = 2 * (
            num_stages * (block_m + block_n) * block_k + (0 if direct_store else 64 * block_n)
        )
        assert shared_bytes <= 192 * 1024
        groups = tuple(range(1, threads // 128 + 1))
        policy = (
            T.GemmWarpPolicy.Square
            if block_m == 256 and block_n == 256
            else T.GemmWarpPolicy.FullRow
        )

        @T.macro
        def compute_tile(
            A, B, C, a, b, out, c, ready, free, output_done, bn, bm, bz, sync_start=True
        ):
            if sync_start:
                T.sync_threads()
            with T.ws(0):
                if T.get_thread_binding() == 0:
                    for ki in T.serial(k // block_k):
                        if ki >= num_stages:
                            T.barrier_wait(free[ki % num_stages], ((ki // num_stages) % 2) ^ 1)
                        T.tma_copy(
                            A[
                                bz,
                                bm * block_m : (bm + 1) * block_m,
                                ki * block_k : (ki + 1) * block_k,
                            ],
                            a[ki % num_stages, :, :],
                            barrier=ready[ki % num_stages],
                        )
                        T.tma_copy(
                            B[
                                bz,
                                ki * block_k : (ki + 1) * block_k,
                                bn * block_n : (bn + 1) * block_n,
                            ],
                            b[ki % num_stages, :, :],
                            barrier=ready[ki % num_stages],
                            outer_cache_policy="cache_none",
                        )
                        T.barrier_arrive(ready[ki % num_stages])
            with T.ws(*groups):
                T.clear(c)
                for ki in T.serial(k // block_k):
                    T.barrier_wait(ready[ki % num_stages], (ki // num_stages) % 2)
                    T.gemm(
                        a[ki % num_stages, :, :],
                        b[ki % num_stages, :, :],
                        c,
                        policy=policy,
                    )
                    T.barrier_arrive(free[ki % num_stages])
                if direct_store:
                    T.copy(
                        c,
                        C[
                            bz,
                            bm * block_m : (bm + 1) * block_m,
                            bn * block_n : (bn + 1) * block_n,
                        ],
                    )
                else:
                    for slab in T.serial(block_m // 64):
                        for i, j in T.Parallel(block_m, block_n):
                            if i // 64 == slab:
                                out[i % 64, j] = c[i, j]
                        T.barrier_arrive(output_done)
                        T.barrier_wait(output_done, 0)
                        T.copy(
                            out,
                            C[
                                bz,
                                bm * block_m + slab * 64 : bm * block_m + (slab + 1) * 64,
                                bn * block_n : (bn + 1) * block_n,
                            ],
                        )
                        T.barrier_arrive(output_done)
                        T.barrier_wait(output_done, 1)

        @T.prim_func
        def main(
            A: T.Tensor((batch, m, k), dtype),
            B: T.Tensor((batch, k, n), dtype),
            C: T.Tensor((batch, m, n), dtype),
        ) -> None:
            if persistent:
                tiles_m = m // block_m
                tiles_n = n // block_n
                with T.Kernel(persistent_workers, threads=threads + 128) as (worker,):
                    a = T.alloc_shared((num_stages, block_m, block_k), dtype)
                    b = T.alloc_shared((num_stages, block_k, block_n), dtype)
                    out = (
                        T.alloc_shared((1, 1), dtype)
                        if direct_store
                        else T.alloc_shared((64, block_n), dtype)
                    )
                    c = T.alloc_fragment((block_m, block_n), "float32")
                    ready = T.alloc_barrier([1] * num_stages)
                    free = T.alloc_barrier([threads] * num_stages)
                    output_done = T.alloc_barrier(threads)
                    if persistent_scheduler:
                        scheduler = T.PersistentTileScheduler(
                            "bmm_sched",
                            tiles_m,
                            tiles_n,
                            num_workers=persistent_workers,
                            swizzle_size=4,
                            column_major=False,
                            stateful=False,
                        )
                        tiles_per_batch = tiles_m * tiles_n
                        total_tiles = batch * tiles_per_batch
                        for wave in T.serial(T.ceildiv(total_tiles, persistent_workers)):
                            tile_id = wave * persistent_workers + worker
                            if tile_id < total_tiles:
                                bz = tile_id // tiles_per_batch
                                bm_sched, bn = scheduler.coord(tile_id % tiles_per_batch)
                                bm = T.if_then_else(bn % 2 == 1, tiles_m - 1 - bm_sched, bm_sched)
                                compute_tile(
                                    A, B, C, a, b, out, c, ready, free, output_done, bn, bm, bz
                                )
                    else:
                        for bz, bm, bn in T.Persistent(
                            [batch, tiles_m, tiles_n], persistent_workers, worker, group_size=8
                        ):
                            compute_tile(
                                A, B, C, a, b, out, c, ready, free, output_done, bn, bm, bz
                            )
            else:
                with T.Kernel(n // block_n, m // block_m, batch, threads=threads + 128) as (
                    bn,
                    bm,
                    bz,
                ):
                    T.use_swizzle(2, enable=True)
                    a = T.alloc_shared((num_stages, block_m, block_k), dtype)
                    b = T.alloc_shared((num_stages, block_k, block_n), dtype)
                    out = (
                        T.alloc_shared((1, 1), dtype)
                        if direct_store
                        else T.alloc_shared((64, block_n), dtype)
                    )
                    c = T.alloc_fragment((block_m, block_n), "float32")
                    ready = T.alloc_barrier([1] * num_stages)
                    free = T.alloc_barrier([threads] * num_stages)
                    output_done = T.alloc_barrier(threads)
                    compute_tile(A, B, C, a, b, out, c, ready, free, output_done, bn, bm, bz, False)

        return main

    return factory
