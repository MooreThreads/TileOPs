"""Cooperative short-K batched GEMM on MP31.

Only the compute threads participate: their first lane submits TMA lookahead.
The final SQMMA wait and block barrier precede shared-memory reuse for C;
a second block barrier publishes C before the synchronous TMA store.

The square-512 tile uses a 48 KiB input ring and reuses it for the 64 KiB
epilogue. Three-CTA launch bounds keep register usage low enough to use
all three shared-memory slots on MP31.
"""

from collections.abc import Callable

import tilelang
import tilelang.language as T
from tilelang.layout import make_sqmma_swizzled_layout

__all__ = ["musa_bmm_ring_kernel"]


def musa_bmm_ring_kernel(batch: int, m: int, n: int, k: int, dtype: str) -> Callable:
    """Cooperative lookahead with shared storage reused only after the final wait."""

    @tilelang.jit(
        out_idx=[-1],
        pass_configs={
            "tl.disable_warp_specialized": True,
            "tl.disable_shared_memory_reuse": False,
            "tl.disable_thread_storage_sync": True,
        },
        compile_flags=["-O3", "-DENABLE_BF16"],
    )
    def func(
        block_m: int = 256,
        block_n: int = 128,
        block_k: int = 32,
        threads: int = 512,
        num_stages: int = 2,
        swizzle_output: bool = True,
        clear_first: bool = False,
    ) -> Callable:
        stages = num_stages
        assert m % block_m == n % block_n == k % block_k == 0
        assert 1 <= stages <= k // block_k

        @T.prim_func
        def main(
            a: T.Tensor((batch, m, k), dtype),
            b: T.Tensor((batch, k, n), dtype),
            c: T.Tensor((batch, m, n), dtype),
        ):
            with T.Kernel(T.ceildiv(n, block_n), T.ceildiv(m, block_m), batch, threads=threads) as (
                bx,
                by,
                bz,
            ):
                T.annotate_min_blocks_per_sm(3)
                aa = T.alloc_shared((stages, block_m, block_k), dtype)
                bb = T.alloc_shared((stages, block_k, block_n), dtype)
                cc = T.alloc_shared((block_m, block_n), dtype)
                if swizzle_output:
                    T.annotate_layout({cc: make_sqmma_swizzled_layout(cc, k_major=False)})
                acc = T.alloc_fragment((block_m, block_n), "float32")
                ready = T.alloc_barrier([1] * stages)
                if not clear_first:
                    T.clear(acc)
                T.sync_threads()
                if T.get_thread_binding() == 0:
                    for slot in T.unroll(stages):
                        T.tma_copy(
                            a[
                                bz,
                                by * block_m : (by + 1) * block_m,
                                slot * block_k : (slot + 1) * block_k,
                            ],
                            aa[slot, :, :],
                            barrier=ready[slot],
                            outer_cache_policy="cache_persist",
                        )
                        T.tma_copy(
                            b[
                                bz,
                                slot * block_k : (slot + 1) * block_k,
                                bx * block_n : (bx + 1) * block_n,
                            ],
                            bb[slot, :, :],
                            barrier=ready[slot],
                            outer_cache_policy="cache_persist",
                        )
                        T.barrier_arrive(ready[slot])
                for ki in T.serial(k // block_k):
                    T.barrier_wait(ready[ki % stages], ki // stages % 2)
                    if clear_first:
                        if ki == 0:
                            T.gemm(
                                aa[ki % stages, :, :],
                                bb[ki % stages, :, :],
                                acc,
                                policy=T.GemmWarpPolicy.FullRow,
                                clear_accum=True,
                            )
                        else:
                            T.gemm(
                                aa[ki % stages, :, :],
                                bb[ki % stages, :, :],
                                acc,
                                policy=T.GemmWarpPolicy.FullRow,
                            )
                    else:
                        T.gemm(
                            aa[ki % stages, :, :],
                            bb[ki % stages, :, :],
                            acc,
                            policy=T.GemmWarpPolicy.FullRow,
                        )
                    if stages < k // block_k:
                        T.sync_threads()
                    if ki + stages < k // block_k and T.get_thread_binding() == 0:
                        T.tma_copy(
                            a[
                                bz,
                                by * block_m : (by + 1) * block_m,
                                (ki + stages) * block_k : (ki + stages + 1) * block_k,
                            ],
                            aa[ki % stages, :, :],
                            barrier=ready[ki % stages],
                            outer_cache_policy="cache_persist",
                        )
                        T.tma_copy(
                            b[
                                bz,
                                (ki + stages) * block_k : (ki + stages + 1) * block_k,
                                bx * block_n : (bx + 1) * block_n,
                            ],
                            bb[ki % stages, :, :],
                            barrier=ready[ki % stages],
                            outer_cache_policy="cache_persist",
                        )
                        T.barrier_arrive(ready[ki % stages])
                if stages == k // block_k:
                    T.sync_threads()
                T.copy(acc, cc)
                T.sync_threads()
                T.copy(
                    cc, c[bz, by * block_m : (by + 1) * block_m, bx * block_n : (bx + 1) * block_n]
                )

        return main

    return func
