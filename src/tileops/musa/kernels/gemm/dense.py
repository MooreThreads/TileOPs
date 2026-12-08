"""Dense GEMM on MUSA.

The in-tree ``GEMMCpAsyncKernel`` pins a swizzled shared layout that MUSA's
``T.gemm`` rejects, so its body does not compile here. This module keeps the
kernel contract (layouts, tails, split-K refusal) and lets ``T.gemm`` choose the
layout.
"""

from collections.abc import Callable
from dataclasses import replace

import tilelang
import tilelang.language as T
import torch

from tileops._kernels.gemm.dense import GEMMCpAsyncKernel, splitk_reduce_kernel
from tileops._kernels.kernel_base import CompiledProgram

__all__ = ["MusaGEMMKernel", "musa_gemm_kernel"]


def musa_gemm_kernel(
    m: int,
    n: int,
    k: int,
    trans_a: bool,
    trans_b: bool,
    dtype: str = "float16",
    has_bias: bool = False,
    out_dtype: str | None = None,
) -> Callable:
    """Pipelined dense GEMM ``C = op(A) @ op(B)`` for MUSA tensor cores.

    The same four layouts as the in-tree general kernel. A/K tails and M/N tails
    are masked, with the loaded index clamped into the buffer, because MUSA's
    ``T.copy`` rejects a tile that runs past its source.
    """
    accum_dtype = "float"
    out_dtype = out_dtype or dtype
    a_shape = (k, m) if trans_a else (m, k)
    b_shape = (n, k) if trans_b else (k, n)

    # Warp specialization only where every tile is a plain T.copy: a masked tail is lowered
    # into the consumer branch, the producer then never arrives and the launch deadlocks
    # (ds-v3-m16-mlp-up hung for 1800 s). Shared-memory reuse stays off because the planner
    # aliases c_smem onto b_smem, which the producer's in-flight TMA load races: the same
    # launch then faults with "out of bound" after a few dozen repeats.
    warp_specialized = m % 64 == 0 and n % 64 == 0 and k % 64 == 0

    @tilelang.jit(
        out_idx=[-1],
        pass_configs={
            "tl.disable_warp_specialized": not warp_specialized,
            "tl.disable_shared_memory_reuse": True,
        },
        compile_flags=["-O3", "-DENABLE_BF16"],
    )
    def func(
        block_m: int = 64,
        block_n: int = 64,
        block_k: int = 64,
        num_stages: int = 2,
        threads: int = 128,
        split_k: int = 1,
    ) -> Callable:
        a_tile = (block_k, block_m) if trans_a else (block_m, block_k)
        b_tile = (block_n, block_k) if trans_b else (block_k, block_n)
        k_tiles = (k + block_k - 1) // block_k
        stages = min(num_stages, k_tiles)
        a_exact = m % block_m == 0 and k % block_k == 0
        b_exact = n % block_n == 0 and k % block_k == 0
        c_exact = m % block_m == 0 and n % block_n == 0

        def _split_k_main(
            block_m: int,
            block_n: int,
            block_k: int,
            num_stages: int,
            threads: int,
            split_k: int,
        ) -> Callable:
            """K-sliced mainloop writing fp32 ``[split_k, m, n]`` partials.

            A GEMM whose M tile is wider than the whole output (m=1/2/16) has as many
            blocks as N has tiles -- 33 for a 2112-wide output -- so most of the card is
            idle and the weight stream runs at a fraction of its bandwidth. Slicing K
            fills the grid with the same work, and ``splitk_reduce_kernel`` sums the
            partials. The slice must split the K tiles evenly.
            """
            k_slice = k_tiles // split_k
            stages = min(num_stages, k_slice)
            a_exact = m % block_m == 0 and k % block_k == 0
            b_exact = n % block_n == 0 and k % block_k == 0
            c_exact = m % block_m == 0 and n % block_n == 0

            @T.prim_func
            def dense_split_main(
                a: T.Tensor(a_shape, dtype),
                b: T.Tensor(b_shape, dtype),
                w: T.Tensor((split_k, m, n), accum_dtype),
            ) -> None:
                with T.Kernel(
                    T.ceildiv(n, block_n), T.ceildiv(m, block_m), split_k, threads=threads
                ) as (bx, by, bz):
                    a_smem = T.alloc_shared(a_tile, dtype)
                    b_smem = T.alloc_shared(b_tile, dtype)
                    c_local = T.alloc_fragment((block_m, block_n), accum_dtype)
                    T.clear(c_local)
                    m_start = by * block_m
                    n_start = bx * block_n
                    k_base = bz * k_slice
                    for ki in (
                        T.Pipelined(k_slice, num_stages=stages) if k_slice > 1 else T.serial(1)
                    ):
                        k_start = (k_base + ki) * block_k
                        if a_exact:
                            if trans_a:
                                T.copy(
                                    a[k_start : k_start + block_k, m_start : m_start + block_m],
                                    a_smem,
                                )
                            else:
                                T.copy(
                                    a[m_start : m_start + block_m, k_start : k_start + block_k],
                                    a_smem,
                                )
                        elif trans_a:
                            for i, j in T.Parallel(block_k, block_m):
                                a_smem[i, j] = T.if_then_else(
                                    k_start + i < k and m_start + j < m,
                                    a[T.min(k_start + i, k - 1), T.min(m_start + j, m - 1)],
                                    T.cast(0, dtype),
                                )
                        else:
                            for i, j in T.Parallel(block_m, block_k):
                                a_smem[i, j] = T.if_then_else(
                                    m_start + i < m and k_start + j < k,
                                    a[T.min(m_start + i, m - 1), T.min(k_start + j, k - 1)],
                                    T.cast(0, dtype),
                                )
                        if b_exact:
                            if trans_b:
                                T.copy(
                                    b[n_start : n_start + block_n, k_start : k_start + block_k],
                                    b_smem,
                                )
                            else:
                                T.copy(
                                    b[k_start : k_start + block_k, n_start : n_start + block_n],
                                    b_smem,
                                )
                        elif trans_b:
                            for i, j in T.Parallel(block_n, block_k):
                                b_smem[i, j] = T.if_then_else(
                                    n_start + i < n and k_start + j < k,
                                    b[T.min(n_start + i, n - 1), T.min(k_start + j, k - 1)],
                                    T.cast(0, dtype),
                                )
                        else:
                            for i, j in T.Parallel(block_k, block_n):
                                b_smem[i, j] = T.if_then_else(
                                    k_start + i < k and n_start + j < n,
                                    b[T.min(k_start + i, k - 1), T.min(n_start + j, n - 1)],
                                    T.cast(0, dtype),
                                )
                        T.gemm(
                            a_smem,
                            b_smem,
                            c_local,
                            transpose_A=trans_a,
                            transpose_B=trans_b,
                            policy=T.GemmWarpPolicy.FullRow,
                        )
                    if c_exact:
                        T.copy(
                            c_local,
                            w[bz, m_start : m_start + block_m, n_start : n_start + block_n],
                        )
                    else:
                        for i, j in T.Parallel(block_m, block_n):
                            if m_start + i < m and n_start + j < n:
                                w[bz, m_start + i, n_start + j] = c_local[i, j]

            return dense_split_main

        if split_k > 1:
            if k_tiles % split_k:
                raise ValueError(f"split_k={split_k} must divide the {k_tiles} K tiles")
            return _split_k_main(block_m, block_n, block_k, num_stages, threads, split_k)

        @T.macro
        def matmul(a, b, bias, c):
            with T.Kernel(T.ceildiv(n, block_n), T.ceildiv(m, block_m), threads=threads) as (
                bx,
                by,
            ):
                a_smem = T.alloc_shared(a_tile, dtype)
                b_smem = T.alloc_shared(b_tile, dtype)
                if out_dtype == dtype:
                    c_smem = T.alloc_shared((block_m, block_n), out_dtype)
                c_local = T.alloc_fragment((block_m, block_n), accum_dtype)
                # No swizzle: it faults with the warp-specialized pipeline.
                T.clear(c_local)
                m_start = by * block_m
                n_start = bx * block_n
                for ki in (
                    T.Pipelined(k_tiles, num_stages=stages) if k_tiles > 1 else T.serial(k_tiles)
                ):
                    k_start = ki * block_k
                    if a_exact:
                        if trans_a:
                            T.copy(
                                a[k_start : k_start + block_k, m_start : m_start + block_m],
                                a_smem,
                            )
                        else:
                            T.copy(
                                a[m_start : m_start + block_m, k_start : k_start + block_k],
                                a_smem,
                            )
                    elif trans_a:
                        for i, j in T.Parallel(block_k, block_m):
                            a_smem[i, j] = T.if_then_else(
                                k_start + i < k and m_start + j < m,
                                a[T.min(k_start + i, k - 1), T.min(m_start + j, m - 1)],
                                T.cast(0, dtype),
                            )
                    else:
                        for i, j in T.Parallel(block_m, block_k):
                            a_smem[i, j] = T.if_then_else(
                                m_start + i < m and k_start + j < k,
                                a[T.min(m_start + i, m - 1), T.min(k_start + j, k - 1)],
                                T.cast(0, dtype),
                            )
                    if b_exact:
                        if trans_b:
                            T.copy(
                                b[n_start : n_start + block_n, k_start : k_start + block_k],
                                b_smem,
                            )
                        else:
                            T.copy(
                                b[k_start : k_start + block_k, n_start : n_start + block_n],
                                b_smem,
                            )
                    elif trans_b:
                        for i, j in T.Parallel(block_n, block_k):
                            b_smem[i, j] = T.if_then_else(
                                n_start + i < n and k_start + j < k,
                                b[T.min(n_start + i, n - 1), T.min(k_start + j, k - 1)],
                                T.cast(0, dtype),
                            )
                    else:
                        for i, j in T.Parallel(block_k, block_n):
                            b_smem[i, j] = T.if_then_else(
                                k_start + i < k and n_start + j < n,
                                b[T.min(k_start + i, k - 1), T.min(n_start + j, n - 1)],
                                T.cast(0, dtype),
                            )
                    T.gemm(
                        a_smem,
                        b_smem,
                        c_local,
                        transpose_A=trans_a,
                        transpose_B=trans_b,
                        policy=T.GemmWarpPolicy.FullRow,
                    )
                if has_bias:
                    for i, j in T.Parallel(block_m, block_n):
                        c_local[i, j] += T.cast(bias[T.min(n_start + j, n - 1)], accum_dtype)
                if out_dtype == dtype:
                    T.copy(c_local, c_smem)
                    T.sync_threads()
                    if c_exact:
                        T.copy(
                            c_smem,
                            c[m_start : m_start + block_m, n_start : n_start + block_n],
                        )
                    else:
                        for i, j in T.Parallel(block_m, block_n):
                            if m_start + i < m and n_start + j < n:
                                c[m_start + i, n_start + j] = c_smem[i, j]
                else:
                    for i, j in T.Parallel(block_m, block_n):
                        if m_start + i < m and n_start + j < n:
                            c[m_start + i, n_start + j] = c_local[i, j]

        if has_bias:

            @T.prim_func
            def main_with_bias(
                a: T.Tensor(a_shape, dtype),
                b: T.Tensor(b_shape, dtype),
                bias: T.Tensor((n,), dtype),
                c: T.Tensor((m, n), out_dtype),
            ) -> None:
                matmul(a, b, bias, c)

            return main_with_bias

        @T.prim_func
        def dense_main(
            a: T.Tensor(a_shape, dtype),
            b: T.Tensor(b_shape, dtype),
            c: T.Tensor((m, n), out_dtype),
        ) -> None:
            matmul(a, b, None, c)

        return dense_main

    return func


class MusaGEMMKernel(GEMMCpAsyncKernel):
    """The general dense GEMM on MUSA, with the same call contract as the in-tree one."""

    devices = frozenset({"musa"})
    supported_archs = [31, 32]
    general = False

    def __init__(
        self,
        m: int,
        n: int,
        k: int,
        dtype,
        config: dict | None = None,
        trans_a: bool = False,
        trans_b: bool = False,
        device_index: int | None = None,
        out_dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__(
            m,
            n,
            k,
            dtype,
            config,
            trans_a=trans_a,
            trans_b=trans_b,
            device_index=device_index,
            out_dtype=out_dtype,
        )
        self.kernel = musa_gemm_kernel(
            m, n, k, trans_a, trans_b, self.dtype_str, out_dtype=self.out_dtype_str
        )

    def _launcher(self, cfg: dict, has_bias: bool) -> Callable:
        split_k = cfg.get("split_k", 1)
        if split_k == 1:
            builder = self.kernel
            if has_bias:
                builder = musa_gemm_kernel(
                    self.m,
                    self.n,
                    self.k,
                    self.trans_a,
                    self.trans_b,
                    self.dtype_str,
                    has_bias=True,
                    out_dtype=self.out_dtype_str,
                )
            return builder(**cfg)

        mainloop = CompiledProgram(self.kernel(**cfg))
        reduce = replace(
            splitk_reduce_kernel(
                split_k,
                self.m,
                self.n,
                self.dtype_str,
                has_bias=has_bias,
                out_dtype=self.out_dtype_str,
            ),
            target="musa",
            compile_flags=["-O3"],
        )
        reduce_program = CompiledProgram(reduce())

        def split(a, b, *bias):
            partials = mainloop(a, b)
            output = a.new_empty((self.m, self.n), dtype=self.out_dtype)
            reduce_program(partials, *bias, output)
            return output

        return split

    @property
    def default_config(self) -> dict:
        """Widen the tile once both operands fill it.

        2048-cubed fp16, one idle card: 64x64 runs 100.4 TFLOPS and 256x128x32/512/5 188.9
        (muBLAS 388). The tile must divide the shape: 128-wide columns on a 2112-wide N leave
        a ragged tail the masked copy gets wrong.
        """
        config = dict(super().default_config)
        exact = self.m % 256 == 0 and self.n % 128 == 0 and self.k % 32 == 0
        half_n = self.m % 256 == 0 and self.n % 64 == 0 and self.k % 32 == 0
        # A tile wider than the whole output leaves the card idle -- 33 blocks for a 2112-wide
        # N -- so those shapes slice K instead. Slicing pays for its fp32 workspace only while
        # M is small: 32x24576x4096 runs 0.30 ms unsliced and 0.22 with eight slices, while
        # 128x7168x2048 runs 0.053 unsliced and 0.092 with eight. The 256-row tile below loses
        # there too (0.053 -> 0.083), so it starts at 256 rows.
        if self.m <= 96 and self.k >= 4096 and self.k % 32 == 0 and self.k // 32 % 8 == 0:
            block_n = 64 if self.n >= 16384 else (128 if self.n % 128 == 0 else 64)
            if self.n % block_n == 0:
                config.update(
                    block_m=64, block_n=block_n, block_k=32, num_stages=4, threads=256, split_k=8
                )
                return config
        wide = self.m >= 256 and self.n >= 1024 and exact
        if wide or (min(self.m, self.n) >= 1024 and exact):
            # 512x36864x7168: 64x64 runs 4.0 ms and 256x128x32/512/5 0.95 (err 2, inside the
            # K-scaled tolerance). 256x256 overruns the dynamic shared-memory limit, and the
            # same tile loses at 128 rows (0.053 -> 0.083 on 128x7168x2048).
            config.update(block_m=256, block_n=128, block_k=32, num_stages=5, threads=512)
        elif min(self.m, self.n) >= 1024 and half_n:
            # 2112-wide outputs leave a 64-column tail: 256x64 keeps the wide M tile and
            # the whole N divides (ds-v3-prefill-qkv-a: 1.38 ms -> 0.76).
            config.update(block_m=256, block_n=64, block_k=32, num_stages=5, threads=512)
        return config

    def request_tune(self) -> None:
        return None
