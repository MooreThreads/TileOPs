"""Batched dense GEMM on MUSA.

The in-tree body pins shared layouts that MUSA's ``T.gemm`` rejects; this one
keeps the same grid and contract and lets ``T.gemm`` choose the layout.
"""

from collections.abc import Callable
from dataclasses import replace

import tilelang
import tilelang.language as T
import torch

from tileops._kernels.build_target import target_cache
from tileops._kernels.gemm.bmm import BMMFP8Kernel, BMMFP8TransposeKernel, BMMKernel
from tileops._kernels.gemm.call_spec import BMMCall, BMMFP8TransposeCall
from tileops.musa.kernels.gemm.bmm_large import musa_bmm_large_kernel
from tileops.musa.kernels.gemm.bmm_small import musa_bmm_ring_kernel

__all__ = [
    "MusaBMMFP8Kernel",
    "MusaBMMFP8TransposeKernel",
    "MusaBMMKernel",
    "musa_bmm_fp8_kernel",
    "musa_bmm_fp8_transpose_kernel",
    "musa_bmm_kernel",
]


@target_cache(maxsize=32)
def _empty_contraction(batch, m, n, dtype):
    """Write an empty reduction's additive identity without reading operands."""

    @T.prim_func
    def main(out: T.Tensor((batch, m, n), dtype)):
        with T.Kernel(T.ceildiv(batch * m * n, 256), threads=128) as block:
            for i in T.Parallel(256):
                index = block * 256 + i
                if index < batch * m * n:
                    out[index // (m * n), index // n % m, index % n] = T.cast(0, dtype)

    return tilelang.compile(main, target="musa", out_idx=[])


def musa_bmm_kernel(batch: int, m: int, n: int, k: int, dtype: str = "float16") -> Callable:
    """Pipelined batched GEMM ``C[b] = A[b] @ B[b]`` for MUSA tensor cores."""
    accum_dtype = "float"

    # Warp specialization needs every tile to be a plain T.copy: a masked tail is lowered
    # into the consumer branch and the producer never arrives (dense GEMM hung that way).
    # Shared-memory reuse stays off because the planner aliases c_smem onto the staging tile,
    # which the producer's in-flight TMA load races.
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
    ) -> Callable:
        k_tiles = (k + block_k - 1) // block_k
        stages = min(num_stages, k_tiles)
        a_exact = m % block_m == 0 and k % block_k == 0
        b_exact = n % block_n == 0 and k % block_k == 0
        c_exact = m % block_m == 0 and n % block_n == 0

        @T.prim_func
        def main(
            a: T.Tensor((batch, m, k), dtype),
            b: T.Tensor((batch, k, n), dtype),
            c: T.Tensor((batch, m, n), dtype),
        ) -> None:
            with T.Kernel(T.ceildiv(n, block_n), T.ceildiv(m, block_m), batch, threads=threads) as (
                bx,
                by,
                bz,
            ):
                a_smem = T.alloc_shared((block_m, block_k), dtype)
                b_smem = T.alloc_shared((block_k, block_n), dtype)
                c_smem = T.alloc_shared((block_m, block_n), dtype)
                c_local = T.alloc_fragment((block_m, block_n), accum_dtype)
                # No swizzle: it faults with the warp-specialized pipeline.
                T.clear(c_local)
                m_start = by * block_m
                n_start = bx * block_n
                for ki in T.Pipelined(k_tiles, num_stages=stages) if k_tiles > 1 else T.serial(1):
                    k_start = ki * block_k
                    if a_exact:
                        T.copy(
                            a[bz, m_start : m_start + block_m, k_start : k_start + block_k],
                            a_smem,
                        )
                    else:
                        for i, j in T.Parallel(block_m, block_k):
                            a_smem[i, j] = T.if_then_else(
                                m_start + i < m and k_start + j < k,
                                a[bz, T.min(m_start + i, m - 1), T.min(k_start + j, k - 1)],
                                T.cast(0, dtype),
                            )
                    if b_exact:
                        T.copy(
                            b[bz, k_start : k_start + block_k, n_start : n_start + block_n],
                            b_smem,
                        )
                    else:
                        for i, j in T.Parallel(block_k, block_n):
                            b_smem[i, j] = T.if_then_else(
                                k_start + i < k and n_start + j < n,
                                b[bz, T.min(k_start + i, k - 1), T.min(n_start + j, n - 1)],
                                T.cast(0, dtype),
                            )
                    T.gemm(a_smem, b_smem, c_local, policy=T.GemmWarpPolicy.FullRow)
                T.copy(c_local, c_smem)
                T.sync_threads()
                if c_exact:
                    T.copy(
                        c_smem,
                        c[bz, m_start : m_start + block_m, n_start : n_start + block_n],
                    )
                else:
                    for i, j in T.Parallel(block_m, block_n):
                        if m_start + i < m and n_start + j < n:
                            c[bz, m_start + i, n_start + j] = c_smem[i, j]

        return main

    return func


def musa_bmm_static_ring_kernel(batch: int, m: int, n: int, k: int, dtype: str) -> Callable:
    """Use constant barrier/buffer slots for each five-tile pipeline rotation."""

    @tilelang.jit(
        out_idx=[-1],
        pass_configs={
            "tl.disable_warp_specialized": True,
            "tl.disable_shared_memory_reuse": True,
            "tl.disable_thread_storage_sync": True,
        },
        compile_flags=["-O3", "-DENABLE_BF16"],
    )
    def func(
        block_m: int = 64,
        block_n: int = 64,
        block_k: int = 64,
        num_stages: int = 5,
        threads: int = 256,
    ) -> Callable:
        @T.prim_func
        def main(
            a: T.Tensor((batch, m, k), dtype),
            b: T.Tensor((batch, k, n), dtype),
            c: T.Tensor((batch, m, n), dtype),
        ) -> None:
            with T.Kernel(n // block_n, m // block_m, batch, threads=threads + 128) as (bx, by, bz):
                a_smem = T.alloc_shared((num_stages, block_m, block_k), dtype)
                b_smem = T.alloc_shared((num_stages, block_k, block_n), dtype)
                c_smem = T.alloc_shared((block_m, block_n), dtype)
                acc = T.alloc_fragment((block_m, block_n), "float32")
                ready = T.alloc_barrier([1] * num_stages)
                free = T.alloc_barrier([threads] * num_stages)
                compute_done = T.alloc_barrier(threads)
                output_ready = T.alloc_barrier(threads)
                T.sync_threads()
                with T.ws(0):
                    if T.get_thread_binding() == 0:
                        for rotation in T.serial(T.ceildiv(k // block_k, num_stages)):
                            for slot in T.unroll(num_stages, explicit=True):
                                ki = rotation * num_stages + slot
                                if ki < k // block_k:
                                    if rotation > 0:
                                        T.barrier_wait(free[slot], (rotation % 2) ^ 1)
                                    T.tma_copy(
                                        a[
                                            bz,
                                            by * block_m : (by + 1) * block_m,
                                            ki * block_k : (ki + 1) * block_k,
                                        ],
                                        a_smem[slot, :, :],
                                        barrier=ready[slot],
                                    )
                                    T.tma_copy(
                                        b[
                                            bz,
                                            ki * block_k : (ki + 1) * block_k,
                                            bx * block_n : (bx + 1) * block_n,
                                        ],
                                        b_smem[slot, :, :],
                                        barrier=ready[slot],
                                    )
                                    T.barrier_arrive(ready[slot])
                with T.ws(1, 2):
                    T.clear(acc)
                    for rotation in T.serial(T.ceildiv(k // block_k, num_stages)):
                        for slot in T.unroll(num_stages, explicit=True):
                            ki = rotation * num_stages + slot
                            if ki < k // block_k:
                                T.barrier_wait(ready[slot], rotation % 2)
                                T.gemm(
                                    a_smem[slot, :, :],
                                    b_smem[slot, :, :],
                                    acc,
                                    policy=T.GemmWarpPolicy.FullRow,
                                )
                                if ki + num_stages < k // block_k:
                                    T.barrier_arrive(free[slot])
                    T.barrier_arrive(compute_done)
                    T.barrier_wait(compute_done, 0)
                    T.copy(acc, c_smem)
                    T.barrier_arrive(output_ready)
                    T.barrier_wait(output_ready, 0)
                    T.copy(
                        c_smem,
                        c[bz, by * block_m : (by + 1) * block_m, bx * block_n : (bx + 1) * block_n],
                    )

        return main

    return func


def musa_bmm_fast_kernel(batch: int, m: int, n: int, k: int, dtype: str = "bfloat16") -> Callable:
    """Exact batched tiles with cache retention and direct fragment stores.

    Narrow decode outputs reuse B between M tiles; short-K square tiles amortize
    pipeline startup across more independent CTAs. Larger outputs keep the general
    kernel's shared-memory epilogue for coalesced stores.
    """

    @tilelang.jit(out_idx=[-1], compile_flags=["-O3", "-DENABLE_BF16"])
    def func(
        block_m: int = 64,
        block_n: int = 128,
        block_k: int = 32,
        num_stages: int = 3,
        threads: int = 256,
    ) -> Callable:
        tiles_m = m // block_m
        tiles_n = n // block_n
        k_tiles = k // block_k
        assert m % block_m == n % block_n == k % block_k == 0

        @T.prim_func
        def main(
            a: T.Tensor((batch, m, k), dtype),
            b: T.Tensor((batch, k, n), dtype),
            c: T.Tensor((batch, m, n), dtype),
        ) -> None:
            with T.Kernel(tiles_m * tiles_n, batch, threads=threads) as (bs, bz):
                bm = bs // tiles_n
                bn = bs % tiles_n
                a_smem = T.alloc_shared((block_m, block_k), dtype)
                b_smem = T.alloc_shared((block_k, block_n), dtype)
                c_local = T.alloc_fragment((block_m, block_n), "float")

                T.clear(c_local)
                for ki in T.Pipelined(k_tiles, num_stages=num_stages):
                    T.copy(
                        a[bz, bm * block_m, ki * block_k],
                        a_smem,
                        eviction_policy="evict_last",
                    )
                    T.copy(
                        b[bz, ki * block_k, bn * block_n],
                        b_smem,
                        eviction_policy="evict_last",
                    )
                    T.gemm(a_smem, b_smem, c_local)
                T.copy(c_local, c[bz, bm * block_m, bn * block_n])

        return main

    return func


_RESIDENT_M = 128
_RESIDENT_N = 64
_RESIDENT_TILES = 4
_RESIDENT_SLOTS = 2
_RESIDENT_SQUAD = 128


@tilelang.jit(
    target="musa",
    out_idx=[],
    compile_flags=["-O3", "-DENABLE_BF16"],
    pass_configs={
        "tl.disable_warp_specialized": True,
        "tl.disable_shared_memory_reuse": True,
        "tl.disable_thread_storage_sync": True,
    },
)
def _musa_bmm_resident_a(batch, rows, columns, depth, dtype):
    """Reuse one complete A panel across four N tiles, overlapping B copies with SQMMA."""
    group_width = _RESIDENT_N * _RESIDENT_TILES

    @T.prim_func
    def main(
        a: T.Tensor((batch, rows, depth), dtype),
        b: T.Tensor((batch, depth, columns), dtype),
        c: T.Tensor((batch, rows, columns), dtype),
    ):
        with T.Kernel(
            columns // group_width, rows // _RESIDENT_M, batch, threads=3 * _RESIDENT_SQUAD
        ) as (bx, by, bz):
            left = T.alloc_shared((_RESIDENT_M, depth), dtype)
            right = T.alloc_shared((_RESIDENT_SLOTS, depth, _RESIDENT_N), dtype)
            acc = T.alloc_fragment((_RESIDENT_M, _RESIDENT_N), "float32")
            left_ready = T.alloc_barrier([1])
            right_ready = T.alloc_barrier([1] * _RESIDENT_SLOTS)
            right_free = T.alloc_barrier([2 * _RESIDENT_SQUAD] * _RESIDENT_SLOTS)
            row = by * _RESIDENT_M
            base = bx * group_width
            with T.ws(0):
                if T.get_thread_binding() == 0:
                    T.tma_copy(
                        a[bz, row : row + _RESIDENT_M, :],
                        left,
                        barrier=left_ready[0],
                        outer_cache_policy="cache_persist",
                    )
                    T.barrier_arrive(left_ready[0])
                    for tile in T.unroll(_RESIDENT_TILES, explicit=True):
                        slot = tile % _RESIDENT_SLOTS
                        phase = tile // _RESIDENT_SLOTS
                        column = base + tile * _RESIDENT_N
                        if tile >= _RESIDENT_SLOTS:
                            T.barrier_wait(right_free[slot], phase ^ 1)
                        T.tma_copy(
                            b[bz, :, column : column + _RESIDENT_N],
                            right[slot, :, :],
                            barrier=right_ready[slot],
                            outer_cache_policy="cache_persist",
                        )
                        T.barrier_arrive(right_ready[slot])
            with T.ws(1, 2):
                T.barrier_wait(left_ready[0], 0)
                for tile in T.unroll(_RESIDENT_TILES, explicit=True):
                    slot = tile % _RESIDENT_SLOTS
                    phase = tile // _RESIDENT_SLOTS
                    column = base + tile * _RESIDENT_N
                    T.barrier_wait(right_ready[slot], phase)
                    T.gemm(
                        left,
                        right[slot, :, :],
                        acc,
                        policy=T.GemmWarpPolicy.FullRow,
                        clear_accum=True,
                    )
                    if tile + _RESIDENT_SLOTS < _RESIDENT_TILES:
                        T.barrier_arrive(right_free[slot])
                    T.copy(acc, c[bz, row : row + _RESIDENT_M, column : column + _RESIDENT_N])

    return main


def _can_use_resident_a(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor) -> bool:
    left, right, output = a.data_ptr(), b.data_ptr(), out.data_ptr()
    if (left | right | output) % 16:
        return False
    output_end = output + out.numel() * out.element_size()
    return all(
        output_end <= start or start + operand.numel() * operand.element_size() <= output
        for start, operand in ((left, a), (right, b))
    )


class MusaBMMKernel(BMMKernel):
    """The general batched GEMM on MUSA, with the in-tree kernel's call contract."""

    devices = frozenset({"musa"})
    supported_archs = [31, 32]
    general = False

    def __init__(self, call: BMMCall) -> None:
        super().__init__(call)
        batch, m, n, k, dtype = call.batch, call.m, call.n, call.k, call.dtype
        factory, self._packed_config = self._schedule()
        self.kernel = replace(factory(batch, m, n, k, self.dtype_str), out_idx=[])
        target = self.build_target
        group_width = _RESIDENT_N * _RESIDENT_TILES
        shared_bytes = 2 * k * (_RESIDENT_M + _RESIDENT_SLOTS * _RESIDENT_N)
        groups = batch * (m // _RESIDENT_M) * (n // group_width)
        self._resident_a = (
            target.arch == 31
            and dtype in (torch.float16, torch.bfloat16)
            and n >= 4 * m
            and m % _RESIDENT_M == n % group_width == k % 32 == 0
            and 0 < 3 * shared_bytes <= target.smem_budget
            and groups >= 3 * target.sm_count
        )

    def _schedule(self):
        """Choose tiles for operand reuse and the available output parallelism."""
        sm_count = self.build_target.sm_count

        def exact(block_m, block_n, block_k):
            return self.m % block_m == self.n % block_n == self.k % block_k == 0

        def fills_wave(block_m, block_n):
            return self.batch * (self.m // block_m) * (self.n // block_n) >= sm_count

        def tile(block_m, block_n, block_k, stages, threads, **options):
            return {
                "block_m": block_m,
                "block_n": block_n,
                "block_k": block_k,
                "num_stages": min(stages, self.k // block_k),
                "threads": threads,
                **options,
            }

        if self.m <= 128 and self.n >= 4 * self.m and self.k <= 8 * 32:
            block_m = 64 if self.m <= 64 else 128
            if exact(block_m, 64, 32):
                return musa_bmm_fast_kernel, tile(block_m, 64, 32, 4, 256)
        if exact(64, 128, 32) and fills_wave(64, 128):
            narrow_output = self.n <= 2 * 128 and self.k >= 8 * max(self.m, self.n)
            short_reduction = self.k <= 8 * 32
            if narrow_output or short_reduction:
                return musa_bmm_fast_kernel, tile(64, 128, 32, 3, 256)
        if exact(256, 128, 32) and fills_wave(256, 128) and self.k <= 16 * 32:
            return musa_bmm_ring_kernel, tile(
                256, 128, 32, 2, 512, clear_first=self.dtype_str == "bfloat16"
            )
        if (
            exact(256, 256, 64)
            and fills_wave(256, 256)
            and min(self.m, self.n) >= 2 * 256
            and self.k >= 16 * 64
        ):
            stages = 3 if self.k <= 32 * 64 else 2
            return musa_bmm_large_kernel, tile(256, 256, 64, stages, 512, direct_store=True)

        cfg = dict(super().default_config)
        if self.n <= 128 and self.k >= 1024:
            cfg.update(block_m=64, block_n=64, block_k=64, num_stages=5, threads=256)
        elif min(self.m, self.n) >= 256 and exact(256, 128, 32):
            cfg.update(block_m=256, block_n=128, block_k=32, num_stages=5, threads=512)
        else:
            cfg.update(block_k=64, num_stages=5, threads=256)
        return musa_bmm_kernel, cfg

    @property
    def default_config(self) -> dict:
        return self._schedule()[1]

    def request_tune(self) -> None:
        return None

    def _compile_packed(self, config: dict) -> Callable:
        return self.kernel(**config)

    def _compile_resident_a(self, config: dict) -> Callable:
        return _musa_bmm_resident_a.compile(self.batch, self.m, self.n, self.k, self.dtype_str)

    def forward(
        self, a: torch.Tensor, b: torch.Tensor, out: torch.Tensor | None = None
    ) -> torch.Tensor:
        if out is None:
            out = torch.empty((self.batch, self.m, self.n), device=a.device, dtype=self.dtype)
        packed = (
            out
            if out.is_contiguous()
            else torch.empty_like(out, memory_format=torch.contiguous_format)
        )
        if self.k == 0:
            if packed.numel():
                _empty_contraction(self.batch, self.m, self.n, self.dtype_str)(packed)
            return out if packed is out else out.copy_(packed)
        a = a.contiguous()
        compile_packed = self._compile_packed
        if (
            self._resident_a
            and self.config == self._packed_config
            and b.is_contiguous()
            and _can_use_resident_a(a, b, packed)
        ):
            compile_packed = self._compile_resident_a
        self.program(compile_packed)(a, b, packed)
        return out if packed is out else out.copy_(packed)


def musa_bmm_fp8_kernel(batch: int, m: int, n: int, k: int, dtype: str, out_dtype: str) -> Callable:
    """Pipelined batched FP8 GEMM with one per-tensor scale on each operand."""
    accum_dtype = "float"

    @tilelang.jit(
        out_idx=[-1],
        pass_configs={
            tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
            "tl.disable_warp_specialized": True,
        },
        compile_flags=["-O3", "-DENABLE_BF16"],
    )
    def func(
        block_m: int = 64,
        block_n: int = 64,
        block_k: int = 64,
        num_stages: int = 2,
        threads: int = 128,
    ) -> Callable:
        k_tiles = (k + block_k - 1) // block_k
        stages = min(num_stages, k_tiles)
        a_exact = m % block_m == 0 and k % block_k == 0
        b_exact = n % block_n == 0 and k % block_k == 0
        c_exact = m % block_m == 0 and n % block_n == 0

        @T.prim_func
        def main(
            a: T.Tensor((batch, m, k), dtype),
            b: T.Tensor((batch, n, k), dtype),
            scale_a: T.Tensor((1,), "float32"),
            scale_b: T.Tensor((1,), "float32"),
            c: T.Tensor((batch, m, n), out_dtype),
        ) -> None:
            with T.Kernel(T.ceildiv(n, block_n), T.ceildiv(m, block_m), batch, threads=threads) as (
                bx,
                by,
                bz,
            ):
                a_shared = T.alloc_shared((block_m, block_k), dtype)
                b_shared = T.alloc_shared((block_n, block_k), dtype)
                c_shared = T.alloc_shared((block_m, block_n), out_dtype)
                c_local = T.alloc_fragment((block_m, block_n), accum_dtype)
                m_start = by * block_m
                n_start = bx * block_n
                T.clear(c_local)
                for kk in T.Pipelined(k_tiles, num_stages=stages) if k_tiles > 1 else T.serial(1):
                    k_start = kk * block_k
                    if a_exact:
                        T.copy(
                            a[bz, m_start : m_start + block_m, k_start : k_start + block_k],
                            a_shared,
                        )
                    else:
                        for i, j in T.Parallel(block_m, block_k):
                            a_shared[i, j] = T.if_then_else(
                                (m_start + i < m) & (k_start + j < k),
                                a[bz, T.min(m_start + i, m - 1), T.min(k_start + j, k - 1)],
                                T.cast(0, dtype),
                            )
                    if b_exact:
                        T.copy(
                            b[bz, n_start : n_start + block_n, k_start : k_start + block_k],
                            b_shared,
                        )
                    else:
                        for i, j in T.Parallel(block_n, block_k):
                            b_shared[i, j] = T.if_then_else(
                                (n_start + i < n) & (k_start + j < k),
                                b[bz, T.min(n_start + i, n - 1), T.min(k_start + j, k - 1)],
                                T.cast(0, dtype),
                            )
                    T.gemm(
                        a_shared,
                        b_shared,
                        c_local,
                        transpose_B=True,
                        policy=T.GemmWarpPolicy.FullRow,
                    )
                for i, j in T.Parallel(block_m, block_n):
                    c_local[i, j] = c_local[i, j] * scale_a[0] * scale_b[0]
                T.copy(c_local, c_shared)
                T.sync_threads()
                if c_exact:
                    T.copy(
                        c_shared,
                        c[bz, m_start : m_start + block_m, n_start : n_start + block_n],
                    )
                else:
                    for i, j in T.Parallel(block_m, block_n):
                        if m_start + i < m and n_start + j < n:
                            c[bz, m_start + i, n_start + j] = c_shared[i, j]

        return main

    return func


class MusaBMMFP8Kernel(BMMFP8Kernel):
    """The general batched FP8 GEMM on MUSA, with the in-tree kernel's call contract."""

    devices = frozenset({"musa"})
    supported_archs = [31, 32]
    general = False

    def _build_program(self) -> None:
        self.kernel = musa_bmm_fp8_kernel(
            self.batch, self.m, self.n, self.k, self.dtype_str, self.out_dtype_str
        )

    def request_tune(self) -> None:
        return None

    def forward(self, a, b, scale_a, scale_b):
        if self.k == 0:
            out = torch.empty((self.batch, self.m, self.n), device=a.device, dtype=self.out_dtype)
            if out.numel():
                _empty_contraction(self.batch, self.m, self.n, self.out_dtype_str)(out)
            return out
        return super().forward(a, b, scale_a, scale_b)


def musa_bmm_fp8_transpose_kernel(batch: int, rows: int, cols: int, dtype: str) -> Callable:
    """Swap the last two axes of a contiguous FP8 tensor, staged through shared memory."""

    @tilelang.jit(out_idx=[-1], compile_flags=["-O3"])
    def func(block: int = 64, threads: int = 128) -> Callable:
        exact = rows % block == 0 and cols % block == 0

        @T.prim_func
        def main(
            src: T.Tensor((batch, rows, cols), dtype),
            dst: T.Tensor((batch, cols, rows), dtype),
        ) -> None:
            with T.Kernel(
                T.ceildiv(cols, block), T.ceildiv(rows, block), batch, threads=threads
            ) as (bx, by, bz):
                tile = T.alloc_shared((block, block), dtype)
                r0, c0 = by * block, bx * block
                if exact:
                    T.copy(src[bz, r0 : r0 + block, c0 : c0 + block], tile)
                else:
                    for i, j in T.Parallel(block, block):
                        if r0 + i < rows and c0 + j < cols:
                            tile[i, j] = src[bz, r0 + i, c0 + j]
                        else:
                            tile[i, j] = T.cast(0, dtype)
                T.sync_threads()
                for j, i in T.Parallel(block, block):
                    if (c0 + j < cols) and (r0 + i < rows):
                        dst[bz, c0 + j, r0 + i] = tile[i, j]

        return main

    return func


class MusaBMMFP8TransposeKernel(BMMFP8TransposeKernel):
    """The FP8 operand swap on MUSA."""

    devices = frozenset({"musa"})
    supported_archs = [31, 32]

    def __init__(self, call: BMMFP8TransposeCall) -> None:
        super().__init__(call)
        self.kernel = musa_bmm_fp8_transpose_kernel(
            call.batch, call.rows, call.cols, self.dtype_str
        )

    def request_tune(self) -> None:
        return None
