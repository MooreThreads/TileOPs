"""FP8 NT GEMM on MUSA.

The in-tree body pins a swizzled shared layout that MUSA's ``T.gemm`` rejects.
This one keeps the per-tensor and block128 scaling and lets ``T.gemm`` choose
the layout.
"""

from collections.abc import Callable

import tilelang
import tilelang.language as T
from tilelang.tileop.base import GemmWarpPolicy

from tileops._csrc import csrc_include
from tileops._kernels.gemm.fp8 import GEMMFP8BlockScaleKernel, GEMMFP8TensorScaleKernel
from tileops.musa.kernels.gemm import fp8_block_split

__all__ = [
    "MusaGEMMFP8BlockScaleKernel",
    "MusaGEMMFP8TensorScaleKernel",
    "musa_gemm_fp8_kernel",
]


def _tensor_scale_tme_tile(m, n, k, sm_count, *, narrow_tiles=False):
    """Choose aligned TME tiles, with narrower columns for an underfilled MP31 grid."""
    if k % 128 or k < 8 * 128:
        return None
    if m <= 32:
        if n % 128 == 0 and n // 128 >= 3 * sm_count // 4:
            return (32, 128, 128, 256, 3, False)
        narrow_ctas = n // 32
        if narrow_tiles and n % 32 == 0 and sm_count // 2 <= narrow_ctas <= sm_count:
            block_k = 128 if k % 256 else 256
            return (32, 32, block_k, 128, 4, False)
        return None
    if m <= 128:
        block_n = 64 if k >= 2 * n or n % 128 else 128
        if n % block_n == 0 and n // block_n >= sm_count // 2:
            return (128, block_n, 128, 256, 3, n // block_n >= 3 * sm_count // 4)
        return None

    panel = 4
    if m % 256 or k % (4 * 64):
        return None
    rows = m // 256
    if n % (panel * 256) == 0 and n >= 2 * k and rows * (n // 256) >= 4 * sm_count:
        return (256, 256, 64, 512, 4, True, panel, sm_count, False, 128)
    if rows % panel == 0 and n % 192 == 0 and k >= 2 * n and rows * (n // 192) >= 2 * sm_count:
        return (256, 192, 64, 384, 4, True, panel, 0, False, 128, True)
    return None


@tilelang.jit(
    out_idx=-1,
    target="musa",
    pass_configs={
        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
        tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
    },
)
def _tensor_scale_tme(
    m,
    n,
    k,
    dtype,
    out_dtype,
    has_bias,
    block_m,
    block_n,
    block_k,
    threads,
    stages,
    shared_store,
    panel=0,
    persistent_ctas=0,
    unroll_ring=False,
    tme_store_rows=0,
    static_slots=False,
    vector_store=False,
):
    tiles_m = T.ceildiv(m, block_m)
    tiles_n = T.ceildiv(n, block_n)
    cta_count = persistent_ctas or tiles_m * tiles_n
    k_tiles = k // block_k
    groups = tuple(range(1, threads // 128 + 1))
    cache_a = "cache_persist" if m <= 128 else None
    cache_b_inner = "cache_once" if m <= 128 else None
    cache_b_outer = "cache_none" if m <= 128 else None
    policy = GemmWarpPolicy.Square if block_m >= 256 else GemmWarpPolicy.FullRow
    if persistent_ctas and not vector_store:
        policy = GemmWarpPolicy.FullCol
    if vector_store:
        acc_layout = T.Fragment(
            (block_m, block_n),
            forward_fn=lambda row, col: (
                col // 128 * 256 + row // 128 * 128 + row % 16 * 8 + col % 8,
                row % 128 // 16 * 16 + col % 128 // 8,
            ),
        )

    @T.macro
    def store(a, alpha, bias, out, row, col, bias_col):
        for i, j in T.Parallel(block_m, block_n):
            if row + i < m:
                out[row + i, col + j] = a[i, j] * alpha

    @T.macro
    def store_bias(a, alpha, bias, out, row, col, bias_col):
        for i, j in T.Parallel(block_m, block_n):
            if row + i < m:
                out[row + i, col + j] = a[i, j] * alpha + bias[bias_col + j]

    epilogue = store_bias if has_bias else store

    @T.macro
    def load_tile(a, b, a_shared, b_shared, ready, row, col, step, slot):
        T.tma_copy(
            a[row : row + block_m, step * block_k : (step + 1) * block_k],
            a_shared[slot, :, :],
            barrier=ready[slot],
            inner_cache_policy=cache_a,
            outer_cache_policy=cache_a,
        )
        T.tma_copy(
            b[col : col + block_n, step * block_k : (step + 1) * block_k],
            b_shared[slot, :, :],
            barrier=ready[slot],
            inner_cache_policy=cache_b_inner,
            outer_cache_policy=cache_b_outer,
        )
        T.barrier_arrive(ready[slot])

    @T.macro
    def accumulate(a_shared, b_shared, acc, ready, released, slot, phase):
        T.barrier_wait(ready[slot], phase)
        T.gemm(
            a_shared[slot, :, :],
            b_shared[slot, :, :],
            acc,
            transpose_B=True,
            wg_wait=-1,
            policy=policy,
        )
        T.wait_sqmma()
        T.barrier_arrive(released[slot])

    @T.macro
    def store_vector(acc, alpha, out, row, col):
        lane = T.get_thread_binding() - 128
        first_row = lane // 128 % 2 * 128 + lane % 128 // 8
        cc = lane // 256 * 128 + lane % 8
        for stripe in T.unroll(8, explicit=True):
            rr = first_row + stripe * 16
            T.call_extern(
                "handle",
                "tileops::fp8_store_bf16_16",
                T.address_of(out[row + rr, col + cc]),
                alpha,
                acc[rr, cc],
                acc[rr, cc + 8],
                acc[rr, cc + 16],
                acc[rr, cc + 24],
                acc[rr, cc + 32],
                acc[rr, cc + 40],
                acc[rr, cc + 48],
                acc[rr, cc + 56],
                acc[rr, cc + 64],
                acc[rr, cc + 72],
                acc[rr, cc + 80],
                acc[rr, cc + 88],
                acc[rr, cc + 96],
                acc[rr, cc + 104],
                acc[rr, cc + 112],
                acc[rr, cc + 120],
            )

    @T.macro
    def compute(a, b, scale_a, scale_b, bias, out):
        with T.Kernel(cta_count, threads=threads + 128) as cta:
            a_shared = T.alloc_shared((stages, block_m, block_k), dtype)
            b_shared = T.alloc_shared((stages, block_n, block_k), dtype)
            acc = T.alloc_fragment((block_m, block_n), "float32")
            ready = T.alloc_barrier([1] * stages)
            released = T.alloc_barrier([threads] * stages)
            if vector_store:
                T.annotate_layout({acc: acc_layout})
            for task_group in T.serial(T.ceildiv(tiles_m * tiles_n, cta_count)):
                worker = cta + task_group * cta_count
                if worker < tiles_m * tiles_n:
                    if persistent_ctas:
                        col = (worker % panel + worker // (panel * tiles_m) * panel) * block_n
                        row = worker // panel % tiles_m * block_m
                    elif panel:
                        row = (worker % panel + worker // (panel * tiles_n) * panel) * block_m
                        col = worker // panel % tiles_n * block_n
                    else:
                        row, col = worker % tiles_m * block_m, worker // tiles_m * block_n
                    with T.ws(0):
                        if T.get_thread_binding() == 0:
                            if persistent_ctas or static_slots:
                                if vector_store and task_group == 0:
                                    for slot in T.unroll(stages, explicit=True):
                                        load_tile(
                                            a, b, a_shared, b_shared, ready, row, col, slot, slot
                                        )
                                for rotation in (
                                    T.unroll(k_tiles // stages, explicit=True)
                                    if unroll_ring
                                    else T.serial(1 if vector_store else 0, k_tiles // stages)
                                ):
                                    for slot in T.unroll(stages, explicit=True):
                                        turn = task_group * (k_tiles // stages) + rotation
                                        if vector_store or turn > 0:
                                            T.barrier_wait(released[slot], (turn % 2) ^ 1)
                                        load_tile(
                                            a,
                                            b,
                                            a_shared,
                                            b_shared,
                                            ready,
                                            row,
                                            col,
                                            rotation * stages + slot,
                                            slot,
                                        )
                                if vector_store:
                                    next_worker = worker + cta_count
                                    if next_worker < tiles_m * tiles_n:
                                        next_tile_col = (
                                            next_worker % panel
                                            + next_worker // (panel * tiles_m) * panel
                                        )
                                        next_col = next_tile_col * block_n
                                        next_row = next_worker // panel % tiles_m * block_m
                                        next_turn = (task_group + 1) * (k_tiles // stages)
                                        for slot in T.unroll(stages, explicit=True):
                                            T.barrier_wait(released[slot], (next_turn % 2) ^ 1)
                                            load_tile(
                                                a,
                                                b,
                                                a_shared,
                                                b_shared,
                                                ready,
                                                next_row,
                                                next_col,
                                                slot,
                                                slot,
                                            )
                            else:
                                for step in T.serial(k_tiles):
                                    slot, phase = step % stages, step // stages % 2
                                    if step >= stages:
                                        T.barrier_wait(released[slot], phase ^ 1)
                                    load_tile(a, b, a_shared, b_shared, ready, row, col, step, slot)
                    with T.ws(*groups):
                        T.clear(acc)
                        if persistent_ctas or static_slots:
                            for rotation in (
                                T.unroll(k_tiles // stages, explicit=True)
                                if unroll_ring
                                else T.serial(k_tiles // stages)
                            ):
                                for slot in T.unroll(stages, explicit=True):
                                    turn = task_group * (k_tiles // stages) + rotation
                                    accumulate(
                                        a_shared, b_shared, acc, ready, released, slot, turn % 2
                                    )
                        else:
                            for step in T.serial(k_tiles):
                                slot, phase = step % stages, step // stages % 2
                                accumulate(a_shared, b_shared, acc, ready, released, slot, phase)
                        alpha = scale_a[0, 0] * scale_b[0, 0]
                        if vector_store:
                            store_vector(acc, alpha, out, row, col)
                        elif tme_store_rows:
                            output_tile = T.alloc_shared((tme_store_rows, block_n), out_dtype)
                            for part in T.serial(block_m // tme_store_rows):
                                for row_idx, col_idx in T.Parallel(block_m, block_n):
                                    if row_idx // tme_store_rows == part:
                                        value = acc[row_idx, col_idx] * alpha
                                        if has_bias:
                                            value = value + bias[col + col_idx]
                                        output_tile[row_idx % tme_store_rows, col_idx] = value
                                T.sync_threads(8, threads)
                                store_row = row + part * tme_store_rows
                                T.tma_copy(
                                    output_tile,
                                    out[
                                        store_row : store_row + tme_store_rows, col : col + block_n
                                    ],
                                    outer_cache_policy="cache_none",
                                )
                                if T.get_thread_binding() == 128:
                                    T.tma_store_wait()
                                T.sync_threads(8, threads)
                        elif persistent_ctas:
                            store_m = block_m // 4
                            output_tile = T.alloc_shared((2, store_m, block_n), out_dtype)
                            for half in T.serial(2):
                                for row_idx, col_idx in T.Parallel(block_m, block_n):
                                    if row_idx // (2 * store_m) == half:
                                        value = acc[row_idx, col_idx] * alpha
                                        if has_bias:
                                            value = value + bias[col + col_idx]
                                        output_tile[
                                            row_idx // store_m % 2, row_idx % store_m, col_idx
                                        ] = value
                                T.sync_threads(8, threads)
                                for slot in T.unroll(2, explicit=True):
                                    store_row = row + (half * 2 + slot) * store_m
                                    T.tma_copy(
                                        output_tile[slot, :, :],
                                        out[store_row : store_row + store_m, col : col + block_n],
                                        outer_cache_policy="cache_none",
                                    )
                                if T.get_thread_binding() == 128:
                                    T.tma_store_wait()
                                T.sync_threads(8, threads)
                        elif shared_store:
                            output_tile = T.alloc_shared((block_m, block_n), out_dtype)
                            epilogue(acc, alpha, bias, output_tile, 0, 0, col)
                            T.sync_threads(8, threads)
                            T.copy(
                                output_tile,
                                out[row : row + block_m, col : col + block_n],
                                coalesced_width=8,
                                disable_tma=True,
                            )
                        else:
                            epilogue(acc, alpha, bias, out, row, col, col)
                if vector_store:
                    T.sync_threads()

    if has_bias:

        @T.prim_func
        def main_bias(
            a: T.Tensor((m, k), dtype),
            b: T.Tensor((n, k), dtype),
            scale_a: T.Tensor((1, 1), "float32"),
            scale_b: T.Tensor((1, 1), "float32"),
            bias: T.Tensor((n,), out_dtype),
            out: T.Tensor((m, n), out_dtype),
        ):
            compute(a, b, scale_a, scale_b, bias, out)

        return main_bias

    @T.prim_func
    def main(
        a: T.Tensor((m, k), dtype),
        b: T.Tensor((n, k), dtype),
        scale_a: T.Tensor((1, 1), "float32"),
        scale_b: T.Tensor((1, 1), "float32"),
        out: T.Tensor((m, n), out_dtype),
    ):
        compute(a, b, scale_a, scale_b, None, out)

    if vector_store:
        return main.with_attr(
            "tilelang_compile_flags", csrc_include("gemm_fp8_store.h", backend="musa")
        )
    return main


def musa_gemm_fp8_kernel(
    m: int,
    n: int,
    k: int,
    dtype: str,
    out_dtype: str,
    block_scaled: bool,
    has_bias: bool = False,
    b_scale_rows: int = 1,
) -> Callable:
    """FP8 NT GEMM ``d = (a * s_a) @ (b * s_b)^T (+ bias)`` for MUSA tensor cores."""
    accum_dtype = "float"

    @tilelang.jit(
        out_idx=[-1],
        pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True},
        compile_flags=["-O3", "-DENABLE_BF16"],
    )
    def func(
        block_m: int = 128,
        block_n: int = 128,
        block_k: int = 128,
        num_stages: int = 2,
        threads: int = 256,
    ) -> Callable:
        if block_scaled:
            if block_k > 128:
                raise ValueError(f"block_k must be <= 128 for block128 scaling, got {block_k}")
            if 128 % block_k != 0:
                raise ValueError(f"128 must be divisible by block_k, got {block_k}")
        k_tiles = (k + block_k - 1) // block_k
        stages = min(num_stages, k_tiles)
        scale_k = (k + 127) // 128 if block_scaled else 1
        scale_a_shape = (m, scale_k) if block_scaled else (1, 1)
        scale_b_shape = (-(-n // b_scale_rows), scale_k) if block_scaled else (1, 1)

        @T.prim_func
        def main(
            a: T.Tensor((m, k), dtype),
            b: T.Tensor((n, k), dtype),
            scale_a: T.Tensor(scale_a_shape, "float32"),
            scale_b: T.Tensor(scale_b_shape, "float32"),
            c: T.Tensor((m, n), out_dtype),
        ) -> None:
            with T.Kernel(T.ceildiv(n, block_n), T.ceildiv(m, block_m), threads=threads) as (
                bx,
                by,
            ):
                a_shared = T.alloc_shared((block_m, block_k), dtype)
                b_shared = T.alloc_shared((block_n, block_k), dtype)
                c_local = T.alloc_fragment((block_m, block_n), accum_dtype)
                partial = T.alloc_fragment((block_m, block_n), accum_dtype)
                if block_scaled:
                    scale_a_local = T.alloc_fragment((block_m,), accum_dtype)
                    scale_b_local = T.alloc_fragment((block_n,), accum_dtype)
                m_start = by * block_m
                n_start = bx * block_n
                T.clear(c_local)
                for kk in T.Pipelined(k_tiles, num_stages=stages) if k_tiles > 1 else T.serial(1):
                    k_start = kk * block_k
                    for i, j in T.Parallel(block_m, block_k):
                        a_shared[i, j] = T.if_then_else(
                            (m_start + i < m) & (k_start + j < k),
                            a[T.min(m_start + i, m - 1), T.min(k_start + j, k - 1)],
                            T.cast(0, dtype),
                        )
                    for i, j in T.Parallel(block_n, block_k):
                        b_shared[i, j] = T.if_then_else(
                            (n_start + i < n) & (k_start + j < k),
                            b[T.min(n_start + i, n - 1), T.min(k_start + j, k - 1)],
                            T.cast(0, dtype),
                        )
                    if block_scaled:
                        scale_idx = k_start // 128
                        for i in T.Parallel(block_m):
                            scale_a_local[i] = T.if_then_else(
                                m_start + i < m, scale_a[m_start + i, scale_idx], 0.0
                            )
                        for j in T.Parallel(block_n):
                            scale_b_local[j] = T.if_then_else(
                                n_start + j < n,
                                scale_b[(n_start + j) // b_scale_rows, scale_idx],
                                0.0,
                            )
                    T.clear(partial)
                    T.gemm(
                        a_shared,
                        b_shared,
                        partial,
                        transpose_B=True,
                        policy=T.GemmWarpPolicy.FullRow,
                    )
                    if block_scaled:
                        for i, j in T.Parallel(block_m, block_n):
                            if m_start + i < m and n_start + j < n:
                                c_local[i, j] += partial[i, j] * scale_a_local[i] * scale_b_local[j]
                    else:
                        for i, j in T.Parallel(block_m, block_n):
                            c_local[i, j] += partial[i, j]
                for i, j in T.Parallel(block_m, block_n):
                    if m_start + i < m and n_start + j < n:
                        if block_scaled:
                            c[m_start + i, n_start + j] = c_local[i, j]
                        else:
                            c[m_start + i, n_start + j] = (
                                c_local[i, j] * scale_a[0, 0] * scale_b[0, 0]
                            )

        @T.prim_func
        def main_bias(
            a: T.Tensor((m, k), dtype),
            b: T.Tensor((n, k), dtype),
            scale_a: T.Tensor(scale_a_shape, "float32"),
            scale_b: T.Tensor(scale_b_shape, "float32"),
            bias: T.Tensor((n,), out_dtype),
            c: T.Tensor((m, n), out_dtype),
        ) -> None:
            with T.Kernel(T.ceildiv(n, block_n), T.ceildiv(m, block_m), threads=threads) as (
                bx,
                by,
            ):
                a_shared = T.alloc_shared((block_m, block_k), dtype)
                b_shared = T.alloc_shared((block_n, block_k), dtype)
                c_local = T.alloc_fragment((block_m, block_n), accum_dtype)
                partial = T.alloc_fragment((block_m, block_n), accum_dtype)
                if block_scaled:
                    scale_a_local = T.alloc_fragment((block_m,), accum_dtype)
                    scale_b_local = T.alloc_fragment((block_n,), accum_dtype)
                m_start = by * block_m
                n_start = bx * block_n
                T.clear(c_local)
                for kk in T.Pipelined(k_tiles, num_stages=stages) if k_tiles > 1 else T.serial(1):
                    k_start = kk * block_k
                    for i, j in T.Parallel(block_m, block_k):
                        a_shared[i, j] = T.if_then_else(
                            (m_start + i < m) & (k_start + j < k),
                            a[T.min(m_start + i, m - 1), T.min(k_start + j, k - 1)],
                            T.cast(0, dtype),
                        )
                    for i, j in T.Parallel(block_n, block_k):
                        b_shared[i, j] = T.if_then_else(
                            (n_start + i < n) & (k_start + j < k),
                            b[T.min(n_start + i, n - 1), T.min(k_start + j, k - 1)],
                            T.cast(0, dtype),
                        )
                    if block_scaled:
                        scale_idx = k_start // 128
                        for i in T.Parallel(block_m):
                            scale_a_local[i] = T.if_then_else(
                                m_start + i < m, scale_a[m_start + i, scale_idx], 0.0
                            )
                        for j in T.Parallel(block_n):
                            scale_b_local[j] = T.if_then_else(
                                n_start + j < n,
                                scale_b[(n_start + j) // b_scale_rows, scale_idx],
                                0.0,
                            )
                    T.clear(partial)
                    T.gemm(
                        a_shared,
                        b_shared,
                        partial,
                        transpose_B=True,
                        policy=T.GemmWarpPolicy.FullRow,
                    )
                    if block_scaled:
                        for i, j in T.Parallel(block_m, block_n):
                            if m_start + i < m and n_start + j < n:
                                c_local[i, j] += partial[i, j] * scale_a_local[i] * scale_b_local[j]
                    else:
                        for i, j in T.Parallel(block_m, block_n):
                            c_local[i, j] += partial[i, j]
                for i, j in T.Parallel(block_m, block_n):
                    if m_start + i < m and n_start + j < n:
                        if block_scaled:
                            c[m_start + i, n_start + j] = c_local[i, j] + bias[n_start + j]
                        else:
                            c[m_start + i, n_start + j] = (
                                c_local[i, j] * scale_a[0, 0] * scale_b[0, 0] + bias[n_start + j]
                            )

        return main_bias if has_bias else main

    return func


class _MusaGEMMFP8Kernel:
    devices = frozenset({"musa"})
    supported_archs = [31, 32]
    general = False

    @property
    def default_config(self) -> dict:
        return {
            "block_m": 128,
            "block_n": 128,
            "block_k": 128,
            "num_stages": 2,
            "threads": 256,
        }

    def _launcher(self, cfg: dict, has_bias: bool) -> Callable:
        from tileops._kernels.kernel_base import CompiledProgram

        compiled = CompiledProgram(
            musa_gemm_fp8_kernel(
                self.m,
                self.n,
                self.k,
                self.dtype_str,
                self.out_dtype_str,
                self.BLOCK_SCALED,
                has_bias=has_bias,
                b_scale_rows=self.b_scale_rows,
            )(**cfg)
        )
        if has_bias:
            return compiled
        return lambda a, b, scale_a, scale_b, bias: compiled(a, b, scale_a, scale_b)

    def request_tune(self) -> None:
        return None


class MusaGEMMFP8TensorScaleKernel(_MusaGEMMFP8Kernel, GEMMFP8TensorScaleKernel):
    """Per-tensor FP8 scales on MUSA."""

    def _launcher(self, cfg: dict, has_bias: bool) -> Callable:
        from tileops._kernels.kernel_base import CompiledProgram

        if cfg != self.default_config:
            return super()._launcher(cfg, has_bias)
        sm_count = self.build_target.sm_count
        tile = _tensor_scale_tme_tile(
            self.m, self.n, self.k, sm_count, narrow_tiles=self.build_target.arch == 31
        )
        if tile is None:
            return super()._launcher(cfg, has_bias)
        supports_vector_store = (
            not has_bias
            and self.dtype_str == "float8_e4m3fn"
            and self.out_dtype_str == "bfloat16"
            and self.build_target.arch == 31
        )
        wide_store = supports_vector_store and tile[:5] == (256, 256, 64, 512, 4)
        if wide_store:
            block_m, block_n, _, threads, _, _, panel, ctas, *_ = tile
            tile = (block_m, block_n, 128, threads, 2, False, panel, ctas)
        compiled = CompiledProgram(
            _tensor_scale_tme(
                self.m,
                self.n,
                self.k,
                self.dtype_str,
                self.out_dtype_str,
                has_bias,
                *tile,
                vector_store=wide_store,
            )
        )
        if has_bias:
            return compiled
        return lambda a, b, scale_a, scale_b, bias: compiled(a, b, scale_a, scale_b)


class MusaGEMMFP8BlockScaleKernel(_MusaGEMMFP8Kernel, GEMMFP8BlockScaleKernel):
    """Block128 FP8 scales on MUSA."""

    def _launcher(self, cfg: dict, has_bias: bool) -> Callable:
        from tileops._kernels.kernel_base import CompiledProgram

        target = self.build_target
        if (
            has_bias
            or cfg != self.default_config
            or target.arch != 31
            or self.dtype_str != "float8_e4m3fn"
            or self.out_dtype_str != "bfloat16"
        ):
            return super()._launcher(cfg, has_bias)
        m, n, k = self.m, self.n, self.k
        splits = fp8_block_split.split_count(m, n, k, target.sm_count)
        if splits == 1:
            return super()._launcher(cfg, has_bias)

        partials = CompiledProgram(
            fp8_block_split.partials(m, n, k, splits, self.b_scale_rows, self.dtype_str)
        )
        merge = CompiledProgram(fp8_block_split.merge(m, n, splits, self.out_dtype_str))

        def launch(a, b, scale_a, scale_b, bias):
            return merge(partials(a, b, scale_a, scale_b).view(splits, m * n)).view(m, n)

        return launch
