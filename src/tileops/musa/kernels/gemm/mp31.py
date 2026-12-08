"""MP31 dense GEMM kernels."""

from typing import Any

import tilelang
import tilelang.language as T
import torch
from tilelang.tileop.base import GemmWarpPolicy

from tileops._kernels.constants import VECTOR_ACCESS_BYTES
from tileops.musa.kernels.gemm.dense import MusaGEMMKernel

__all__ = ["Mp31GemmKernel"]

_PASS_CONFIGS = {
    tilelang.PassConfigKey.TL_ENABLE_MUSA_TMA_PREFETCH: False,
    tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
}

_PASS_CONFIGS_TME = {
    tilelang.PassConfigKey.TL_ENABLE_MUSA_TMA_PREFETCH: True,
    tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: False,
    tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: False,
    tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
}
_NARROW_FP32_TILE = (64, 16, 128)
_TN_TILE = (64, 256, 64)
_NT_GEMV_TILE = (32, 128, 128)
_NT_GEMV_STAGES = 3


def mp31_schedule(m: int, n: int, k: int, sm_count: int) -> dict[str, Any]:
    """Return the tile configuration selected for one MP31 GEMM shape."""
    column_tiles = (n + 127) // 128
    narrow_grid = column_tiles < sm_count // 2
    deep_reduction = k >= 2 * n
    if (
        64 <= m <= 128
        and m % 64 == 0
        and n % 128 == 0
        and 8 * column_tiles >= 7 * sm_count
        and k <= 64 * 64
    ):
        block_m, block_n, block_k = m, 128, 64
        threads, stages = 128, 4
        policy = GemmWarpPolicy.FullRow
    elif (
        m >= 2 * 64
        and m % 64 == 0
        and n % 96 == 0
        and (m // 64) * (n // 96) <= sm_count
        and narrow_grid
        and deep_reduction
        and k % 128 == 0
    ):
        block_m, block_n, block_k = 64, 96, 128
        threads, stages = 128, 3
        policy = GemmWarpPolicy.Square
    elif m >= 4 * 256 and m % 256 == 0 and n % 256 != 0 and n % 192 == 0 and k >= 64 * 64:
        block_m, block_n, block_k = 256, 192, 64
        threads, stages = 384, 2
        policy = GemmWarpPolicy.Square
    elif min(m, n) >= 2 * 256 and (m // 256) * (n // 256) < sm_count // 2 and k <= 16 * 64:
        block_m, block_n, block_k = 128, 256, 64
        threads, stages = 256, 3
        policy = GemmWarpPolicy.FullCol
    elif m >= 256 and n >= 256:
        block_m, block_n, block_k = 256, 256, 64
        threads, stages = 256, 2
        policy = GemmWarpPolicy.Square
    elif m < 16:
        block_m, block_n, block_k = 16, 64, 128
        threads, stages = 256, 2
        policy = GemmWarpPolicy.FullRow
    elif m <= 16:
        block_m, block_n, block_k = 16, 128, 128
        threads, stages = 128, 2 if not narrow_grid and k >= 32 * 128 else 3
        policy = GemmWarpPolicy.FullRow
    elif m <= 32:
        block_m, block_n, block_k = 32, 128, 64
        threads, stages = 128, 4 if not narrow_grid and k >= 32 * 128 else 3
        policy = GemmWarpPolicy.FullRow
    elif m <= 64:
        block_m, block_n, block_k = 64, 64, 64
        threads, stages = 128, 3
        policy = GemmWarpPolicy.FullRow
    elif m <= 96:
        block_m, block_n, block_k = 96, 64, 64
        threads, stages = 128, 4 if narrow_grid and deep_reduction else 3
        policy = GemmWarpPolicy.FullRow
    elif m < 1024:
        block_n = 64 if n <= 4096 else 128
        block_m, block_k = 128, 64
        threads, stages = 128, 3
        policy = GemmWarpPolicy.FullRow
    else:
        block_m, block_n, block_k = 128, 256, 64
        threads, stages = 512, 3
        policy = GemmWarpPolicy.FullCol
    if n < block_n:
        block_n = 64 if n <= 64 else 128
    return {
        "block_M": block_m,
        "block_N": block_n,
        "block_K": block_k,
        "threads": threads,
        "policy": policy,
        "num_stages": stages,
        "split_k": 1,
    }


@tilelang.jit(out_idx=[-1], target="musa", pass_configs=_PASS_CONFIGS)
def _gemm_nn(
    M,
    N,
    K,
    block_M,
    block_N,
    block_K,
    threads,
    policy,
    num_stages,
    split_k,
    dtype,
    accum_dtype="float32",
):
    @T.prim_func
    def mp31_nn(A: T.Tensor((M, K), dtype), B: T.Tensor((K, N), dtype), C: T.Tensor((M, N), dtype)):
        with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=threads) as (bx, by):
            a_shared = T.alloc_shared((block_M, block_K), dtype)
            b_shared = T.alloc_shared((block_K, block_N), dtype)
            c_local = T.alloc_fragment((block_M, block_N), accum_dtype)
            c_shared = T.alloc_shared((block_M, block_N), dtype)
            T.use_swizzle(10)
            T.clear(c_local)
            for ko in T.Pipelined(T.ceildiv(K, block_K), num_stages=num_stages):
                T.copy(A[by * block_M, ko * block_K], a_shared)
                T.copy(B[ko * block_K, bx * block_N], b_shared)
                T.gemm(a_shared, b_shared, c_local, policy=policy)
            T.copy(c_local, c_shared)
            T.copy(c_shared, C[by * block_M, bx * block_N])

    return mp31_nn


class Mp31GemmKernel(MusaGEMMKernel):
    """MP31 NN/NT schedule with the existing MUSA kernel as fallback."""

    def __init__(
        self,
        m,
        n,
        k,
        dtype,
        config=None,
        trans_a=False,
        trans_b=False,
        device_index=None,
        out_dtype=None,
    ):
        super().__init__(m, n, k, dtype, config, trans_a, trans_b, device_index, out_dtype)
        self._sm_count = self.build_target.sm_count
        self._mp31_config = mp31_schedule(m, n, k, self._sm_count)
        gemv_m, gemv_n, gemv_k = _NT_GEMV_TILE
        gemv_bytes = _NT_GEMV_STAGES * (gemv_m + gemv_n) * gemv_k * dtype.itemsize
        self._nt_bias_gemv = (
            config is None
            and self.build_target.arch == 31
            and not trans_a
            and trans_b
            and dtype == self.out_dtype == torch.bfloat16
            and m == 1
            and gemv_bytes <= self.build_target.smem_budget
            and n % gemv_n == k % gemv_k == 0
            and k // gemv_k >= 2 * _NT_GEMV_STAGES
            and (self._sm_count + 1) // 2 <= n // gemv_n <= self._sm_count
        )
        self._compact_tiny_m = m <= self._mp31_config["block_M"] // 8
        column_tiles = (n + 127) // 128
        self._narrow_nt_tme = (
            trans_b
            and m % 128 == 0
            and column_tiles >= self._sm_count // 2
            and (m // 128) * column_tiles < self._sm_count
            and k >= 2 * n
            and n % 8 == 0
        )
        if self._narrow_nt_tme:
            self._mp31_config.update(
                block_M=128,
                block_N=96,
                block_K=64,
                threads=128,
                policy=GemmWarpPolicy.FullRow,
                num_stages=4,
            )
        self._ragged_nt = (
            not trans_a
            and trans_b
            and m >= 256
            and m % 256 == 0
            and n >= 128
            and n % 64 != 0
            and k % 64 == 0
        )
        if self._ragged_nt:
            self._mp31_config.update(
                block_M=256,
                block_N=128,
                block_K=64,
                threads=256,
                policy=GemmWarpPolicy.Square,
                num_stages=2,
            )
        tile = self._mp31_config
        if trans_b and dtype == torch.bfloat16 and (tile["block_N"], tile["block_K"]) == (96, 128):
            tile["num_stages"] = 4
        if (
            not trans_a
            and not trans_b
            and dtype == torch.bfloat16
            and (tile["block_M"], tile["block_N"], tile["block_K"]) == (128, 256, 64)
            and m % 256 == n % 128 == 0
        ):
            tile.update(block_M=256, block_N=128, policy=GemmWarpPolicy.FullRow)
        narrow_m, narrow_n, panel_k = _NARROW_FP32_TILE
        self._narrow_fp32_nt = (
            config is None
            and not trans_a
            and trans_b
            and dtype == torch.bfloat16
            and self.out_dtype == torch.float32
            and m % narrow_m == n % narrow_n == k % panel_k == 0
            and n % tile["block_N"] != 0
            and k >= max(4 * panel_k, 2 * n)
            and (m // narrow_m) * (n // narrow_n) <= self._sm_count
        )
        tn_m, tn_n, tn_k = _TN_TILE
        self._tn_tme = (
            config is None
            and trans_a
            and not trans_b
            and dtype == self.out_dtype == torch.bfloat16
            and m % tn_m == n % tn_n == k % tn_k == 0
            and k >= 8 * tn_k
            and (m // tn_m) * (n // tn_n) >= 4 * self._sm_count
        )
        self._aliased_epilogue = self._aliased_schedule() if trans_b else None
        tiny = m < 16 and trans_b
        self._use_mp31 = (
            config is None
            and not trans_a
            and (m >= 16 or tiny)
            and (tiny or m % tile["block_M"] == 0)
            and (
                self._ragged_nt
                or self._narrow_nt_tme
                or self._aliased_epilogue is not None
                or n % tile["block_N"] == 0
            )
            and k % tile["block_K"] == 0
        )

    def _aliased_schedule(self):
        block = 256
        if (
            self.dtype_str == "bfloat16"
            and self.m >= block
            and self.m % block == self.k % 64 == 0
            and 4 * 64 <= self.k <= 32 * 64
        ):
            column_tiles = self.n // block
            if self.m <= 2 * block and self.n % block and column_tiles >= self._sm_count:
                return 32, 4, 0
            if (
                self.n % block == 0
                and (self.n >= 4 * self.m or min(self.m, self.n) >= 8 * block)
                and (self.m // block) * column_tiles >= 4 * self._sm_count
            ):
                return 64, 2, 4
        return None

    def forward(self, a, b, bias=None):
        if bias is not None:
            if (
                self._nt_bias_gemv
                and self.config.get("split_k", 1) == 1
                and (a.data_ptr() | b.data_ptr()) % VECTOR_ACCESS_BYTES == 0
            ):
                return self.program(self._nt_bias_gemv_launcher)(a, b, bias)
            return super().forward(a, b, bias)
        if a.device.type != "musa" or torch.musa.get_device_capability(a.device) != (3, 1):
            return super().forward(a, b, bias)
        if self._narrow_fp32_nt or self._tn_tme:
            return self.program(self._exact_tme_launcher)(a, b)
        if not self._use_mp31 or self.out_dtype != self.dtype:
            return super().forward(a, b, bias)
        program = self.program(self._mp31_launcher)
        if self.trans_b and self.m < 16 and not self._compact_tiny_m:
            padded = a.new_zeros((self._mp31_config["block_M"], self.k))
            padded[: self.m].copy_(a)
            return program(padded, b)[: self.m]
        return program(a, b)

    def _nt_bias_gemv_launcher(self, config):
        return _gemm_nt_bias_gemv.compile(self.n, self.k)

    def _exact_tme_launcher(self, config):
        kernel = _gemm_tn_tme if self._tn_tme else _gemm_nt_narrow_fp32
        return kernel.compile(self.m, self.n, self.k)

    def _mp31_launcher(self, config):
        tile = self._mp31_config
        if self._aliased_epilogue is not None:
            program = _gemm_nt_aliased_epilogue.compile(
                self.m, self.n, self.k, *self._aliased_epilogue
            )
            return (lambda a, b: program(a, b)[:, : self.n]) if self.n % 256 else program
        if (
            self.trans_b
            and 16 <= self.m <= 32
            and self.m == tile["block_M"]
            and self.n % 128 == self.k % 64 == 0
            and self.n // 128 >= 2 * self._sm_count
            and self.k >= 16 * 64
        ):
            return _gemm_nt_single_tile_ring.compile(self.m, self.n, self.k, self.dtype_str)
        if self.trans_b and self.m < 16:
            return _gemm_nt_tiny_m.compile(
                M=self.m,
                N=self.n,
                K=self.k,
                block_M=tile["block_M"],
                block_N=tile["block_N"],
                block_K=tile["block_K"],
                threads=tile["threads"],
                num_stages=tile["num_stages"],
                dtype=self.dtype_str,
                compact=self._compact_tiny_m,
            )
        kernel = _gemm_nt if self.trans_b else _gemm_nn
        column_tiles = (self.n + 127) // 128
        deep_narrow = self.m <= 128 and self.k >= 2 * self.n
        one_tile_wide = 64 <= self.m <= 128 and 8 * column_tiles >= 7 * self._sm_count
        short_row_long_k = (
            self.m <= 32 and column_tiles >= self._sm_count // 2 and self.k >= 32 * 128
        )
        if self.trans_b and (
            self._ragged_nt
            or self._narrow_nt_tme
            or deep_narrow
            or one_tile_wide
            or short_row_long_k
        ):
            kernel = _gemm_nt_tma
            if (
                self.dtype == torch.bfloat16
                and tile["block_M"] == 16
                and tilelang.cdiv(self.m, tile["block_M"]) == 1
                and tile["block_N"] == tile["block_K"] == 128
                and tile["num_stages"] == 2
                and column_tiles < self._sm_count <= 2 * column_tiles
            ):
                tile = {**tile, "block_N": tile["block_N"] // 2}
        return kernel.compile(M=self.m, N=self.n, K=self.k, dtype=self.dtype_str, **tile)


@tilelang.jit(out_idx=[-1], target="musa", pass_configs=_PASS_CONFIGS_TME)
def _gemm_nt_narrow_fp32(rows, cols, depth):
    block_m, block_n, block_k = _NARROW_FP32_TILE

    @T.prim_func
    def mp31_nt_narrow_fp32(
        lhs: T.Tensor((rows, depth), "bfloat16"),
        rhs: T.Tensor((cols, depth), "bfloat16"),
        out: T.Tensor((rows, cols), "float32"),
    ):
        with T.Kernel(cols // block_n, rows // block_m, threads=128) as (col, row):
            left = T.alloc_shared((block_m, block_k), "bfloat16")
            right = T.alloc_shared((block_n, block_k), "bfloat16")
            acc = T.alloc_fragment((block_m, block_n), "float32")
            T.clear(acc)
            for panel in T.Pipelined(depth // block_k, num_stages=4):
                T.tma_copy(lhs[row * block_m, panel * block_k], left)
                T.tma_copy(rhs[col * block_n, panel * block_k], right)
                T.gemm(left, right, acc, transpose_B=True, policy=GemmWarpPolicy.FullRow)
            T.copy(
                acc, out[row * block_m : (row + 1) * block_m, col * block_n : (col + 1) * block_n]
            )

    return mp31_nt_narrow_fp32


@tilelang.jit(out_idx=[-1], target="musa", pass_configs=_PASS_CONFIGS_TME)
def _gemm_tn_tme(rows, cols, depth):
    block_m, block_n, block_k = _TN_TILE
    dtype = "bfloat16"

    @T.prim_func
    def mp31_tn_tme(
        lhs: T.Tensor((depth, rows), dtype),
        rhs: T.Tensor((depth, cols), dtype),
        out: T.Tensor((rows, cols), dtype),
    ):
        with T.Kernel(cols // block_n, rows // block_m, threads=256) as (col, row):
            left = T.alloc_shared((block_k, block_m), dtype)
            right = T.alloc_shared((block_k, block_n), dtype)
            acc = T.alloc_fragment((block_m, block_n), "float32")
            T.use_swizzle(8)
            T.clear(acc)
            for panel in T.Pipelined(depth // block_k, num_stages=3):
                T.tma_copy(lhs[panel * block_k, row * block_m], left)
                T.tma_copy(rhs[panel * block_k, col * block_n], right)
                T.gemm(left, right, acc, transpose_A=True, policy=GemmWarpPolicy.Square)
            T.copy(acc, out[row * block_m, col * block_n])

    return mp31_tn_tme


@tilelang.jit(out_idx=[-1], target="musa", pass_configs=_PASS_CONFIGS)
def _gemm_nt(
    M,
    N,
    K,
    block_M,
    block_N,
    block_K,
    threads,
    policy,
    num_stages,
    split_k,
    dtype,
    accum_dtype="float32",
):
    @T.prim_func
    def mp31_nt(A: T.Tensor((M, K), dtype), B: T.Tensor((N, K), dtype), C: T.Tensor((M, N), dtype)):
        with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=threads) as (bx, by):
            a_shared = T.alloc_shared((block_M, block_K), dtype)
            b_shared = T.alloc_shared((block_N, block_K), dtype)
            c_local = T.alloc_fragment((block_M, block_N), accum_dtype)
            c_shared = T.alloc_shared((block_M, block_N), dtype)
            n_tiles = T.ceildiv(N, block_N)
            m_tiles = T.ceildiv(M, block_M)
            T.use_swizzle(2 if n_tiles >= 8 else 3 if m_tiles * n_tiles >= 128 else 10)
            T.clear(c_local)
            for ko in T.Pipelined(T.ceildiv(K, block_K), num_stages=num_stages):
                T.copy(A[by * block_M, ko * block_K], a_shared)
                T.copy(B[bx * block_N, ko * block_K], b_shared)
                T.gemm(a_shared, b_shared, c_local, transpose_B=True, policy=policy)
            T.copy(c_local, c_shared)
            if threads == 512:
                T.sync_threads(7, 512)
            T.copy(c_shared, C[by * block_M, bx * block_N], outer_cache_policy="cache_none")

    return mp31_nt


@tilelang.jit(
    out_idx=[-1],
    target="musa",
    pass_configs={
        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
        tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
    },
)
def _gemm_nt_aliased_epilogue(rows, cols, reduction, block_k, stages, panel):
    """Reuse the drained TME input ring for a vector-aligned output tile."""
    block, consumers = 256, 512
    output_cols = (cols + block - 1) // block * block
    ragged = output_cols != cols
    cache_a = "cache_persist" if ragged else None
    cache_b_inner = "cache_once" if ragged else None
    cache_b_outer = "cache_none" if ragged else None
    dtype = "bfloat16"

    @T.prim_func
    def mp31_nt_aliased(
        a: T.Tensor((rows, reduction), dtype),
        b: T.Tensor((cols, reduction), dtype),
        out: T.Tensor((rows, output_cols), dtype),
    ):
        with T.Kernel(output_cols // block, rows // block, threads=consumers + 128) as (col, row):
            inputs = T.alloc_shared((2, stages, block, block_k), dtype)
            output = T.Tensor((block, block), dtype, data=inputs.data, scope="shared.dyn")
            acc = T.alloc_fragment((block, block), "float32")
            ready = T.alloc_barrier([1] * stages)
            released = T.alloc_barrier([consumers] * stages)
            if panel:
                T.use_swizzle(panel)
            with T.ws(0):
                if T.get_thread_binding() == 0:
                    for step in T.serial(reduction // block_k):
                        slot = step % stages
                        if step >= stages:
                            T.barrier_wait(released[slot], (step // stages % 2) ^ 1)
                        T.tma_copy(
                            a[
                                row * block : (row + 1) * block,
                                step * block_k : (step + 1) * block_k,
                            ],
                            inputs[0, slot, :, :],
                            barrier=ready[slot],
                            inner_cache_policy=cache_a,
                            outer_cache_policy=cache_a,
                        )
                        T.tma_copy(
                            b[
                                col * block : (col + 1) * block,
                                step * block_k : (step + 1) * block_k,
                            ],
                            inputs[1, slot, :, :],
                            barrier=ready[slot],
                            inner_cache_policy=cache_b_inner,
                            outer_cache_policy=cache_b_outer,
                        )
                        T.barrier_arrive(ready[slot])
            with T.ws(1, 2, 3, 4):
                T.clear(acc)
                for step in T.serial(reduction // block_k):
                    slot = step % stages
                    T.barrier_wait(ready[slot], step // stages % 2)
                    T.gemm(
                        inputs[0, slot, :, :],
                        inputs[1, slot, :, :],
                        acc,
                        transpose_B=True,
                        wg_wait=-1,
                        policy=GemmWarpPolicy.Square,
                    )
                    T.wait_sqmma()
                    T.barrier_arrive(released[slot])
                T.copy(acc, output)
                T.sync_threads(9, consumers)
                T.copy(output, out[row * block, col * block], disable_tma=True)

    return mp31_nt_aliased


@tilelang.jit(
    out_idx=[-1],
    target="musa",
    pass_configs={
        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
        tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
    },
)
def _gemm_nt_single_tile_ring(rows, cols, reduction, dtype):
    """Keep the reused A panel in cache and stream B through a four-slot TME ring."""
    block_n, block_k = 128, 64
    stages, threads = 4, 128
    steps = reduction // block_k

    @T.macro
    def issue(a, b, left, right, ready, col, step, slot):
        T.tma_copy(
            a[:, step * block_k : (step + 1) * block_k],
            left[slot, :, :],
            barrier=ready[slot],
            inner_cache_policy="cache_persist",
            outer_cache_policy="cache_persist",
        )
        T.tma_copy(
            b[col * block_n : (col + 1) * block_n, step * block_k : (step + 1) * block_k],
            right[slot, :, :],
            barrier=ready[slot],
            inner_cache_policy="cache_once",
            outer_cache_policy="cache_none",
        )
        T.barrier_arrive(ready[slot])

    @T.prim_func
    def mp31_nt_ring(
        a: T.Tensor((rows, reduction), dtype),
        b: T.Tensor((cols, reduction), dtype),
        out: T.Tensor((rows, cols), dtype),
    ):
        with T.Kernel(cols // block_n, threads=threads) as col:
            left = T.alloc_shared((stages, rows, block_k), dtype)
            right = T.alloc_shared((stages, block_n, block_k), dtype)
            acc = T.alloc_fragment((rows, block_n), "float32")
            ready = T.alloc_barrier([1] * stages)
            T.clear(acc)
            T.sync_threads()
            if T.get_thread_binding() == 0:
                for slot in T.unroll(stages):
                    issue(a, b, left, right, ready, col, slot, slot)
            for step in T.serial(steps):
                slot = step % stages
                T.barrier_wait(ready[slot], step // stages % 2)
                T.gemm(
                    left[slot, :, :],
                    right[slot, :, :],
                    acc,
                    transpose_B=True,
                    policy=GemmWarpPolicy.FullRow,
                )
                T.sync_threads()
                if step + stages < steps and T.get_thread_binding() == 0:
                    issue(a, b, left, right, ready, col, step + stages, slot)
            epilogue = T.alloc_shared((rows, block_n), dtype)
            T.copy(acc, epilogue)
            T.sync_threads()
            T.copy(
                epilogue,
                out[:, col * block_n : (col + 1) * block_n],
                outer_cache_policy="cache_none",
            )

    return mp31_nt_ring


@tilelang.jit(
    target="musa",
    out_idx=[-1],
    compile_flags=["-O3", "-DENABLE_BF16"],
    pass_configs={
        "tl.disable_warp_specialized": True,
        "tl.disable_shared_memory_reuse": True,
        "tl.disable_thread_storage_sync": True,
    },
)
def _gemm_nt_bias_gemv(columns, depth):
    block_m, block_n, block_k = _NT_GEMV_TILE
    stages, squad = _NT_GEMV_STAGES, 128
    panels = depth // block_k
    dtype = "bfloat16"

    @T.macro
    def transfer(a, b, left, right, ready, column, step, slot):
        reduction = step * block_k
        T.tma_copy(
            a[:block_m, reduction : reduction + block_k],
            left[slot, :, :],
            barrier=ready[slot],
            inner_cache_policy="cache_persist",
            outer_cache_policy="cache_persist",
        )
        T.tma_copy(
            b[column : column + block_n, reduction : reduction + block_k],
            right[slot, :, :],
            barrier=ready[slot],
            inner_cache_policy="cache_once",
            outer_cache_policy="cache_none",
        )
        T.barrier_arrive(ready[slot])

    @T.prim_func
    def main(
        a: T.Tensor((1, depth), dtype),
        b: T.Tensor((columns, depth), dtype),
        bias: T.Tensor((columns,), dtype),
        c: T.Tensor((1, columns), dtype),
    ):
        with T.Kernel(columns // block_n, threads=2 * squad) as column_tile:
            left = T.alloc_shared((stages, block_m, block_k), dtype)
            right = T.alloc_shared((stages, block_n, block_k), dtype)
            acc = T.alloc_fragment((block_m, block_n), "float32")
            ready = T.alloc_barrier([1] * stages)
            released = T.alloc_barrier([squad] * stages)
            column = column_tile * block_n
            with T.ws(1):
                if T.get_thread_binding() == squad:
                    for slot in T.unroll(stages):
                        transfer(a, b, left, right, ready, column, slot, slot)
                    for step in T.serial(stages, panels):
                        slot = step % stages
                        T.barrier_wait(released[slot], ((step // stages) % 2) ^ 1)
                        transfer(a, b, left, right, ready, column, step, slot)
            with T.ws(0):
                T.clear(acc)
                for step in T.serial(panels):
                    slot = step % stages
                    T.barrier_wait(ready[slot], (step // stages) % 2)
                    T.gemm(
                        left[slot, :, :],
                        right[slot, :, :],
                        acc,
                        transpose_B=True,
                        policy=T.GemmWarpPolicy.FullRow,
                    )
                    T.barrier_arrive(released[slot])
                for row, offset in T.Parallel(block_m, block_n):
                    if row == 0:
                        c[row, column + offset] = T.cast(
                            acc[row, offset] + T.cast(bias[column + offset], "float32"), dtype
                        )

    return main


@tilelang.jit(out_idx=[-1], target="musa", pass_configs=_PASS_CONFIGS_TME)
def _gemm_nt_tma(
    M,
    N,
    K,
    block_M,
    block_N,
    block_K,
    threads,
    policy,
    num_stages,
    split_k,
    dtype,
    accum_dtype="float32",
):
    """TMA-enabled producer/consumer variant for the decode down projection."""

    @T.prim_func
    def mp31_nt_tma(
        A: T.Tensor((M, K), dtype), B: T.Tensor((N, K), dtype), C: T.Tensor((M, N), dtype)
    ):
        with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=threads) as (bx, by):
            a_shared = T.alloc_shared((block_M, block_K), dtype)
            b_shared = T.alloc_shared((block_N, block_K), dtype)
            c_local = T.alloc_fragment((block_M, block_N), accum_dtype)
            c_shared = T.alloc_shared((block_M, block_N), dtype)
            T.clear(c_local)
            for ko in T.Pipelined(T.ceildiv(K, block_K), num_stages=num_stages):
                T.tma_copy(
                    A[by * block_M, ko * block_K],
                    a_shared,
                    inner_cache_policy="cache_persist",
                    outer_cache_policy="cache_persist",
                )
                T.tma_copy(
                    B[bx * block_N, ko * block_K],
                    b_shared,
                    inner_cache_policy="cache_once",
                    outer_cache_policy="cache_none",
                )
                T.gemm(a_shared, b_shared, c_local, transpose_B=True, policy=policy)
            T.copy(c_local, c_shared)
            T.copy(c_shared, C[by * block_M, bx * block_N], outer_cache_policy="cache_none")

    return mp31_nt_tma


@tilelang.jit(out_idx=[-1], target="musa", pass_configs=_PASS_CONFIGS_TME)
def _gemm_nt_tiny_m(
    M,
    N,
    K,
    block_M,
    block_N,
    block_K,
    threads,
    num_stages,
    dtype,
    accum_dtype="float32",
    compact=False,
):
    padded_m = block_M
    stored_m = M if compact else padded_m

    @T.prim_func
    def mp31_nt_tiny(
        A: T.Tensor((stored_m, K), dtype),
        B: T.Tensor((N, K), dtype),
        C: T.Tensor((stored_m, N), dtype),
    ):
        with T.Kernel(T.ceildiv(N, block_N), threads=threads) as bx:
            a_shared = T.alloc_shared((num_stages, padded_m, block_K), dtype)
            b_shared = T.alloc_shared((num_stages, block_N, block_K), dtype)
            c_local = T.alloc_fragment((padded_m, block_N), accum_dtype)
            mbars = T.alloc_barrier([128, 128] * num_stages)
            with T.ws(0):
                T.clear(c_local)
            for ko in T.serial(T.ceildiv(K, block_K)):
                with T.ws(1):
                    T.mbarrier_wait_parity(
                        mbarrier=mbars[ko % num_stages + num_stages],
                        parity=((ko // num_stages) % 2) ^ 1,
                    )
                    T.tma_copy(
                        A[0:padded_m, ko * block_K : (ko + 1) * block_K],
                        a_shared[ko % num_stages, :, :],
                        barrier=mbars[ko % num_stages],
                        inner_cache_policy="cache_persist",
                        outer_cache_policy="cache_persist",
                    )
                    T.tma_copy(
                        B[
                            bx * block_N : (bx + 1) * block_N,
                            ko * block_K : (ko + 1) * block_K,
                        ],
                        b_shared[ko % num_stages, :, :],
                        barrier=mbars[ko % num_stages],
                        inner_cache_policy="cache_once",
                        outer_cache_policy="cache_none",
                    )
                    T.mbarrier_arrive(mbarrier=mbars[ko % num_stages])
                with T.ws(0):
                    T.mbarrier_wait_parity(
                        mbarrier=mbars[ko % num_stages], parity=(ko // num_stages) % 2
                    )
                    T.gemm(
                        a_shared[ko % num_stages, :, :],
                        b_shared[ko % num_stages, :, :],
                        c_local,
                        transpose_B=True,
                        policy=GemmWarpPolicy.FullRow,
                    )
                    T.mbarrier_arrive(mbarrier=mbars[ko % num_stages + num_stages])
            with T.ws(0):
                for mi, ni in T.Parallel(padded_m, block_N):
                    if mi < stored_m:
                        C[mi, bx * block_N + ni] = c_local[mi, ni]

    return mp31_nt_tiny
