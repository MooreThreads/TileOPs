"""INT8 W8A8 GEMM on MUSA.

An independent pre-SM90-style body: int8 operands, int32 accumulation, the fp32
scale/bias epilogue, M/N/K tails masked because MUSA's ``T.copy`` rejects a tile
that runs past its source.
"""

from collections.abc import Callable

import tilelang
import tilelang.language as T

from tileops._kernels.gemm.int8_w8a8 import (
    GEMMINT8W8A8SimpleKernel,
    _dequantize,
    _load_scales,
)

__all__ = ["MusaGEMMINT8W8A8Kernel", "musa_gemm_int8_kernel"]


def musa_gemm_int8_kernel(
    m: int,
    n: int,
    k: int,
    out_dtype: str,
    per_token: bool,
    per_channel: bool,
    has_bias: bool,
) -> Callable:
    """INT8 NT GEMM with int32 accumulation and the fp32 scale/bias epilogue."""
    sa_shape = (m, 1) if per_token else (1, 1)
    sb_shape = (1, n) if per_channel else (1, 1)
    bias_shape = (n,) if has_bias else (1,)

    @tilelang.jit(
        out_idx=[-1],
        pass_configs={"tl.disable_warp_specialized": True},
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

        @T.prim_func
        def main(
            a: T.Tensor((m, k), "int8"),
            b: T.Tensor((n, k), "int8"),
            scale_a: T.Tensor(sa_shape, "float32"),
            scale_b: T.Tensor(sb_shape, "float32"),
            bias: T.Tensor(bias_shape, out_dtype),
            c: T.Tensor((m, n), out_dtype),
        ) -> None:
            with T.Kernel(T.ceildiv(n, block_n), T.ceildiv(m, block_m), threads=threads) as (
                bx,
                by,
            ):
                a_smem = T.alloc_shared((block_m, block_k), "int8")
                b_smem = T.alloc_shared((block_n, block_k), "int8")
                acc = T.alloc_fragment((block_m, block_n), "int32")
                out = T.alloc_fragment((block_m, block_n), out_dtype)
                sa_f = T.alloc_fragment((block_m,), "float32")
                sb_f = T.alloc_fragment((block_n,), "float32")
                bias_f = T.alloc_fragment((block_n,), "float32")
                m_start = by * block_m
                n_start = bx * block_n
                T.clear(acc)
                for ki in T.Pipelined(k_tiles, num_stages=stages) if k_tiles > 1 else T.serial(1):
                    k_start = ki * block_k
                    if a_exact:
                        T.copy(
                            a[m_start : m_start + block_m, k_start : k_start + block_k],
                            a_smem,
                        )
                    else:
                        for i, j in T.Parallel(block_m, block_k):
                            a_smem[i, j] = T.if_then_else(
                                (m_start + i < m) & (k_start + j < k),
                                a[T.min(m_start + i, m - 1), T.min(k_start + j, k - 1)],
                                T.cast(0, "int8"),
                            )
                    if b_exact:
                        T.copy(
                            b[n_start : n_start + block_n, k_start : k_start + block_k],
                            b_smem,
                        )
                    else:
                        for i, j in T.Parallel(block_n, block_k):
                            b_smem[i, j] = T.if_then_else(
                                (n_start + i < n) & (k_start + j < k),
                                b[T.min(n_start + i, n - 1), T.min(k_start + j, k - 1)],
                                T.cast(0, "int8"),
                            )
                    T.gemm(a_smem, b_smem, acc, transpose_B=True)
                _load_scales(
                    scale_a,
                    scale_b,
                    bias,
                    sa_f,
                    sb_f,
                    bias_f,
                    m_start,
                    n_start,
                    m=m,
                    n=n,
                    half_m=block_m,
                    block_n=block_n,
                    per_token=per_token,
                    per_channel=per_channel,
                    has_bias=has_bias,
                )
                _dequantize(
                    acc,
                    out,
                    sa_f,
                    sb_f,
                    bias_f,
                    half_m=block_m,
                    block_n=block_n,
                    has_bias=has_bias,
                    out_dtype=out_dtype,
                )
                for i, j in T.Parallel(block_m, block_n):
                    if m_start + i < m and n_start + j < n:
                        c[m_start + i, n_start + j] = out[i, j]

        return main

    return func


class MusaGEMMINT8W8A8Kernel(GEMMINT8W8A8SimpleKernel):
    """The INT8 W8A8 GEMM on MUSA."""

    devices = frozenset({"musa"})
    supported_archs = [31, 32]
    general = False

    @property
    def default_config(self) -> dict:
        """Widen the tile once M fills a prefill row.

        A 64x64 tile reaches 108 TOPS on qwen2.5-72b-prefill-down (4096x8192x29568) and
        256x128x64/4/512 214: this card has no int8 MMA in the in-tree templates, so the
        tile is what is left to tune. Decode rows (M <= 128) keep the narrow one.
        """
        if self.m >= 2048 and self.k >= 8192 and self.k % 128 == 0 and self.n % 256 == 0:
            return {"block_m": 256, "block_n": 256, "block_k": 128, "num_stages": 2, "threads": 512}
        if self.m >= 2048 and self.k >= 2048 and self.n % 128 == 0:
            return {"block_m": 256, "block_n": 128, "block_k": 64, "num_stages": 4, "threads": 512}
        return {"block_m": 64, "block_n": 64, "block_k": 64, "num_stages": 2, "threads": 128}

    def _builder(self) -> Callable:
        return musa_gemm_int8_kernel(*self._program_facts)

    def request_tune(self) -> None:
        return None
