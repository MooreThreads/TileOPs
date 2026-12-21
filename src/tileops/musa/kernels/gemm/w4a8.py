"""W4A8 GEMM on MUSA.

The weight is decoded from the row-major signed-INT4 packing straight into shared
memory, rounded to e4m3 there (the contract's weight rounding), and multiplied by
the FP8 activation with a bf16 tensor-core body. The MUSA repack is an identity:
this GEMM and this repack are the same backend contract.
"""

from collections.abc import Callable

import tilelang
import tilelang.language as T
import torch

from tileops._csrc import csrc_include
from tileops._kernels.gemm.call_spec import (
    GEMMW4A8Call,
    GEMMW4A8FwdInterface,
    W4A8RepackCall,
    W4A8RepackFwdInterface,
)
from tileops._kernels.kernel_base import Entry, Kernel

__all__ = [
    "MusaGEMMW4A8Kernel",
    "MusaW4A8RepackKernel",
    "musa_gemm_w4a8_kernel",
    "musa_w4a8_repack_kernel",
]


def musa_w4a8_repack_kernel(n: int, k: int) -> Callable:
    """The MUSA repack: the GEMM reads the row-major packing, so this is a copy."""
    half_k = k // 2

    @tilelang.jit(out_idx=[1])
    def func() -> Callable:
        @T.prim_func
        def main(
            src: T.Tensor((n, half_k), "uint8"),
            dst: T.Tensor((n, half_k), "uint8"),
        ) -> None:
            with T.Kernel(n, threads=128) as row:
                for j in T.Parallel(half_k):
                    dst[row, j] = src[row, j]

        return main

    return func


def musa_gemm_w4a8_kernel(m: int, n: int, k: int) -> Callable:
    """FP8 activations times a group-scaled signed INT4 weight, on MUSA tensor cores."""
    groups = k // 128

    @tilelang.jit(
        out_idx=[-1],
        pass_configs={"tl.disable_warp_specialized": True},
        compile_flags=["-O3", "-DENABLE_BF16", *csrc_include("w4a8_decode_quad.h", backend="musa")],
    )
    def func(
        block_m: int = 64,
        block_n: int = 64,
        block_k: int = 128,
        num_stages: int = 2,
        threads: int = 128,
    ) -> Callable:
        k_tiles = (k + block_k - 1) // block_k
        stages = min(num_stages, k_tiles)
        a_exact = m % block_m == 0 and k % block_k == 0
        b_exact = n % block_n == 0 and k % block_k == 0
        packed_decode = b_exact and block_k % 4 == 0

        @T.prim_func
        def main(
            activation: T.Tensor((m, k), "float8_e4m3fn"),
            packed: T.Tensor((n, k // 2), "uint8"),
            group_scale: T.Tensor((n, groups), "float8_e4m3fn"),
            channel_scale: T.Tensor((n,), "float32"),
            token_scale: T.Tensor((m,), "float32"),
            c: T.Tensor((m, n), "bfloat16"),
        ) -> None:
            with T.Kernel(T.ceildiv(n, block_n), T.ceildiv(m, block_m), threads=threads) as (
                bx,
                by,
            ):
                a_s = T.alloc_shared((block_m, block_k), "float16")
                b_s = T.alloc_shared((block_n, block_k), "float16")
                acc = T.alloc_fragment((block_m, block_n), "float")
                m0 = by * block_m
                n0 = bx * block_n
                T.clear(acc)
                for ki in T.Pipelined(k_tiles, num_stages=stages) if k_tiles > 1 else T.serial(1):
                    k_start = ki * block_k
                    if a_exact:
                        for i, j in T.Parallel(block_m, block_k):
                            a_s[i, j] = T.cast(activation[m0 + i, k_start + j], "float16")
                    else:
                        for i, j in T.Parallel(block_m, block_k):
                            a_s[i, j] = T.if_then_else(
                                (m0 + i < m) & (k_start + j < k),
                                T.cast(
                                    activation[T.min(m0 + i, m - 1), T.min(k_start + j, k - 1)],
                                    "float16",
                                ),
                                T.cast(0, a_s.dtype),
                            )
                    if packed_decode:
                        for row, quad in T.Parallel(block_n, block_k // 4):
                            col = k_start + quad * 4
                            decoded = T.call_extern(  # lint: extern-target allow: declared in musa/csrc/w4a8_decode_quad.h.
                                "uint64",
                                "tileops::w4a8_decode_quad",
                                T.cast(packed[n0 + row, col // 2], "uint32"),
                                T.cast(packed[n0 + row, col // 2 + 1], "uint32"),
                                T.cast(group_scale[n0 + row, col // 128], "float32"),
                            )
                            for item in T.unroll(4):
                                b_s[row, quad * 4 + item] = T.reinterpret(
                                    T.cast(decoded >> (16 * item), "uint16"), "float16"
                                )
                    elif b_exact:
                        for j, kk in T.Parallel(block_n, block_k):
                            byte = T.cast(packed[n0 + j, (k_start + kk) // 2], "int32")
                            nib = (byte >> (4 * ((k_start + kk) % 2))) & 15
                            q = T.cast((nib ^ 8) - 8, "float32")
                            gs = T.cast(group_scale[n0 + j, (k_start + kk) // 128], "float32")
                            b_s[j, kk] = T.cast(T.cast(q * gs, "float8_e4m3fn"), "float16")
                    else:
                        for j, kk in T.Parallel(block_n, block_k):
                            row = T.min(n0 + j, n - 1)
                            col = T.min(k_start + kk, k - 1)
                            byte = T.cast(packed[row, col // 2], "int32")
                            nib = (byte >> (4 * (col % 2))) & 15
                            q = T.cast((nib ^ 8) - 8, "float32")
                            gs = T.cast(group_scale[row, col // 128], "float32")
                            b_s[j, kk] = T.if_then_else(
                                (n0 + j < n) & (k_start + kk < k),
                                T.cast(T.cast(q * gs, "float8_e4m3fn"), "float16"),
                                T.cast(0, b_s.dtype),
                            )
                    T.gemm(a_s, b_s, acc, transpose_B=True)
                for i, j in T.Parallel(block_m, block_n):
                    if m0 + i < m and n0 + j < n:
                        c[m0 + i, n0 + j] = T.cast(
                            acc[i, j] * token_scale[m0 + i] * channel_scale[n0 + j],
                            "bfloat16",
                        )

        return main

    return func


class MusaW4A8RepackKernel(Kernel, W4A8RepackFwdInterface):
    """The identity repack for the MUSA W4A8 GEMM."""

    devices = frozenset({"musa"})
    supported_archs = [31, 32]
    autotune_accepts_random_int_inputs: bool = True

    @classmethod
    def refusal(cls, call: W4A8RepackCall) -> str | None:
        # Match the public W4A8 domain even though an identity copy could accept more.
        if call.n <= 0 or call.k <= 0:
            return f"repack needs positive N and K, got N={call.n}, K={call.k}"
        if call.n % 16 or call.k % 128:
            return f"repack needs N={call.n} to be a multiple of 16 and K={call.k} of 128"
        return super().refusal(call)

    @classmethod
    def entry_for(cls, call: W4A8RepackCall) -> Entry:
        return (call.n, call.k), lambda: cls(call.n, call.k, device_index=call.device.index)

    def __init__(
        self,
        n: int,
        k: int,
        config: dict | None = None,
        device_index: int | None = None,
    ) -> None:
        super().__init__(device_index=device_index)
        self.n = n
        self.k = k
        self.kernel = musa_w4a8_repack_kernel(n, k)
        self.init_config(config)

    def forward(
        self, packed_weight: torch.Tensor, weight_group_scale: torch.Tensor | None = None
    ) -> torch.Tensor:
        # MUSA decodes with the scales passed to each GEMM call. Its row-major weight
        # therefore needs no cached scale tables, with or without this optional input.
        return self.program(self._compile)(packed_weight)

    def _compile(self, cfg: dict) -> Callable:
        return self.kernel()

    def request_tune(self) -> None:
        return None


class MusaGEMMW4A8Kernel(Kernel, GEMMW4A8FwdInterface):
    """The W4A8 GEMM on MUSA."""

    devices = frozenset({"musa"})
    supported_archs = [31, 32]

    @classmethod
    def refusal(cls, call: GEMMW4A8Call) -> str | None:
        if call.group_size != 128:
            return f"the MUSA W4A8 kernel serves group_size 128, got {call.group_size}"
        if call.k % 128:
            return f"requires k a multiple of 128, got k={call.k}"
        return None

    @classmethod
    def entry_for(cls, call: GEMMW4A8Call) -> Entry:
        index = call.device.index if call.device is not None else None
        identity = (call.m, call.n, call.k, call.group_size, index)
        return identity, lambda: cls(call.m, call.n, call.k, call.group_size, device_index=index)

    def __init__(
        self,
        m: int,
        n: int,
        k: int,
        group_size: int = 128,
        config: dict | None = None,
        device_index: int | None = None,
    ) -> None:
        super().__init__(device_index=device_index)
        self.m = m
        self.n = n
        self.k = k
        self.group_size = group_size
        self.kernel = musa_gemm_w4a8_kernel(m, n, k)
        self.init_config(config)

    def forward(
        self,
        activation: torch.Tensor,
        packed_weight: torch.Tensor,
        weight_group_scale: torch.Tensor,
        weight_channel_scale: torch.Tensor,
        activation_scale: torch.Tensor,
    ) -> torch.Tensor:
        return self.program(self._compile)(
            activation,
            packed_weight,
            weight_group_scale,
            weight_channel_scale,
            activation_scale,
        )

    @property
    def default_config(self) -> dict:
        return {"block_m": 64, "block_n": 64, "block_k": 128, "num_stages": 2, "threads": 128}

    def _compile(self, cfg: dict) -> Callable:
        return self.kernel(**cfg)

    def request_tune(self) -> None:
        return None
