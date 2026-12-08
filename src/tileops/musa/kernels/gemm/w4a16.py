"""W4A16 GEMM on MUSA.

The in-tree MMA body stages its dequantized weight and issues ``T.gemm``, which
MUSA supports once the unsupported shared layout is left to the backend. Its
repack kernel is pure integer work and needs only the MUSA arch gate.
"""

from collections.abc import Callable

import tilelang
import tilelang.language as T
import torch

from tileops._kernels.gemm.w4a16 import W4A16_LAYOUT, GEMMW4A16MMAKernel
from tileops._kernels.gemm.w4a16_repack import W4A16RepackKernel
from tileops._kernels.kernel_base import CompiledProgram, Kernel
from tileops.musa.kernels.gemm.mp31 import Mp31GemmKernel
from tileops.musa.kernels.gemm.w4a16_cohorts import (
    COHORT_COLUMNS,
    COHORT_MIN_GROUPS,
    COHORT_ROWS,
    w4a16_cohorts,
)
from tileops.musa.kernels.gemm.w4a16_decode import (
    w4a16_decode,
    w4a16_decode_reduce,
    w4a16_pair_decode,
    w4a16_warp_decode,
)
from tileops.musa.kernels.gemm.w4a16_dense_grid import (
    dense_grid_split,
    dense_grid_splits,
)
from tileops.musa.kernels.gemm.w4a16_dense_slice import dense_slice
from tileops.musa.kernels.gemm.w4a16_dequant import w4a16_dequant
from tileops.musa.kernels.gemm.w4a16_fused_prefill import w4a16_chunked_prefill
from tileops.musa.kernels.gemm.w4a16_fused_roles import (
    FUSED_COLS,
    FUSED_GROUP,
    FUSED_ROWS,
    fused_roles,
)
from tileops.musa.kernels.gemm.w4a16_fused_split import (
    w4a16_fused_split,
    w4a16_fused_split_reduce,
    w4a16_pad_rows,
)
from tileops.musa.kernels.gemm.w4a16_kpartials import KPARTIAL_SPLITS, fused_partials
from tileops.musa.kernels.gemm.w4a16_packed_dot import packed_dot, packed_dot_tile
from tileops.musa.kernels.gemm.w4a16_prefill_mp31 import w4a16_prefill_mp31
from tileops.musa.kernels.gemm.w4a16_short_k import (
    SHORT_K_COLS,
    SHORT_K_GROUP,
    SHORT_K_ROWS,
    w4a16_short_k,
)
from tileops.musa.kernels.gemm.w4a16_split_pair import (
    DECODE_GROUP,
    DECODE_SPLITS,
    DECODE_TILE_COLS,
    split_pair,
)
from tileops.musa.kernels.gemm.w4a16_split_warp import (
    w4a16_split_warp,
    w4a16_split_warp_reduce,
)

__all__ = [
    "GEMMW4A16Kernel",
    "MusaW4A16RepackKernel",
    "musa_gemm_w4a16_mma_kernel",
]


def musa_gemm_w4a16_mma_kernel(m: int, n: int, k: int, dtype: str) -> Callable:
    """W4A16 GEMM with the weight dequantized in shared memory one K step at a time."""
    accum_dtype = "float"
    step_k = W4A16_LAYOUT.mma_step_k
    words = step_k // 8
    words_per_lane = words // W4A16_LAYOUT.lanes

    @tilelang.jit(
        out_idx=[-1],
        pass_configs={"tl.disable_warp_specialized": True},
        compile_flags=["-O3", "-DENABLE_BF16"],
    )
    def func(block_m: int, block_n: int, num_stages: int, threads: int):
        k_steps = k // step_k
        stages = min(num_stages, k_steps)
        a_exact = m % block_m == 0
        w_exact = n % block_n == 0
        c_exact = m % block_m == 0 and n % block_n == 0

        @T.prim_func
        def main(
            activation: T.Tensor((m, k), dtype),
            packed: T.Tensor((n, k // 8), "uint32"),
            scale: T.Tensor((n, k // step_k), dtype),
            zero: T.Tensor((n, k // step_k), "uint8"),
            out: T.Tensor((m, n), dtype),
        ) -> None:
            with T.Kernel(T.ceildiv(n, block_n), T.ceildiv(m, block_m), threads=threads) as (
                bx,
                by,
            ):
                a_s = T.alloc_shared((block_m, step_k), dtype)
                w_s = T.alloc_shared((block_n, words), "uint32")
                b_s = T.alloc_shared((block_n, step_k), dtype)
                acc = T.alloc_fragment((block_m, block_n), accum_dtype)
                m0 = by * block_m
                n0 = bx * block_n
                T.clear(acc)
                for s in T.Pipelined(k_steps, num_stages=stages) if k_steps > 1 else T.serial(1):
                    if a_exact:
                        T.copy(
                            activation[m0 : m0 + block_m, s * step_k : (s + 1) * step_k],
                            a_s,
                        )
                    else:
                        for i, j in T.Parallel(block_m, step_k):
                            a_s[i, j] = T.if_then_else(
                                (m0 + i < m) & (s * step_k + j < k),
                                activation[T.min(m0 + i, m - 1), T.min(s * step_k + j, k - 1)],
                                T.cast(0, dtype),
                            )
                    if w_exact:
                        T.copy(packed[n0 : n0 + block_n, s * words : (s + 1) * words], w_s)
                    else:
                        for j, word in T.Parallel(block_n, words):
                            w_s[j, word] = T.if_then_else(
                                n0 + j < n,
                                packed[T.min(n0 + j, n - 1), s * words + word],
                                T.uint32(0),
                            )
                    for j, kk in T.Parallel(block_n, step_k):
                        byte = kk // 2
                        word = byte % W4A16_LAYOUT.lanes * words_per_lane + byte // 16
                        shift = 4 * (byte % 16 // 4) + 16 * (kk % 2)
                        q = T.cast((w_s[j, word] >> shift) & T.uint32(0xF), accum_dtype)
                        row = T.min(n0 + j, n - 1)
                        b_s[j, kk] = T.cast(
                            T.if_then_else(
                                n0 + j < n,
                                (q - T.cast(zero[row, s], accum_dtype))
                                * T.cast(scale[row, s], accum_dtype),
                                0.0,
                            ),
                            dtype,
                        )
                    T.gemm(a_s, b_s, acc, transpose_B=True)
                if c_exact:
                    T.copy(acc, out[m0 : m0 + block_m, n0 : n0 + block_n])
                else:
                    c_s = T.alloc_shared((block_m, block_n), dtype)
                    T.copy(acc, c_s)
                    T.sync_threads()
                    for i, j in T.Parallel(block_m, block_n):
                        if m0 + i < m and n0 + j < n:
                            out[m0 + i, n0 + j] = c_s[i, j]

        return main

    return func


class MusaW4A16RepackKernel(W4A16RepackKernel):
    """The W4A16 nibble repack on MUSA."""

    devices = frozenset({"musa"})
    supported_archs = [31, 32]

    def request_tune(self) -> None:
        return None


class GEMMW4A16Kernel(GEMMW4A16MMAKernel):
    """The W4A16 GEMM on MUSA, with the narrow-tile M padding of the in-tree kernel.

    The reported tile is the narrow decode height for a logical M up to 8 and 64
    otherwise; a tile wider than M pads the activation rows, and the result is
    sliced back to the logical M.
    """

    devices = frozenset({"musa"})
    supported_archs = [31, 32]
    preferred_over = frozenset()

    def __init__(
        self,
        m: int,
        n: int,
        k: int,
        dtype,
        config: dict | None = None,
        group_size: int = 128,
        device_index: int | None = None,
    ) -> None:
        Kernel.__init__(self, device_index=device_index)
        self.m = m
        self.n = n
        self.k = k
        self.dtype = dtype
        self.group_size = group_size
        self._sm_count = self.build_target.sm_count
        self.init_config(config)
        if m >= 4 and (m < 64 or m % 64 == 0) and n >= 1024 and n % 64 == 0 and k % 128 == 0:
            self._prefill_gemm = Mp31GemmKernel(
                m, n, k, dtype, trans_b=True, device_index=device_index
            )
        else:
            self._prefill_gemm = None

    @property
    def default_config(self) -> dict:
        if 32 < self.m <= 64 and self.n <= 64 and self.k <= 128 and self.dtype == torch.float16:
            return {"block_m": 32, "block_n": 32, "num_stages": 0, "threads": 128}
        if (
            self.m >= 64
            and 128 < self.n <= 256
            and self.n % 32 == 0
            and self.k <= 256
            and self.k % 128 == 0
        ):
            return {"block_m": 32, "block_n": 16, "num_stages": 0, "threads": 128}
        if self.m >= 64 and 128 < self.n <= 256 and self.k <= 256:
            return {"block_m": 32, "block_n": 32, "num_stages": 0, "threads": 128}
        return {
            "block_m": 8 if self.m <= 8 else 64,
            "block_n": 64,
            "num_stages": 2,
            "threads": 128,
        }

    def _launcher(self, cfg: dict) -> tuple:
        block_m = cfg["block_m"]
        m_pad = -(-self.m // block_m) * block_m
        program = CompiledProgram(
            musa_gemm_w4a16_mma_kernel(m_pad, self.n, self.k, self.dtype_str)(
                **{**cfg, "block_m": max(block_m, 64)}
            )
        )
        return program, m_pad

    def forward(
        self,
        activation: torch.Tensor,
        packed_weight: torch.Tensor,
        weight_scale: torch.Tensor,
        weight_zero: torch.Tensor,
    ) -> torch.Tensor:
        m, n, k = self.m, self.n, self.k
        groups = k // self.group_size
        sm_count = self._sm_count
        half = self.dtype == torch.float16
        mp31 = activation.device.type == "musa" and torch.musa.get_device_capability(
            activation.device
        ) == (3, 1)
        words = packed_weight.view(torch.uint32)
        prefill_blocks = (m // 128) * (n // 64)
        if (
            m % 128 == 0
            and n % 64 == 0
            and 2 * sm_count <= prefill_blocks <= 4 * sm_count
            and groups <= 64
            and half
            and self.group_size == 128
            and mp31
        ):
            return self.program(self._chunked_prefill_launcher)(
                activation, words, weight_scale, weight_zero
            )
        if self._prefill_splits() is not None:
            gemm, reduce = self.program(self._fused_split_prefill_launcher)
            return reduce(gemm(activation, words, weight_scale, weight_zero))
        if (
            4 <= m <= 32
            and n % 64 == 0
            and n // 64 >= sm_count
            and groups >= 4 * 16
            and groups % 16 == 0
            and half
        ):
            pad, gemm, reduce = self.program(self._fused_split_launcher)
            return reduce(
                gemm(pad(activation) if pad else activation, words, weight_scale, weight_zero)
            )
        if m <= 2 and half and n % 16 == 0 and n // 16 >= 8 * sm_count and groups <= 128:
            return self.program(self._pair_decode_launcher)(
                activation, words, weight_scale, weight_zero
            )
        if mp31 and half and self.group_size == W4A16_LAYOUT.mma_step_k and self._use_packed_dot():
            return self.program(self._packed_dot_launcher)(
                activation, words, weight_scale, weight_zero
            )
        if m == 1 and groups >= 32 and (n <= 2 * sm_count * 16 or groups >= 96):
            launcher = self._split_warp_launcher
            if (
                mp31
                and half
                and self.group_size == DECODE_GROUP
                and k % (DECODE_GROUP * DECODE_SPLITS) == 0
                and n % DECODE_TILE_COLS == 0
                and n // DECODE_TILE_COLS >= sm_count
                and activation.is_contiguous()
                and activation.storage_offset() % 2 == 0
            ):
                launcher = self._split_pair_launcher
            decode, reduce = self.program(launcher)
            return reduce(decode(activation, words, weight_scale, weight_zero))
        if m <= 2 and n >= 4096 and k % 128 == 0:
            return self.program(self._warp_decode_launcher)(
                activation, words, weight_scale, weight_zero
            )
        if m == 1:
            decode, reduce = self.program(self._decode_launcher)
            return reduce(decode(activation, words, weight_scale, weight_zero))
        if (
            mp31
            and half
            and self.group_size == 128
            and k % self.group_size == 0
            and groups >= COHORT_MIN_GROUPS
            and 2 < m <= COHORT_ROWS
            and n % COHORT_COLUMNS == 0
            and sm_count // 2 <= n // COHORT_COLUMNS <= sm_count
        ):
            return self.program(self._cohorts_launcher)(
                activation, words, weight_scale, weight_zero
            )
        if self._prefill_gemm is not None:
            if (
                mp31
                and half
                and self.group_size == SHORT_K_GROUP
                and m <= SHORT_K_ROWS
                and k % SHORT_K_GROUP == n % SHORT_K_COLS == 0
                and 4 <= groups <= 16
                and sm_count // 2 <= n // SHORT_K_COLS <= 2 * sm_count
            ):
                return self.program(self._short_k_launcher)(
                    activation, words, weight_scale, weight_zero
                )
            if (
                mp31
                and half
                and self.group_size == SHORT_K_GROUP
                and m <= SHORT_K_ROWS
                and k % (SHORT_K_GROUP * KPARTIAL_SPLITS) == n % SHORT_K_COLS == 0
                and 4 <= groups // KPARTIAL_SPLITS <= 16
                and sm_count // 2 <= n // SHORT_K_COLS < sm_count
            ):
                gemm, reduce = self.program(self._kpartials_launcher)
                return reduce(gemm(activation, words, weight_scale, weight_zero))
            if (
                half
                and mp31
                and m == FUSED_ROWS
                and self.group_size == FUSED_GROUP
                and n % FUSED_COLS == k % FUSED_GROUP == 0
                and sm_count <= n // FUSED_COLS <= 2 * sm_count
                and k >= 2 * n
            ):
                return self.program(self._fused_roles_launcher)(
                    activation, words, weight_scale, weight_zero
                )
            dequantized = self.program(self._dequant_launcher)(words, weight_scale, weight_zero)
            if (
                half
                and mp31
                and self.group_size == 128
                and 32 <= m <= 64
                and n % 32 == 0
                and k % 128 == 0
                and k >= 2 * n
                and n // 32 >= self._sm_count // 2
            ):
                return self.program(self._dense_slice_launcher)(activation, dequantized)
            if (
                half
                and mp31
                and self.group_size == 128
                and activation.is_contiguous()
                and activation.storage_offset() % 32 == 0
                and (splits := dense_grid_splits(m, n, k, sm_count)) is not None
            ):
                gemm, reduce = self.program(self._dense_grid_launcher, splits)
                return reduce(gemm(activation, dequantized))
            wide_blocks = (m // 256) * ((n + 319) // 320)
            if (
                half
                and mp31
                and m % 256 == 0
                and groups >= 32
                and sm_count // 2 <= wide_blocks <= 2 * sm_count
            ):
                return self.program(self._prefill_mp31_launcher)(activation, dequantized)
            return self._prefill_gemm(activation, dequantized)
        program, m_pad = self.program(self._launcher)
        padded = activation
        if m_pad != m:
            padded = activation.new_zeros((m_pad, k))
            padded[:m].copy_(activation)
        out = program(padded, words, weight_scale, weight_zero)
        return out[:m] if m_pad != m else out

    def _use_packed_dot(self) -> bool:
        groups = self.k // self.group_size
        rows, columns, shards = packed_dot_tile(self.m, groups)
        sm_count = self._sm_count
        if groups % shards:
            return False
        dot_tiles = ((self.m + rows - 1) // rows) * ((self.n + columns - 1) // columns)
        if groups <= 2:
            block_m = self.config["block_m"]
            block_n = self.config["block_n"]
            padded_rows = ((self.m + block_m - 1) // block_m) * block_m
            mma_rows = max(block_m, 64)
            mma_tiles = ((padded_rows + mma_rows - 1) // mma_rows) * (
                (self.n + block_n - 1) // block_n
            )
            return mma_tiles < sm_count // 2 and sm_count // 2 <= dot_tiles <= 4 * sm_count
        return self.m == 1 and 1 <= groups // shards <= 4 and sm_count <= dot_tiles <= 16 * sm_count

    def _prefill_splits(self) -> int | None:
        if (
            self.dtype != torch.float16
            or not 64 < self.m <= 128
            or self.n % 128
            or self.n // 128 < self._sm_count // 2
            or self.k < 32 * 128
        ):
            return None
        groups = self.k // 128
        return next((splits for splits in (7, 8, 5, 4) if groups % splits == 0), None)

    def _decode_launcher(self, cfg: dict) -> tuple:
        return (
            CompiledProgram(w4a16_decode(self.n, self.k, self.dtype_str)()),
            CompiledProgram(w4a16_decode_reduce(self.n, self.k, self.dtype_str)()),
        )

    def _prefill_mp31_launcher(self, cfg: dict):
        return CompiledProgram(w4a16_prefill_mp31(self.m, self.n, self.k))

    def _dense_slice_launcher(self, cfg: dict):
        return CompiledProgram(dense_slice(self.m, self.n, self.k))

    def _dense_grid_launcher(self, cfg: dict, splits: int):
        return (
            CompiledProgram(dense_grid_split(self.m, self.n, self.k, splits)),
            CompiledProgram(
                w4a16_fused_split_reduce(self.m, self.n, self.dtype_str, splits=splits)()
            ),
        )

    def _fused_roles_launcher(self, cfg: dict):
        return CompiledProgram(fused_roles(self.m, self.n, self.k))

    def _chunked_prefill_launcher(self, cfg: dict):
        return CompiledProgram(w4a16_chunked_prefill(self.m, self.n, self.k))

    def _warp_decode_launcher(self, cfg: dict):
        return CompiledProgram(w4a16_warp_decode(self.m, self.n, self.k, self.dtype_str)())

    def _pair_decode_launcher(self, cfg: dict):
        return CompiledProgram(w4a16_pair_decode(self.m, self.n, self.k)())

    def _cohorts_launcher(self, cfg: dict):
        return CompiledProgram(w4a16_cohorts(self.m, self.n, self.k))

    def _short_k_launcher(self, cfg: dict):
        return CompiledProgram(w4a16_short_k(self.m, self.n, self.k))

    def _packed_dot_launcher(self, cfg: dict):
        return CompiledProgram(packed_dot(self.m, self.n, self.k))

    def _kpartials_launcher(self, cfg: dict):
        return (
            CompiledProgram(fused_partials(self.m, self.n, self.k, KPARTIAL_SPLITS)),
            CompiledProgram(
                w4a16_fused_split_reduce(self.m, self.n, self.dtype_str, splits=KPARTIAL_SPLITS)()
            ),
        )

    def _fused_split_prefill_launcher(self, cfg: dict):
        splits = self._prefill_splits()
        return (
            CompiledProgram(
                w4a16_fused_split(
                    self.m,
                    self.n,
                    self.k,
                    self.dtype_str,
                    128,
                    128,
                    splits,
                    1024,
                    atomic=False,
                    half2_decode=True,
                )()
            ),
            CompiledProgram(
                w4a16_fused_split_reduce(self.m, self.n, self.dtype_str, splits=splits)()
            ),
        )

    def _fused_split_launcher(self, cfg: dict):
        block_m = 32
        return (
            CompiledProgram(w4a16_pad_rows(self.m, self.k, block_m)())
            if self.m < block_m
            else None,
            CompiledProgram(w4a16_fused_split(block_m, self.n, self.k, self.dtype_str)()),
            CompiledProgram(
                w4a16_fused_split_reduce(self.m, self.n, self.dtype_str, padded_m=block_m)()
            ),
        )

    def _split_warp_launcher(self, cfg: dict):
        return (
            CompiledProgram(w4a16_split_warp(self.n, self.k, self.dtype_str)()),
            CompiledProgram(w4a16_split_warp_reduce(self.n, self.dtype_str)()),
        )

    def _split_pair_launcher(self, cfg: dict):
        return (
            CompiledProgram(split_pair(self.n, self.k)),
            CompiledProgram(w4a16_split_warp_reduce(self.n, self.dtype_str, DECODE_SPLITS)()),
        )

    def _dequant_launcher(self, cfg: dict):
        return CompiledProgram(w4a16_dequant(self.n, self.k, self.dtype_str)())

    def request_tune(self) -> None:
        return None
