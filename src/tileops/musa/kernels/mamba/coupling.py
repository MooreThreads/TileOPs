"""MUSA body for the SSD chunk coupling matrix ``C @ B.T``."""

import functools
from collections.abc import Callable

import tilelang
import tilelang.language as T
import torch

from tileops._kernels.mamba.ssd_chunk_coupling import SSDChunkCouplingKernel

__all__ = ["MusaSSDChunkCouplingKernel", "musa_chunk_coupling_kernel"]


@tilelang.jit(out_idx=[-1])
def _bf16_coupling_microtile(
    batch,
    chunks,
    groups,
    chunk,
    state,
    block_l,
    block_s,
    block_k,
    threads,
):
    """Reuse each pair of FP32 operand vectors across a 4x4 register tile."""
    input_shape = (batch, chunks * chunk, groups, state)
    output_shape = (batch, chunks, groups, chunk, chunk)
    micro = 4
    col_lanes = block_s // micro

    @T.prim_func
    def main(
        C_mat: T.Tensor(input_shape, "bfloat16"),
        B_mat: T.Tensor(input_shape, "bfloat16"),
        output: T.Tensor(output_shape, "bfloat16"),
    ):
        with T.Kernel(
            T.ceildiv(chunk, block_l),
            T.ceildiv(chunk, block_s),
            batch * chunks * groups,
            threads=threads,
        ) as (row_tile, col_tile, owner):
            batch_idx = owner // (chunks * groups)
            chunk_idx = owner // groups % chunks
            group_idx = owner % groups
            row_base = row_tile * block_l
            col_base = col_tile * block_s
            if col_base < row_base + block_l:
                lane = T.get_thread_binding()
                lane_row = lane // col_lanes * micro
                lane_col = lane % col_lanes * micro
                c_shared = T.alloc_shared((block_k, block_l + 1), "float32")
                b_shared = T.alloc_shared((block_k, block_s + 1), "float32")
                acc = T.alloc_local((micro, micro), "float32")
                left = T.alloc_local((micro,), "float32")
                right = T.alloc_local((micro,), "float32")
                for row in T.unroll(micro):
                    for col in T.unroll(micro):
                        acc[row, col] = 0.0
                for panel in T.serial(T.ceildiv(state, block_k)):
                    k_base = panel * block_k
                    for row, key in T.Parallel(block_l, block_k):
                        c_shared[key, row] = T.if_then_else(
                            row_base + row < chunk and k_base + key < state,
                            T.cast(
                                C_mat[
                                    batch_idx,
                                    chunk_idx * chunk + row_base + row,
                                    group_idx,
                                    k_base + key,
                                ],
                                "float32",
                            ),
                            0.0,
                        )
                    for col, key in T.Parallel(block_s, block_k):
                        b_shared[key, col] = T.if_then_else(
                            col_base + col < chunk and k_base + key < state,
                            T.cast(
                                B_mat[
                                    batch_idx,
                                    chunk_idx * chunk + col_base + col,
                                    group_idx,
                                    k_base + key,
                                ],
                                "float32",
                            ),
                            0.0,
                        )
                    T.sync_threads()
                    for segment in T.serial(block_k // 4):
                        for offset in T.unroll(4):
                            key = segment * 4 + offset
                            for row in T.unroll(micro):
                                left[row] = c_shared[key, lane_row + row]
                            for col in T.unroll(micro):
                                right[col] = b_shared[key, lane_col + col]
                            for row in T.unroll(micro):
                                for col in T.unroll(micro):
                                    acc[row, col] = acc[row, col] + left[row] * right[col]
                    T.sync_threads()
                for local_row in T.unroll(micro):
                    for local_col in T.unroll(micro):
                        row = row_base + lane_row + local_row
                        col = col_base + lane_col + local_col
                        if row < chunk and col < chunk:
                            output[batch_idx, chunk_idx, group_idx, row, col] = T.if_then_else(
                                col <= row,
                                T.cast(acc[local_row, local_col], "bfloat16"),
                                T.bfloat16(0.0),
                            )
            else:
                for row, col in T.Parallel(block_l, block_s):
                    if row_base + row < chunk and col_base + col < chunk:
                        output[batch_idx, chunk_idx, group_idx, row_base + row, col_base + col] = (
                            0.0
                        )

    return main


@functools.lru_cache(maxsize=32)
def musa_chunk_coupling_kernel(
    batch: int,
    num_chunks: int,
    n_groups: int,
    chunk_len: int,
    d_state: int,
    dtype: str,
) -> Callable:
    accum_dtype = "float"
    # A bf16 result's last place is wider than this case's tolerance at the magnitudes the
    # stored matrix reaches, so two fp32 accumulation orders can disagree by one code even
    # though both are fp32-accurate. bf16 therefore multiplies in fp32 too, the order the
    # reference's fp32 einsum takes; an fp16 result has room for the tensor-core order.
    exact = dtype == "bfloat16"
    tile_dtype = "float32" if exact else dtype
    B = batch
    C = num_chunks
    G = n_groups
    Q = chunk_len
    N = d_state
    S = C * Q

    @tilelang.jit(out_idx=[-1])
    def kernel_func(block_l: int, block_s: int, block_n: int, threads: int):
        C_shape = (B, S, G, N)
        B_shape = (B, S, G, N)
        cb_shape = (B, C, G, Q, Q)

        @T.prim_func
        def main(
            C_mat: T.Tensor(C_shape, dtype),
            B_mat: T.Tensor(B_shape, dtype),
            cb: T.Tensor(cb_shape, dtype),
        ):
            with T.Kernel(
                T.ceildiv(Q, block_l),
                T.ceildiv(Q, block_s),
                B * C * G,
                threads=threads,
            ) as (bl, bs, bcg):
                bb = bcg // (C * G)
                cg = bcg % (C * G)
                bc = cg // G
                bg = cg % G
                l0 = bl * block_l
                s0 = bs * block_s
                if s0 < l0 + block_l:
                    C_tile = T.alloc_shared((block_l, block_n), tile_dtype)
                    B_tile = T.alloc_shared((block_s, block_n), tile_dtype)
                    acc = T.alloc_fragment((block_l, block_s), accum_dtype)
                    T.clear(acc)
                    for n_blk in T.serial(T.ceildiv(N, block_n)):
                        n0 = n_blk * block_n
                        for ll, nn in T.Parallel(block_l, block_n):
                            l_abs = l0 + ll
                            n_abs = n0 + nn
                            if l_abs < Q and n_abs < N:
                                C_tile[ll, nn] = T.cast(
                                    C_mat[bb, bc * Q + l_abs, bg, n_abs], tile_dtype
                                )
                            else:
                                C_tile[ll, nn] = T.cast(T.float32(0.0), tile_dtype)
                        for ss, nn in T.Parallel(block_s, block_n):
                            s_abs = s0 + ss
                            n_abs = n0 + nn
                            if s_abs < Q and n_abs < N:
                                B_tile[ss, nn] = T.cast(
                                    B_mat[bb, bc * Q + s_abs, bg, n_abs], tile_dtype
                                )
                            else:
                                B_tile[ss, nn] = T.cast(T.float32(0.0), tile_dtype)
                        T.sync_threads()
                        T.gemm(
                            C_tile,
                            B_tile,
                            acc,
                            transpose_B=True,
                            policy=T.GemmWarpPolicy.FullRow,
                        )
                        T.sync_threads()
                    for ll, ss in T.Parallel(block_l, block_s):
                        l_abs = l0 + ll
                        s_abs = s0 + ss
                        if l_abs < Q and s_abs < Q:
                            if s_abs <= l_abs:
                                cb[bb, bc, bg, l_abs, s_abs] = T.cast(acc[ll, ss], dtype)
                            else:
                                cb[bb, bc, bg, l_abs, s_abs] = T.cast(T.float32(0.0), dtype)
                else:
                    for ll, ss in T.Parallel(block_l, block_s):
                        l_abs = l0 + ll
                        s_abs = s0 + ss
                        if l_abs < Q and s_abs < Q:
                            cb[bb, bc, bg, l_abs, s_abs] = T.cast(T.float32(0.0), dtype)

        return main

    return kernel_func


class MusaSSDChunkCouplingKernel(SSDChunkCouplingKernel):
    devices = frozenset({"musa"})
    supported_archs = [31, 32]
    general = False

    def __init__(
        self,
        batch: int,
        num_chunks: int,
        n_groups: int,
        chunk_len: int,
        d_state: int,
        dtype: torch.dtype,
        config: dict | None = None,
    ) -> None:
        super().__init__(batch, num_chunks, n_groups, chunk_len, d_state, dtype, config)
        self.kernel = musa_chunk_coupling_kernel(
            batch, num_chunks, n_groups, chunk_len, d_state, self.dtype_str
        )
        self._bf16_kernel = functools.partial(
            _bf16_coupling_microtile, batch, num_chunks, n_groups, chunk_len, d_state
        )

    @property
    def default_config(self) -> dict:
        """The FP32 SIMT tile keeps 16 outputs per lane and one short K panel in shared."""
        if self.dtype == torch.bfloat16:
            return {"block_l": 32, "block_s": 64, "block_n": 16, "threads": 128}
        return super().default_config

    def _compile(self, cfg: dict):
        block_l, block_s, block_n, threads = (
            cfg[key] for key in ("block_l", "block_s", "block_n", "threads")
        )
        if (
            self.dtype == torch.bfloat16
            and block_l % 4 == block_s % 4 == block_n % 4 == 0
            and block_l * block_s == threads * 16
        ):
            return self._bf16_kernel(block_l, block_s, block_n, threads)
        return super()._compile(cfg)

    def request_tune(self) -> None:
        return None
