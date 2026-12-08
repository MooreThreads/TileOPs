"""Bounded-memory MUSA MLA backward using native MMA contractions."""

import functools

import tilelang
import tilelang.language as T
import torch

from tileops._kernels.attention.call_spec import MLADenseBwdInterface
from tileops._kernels.kernel_base import Kernel


@functools.lru_cache(maxsize=64)
def _delta(heads, dim_v, dtype):
    total_q = T.dynamic("total_q")
    width = tilelang.math.next_power_of_2(dim_v)

    @tilelang.jit(out_idx=[])
    def build():
        @T.prim_func
        def main(
            o: T.Tensor((total_q, heads, dim_v), dtype),
            do: T.Tensor((total_q, heads, dim_v), dtype),
            delta: T.Tensor((heads, total_q), "float32"),
        ):
            with T.Kernel(T.ceildiv(total_q, 32), heads, threads=128) as (tile, head):
                products = T.alloc_fragment((32, width), "float32")
                sums = T.alloc_fragment((32,), "float32")
                for row, d in T.Parallel(32, width):
                    query = tile * 32 + row
                    products[row, d] = T.if_then_else(
                        (query < total_q) & (d < dim_v),
                        T.cast(o[query, head, d], "float32")
                        * T.cast(do[query, head, d], "float32"),
                        T.float32(0),
                    )
                T.reduce_sum(products, sums, dim=1)
                for row in T.Parallel(32):
                    if tile * 32 + row < total_q:
                        delta[head, tile * 32 + row] = sums[row]

        return main

    return build()


@functools.lru_cache(maxsize=64)
def _dq(batch, heads, dim_qk, dim_v, dtype, causal, scale, packed, seq_q=1, seq_k=1):
    total_q, total_k = T.dynamic("total_q"), T.dynamic("total_k")
    dpad = tilelang.math.next_power_of_2(dim_qk)
    vpad = tilelang.math.next_power_of_2(dim_v)
    lse_shape = (heads, total_q) if packed else (batch, heads, seq_q)

    @tilelang.jit(out_idx=[])
    def build():
        @T.prim_func
        def main(
            q: T.Tensor((total_q, heads, dim_qk), dtype),
            k: T.Tensor((total_k, heads, dim_qk), dtype),
            v: T.Tensor((total_k, heads, dim_v), dtype),
            do: T.Tensor((total_q, heads, dim_v), dtype),
            lse: T.Tensor(lse_shape, "float32"),
            delta: T.Tensor((heads, total_q), "float32"),
            cuq: T.Tensor((batch + 1,), "int32"),
            cuk: T.Tensor((batch + 1,), "int32"),
            dq: T.Tensor((total_q, heads, dim_qk), dtype),
        ):
            with T.Kernel(T.ceildiv(total_q, 32), heads, threads=128) as (tile, head):
                T.use_swizzle(8, order="row", enable=not packed)
                qs = T.alloc_shared((32, dpad), dtype)
                ks = T.alloc_shared((32, dpad), dtype)
                # QK and dQ require different shared-memory layouts for K.
                kv = T.alloc_shared((32, dpad), dtype)
                dos = T.alloc_shared((32, vpad), dtype)
                vs = T.alloc_shared((32, vpad), dtype)
                ds = T.alloc_shared((32, 32), dtype)
                qend = T.alloc_shared((32,), "int32")
                kstart = T.alloc_shared((32,), "int32")
                kend = T.alloc_shared((32,), "int32")
                row_lse = T.alloc_shared((32,), "float32")
                row_delta = T.alloc_shared((32,), "float32")
                scores = T.alloc_fragment((32, 32), "float32")
                dp = T.alloc_fragment((32, 32), "float32")
                grad = T.alloc_fragment((32, dpad), "float32")
                T.clear(grad)
                for row in T.Parallel(32):
                    query = tile * 32 + row
                    qend[row], kstart[row], kend[row] = 0, 0, 0
                    row_lse[row], row_delta[row] = -T.infinity("float32"), T.float32(0)
                    if query < total_q:
                        if packed:
                            for request in T.serial(batch):
                                if (query >= cuq[request]) & (query < cuq[request + 1]):
                                    qend[row] = cuq[request + 1]
                                    kstart[row] = cuk[request]
                                    kend[row] = cuk[request + 1]
                            row_lse[row] = lse[head, query]
                        else:
                            qend[row] = (query // seq_q + 1) * seq_q
                            kstart[row] = query // seq_q * seq_k
                            kend[row] = (query // seq_q + 1) * seq_k
                            row_lse[row] = lse[query // seq_q, head, query % seq_q]
                        row_delta[row] = delta[head, query]
                for row, d in T.Parallel(32, dpad):
                    query = tile * 32 + row
                    qs[row, d] = T.if_then_else(
                        (query < total_q) & (d < dim_qk), q[query, head, d], T.cast(0, dtype)
                    )
                for row, d in T.Parallel(32, vpad):
                    query = tile * 32 + row
                    dos[row, d] = T.if_then_else(
                        (query < total_q) & (d < dim_v), do[query, head, d], T.cast(0, dtype)
                    )
                T.sync_threads()
                begin = T.alloc_var("int32", kstart[0])
                end = T.alloc_var("int32", kend[T.min(31, total_q - tile * 32 - 1)])
                if causal:
                    # Earlier requests must remain visible if this tile straddles a boundary.
                    last_row = T.min(31, total_q - tile * 32 - 1)
                    end = T.max(
                        kstart[last_row],
                        T.min(end, tile * 32 + last_row - qend[last_row] + kend[last_row] + 1),
                    )
                for block in T.serial(T.ceildiv(end - begin, 32)):
                    for row, d in T.Parallel(32, dpad):
                        key = begin + block * 32 + row
                        ks[row, d] = T.if_then_else(
                            (key < end) & (d < dim_qk), k[key, head, d], T.cast(0, dtype)
                        )
                    for row, d in T.Parallel(32, vpad):
                        key = begin + block * 32 + row
                        vs[row, d] = T.if_then_else(
                            (key < end) & (d < dim_v), v[key, head, d], T.cast(0, dtype)
                        )
                    T.clear(scores)
                    T.clear(dp)
                    T.gemm(qs, ks, scores, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
                    T.gemm(dos, vs, dp, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
                    for row, col in T.Parallel(32, 32):
                        query = tile * 32 + row
                        key = begin + block * 32 + col
                        valid = T.alloc_var(
                            "bool",
                            (query < total_q)
                            & (key >= kstart[row])
                            & (key < kend[row])
                            & (row_lse[row] != -T.infinity("float32")),
                        )
                        if causal:
                            valid = valid & (key <= query - qend[row] + kend[row])
                        probability = T.alloc_var("float32", T.float32(0))
                        if valid:
                            probability = T.exp(scores[row, col] * T.float32(scale) - row_lse[row])
                        ds[row, col] = T.cast(
                            probability * (dp[row, col] - row_delta[row]) * T.float32(scale), dtype
                        )
                    T.copy(ks, kv)
                    T.gemm(ds, kv, grad, policy=T.GemmWarpPolicy.FullRow)
                for row, d in T.Parallel(32, dpad):
                    query = tile * 32 + row
                    if (query < total_q) & (d < dim_qk):
                        dq[query, head, d] = T.cast(grad[row, d], dtype)

        return main

    return build()


@functools.lru_cache(maxsize=64)
def _dkdv(batch, heads, dim_qk, dim_v, dtype, causal, scale, packed, seq_q=1, seq_k=1):
    total_q, total_k = T.dynamic("total_q"), T.dynamic("total_k")
    dpad = tilelang.math.next_power_of_2(dim_qk)
    vpad = tilelang.math.next_power_of_2(dim_v)
    lse_shape = (heads, total_q) if packed else (batch, heads, seq_q)

    @tilelang.jit(out_idx=[])
    def build():
        @T.prim_func
        def main(
            q: T.Tensor((total_q, heads, dim_qk), dtype),
            k: T.Tensor((total_k, heads, dim_qk), dtype),
            v: T.Tensor((total_k, heads, dim_v), dtype),
            do: T.Tensor((total_q, heads, dim_v), dtype),
            lse: T.Tensor(lse_shape, "float32"),
            delta: T.Tensor((heads, total_q), "float32"),
            cuq: T.Tensor((batch + 1,), "int32"),
            cuk: T.Tensor((batch + 1,), "int32"),
            dk: T.Tensor((total_k, heads, dim_qk), dtype),
            dv: T.Tensor((total_k, heads, dim_v), dtype),
        ):
            with T.Kernel(T.ceildiv(total_k, 32), heads, threads=128) as (tile, head):
                T.use_swizzle(8, order="row", enable=not packed)
                qs = T.alloc_shared((32, dpad), dtype)
                qv = T.alloc_shared((32, dpad), dtype)
                ks = T.alloc_shared((32, dpad), dtype)
                dos = T.alloc_shared((32, vpad), dtype)
                dov = T.alloc_shared((32, vpad), dtype)
                vs = T.alloc_shared((32, vpad), dtype)
                ds = T.alloc_shared((32, 32), dtype)
                ps = T.alloc_shared((32, 32), dtype)
                qstarts = T.alloc_shared((32,), "int32")
                qends = T.alloc_shared((32,), "int32")
                if packed:
                    key_ends = T.alloc_shared((32,), "int32")
                row_qend = T.alloc_shared((32,), "int32")
                row_kstart = T.alloc_shared((32,), "int32")
                row_kend = T.alloc_shared((32,), "int32")
                row_lse = T.alloc_shared((32,), "float32")
                row_delta = T.alloc_shared((32,), "float32")
                scores = T.alloc_fragment((32, 32), "float32")
                dp = T.alloc_fragment((32, 32), "float32")
                grad_k = T.alloc_fragment((32, dpad), "float32")
                grad_v = T.alloc_fragment((32, vpad), "float32")
                T.clear(grad_k)
                T.clear(grad_v)
                for row in T.Parallel(32):
                    key = tile * 32 + row
                    qstarts[row], qends[row] = 0, 0
                    if packed:
                        key_ends[row] = 0
                    if key < total_k:
                        if packed:
                            for request in T.serial(batch):
                                if (key >= cuk[request]) & (key < cuk[request + 1]):
                                    qstarts[row] = cuq[request]
                                    qends[row] = cuq[request + 1]
                                    key_ends[row] = cuk[request + 1]
                        else:
                            qstarts[row] = key // seq_k * seq_q
                            qends[row] = (key // seq_k + 1) * seq_q
                for row, d in T.Parallel(32, dpad):
                    key = tile * 32 + row
                    ks[row, d] = T.if_then_else(
                        (key < total_k) & (d < dim_qk), k[key, head, d], T.cast(0, dtype)
                    )
                for row, d in T.Parallel(32, vpad):
                    key = tile * 32 + row
                    vs[row, d] = T.if_then_else(
                        (key < total_k) & (d < dim_v), v[key, head, d], T.cast(0, dtype)
                    )
                T.sync_threads()
                begin = T.alloc_var("int32", qstarts[0])
                end = T.alloc_var("int32", qends[T.min(31, total_k - tile * 32 - 1)])
                if causal:
                    key_end = T.alloc_var(
                        "int32", key_ends[0] if packed else (tile * 32 // seq_k + 1) * seq_k
                    )
                    # Keys at the start of the tile set the earliest possible causal query.
                    begin = T.max(begin, T.min(qends[0], tile * 32 - key_end + qends[0]))
                for block in T.serial(T.ceildiv(end - begin, 32)):
                    for row in T.Parallel(32):
                        query = begin + block * 32 + row
                        row_qend[row], row_kstart[row], row_kend[row] = 0, 0, 0
                        row_lse[row], row_delta[row] = -T.infinity("float32"), T.float32(0)
                        if query < end:
                            if packed:
                                for request in T.serial(batch):
                                    if (query >= cuq[request]) & (query < cuq[request + 1]):
                                        row_qend[row] = cuq[request + 1]
                                        row_kstart[row] = cuk[request]
                                        row_kend[row] = cuk[request + 1]
                                row_lse[row] = lse[head, query]
                            else:
                                row_qend[row] = (query // seq_q + 1) * seq_q
                                row_kstart[row] = query // seq_q * seq_k
                                row_kend[row] = (query // seq_q + 1) * seq_k
                                row_lse[row] = lse[query // seq_q, head, query % seq_q]
                            row_delta[row] = delta[head, query]
                    for row, d in T.Parallel(32, dpad):
                        query = begin + block * 32 + row
                        qs[row, d] = T.if_then_else(
                            (query < end) & (d < dim_qk), q[query, head, d], T.cast(0, dtype)
                        )
                    for row, d in T.Parallel(32, vpad):
                        query = begin + block * 32 + row
                        dos[row, d] = T.if_then_else(
                            (query < end) & (d < dim_v), do[query, head, d], T.cast(0, dtype)
                        )
                    T.clear(scores)
                    T.clear(dp)
                    T.gemm(qs, ks, scores, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
                    T.gemm(dos, vs, dp, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
                    for row, col in T.Parallel(32, 32):
                        query = begin + block * 32 + row
                        key = tile * 32 + col
                        valid = T.alloc_var(
                            "bool",
                            (query < end)
                            & (key >= row_kstart[row])
                            & (key < row_kend[row])
                            & (row_lse[row] != -T.infinity("float32")),
                        )
                        if causal:
                            valid = valid & (key <= query - row_qend[row] + row_kend[row])
                        probability = T.alloc_var("float32", T.float32(0))
                        if valid:
                            probability = T.exp(scores[row, col] * T.float32(scale) - row_lse[row])
                        ps[row, col] = T.cast(probability, dtype)
                        ds[row, col] = T.cast(
                            probability * (dp[row, col] - row_delta[row]) * T.float32(scale), dtype
                        )
                    T.copy(qs, qv)
                    T.copy(dos, dov)
                    T.gemm(ds, qv, grad_k, transpose_A=True, policy=T.GemmWarpPolicy.FullRow)
                    T.gemm(ps, dov, grad_v, transpose_A=True, policy=T.GemmWarpPolicy.FullRow)
                for row, d in T.Parallel(32, dpad):
                    key = tile * 32 + row
                    if (key < total_k) & (d < dim_qk):
                        dk[key, head, d] = T.cast(grad_k[row, d], dtype)
                for row, d in T.Parallel(32, vpad):
                    key = tile * 32 + row
                    if (key < total_k) & (d < dim_v):
                        dv[key, head, d] = T.cast(grad_v[row, d], dtype)

        return main

    return build()


def _backward(q, k, v, o, do, lse, cuq, cuk, batch, causal, scale, packed, seq_q=1, seq_k=1):
    """All numerical work stays in the three native kernels; allocations only here."""
    heads, dim_qk, dim_v = q.shape[1], q.shape[2], v.shape[2]
    dtype = str(q.dtype).split(".")[-1]
    delta = torch.empty((heads, q.shape[0]), device=q.device, dtype=torch.float32)
    dq, dk, dv = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
    if q.shape[0]:
        _delta(heads, dim_v, dtype)(o, do, delta)
        _dq(batch, heads, dim_qk, dim_v, dtype, causal, scale, packed, seq_q, seq_k)(
            q, k, v, do, lse, delta, cuq, cuk, dq
        )
    if k.shape[0]:
        _dkdv(batch, heads, dim_qk, dim_v, dtype, causal, scale, packed, seq_q, seq_k)(
            q, k, v, do, lse, delta, cuq, cuk, dk, dv
        )
    return dq, dk, dv


class MusaMLADenseBwdKernel(Kernel, MLADenseBwdInterface):
    devices = frozenset({"musa"})
    supported_archs = [31, 32]

    def __init__(self, call):
        super().__init__()
        self.call = call

    def forward(self, q, k, v, o, do, lse):
        batch, seq_q, heads, dim_qk = q.shape
        seq_k, dim_v = k.shape[1], v.shape[-1]
        if (
            seq_q == seq_k
            and seq_q > 0
            and seq_q % 64 == 0
            and dim_qk == 192
            and dim_v == 128
            and self.call.is_causal
            and self.call.sm_scale is None
        ):
            from tileops.musa.kernels.attention.mla_dense_bwd_swizzled import run

            return run(q, k, v, o, do, lse)
        offsets = torch.empty((batch + 1,), device=q.device, dtype=torch.int32)
        dq, dk, dv = _backward(
            q.view(-1, heads, dim_qk),
            k.view(-1, heads, dim_qk),
            v.view(-1, heads, dim_v),
            o.view(-1, heads, dim_v),
            do.view(-1, heads, dim_v),
            lse,
            offsets,
            offsets,
            batch,
            self.call.is_causal,
            self.call.sm_scale if self.call.sm_scale is not None else dim_qk**-0.5,
            False,
            seq_q,
            seq_k,
        )
        return dq.view_as(q), dk.view_as(k), dv.view_as(v)
