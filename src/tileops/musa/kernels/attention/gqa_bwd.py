"""Native MUSA GQA backward, with explicit float32 grouped-KV reduction."""

import functools

import tilelang
import tilelang.language as T
import torch

from tileops._kernels.attention.call_spec import GQABwdInterface
from tileops._kernels.constants import LOG2E
from tileops._kernels.kernel_base import Kernel
from tileops.musa.kernels.attention.gqa_bwd_fused import run as run_fused
from tileops.musa.kernels.attention.gqa_bwd_key_owner import KEY_ROWS, SHARED_BYTES
from tileops.musa.kernels.attention.gqa_bwd_key_owner import run as run_key_owner
from tileops.musa.kernels.attention.gqa_bwd_paired import _full_tile_mha, _kv_prefix
from tileops.musa.kernels.attention.gqa_bwd_paired import run as run_paired

_PAIRED_QUERY_ROWS = 128
_PAIRED_SCAN_ROWS = 64
_PAIRED_SCAN_TILE_BUDGET = 32


def _paired_head_tile(batch, seq, heads, group, sm_count):
    """Prefer query ownership once it can fill waves and reuse the staged KV tiles."""
    q_tiles = tilelang.cdiv(seq, _PAIRED_QUERY_ROWS)
    if q_tiles < 4:
        return 0
    if group == 1:
        return 1
    if group % 2 or (q_tiles < 8 and (group < 4 or batch * heads * q_tiles < 2 * sm_count)):
        return 0
    for pack in (8, 4, 2):
        rows = _PAIRED_QUERY_ROWS // pack
        grid = batch * (heads // pack) * tilelang.cdiv(seq, rows)
        if group % pack == 0 and grid >= sm_count:
            return pack
    return 0


def _key_owner_worthwhile(call, batch, seq, heads, group):
    """Require enough independent key tiles to cover waves of atomic dQ updates."""
    key_tiles, remainder = divmod(seq, KEY_ROWS)
    min_waves = 8
    min_grouped_tiles = 8
    return (
        call.arch == 31
        and call.smem_budget >= SHARED_BYTES
        and remainder == 0
        and key_tiles * batch * heads >= min_waves * call.sm_count
        and (group == 1 or key_tiles >= min_grouped_tiles)
    )


@functools.lru_cache(maxsize=64)
def _dq(batch, heads, heads_kv, dim, dtype, causal, scale):
    seq = T.dynamic("seq")
    width = tilelang.math.next_power_of_2(dim)
    group = heads // heads_kv

    @tilelang.jit(out_idx=[])
    def build():
        @T.prim_func
        def main(
            q: T.Tensor((batch, seq, heads, dim), dtype),
            k: T.Tensor((batch, seq, heads_kv, dim), dtype),
            v: T.Tensor((batch, seq, heads_kv, dim), dtype),
            do: T.Tensor((batch, seq, heads, dim), dtype),
            lse: T.Tensor((batch, heads, seq), "float32"),
            delta: T.Tensor((batch, heads, seq), "float32"),
            dq: T.Tensor((batch, seq, heads, dim), dtype),
        ):
            with T.Kernel(T.ceildiv(seq, 32), heads, batch, threads=128) as (tile, head, bid):
                qs = T.alloc_shared((32, width), dtype)
                ks = T.alloc_shared((32, width), dtype)
                kv = T.alloc_shared((32, width), dtype)
                dos = T.alloc_shared((32, width), dtype)
                vs = T.alloc_shared((32, width), dtype)
                ds = T.alloc_shared((32, 32), dtype)
                row_lse = T.alloc_shared((32,), "float32")
                row_delta = T.alloc_shared((32,), "float32")
                score = T.alloc_fragment((32, 32), "float32")
                dp = T.alloc_fragment((32, 32), "float32")
                grad = T.alloc_fragment((32, width), "float32")
                T.clear(grad)
                for row, d in T.Parallel(32, width):
                    query = tile * 32 + row
                    qs[row, d] = T.if_then_else(
                        (query < seq) & (d < dim), q[bid, query, head, d], T.cast(0, dtype)
                    )
                    dos[row, d] = T.if_then_else(
                        (query < seq) & (d < dim), do[bid, query, head, d], T.cast(0, dtype)
                    )
                for row in T.Parallel(32):
                    query = tile * 32 + row
                    row_lse[row] = T.if_then_else(
                        query < seq, lse[bid, head, query], T.infinity("float32")
                    )
                    row_delta[row] = T.if_then_else(
                        query < seq, delta[bid, head, query], T.float32(0)
                    )
                end = T.alloc_var("int32", seq)
                if causal:
                    end = T.min(seq, (tile + 1) * 32)
                for block in T.serial(T.ceildiv(end, 32)):
                    for row, d in T.Parallel(32, width):
                        key = block * 32 + row
                        ks[row, d] = T.if_then_else(
                            (key < end) & (d < dim), k[bid, key, head // group, d], T.cast(0, dtype)
                        )
                        vs[row, d] = T.if_then_else(
                            (key < end) & (d < dim), v[bid, key, head // group, d], T.cast(0, dtype)
                        )
                    T.clear(score)
                    T.clear(dp)
                    T.gemm(qs, ks, score, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
                    T.gemm(dos, vs, dp, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
                    for row, col in T.Parallel(32, 32):
                        query = tile * 32 + row
                        key = block * 32 + col
                        valid = T.alloc_var(
                            "bool",
                            (query < seq) & (key < seq) & (row_lse[row] != T.infinity("float32")),
                        )
                        if causal:
                            valid = valid & (key <= query)
                        probability = T.alloc_var("float32", T.float32(0))
                        if valid:
                            probability = T.exp2(
                                score[row, col] * T.float32(scale * LOG2E) - row_lse[row]
                            )
                        ds[row, col] = T.cast(
                            probability * (dp[row, col] * T.float32(scale) - row_delta[row]), dtype
                        )
                    # Separate K layouts for QK^T and dS*K.
                    T.copy(ks, kv)
                    T.gemm(ds, kv, grad, policy=T.GemmWarpPolicy.FullRow)
                for row, d in T.Parallel(32, width):
                    query = tile * 32 + row
                    if (query < seq) & (d < dim):
                        dq[bid, T.cast(tile, "int64") * 32 + T.cast(row, "int64"), head, d] = (
                            T.cast(grad[row, d], dtype)
                        )

        return main

    return build()


@functools.lru_cache(maxsize=64)
def _dkdv_partial(batch, heads, heads_kv, dim, dtype, causal, scale, partial_dtype):
    seq = T.dynamic("seq")
    width = tilelang.math.next_power_of_2(dim)
    group = heads // heads_kv

    @tilelang.jit(out_idx=[])
    def build():
        @T.prim_func
        def main(
            q: T.Tensor((batch, seq, heads, dim), dtype),
            k: T.Tensor((batch, seq, heads_kv, dim), dtype),
            v: T.Tensor((batch, seq, heads_kv, dim), dtype),
            do: T.Tensor((batch, seq, heads, dim), dtype),
            lse: T.Tensor((batch, heads, seq), "float32"),
            delta: T.Tensor((batch, heads, seq), "float32"),
            dk: T.Tensor((batch, seq, heads, dim), partial_dtype),
            dv: T.Tensor((batch, seq, heads, dim), partial_dtype),
        ):
            with T.Kernel(T.ceildiv(seq, 32), heads, batch, threads=128) as (tile, head, bid):
                qs = T.alloc_shared((32, width), dtype)
                accum_dtype = dtype
                qv = T.alloc_shared((32, width), accum_dtype)
                ks = T.alloc_shared((32, width), dtype)
                dos = T.alloc_shared((32, width), dtype)
                dov = T.alloc_shared((32, width), dtype) if accum_dtype == dtype else None
                vs = T.alloc_shared((32, width), dtype)
                ds = T.alloc_shared((32, 32), accum_dtype)
                ps = T.alloc_shared((32, 32), accum_dtype)
                row_lse = T.alloc_shared((32,), "float32")
                row_delta = T.alloc_shared((32,), "float32")
                score = T.alloc_fragment((32, 32), "float32")
                dp = T.alloc_fragment((32, 32), "float32")
                grad_k = T.alloc_fragment((32, width), "float32")
                grad_v = T.alloc_fragment((32, width), "float32")
                T.clear(grad_k)
                T.clear(grad_v)
                for row, d in T.Parallel(32, width):
                    key = tile * 32 + row
                    ks[row, d] = T.if_then_else(
                        (key < seq) & (d < dim), k[bid, key, head // group, d], T.cast(0, dtype)
                    )
                    vs[row, d] = T.if_then_else(
                        (key < seq) & (d < dim), v[bid, key, head // group, d], T.cast(0, dtype)
                    )
                begin = T.alloc_var("int32", 0)
                if causal:
                    begin = tile * 32
                for block in T.serial(T.ceildiv(seq - begin, 32)):
                    for row, d in T.Parallel(32, width):
                        query = begin + block * 32 + row
                        qs[row, d] = T.if_then_else(
                            (query < seq) & (d < dim), q[bid, query, head, d], T.cast(0, dtype)
                        )
                        dos[row, d] = T.if_then_else(
                            (query < seq) & (d < dim), do[bid, query, head, d], T.cast(0, dtype)
                        )
                    for row in T.Parallel(32):
                        query = begin + block * 32 + row
                        row_lse[row] = T.if_then_else(
                            query < seq, lse[bid, head, query], T.infinity("float32")
                        )
                        row_delta[row] = T.if_then_else(
                            query < seq, delta[bid, head, query], T.float32(0)
                        )
                    T.clear(score)
                    T.clear(dp)
                    T.gemm(qs, ks, score, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
                    T.gemm(dos, vs, dp, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
                    for row, col in T.Parallel(32, 32):
                        query = begin + block * 32 + row
                        key = tile * 32 + col
                        valid = T.alloc_var(
                            "bool",
                            (query < seq) & (key < seq) & (row_lse[row] != T.infinity("float32")),
                        )
                        if causal:
                            valid = valid & (key <= query)
                        probability = T.alloc_var("float32", T.float32(0))
                        if valid:
                            probability = T.exp2(
                                score[row, col] * T.float32(scale * LOG2E) - row_lse[row]
                            )
                        ps[row, col] = probability
                        ds[row, col] = probability * (
                            dp[row, col] * T.float32(scale) - row_delta[row]
                        )
                    T.copy(qs, qv)
                    T.gemm(ds, qv, grad_k, transpose_A=True, policy=T.GemmWarpPolicy.FullRow)
                    if accum_dtype == dtype:
                        T.copy(dos, dov)
                        T.gemm(ps, dov, grad_v, transpose_A=True, policy=T.GemmWarpPolicy.FullRow)
                    else:
                        T.copy(dos, qv)
                        T.gemm(ps, qv, grad_v, transpose_A=True, policy=T.GemmWarpPolicy.FullRow)
                for row, d in T.Parallel(32, width):
                    key = tile * 32 + row
                    if (key < seq) & (d < dim):
                        dk[bid, T.cast(tile, "int64") * 32 + T.cast(row, "int64"), head, d] = (
                            T.cast(grad_k[row, d], partial_dtype)
                        )
                        dv[bid, T.cast(tile, "int64") * 32 + T.cast(row, "int64"), head, d] = (
                            T.cast(grad_v[row, d], partial_dtype)
                        )

        return main

    return build()


@functools.lru_cache(maxsize=64)
def _reduce_kv(batch, heads, heads_kv, dim, dtype):
    seq = T.dynamic("seq")
    group = heads // heads_kv
    groups_pad = tilelang.math.next_power_of_2(group)

    @tilelang.jit(out_idx=[])
    def build():
        @T.prim_func
        def main(
            pk: T.Tensor((batch, seq, heads, dim), "float32"),
            pv: T.Tensor((batch, seq, heads, dim), "float32"),
            dk: T.Tensor((batch, seq, heads_kv, dim), dtype),
            dv: T.Tensor((batch, seq, heads_kv, dim), dtype),
        ):
            with T.Kernel(T.ceildiv(dim, 64), batch * seq, heads_kv, threads=128) as (
                channel,
                token,
                head,
            ):
                fk = T.alloc_fragment((groups_pad, 64), "float32")
                fv = T.alloc_fragment((groups_pad, 64), "float32")
                sk = T.alloc_fragment((64,), "float32")
                sv = T.alloc_fragment((64,), "float32")
                for g, d in T.Parallel(groups_pad, 64):
                    col = channel * 64 + d
                    fk[g, d] = T.if_then_else(
                        (g < group) & (col < dim),
                        pk[token // seq, token % seq, head * group + g, col],
                        T.float32(0),
                    )
                    fv[g, d] = T.if_then_else(
                        (g < group) & (col < dim),
                        pv[token // seq, token % seq, head * group + g, col],
                        T.float32(0),
                    )
                T.reduce_sum(fk, sk, dim=0)
                T.reduce_sum(fv, sv, dim=0)
                for d in T.Parallel(64):
                    if channel * 64 + d < dim:
                        dk[token // seq, token % seq, head, channel * 64 + d] = T.cast(sk[d], dtype)
                        dv[token // seq, token % seq, head, channel * 64 + d] = T.cast(sv[d], dtype)

        return main

    return build()


class NativeGQABwdKernel(Kernel, GQABwdInterface):
    devices = frozenset({"musa"})
    supported_archs = [31, 32]
    general = False
    owns_dq_accum = True
    waits_for_preprocess = False

    @classmethod
    def entry_for(cls, call):
        return call, lambda: cls(call)

    @classmethod
    def refusal(cls, call):
        if call.softcap != 0.0:
            return "does not serve softcap"
        if call.uses_sliding_window:
            return "does not serve a sliding window"
        if call.dim % 16:
            return f"head dim must be a multiple of 16 for the MMA contraction, got {call.dim}"
        width = tilelang.math.next_power_of_2(call.dim)
        if call.heads == call.heads_kv:
            need = (6 * 32 * width + 2 * 32 * 32) * call.dtype.itemsize + 256
        else:
            need = 4 * 32 * width * call.dtype.itemsize + 32 * width * 4 + 2 * 32 * 32 * 4 + 256
        if call.smem_budget and need > call.smem_budget:
            return f"needs at least {need} bytes of shared memory per block; device gives {call.smem_budget}"
        return None

    def __init__(self, call):
        super().__init__()
        self.call = call

    def _paired_tiles(self, batch, seq, heads, heads_kv, dim):
        call = self.call
        if not (call.is_causal and call.sm_scale is None and dim == 128):
            return 0
        if tilelang.cdiv(seq, _PAIRED_SCAN_ROWS) > _PAIRED_SCAN_TILE_BUDGET:
            return 0
        return _paired_head_tile(batch, seq, heads, heads // heads_kv, call.sm_count)

    def forward_with_fused_preprocess(self, q, k, v, do, o, lse):
        batch, seq, heads, dim = q.shape
        heads_kv = k.shape[2]
        pack = self._paired_tiles(batch, seq, heads, heads_kv, dim)
        if not pack:
            return None
        group = heads // heads_kv
        if _key_owner_worthwhile(self.call, batch, seq, heads, group):
            dq, dk, dv = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
            return run_key_owner(q, k, v, do, o.contiguous(), lse, dq, dk, dv)
        query_rows = _PAIRED_QUERY_ROWS // pack
        if not _full_tile_mha(seq, query_rows, group, _kv_prefix(seq, query_rows, group)):
            return None
        dq, dk, dv = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
        return run_paired(q, k, v, do, lse, o.contiguous(), dq, dk, dv, pack, fused_stats=True)

    def forward(self, q, k, v, do, lse, delta, dq_accum):
        batch, seq, heads, dim = q.shape
        heads_kv = k.shape[2]
        dtype = str(q.dtype).split(".")[-1]
        scale = self.call.sm_scale if self.call.sm_scale is not None else dim**-0.5
        dq, dk, dv = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
        pack = self._paired_tiles(batch, seq, heads, heads_kv, dim)
        if pack:
            return run_paired(q, k, v, do, lse, delta, dq, dk, dv, pack)
            if seq % 64 == 0:
                return run_fused(q, k, v, do, lse, delta, dq, dk, dv)
        _dq(batch, heads, heads_kv, dim, dtype, self.call.is_causal, scale)(
            q, k, v, do, lse, delta, dq
        )
        if heads == heads_kv:
            _dkdv_partial(batch, heads, heads_kv, dim, dtype, self.call.is_causal, scale, dtype)(
                q, k, v, do, lse, delta, dk, dv
            )
        else:
            partial_k = torch.empty(q.shape, dtype=torch.float32, device=q.device)
            partial_v = torch.empty_like(partial_k)
            _dkdv_partial(
                batch, heads, heads_kv, dim, dtype, self.call.is_causal, scale, "float32"
            )(q, k, v, do, lse, delta, partial_k, partial_v)
            _reduce_kv(batch, heads, heads_kv, dim, dtype)(partial_k, partial_v, dk, dv)
        return dq, dk, dv
