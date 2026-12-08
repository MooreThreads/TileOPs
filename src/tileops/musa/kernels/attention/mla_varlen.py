"""MUSA packed MLA using bounded query slabs and independent threads."""

import functools

import tilelang
import tilelang.language as T
import torch

from tileops._kernels.attention.call_spec import MLAVarlenFwdInterface
from tileops._kernels.kernel_base import Kernel
from tileops.backend._dispatch import device_facts_of
from tileops.musa.kernels.attention.mla_varlen_query_owner import query_owner


@functools.lru_cache(maxsize=64)
def _scores(batch, heads, dim_nope, dim_pe, dtype, causal, scale):
    total = T.dynamic("total")
    slab = 32

    @tilelang.jit(out_idx=[])
    def build():
        @T.prim_func
        def main(
            q: T.Tensor((total, heads, dim_nope + dim_pe), dtype),
            k_nope: T.Tensor((total, heads, dim_nope), dtype),
            k_pe: T.Tensor((total, dim_pe), dtype),
            cu: T.Tensor((batch + 1,), "int32"),
            scores: T.Tensor((slab, heads, total), "float32"),
            offset: T.int32,
        ):
            with T.Kernel(T.ceildiv(total, 32), heads, threads=128) as (tile, head):
                q_shared = T.alloc_shared((32, 64), dtype)
                k_shared = T.alloc_shared((32, 64), dtype)
                acc = T.alloc_fragment((32, 32), "float32")
                T.clear(acc)
                first_key = T.alloc_var("int32", 0)
                last_key = T.alloc_var("int32", 0)
                for request in T.serial(batch):
                    if (offset >= cu[request]) & (offset < cu[request + 1]):
                        first_key = cu[request]
                    if (T.min(offset + slab - 1, total - 1) >= cu[request]) & (
                        T.min(offset + slab - 1, total - 1) < cu[request + 1]
                    ):
                        last_key = cu[request + 1]
                if (tile * 32 < last_key) & ((tile + 1) * 32 > first_key):
                    for block in T.serial(T.ceildiv(dim_nope + dim_pe, 64)):
                        for row, channel in T.Parallel(32, 64):
                            query = offset + row
                            d = block * 64 + channel
                            q_shared[row, channel] = T.if_then_else(
                                (row < slab) & (query < total) & (d < dim_nope + dim_pe),
                                q[query, head, d],
                                T.cast(0, dtype),
                            )
                        for row, channel in T.Parallel(32, 64):
                            position = tile * 32 + row
                            d = block * 64 + channel
                            if (position < total) & (d < dim_nope + dim_pe):
                                if d < dim_nope:
                                    k_shared[row, channel] = k_nope[position, head, d]
                                else:
                                    k_shared[row, channel] = k_pe[position, d - dim_nope]
                            else:
                                k_shared[row, channel] = T.cast(0, dtype)
                        T.gemm(q_shared, k_shared, acc, transpose_B=True)
                    for row, lane in T.Parallel(32, 32):
                        query = offset + row
                        position = tile * 32 + lane
                        if (query < total) & (position < total):
                            start = T.alloc_var("int32", 0)
                            end = T.alloc_var("int32", 0)
                            for request in T.serial(batch):
                                if (query >= cu[request]) & (query < cu[request + 1]):
                                    start = cu[request]
                                    end = cu[request + 1]
                            valid = T.alloc_var("bool", (position >= start) & (position < end))
                            if causal:
                                valid = valid & (position <= query)
                            scores[row, head, tile * 32 + lane] = T.if_then_else(
                                valid, acc[row, lane] * T.float32(scale), -T.infinity("float32")
                            )

        return main

    return build()


@functools.lru_cache(maxsize=64)
def _reduce(heads, dim_v, dtype, batch=1):
    total = T.dynamic("total")
    slab = 32

    @tilelang.jit(out_idx=[])
    def build():
        @T.prim_func
        def main(
            scores: T.Tensor((slab, heads, total), "float32"),
            v: T.Tensor((total, heads, dim_v), dtype),
            cu: T.Tensor((batch + 1,), "int32"),
            output: T.Tensor((total, heads, dim_v), dtype),
            lse: T.Tensor((heads, total), "float32"),
            offset: T.int32,
        ):
            with T.Kernel(heads, T.ceildiv(dim_v, 32), threads=128) as (head, tile):
                logits = T.alloc_fragment((32, 64), "float32")
                maximum = T.alloc_fragment((32,), "float32")
                next_max = T.alloc_fragment((32,), "float32")
                factor = T.alloc_fragment((32,), "float32")
                normalizer = T.alloc_fragment((32,), "float32")
                chunk_sum = T.alloc_fragment((32,), "float32")
                probs = T.alloc_shared((32, 64), dtype)
                values = T.alloc_shared((64, 32), dtype)
                acc = T.alloc_fragment((32, 32), "float32")
                T.fill(maximum, -T.infinity("float32"))
                T.clear(normalizer)
                T.clear(acc)
                first_key = T.alloc_var("int32", 0)
                last_key = T.alloc_var("int32", 0)
                for request in T.serial(batch):
                    if (offset >= cu[request]) & (offset < cu[request + 1]):
                        first_key = cu[request]
                    if (T.min(offset + slab - 1, total - 1) >= cu[request]) & (
                        T.min(offset + slab - 1, total - 1) < cu[request + 1]
                    ):
                        last_key = cu[request + 1]
                for chunk in T.serial(first_key // 64, T.ceildiv(last_key, 64)):
                    for row, lane in T.Parallel(32, 64):
                        logits[row, lane] = T.if_then_else(
                            (offset + row < total)
                            & (chunk * 64 + lane >= first_key)
                            & (chunk * 64 + lane < last_key),
                            scores[row, head, chunk * 64 + lane],
                            -T.infinity("float32"),
                        )
                    T.reduce_max(logits, next_max, dim=1)
                    for row in T.Parallel(32):
                        next_max[row] = T.max(maximum[row], next_max[row])
                        factor[row] = T.if_then_else(
                            maximum[row] == -T.infinity("float32"),
                            T.float32(0),
                            T.exp(maximum[row] - next_max[row]),
                        )
                    for row, lane in T.Parallel(32, 64):
                        logits[row, lane] = T.if_then_else(
                            logits[row, lane] == -T.infinity("float32"),
                            T.float32(0),
                            T.exp(logits[row, lane] - next_max[row]),
                        )
                        probs[row, lane] = T.cast(logits[row, lane], dtype)
                    T.reduce_sum(logits, chunk_sum, dim=1)
                    for lane, channel in T.Parallel(64, 32):
                        values[lane, channel] = T.if_then_else(
                            (chunk * 64 + lane < total) & (tile * 32 + channel < dim_v),
                            v[chunk * 64 + lane, head, tile * 32 + channel],
                            T.cast(0, dtype),
                        )
                    for row, channel in T.Parallel(32, 32):
                        acc[row, channel] *= factor[row]
                    T.gemm(probs, values, acc)
                    for row in T.Parallel(32):
                        normalizer[row] = normalizer[row] * factor[row] + chunk_sum[row]
                        maximum[row] = next_max[row]
                for row, channel in T.Parallel(32, 32):
                    if (offset + row < total) & (tile * 32 + channel < dim_v):
                        output[offset + row, head, tile * 32 + channel] = T.cast(
                            T.if_then_else(
                                normalizer[row] > 0,
                                acc[row, channel] / normalizer[row],
                                T.float32(0),
                            ),
                            dtype,
                        )
                for row in T.Parallel(32):
                    if (offset + row < total) & (tile == 0):
                        lse[head, offset + row] = T.if_then_else(
                            normalizer[row] > 0,
                            maximum[row] + T.log(normalizer[row]),
                            -T.infinity("float32"),
                        )

        return main

    return build()


@functools.lru_cache(maxsize=128)
def _fused(batch, heads, dim_nope, dim_pe, dim_v, dtype, causal, scale):
    total = T.dynamic("total")
    slab = 32

    @tilelang.jit(out_idx=[])
    def build():
        @T.prim_func
        def main(
            q: T.Tensor((total, heads, dim_nope + dim_pe), dtype),
            k: T.Tensor((total, heads, dim_nope), dtype),
            pe: T.Tensor((total, dim_pe), dtype),
            v: T.Tensor((total, heads, dim_v), dtype),
            cu: T.Tensor((batch + 1,), "int32"),
            output: T.Tensor((total, heads, dim_v), dtype),
            lse: T.Tensor((heads, total), "float32"),
        ):
            with T.Kernel(T.ceildiv(total, 32), heads, T.ceildiv(dim_v, 128), threads=128) as (
                qtile,
                head,
                tile,
            ):
                offset = qtile * 32
                qs = T.alloc_shared((32, 64), dtype)
                ks = T.alloc_shared((64, 64), dtype)
                logits = T.alloc_fragment((32, 64), "float32")
                maximum = T.alloc_fragment((32,), "float32")
                next_max = T.alloc_fragment((32,), "float32")
                factor = T.alloc_fragment((32,), "float32")
                normalizer = T.alloc_fragment((32,), "float32")
                chunk_sum = T.alloc_fragment((32,), "float32")
                probs = T.alloc_shared((32, 64), dtype)
                values = T.alloc_shared((64, 128), dtype)
                acc = T.alloc_fragment((32, 128), "float32")
                T.fill(maximum, -T.infinity("float32"))
                T.clear(normalizer)
                T.clear(acc)
                first_key = T.alloc_var("int32", 0)
                last_key = T.alloc_var("int32", 0)
                for request in T.serial(batch):
                    if (offset >= cu[request]) & (offset < cu[request + 1]):
                        first_key = cu[request]
                    if (T.min(offset + slab - 1, total - 1) >= cu[request]) & (
                        T.min(offset + slab - 1, total - 1) < cu[request + 1]
                    ):
                        last_key = cu[request + 1]
                for chunk in T.serial(first_key // 64, T.ceildiv(last_key, 64)):
                    T.clear(logits)
                    for block in T.serial(T.ceildiv(dim_nope + dim_pe, 64)):
                        for row, d in T.Parallel(32, 64):
                            query = offset + row
                            channel = block * 64 + d
                            qs[row, d] = T.if_then_else(
                                (query < total) & (channel < dim_nope + dim_pe),
                                q[query, head, channel],
                                T.cast(0, dtype),
                            )
                        for lane, d in T.Parallel(64, 64):
                            position = chunk * 64 + lane
                            channel = block * 64 + d
                            if (position < total) & (channel < dim_nope + dim_pe):
                                if channel < dim_nope:
                                    ks[lane, d] = k[position, head, channel]
                                else:
                                    ks[lane, d] = pe[position, channel - dim_nope]
                            else:
                                ks[lane, d] = T.cast(0, dtype)
                        T.gemm(qs, ks, logits, transpose_B=True)
                    for row, lane in T.Parallel(32, 64):
                        start = T.alloc_var("int32", 0)
                        finish = T.alloc_var("int32", 0)
                        for request in T.serial(batch):
                            if (offset + row >= cu[request]) & (offset + row < cu[request + 1]):
                                start = cu[request]
                                finish = cu[request + 1]
                        valid = T.alloc_var(
                            "bool", (chunk * 64 + lane >= start) & (chunk * 64 + lane < finish)
                        )
                        if causal:
                            valid = valid & (chunk * 64 + lane <= offset + row)
                        logits[row, lane] = T.if_then_else(
                            valid, logits[row, lane] * T.float32(scale), -T.infinity("float32")
                        )
                    T.reduce_max(logits, next_max, dim=1)
                    for row in T.Parallel(32):
                        next_max[row] = T.max(maximum[row], next_max[row])
                        factor[row] = T.if_then_else(
                            maximum[row] == -T.infinity("float32"),
                            T.float32(0),
                            T.exp(maximum[row] - next_max[row]),
                        )
                    for row, lane in T.Parallel(32, 64):
                        logits[row, lane] = T.if_then_else(
                            logits[row, lane] == -T.infinity("float32"),
                            T.float32(0),
                            T.exp(logits[row, lane] - next_max[row]),
                        )
                        probs[row, lane] = T.cast(logits[row, lane], dtype)
                    T.reduce_sum(logits, chunk_sum, dim=1)
                    for lane, channel in T.Parallel(64, 128):
                        values[lane, channel] = T.if_then_else(
                            (chunk * 64 + lane < total) & (tile * 128 + channel < dim_v),
                            v[chunk * 64 + lane, head, tile * 128 + channel],
                            T.cast(0, dtype),
                        )
                    for row, channel in T.Parallel(32, 128):
                        acc[row, channel] *= factor[row]
                    T.gemm(probs, values, acc)
                    for row in T.Parallel(32):
                        normalizer[row] = normalizer[row] * factor[row] + chunk_sum[row]
                        maximum[row] = next_max[row]
                for row, channel in T.Parallel(32, 128):
                    if (offset + row < total) & (tile * 128 + channel < dim_v):
                        output[offset + row, head, tile * 128 + channel] = T.cast(
                            T.if_then_else(
                                normalizer[row] > 0,
                                acc[row, channel] / normalizer[row],
                                T.float32(0),
                            ),
                            dtype,
                        )
                for row in T.Parallel(32):
                    if (offset + row < total) & (tile == 0):
                        lse[head, offset + row] = T.if_then_else(
                            normalizer[row] > 0,
                            maximum[row] + T.log(normalizer[row]),
                            -T.infinity("float32"),
                        )

        return main

    return build()


class MusaMLAVarlenKernel(Kernel, MLAVarlenFwdInterface):
    devices = frozenset({"musa"})
    supported_archs = [31, 32]
    general = False

    @classmethod
    def refusal(cls, call):
        if call.dtype not in (torch.float16, torch.bfloat16) or call.dim_v <= 0:
            return "requires float16 or bfloat16 and a positive value dimension"
        return super().refusal(call)

    def __init__(self, call):
        super().__init__(device_index=call.device.index if call.device is not None else None)
        self.call = call
        self.init_config()
        dtype = self.dtype_to_str(call.dtype)
        scale = (
            call.sm_scale if call.sm_scale is not None else (call.dim_nope + call.dim_pe) ** -0.5
        )
        device = torch.device("musa", self.device_index)
        if (call.dim_nope, call.dim_pe, call.dim_v) == (128, 64, 128) and device_facts_of(
            device
        ).arch == 31:
            self.fused_kernel = query_owner(call.batch, call.heads, dtype, call.is_causal, scale)
        else:
            self.fused_kernel = _fused(
                call.batch,
                call.heads,
                call.dim_nope,
                call.dim_pe,
                call.dim_v,
                dtype,
                call.is_causal,
                scale,
            )

    @property
    def default_config(self):
        return {}

    def forward(self, q, k_nope, k_pe, v, cu_seqlens):
        total, heads, _ = q.shape
        output = torch.empty((total, heads, self.call.dim_v), dtype=q.dtype, device=q.device)
        lse = torch.empty((heads, total), dtype=torch.float32, device=q.device)
        self.fused_kernel(q, k_nope, k_pe, v, cu_seqlens, output, lse)
        return output, lse
