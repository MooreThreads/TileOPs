import functools
import math

import tilelang
import tilelang.language as T
import torch

from tileops._kernels.attention.call_spec import GQAPagedFwdInterface
from tileops._kernels.kernel_base import Kernel
from tileops.musa.kernels.attention.gqa_paged_decode_mma import decode_mma, gather
from tileops.musa.kernels.attention.gqa_paged_decode_tme import decode_split, split_plan


@functools.lru_cache(maxsize=32)
def _gqa_paged_decode(heads, heads_kv, dim, page_size, dtype, sm_scale, causal):
    block = 64
    dim_pad = tilelang.next_power_of_2(dim)
    group_size = heads // heads_kv

    @tilelang.jit(out_idx=[])
    def build():
        batch = T.dynamic("batch")
        pool_pages = T.dynamic("pool_pages")
        max_pages = T.dynamic("max_pages")

        @T.prim_func
        def main(
            q: T.Tensor((batch, heads, dim), dtype),
            k_pool: T.Tensor((pool_pages, heads_kv, dim), dtype),
            v_pool: T.Tensor((pool_pages, heads_kv, dim), dtype),
            cache_seqlens: T.Tensor((batch,), "int32"),
            page_table: T.Tensor((batch, max_pages), "int32"),
            output: T.Tensor((batch, heads, dim), dtype),
        ):
            with T.Kernel(batch, heads, threads=128) as (batch_index, head):
                scores = T.alloc_fragment((block,), "float32")
                weights = T.alloc_shared((block,), "float32")
                chunk_max = T.alloc_fragment((1,), "float32")
                chunk_sum = T.alloc_fragment((1,), "float32")
                accum = T.alloc_fragment((dim_pad,), "float32")
                total = T.alloc_var("float32", 0)
                maximum = T.alloc_var("float32", -T.infinity("float32"))
                T.clear(accum)
                seq_kv = cache_seqlens[batch_index]
                for chunk in T.serial(T.ceildiv(seq_kv, block)):
                    for index in T.Parallel(block):
                        position = chunk * block + index
                        valid = position < seq_kv
                        dot = T.alloc_var("float32", 0)
                        if valid:
                            logical_page = position // page_size
                            page_offset = position - logical_page * page_size
                            physical_page = page_table[batch_index, logical_page]
                            kv_head = head // group_size
                            for channel in T.serial(dim):
                                dot += T.cast(q[batch_index, head, channel], "float32") * T.cast(
                                    k_pool[
                                        physical_page * page_size + page_offset, kv_head, channel
                                    ],
                                    "float32",
                                )
                        scores[index] = T.if_then_else(
                            valid, dot * T.float32(sm_scale), -T.infinity("float32")
                        )
                    T.reduce_max(scores, chunk_max, dim=0)
                    new_max = T.max(maximum, chunk_max[0])
                    old_factor = T.if_then_else(
                        maximum == -T.infinity("float32"), T.float32(0), T.exp(maximum - new_max)
                    )
                    for index in T.Parallel(block):
                        weights[index] = T.if_then_else(
                            scores[index] == -T.infinity("float32"),
                            T.float32(0),
                            T.exp(scores[index] - new_max),
                        )
                        scores[index] = weights[index]
                    T.reduce_sum(scores, chunk_sum, dim=0)
                    for channel in T.Parallel(dim_pad):
                        value = T.alloc_var("float32", 0)
                        for index in T.serial(block):
                            position = chunk * block + index
                            if (position < seq_kv) & (channel < dim):
                                logical_page = position // page_size
                                page_offset = position - logical_page * page_size
                                physical_page = page_table[batch_index, logical_page]
                                value += weights[index] * T.cast(
                                    v_pool[
                                        physical_page * page_size + page_offset,
                                        head // group_size,
                                        channel,
                                    ],
                                    "float32",
                                )
                        accum[channel] = accum[channel] * old_factor + value
                    total = total * old_factor + chunk_sum[0]
                    maximum = new_max
                for channel in T.Parallel(dim_pad):
                    if channel < dim:
                        output[batch_index, head, channel] = T.cast(accum[channel] / total, dtype)

        return main

    return build()


class MusaGQAPagedDecodeKernel(Kernel, GQAPagedFwdInterface):
    devices = frozenset({"musa"})
    supported_archs = [31, 32]
    general = False

    @classmethod
    def refusal(cls, call):
        if call.dtype not in (torch.float16, torch.bfloat16):
            return "requires float16 or bfloat16"
        if call.max_seqlen_q != 1 or call.is_fp8 or call.fuse_rope or call.return_lse:
            return "decode-only 16-bit path"
        if (
            call.has_sinks
            or call.softcap
            or call.window_size_left >= 0
            or call.window_size_right >= 0
        ):
            return "sinks, softcap and sliding windows require the general paged path"
        return super().refusal(call)

    def __init__(self, call):
        super().__init__(device_index=call.device.index)
        self.call = call
        self.use_mma = 32 <= call.dim <= 256 and call.dim % 16 == 0
        self.kernel = (
            None
            if self.use_mma
            else _gqa_paged_decode(
                call.heads,
                call.heads_kv,
                call.dim,
                call.page_size,
                "float16" if call.dtype == torch.float16 else "bfloat16",
                call.sm_scale if call.sm_scale is not None else 1.0 / math.sqrt(call.dim),
                call.is_causal,
            )
        )

    def forward(self, *arguments, **kwargs):
        q, k_pool, v_pool, cache_seqlens, page_table = arguments[:5]
        if self.use_mma:
            batch, heads, dim = q.shape
            heads_kv = self.call.heads_kv
            group = heads // heads_kv
            capacity = page_table.shape[1] * self.call.page_size
            lengths = cache_seqlens.contiguous()
            table = page_table.contiguous()
            dtype = "float16" if q.dtype == torch.float16 else "bfloat16"
            lengths_dtype = "int64" if lengths.dtype == torch.int64 else "int32"
            table_dtype = "int64" if table.dtype == torch.int64 else "int32"
            scale = self.call.sm_scale if self.call.sm_scale is not None else 1.0 / math.sqrt(dim)
            panels = split_plan(
                q,
                k_pool,
                v_pool,
                lengths,
                table,
                self.call.page_size,
                self.build_target.arch,
                self.build_target.sm_count,
                scale,
            )
            if panels:
                return decode_split(
                    q, k_pool, v_pool, lengths, table, self.call.page_size, panels, scale, dtype
                )
            packed_k = torch.empty(
                (batch, capacity, heads_kv, dim), dtype=k_pool.dtype, device=q.device
            )
            packed_v = torch.empty_like(packed_k)
            gather(
                batch,
                capacity,
                self.call.page_size,
                heads_kv,
                dim,
                dtype,
                lengths_dtype,
                table_dtype,
            )(k_pool, v_pool, lengths, table, packed_k, packed_v)
            query = q.reshape(batch, heads_kv, group, dim).permute(0, 2, 1, 3).contiguous()
            output = decode_mma(batch, heads_kv, group, dim, dtype, scale, lengths_dtype)(
                query, packed_k, packed_v, lengths
            )
            return output.permute(0, 2, 1, 3).reshape(batch, heads, dim)
        output = torch.empty_like(q)
        self.kernel(q, k_pool, v_pool, cache_seqlens, page_table, output)
        return output


MusaGQAPagedKernel = MusaGQAPagedDecodeKernel
