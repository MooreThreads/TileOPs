"""Native MUSA MLA decode with a split-KV tensor-core path on MP31."""

import functools

import tilelang
import tilelang.language as T
import torch

from tileops._kernels.attention.call_spec import MLADecodeFwdInterface
from tileops._kernels.kernel_base import Kernel
from tileops.backend._dispatch import device_facts_of
from tileops.musa.kernels.attention.mla_decode_split import (
    merge_head_kernel,
    merge_kernel,
    split_kernel,
)


@functools.lru_cache(maxsize=64)
def _mla_scores(batch, heads, heads_kv, length, dim, pe_dim, dtype):
    scale = (dim + pe_dim) ** -0.5
    group_size = heads // heads_kv

    @tilelang.jit(out_idx=[])
    def build():
        @T.prim_func
        def main(
            q: T.Tensor((batch, heads, dim), dtype),
            q_pe: T.Tensor((batch, heads, pe_dim), dtype),
            k: T.Tensor((batch, length, heads_kv, dim), dtype),
            k_pe: T.Tensor((batch, length, heads_kv, pe_dim), dtype),
            scores: T.Tensor((batch, heads, length), "float32"),
        ):
            with T.Kernel(batch * heads, T.ceildiv(length, 128), threads=128) as (row, tile):
                batch_index = row // heads
                head = row % heads
                for index in T.Parallel(128):
                    position = tile * 128 + index
                    if position < length:
                        dot = T.alloc_var("float32", 0)
                        for channel in T.serial(dim):
                            dot += T.cast(q[batch_index, head, channel], "float32") * T.cast(
                                k[batch_index, position, head // group_size, channel], "float32"
                            )
                        for channel in T.serial(pe_dim):
                            dot += T.cast(q_pe[batch_index, head, channel], "float32") * T.cast(
                                k_pe[batch_index, position, head // group_size, channel], "float32"
                            )
                        scores[batch_index, head, position] = dot * T.float32(scale)

        return main

    return build()


@functools.lru_cache(maxsize=64)
def _mla_reduce(batch, heads, heads_kv, length, dim, dtype):
    group_size = heads // heads_kv

    @tilelang.jit(out_idx=[])
    def build():
        @T.prim_func
        def main(
            scores: T.Tensor((batch, heads, length), "float32"),
            k: T.Tensor((batch, length, heads_kv, dim), dtype),
            output: T.Tensor((batch, heads, dim), dtype),
        ):
            with T.Kernel(batch * heads, T.ceildiv(dim, 32), threads=128) as (row, tile):
                batch_index = row // heads
                head = row % heads
                logits = T.alloc_fragment((128,), "float32")
                weights = T.alloc_shared((128,), "float32")
                products = T.alloc_fragment((128, 32), "float32")
                chunk_max = T.alloc_fragment((1,), "float32")
                chunk_sum = T.alloc_fragment((1,), "float32")
                partial = T.alloc_fragment((32,), "float32")
                accum = T.alloc_fragment((32,), "float32")
                maximum = T.alloc_var("float32", -T.infinity("float32"))
                total = T.alloc_var("float32", 0)
                T.clear(accum)
                for chunk in T.serial(T.ceildiv(length, 128)):
                    for lane in T.Parallel(128):
                        position = chunk * 128 + lane
                        logits[lane] = T.if_then_else(
                            position < length,
                            scores[batch_index, head, position],
                            -T.infinity("float32"),
                        )
                    T.reduce_max(logits, chunk_max, dim=0)
                    new_max = T.max(maximum, chunk_max[0])
                    factor = T.exp(maximum - new_max)
                    for lane in T.Parallel(128):
                        logits[lane] = T.exp(logits[lane] - new_max)
                    T.reduce_sum(logits, chunk_sum, dim=0)
                    T.copy(logits, weights)
                    for lane, channel in T.Parallel(128, 32):
                        position = chunk * 128 + lane
                        d = tile * 32 + channel
                        products[lane, channel] = T.if_then_else(
                            (position < length) & (d < dim),
                            weights[lane]
                            * T.cast(k[batch_index, position, head // group_size, d], "float32"),
                            T.float32(0),
                        )
                    T.reduce_sum(products, partial, dim=0)
                    for channel in T.Parallel(32):
                        accum[channel] = accum[channel] * factor + partial[channel]
                    total = total * factor + chunk_sum[0]
                    maximum = new_max
                for channel in T.Parallel(32):
                    if tile * 32 + channel < dim:
                        output[batch_index, head, tile * 32 + channel] = T.cast(
                            T.if_then_else(total > 0, accum[channel] / total, T.float32(0)), dtype
                        )

        return main

    return build()


class MusaMLADecodeKernel(Kernel, MLADecodeFwdInterface):
    devices = frozenset({"musa"})
    supported_archs = [31, 32]
    general = False

    @classmethod
    def refusal(cls, call):
        if call.dtype not in (torch.float16, torch.bfloat16):
            return "requires float16 or bfloat16"
        if call.heads_kv <= 0 or call.heads % call.heads_kv:
            return "query heads must be divisible by KV heads"
        return super().refusal(call)

    def __init__(self, call):
        super().__init__(device_index=call.device.index if call.device is not None else None)
        self.call = call
        self.init_config()
        dtype = self.dtype_to_str(call.dtype)
        self.num_splits = 0
        device = torch.device("musa", self.device_index)
        length = call.seqlen_kv
        if (
            (call.dim, call.pe_dim, call.heads_kv) == (512, 64, 1)
            and call.heads % 32 == 0
            and length > 0
            and length % 64 == 0
            and device_facts_of(device).arch == 31
        ):
            head_panels = call.heads // 32
            compact = call.heads % 64 == 0 and call.batch * tilelang.cdiv(head_panels, 4) <= 2
            full_heads = compact and head_panels % 4 == 0
            reuse_latent = head_panels % 2 == 0
            if compact:
                pages = 4 if full_heads or call.batch * head_panels >= 4 else 2
                if not full_heads:
                    tiles = call.batch * (call.heads // 64)
                    panels = length // 64
                    original_ctas = tiles * tilelang.cdiv(panels, pages)
                    single_panel_ctas = tiles * panels
                    if original_ctas < call.sm_count <= single_panel_ctas < 2 * call.sm_count:
                        pages = 1
            elif reuse_latent:
                tiles = call.batch * (call.heads // 64)
                target_splits = max(1, 3 * call.sm_count // tiles)
                pages = min(64, max(8, tilelang.cdiv(length // 64, target_splits)))
            else:
                pages = 16 if call.batch * head_panels < call.sm_count else 32
            self.num_splits = tilelang.cdiv(length, (32 if full_heads else 64) * pages)
            self.split_kernel = split_kernel(
                call.batch,
                call.heads,
                length,
                dtype,
                pages,
                reuse_latent,
                compact,
                full_heads,
            )
            merge = merge_kernel
            if call.batch * call.heads >= call.sm_count and self.num_splits <= 16:
                merge = merge_head_kernel
            self.merge_kernel = merge(call.batch, call.heads, self.num_splits, dtype)
            return
        self.scores_kernel = None
        if call.seqlen_kv:
            self.scores_kernel = _mla_scores(
                call.batch,
                call.heads,
                call.heads_kv,
                call.seqlen_kv,
                call.dim,
                call.pe_dim,
                dtype,
            )
        self.reduce_kernel = _mla_reduce(
            call.batch, call.heads, call.heads_kv, call.seqlen_kv, call.dim, dtype
        )

    @property
    def default_config(self):
        return {}

    def forward(self, q, q_pe, k, k_pe):
        call = self.call
        output = torch.empty_like(q)
        if self.num_splits:
            lse = torch.empty(
                (call.batch, self.num_splits, call.heads), dtype=torch.float32, device=q.device
            )
            partial = torch.empty((*lse.shape, 512), dtype=torch.float32, device=q.device)
            self.split_kernel(q, q_pe, k, k_pe, partial, lse)
            self.merge_kernel(partial, lse, output)
            return output
        scores = torch.empty(
            (call.batch, call.heads, call.seqlen_kv), dtype=torch.float32, device=q.device
        )
        if self.scores_kernel is not None:
            self.scores_kernel(q, q_pe, k, k_pe, scores)
        self.reduce_kernel(scores, k, output)
        return output
