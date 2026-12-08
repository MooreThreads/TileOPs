"""MUSA native sparse NSA attention."""

import functools
import math

import tilelang
import tilelang.language as T
import torch

from tileops._kernels.attention.call_spec import NSAFwdInterface
from tileops._kernels.constants import LOG2E, MAX_GRID_YZ_BLOCKS
from tileops._kernels.kernel_base import Kernel


@functools.lru_cache(maxsize=32)
def _fused(
    batch, tokens, heads, kv_heads, dim, blocks, block_size, dtype, causal, separate_keys, splits=1
):
    groups = heads // kv_heads
    group_tile = min(32, max(16, tilelang.math.next_power_of_2(groups)))
    dim_tile = max(64, tilelang.math.next_power_of_2(dim))
    block_tile = tilelang.math.next_power_of_2(block_size)
    if dim <= 128:
        block_tile = max(16, block_tile)
    rows = max(32, min(64, block_tile * tilelang.math.next_power_of_2(blocks)))
    panel_blocks = rows // block_tile
    single_panel = blocks <= panel_blocks
    scan_width = tilelang.math.next_power_of_2(blocks)
    trim_tail = dim > 128 and block_tile <= 8 and 4 * panel_blocks < blocks <= 1024
    output_shape = (splits, tokens, heads, dim_tile + 8) if splits > 1 else (tokens, heads, dim)
    output_dtype = "float32" if splits > 1 else dtype

    @tilelang.jit(
        out_idx=[],
        pass_configs={
            tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
            tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: True,
            tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
        },
    )
    def build():
        key_tokens = T.dynamic("key_tokens") if separate_keys else tokens

        @T.prim_func
        def main(
            q: T.Tensor((tokens, heads, dim), dtype),
            k: T.Tensor((key_tokens, kv_heads, dim), dtype),
            v: T.Tensor((key_tokens, kv_heads, dim), dtype),
            indices: T.Tensor((tokens, kv_heads, blocks), "int32"),
            counts: T.Tensor((tokens, kv_heads), "int32"),
            offsets: T.Tensor((batch + 1,), "int32"),
            mapping: T.Tensor((tokens, 2), "int32"),
            offsets_k: T.Tensor((batch + 1,), "int32"),
            scale_root: T.float32,
            output: T.Tensor(output_shape, output_dtype),
        ):
            with T.Kernel(
                tokens, kv_heads, T.ceildiv(groups, group_tile) * splits, threads=128
            ) as (
                token,
                kv_head,
                tile,
            ):
                head_tile = tile // splits
                split = tile % splits
                query = T.alloc_shared((group_tile, dim_tile), dtype)
                key = T.alloc_shared((rows, dim_tile), dtype)
                value = T.alloc_shared((rows, dim_tile), dtype)
                weight = T.alloc_shared((group_tile, rows), dtype)
                starts = T.alloc_shared((panel_blocks,), "int32")
                acc = T.alloc_fragment((group_tile, dim_tile), "float32")
                scores = T.alloc_fragment((group_tile, rows), "float32")
                peak = T.alloc_fragment((group_tile,), "float32")
                next_peak = T.alloc_fragment((group_tile,), "float32")
                retain = T.alloc_fragment((group_tile,), "float32")
                total = T.alloc_fragment((group_tile,), "float32")
                panel_total = T.alloc_fragment((group_tile,), "float32")
                denominator = T.alloc_shared((group_tile,), "float32")

                request = mapping[token, 0]
                start = offsets_k[request]
                limit = T.alloc_var("int32", offsets_k[request + 1] - start)
                if causal:
                    if separate_keys:
                        limit -= offsets[request + 1] - offsets[request]
                        limit += mapping[token, 1] + 1
                    else:
                        limit = mapping[token, 1] + 1
                count = T.min(counts[token, kv_head], blocks)
                for head, channel in T.Parallel(group_tile, dim_tile):
                    group_head = head_tile * group_tile + head
                    query[head, channel] = T.if_then_else(
                        (group_head < groups) & (channel < dim),
                        q[token, kv_head * groups + group_head, channel],
                        0,
                    )

                if not single_panel:
                    T.clear(acc)
                    T.clear(total)
                    T.fill(peak, T.min_value("float32"))
                panel_count = T.alloc_var("int32", T.ceildiv(count, panel_blocks))
                if trim_tail:
                    active = T.alloc_fragment((scan_width,), "int32")
                    last = T.alloc_fragment((1,), "int32")
                    tail = T.alloc_shared((1,), "int32")
                    for slot in T.Parallel(scan_width):
                        block = indices[token, kv_head, T.min(slot, blocks - 1)]
                        live = (
                            (slot < count) & (block >= 0) & (block < T.ceildiv(limit, block_size))
                        )
                        active[slot] = T.if_then_else(live, slot + 1, 0)
                    T.reduce_max(active, last, dim=0)
                    T.copy(last, tail)
                    panel_count = T.ceildiv(tail[0], panel_blocks)
                begin = T.alloc_var("int32", 0)
                end = T.alloc_var("int32", 1 if single_panel else panel_count)
                if splits > 1:
                    split_width = T.ceildiv(panel_count, splits)
                    begin = split * split_width
                    end = T.min(begin + split_width, panel_count)
                for panel in T.serial(begin, end):
                    for idx in T.Parallel(panel_blocks):
                        slot = panel * panel_blocks + idx
                        block = indices[token, kv_head, T.min(slot, blocks - 1)]
                        starts[idx] = T.if_then_else(
                            (slot < count) & (block >= 0) & (block < T.ceildiv(limit, block_size)),
                            block * block_size,
                            -block_size,
                        )
                    for row, channel in T.Parallel(rows, dim_tile):
                        base = starts[row // block_tile]
                        position = base + row % block_tile
                        valid = (base >= 0) & (position < limit) & (row % block_tile < block_size)
                        key[row, channel] = T.if_then_else(
                            valid & (channel < dim), k[start + position, kv_head, channel], 0
                        )
                        value[row, channel] = T.if_then_else(
                            valid & (channel < dim), v[start + position, kv_head, channel], 0
                        )

                    T.gemm(query, key, scores, transpose_B=True, clear_accum=True)
                    for head, row in T.Parallel(group_tile, rows):
                        base = starts[row // block_tile]
                        position = base + row % block_tile
                        valid = (base >= 0) & (position < limit) & (row % block_tile < block_size)
                        scores[head, row] = T.if_then_else(
                            valid, scores[head, row], T.min_value("float32")
                        )
                    T.reduce_max(scores, next_peak, dim=1)
                    if not single_panel:
                        for head in T.Parallel(group_tile):
                            next_peak[head] = T.max(next_peak[head], peak[head])
                            gap = peak[head] * 0.5 - next_peak[head] * 0.5
                            retain[head] = T.exp2(gap * scale_root * scale_root)
                            peak[head] = next_peak[head]
                    for head, row in T.Parallel(group_tile, rows):
                        base = starts[row // block_tile]
                        position = base + row % block_tile
                        valid = (base >= 0) & (position < limit) & (row % block_tile < block_size)
                        gap = scores[head, row] * 0.5 - next_peak[head] * 0.5
                        scores[head, row] = T.if_then_else(
                            valid, T.exp2(gap * scale_root * scale_root), 0
                        )
                        weight[head, row] = T.cast(scores[head, row], dtype)
                    T.reduce_sum(scores, panel_total, dim=1)
                    if single_panel:
                        T.copy(panel_total, denominator)
                        T.gemm(weight, value, acc, clear_accum=True)
                    else:
                        for head in T.Parallel(group_tile):
                            total[head] = total[head] * retain[head] + panel_total[head]
                        for head, channel in T.Parallel(group_tile, dim_tile):
                            acc[head, channel] *= retain[head]
                        T.gemm(weight, value, acc)

                if splits > 1:
                    for head, channel in T.Parallel(group_tile, dim_tile):
                        group_head = head_tile * group_tile + head
                        if (group_head < groups) & (channel < dim):
                            output[split, token, kv_head * groups + group_head, channel] = acc[
                                head, channel
                            ]
                    for head in T.Parallel(group_tile):
                        group_head = head_tile * group_tile + head
                        if group_head < groups:
                            output[split, token, kv_head * groups + group_head, dim_tile] = peak[
                                head
                            ]
                            output[split, token, kv_head * groups + group_head, dim_tile + 1] = (
                                total[head]
                            )
                else:
                    for head, channel in T.Parallel(group_tile, dim_tile):
                        group_head = head_tile * group_tile + head
                        if (group_head < groups) & (channel < dim):
                            normalizer = denominator[head] if single_panel else total[head]
                            output[token, kv_head * groups + group_head, channel] = T.cast(
                                acc[head, channel] / T.if_then_else(normalizer > 0, normalizer, 1),
                                dtype,
                            )

        return main

    return build()


@functools.lru_cache(maxsize=32)
def _merge(tokens, heads, dim, dtype, splits):
    dim_tile = max(64, tilelang.math.next_power_of_2(dim))

    @tilelang.jit(out_idx=[])
    def build():
        @T.prim_func
        def main(
            state: T.Tensor((splits, tokens, heads, dim_tile + 8), "float32"),
            scale_root: T.float32,
            output: T.Tensor((tokens, heads, dim), dtype),
        ):
            with T.Kernel(tokens, heads, threads=128) as (token, head):
                weights = T.alloc_shared((splits,), "float32")
                inverse = T.alloc_shared((1,), "float32")
                if T.get_thread_binding() == 0:
                    peak = T.alloc_var("float32", T.min_value("float32"))
                    for split in T.unroll(splits):
                        peak = T.max(peak, state[split, token, head, dim_tile])
                    mass = T.alloc_var("float32", 0)
                    for split in T.unroll(splits):
                        gap = state[split, token, head, dim_tile] * 0.5 - peak * 0.5
                        weight = T.exp2(gap * scale_root * scale_root)
                        mass += state[split, token, head, dim_tile + 1] * weight
                        weights[split] = weight
                    inverse[0] = 1 / T.if_then_else(mass > 0, mass, 1)
                for channel in T.Parallel(dim):
                    total = T.alloc_var("float32", 0)
                    for split in T.unroll(splits):
                        total += state[split, token, head, channel] * weights[split]
                    output[token, head, channel] = T.cast(total * inverse[0], dtype)

        return main

    return build()


@functools.lru_cache(maxsize=32)
def _kernels(batch, tokens, heads, kv_heads, dim, blocks, block_size, dtype, causal, separate_keys):
    slots = blocks * block_size

    @tilelang.jit(out_idx=[])
    def scores_build():
        key_tokens = T.dynamic("key_tokens") if separate_keys else tokens

        @T.prim_func
        def main(
            q: T.Tensor((tokens, heads, dim), dtype),
            k: T.Tensor((key_tokens, kv_heads, dim), dtype),
            indices: T.Tensor((tokens, kv_heads, blocks), "int32"),
            counts: T.Tensor((tokens, kv_heads), "int32"),
            offsets: T.Tensor((batch + 1,), "int32"),
            mapping: T.Tensor((tokens, 2), "int32"),
            offsets_k: T.Tensor((batch + 1,), "int32"),
            scores: T.Tensor((tokens, heads, slots), "float32"),
        ):
            with T.Kernel(tokens * heads, T.ceildiv(slots, 128), threads=128) as (row, tile):
                token = row // heads
                head = row % heads
                kv_head = head // (heads // kv_heads)
                request = mapping[token, 0]
                start = offsets_k[request]
                limit = T.alloc_var("int32", offsets_k[request + 1] - start)
                if causal:
                    if separate_keys:
                        limit -= offsets[request + 1] - offsets[request]
                        limit += mapping[token, 1] + 1
                    else:
                        limit = mapping[token, 1] + 1
                for lane in T.Parallel(128):
                    slot = tile * 128 + lane
                    if slot < slots:
                        block = slot // block_size
                        block_id = indices[token, kv_head, block]
                        base = T.if_then_else(
                            (block_id >= 0) & (block_id < T.ceildiv(limit, block_size)),
                            block_id * block_size,
                            -block_size,
                        )
                        key = base + slot % block_size
                        valid = (block < counts[token, kv_head]) & (key >= 0) & (key < limit)
                        dot = T.alloc_var("float32", 0)
                        if valid:
                            for channel in T.serial(dim):
                                dot += T.cast(q[token, head, channel], "float32") * T.cast(
                                    k[start + key, kv_head, channel], "float32"
                                )
                        scores[token, head, slot] = T.if_then_else(
                            valid, dot, -T.infinity("float32")
                        )

        return main

    @tilelang.jit(out_idx=[])
    def reduce_build():
        key_tokens = T.dynamic("key_tokens") if separate_keys else tokens

        @T.prim_func
        def main(
            scores: T.Tensor((tokens, heads, slots), "float32"),
            v: T.Tensor((key_tokens, kv_heads, dim), dtype),
            indices: T.Tensor((tokens, kv_heads, blocks), "int32"),
            offsets_k: T.Tensor((batch + 1,), "int32"),
            mapping: T.Tensor((tokens, 2), "int32"),
            scale_root: T.float32,
            output: T.Tensor((tokens, heads, dim), dtype),
        ):
            with T.Kernel(tokens * heads, T.ceildiv(dim, 128), threads=128) as (row, tile):
                token = row // heads
                head = row % heads
                kv_head = head // (heads // kv_heads)
                request = mapping[token, 0]
                for lane in T.Parallel(128):
                    channel = tile * 128 + lane
                    if channel < dim:
                        maximum = T.alloc_var("float32", -T.infinity("float32"))
                        total = T.alloc_var("float32", 0)
                        value = T.alloc_var("float32", 0)
                        for slot in T.serial(slots):
                            score = scores[token, head, slot]
                            if score != -T.infinity("float32"):
                                new_max = T.max(maximum, score)
                                old_gap = maximum * 0.5 - new_max * 0.5
                                gap = score * 0.5 - new_max * 0.5
                                old_factor = T.exp2(old_gap * scale_root * scale_root)
                                weight = T.exp2(gap * scale_root * scale_root)
                                key = (
                                    indices[token, kv_head, slot // block_size] * block_size
                                    + slot % block_size
                                )
                                value = value * old_factor + weight * T.cast(
                                    v[offsets_k[request] + key, kv_head, channel], "float32"
                                )
                                total = total * old_factor + weight
                                maximum = new_max
                        if total > 0:
                            output[token, head, channel] = T.cast(value / total, dtype)
                        else:
                            output[token, head, channel] = T.cast(0, dtype)

        return main

    return scores_build(), reduce_build()


def _split_count(call, device_index):
    if (
        not call.separate_keys
        or not 128 < call.dim <= 256
        or call.dim % 16
        or call.block_size > 8
        or call.heads > MAX_GRID_YZ_BLOCKS
    ):
        return 1
    pages = 64 // tilelang.math.next_power_of_2(call.block_size)
    panels = (call.selected_blocks + pages - 1) // pages
    groups = call.heads // call.heads_kv
    ctas = call.c_seq_len * call.heads_kv * ((groups + 31) // 32)
    processors = torch.musa.get_device_properties(device_index).multi_processor_count
    if ctas > 3 * processors:
        return 1
    splits = 8 if ctas <= processors // 2 else 4
    return splits if panels >= 4 * splits else 1


class MusaNSASparseKernel(Kernel, NSAFwdInterface):
    devices = frozenset({"musa"})
    supported_archs = [31, 32]
    general = False

    @classmethod
    def refusal(cls, call):
        if call.dtype not in (torch.float16, torch.bfloat16):
            return "requires float16 or bfloat16"
        if (
            min(call.batch, call.heads_kv, call.block_size, call.selected_blocks) <= 0
            or call.heads % call.heads_kv
        ):
            return "requires positive dimensions and divisible heads"
        if call.heads_kv > MAX_GRID_YZ_BLOCKS:
            return f"KV heads pass the {MAX_GRID_YZ_BLOCKS} blocks of a grid's y axis"
        root = math.sqrt(2 * call.scale * LOG2E) if call.scale > 0 else 0
        limits = torch.finfo(torch.float32)
        if not limits.tiny <= root <= limits.max:
            return f"scale {call.scale} has no normal float32 root of 2 * scale * log2(e)"
        return super().refusal(call)

    def __init__(self, call):
        super().__init__(device_index=call.device.index if call.device is not None else None)
        self.call = call
        self.scale_root = math.sqrt(2 * call.scale * LOG2E)
        self.init_config()
        args = (
            call.batch,
            call.c_seq_len,
            call.heads,
            call.heads_kv,
            call.dim,
            call.selected_blocks,
            call.block_size,
            self.dtype_to_str(call.dtype),
            call.is_causal,
            call.separate_keys,
        )
        self.merge = None
        if call.arch == 31 and call.dim <= 256 and call.block_size <= 64:
            self.splits = _split_count(call, self.device_index)
            self.fused = _fused(*args, splits=self.splits)
            if self.splits > 1:
                self.state_columns = tilelang.math.next_power_of_2(call.dim) + 8
                self.merge = _merge(call.c_seq_len, call.heads, call.dim, args[-3], self.splits)
        else:
            self.fused = None
            self.scores, self.reduce = _kernels(*args)

    @property
    def default_config(self):
        return {}

    def forward(self, q, k, v, block_indices, block_counts, offsets, token_indices, offsets_k=None):
        offsets_k = offsets if offsets_k is None else offsets_k
        output = torch.empty_like(q)
        if self.fused is not None:
            if self.merge is None:
                destination = output
            else:
                destination = torch.empty(
                    (self.splits, self.call.c_seq_len, self.call.heads, self.state_columns),
                    dtype=torch.float32,
                    device=q.device,
                )
            self.fused(
                q,
                k,
                v,
                block_indices,
                block_counts,
                offsets,
                token_indices,
                offsets_k,
                self.scale_root,
                destination,
            )
            if self.merge is not None:
                self.merge(destination, self.scale_root, output)
            return output

        call = self.call
        scores = torch.empty(
            (call.c_seq_len, call.heads, call.selected_blocks * call.block_size),
            dtype=torch.float32,
            device=q.device,
        )
        self.scores(q, k, block_indices, block_counts, offsets, token_indices, offsets_k, scores)
        self.reduce(scores, v, block_indices, offsets_k, token_indices, self.scale_root, output)
        return output
