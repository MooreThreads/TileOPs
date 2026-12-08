"""Dense MLA decode with a resident query and split-local online softmax."""

import functools

import tilelang
import tilelang.language as T

from tileops._kernels.constants import LOG2E


@functools.lru_cache(maxsize=32)
def split_kernel(
    batch,
    heads,
    length,
    dtype,
    pages_per_split,
    reuse_latent=False,
    compact=False,
    full_heads=False,
):
    block_m = 128 if full_heads else 64 if reuse_latent else 32
    block_n = 32 if full_heads else 64
    threads = block_m * (8 if reuse_latent and not compact else 4)
    squad_rows = block_m // (threads // 128)
    splits = tilelang.cdiv(length, block_n * pages_per_split)
    single_panel = reuse_latent and pages_per_split == 1
    scale = 576**-0.5 * LOG2E
    lane_layout = T.Fragment(
        (block_m, 8),
        forward_thread_fn=lambda row, lane: row // squad_rows * 128 + row % 16 * 8 + lane,
        forward_index_fn=lambda row, lane: row % squad_rows // 16,
    )
    prob_layout = T.Fragment(
        (block_m, block_n),
        forward_thread_fn=lambda row, col: row // squad_rows * 128 + row % 16 * 8 + col % 8,
        forward_index_fn=lambda row, col: row % squad_rows // 16 * (block_n // 8) + col // 8,
    )

    @tilelang.jit(
        out_idx=[],
        target="musa",
        pass_configs={
            "tl.disable_warp_specialized": True,
            "tl.disable_shared_memory_reuse": True,
            "tl.disable_thread_storage_sync": True,
            "tl.disable_safe_memory_legalize": True,
            "tl.enable_fast_math": True,
            "tl.enable_musa_burst": True,
            "tl.enable_reduce_burst": True,
        },
    )
    def build():
        @T.prim_func
        def main(
            q: T.Tensor((batch, heads, 512), dtype),
            q_pe: T.Tensor((batch, heads, 64), dtype),
            k: T.Tensor((batch, length, 1, 512), dtype),
            k_pe: T.Tensor((batch, length, 1, 64), dtype),
            partial: T.Tensor((batch, splits, heads, 512), "float32"),
            lse: T.Tensor((batch, splits, heads), "float32"),
        ):
            with T.Kernel(heads // block_m, splits, batch, threads=threads) as (
                head_tile,
                split,
                request,
            ):
                q_latent = T.alloc_shared((block_m, 512), dtype)
                q_rope = T.alloc_shared((block_m, 64), dtype)
                latent = T.alloc_shared((block_n, 512), dtype)
                rope = T.alloc_shared((block_n, 64), dtype)
                values = T.alloc_shared((block_n, 512), dtype)
                prob = T.alloc_shared((block_m, block_n), dtype)
                q_ready = T.alloc_barrier(1)
                panel_ready = T.alloc_barrier([1] * 4)
                v_ready = T.alloc_barrier([1] * 4)
                score = T.alloc_fragment((block_m, block_n), "float32")
                out = T.alloc_fragment((block_m, 512), "float32")
                peak = T.alloc_fragment((block_m,), "float32")
                panel_max = T.alloc_fragment((block_m,), "float32")
                keep = T.alloc_fragment((block_m,), "float32")
                denom = T.alloc_fragment((block_m,), "float32")
                panel_sum = T.alloc_fragment((block_m,), "float32")
                lane_sum = T.alloc_fragment((block_m, 8), "float32")
                packed_prob = T.alloc_fragment((block_m, block_n), dtype)
                inverse = T.alloc_fragment((block_m,), "float32")
                if reuse_latent:
                    T.annotate_layout({lane_sum: lane_layout, packed_prob: prob_layout})
                    if not single_panel:
                        T.clear(lane_sum)

                head = head_tile * block_m
                first_panel = split * pages_per_split
                panels = T.min(pages_per_split, tilelang.cdiv(length, block_n) - first_panel)
                if not single_panel:
                    T.clear(out)
                    T.clear(denom)
                    T.fill(peak, -T.infinity("float32"))
                if T.get_thread_binding() == 0:
                    T.tma_copy(q[request, head : head + block_m, :], q_latent, barrier=q_ready)
                    T.tma_copy(q_pe[request, head : head + block_m, :], q_rope, barrier=q_ready)
                    T.barrier_arrive(q_ready)
                T.barrier_wait(q_ready, 0)
                for panel in T.serial(panels):
                    pos = (first_panel + panel) * block_n
                    bank = panel % 4
                    phase = (panel // 4) % 2
                    if reuse_latent:
                        T.annotate_layout(
                            {
                                latent: tilelang.layout.make_sqmma_swizzled_layout(
                                    latent,
                                    continuity=512,
                                    k_major=True,
                                )
                            },
                            allow_reannotation=True,
                        )
                    if T.get_thread_binding() == 0:
                        T.tma_copy(
                            k[request, pos : pos + block_n, 0, :], latent, barrier=panel_ready[bank]
                        )
                        T.tma_copy(
                            k_pe[request, pos : pos + block_n, 0, :],
                            rope,
                            barrier=panel_ready[bank],
                        )
                        if not reuse_latent:
                            T.tma_copy(
                                k[request, pos : pos + block_n, 0, :],
                                values,
                                barrier=panel_ready[bank],
                            )
                        T.barrier_arrive(panel_ready[bank])
                    T.barrier_wait(panel_ready[bank], phase)
                    T.gemm(
                        q_latent,
                        latent,
                        score,
                        transpose_B=True,
                        clear_accum=True,
                        policy=T.GemmWarpPolicy.FullRow,
                        wg_wait=-1,
                    )
                    T.gemm(q_rope, rope, score, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
                    if reuse_latent:
                        T.sync_threads()
                        T.annotate_layout(
                            {
                                latent: tilelang.layout.make_sqmma_swizzled_layout(
                                    latent,
                                    continuity=128,
                                    k_major=False,
                                )
                            },
                            allow_reannotation=True,
                        )
                        if T.get_thread_binding() == 0:
                            T.tma_copy(
                                k[request, pos : pos + block_n, 0, :], latent, barrier=v_ready[bank]
                            )
                            T.barrier_arrive(v_ready[bank])
                    T.reduce_max(score, panel_max, dim=1)
                    for row in T.Parallel(block_m):
                        if single_panel:
                            peak[row] = panel_max[row] * scale
                        else:
                            panel_max[row] = T.max(peak[row], panel_max[row] * scale)
                            keep[row] = T.exp2(peak[row] - panel_max[row])
                            peak[row] = panel_max[row]
                    if reuse_latent:
                        for row, lane in T.Parallel(block_m, 8):
                            for chunk in T.unroll(block_n // 32):
                                for pack in T.vectorized(4):
                                    col = chunk * 32 + pack * 8 + lane
                                    score[row, col] = T.exp2(
                                        T.ieee_fmaf(
                                            score[row, col],
                                            T.float32(scale),
                                            -peak[row],
                                            rounding_mode="rz",
                                        )
                                    )
                                    packed_prob[row, col] = T.cast(score[row, col], dtype)
                        if single_panel:
                            T.reduce_sum(score, denom, dim=1)
                        else:
                            for row, lane in T.Parallel(block_m, 8):
                                subtotal = T.alloc_var("float32", 0)
                                for group in T.unroll(block_n // 8):
                                    subtotal += score[row, group * 8 + lane]
                                lane_sum[row, lane] = lane_sum[row, lane] * keep[row] + subtotal
                                if keep[row] != T.float32(1):
                                    for chunk in T.unroll(512 // 32):
                                        for pack in T.vectorized(4):
                                            out[row, chunk * 32 + pack * 8 + lane] *= keep[row]
                        T.copy(packed_prob, prob)
                    else:
                        for row, col in T.Parallel(block_m, block_n):
                            score[row, col] = T.exp2(score[row, col] * scale - peak[row])
                        T.reduce_sum(score, panel_sum, dim=1)
                        for row in T.Parallel(block_m):
                            denom[row] = denom[row] * keep[row] + panel_sum[row]
                        for row, channel in T.Parallel(block_m, 512):
                            out[row, channel] *= keep[row]
                        T.copy(score, prob)
                    T.sync_threads()
                    if reuse_latent:
                        T.barrier_wait(v_ready[bank], phase)
                        T.gemm(
                            prob,
                            latent,
                            out,
                            policy=T.GemmWarpPolicy.FullRow,
                            clear_accum=single_panel,
                        )
                    else:
                        T.gemm(prob, values, out, policy=T.GemmWarpPolicy.FullRow)
                    T.sync_threads()
                if reuse_latent:
                    if not single_panel:
                        T.reduce_sum(lane_sum, denom, dim=1)
                    for row in T.Parallel(block_m):
                        inverse[row] = T.float32(1) / denom[row]
                    for row, lane in T.Parallel(block_m, 8):
                        for chunk in T.unroll(512 // 32):
                            for pack in T.vectorized(4):
                                channel = chunk * 32 + pack * 8 + lane
                                out[row, channel] *= inverse[row]
                    T.copy(out, partial[request, split, head : head + block_m, :])
                else:
                    for row, channel in T.Parallel(block_m, 512):
                        partial[request, split, head + row, channel] = (
                            out[row, channel] / denom[row]
                        )
                for row in T.Parallel(block_m):
                    lse[request, split, head + row] = peak[row] + T.log2(denom[row])

        return main

    return build()


@functools.lru_cache(maxsize=32)
def merge_head_kernel(batch, heads, splits, dtype):
    threads = 128
    channels_per_thread = 4
    split_pad = 1 << (splits - 1).bit_length()

    @tilelang.jit(out_idx=[], target="musa", pass_configs={"tl.enable_fast_math": True})
    def build():
        @T.prim_func
        def main(
            partial: T.Tensor((batch, splits, heads, 512), "float32"),
            lse: T.Tensor((batch, splits, heads), "float32"),
            output: T.Tensor((batch, heads, 512), dtype),
        ):
            with T.Kernel(heads, batch, threads=threads) as (head, request):
                weights = T.alloc_fragment((split_pad,), "float32")
                peak = T.alloc_fragment((1,), "float32")
                mass = T.alloc_fragment((1,), "float32")
                normalized = T.alloc_shared((split_pad,), "float32")
                accum = T.alloc_local((channels_per_thread,), "float32")
                channel = T.get_thread_binding() * channels_per_thread

                for split in T.Parallel(split_pad):
                    weights[split] = T.if_then_else(
                        split < splits, lse[request, split, head], -T.infinity("float32")
                    )
                T.reduce_max(weights, peak, dim=0)
                for split in T.Parallel(split_pad):
                    weights[split] = T.exp2(weights[split] - peak[0])
                T.reduce_sum(weights, mass, dim=0)
                for split in T.Parallel(split_pad):
                    normalized[split] = weights[split] / mass[0]

                T.clear(accum)
                for split in T.unroll(splits):
                    for lane in T.vectorized(channels_per_thread):
                        accum[lane] += (
                            partial[request, split, head, channel + lane] * normalized[split]
                        )
                for lane in T.vectorized(channels_per_thread):
                    output[request, head, channel + lane] = accum[lane]

        return main

    return build()


@functools.lru_cache(maxsize=32)
def merge_kernel(batch, heads, splits, dtype):
    split_pad = 1 << (splits - 1).bit_length()
    channels = 128

    @tilelang.jit(out_idx=[], target="musa", pass_configs={"tl.enable_fast_math": True})
    def build():
        @T.prim_func
        def main(
            partial: T.Tensor((batch, splits, heads, 512), "float32"),
            lse: T.Tensor((batch, splits, heads), "float32"),
            output: T.Tensor((batch, heads, 512), dtype),
        ):
            with T.Kernel(heads, batch, 512 // channels, threads=128) as (
                head,
                request,
                channel_tile,
            ):
                weights = T.alloc_fragment((split_pad,), "float32")
                peak = T.alloc_fragment((1,), "float32")
                denom = T.alloc_fragment((1,), "float32")
                contributions = T.alloc_fragment((split_pad, channels), "float32")
                result = T.alloc_fragment((channels,), "float32")

                for split in T.Parallel(split_pad):
                    weights[split] = T.if_then_else(
                        split < splits,
                        lse[request, split, head],
                        -T.infinity("float32"),
                    )
                T.reduce_max(weights, peak, dim=0)
                for split in T.Parallel(split_pad):
                    weights[split] = T.exp2(weights[split] - peak[0])
                T.reduce_sum(weights, denom, dim=0)
                for split, channel in T.Parallel(split_pad, channels):
                    contributions[split, channel] = T.if_then_else(
                        split < splits,
                        partial[request, split, head, channel_tile * channels + channel]
                        * weights[split],
                        T.float32(0),
                    )
                T.reduce_sum(contributions, result, dim=0)
                for channel in T.Parallel(channels):
                    output[request, head, channel_tile * channels + channel] = (
                        result[channel] / denom[0]
                    )

        return main

    return build()
