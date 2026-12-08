import functools

import tilelang
import tilelang.language as T
import torch

from tileops._kernels.constants import LOG2E


def _kv_prefix(seq, query_rows, group):
    """Use the exclusive causal MHA tail when it saves at least 1/8 of the scratch."""
    return (
        seq - query_rows
        if group == 1 and query_rows < seq <= 8 * query_rows and seq % query_rows == 0
        else seq
    )


def _full_tile_mha(seq, query_rows, group, prefix):
    return group == 1 and prefix == seq and seq % query_rows == 0


@functools.lru_cache(maxsize=32)
def paired(batch, seq, heads, heads_kv, dtype, heads_per_cta, fused_stats=False):
    group = heads // heads_kv
    query_rows = 128 // heads_per_cta
    prefix = _kv_prefix(seq, query_rows, group)
    reverse = group > 1 and seq // 32 >= 32
    direct_ds = group == 1 or reverse
    hardware_clear = group > 1 or prefix < seq
    overlap_dp = _full_tile_mha(seq, query_rows, group, prefix)
    key_rows = 64 if overlap_dp else 32
    packs_per_row = key_rows // 32
    kv_accum_shape = (
        (batch, heads_kv, prefix, 128) if overlap_dp else (batch, prefix, heads_kv, 128)
    )
    stats_shape = (batch, seq, heads, 128) if fused_stats else (batch, heads, seq)
    stats_dtype = dtype if fused_stats else "float32"
    scale = 128**-0.5
    score_layout = T.Fragment(
        (128, key_rows),
        forward_thread_fn=lambda row, col: row // 32 * 128 + row % 16 * 8 + col % 8,
        forward_index_fn=lambda row, col: row % 32 // 16 * (key_rows // 8) + col // 8,
    )
    stats_layout = T.Fragment(
        (128,),
        forward_thread_fn=lambda row, duplicate: row // 32 * 128 + row % 16 * 8 + duplicate,
        forward_index_fn=lambda row: row % 32 // 16,
        replicate=8,
    )
    prefetch_layout = T.Fragment(
        (key_rows, 128),
        forward_thread_fn=lambda row, col: row % 32 * 16 + col // 8,
        forward_index_fn=lambda row, col: row // 32 * 8 + col % 8,
    )

    @tilelang.jit(
        out_idx=[],
        pass_configs={
            "tl.disable_tma_lower": True,
            "tl.enable_async_copy": False,
            "tl.disable_thread_storage_sync": overlap_dp,
            "tl.disable_warp_specialized": overlap_dp,
            "tl.enable_musa_burst": overlap_dp,
        },
        compile_flags=["-O3"] if overlap_dp else ["-O3", "-ffp-contract=off"],
    )
    def build():
        @T.macro
        def accumulate_kv(coeff, operand, output, bid, pair, block):
            gradient = T.alloc_fragment((key_rows, 128), "float32")
            T.clear(gradient)
            T.gemm(
                coeff,
                operand,
                gradient,
                transpose_A=False,
                policy=T.GemmWarpPolicy.FullCol,
                wg_wait=-1,
            )
            T.wait_sqmma()
            for row, channel in T.Parallel(key_rows, 128):
                T.atomic_add(
                    output[bid, pair, block * key_rows + row, channel], gradient[row, channel]
                )

        @T.prim_func
        def main(
            q: T.Tensor((batch, seq, heads, 128), dtype),
            k: T.Tensor((batch, seq, heads_kv, 128), dtype),
            v: T.Tensor((batch, seq, heads_kv, 128), dtype),
            do: T.Tensor((batch, seq, heads, 128), dtype),
            lse: T.Tensor((batch, heads, seq), "float32"),
            stats_src: T.Tensor(stats_shape, stats_dtype),
            dq: T.Tensor((batch, seq, heads, 128), dtype),
            dk_accum: T.Tensor(kv_accum_shape, "float32"),
            dv_accum: T.Tensor(kv_accum_shape, "float32"),
            dk: T.Tensor((batch, seq, heads_kv, 128), dtype),
            dv: T.Tensor((batch, seq, heads_kv, 128), dtype),
        ):
            with T.Kernel(
                T.ceildiv(seq, query_rows), heads // heads_per_cta, batch, threads=512
            ) as (tile, pair, bid):
                T.use_swizzle(4)
                qs = T.alloc_shared((128, 128), dtype)
                dos = T.alloc_shared((128, 128), dtype)
                ks = T.alloc_shared((key_rows, 128), dtype)
                kt = T.alloc_shared((key_rows, 128), dtype)
                vs = T.alloc_shared((key_rows, 128), dtype)
                ds = T.alloc_shared((128, key_rows), dtype)
                dst = kt if overlap_dp else T.alloc_shared((128, 32), dtype)
                ps = vs if overlap_dp else T.alloc_shared((128, 32), dtype)
                qv = T.alloc_shared((128, 128), dtype)
                dov = T.alloc_shared((128, 128), dtype)
                ls = (
                    T.alloc_fragment((128,), "float32")
                    if overlap_dp
                    else T.alloc_shared((128,), "float32")
                )
                dt = (
                    T.alloc_fragment((128,), "float32")
                    if overlap_dp
                    else T.alloc_shared((128,), "float32")
                )
                score = T.alloc_fragment((128, key_rows), "float32")
                dp = T.alloc_fragment((128, key_rows), "float32")
                prob_frag = T.alloc_fragment((128, key_rows), dtype)
                ds_frag = T.alloc_fragment((128, key_rows), dtype)
                grad = T.alloc_fragment((128, 128), "float32")
                grad_k = T.alloc_fragment((32, 128), "float32")
                grad_v = T.alloc_fragment((32, 128), "float32")
                if overlap_dp:
                    next_k = T.alloc_fragment((key_rows, 128), dtype)
                    next_v = T.alloc_fragment((key_rows, 128), dtype)
                    T.annotate_layout(
                        {
                            score: score_layout,
                            dp: score_layout,
                            ds_frag: score_layout,
                            ls: stats_layout,
                            dt: stats_layout,
                            next_k: prefetch_layout,
                            next_v: prefetch_layout,
                        }
                    )
                    lane = T.get_thread_binding()
                    dp_packet = T.alloc_local((4,), "float32")
                    prob_packet = T.alloc_local((4,), "float32")
                    ds_packet = T.alloc_local((4,), dtype)
                if fused_stats:
                    row_dot = T.alloc_fragment((128, 128), "float32")
                    reduced_dot = T.alloc_fragment((128,), "float32")
                    staged_dot = T.alloc_shared((128,), "float32")
                for row, channel in T.Parallel(128, 128):
                    query = tile * query_rows + row % query_rows
                    head = pair * heads_per_cta + row // query_rows
                    qs[row, channel] = T.if_then_else(
                        query < seq, q[bid, query, head, channel], T.cast(0, dtype)
                    )
                    dos[row, channel] = T.if_then_else(
                        query < seq, do[bid, query, head, channel], T.cast(0, dtype)
                    )
                if overlap_dp:
                    T.sync_threads()
                if fused_stats:
                    for row, channel in T.Parallel(128, 128):
                        query = tile * query_rows + row
                        row_dot[row, channel] = T.cast(dos[row, channel], "float32") * T.cast(
                            stats_src[bid, query, pair, channel], "float32"
                        )
                    T.reduce_sum(row_dot, reduced_dot, dim=1)
                    T.copy(reduced_dot, staged_dot)
                    if overlap_dp:
                        T.sync_threads()
                for row in T.Parallel(128):
                    query = tile * query_rows + row % query_rows
                    head = pair * heads_per_cta + row // query_rows
                    if fused_stats:
                        logsum = lse[bid, head, query]
                        ls[row] = T.if_then_else(
                            logsum == -T.infinity("float32"), T.infinity("float32"), logsum * LOG2E
                        )
                        dt[row] = staged_dot[row] * scale
                    else:
                        ls[row] = T.if_then_else(
                            query < seq, lse[bid, head, query], T.infinity("float32")
                        )
                        dt[row] = T.if_then_else(
                            query < seq, stats_src[bid, head, query], T.float32(0)
                        )
                if overlap_dp and fused_stats:
                    T.sync_threads()
                T.clear(grad)
                T.copy(qs, qv)
                T.copy(dos, dov)
                if overlap_dp:
                    for row, channel in T.Parallel(key_rows, 128):
                        next_k[row, channel] = k[bid, row, pair, channel]
                        next_v[row, channel] = v[bid, row, pair, channel]
                key_tiles = T.ceildiv(T.min((tile + 1) * query_rows, seq), key_rows)
                for step in T.Pipelined(key_tiles, num_stages=0 if overlap_dp else 1):
                    block = key_tiles - 1 - step if reverse else step
                    for row, channel in T.Parallel(key_rows, 128):
                        if overlap_dp:
                            ks[row, channel] = next_k[row, channel]
                            kt[row, channel] = next_k[row, channel]
                            vs[row, channel] = next_v[row, channel]
                        else:
                            key = block * 32 + row
                            ks[row, channel] = T.if_then_else(
                                key < seq,
                                k[bid, key, pair * heads_per_cta // group, channel],
                                T.cast(0, dtype),
                            )
                            kt[row, channel] = T.if_then_else(
                                key < seq,
                                k[bid, key, pair * heads_per_cta // group, channel],
                                T.cast(0, dtype),
                            )
                            vs[row, channel] = T.if_then_else(
                                key < seq,
                                v[bid, key, pair * heads_per_cta // group, channel],
                                T.cast(0, dtype),
                            )
                    if overlap_dp:
                        T.sync_threads()
                    if not hardware_clear:
                        T.clear(score)
                        T.clear(dp)
                    T.gemm(
                        qs,
                        kt,
                        score,
                        transpose_B=True,
                        clear_accum=hardware_clear,
                        policy=T.GemmWarpPolicy.FullRow,
                    )
                    T.gemm(
                        dos,
                        vs,
                        dp,
                        transpose_B=True,
                        clear_accum=hardware_clear,
                        policy=T.GemmWarpPolicy.FullRow,
                        wg_wait=-1 if overlap_dp else 0,
                    )
                    if overlap_dp:
                        for row, col in T.Parallel(128, key_rows):
                            score[row, col] = score[row, col] * (scale * LOG2E) - ls[row]
                        if (block + 1) * key_rows > tile * query_rows:
                            for row, col in T.Parallel(128, key_rows):
                                score[row, col] = T.if_then_else(
                                    block * key_rows + col <= tile * query_rows + row,
                                    score[row, col],
                                    -T.infinity("float32"),
                                )
                        for row, col in T.Parallel(128, key_rows):
                            score[row, col] = T.exp2(score[row, col])
                        T.wait_sqmma()
                        for packet in T.unroll(2 * packs_per_row, explicit=True):
                            row = lane // 128 * 32 + packet // packs_per_row * 16 + lane % 128 // 8
                            col_base = lane % 8 + packet % packs_per_row * 32
                            cols = T.Ramp(0, 1, 4)
                            for item in T.unroll(4):
                                col = col_base + item * 8
                                dp_packet[item] = dp[row, col]
                                prob_packet[item] = score[row, col]
                            ds_packet[cols] = T.Cast(
                                dtype + "x4",
                                prob_packet[cols]
                                * (
                                    dp_packet[cols] * T.Broadcast(T.float32(scale), 4)
                                    - T.Broadcast(dt[row], 4)
                                ),
                            )
                            for item in T.unroll(4):
                                ds_frag[row, col_base + item * 8] = ds_packet[item]
                        for row, col in T.Parallel(128, key_rows):
                            prob_frag[row, col] = T.cast(score[row, col], dtype)
                    elif seq % 128 == 0 and (block + 1) * 32 <= tile * query_rows:
                        for row, col in T.Parallel(128, 32):
                            prob = T.exp2(score[row, col] * (scale * LOG2E) - ls[row])
                            ds_frag[row, col] = T.cast(
                                prob * (dp[row, col] * scale - dt[row]), dtype
                            )
                            prob_frag[row, col] = T.cast(prob, dtype)
                    else:
                        for row, col in T.Parallel(128, 32):
                            query = tile * query_rows + row % query_rows
                            key = block * 32 + col
                            prob = T.if_then_else(
                                (query < seq) & (key < seq) & (key <= query),
                                T.exp2(score[row, col] * (scale * LOG2E) - ls[row]),
                                T.float32(0),
                            )
                            ds_frag[row, col] = T.cast(
                                prob * (dp[row, col] * scale - dt[row]), dtype
                            )
                            prob_frag[row, col] = T.cast(prob, dtype)
                    if overlap_dp:
                        T.sync_threads()
                        for row, col in T.Parallel(128, key_rows):
                            ds[row, col] = ds_frag[row, col]
                            dst[col, row] = ds_frag[row, col]
                            ps[col, row] = prob_frag[row, col]
                    elif direct_ds:
                        for row, col in T.Parallel(128, 32):
                            ds[row, col] = ds_frag[row, col]
                            dst[row, col] = ds_frag[row, col]
                            ps[row, col] = prob_frag[row, col]
                    else:
                        T.copy(ds_frag, ds)
                        T.copy(prob_frag, ps)
                    if overlap_dp:
                        T.sync_threads()
                    T.gemm(
                        ds,
                        ks,
                        grad,
                        policy=T.GemmWarpPolicy.FullRow,
                        wg_wait=-1 if overlap_dp else 0,
                    )
                    if overlap_dp:
                        if step + 1 < key_tiles:
                            for row, channel in T.Parallel(key_rows, 128):
                                key = (step + 1) * key_rows + row
                                next_k[row, channel] = k[bid, key, pair, channel]
                                next_v[row, channel] = v[bid, key, pair, channel]
                        with T.ws(0, 1):
                            accumulate_kv(dst, qv, dk_accum, bid, pair, block)
                        with T.ws(2, 3):
                            accumulate_kv(ps, dov, dv_accum, bid, pair, block)
                        T.sync_threads()
                    else:
                        if not direct_ds:
                            T.copy(ds, dst)
                        if not hardware_clear:
                            T.clear(grad_k)
                            T.clear(grad_v)
                        T.gemm(dst, qv, grad_k, transpose_A=True, clear_accum=hardware_clear)
                        T.gemm(ps, dov, grad_v, transpose_A=True, clear_accum=hardware_clear)
                        if prefix < seq and block * 32 >= prefix:
                            for row, channel in T.Parallel(32, 128):
                                dk[bid, block * 32 + row, pair, channel] = T.cast(
                                    grad_k[row, channel], dtype
                                )
                                dv[bid, block * 32 + row, pair, channel] = T.cast(
                                    grad_v[row, channel], dtype
                                )
                        else:
                            for row, channel in T.Parallel(32, 128):
                                key = block * 32 + row
                                if key < prefix:
                                    key_head = pair * heads_per_cta // group
                                    T.atomic_add(
                                        dk_accum[bid, key, key_head, channel], grad_k[row, channel]
                                    )
                                    T.atomic_add(
                                        dv_accum[bid, key, key_head, channel], grad_v[row, channel]
                                    )
                for row, channel in T.Parallel(128, 128):
                    query = tile * query_rows + row % query_rows
                    if query < seq:
                        dq[bid, query, pair * heads_per_cta + row // query_rows, channel] = T.cast(
                            grad[row, channel], dtype
                        )

        return main

    return build()


@functools.lru_cache(maxsize=32)
def cast_kv(batch, seq, heads_kv, dtype, prefix=None, head_major=False):
    rows = seq if prefix is None else prefix
    count = rows * heads_kv * 128
    stride = seq * heads_kv * 128

    @tilelang.jit(out_idx=[])
    def build():
        @T.prim_func
        def main(
            dk_in: T.Tensor((batch, count), "float32"),
            dv_in: T.Tensor((batch, count), "float32"),
            dk_out: T.Tensor((batch, stride), dtype),
            dv_out: T.Tensor((batch, stride), dtype),
        ):
            with T.Kernel(T.ceildiv(count, 2048), batch, threads=256) as (block, bid):
                for lane in T.Parallel(2048):
                    index = block * 2048 + lane
                    if index < count:
                        if head_major:
                            key = index // 128 % rows
                            head = index // (128 * rows)
                            out_index = (key * heads_kv + head) * 128 + index % 128
                        else:
                            out_index = index
                        dk_out[bid, out_index] = T.cast(dk_in[bid, index], dtype)
                        dv_out[bid, out_index] = T.cast(dv_in[bid, index], dtype)

        return main

    return build()


def run(q, k, v, do, lse, stats_src, dq, dk, dv, heads_per_cta, *, fused_stats=False):
    batch, seq, heads, _ = q.shape
    heads_kv = k.shape[2]
    dtype = str(q.dtype).split(".")[-1]
    query_rows, group = 128 // heads_per_cta, heads // heads_kv
    prefix = _kv_prefix(seq, query_rows, group)
    head_major = _full_tile_mha(seq, query_rows, group, prefix)
    rows = (heads_kv, prefix) if head_major else (prefix, heads_kv)
    scratch = torch.zeros((2, batch, *rows, 128), dtype=torch.float32, device=k.device)
    dk_accum, dv_accum = scratch.unbind()
    paired(batch, seq, heads, heads_kv, dtype, heads_per_cta, fused_stats)(
        q, k, v, do, lse, stats_src, dq, dk_accum, dv_accum, dk, dv
    )
    cast_kv(batch, seq, heads_kv, dtype, prefix, head_major)(
        dk_accum.view(batch, -1),
        dv_accum.view(batch, -1),
        dk.view(batch, -1),
        dv.view(batch, -1),
    )
    return dq, dk, dv
