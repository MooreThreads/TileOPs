"""MP31 packed GQA with vectorized staging of the SQMMA probability tile."""

import functools

import tilelang
import tilelang.language as T

from tileops._kernels.attention.varlen_rope import make_varlen_query_rope
from tileops._kernels.constants import LOG2E
from tileops._kernels.grouped_tiling import GroupTiling


@functools.lru_cache(maxsize=32)
def pad_prefill_inputs(dim, padded_dim, dtype):
    rows = 16

    @tilelang.jit(out_idx=[3, 4, 5], target="musa")
    def build():
        q_rows = T.dynamic("q_rows")
        kv_rows = T.dynamic("kv_rows")

        @T.prim_func
        def main(
            q: T.Tensor((q_rows, dim), dtype),
            k: T.Tensor((kv_rows, dim), dtype),
            v: T.Tensor((kv_rows, dim), dtype),
            qp: T.Tensor((q_rows, padded_dim), dtype),
            kp: T.Tensor((kv_rows, padded_dim), dtype),
            vp: T.Tensor((kv_rows, padded_dim), dtype),
        ):
            with T.Kernel(T.ceildiv(T.max(q_rows, kv_rows), rows), threads=128) as tile:
                for row, channel in T.Parallel(rows, padded_dim):
                    index = tile * rows + row
                    if index < q_rows:
                        qp[index, channel] = T.if_then_else(channel < dim, q[index, channel], 0)
                    if index < kv_rows:
                        kp[index, channel] = T.if_then_else(channel < dim, k[index, channel], 0)
                        vp[index, channel] = T.if_then_else(channel < dim, v[index, channel], 0)

        return main

    return build()


@functools.lru_cache(maxsize=32)
def permuted_prefill(
    batch,
    heads,
    heads_kv,
    dim,
    dtype,
    scale,
    left,
    is_causal=True,
    output_dim=None,
    *,
    wide=False,
    wide_panel=False,
    rectangular=False,
    kv_head_order=False,
    direct_key=False,
    rotary_dim=0,
    rope_layout="neox",
    max_position=1,
):
    output_dim = dim if output_dim is None else output_dim
    block_m, block_n = (256 if wide else 64), (128 if wide_panel else 64)
    threads = 2 * block_m
    overlap_pv = direct_key or wide_panel
    key_lanes = 8
    key_pack = block_n // key_lanes
    scale *= LOG2E
    groups = heads // heads_kv
    tiling = GroupTiling(batch, block_m)
    rotate = (
        make_varlen_query_rope(
            block_m, rotary_dim, rope_layout, max_position, dtype, threads=threads, split_reads=True
        )
        if rotary_dim
        else None
    )

    @tilelang.jit(
        out_idx=[7] if rotary_dim else [5],
        target="musa",
        pass_configs={
            "tl.disable_safe_memory_legalize": True,
            "tl.enable_fast_math": True,
            "tl.enable_musa_burst": True,
            "tl.enable_reduce_burst": True,
        },
        compile_flags=["-O3", "-DENABLE_BF16"],
    )
    def build():
        total_q = T.dynamic("total_q")
        total_kv = T.dynamic("total_kv")

        @T.macro
        def compute_panel(
            k,
            v,
            qs,
            ks,
            vs,
            ps,
            scores,
            acc,
            peak,
            current,
            keep,
            denom,
            mass,
            value_ready,
            key_ready,
            value_range,
            first,
            panel,
            kv_start,
            kv_len,
            kv_head,
            diagonal,
            interior,
        ):
            col_base = (first + panel) * block_n
            full_panel = True if interior else col_base + block_n <= kv_len
            if full_panel:
                if T.get_thread_binding() == 0:
                    T.tma_copy(
                        v[
                            kv_start + col_base : kv_start + col_base + block_n,
                            kv_head,
                            :,
                        ],
                        vs,
                        barrier=value_ready,
                    )
                    T.barrier_arrive(value_ready)
                if direct_key:
                    if T.get_thread_binding() == 0:
                        T.tma_copy(
                            k[
                                kv_start + col_base : kv_start + col_base + block_n,
                                kv_head,
                                :,
                            ],
                            ks,
                            barrier=key_ready,
                        )
                        T.barrier_arrive(key_ready)
                    T.barrier_wait(key_ready, panel % 2)
                else:
                    for col, channel in T.Parallel(block_n, dim):
                        pos = col_base + col % key_lanes * key_pack + col // key_lanes
                        ks[col, channel] = k[kv_start + pos, kv_head, channel]
            else:
                for col, channel in T.Parallel(block_n, dim):
                    pos = col_base + (
                        col if direct_key else col % key_lanes * key_pack + col // key_lanes
                    )
                    ks[col, channel] = k[kv_start + T.min(pos, kv_len - 1), kv_head, channel]
                T.copy(
                    v[kv_start + col_base : kv_start + col_base + block_n, kv_head, :],
                    vs,
                    src_robust_desc=value_range,
                    disable_tma=True,
                )
            T.gemm(
                qs,
                ks,
                scores,
                transpose_B=True,
                clear_accum=True,
                policy=T.GemmWarpPolicy.FullRow,
            )
            if not interior:
                mask_left = col_base < diagonal + block_m - 1 - left if left >= 0 else False
                mask_right = col_base + block_n - 1 > diagonal if is_causal else False
                if mask_right | mask_left | (not full_panel):
                    for row, col in T.Parallel(block_m, block_n):
                        pos = col_base + (
                            col if direct_key else col % key_lanes * key_pack + col // key_lanes
                        )
                        valid = pos < kv_len
                        within_right = pos <= diagonal + row if is_causal else True
                        within_left = pos >= diagonal + row - left if left >= 0 else True
                        scores[row, col] = T.Select(
                            valid & within_right & within_left,
                            scores[row, col],
                            -T.infinity("float32"),
                        )
            T.reduce_max(scores, current, dim=1)
            for row in T.Parallel(block_m):
                current[row] = T.max(peak[row], current[row] * scale)
                keep[row] = T.exp2(peak[row] - current[row])
                peak[row] = current[row]
            for row, col in T.Parallel(block_m, block_n):
                scores[row, col] = T.exp2(scores[row, col] * scale - peak[row])
            if direct_key:
                T.copy(scores, ps)
            else:
                for row, lane in T.Parallel(block_m, key_lanes):
                    for part in T.unroll(key_pack // 8):
                        for element in T.vectorized(8):
                            pack = part * 8 + element
                            ps[row, lane * key_pack + pack] = scores[row, pack * key_lanes + lane]
            if not overlap_pv:
                T.reduce_sum(scores, mass, dim=1)
                for row in T.Parallel(block_m):
                    denom[row] = denom[row] * keep[row] + mass[row]
            for row, channel in T.Parallel(block_m, dim):
                acc[row, channel] *= keep[row]
            if full_panel:
                T.barrier_wait(value_ready, panel % 2)
            T.gemm(
                ps,
                vs,
                acc,
                policy=T.GemmWarpPolicy.FullRow,
                wg_wait=-1 if overlap_pv else 0,
            )
            if overlap_pv:
                T.reduce_sum(scores, mass, dim=1)
                for row in T.Parallel(block_m):
                    denom[row] = denom[row] * keep[row] + mass[row]
                T.wait_wgmma(0)

        @T.macro
        def scan(q, k, v, cu_q, cu_kv, out, cos=None, sin=None):
            tile_bound = tiling.tile_upper_bound(total_q)
            grid_x = heads if rectangular else (groups if kv_head_order else tile_bound)
            grid_y = (
                T.ceildiv(total_q, block_m)
                if rectangular
                else (tile_bound if kv_head_order else heads)
            )
            grid_z = batch if rectangular else (heads_kv if kv_head_order else 1)
            with T.Kernel(grid_x, grid_y, grid_z, threads=threads) as (block_x, block_y, block_z):
                tile = block_y if rectangular or kv_head_order else block_x
                head = (
                    block_x
                    if rectangular
                    else (block_z * groups + block_x if kv_head_order else block_y)
                )
                if not wide_panel and not rectangular:
                    prefix = T.alloc_shared((batch + 1,), "int32")
                    lo = T.alloc_local((1,), "int32")
                    hi = T.alloc_local((1,), "int32")
                request = T.alloc_local((1,), "int32")
                row_base = T.alloc_local((1,), "int32")
                qs = T.alloc_shared((block_m, dim), dtype)
                ks = T.alloc_shared((block_n, dim), dtype)
                vs = T.alloc_shared((block_n, dim), dtype)
                value_ready = T.alloc_barrier(1)
                key_ready = T.alloc_barrier(1) if direct_key else value_ready
                ps = T.alloc_shared((block_m, block_n), dtype)
                scores = T.alloc_fragment((block_m, block_n), "float32")
                acc = T.alloc_fragment((block_m, dim), "float32")
                peak = T.alloc_fragment((block_m,), "float32")
                current = T.alloc_fragment((block_m,), "float32")
                keep = T.alloc_fragment((block_m,), "float32")
                denom = T.alloc_fragment((block_m,), "float32")
                mass = T.alloc_fragment((block_m,), "float32")

                if rectangular:
                    tile_count = T.ceildiv(cu_q[block_z + 1] - cu_q[block_z], block_m)
                elif wide_panel:
                    tile_count = T.ceildiv(cu_q[1] - cu_q[0], block_m)
                else:
                    tiling.cumsum_offsets(cu_q, prefix)
                    tile_count = prefix[batch]
                if tile < tile_count:
                    if rectangular:
                        request[0] = block_z
                        row_base[0] = tile * block_m
                    elif wide_panel:
                        request[0] = 0
                        row_base[0] = tile * block_m
                    else:
                        tiling.decode(tile, prefix, lo, hi, request, row_base)
                    q_start = cu_q[request[0]] + row_base[0]
                    q_end = cu_q[request[0] + 1]
                    kv_start = cu_kv[request[0]]
                    kv_len = cu_kv[request[0] + 1] - kv_start
                    diagonal = kv_len - (q_end - q_start)
                    kv_head = head // groups
                    query_range = T.make_robust_desc(
                        T.address_of(q[q_start, 0, 0]),
                        T.cast(q_end - q_start, "int64") * heads * dim * 2,
                    )
                    value_range = T.make_robust_desc(
                        T.address_of(v[kv_start, 0, 0]),
                        T.cast(kv_len, "int64") * heads_kv * dim * 2,
                    )
                    T.copy(
                        q[q_start : q_start + block_m, head, :],
                        qs,
                        src_robust_desc=query_range,
                        disable_tma=True,
                    )
                    if rotary_dim:
                        rotate(qs, cos, sin, diagonal)
                    first = T.alloc_var(
                        "int32", T.max(0, diagonal - left) // block_n if left >= 0 else 0
                    )
                    stop = T.min(kv_len, diagonal + block_m) if is_causal else kv_len
                    panels = T.max(0, T.ceildiv(stop, block_n) - first)
                    T.clear(acc)
                    T.clear(denom)
                    T.fill(peak, T.cast(-1e30, "float32"))

                    if rectangular:
                        interior_panels = T.min(panels, T.max(0, (diagonal + 1) // block_n))
                        for panel in T.serial(interior_panels):
                            compute_panel(
                                k,
                                v,
                                qs,
                                ks,
                                vs,
                                ps,
                                scores,
                                acc,
                                peak,
                                current,
                                keep,
                                denom,
                                mass,
                                value_ready,
                                key_ready,
                                value_range,
                                first,
                                panel,
                                kv_start,
                                kv_len,
                                kv_head,
                                diagonal,
                                True,
                            )
                        for panel in T.serial(interior_panels, panels):
                            compute_panel(
                                k,
                                v,
                                qs,
                                ks,
                                vs,
                                ps,
                                scores,
                                acc,
                                peak,
                                current,
                                keep,
                                denom,
                                mass,
                                value_ready,
                                key_ready,
                                value_range,
                                first,
                                panel,
                                kv_start,
                                kv_len,
                                kv_head,
                                diagonal,
                                False,
                            )
                    else:
                        for panel in T.serial(panels):
                            compute_panel(
                                k,
                                v,
                                qs,
                                ks,
                                vs,
                                ps,
                                scores,
                                acc,
                                peak,
                                current,
                                keep,
                                denom,
                                mass,
                                value_ready,
                                key_ready,
                                value_range,
                                first,
                                panel,
                                kv_start,
                                kv_len,
                                kv_head,
                                diagonal,
                                False,
                            )

                    for row in T.Parallel(block_m):
                        keep[row] = T.if_then_else(denom[row] > 0, 1.0 / denom[row], 0.0)
                    if output_dim == dim:
                        if q_start + block_m <= q_end:
                            for row, channel in T.Parallel(block_m, dim):
                                qs[row, channel] = acc[row, channel] * keep[row]
                            T.copy(qs, out[q_start : q_start + block_m, head, :])
                        else:
                            for row, channel in T.Parallel(block_m, dim):
                                if q_start + row < q_end:
                                    out[q_start + row, head, channel] = (
                                        acc[row, channel] * keep[row]
                                    )
                    else:
                        for row, channel in T.Parallel(block_m, dim):
                            if (q_start + row < q_end) & (channel < output_dim):
                                out[q_start + row, head, channel] = acc[row, channel] * keep[row]

        if rotary_dim:

            @T.prim_func
            def with_rope(
                q: T.Tensor((total_q, heads, dim), dtype),
                k: T.Tensor((total_kv, heads_kv, dim), dtype),
                v: T.Tensor((total_kv, heads_kv, dim), dtype),
                cu_q: T.Tensor((batch + 1,), "int32"),
                cu_kv: T.Tensor((batch + 1,), "int32"),
                cos: T.Tensor((max_position, rotary_dim // 2), dtype),
                sin: T.Tensor((max_position, rotary_dim // 2), dtype),
                out: T.Tensor((total_q, heads, output_dim), dtype),
            ):
                scan(q, k, v, cu_q, cu_kv, out, cos, sin)

            return with_rope

        @T.prim_func
        def main(
            q: T.Tensor((total_q, heads, dim), dtype),
            k: T.Tensor((total_kv, heads_kv, dim), dtype),
            v: T.Tensor((total_kv, heads_kv, dim), dtype),
            cu_q: T.Tensor((batch + 1,), "int32"),
            cu_kv: T.Tensor((batch + 1,), "int32"),
            out: T.Tensor((total_q, heads, output_dim), dtype),
        ):
            scan(q, k, v, cu_q, cu_kv, out)

        return main

    return build()
