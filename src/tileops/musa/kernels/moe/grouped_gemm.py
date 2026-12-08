"""MUSA grouped GEMM with independent output elements and no block barriers."""

import functools

import tilelang
import tilelang.language as T
from tilelang.transform import PassConfigKey

from tileops._kernels.constants import MAX_GRID_YZ_BLOCKS, VECTOR_ACCESS_BYTES
from tileops._kernels.elementwise._erf import erf
from tileops._kernels.gemm.persistent.heuristics import (
    INTERLEAVED_ACTIVATIONS,
    SWIGLUOAI_ALPHA,
    SWIGLUOAI_LIMIT,
    GEMMType,
)
from tileops._kernels.grouped_tiling import GroupTiling
from tileops._kernels.moe.moe_grouped_gemm import MoEGroupedGEMMMMAKernel
from tileops.musa.kernels.moe.grouped_gemm_tma import grouped_gemm as grouped_gemm_tma
from tileops.musa.kernels.moe.grouped_gemv import grouped_gemv

_DECODE_TME_TILE = (16, 256, 64, 2, 128)
_DEEP_TME_K = 128


@functools.lru_cache(maxsize=32)
def _grouped_gemm(
    gemm_type, groups, n, k, alignment, max_m, activation, ab_dtype, cd_dtype, has_bias
):
    layout_type = GEMMType(gemm_type)
    masked = layout_type is GEMMType.M_GROUPED_MASKED
    per_row = layout_type in (GEMMType.M_GROUPED_ALIGNED_PER_ROW, GEMMType.M_GROUPED_TIGHT_PER_ROW)
    tight = layout_type in (GEMMType.M_GROUPED_TIGHT_PSUM, GEMMType.M_GROUPED_TIGHT_PER_ROW)
    fused = activation != "none"
    interleaved = activation in INTERLEAVED_ACTIVATIONS
    cols = n // 2 if fused else n

    @tilelang.jit(compile_flags=["-O3", "-DENABLE_BF16"])
    def func(block_m, block_n, block_k, num_stages, threads):
        m = T.dynamic("m")
        a_shape = (groups, max_m, k) if masked else (m, k)
        c_shape = (groups, max_m, cols) if masked else (m, cols)
        b_shape = (groups, cols, 2, k) if interleaved else (groups, n, k)
        bias_shape = (groups, cols, 2) if interleaved else (groups, n)
        metadata_shape = (m,) if per_row else (groups,)

        @T.macro
        def body(A, B, layout, C, Bias, row, group_block, col_block):
            row_count = max_m if masked else m
            row_groups = T.alloc_fragment((block_m,), "int32")
            members = T.alloc_fragment((block_m,), "int32")
            active = T.alloc_fragment((1,), "int32")
            a_shared = T.alloc_shared((block_m, block_k), ab_dtype)
            b_shared = T.alloc_shared((block_n, block_k), ab_dtype)
            up_shared = T.alloc_shared((block_n, block_k), ab_dtype)
            gate_acc = T.alloc_fragment((block_m, block_n), "float32")
            up_acc = T.alloc_fragment((block_m, block_n), "float32")
            T.clear(gate_acc)
            T.clear(up_acc)
            for i in T.Parallel(block_m):
                r = row * block_m + i
                row_groups[i] = -1
                if r < row_count:
                    if masked:
                        if r < layout[group_block]:
                            row_groups[i] = group_block
                    elif per_row:
                        if (layout[r] >= 0) & (layout[r] < groups):
                            row_groups[i] = layout[r]
                    else:
                        previous = T.alloc_var("int32", 0)
                        for expert in T.serial(groups):
                            start = (
                                previous if tight else T.ceildiv(previous, alignment) * alignment
                            )
                            if (r >= start) & (r < layout[expert]):
                                row_groups[i] = expert
                            previous = layout[expert]
            if not fused and not masked:
                lower_groups = T.alloc_fragment((block_m,), "int32")
                first_group = T.alloc_fragment((1,), "int32")
                last_group = T.alloc_fragment((1,), "int32")
                for i in T.Parallel(block_m):
                    lower_groups[i] = T.if_then_else(row_groups[i] >= 0, row_groups[i], groups)
                T.reduce_min(lower_groups, first_group, dim=0)
                T.reduce_max(row_groups, last_group, dim=0)
                group_start = first_group[0]
                group_end = T.max(group_start, last_group[0] + 1)
            else:
                group_start = 0
                group_end = 1 if masked else groups
            for expert_index in T.serial(group_start, group_end):
                expert = group_block if masked else expert_index
                for i in T.Parallel(block_m):
                    members[i] = T.if_then_else(row_groups[i] == expert, 1, 0)
                T.reduce_max(members, active, dim=0)
                if active[0] != 0:
                    for reduction in T.serial(T.ceildiv(k, block_k)):
                        for i, d in T.Parallel(block_m, block_k):
                            r = row * block_m + i
                            channel = reduction * block_k + d
                            if (row_groups[i] == expert) & (channel < k):
                                if masked:
                                    a_shared[i, d] = A[expert, r, channel]
                                else:
                                    a_shared[i, d] = A[r, channel]
                            else:
                                a_shared[i, d] = T.cast(0, ab_dtype)
                        for j, d in T.Parallel(block_n, block_k):
                            col = col_block * block_n + j
                            channel = reduction * block_k + d
                            if (col < cols) & (channel < k):
                                if interleaved:
                                    b_shared[j, d] = B[expert, col, 0, channel]
                                    up_shared[j, d] = B[expert, col, 1, channel]
                                else:
                                    b_shared[j, d] = B[expert, col, channel]
                                    if fused:
                                        up_shared[j, d] = B[expert, col + cols, channel]
                            else:
                                b_shared[j, d] = T.cast(0, ab_dtype)
                                if fused:
                                    up_shared[j, d] = T.cast(0, ab_dtype)
                        T.gemm(a_shared, b_shared, gate_acc, transpose_B=True)
                        if fused:
                            T.gemm(a_shared, up_shared, up_acc, transpose_B=True)
            for i, j in T.Parallel(block_m, block_n):
                r = row * block_m + i
                col = col_block * block_n + j
                expert = row_groups[i]
                if (expert >= 0) & (col < cols):
                    gate = T.alloc_var("float32", gate_acc[i, j])
                    up = T.alloc_var("float32", up_acc[i, j])
                    if has_bias:
                        if interleaved:
                            gate += T.cast(Bias[expert, col, 0], "float32")
                            up += T.cast(Bias[expert, col, 1], "float32")
                        else:
                            gate += T.cast(Bias[expert, col], "float32")
                            if fused:
                                up += T.cast(Bias[expert, col + cols], "float32")
                    if activation == "silu_and_mul":
                        gate = gate * (0.5 + 0.5 * T.tanh(0.5 * gate)) * up
                    elif activation == "gelu_and_mul":
                        gate = 0.5 * gate * (1.0 + erf(gate * 0.7071067811865476, cd_dtype)) * up
                    elif activation == "swigluoai":
                        gate = T.min(gate, SWIGLUOAI_LIMIT)
                        up = T.max(T.min(up, SWIGLUOAI_LIMIT), -SWIGLUOAI_LIMIT)
                        gate = (
                            gate * (0.5 + 0.5 * T.tanh((SWIGLUOAI_ALPHA / 2) * gate)) * (up + 1.0)
                        )
                    if masked:
                        C[expert, r, col] = T.cast(gate, cd_dtype)
                    else:
                        C[r, col] = T.cast(gate, cd_dtype)

        if has_bias:

            @T.prim_func
            def main(
                A: T.Tensor(a_shape, ab_dtype),
                B: T.Tensor(b_shape, ab_dtype),
                layout: T.Tensor(metadata_shape, "int32"),
                C: T.Tensor(c_shape, cd_dtype),
                Bias: T.Tensor(bias_shape, ab_dtype),
            ):
                with T.Kernel(
                    T.ceildiv(max_m if masked else m, block_m),
                    groups if masked else 1,
                    T.ceildiv(cols, block_n),
                    threads=threads,
                ) as (row, group, col):
                    body(A, B, layout, C, Bias, row, group, col)
        else:

            @T.prim_func
            def main(
                A: T.Tensor(a_shape, ab_dtype),
                B: T.Tensor(b_shape, ab_dtype),
                layout: T.Tensor(metadata_shape, "int32"),
                C: T.Tensor(c_shape, cd_dtype),
            ):
                with T.Kernel(
                    T.ceildiv(max_m if masked else m, block_m),
                    groups if masked else 1,
                    T.ceildiv(cols, block_n),
                    threads=threads,
                ) as (row, group, col):
                    body(A, B, layout, C, None, row, group, col)

        return main

    return func


@functools.lru_cache(maxsize=32)
def _grouped_gemm_psum(groups, n, k, ab_dtype, cd_dtype, activation="none", paired_rows=False):
    """One pipelined tile of one expert's rows per block, over a prefix-sum layout.

    A block owns one ``block_m``-row tile of one group and one ``block_n``-column tile of
    the output, so it reads that group's weight slice once: the layout's ends give the
    tile's group and first row, and the blocks past the last tile return at once. The
    K loop is the shared template's: a cp.async stage of A and of the weights, then the
    tensor-core step. A gated activation reads the second half of the weight rows as the
    gate's partner and writes half the columns. Only calls whose group fills a tile reach
    here (see :meth:`MusaMoEGroupedGEMMKernel._psum_tiles`); every other call keeps the
    kernel above, whose narrower tile streams better while a group holds few rows.
    """
    gated = activation != "none"

    @tilelang.jit(
        compile_flags=["-O3", "-DENABLE_BF16"],
        pass_configs={PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True},
    )
    def func(
        block_m, block_n, block_k, num_stages, threads, wide_a=False, n_walk=1, parallel_index=False
    ):
        m = T.dynamic("m")
        cols = n // 2 if gated else n
        b_shape = (groups, n, k)
        k_tiles = (k + block_k - 1) // block_k
        k_exact = k % block_k == 0
        n_exact = cols % block_n == 0
        use_tma_load = (
            groups <= block_m
            and activation == "silu_and_mul"
            and wide_a
            and num_stages == 1
            and k_exact
            and n_exact
        )
        m_tiles = T.ceildiv(m, block_m) + groups
        tiling = GroupTiling(groups, block_m)

        def tile_count(ends, index):
            start = T.if_then_else(index > 0, ends[T.max(index - 1, 0)], 0)
            return T.ceildiv(T.max(ends[index] - start, 0), block_m)

        tile_cumsum = tiling.cumsum_by(tile_count)

        @T.prim_func
        def main(
            A: T.Tensor((m, k), ab_dtype),
            B: T.Tensor(b_shape, ab_dtype),
            layout: T.Tensor((groups,), "int32"),
            C: T.Tensor((m, cols), cd_dtype),
        ):
            # The column tile is the fast axis: consecutive blocks then walk one group's
            # column tiles, so that group's A rows stay in cache instead of every block at
            # a column tile touching a different group (14% on the ds-v3 prefill rows).
            # A block that walks several column tiles re-reads its group's A rows
            # from cache instead of DRAM: 56 column tiles of a 128-row group are one
            # 0.5 MB buffer read 56 times, half of this kernel's traffic.
            column_blocks = T.ceildiv(T.ceildiv(cols, block_n), n_walk)
            with T.Kernel(
                2 if paired_rows else column_blocks,
                column_blocks if paired_rows else m_tiles,
                T.ceildiv(m_tiles, 2) if paired_rows else 1,
                threads=threads,
            ) as (first, second, third):
                bn = second if paired_rows else first
                bx = third * 2 + first if paired_rows else second
                A_s = T.alloc_shared((block_m, block_k), ab_dtype)
                G_s = T.alloc_shared((block_n, block_k), ab_dtype)
                up_s = T.alloc_shared((block_n, block_k), ab_dtype) if gated else G_s
                C_s = T.alloc_shared((block_m, block_n), cd_dtype)
                if use_tma_load:
                    barrier_a = T.alloc_barrier(threads)
                    barrier_g = T.alloc_barrier(threads)
                    barrier_u = T.alloc_barrier(threads)
                Ends_s = T.alloc_shared((groups,), "int32")
                if parallel_index:
                    tile_ends = T.alloc_shared((groups + 1,), "int32")
                    lo = T.alloc_local((1,), "int32")
                    hi = T.alloc_local((1,), "int32")
                    selected = T.alloc_local((1,), "int32")
                    offset = T.alloc_local((1,), "int32")
                acc = T.alloc_fragment((block_m, block_n), "float32")
                up_acc = T.alloc_fragment((block_m, block_n), "float32") if gated else acc
                group = T.alloc_var("int32", init=-1)
                row0 = T.alloc_var("int32", init=0)
                row_end = T.alloc_var("int32", init=0)
                gstart = T.alloc_var("int32", init=0)
                seen = T.alloc_var("int32", init=0)
                prev_end = T.alloc_var("int32", init=0)
                gg = T.alloc_var("int32", init=0)
                # The ends are one kilobyte, and every block walks them; reading them in
                # shared turns the walk from a chain of dependent global loads into
                # registers, which the blocks past the last tile pay in full.
                T.copy(layout, Ends_s)
                T.sync_threads()
                # Groups hold at least one row each tile, so ceil(m / block_m) tiles plus
                # one a group bounds the count; the blocks past it do nothing.
                if parallel_index:
                    tile_cumsum(Ends_s, tile_ends)
                    if bx < tile_ends[groups]:
                        tiling.decode(bx, tile_ends, lo, hi, selected, offset)
                        group = selected[0]
                        gstart = T.if_then_else(group > 0, Ends_s[T.max(group - 1, 0)], 0)
                        row0 = gstart + offset[0]
                        row_end = Ends_s[group]
                else:
                    while (group < 0) & (gg < groups):
                        start = prev_end
                        end = Ends_s[gg]
                        tiles = T.ceildiv(T.max(end - start, 0), block_m)
                        if bx < seen + tiles:
                            group = gg
                            gstart = start
                            row0 = start + (bx - seen) * block_m
                            row_end = end
                        seen += tiles
                        prev_end = end
                        gg += 1
                if group >= 0:
                    g = group
                    # A tail tile slides back onto the buffer's last rows instead of
                    # running past it; the rows it gains belong to the group before and
                    # are masked out below. C reads and writes only this group's rows.
                    # An ``m`` shorter than the tile starts at row 0 and reads only the
                    # rows it has.
                    r0 = T.min(row0, T.max(m - block_m, 0))
                    for walk in T.serial(n_walk):
                        n0 = (bn * n_walk + walk) * block_n
                        if n0 < cols:
                            T.clear(acc)
                            if gated:
                                T.clear(up_acc)
                            for ko in T.Pipelined(k_tiles, num_stages=num_stages):
                                k0 = ko * block_k
                                if use_tma_load:
                                    T.tma_copy(A[r0, k0], A_s, barrier=barrier_a)
                                    T.barrier_arrive(barrier_a)
                                    T.tma_copy(B[g, n0, k0], G_s, barrier=barrier_g)
                                    T.barrier_arrive(barrier_g)
                                    T.tma_copy(B[g, cols + n0, k0], up_s, barrier=barrier_u)
                                    T.barrier_arrive(barrier_u)
                                    T.barrier_wait(barrier_a, (walk * k_tiles + ko) % 2)
                                    T.barrier_wait(barrier_g, (walk * k_tiles + ko) % 2)
                                    T.barrier_wait(barrier_u, (walk * k_tiles + ko) % 2)
                                elif k_exact and wide_a:
                                    # ``r0`` is clamped to ``m - block_m`` and this kernel only
                                    # serves calls whose rows-per-group fill a tile, so the tile is
                                    # always inside the buffer: it copies as one vector run instead
                                    # of a predicate per element (the prefill rows read this buffer
                                    # once per column tile, and the scalar form halved the rate).
                                    T.copy(A[r0 : r0 + block_m, k0 : k0 + block_k], A_s)
                                else:
                                    for i, d in T.Parallel(block_m, block_k):
                                        A_s[i, d] = T.if_then_else(
                                            (r0 + i < m) & (k0 + d < k),
                                            A[T.min(r0 + i, m - 1), T.min(k0 + d, k - 1)],
                                            T.cast(0, ab_dtype),
                                        )
                                if not use_tma_load and n_exact and k_exact:
                                    T.copy(B[g, n0 : n0 + block_n, k0 : k0 + block_k], G_s)
                                    if gated:
                                        T.copy(
                                            B[
                                                g,
                                                cols + n0 : cols + n0 + block_n,
                                                k0 : k0 + block_k,
                                            ],
                                            up_s,
                                        )
                                elif not use_tma_load:
                                    for j, d in T.Parallel(block_n, block_k):
                                        col = T.min(n0 + j, cols - 1)
                                        cd_ = T.min(k0 + d, k - 1)
                                        ok = (n0 + j < cols) & (k0 + d < k)
                                        G_s[j, d] = T.if_then_else(
                                            ok, B[g, col, cd_], T.cast(0, ab_dtype)
                                        )
                                        if gated:
                                            up_s[j, d] = T.if_then_else(
                                                ok, B[g, cols + col, cd_], T.cast(0, ab_dtype)
                                            )
                                T.gemm(A_s, G_s, acc, transpose_B=True)
                                if gated:
                                    T.gemm(A_s, up_s, up_acc, transpose_B=True)
                                if use_tma_load:
                                    T.sync_threads()
                            for i, j in T.Parallel(block_m, block_n):
                                if gated:
                                    gate = T.alloc_var("float32", acc[i, j])
                                    C_s[i, j] = T.cast(
                                        gate * (0.5 + 0.5 * T.tanh(0.5 * gate)) * up_acc[i, j],
                                        cd_dtype,
                                    )
                                else:
                                    C_s[i, j] = T.cast(acc[i, j], cd_dtype)
                            T.sync_threads()
                            if n_exact:
                                for i, j in T.Parallel(block_m, block_n):
                                    if (r0 + i < row_end) & (r0 + i >= gstart):
                                        C[r0 + i, n0 + j] = C_s[i, j]
                            else:
                                for i, j in T.Parallel(block_m, block_n):
                                    if (r0 + i < row_end) & (r0 + i >= gstart) & (n0 + j < cols):
                                        C[r0 + i, n0 + j] = C_s[i, j]

        return main

    return func


class MusaMoEGroupedGEMMKernel(MoEGroupedGEMMMMAKernel):
    """The MUSA grouped GEMM: a narrow streaming tile, or the pipelined one where it pays."""

    def _psum_tiles(self, call) -> bool:
        """Whether *call* takes :func:`_grouped_gemm_psum` instead of :func:`_grouped_gemm`.

        That kernel reads a group's weight slice once per tile, so it pays only where a
        tile spans the rows a group has, including 32-row tiles for large expert counts.
        At the other end, a launch of at most one row block
        has too few blocks to fill the device, and one pipelined tile a group fills it
        where the streaming kernel's block a group would leave it idle (qwen3-30b-ep8's
        8-row decode: 0.727 ms to 0.116). That holds while the expert domain is small
        enough that the tiles the launch gains outweigh the blocks it adds: at 256
        experts the streaming kernel is the faster one, so the small end is 32 experts.
        A bias and an interleaved weight stay on the streaming kernel.
        """
        if call.kind != "contiguous" or call.packing != "tight":
            return False
        if call.metadata_kind != "physical_psum":
            return False
        if call.has_bias or call.m <= 0:
            return False
        if call.activation not in (None, "none", "silu_and_mul"):
            return False
        return (
            (call.m <= 32 and call.num_groups <= 32)
            or call.m / call.num_groups >= 64
            or (call.num_groups >= 128 and call.m / call.num_groups >= 32)
        )

    @staticmethod
    def _paired_rows(call) -> bool:
        return (
            call.activation == "silu_and_mul"
            and call.m >= 2 * 128 * call.num_groups
            and call.n // 2 <= 12 * 128
        )

    @staticmethod
    def _tme_panel(call, cols, rows) -> int:
        """Use TME when full wide row tiles can amortize the schedule setup.

        Small domains use one schedule; larger ones bound the serial descriptor walk
        by using warp-sized panels, up to eight launches. Each panel's weight span
        must fit the TME offset and contain full column/reduction tiles.
        """
        if (
            call.num_groups < 2 * 32
            or rows < 128 * call.num_groups
            or call.k < 24 * 64
            or call.k % 64
            or cols % 256
        ):
            return 0
        panel = call.num_groups if call.num_groups <= 128 else 32
        if call.num_groups % panel or call.num_groups // panel > 8:
            return 0
        return panel if panel * call.n * call.k * call.ab_dtype.itemsize < (1 << 32) else 0

    @staticmethod
    def _decode_tme_panel(call) -> int:
        """Overlap long K loads on small row tiles that cannot use wide streaming efficiently."""
        if (
            call.arch != 31
            or call.kind != "contiguous"
            or call.packing != "tight"
            or call.metadata_kind != "physical_psum"
            or call.has_bias
            or call.activation not in (None, "none", "silu_and_mul")
        ):
            return 0
        block_m, block_n, block_k, _, _threads = _DECODE_TME_TILE
        gated = call.activation == "silu_and_mul"
        cols = call.n // 2 if gated else call.n
        panel = min(call.num_groups, 32)
        if (
            not panel
            or not cols
            or cols % block_n
            or call.k % block_k
            or call.k < 24 * block_k
            or call.num_groups % panel
            or call.num_groups > 8 * panel
            or panel * call.n * call.k * call.ab_dtype.itemsize >= 1 << 32
        ):
            return 0
        if not block_m * call.num_groups <= call.m < 2 * block_m * call.num_groups:
            return 0
        if not gated and call.m * (cols // 128) >= 4 * block_m * call.sm_count:
            return 0
        blocks = (call.m * panel // call.num_groups // block_m) * (cols // block_n)
        return panel if blocks >= (4 if gated else 1) * call.sm_count else 0

    @classmethod
    def _deep_tme_plan(cls, call, rows):
        """Use deeper copies when one resident CTA can stream a full expert tile."""
        groups, depth = call.num_groups, call.k
        gated = call.activation == "silu_and_mul"
        cols = call.n // 2 if gated else call.n
        if (
            call.arch != 31
            or call.kind != "contiguous"
            or call.packing != "tight"
            or call.metadata_kind != "physical_psum"
            or call.has_bias
            or call.activation not in (None, "none", "silu_and_mul")
            or call.ab_dtype is not call.cd_dtype
            or call.ab_dtype.itemsize != 2
            or not cols
            or not depth
            or depth % _DEEP_TME_K
            or rows * max(depth, cols) * call.ab_dtype.itemsize >= 1 << 32
        ):
            return None
        if 16 * groups <= rows < 32 * groups and depth >= 16 * _DEEP_TME_K:
            panel = 32
            if groups <= panel or groups % panel or groups > 8 * panel:
                return None
            weight_bytes = call.n * depth * call.ab_dtype.itemsize
            if 2 * panel * weight_bytes < 1 << 31 and groups % (2 * panel) == 0:
                panel *= 2
            if panel * weight_bytes >= 1 << 32:
                return None
            tile = (16, 128 if gated else 256, _DEEP_TME_K, 2, 128)
        elif not gated and depth <= 16 * _DEEP_TME_K:
            panel = cls._tme_panel(call, cols, rows)
            tile = (128, 256, _DEEP_TME_K, 2, 512)
        else:
            return None
        tile_m, tile_n, tile_k, stages, _threads = tile
        row_tiles = (rows + tile_m - 1) // tile_m + panel
        smem = stages * tile_k * (tile_m + (2 if gated else 1) * tile_n) * call.ab_dtype.itemsize
        if (
            not panel
            or cols % tile_n
            or row_tiles > MAX_GRID_YZ_BLOCKS
            or smem > call.smem_budget
            or (rows * panel // groups // tile_m) * (cols // tile_n) < 4 * call.sm_count
        ):
            return None
        return panel, tile

    def _compile_deep_tme(self, _config, panel, tile):
        call = self.call
        return grouped_gemm_tma(
            call.num_groups,
            call.n,
            call.k,
            self.dtype_to_str(call.ab_dtype),
            self.dtype_to_str(call.cd_dtype),
            call.activation or "none",
            panel=panel,
            tile=tile,
        )()

    def forward(self, a, b, layout_metadata, out=None, *, bias=None):
        call = self.call
        plan = self._deep_tme_plan(call, a.shape[0]) if bias is None else None
        if plan is not None and all(
            tensor is None
            or (tensor.is_contiguous() and tensor.data_ptr() % VECTOR_ACCESS_BYTES == 0)
            for tensor in (a, b, layout_metadata, out)
        ):
            if out is None:
                cols = call.n // 2 if call.activation == "silu_and_mul" else call.n
                out = a.new_empty((a.shape[0], cols))
            self.program(self._compile_deep_tme, *plan)(a, b, layout_metadata, out)
            return out
        return super().forward(a, b, layout_metadata, out=out, bias=bias)

    @property
    def default_config(self):
        if getattr(self, "_pipelined_tiles", False):
            rows_per_group = self.call.m // max(self.call.num_groups, 1)
            if rows_per_group >= 64:
                # A prefill row streams each group's weights once per column tile, so the
                # tile that spans a group (128 rows here) and a wide column block halves
                # that read: ds-v3-prefill-down 18.6 -> 11.3 ms, -up 30.0 -> 17.2 ms.
                column_tiles = -(
                    -(self.call.n // (2 if self.call.activation not in (None, "none") else 1))
                    // 128
                )
                deep_gated = (
                    self.call.activation == "silu_and_mul"
                    and self.call.num_groups >= 128
                    and rows_per_group >= 128
                    and self.call.k >= 4096
                    and self.call.k % 64 == 0
                    and column_tiles <= 12
                )
                return {
                    "block_m": 128,
                    "block_n": 128,
                    "block_k": 64 if deep_gated else 32,
                    "num_stages": 1 if deep_gated else 2,
                    "threads": 512,
                    "wide_a": True,
                    "parallel_index": self.call.num_groups >= 128,
                    # A gated tile reads both weight halves per column tile, so it walks
                    # fewer of them: 18.8 ms at four against 20.6 at eight on
                    # ds-v3-prefill-swiglu.
                    "n_walk": (2 if self._paired_rows(self.call) else 4)
                    if self.call.activation not in (None, "none")
                    else (8 if column_tiles >= 48 else 4),
                }
            if rows_per_group >= 32 and self.call.num_groups >= 128:
                return {
                    "block_m": 32,
                    "block_n": 128,
                    "block_k": 64,
                    "num_stages": 2,
                    "threads": 256,
                    "parallel_index": self.call.num_groups <= 256,
                }
            return {
                "block_m": 16 if self.call.m <= 32 else 64,
                "block_n": 128,
                "block_k": 64,
                "num_stages": 2,
                "threads": 256,
            }
        # The streaming kernel reads a group's weight slice once per row tile, so a tile
        # that spans a whole group reads it once instead of padding the tile: a 32-row
        # tile splits a 16-row group across two, and half of each tile's rows do nothing.
        # A 16-row tile also gives the launch twice the blocks, which the decode rows
        # need: ds-v3-decode-down 6.7 -> 5.9 ms, gpt-oss-120b-t64-down 2.14 -> 1.58,
        # qwen3-30b-ep8-routed256 0.216 -> 0.140. The three stages cover that tile's
        # shorter K loop.
        tile_rows = (
            16
            if (
                self.call.kind == "contiguous" and self.call.m // max(self.call.num_groups, 1) <= 16
            )
            else 32
        )
        wide_columns = (
            tile_rows == 16
            and self.call.packing == "tight"
            and self.call.metadata_kind == "physical_psum"
            and not self.call.has_bias
            and self.call.activation in (None, "none")
            and self.call.m * (self.call.n // 128) >= 4 * tile_rows * self.call.sm_count
        )
        return {
            "block_m": tile_rows,
            "block_n": 128 if wide_columns else 64,
            "block_k": 64,
            "num_stages": 3 if tile_rows == 16 else 1,
            "threads": 128,
        }

    @property
    def autotune_configs(self):
        return [{**self.default_config, "block_n": width} for width in (32, 64)]

    def __init__(self, call):
        # The base constructor reads ``default_config``, which the pipelined tile picks
        # from this flag, so it is set before that call.
        self._pipelined_tiles = self._psum_tiles(call)
        super().__init__(call)
        decode_panel = 0 if self._pipelined_tiles else self._decode_tme_panel(call)
        if decode_panel:
            self.kernel = grouped_gemm_tma(
                call.num_groups,
                call.n,
                call.k,
                self.dtype_to_str(call.ab_dtype),
                self.dtype_to_str(call.cd_dtype),
                call.activation or "none",
                panel=decode_panel,
                tile=_DECODE_TME_TILE,
            )
            return
        if self._pipelined_tiles:
            ab_dtype = self.dtype_to_str(call.ab_dtype)
            cd_dtype = self.dtype_to_str(call.cd_dtype)
            gated = call.activation not in (None, "none")
            if (
                call.m <= 8
                and call.m * ((call.n + 63) // 64) <= 4 * call.sm_count
                and call.k <= 16 * 128
                and not gated
                and ab_dtype == cd_dtype
            ):
                self.kernel = grouped_gemv(call.num_groups, call.n, call.k, ab_dtype, cd_dtype)
                return
            cols = call.n // 2 if gated else call.n
            panel = self._tme_panel(call, cols, call.m)
            args = (
                call.num_groups,
                call.n,
                call.k,
                ab_dtype,
                cd_dtype,
                call.activation or "none",
            )
            self.kernel = (
                grouped_gemm_tma(*args, panel=panel, pair_rows=call.m >= 2 * 128 * call.num_groups)
                if panel
                else _grouped_gemm_psum(*args, paired_rows=self._paired_rows(call))
            )
        else:
            self.kernel = _grouped_gemm(
                self._TYPES[(call.kind, call.packing, call.metadata_kind)].value,
                call.num_groups,
                call.n,
                call.k,
                call.alignment,
                call.max_m or 0,
                "none" if call.activation is None else call.activation,
                self.dtype_to_str(call.ab_dtype),
                self.dtype_to_str(call.cd_dtype),
                call.has_bias,
            )
