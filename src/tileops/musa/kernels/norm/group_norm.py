import functools

import tilelang
import tilelang.language as T
import torch

from tileops._kernels.constants import VECTOR_ACCESS_BYTES, WARP_LANES, WARP_SHUFFLE_STAGES
from tileops._kernels.kernel_base import Entry, Kernel
from tileops._kernels.norm.call_spec import GroupNormCall, GroupNormFwdInterface
from tileops._kernels.tiling import ALIGNMENT, align_up
from tileops.musa.kernels.norm._base import MusaNormKernel, make_row_reduce
from tileops.musa.kernels.norm.layer_norm import _layer_norm_kernel


@tilelang.jit(out_idx=[-1], target="musa", compile_flags=["-O3"])
def _register_group_norm(rows, channels, groups, spatial, eps, dtype, affine, threads, width):
    channels_per_group = channels // groups
    row_width = channels_per_group * spatial
    vectors = row_width // width
    panels = T.ceildiv(vectors, threads)
    ragged = vectors % threads != 0
    warps = threads // WARP_LANES
    warp_steps = warps.bit_length() - 1
    shuffle_reduce = (
        (ragged or affine)
        and threads == warps * WARP_LANES
        and 1 < warps <= WARP_LANES
        and not warps & (warps - 1)
    )

    @T.macro
    def fold_warps(part, partials, phase, lane):
        for stage in T.unroll(WARP_SHUFFLE_STAGES):
            part[0] += T.shfl_xor(part[0], T.int32(WARP_LANES // 2) >> stage)
        if lane % WARP_LANES == 0:
            partials[phase, lane // WARP_LANES] = part[0]
        T.sync_threads()
        part[0] = partials[phase, lane % warps]
        for stage in T.unroll(warp_steps):
            part[0] += T.shfl_xor(part[0], T.int32(warps // 2) >> stage)

    @T.prim_func
    def main(
        source: T.Tensor((rows, row_width), dtype),
        weights: T.Tensor((channels if affine else 1,), dtype),
        biases: T.Tensor((channels if affine else 1,), dtype),
        output: T.Tensor((rows, row_width), dtype),
    ):
        with T.Kernel(rows, threads=threads) as row:
            lane = T.get_thread_binding()
            held = T.alloc_local((panels, width), dtype)
            values = T.alloc_local((panels, width), "float32")
            output_values = T.alloc_local((width,), dtype)
            sums = T.alloc_fragment((1, threads), "float32")
            reduced = T.alloc_fragment((1,), "float32")
            part = T.alloc_local((1,), "float32")
            partials = T.alloc_shared((2, warps), "float32")
            local = T.alloc_var("float32", 0.0)
            anchor = T.cast(source[row, 0], "float32")
            for panel in T.unroll(panels):
                column = (panel * threads + lane) * width
                if not ragged or column < row_width:
                    for item in T.vectorized(width):
                        held[panel, item] = source[row, column + item]
                    for item in T.unroll(width):
                        values[panel, item] = T.cast(held[panel, item], "float32") - anchor
                        local += values[panel, item]
            if shuffle_reduce:
                part[0] = local
                fold_warps(part, partials, 0, lane)
                local = part[0]
            else:
                for _, idx in T.Parallel(1, threads):
                    sums[0, idx] = local
                T.reduce_sum(sums, reduced, dim=1)
                local = reduced[0]
            mean = local * (1.0 / row_width)
            local = 0.0
            for panel in T.unroll(panels):
                if not ragged or (panel * threads + lane) * width < row_width:
                    for item in T.unroll(width):
                        values[panel, item] -= mean
                        local += values[panel, item] * values[panel, item]
            if shuffle_reduce:
                part[0] = local
                fold_warps(part, partials, 1, lane)
                local = part[0]
            else:
                for _, idx in T.Parallel(1, threads):
                    sums[0, idx] = local
                T.reduce_sum(sums, reduced, dim=1)
                local = reduced[0]
            inv = T.rsqrt(local * (1.0 / row_width) + eps)
            for panel in T.unroll(panels):
                column = (panel * threads + lane) * width
                if not ragged or column < row_width:
                    if affine:
                        channel = row % groups * channels_per_group + column // spatial
                        weight = T.cast(weights[channel], "float32")
                        bias = T.cast(biases[channel], "float32")
                    for item in T.unroll(width):
                        normalized = values[panel, item] * inv
                        if affine:
                            normalized = normalized * weight + bias
                        output_values[item] = T.cast(normalized, dtype)
                    for item in T.vectorized(width):
                        output[row, column + item] = output_values[item]

    return main


@functools.lru_cache(maxsize=32)
def _held_row_kernel(rows, channels, groups, spatial, eps, dtype, affine, threads, width):
    channels_per_group = channels // groups
    row_width = channels_per_group * spatial
    vectors = row_width // width
    panels = -(-vectors // threads)

    @tilelang.jit(out_idx=[3], compile_flags=["-O3"])
    def kernel():
        @T.prim_func
        def main(
            x: T.Tensor((rows, row_width), dtype),
            weight: T.Tensor((channels if affine else 1,), dtype),
            bias: T.Tensor((channels if affine else 1,), dtype),
            y: T.Tensor((rows, row_width), dtype),
        ):
            with T.Kernel(rows, threads=threads) as row:
                lane = T.get_thread_binding()
                held = T.alloc_local((panels, width), dtype)
                sums = T.alloc_fragment((1, threads), "float32")
                squares = T.alloc_fragment((1, threads), "float32")
                reduced_sum = T.alloc_fragment((1,), "float32")
                reduced_square = T.alloc_fragment((1,), "float32")
                anchor = T.cast(x[row, 0], "float32")
                subtotal = T.alloc_var("float32", 0.0)
                sub_square = T.alloc_var("float32", 0.0)
                for panel in T.unroll(panels):
                    vector = panel * threads + lane
                    if vector < vectors:
                        for element in T.vectorized(width):
                            held[panel, element] = x[row, vector * width + element]
                        for element in T.unroll(width):
                            delta = T.cast(held[panel, element], "float32") - anchor
                            subtotal += delta
                            sub_square += delta * delta
                for _, thread in T.Parallel(1, threads):
                    sums[0, thread] = subtotal
                    squares[0, thread] = sub_square
                T.reduce_sum(sums, reduced_sum, dim=1)
                T.reduce_sum(squares, reduced_square, dim=1)
                offset = reduced_sum[0] * (1.0 / row_width)
                var = reduced_square[0] * (1.0 / row_width) - offset * offset
                rstd = T.rsqrt(var + eps)
                for panel in T.unroll(panels):
                    vector = panel * threads + lane
                    if vector < vectors:
                        out = T.alloc_local((width,), dtype)
                        if affine and spatial % width == 0:
                            channel = (
                                row % groups
                            ) * channels_per_group + vector * width // spatial
                            scale = rstd * T.cast(weight[channel], "float32")
                            shift = T.cast(bias[channel], "float32")
                            for element in T.unroll(width):
                                centered = (
                                    T.cast(held[panel, element], "float32") - anchor
                                ) - offset
                                out[element] = T.cast(centered * scale + shift, dtype)
                        else:
                            for element in T.unroll(width):
                                centered = (
                                    T.cast(held[panel, element], "float32") - anchor
                                ) - offset
                                val = centered * rstd
                                if affine:
                                    channel = (row % groups) * channels_per_group + (
                                        vector * width + element
                                    ) // spatial
                                    val = val * T.cast(weight[channel], "float32") + T.cast(
                                        bias[channel], "float32"
                                    )
                                out[element] = T.cast(val, dtype)
                        for element in T.vectorized(width):
                            y[row, vector * width + element] = out[element]

        return main

    return kernel()


@functools.lru_cache(maxsize=32)
def _fused_row_kernel(M, D, C, channels_per_group, spatial_size, eps, dtype, threads):
    N_padded = align_up(D, ALIGNMENT)
    groups = C // channels_per_group
    compute = make_row_reduce(1, D, N_padded, eps)

    @tilelang.jit(out_idx=[3])
    def _func():
        @T.prim_func
        def main(
            x: T.Tensor[(M, D), dtype],
            weight: T.Tensor[(C,), dtype],
            bias: T.Tensor[(C,), dtype],
            y: T.Tensor[(M, D), dtype],
        ):
            with T.Kernel(M, threads=threads) as pid_m:
                x_local = T.alloc_fragment((1, N_padded), dtype)
                x_f32 = T.alloc_fragment((1, N_padded), "float32")
                acc = T.alloc_fragment((1,), "float32")
                mean_val = T.alloc_fragment((1,), "float32")
                rstd = T.alloc_fragment((1,), "float32")

                for i, j in T.Parallel(1, N_padded):
                    x_local[i, j] = T.if_then_else(j < D, x[pid_m, j], T.cast(0.0, dtype))
                for i, j in T.Parallel(1, N_padded):
                    x_f32[i, j] = T.cast(x_local[i, j], "float32")
                compute(x_f32, acc, mean_val, rstd)

                for i, j in T.Parallel(1, N_padded):
                    if j < D:
                        c = pid_m % groups * channels_per_group + j // spatial_size
                        y[pid_m, j] = T.cast(
                            (T.cast(x_local[i, j], "float32") - mean_val[i])
                            * rstd[i]
                            * T.cast(weight[c], "float32")
                            + T.cast(bias[c], "float32"),
                            dtype,
                        )

        return main

    return _func()


@functools.lru_cache(maxsize=32)
def _tiled_stats_kernel(M, D, eps, dtype, threads):
    stats_dtype = "float32"
    chunks = -(-D // threads)

    @tilelang.jit(out_idx=[1, 2])
    def _func():
        @T.prim_func
        def main(
            x: T.Tensor[(M, D), dtype],
            mean_out: T.Tensor[(M,), stats_dtype],
            rstd_out: T.Tensor[(M,), stats_dtype],
        ):
            with T.Kernel(M, threads=threads) as row:
                tx = T.get_thread_binding()
                acc = T.alloc_local((1,), "float32")
                delta = T.alloc_local((1,), "float32")
                partials = T.alloc_shared((threads,), "float32")
                mean_val = T.alloc_shared((1,), "float32")

                acc[0] = 0.0
                for k in T.serial(chunks):
                    if k * threads + tx < D:
                        acc[0] = acc[0] + T.cast(x[row, k * threads + tx], "float32")
                partials[tx] = acc[0]
                T.sync_threads()
                if tx == 0:
                    for i in T.serial(1, threads):
                        partials[0] = partials[0] + partials[i]
                    mean_val[0] = partials[0] / float(D)
                T.sync_threads()

                acc[0] = 0.0
                for k in T.serial(chunks):
                    if k * threads + tx < D:
                        delta[0] = T.cast(x[row, k * threads + tx], "float32") - mean_val[0]
                        acc[0] = acc[0] + delta[0] * delta[0]
                partials[tx] = acc[0]
                T.sync_threads()
                if tx == 0:
                    for i in T.serial(1, threads):
                        partials[0] = partials[0] + partials[i]
                    mean_out[row] = mean_val[0]
                    rstd_out[row] = T.rsqrt(partials[0] / float(D) + eps)

        return main

    return _func()


@functools.lru_cache(maxsize=32)
def _stats_affine_kernel(M, D, C, channels_per_group, spatial_size, dtype):
    stats_dtype = "float32"
    total = M * D
    threads = 256
    groups = C // channels_per_group

    @tilelang.jit(out_idx=[5])
    def _func():
        @T.prim_func
        def main(
            x: T.Tensor[(M, D), dtype],
            mean: T.Tensor[(M,), stats_dtype],
            rstd: T.Tensor[(M,), stats_dtype],
            weight: T.Tensor[(C,), dtype],
            bias: T.Tensor[(C,), dtype],
            y: T.Tensor[(M, D), dtype],
        ):
            with T.Kernel(T.ceildiv(total, threads), threads=threads) as bx:
                tx = T.get_thread_binding()
                idx = bx * threads + tx
                if idx < total:
                    m = idx // D
                    col = idx % D
                    c = (m % groups) * channels_per_group + col // spatial_size
                    y[m, col] = T.cast(
                        (T.cast(x[m, col], "float32") - mean[m])
                        * rstd[m]
                        * T.cast(weight[c], "float32")
                        + T.cast(bias[c], "float32"),
                        dtype,
                    )

        return main

    return _func()


class _MusaGroupNorm(MusaNormKernel, Kernel, GroupNormFwdInterface):
    affine = True

    @classmethod
    def entry_for(cls, call: GroupNormCall) -> Entry:
        cpg = call.c // call.num_groups
        identity = (cpg * call.spatial, call.eps, call.dtype, call.num_groups, cpg)
        return identity, lambda: cls(*identity)

    def __init__(self, D, eps, dtype, num_groups, channels_per_group, config=None):
        super().__init__()
        self.D = D
        self.eps = eps
        self.dtype = dtype
        self.num_groups = num_groups
        self.channels_per_group = channels_per_group
        self.spatial_size = D // channels_per_group
        self.channels = num_groups * channels_per_group
        self.init_config(config)

    @property
    def default_config(self) -> dict:
        return {"block_m": 1, "threads": 256}

    @property
    def autotune_configs(self) -> list[dict]:
        return [self.default_config]

    def forward(
        self,
        x: torch.Tensor,
        weight: torch.Tensor | None = None,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        self._require_devices(x=x, weight=weight, bias=bias)
        if self.affine and (weight is None or bias is None):
            raise ValueError("GroupNormKernel applies a per-channel affine")
        if not self.affine and (weight is not None or bias is not None):
            raise ValueError("GroupNormNoAffineKernel has no affine")
        original_shape = x.shape
        rows = x.reshape(-1, self.D)
        threads = self.default_config["threads"]
        vector_width = VECTOR_ACCESS_BYTES // self.dtype.itemsize
        panel_width = threads * vector_width
        register_threads = threads // 2
        long_row = register_threads * 32 < self.D
        register_width = 8 if long_row else vector_width // 2
        register_tile = register_threads * register_width
        if (
            self.config == self.default_config
            and not self._tune_requested
            and 2 * register_tile <= self.D <= register_threads * 64
            and self.D % register_width == 0
            and (long_row or (self.dtype.itemsize == 2 and self.D % register_tile == 0))
            and (not self.affine or self.spatial_size % register_width == 0)
            and rows.data_ptr() % (register_width * self.dtype.itemsize) == 0
        ):
            program = self.program(
                self._compile_register, rows.shape[0], register_threads, register_width
            )
            if not self.affine:
                weight = bias = rows.view(-1)[:1]
            return program(rows, weight, bias).reshape(original_shape)
        if (
            panel_width < self.D <= threads * 32
            and self.D % panel_width != 0
            and self.D % vector_width == 0
            and rows.storage_offset() % vector_width == 0
        ):
            program = self.program(self._compile_held, rows.shape[0], x.device.index)
            if not self.affine:
                weight = bias = rows.view(-1)[:1]
            return program(rows, weight, bias).reshape(original_shape)
        per_thread = align_up(self.D, ALIGNMENT) // threads
        strided = self._row_bytes > self.build_target.smem_budget
        stats_path = strided or (self.affine and per_thread > 64)
        if self.affine or stats_path:
            if weight is None:
                weight = torch.ones(self.channels, device=x.device, dtype=x.dtype)
            if bias is None:
                bias = torch.zeros(self.channels, device=x.device, dtype=x.dtype)
        program = self.program(self._compile, rows.shape[0], x.device.index, stats_path)
        if stats_path:
            stats, affine = program
            mean, rstd = stats(rows)
            y = affine(rows, mean, rstd, weight, bias)
        else:
            normalize, fused = program
            if not self.affine:
                y = normalize(rows, rows.new_empty(1), rows.new_empty(1))
            else:
                y = fused(rows, weight, bias)
        return y.reshape(original_shape)

    @property
    def _row_bytes(self) -> int:
        return align_up(self.D, ALIGNMENT) * self.dtype.itemsize

    def _compile_register(self, _cfg: dict, rows: int, threads: int, width: int):
        return _register_group_norm.compile(
            rows,
            self.channels,
            self.num_groups,
            self.spatial_size,
            self.eps,
            self.dtype_str,
            self.affine,
            threads,
            width,
        )

    def _compile_held(self, cfg: dict, rows: int, _device_index: int):
        return _held_row_kernel(
            rows,
            self.channels,
            self.num_groups,
            self.spatial_size,
            self.eps,
            self.dtype_str,
            self.affine,
            cfg["threads"],
            VECTOR_ACCESS_BYTES // self.dtype.itemsize,
        )

    def _compile(self, cfg: dict, m: int, device_index: int, stats_path: bool):
        if stats_path:
            stats = _tiled_stats_kernel(m, self.D, self.eps, self.dtype_str, 256)
            affine = _stats_affine_kernel(
                m,
                self.D,
                self.channels,
                self.channels_per_group,
                self.spatial_size,
                self.dtype_str,
            )
            self.kernel = stats
            if self._tune_target is None:
                self._tune_target = (stats, cfg)
            return stats, affine
        threads = cfg["threads"]
        kernel = _layer_norm_kernel(
            m,
            self.D,
            self.eps,
            self.dtype_str,
            False,
            False,
            self.build_target.sm_count,
        )
        normalize = kernel(cfg["block_m"], threads)
        fused = (
            _fused_row_kernel(
                m,
                self.D,
                self.channels,
                self.channels_per_group,
                self.spatial_size,
                self.eps,
                self.dtype_str,
                threads,
            )
            if self.affine
            else None
        )
        self.kernel = kernel
        if self._tune_target is None:
            self._tune_target = (kernel, cfg)
        return normalize, fused


class GroupNormKernel(_MusaGroupNorm):
    affine = True

    @classmethod
    def refusal(cls, call: GroupNormCall) -> "str | None":
        if not call.passes_affine:
            return "requires the affine weight and bias"
        return None


class GroupNormNoAffineKernel(_MusaGroupNorm):
    affine = False

    @classmethod
    def refusal(cls, call: GroupNormCall) -> "str | None":
        if call.passes_affine:
            return "serves a call without the affine weight and bias"
        return None
