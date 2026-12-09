import functools

import tilelang
import tilelang.language as T

from tileops._kernels.build_target import target_cache
from tileops._kernels.constants import VECTOR_ACCESS_BYTES, WARP_LANES
from tileops._kernels.norm._config import select_row_config_by_width
from tileops._kernels.norm.layer_norm import LayerNormKernel as _LayerNormKernel
from tileops._kernels.tiling import ALIGNMENT, align_up
from tileops.musa.kernels.norm._base import MusaNormKernel

_VECTOR_THREADS = 8 * WARP_LANES
_WIDE_VECTOR_THREADS = 2 * _VECTOR_THREADS
_PREFETCH_THREADS = 4 * WARP_LANES
_VECTOR_ELEMS = VECTOR_ACCESS_BYTES // 2
_MAX_ROW_VECTORS_PER_LANE = 8
_MAX_PREFETCH_VECTORS_PER_LANE = 4


def _fits_vector_row(cols, dtype):
    """Bound register use for rows wide enough to need the shared-memory walk."""
    return (
        dtype in ("float16", "bfloat16")
        and cols % (_VECTOR_THREADS * _VECTOR_ELEMS) == 0
        and cols // (_VECTOR_THREADS // 2) >= 64
        and cols // (_VECTOR_THREADS * _VECTOR_ELEMS) <= _MAX_ROW_VECTORS_PER_LANE
    )


def _fits_prefetched_row(cols, dtype):
    """Budget narrow registers for x and both affine vectors before reduction."""
    panel = _PREFETCH_THREADS * _VECTOR_ELEMS
    return (
        dtype in ("float16", "bfloat16")
        and cols % panel == 0
        and cols // panel <= _MAX_PREFETCH_VECTORS_PER_LANE
    )


def _fits_wide_vector_row(cols, dtype):
    """Spread register-heavy rows across more warps without a partial vector."""
    panel = _VECTOR_THREADS * _VECTOR_ELEMS
    return (
        _fits_vector_row(cols, dtype)
        and cols // panel > _MAX_ROW_VECTORS_PER_LANE // 2
        and cols % (_WIDE_VECTOR_THREADS * _VECTOR_ELEMS) == 0
    )


def _vector_row_program(M, N, eps, dtype, has_weight, has_bias, threads, preload):
    """Keep the input in narrow registers; share only the FP32 warp statistics."""
    vector = _VECTOR_ELEMS
    warps = threads // WARP_LANES
    warp_steps = WARP_LANES.bit_length() - 1
    cta_steps = warps.bit_length() - 1
    panels = N // (threads * vector)
    affine_panels = panels if preload else 1

    @T.macro
    def cta_sum(total, partials, stage, lane):
        for step in T.unroll(warp_steps):
            total[0] += T.shfl_xor(total[0], 1 << step)
        if lane % WARP_LANES == 0:
            partials[stage, lane // WARP_LANES] = total[0]
        T.sync_threads()
        total[0] = partials[stage, lane % warps]
        for step in T.unroll(cta_steps):
            total[0] += T.shfl_xor(total[0], 1 << step)

    @T.prim_func
    def main(
        x: T.Tensor[(M, N), dtype],
        weight: T.Tensor[(N if has_weight else 1,), dtype],
        bias: T.Tensor[(N if has_bias else 1,), dtype],
        y: T.Tensor[(M, N), dtype],
    ):
        with T.Kernel(M, threads=threads) as row:
            lane = T.get_thread_binding()
            held = T.alloc_local((panels * vector,), dtype)
            scale = T.alloc_local((affine_panels * vector,), dtype)
            shift = T.alloc_local((affine_panels * vector,), dtype)
            result = T.alloc_local((vector,), dtype)
            acc = T.alloc_local((vector,), "float32")
            total = T.alloc_local((1,), "float32")
            partials = T.alloc_shared((2, warps), "float32")

            for item in T.unroll(vector):
                acc[item] = 0.0
            for panel in T.unroll(panels):
                col = (panel * threads + lane) * vector
                for item in T.vectorized(vector):
                    held[panel * vector + item] = x[row, col + item]
                for item in T.vectorized(vector):
                    acc[item] += T.cast(held[panel * vector + item], "float32")
            total[0] = 0.0
            for item in T.unroll(vector):
                total[0] += acc[item]
            if preload:
                for panel in T.unroll(panels):
                    col = (panel * threads + lane) * vector
                    if has_weight:
                        for item in T.vectorized(vector):
                            scale[panel * vector + item] = weight[col + item]
                    if has_bias:
                        for item in T.vectorized(vector):
                            shift[panel * vector + item] = bias[col + item]
            cta_sum(total, partials, 0, lane)
            mean = total[0] * (1.0 / N)

            for item in T.unroll(vector):
                acc[item] = 0.0
            for panel in T.unroll(panels):
                for item in T.vectorized(vector):
                    delta = T.cast(held[panel * vector + item], "float32") - mean
                    acc[item] += delta * delta
            total[0] = 0.0
            for item in T.unroll(vector):
                total[0] += acc[item]
            cta_sum(total, partials, 1, lane)
            rstd = T.rsqrt(total[0] * (1.0 / N) + eps)

            for panel in T.unroll(panels):
                col = (panel * threads + lane) * vector
                if not preload and has_weight:
                    for item in T.vectorized(vector):
                        scale[item] = weight[col + item]
                if not preload and has_bias:
                    for item in T.vectorized(vector):
                        shift[item] = bias[col + item]
                for item in T.vectorized(vector):
                    affine_item = (panel * vector if preload else 0) + item
                    normal = (T.cast(held[panel * vector + item], "float32") - mean) * rstd
                    scaled = (
                        normal * T.cast(scale[affine_item], "float32") if has_weight else normal
                    )
                    shifted = scaled + T.cast(shift[affine_item], "float32") if has_bias else scaled
                    result[item] = T.cast(shifted, dtype)
                for item in T.vectorized(vector):
                    y[row, col + item] = result[item]

    return main


@functools.lru_cache(maxsize=32)
def _layer_norm_kernel(M, N, eps, dtype, has_weight, has_bias, sm_count):
    N_padded = align_up(N, ALIGNMENT)
    needs_pad = N_padded != N
    vector_row = sm_count < M and _fits_vector_row(N, dtype)
    prefetched_row = sm_count >= M and _fits_prefetched_row(N, dtype)

    @tilelang.jit(out_idx=[3])
    def _func(block_m, threads):
        if block_m == 1:
            if prefetched_row and threads == _PREFETCH_THREADS:
                return _vector_row_program(M, N, eps, dtype, has_weight, has_bias, threads, True)
            if vector_row and threads == _VECTOR_THREADS:
                return _vector_row_program(M, N, eps, dtype, has_weight, has_bias, threads, False)
        # A partial per thread trades the fp32 fragment's N/threads registers,
        # which cap the resident warps, for a serial walk of shared memory. Only
        # a grid that oversubscribes the device is paid back for the walk, and
        # only once a thread owns 64 elements: twice RMSNorm's, for two walks.
        # A tail row block runs past the end unless every index is guarded.
        row_guard = M % block_m != 0
        per_thread_partial = (
            -(-M // block_m) > sm_count
            # A thread count that does not divide the row truncates the walk.
            and N_padded % threads == 0
            and N_padded // threads >= 64
            # FIXME(staged-rollout): an odd walk is routed to the fragment path
            #
            # Broken invariant: the shared-memory walk serves every count it divides.
            # Why: TileLang generates an out-of-bounds shared read for some odd counts,
            #      95 elements a thread at 256 threads among them.
            # Cleanup: drop this clause once tile-ai/tilelang#3438 is fixed.
            and N_padded // threads % 2 == 0
        )

        def affine(normed, weight, bias, j):
            """*normed* scaled by the weight and shifted by the bias the call passed."""
            if has_weight:
                normed = normed * T.cast(weight[j], "float32")
            if has_bias:
                normed = normed + T.cast(bias[j], "float32")
            return normed

        @T.prim_func
        def main(
            x: T.Tensor[(M, N), dtype],
            weight: T.Tensor[(N if has_weight else 1,), dtype],
            bias: T.Tensor[(N if has_bias else 1,), dtype],
            y: T.Tensor[(M, N), dtype],
        ):
            with T.Kernel(T.ceildiv(M, block_m), threads=threads) as pid_m:
                # Only the strided walk needs shared memory: a thread can reach
                # another thread's shared slot and cannot reach its registers.
                if per_thread_partial:
                    shared_buf = T.alloc_shared((block_m, N_padded), dtype)
                x_local = T.alloc_fragment((block_m, N_padded), dtype)
                reduce_width = threads if per_thread_partial else N_padded
                x_f32 = T.alloc_fragment((block_m, reduce_width), "float32")
                acc = T.alloc_fragment((block_m,), "float32")
                mean_val = T.alloc_fragment((block_m,), "float32")
                rstd = T.alloc_fragment((block_m,), "float32")

                if per_thread_partial:
                    if needs_pad:
                        for i, j in T.Parallel(block_m, N_padded):
                            shared_buf[i, j] = T.if_then_else(
                                T.And(pid_m * block_m + i < M, j < N),
                                x[pid_m * block_m + i, j],
                                T.cast(0.0, dtype),
                            )
                    else:
                        T.copy(x[pid_m * block_m, 0], shared_buf)
                        T.sync_threads()

                    T.clear(x_f32)
                    for i, j in T.Parallel(block_m, threads):
                        for k in T.serial(N_padded // threads):
                            x_f32[i, j] += T.cast(shared_buf[i, k * threads + j], "float32")

                    T.reduce_sum(x_f32, acc, dim=1)
                    for i in T.Parallel(block_m):
                        mean_val[i] = acc[i] / float(N)

                    T.clear(x_f32)
                    for i, j in T.Parallel(block_m, threads):
                        for k in T.serial(N_padded // threads):
                            d = T.cast(shared_buf[i, k * threads + j], "float32") - mean_val[i]
                            x_f32[i, j] += T.if_then_else(k * threads + j < N, d * d, 0.0)

                    T.reduce_sum(x_f32, acc, dim=1)
                    for i in T.Parallel(block_m):
                        rstd[i] = T.rsqrt(acc[i] / float(N) + eps)

                    if not needs_pad:
                        T.copy(shared_buf, x_local)
                else:
                    # The fragment holds the row for the output pass while the
                    # fp32 copy below is reduced and overwritten.
                    if needs_pad:
                        for i, j in T.Parallel(block_m, N_padded):
                            x_local[i, j] = T.if_then_else(
                                T.And(pid_m * block_m + i < M, j < N),
                                x[pid_m * block_m + i, j],
                                T.cast(0.0, dtype),
                            )
                    elif row_guard:
                        for i, j in T.Parallel(block_m, N_padded):
                            x_local[i, j] = T.if_then_else(
                                pid_m * block_m + i < M,
                                x[pid_m * block_m + i, j],
                                T.cast(0.0, dtype),
                            )
                    else:
                        for i, j in T.Parallel(block_m, N_padded):
                            x_local[i, j] = x[pid_m * block_m + i, j]
                    for i, j in T.Parallel(block_m, N_padded):
                        x_f32[i, j] = T.cast(x_local[i, j], "float32")

                    T.reduce_sum(x_f32, acc, dim=1)
                    for i in T.Parallel(block_m):
                        mean_val[i] = acc[i] / float(N)

                    for i, j in T.Parallel(block_m, N_padded):
                        x_f32[i, j] = T.if_then_else(
                            j < N,
                            (x_f32[i, j] - mean_val[i]) * (x_f32[i, j] - mean_val[i]),
                            0.0,
                        )

                    T.reduce_sum(x_f32, acc, dim=1)
                    for i in T.Parallel(block_m):
                        rstd[i] = T.rsqrt(acc[i] / float(N) + eps)

                # A padded row under the partial walk is the one case the fragment
                # never received: its values are still only in shared memory.
                if needs_pad and per_thread_partial:
                    # Store only real columns.  Returning the natural shape
                    # avoids allocating and writing an M x N_padded output
                    # merely to slice it in the Op layer.
                    for i, j in T.Parallel(block_m, N_padded):
                        if T.And(pid_m * block_m + i < M, j < N):
                            y[pid_m * block_m + i, j] = affine(
                                (T.cast(shared_buf[i, j], "float32") - mean_val[i]) * rstd[i],
                                weight,
                                bias,
                                j,
                            )
                elif needs_pad:
                    for i, j in T.Parallel(block_m, N_padded):
                        if T.And(pid_m * block_m + i < M, j < N):
                            y[pid_m * block_m + i, j] = affine(
                                (T.cast(x_local[i, j], "float32") - mean_val[i]) * rstd[i],
                                weight,
                                bias,
                                j,
                            )
                else:
                    for i, j in T.Parallel(block_m, N_padded):
                        if (not row_guard) or pid_m * block_m + i < M:
                            y[pid_m * block_m + i, j] = T.cast(
                                affine(
                                    (T.cast(x_local[i, j], "float32") - mean_val[i]) * rstd[i],
                                    weight,
                                    bias,
                                    j,
                                ),
                                dtype,
                            )

        return main

    return _func


@target_cache(maxsize=32)
def _layer_norm_prefill_kernel(rows, cols, eps, dtype):
    @tilelang.jit(out_idx=[3])
    def launch(block_m, threads):
        assert block_m == 1
        return _vector_row_program(rows, cols, eps, dtype, True, True, threads, False)

    return launch


class LayerNormKernel(MusaNormKernel, _LayerNormKernel):
    # This implementation also owns the fragment rows served by CUDA held kernels.
    _held = None

    @classmethod
    def refusal(cls, call):
        """The MUSA program covers fragment rows as well as shared-memory rows."""
        return super(_LayerNormKernel, cls).refusal(call)

    @property
    def autotune_configs(self) -> list[dict]:
        """Keep the established MUSA config as a candidate alongside the launch seed."""
        config = select_row_config_by_width(self.N_padded, widths=(128, 256, 512))
        if _fits_vector_row(self.N, self.dtype_str) and config["threads"] != _VECTOR_THREADS:
            return [config, {"block_m": 1, "threads": _VECTOR_THREADS}]
        return [config]

    def forward(self, x, weight, bias):
        rows = x.numel() // self.N
        target = self.build_target
        wide_row = _fits_wide_vector_row(self.N, self.dtype_str)
        cfg = self.config
        tuned_wide_row = (
            wide_row
            and cfg["block_m"] == 1
            and cfg["threads"] in (_VECTOR_THREADS, _WIDE_VECTOR_THREADS)
        )
        if (
            target.arch != 31
            or rows < 2 * target.sm_count
            or not (wide_row or _fits_prefetched_row(self.N, self.dtype_str))
            or not (cfg == self.default_config or tuned_wide_row)
            or weight is None
            or bias is None
            or weight.dtype != self.dtype
            or bias.dtype != self.dtype
            or any(tensor.data_ptr() % VECTOR_ACCESS_BYTES for tensor in (x, weight, bias))
        ):
            return super().forward(x, weight, bias)

        self._require_devices(x=x, weight=weight, bias=bias)
        program = self.program(self._compile_prefill, rows)
        output = program(x.reshape(rows, self.N), weight.reshape(self.N), bias.reshape(self.N))
        return output.reshape(x.shape)

    def _compile_prefill(self, cfg: dict, rows: int):
        if cfg == self.default_config and _fits_wide_vector_row(self.N, self.dtype_str):
            cfg = {**cfg, "threads": _WIDE_VECTOR_THREADS}
        kernel = _layer_norm_prefill_kernel(rows, self.N, self.eps, self.dtype_str)
        program = kernel(cfg["block_m"], cfg["threads"])
        self.kernel = kernel
        if self._tune_target is None:
            self._tune_target = (kernel, cfg)
        return program

    def _compile(self, cfg: dict, m: int, has_weight: bool, has_bias: bool, device_index: int):
        sm_count = self.build_target.sm_count
        if cfg["threads"] is None:
            cfg = {**cfg, "threads": self._threads_for(m, sm_count)}
        kernel = _layer_norm_kernel(
            m, self.N, self.eps, self.dtype_str, has_weight, has_bias, sm_count
        )
        program = kernel(cfg["block_m"], cfg["threads"])
        self.kernel = kernel
        if self._tune_target is None:
            self._tune_target = (kernel, cfg)
        return program
