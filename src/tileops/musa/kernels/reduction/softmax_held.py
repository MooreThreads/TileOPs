"""Register-held rows and segmented normalization for MUSA softmax."""

import tilelang
import tilelang.language as T
import torch

from tileops._csrc import csrc_include
from tileops._kernels.constants import VECTOR_ACCESS_BYTES, WARP_LANES, WARP_SHUFFLE_STAGES
from tileops._kernels.kernel_base import CompiledProgram
from tileops._kernels.reduction._primitives import (
    FRAGMENT_ELEMS_PER_THREAD,
    exp_shifted,
    exp_shifted_scaled,
)
from tileops.manifest.primitives import ceil_div

_SPLIT_THREADS = 8 * WARP_LANES


@tilelang.jit(out_idx=[1], target="musa", compile_flags=csrc_include("approx_math.h"))
def held_softmax(rows, cols, dtype, out_dtype, lanes, rows_per_cta, vector, log_softmax=False):
    live_panels = cols // (lanes * vector)
    panels = 1 << (live_panels - 1).bit_length()
    warp_count = lanes // 32
    warp_steps = min(lanes, 32).bit_length() - 1
    cross_steps = max(1, warp_count).bit_length() - 1

    @T.prim_func
    def main(source: T.Tensor((rows, cols), dtype), output: T.Tensor((rows, cols), out_dtype)):
        with T.Kernel(rows // rows_per_cta, threads=lanes * rows_per_cta) as block:
            thread = T.get_thread_binding()
            group = thread // lanes
            row = block * rows_per_cta + group
            row_lane = thread % lanes
            lane = row_lane % 32
            values = T.alloc_local((panels, vector), dtype)
            exp_values = T.alloc_local((panels, vector), "float32")
            output_values = T.alloc_local((vector,), out_dtype)
            maxima = T.alloc_local((vector,), "float32")
            sums = T.alloc_local((vector,), "float32")
            peak = T.alloc_var("float32")
            total = T.alloc_var("float32")
            scratch = T.alloc_shared((2, rows_per_cta, max(1, warp_count)), "float32")

            for panel in T.unroll(panels):
                col = (panel * lanes + row_lane) * vector
                if panel < live_panels:
                    for item in T.vectorized(vector):
                        values[panel, item] = source[row, col + item]
                else:
                    for item in T.unroll(vector):
                        values[panel, item] = T.cast(float("-inf"), dtype)
            for item in T.unroll(vector):
                maxima[item] = T.cast(values[0, item], "float32")
                sums[item] = 0.0
            for panel in T.unroll(1, panels):
                for item in T.unroll(vector):
                    maxima[item] = T.max(maxima[item], T.cast(values[panel, item], "float32"))
            peak = maxima[0]
            for item in T.unroll(1, vector):
                peak = T.max(peak, maxima[item])
            for step in T.unroll(warp_steps):
                peak = T.max(peak, T.shfl_xor(peak, T.int32(min(lanes, 32) // 2) >> step))
            if warp_count > 1:
                if lane == 0:
                    scratch[0, group, row_lane // 32] = peak
                T.sync_threads()
                peak = scratch[0, group, lane % warp_count]
                for step in T.unroll(cross_steps):
                    peak = T.max(peak, T.shfl_xor(peak, T.int32(1) << step))

            for panel in T.unroll(panels):
                for item in T.unroll(vector):
                    if log_softmax:
                        exp_values[panel, item] = T.cast(values[panel, item], "float32") - peak
                        sums[item] += exp_shifted(exp_values[panel, item], 0.0)
                    elif out_dtype == "float32":
                        exp_values[panel, item] = exp_shifted_scaled(
                            T.cast(values[panel, item], "float32"), peak
                        )
                        sums[item] += exp_values[panel, item]
                    else:
                        exp_values[panel, item] = exp_shifted(
                            T.cast(values[panel, item], "float32"), peak
                        )
                        sums[item] += exp_values[panel, item]
            total = sums[0]
            for item in T.unroll(1, vector):
                total += sums[item]
            for step in T.unroll(warp_steps):
                total += T.shfl_xor(total, T.int32(min(lanes, 32) // 2) >> step)
            if warp_count > 1:
                if lane == 0:
                    scratch[1, group, row_lane // 32] = total
                T.sync_threads()
                total = scratch[1, group, lane % warp_count]
                for step in T.unroll(cross_steps):
                    total += T.shfl_xor(total, T.int32(1) << step)
            normalizer = T.log(total) if log_softmax else 1.0 / total

            for panel in T.unroll(panels):
                col = (panel * lanes + row_lane) * vector
                if panel < live_panels:
                    for item in T.unroll(vector):
                        if log_softmax:
                            output_values[item] = T.cast(
                                exp_values[panel, item] - normalizer, out_dtype
                            )
                        else:
                            output_values[item] = T.cast(
                                exp_values[panel, item] * normalizer, out_dtype
                            )
                    for item in T.vectorized(vector):
                        output[row, col + item] = output_values[item]

    return main


@tilelang.jit(out_idx=[1], target="musa", compile_flags=csrc_include("approx_math.h"))
def segment_stats(rows, cols, threads, log_softmax=False):
    vector = VECTOR_ACCESS_BYTES // torch.bfloat16.itemsize
    width = threads * vector
    segments = ceil_div(cols, width)
    warps = threads // WARP_LANES
    steps = warps.bit_length() - 1

    @T.prim_func
    def main(
        source: T.Tensor((rows, cols), "bfloat16"), stats: T.Tensor((rows, segments, 2), "float32")
    ):
        with T.Kernel(segments, rows, threads=threads) as (segment, row):
            thread = T.get_thread_binding()
            lane = thread % WARP_LANES
            col = (segment * threads + thread) * vector
            values = T.alloc_local((vector,), "bfloat16")
            peak = T.alloc_var("float32")
            total = T.alloc_var("float32")
            scratch = T.alloc_shared((2, warps), "float32")

            if col < cols:
                for item in T.vectorized(vector):
                    values[item] = source[row, col + item]
            else:
                for item in T.unroll(vector):
                    values[item] = T.cast(float("-inf"), "bfloat16")
            peak = float("-inf")
            for item in T.unroll(vector):
                peak = T.max(peak, T.cast(values[item], "float32"))
            for step in T.unroll(WARP_SHUFFLE_STAGES):
                peak = T.max(peak, T.shfl_xor(peak, T.int32(WARP_LANES // 2) >> step))
            if lane == 0:
                scratch[0, thread // WARP_LANES] = peak
            T.sync_threads()
            peak = scratch[0, lane % warps]
            for step in T.unroll(steps):
                peak = T.max(peak, T.shfl_xor(peak, T.int32(1) << step))

            center = T.if_then_else(peak == float("-inf"), 0.0, peak)
            total = 0.0
            for item in T.unroll(vector):
                if log_softmax:
                    total += exp_shifted(T.cast(values[item], "float32"), center)
                else:
                    total += exp_shifted_scaled(T.cast(values[item], "float32"), center)
            for step in T.unroll(WARP_SHUFFLE_STAGES):
                total += T.shfl_xor(total, T.int32(WARP_LANES // 2) >> step)
            if lane == 0:
                scratch[1, thread // WARP_LANES] = total
            T.sync_threads()
            total = scratch[1, lane % warps]
            for step in T.unroll(steps):
                total += T.shfl_xor(total, T.int32(1) << step)
            if thread == 0:
                stats[row, segment, 0] = peak
                stats[row, segment, 1] = total

    return main


@tilelang.jit(out_idx=[2], target="musa", compile_flags=csrc_include("approx_math.h"))
def segment_store(rows, cols, stats_threads, threads, log_softmax=False):
    vector = VECTOR_ACCESS_BYTES // torch.bfloat16.itemsize
    width = stats_threads * vector
    panels = width // (threads * vector)
    segments = ceil_div(cols, width)
    stat_groups = ceil_div(segments, WARP_LANES)

    @T.prim_func
    def main(
        source: T.Tensor((rows, cols), "bfloat16"),
        stats: T.Tensor((rows, segments, 2), "float32"),
        output: T.Tensor((rows, cols), "float32"),
    ):
        with T.Kernel(segments, rows, threads=threads) as (block, row):
            thread = T.get_thread_binding()
            lane = thread % WARP_LANES
            maxima = T.alloc_local((stat_groups,), "float32")
            sums = T.alloc_local((stat_groups,), "float32")
            values = T.alloc_local((vector,), "bfloat16")
            result = T.alloc_local((vector,), "float32")
            peak = T.alloc_var("float32")
            total = T.alloc_var("float32")

            peak = float("-inf")
            for group in T.unroll(stat_groups):
                index = group * WARP_LANES + lane
                maxima[group] = float("-inf")
                sums[group] = 0.0
                if index < segments:
                    maxima[group] = stats[row, index, 0]
                    sums[group] = stats[row, index, 1]
                peak = T.max(peak, maxima[group])
            for step in T.unroll(WARP_SHUFFLE_STAGES):
                peak = T.max(peak, T.shfl_xor(peak, T.int32(WARP_LANES // 2) >> step))
            total = 0.0
            for group in T.unroll(stat_groups):
                index = group * WARP_LANES + lane
                if index < segments:
                    total += sums[group] * exp_shifted(maxima[group], peak)
            for step in T.unroll(WARP_SHUFFLE_STAGES):
                total += T.shfl_xor(total, T.int32(WARP_LANES // 2) >> step)
            normalizer = T.log(total) if log_softmax else 1.0 / total

            for panel in T.unroll(panels):
                col = ((block * panels + panel) * threads + thread) * vector
                if col < cols:
                    for item in T.vectorized(vector):
                        values[item] = source[row, col + item]
                    for item in T.unroll(vector):
                        if log_softmax:
                            result[item] = T.cast(values[item], "float32") - peak - normalizer
                        else:
                            result[item] = (
                                exp_shifted_scaled(T.cast(values[item], "float32"), peak)
                                * normalizer
                            )
                    for part in T.unroll(2):
                        for item in T.vectorized(4):
                            output[row, col + part * 4 + item] = result[part * 4 + item]

    return main


def _compile_rows(_config, rows, cols, dtype, lanes, groups, vector):
    return held_softmax.compile(rows, cols, dtype, dtype, lanes, groups, vector)


def _compile_log_rows(_config, rows, cols, dtype, lanes, groups, vector):
    return held_softmax.compile(rows, cols, dtype, dtype, lanes, groups, vector, log_softmax=True)


def _rows_plan(call):
    """Prefer full vectors, a bounded per-lane fragment and several rows per CTA."""
    if call.arch != 31 or call.axis != len(call.shape) - 1 or call.dtype != call.out_dtype:
        return None
    vector = VECTOR_ACCESS_BYTES // call.dtype.itemsize
    if call.dtype == torch.float32:
        lanes, threads = 2 * WARP_LANES, 4 * WARP_LANES
    elif call.dtype in (torch.float16, torch.bfloat16):
        vectors = call.n // vector
        lanes = max(WARP_LANES // 2, min(WARP_LANES, vectors // 2), vectors // 4)
        threads = 8 * WARP_LANES
    else:
        return None
    if lanes > 2 * WARP_LANES or lanes & (lanes - 1):
        return None
    panels, tail = divmod(call.n, lanes * vector)
    groups = threads // lanes
    min_panels = 2 if call.dtype == torch.float32 else 1
    if (
        tail
        or not min_panels <= panels <= 4
        or panels & (panels - 1)
        or call.m % groups
        or call.m // groups < 4 * call.sm_count
    ):
        return None
    return lanes, groups, vector


def _log_rows_plan(call):
    """Keep full FP32 vectors in power-of-two local storage, with one CTA per row."""
    if (
        call.arch != 31
        or call.axis != len(call.shape) - 1
        or call.dtype != torch.float32
        or call.out_dtype != torch.float32
        or call.m < 2 * call.sm_count
    ):
        return None
    vector = VECTOR_ACCESS_BYTES // call.dtype.itemsize
    panels, tail = divmod(call.n, _SPLIT_THREADS * vector)
    held_vectors = 1 << (max(1, panels) - 1).bit_length()
    if tail or panels < 2 or 2 * held_vectors * vector > FRAGMENT_ELEMS_PER_THREAD:
        return None
    return _SPLIT_THREADS, 1, vector


def softmax_rows_forward(original):
    def forward(self, source):
        call = self.call
        is_log = call.op_kind == "log_softmax"
        plan = _log_rows_plan(call) if is_log else _rows_plan(call)
        if plan is None or source.data_ptr() % VECTOR_ACCESS_BYTES:
            return original(self, source)
        compile_rows = _compile_log_rows if is_log else _compile_rows
        program = self.program(compile_rows, call.m, call.n, self.dtype_str, *plan)
        return program(source.reshape(call.m, call.n)).reshape_as(source)

    return forward


def softmax_rows_compile(original):
    """Pad register tiles whose legacy 16-byte held load mislowers on MUSA."""

    def compile_(self, config):
        threads = config["threads"]
        vector = VECTOR_ACCESS_BYTES // self.dtype.itemsize
        panels, tail = divmod(self.N, threads * vector)
        if (
            self.call.arch == 31
            and config["block_m"] == 1
            and not tail
            and panels * vector <= FRAGMENT_ELEMS_PER_THREAD
            and panels & (panels - 1)
        ):
            return held_softmax.compile(
                self.M, self.N, self.dtype_str, self.out_dtype_str, threads, 1, vector
            )
        return original(self, config)

    return compile_


def softmax_split_launcher(original):
    def launcher(self, config):
        call = self.call
        if (
            call.arch != 31
            or call.axis != len(call.shape) - 1
            or call.dtype != torch.bfloat16
            or call.out_dtype != torch.float32
        ):
            return original(self, config)
        vector = VECTOR_ACCESS_BYTES // call.dtype.itemsize
        segments = ceil_div(call.n, _SPLIT_THREADS * vector)
        if (
            call.n % vector
            or not 2 <= segments <= 2 * WARP_LANES
            or call.m * segments < 2 * call.sm_count
        ):
            return original(self, config)
        mode = (True,) if call.op_kind == "log_softmax" else ()
        partial = CompiledProgram(segment_stats.compile(call.m, call.n, _SPLIT_THREADS, *mode))
        store_threads = _SPLIT_THREADS // (2 if mode else 1)
        write = CompiledProgram(
            segment_store.compile(call.m, call.n, _SPLIT_THREADS, store_threads, *mode)
        )

        def launch(rows):
            if rows.data_ptr() % VECTOR_ACCESS_BYTES:
                return self.program(original.__get__(self))(rows)
            return write(rows, partial(rows))

        return launch

    return launcher
