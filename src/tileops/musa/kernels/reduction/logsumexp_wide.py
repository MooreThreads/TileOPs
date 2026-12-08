import tilelang
import tilelang.language as T

from tileops._kernels.constants import VECTOR_ACCESS_BYTES, WARP_LANES, WARP_SHUFFLE_STAGES
from tileops._kernels.kernel_base import CompiledProgram
from tileops._kernels.reduction._primitives import exp_shifted
from tileops._kernels.reduction.logsumexp import _logsumexp_split_fold_kernel

_SPLIT_THREADS = 4 * WARP_LANES
_VECTORS_PER_SPLIT_LANE = 4
_MAX_FOLD_ROUNDS = 4


def _held_stats(cols, dtype, threads, vec, span):
    warps = threads // WARP_LANES
    cross_steps = warps.bit_length() - 1
    stride = threads * vec
    groups = (span + stride - 1) // stride
    segments = (cols + span - 1) // span

    @T.macro
    def stats(x, peak, total, row, lane, segment, scratch):
        values = T.alloc_local((groups * vec,), dtype)
        sums = T.alloc_local((vec,), "float32")
        for group in T.unroll(groups):
            offset = (group * threads + lane) * vec
            col = segment * span + offset
            if (span % stride == 0 or offset < span) and (cols % span == 0 or col < cols):
                for item in T.vectorized(vec):
                    values[group * vec + item] = x[row, col + item]
            else:
                for item in T.unroll(vec):
                    values[group * vec + item] = -T.infinity(dtype)

        peak[0] = T.cast(values[0], "float32")
        for item in T.unroll(1, groups * vec):
            peak[0] = T.max(peak[0], T.cast(values[item], "float32"))
        for hop in T.unroll(WARP_SHUFFLE_STAGES):
            peak[0] = T.max(peak[0], T.shfl_xor(peak[0], T.int32(WARP_LANES // 2) >> hop))
        if warps > 1:
            if lane % WARP_LANES == 0:
                scratch[0, lane // WARP_LANES] = peak[0]
            T.sync_threads()
            peak[0] = scratch[0, lane % warps]
            for hop in T.unroll(cross_steps):
                peak[0] = T.max(peak[0], T.shfl_xor(peak[0], T.int32(1) << hop))
        shift = T.if_then_else(T.abs(peak[0]) == T.infinity("float32"), 0.0, peak[0])

        for item in T.unroll(vec):
            sums[item] = exp_shifted(T.cast(values[item], "float32"), shift)
        for group in T.unroll(1, groups):
            for item in T.unroll(vec):
                sums[item] += exp_shifted(T.cast(values[group * vec + item], "float32"), shift)
        total[0] = sums[0]
        for item in T.unroll(1, vec):
            total[0] += sums[item]
        for hop in T.unroll(WARP_SHUFFLE_STAGES):
            total[0] += T.shfl_xor(total[0], T.int32(WARP_LANES // 2) >> hop)
        if warps > 1:
            if lane % WARP_LANES == 0:
                scratch[1, lane // WARP_LANES] = total[0]
            T.sync_threads()
            if lane == 0:
                total[0] = scratch[1, 0]
                for warp in T.unroll(1, warps):
                    total[0] += scratch[1, warp]

    return stats, warps, segments


@tilelang.jit(out_idx=[1], target="musa")
def held_long_rows(rows, cols, dtype, threads, vec):
    stats, warps, _ = _held_stats(cols, dtype, threads, vec, cols)

    @T.prim_func
    def main(x: T.Tensor[(rows, cols), dtype], y: T.Tensor[(rows,), dtype]):
        with T.Kernel(rows, threads=threads) as row:
            lane = T.get_thread_binding()
            peak = T.alloc_local((1,), "float32")
            total = T.alloc_local((1,), "float32")
            scratch = T.alloc_shared((2, warps), "float32")
            stats(x, peak, total, row, lane, 0, scratch)
            if lane == 0:
                shift = T.if_then_else(T.abs(peak[0]) == T.infinity("float32"), 0.0, peak[0])
                y[row] = T.cast(shift + T.log(total[0]), dtype)

    return main


@tilelang.jit(out_idx=[1, 2], target="musa")
def held_long_partials(rows, cols, dtype, threads, vec, span):
    stats, warps, segments = _held_stats(cols, dtype, threads, vec, span)

    @T.prim_func
    def main(
        x: T.Tensor[(rows, cols), dtype],
        part_max: T.Tensor((rows * segments,), "float32"),
        part_sum: T.Tensor((rows * segments,), "float32"),
    ):
        with T.Kernel(segments, rows, threads=threads) as (segment, row):
            lane = T.get_thread_binding()
            peak = T.alloc_local((1,), "float32")
            total = T.alloc_local((1,), "float32")
            scratch = T.alloc_shared((2, warps), "float32")
            stats(x, peak, total, row, lane, segment, scratch)
            if lane == 0:
                part_max[row * segments + segment] = peak[0]
                part_sum[row * segments + segment] = total[0]

    return main


def _aligned_vector_launch(build, vec):
    vectorized = CompiledProgram(build(vec))

    def launch(x):
        if x.data_ptr() % VECTOR_ACCESS_BYTES:
            return build(1)(x)
        return vectorized(x)

    return launch


def wide_row_launcher(call, dtype, *, streaming):
    """Keep at most 32 values per thread and let a filled CTA grid stream rows."""
    if dtype != "bfloat16":
        return None
    vec = VECTOR_ACCESS_BYTES // call.dtype.itemsize
    if call.n % vec:
        return None
    if streaming:
        threads_limit, groups = 1024, 4
    else:
        threads_limit, groups = 8 * WARP_LANES, 2
        if call.m < 8 * call.sm_count:
            return None
    vectors = call.n // vec
    threads = 1 << ((vectors - 1) // groups).bit_length()
    if threads > threads_limit:
        return None
    threads = max(threads, WARP_LANES)
    return _aligned_vector_launch(
        lambda width: held_long_rows.compile(call.m, call.n, dtype, threads, width), vec
    )


def wide_split_launcher(call, dtype):
    """Use single-read segments on a filled split grid and bound the fold's work."""
    if dtype != "float32":
        return None
    vec = VECTOR_ACCESS_BYTES // call.dtype.itemsize
    span = _SPLIT_THREADS * vec * _VECTORS_PER_SPLIT_LANE
    segments = (call.n + span - 1) // span
    if (
        call.n % vec
        or segments > _MAX_FOLD_ROUNDS * WARP_LANES
        or segments * call.m < 2 * call.sm_count
    ):
        return None
    partials = _aligned_vector_launch(
        lambda width: held_long_partials.compile(
            call.m, call.n, dtype, _SPLIT_THREADS, width, span
        ),
        vec,
    )
    fold = CompiledProgram(_logsumexp_split_fold_kernel(call.m, call.n, dtype, span)())
    return lambda x: fold(*partials(x))
