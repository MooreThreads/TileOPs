import math

import tilelang
import tilelang.language as T

from tileops._kernels.constants import WARP_LANES, WARP_SHUFFLE_STAGES

_VECTOR = 8
_UNCHECKED = {tilelang.PassConfigKey.TL_DISABLE_SAFE_MEMORY_ACCESS: True}


@tilelang.jit(out_idx=[1, 2], pass_configs=_UNCHECKED, target="musa")
def _resident_var_mean(rows, cols, lanes, group, correction, dtype):
    return _resident_variance_tir(rows, cols, lanes, group, correction, dtype, True)


@tilelang.jit(out_idx=[1], pass_configs=_UNCHECKED, target="musa")
def _resident_var(rows, cols, lanes, group, correction, dtype):
    return _resident_variance_tir(rows, cols, lanes, group, correction, dtype, False)


def _resident_variance_tir(rows, cols, lanes, group, correction, dtype, with_mean):
    tile = lanes * _VECTOR
    panels = cols // tile
    warps = lanes // WARP_LANES
    cross_steps = warps.bit_length() - 1
    inv_count = 1.0 / cols
    inv_dof = 1.0 / (cols - correction)
    normalize = math.sqrt(inv_dof)

    @T.macro
    def reduce_row(total, scratch, lane, phase, local_row):
        for step in T.unroll(WARP_SHUFFLE_STAGES):
            total[0] += T.shfl_xor(total[0], T.int32(WARP_LANES // 2) >> step)
        if lane % WARP_LANES == 0:
            scratch[phase, local_row, lane // WARP_LANES] = total[0]
        T.sync_threads()
        total[0] = scratch[phase, local_row, lane % warps]
        for step in T.unroll(cross_steps):
            total[0] += T.shfl_xor(total[0], T.int32(1) << step)

    @T.macro
    def reduce_rows(source, variance, mean):
        with T.Kernel(rows // group, threads=group * lanes) as block:
            tid = T.get_thread_binding()
            local_row = tid // lanes
            lane = tid % lanes
            row = block * group + local_row
            scratch = T.alloc_shared((2, group, warps), T.float32)
            held = T.alloc_local((panels, _VECTOR), dtype)
            center = T.alloc_local((1,), T.float32)
            squares = T.alloc_local((1,), T.float32)
            center[0] = 0.0
            squares[0] = 0.0
            for panel in T.unroll(panels):
                for item in T.vectorized(_VECTOR):
                    held[panel, item] = source[row, panel * tile + lane * _VECTOR + item]
                for item in T.unroll(_VECTOR):
                    center[0] += T.cast(held[panel, item], T.float32) * inv_count
            reduce_row(center, scratch, lane, 0, local_row)
            for panel in T.unroll(panels):
                for item in T.unroll(_VECTOR):
                    delta = T.cast(held[panel, item], T.float32) - center[0]
                    if dtype == "bfloat16":
                        delta = delta * normalize
                    squares[0] += delta * delta
            reduce_row(squares, scratch, lane, 1, local_row)
            if lane == 0:
                if with_mean:
                    mean[row] = T.cast(center[0], dtype)
                if dtype == "bfloat16":
                    variance[row] = T.cast(squares[0], dtype)
                else:
                    variance[row] = T.cast(squares[0] * inv_dof, dtype)

    if with_mean:

        @T.prim_func
        def main(
            source: T.Tensor[(rows, cols), dtype],
            variance: T.Tensor[(rows,), dtype],
            mean: T.Tensor[(rows,), dtype],
        ):
            reduce_rows(source, variance, mean)
    else:

        @T.prim_func
        def main(source: T.Tensor[(rows, cols), dtype], variance: T.Tensor[(rows,), dtype]):
            reduce_rows(source, variance, variance)

    return main


def _row_plan(call):
    """Choose resident lane groups with exact power-of-two mean scaling."""
    count = call.n
    dof = count - call.correction
    if not count or count & (count - 1) or not 1 <= dof <= 2**126:
        return None
    lanes = count // (4 * _VECTOR)
    if call.m >= 2 * call.sm_count:
        lanes = min(256, max(2 * WARP_LANES, lanes))
        group = 2 if call.m % 2 == 0 and call.m >= 4 * call.sm_count else 1
    else:
        lanes = min(1024, lanes)
        group = 1
        if lanes < 256:
            return None
    vectors, tail = divmod(count, lanes * _VECTOR)
    return (lanes, group) if 2 <= vectors <= 8 and not tail else None


def variance_rows(original, contiguous_suffix, *, with_mean=False):
    builder = _resident_var_mean if with_mean else _resident_var

    def reduce_rows(self, source):
        if self.dtype_str in ("float16", "bfloat16") and contiguous_suffix(self.call):
            plan = _row_plan(self.call)
            if plan is not None and source.data_ptr() % 16 == 0:

                def compile_rows(config, lanes, group):
                    return builder.compile(
                        self.M, self.N, lanes, group, self.correction, self.dtype_str
                    )

                result = self.program(compile_rows, *plan)(source)
                return tuple(result) if with_mean else result
        return original(self, source)

    return reduce_rows
