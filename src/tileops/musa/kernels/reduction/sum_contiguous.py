import tilelang
import tilelang.language as T

from tileops._kernels.constants import VECTOR_ACCESS_BYTES, WARP_LANES, WARP_SHUFFLE_STAGES
from tileops._kernels.kernel_base import CompiledProgram

_WARPS = 16
_THREADS = _WARPS * WARP_LANES
_VECTOR_ITEMS = VECTOR_ACCESS_BYTES // 4
_TILE = _THREADS * _VECTOR_ITEMS
_WARP_FOLD_STAGES = _WARPS.bit_length() - 1


@tilelang.jit(out_idx=[1], target="musa", compile_flags=["-O3"])
def _sum_row_tiles(rows, cols):
    """Scan each contiguous FP32 row with one CTA and 16-byte lane vectors."""
    full, tail = divmod(cols, _TILE)

    @T.prim_func
    def main(x: T.Tensor((rows, cols), "float32"), out: T.Tensor((rows,), "float32")):
        with T.Kernel(rows, threads=_THREADS) as row:
            lane = T.get_thread_binding()
            values = T.alloc_local((_VECTOR_ITEMS,), "float32")
            acc = T.alloc_local((_VECTOR_ITEMS,), "float32")
            shared = T.alloc_shared((_WARPS,), "float32")
            T.fill(acc, 0)
            for tile in T.unroll(full):
                for item in T.vectorized(_VECTOR_ITEMS):
                    values[item] = x[row, tile * _TILE + lane * _VECTOR_ITEMS + item]
                for item in T.unroll(_VECTOR_ITEMS):
                    acc[item] += values[item]
            if lane * _VECTOR_ITEMS < tail:
                for item in T.vectorized(_VECTOR_ITEMS):
                    values[item] = x[row, full * _TILE + lane * _VECTOR_ITEMS + item]
                for item in T.unroll(_VECTOR_ITEMS):
                    acc[item] += values[item]
            total = T.alloc_var("float32", 0)
            for item in T.unroll(_VECTOR_ITEMS):
                total += acc[item]
            for stage in T.unroll(WARP_SHUFFLE_STAGES):
                total += T.shfl_xor(total, (WARP_LANES // 2) >> stage, width=WARP_LANES)
            if lane % WARP_LANES == 0:
                shared[lane // WARP_LANES] = total
            T.sync_threads()
            if lane < WARP_LANES:
                total = shared[lane % _WARPS]
                for stage in T.unroll(_WARP_FOLD_STAGES):
                    total += T.shfl_xor(total, (_WARPS // 2) >> stage, width=WARP_LANES)
                if lane == 0:
                    out[row] = total

    return main


def sum_contiguous_compile(original, reduces_contiguous_suffix):
    """Use narrower CTAs when a wide row still has four to eight vectors per lane."""

    def compile_(self, config):
        vectors_per_lane = (self.N + _TILE - 1) // _TILE
        if (
            self.dtype_str != "float32"
            or self.out_dtype_str != "float32"
            or config["threads"] <= _THREADS
            or not reduces_contiguous_suffix(self.call)
            or not 4 <= vectors_per_lane <= 8
        ):
            return original(self, config)

        program = CompiledProgram(_sum_row_tiles(self.M, self.N))

        def run(rows):
            if rows.data_ptr() % VECTOR_ACCESS_BYTES:
                return self.program(original.__get__(self))(rows)
            return program(rows)

        return run

    return compile_
