import tilelang
import tilelang.language as T

from tileops._kernels.constants import VECTOR_ACCESS_BYTES, WARP_LANES, WARP_SHUFFLE_STAGES
from tileops._kernels.kernel_base import CompiledProgram

_VECTOR_ITEMS = VECTOR_ACCESS_BYTES // 4
_LANES = 8 * WARP_LANES
_WARPS = _LANES // WARP_LANES
_FOLD_STAGES = _WARPS.bit_length() - 1
_ROWS_PER_BLOCK = 2
_TILE = _LANES * _VECTOR_ITEMS


@tilelang.jit(out_idx=[1], target="musa", compile_flags=["-O3"])
def _mean_rows(rows, cols):
    groups, tail = divmod(cols, _TILE)

    @T.prim_func
    def main(source: T.Tensor((rows, cols), "float32"), out: T.Tensor((rows,), "float32")):
        with T.Kernel(T.ceildiv(rows, _ROWS_PER_BLOCK), threads=_LANES * _ROWS_PER_BLOCK) as block:
            thread = T.get_thread_binding()
            local_row = thread // _LANES
            lane = thread % _LANES
            row = block * _ROWS_PER_BLOCK + local_row
            active = rows % _ROWS_PER_BLOCK == 0 or row < rows
            values = T.alloc_local((_VECTOR_ITEMS,), "float32")
            acc = T.alloc_local((_VECTOR_ITEMS,), "float32")
            shared = T.alloc_shared((_ROWS_PER_BLOCK, _WARPS), "float32")
            T.fill(acc, 0)
            if active:
                for group in T.unroll(groups):
                    for element in T.vectorized(_VECTOR_ITEMS):
                        values[element] = source[
                            row, group * _TILE + lane * _VECTOR_ITEMS + element
                        ]
                    for element in T.unroll(_VECTOR_ITEMS):
                        acc[element] += values[element]
            if tail and active and lane * _VECTOR_ITEMS < tail:
                for element in T.vectorized(_VECTOR_ITEMS):
                    values[element] = source[row, groups * _TILE + lane * _VECTOR_ITEMS + element]
                for element in T.unroll(_VECTOR_ITEMS):
                    acc[element] += values[element]
            total = T.alloc_local((1,), "float32")
            total[0] = (acc[0] + acc[1]) + (acc[2] + acc[3])
            for stage in T.unroll(WARP_SHUFFLE_STAGES):
                total[0] += T.shfl_xor(total[0], (WARP_LANES // 2) >> stage, width=WARP_LANES)
            if lane % WARP_LANES == 0:
                shared[local_row, lane // WARP_LANES] = total[0]
            T.sync_threads()
            if lane < WARP_LANES:
                total[0] = shared[local_row, lane % _WARPS]
                for stage in T.unroll(_FOLD_STAGES):
                    total[0] += T.shfl_xor(total[0], (_WARPS // 2) >> stage, width=WARP_LANES)
                if active and lane == 0:
                    out[row] = total[0] * (1.0 / cols)

    return main


def mean_contiguous_compile(original, reduces_contiguous_suffix):
    """Narrow a wide FP32 block into two rows that fit the register streaming window."""

    def compile_(self, config):
        vectors_per_lane = (self.N + _TILE - 1) // _TILE
        if (
            self.dtype_str != "float32"
            or self.out_dtype_str != "float32"
            or config["threads"] <= _LANES * _ROWS_PER_BLOCK
            or not reduces_contiguous_suffix(self.call)
            or vectors_per_lane > self._UNROLL
        ):
            return original(self, config)

        program = CompiledProgram(_mean_rows(self.M, self.N))

        def run(rows):
            if rows.data_ptr() % VECTOR_ACCESS_BYTES:
                return self.program(original.__get__(self))(rows)
            return program(rows)

        return run

    return compile_
