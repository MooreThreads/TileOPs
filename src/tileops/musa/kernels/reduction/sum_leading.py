import tilelang
import tilelang.language as T

from tileops._kernels.constants import VECTOR_ACCESS_BYTES, WARP_LANES
from tileops._kernels.kernel_base import CompiledProgram

_COLUMN_TILE = WARP_LANES
_VECTOR_ITEMS = VECTOR_ACCESS_BYTES // 2
_ROW_TILE = 128
_PANELS = 4
_ROW_STRIPE = _ROW_TILE * _PANELS


@tilelang.jit(out_idx=[1], target="musa", compile_flags=["-O3"])
def _sum_leading(rows, columns, dtype, out_dtype, column_tile):
    """Accumulate vector columns privately and stage one subtotal per warp and column."""
    column_lanes = column_tile // _VECTOR_ITEMS
    row_lanes = WARP_LANES // column_lanes
    warps = _ROW_TILE // row_lanes
    exchanges = row_lanes.bit_length() - 1

    @T.prim_func
    def main(x: T.Tensor((rows, columns), dtype), out: T.Tensor((columns,), out_dtype)):
        with T.Kernel(columns // column_tile, threads=warps * WARP_LANES) as block:
            tid = T.get_thread_binding()
            row = tid // column_lanes
            col = tid % column_lanes * _VECTOR_ITEMS
            partials = T.alloc_shared((warps, column_tile), "float32")
            values = T.alloc_local((_PANELS, _VECTOR_ITEMS), dtype)
            accum = T.alloc_local((_VECTOR_ITEMS,), "float32")
            T.fill(accum, 0)
            for tile in T.serial(rows // _ROW_STRIPE):
                for panel in T.unroll(_PANELS):
                    for item in T.vectorized(_VECTOR_ITEMS):
                        values[panel, item] = x[
                            (tile * _PANELS + panel) * _ROW_TILE + row,
                            block * column_tile + col + item,
                        ]
                for item in T.unroll(_VECTOR_ITEMS):
                    low = T.cast(values[0, item], "float32") + T.cast(values[1, item], "float32")
                    high = T.cast(values[2, item], "float32") + T.cast(values[3, item], "float32")
                    accum[item] += low + high
            owned = T.alloc_var("float32", 0)
            for item in T.unroll(_VECTOR_ITEMS):
                local = T.alloc_var("float32", accum[item])
                for exchange in T.unroll(exchanges):
                    local += T.shfl_xor(local, column_lanes << exchange)
                owned = T.if_then_else(row % row_lanes == item, local, owned)
            if row % row_lanes < _VECTOR_ITEMS:
                partials[tid // WARP_LANES, col + row % row_lanes] = owned
            T.sync_threads()
            if tid < column_tile:
                total = T.alloc_var("float32", 0)
                for warp in T.unroll(warps):
                    total += partials[warp, tid]
                out[block * column_tile + tid] = T.cast(total, out_dtype)

    return main


def sum_leading_launcher(original):
    """Replace a split reduction when whole, aligned column tiles fill the device."""

    def launcher(self, config):
        column_tiles = self.M // _COLUMN_TILE
        if (
            self.dtype_str not in ("float16", "bfloat16")
            or self._splits <= 1
            or self.N % _ROW_STRIPE
            or self.M % _COLUMN_TILE
            or column_tiles < 2 * self.call.sm_count
        ):
            return original(self, config)

        column_tile = _COLUMN_TILE // 2 if column_tiles < 3 * self.call.sm_count else _COLUMN_TILE
        program = CompiledProgram(
            _sum_leading(self.N, self.M, self.dtype_str, self.out_dtype_str, column_tile)
        )

        def run(flat):
            if flat.data_ptr() % VECTOR_ACCESS_BYTES:
                return self.program(original.__get__(self))(flat)
            return program(flat)

        return run

    return launcher
