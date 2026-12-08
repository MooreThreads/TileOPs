import tilelang
import tilelang.language as T

from tileops._kernels.constants import VECTOR_ACCESS_BYTES, WARP_LANES
from tileops.musa.kernels.reduction.logical_reduce import (
    any_packed_rows_compile as _cta_rows_compile,
)

_WARPS_PER_BLOCK = 4
_PACK = 4
_VECTOR = VECTOR_ACCESS_BYTES // _PACK
_PANEL = WARP_LANES * _VECTOR


@tilelang.jit(out_idx=[1], target="musa")
def any_packed_rows(rows, words):
    panels = (words + _PANEL - 1) // _PANEL

    @T.prim_func
    def main(x: T.Tensor((1, rows, words), "uint32"), out: T.Tensor((rows,), "int8")):
        with T.Kernel(
            T.ceildiv(rows, _WARPS_PER_BLOCK), threads=_WARPS_PER_BLOCK * WARP_LANES
        ) as block:
            thread = T.get_thread_binding()
            lane = thread % WARP_LANES
            row = block * _WARPS_PER_BLOCK + thread // WARP_LANES
            held = T.alloc_local((_VECTOR,), "uint32")
            if row < rows:
                panel = T.alloc_var("int32", 0)
                settled = T.alloc_var("uint32", 0)
                while panel < panels and settled == 0:
                    start = panel * _PANEL + lane * _VECTOR
                    found = T.alloc_var("uint32", 0)
                    if start < words:
                        for word in T.vectorized(_VECTOR):
                            held[word] = x[0, row, start + word]
                        for word in T.unroll(_VECTOR):
                            found |= held[word]
                    settled = T.cast(T.ballot(found != 0), "uint32")
                    panel += 1
                if lane == 0:
                    out[row] = T.cast(settled != 0, "int8")

    return main


def any_packed_rows_compile(original):
    fallback = _cta_rows_compile(original)

    def compile_(self, config, *read):
        unit_dtype, _, words, _, pack, vector, _, _ = read
        if (
            self.dtype_str == "bool"
            and (unit_dtype, pack, vector) == ("uint32", _PACK, _VECTOR)
            and _PANEL < words <= WARP_LANES * _PANEL
            and _WARPS_PER_BLOCK * self.build_target.sm_count <= self.M
        ):
            return any_packed_rows.compile(self.M, words)
        return fallback(self, config, *read)

    return compile_
