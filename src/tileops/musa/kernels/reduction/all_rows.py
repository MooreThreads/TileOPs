"""MUSA row-wise boolean All reduction with warp-local short-circuiting."""

import tilelang
import tilelang.language as T

from tileops._kernels.constants import VECTOR_ACCESS_BYTES, WARP_LANES

_WARPS_PER_BLOCK = 4
_PACK = 4
_VECTOR = VECTOR_ACCESS_BYTES // _PACK
_PANEL = WARP_LANES * _VECTOR


@tilelang.jit(out_idx=[1], target="musa")
def all_packed_rows(rows, words):
    panels = (words + _PANEL - 1) // _PANEL

    @T.prim_func
    def main(x: T.Tensor((1, rows, words), "uint32"), out: T.Tensor((rows,), "int8")):
        with T.Kernel(
            (rows + _WARPS_PER_BLOCK - 1) // _WARPS_PER_BLOCK, threads=_WARPS_PER_BLOCK * WARP_LANES
        ) as block:
            thread = T.get_thread_binding()
            row = block * _WARPS_PER_BLOCK + thread // WARP_LANES
            lane = thread % WARP_LANES
            held = T.alloc_local((_VECTOR,), "uint32")
            panel = T.alloc_var("int32", 0)
            failed = T.alloc_var("uint32", 0)
            if row < rows:
                while panel < panels and failed == 0:
                    start = panel * _PANEL + lane * _VECTOR
                    zero = T.alloc_var("uint32", 0)
                    if words % _PANEL == 0 or start < words:
                        for word in T.vectorized(_VECTOR):
                            held[word] = x[0, row, start + word]
                        for word in T.unroll(_VECTOR):
                            value = held[word]
                            zero |= (
                                (value - T.uint32(0x01010101))
                                & (value ^ T.uint32(0xFFFFFFFF))
                                & T.uint32(0x80808080)
                            )
                    failed = T.cast(T.ballot(zero != 0), "uint32")
                    panel += 1
                if lane == 0:
                    out[row] = T.cast(failed == 0, "int8")

    return main


def all_packed_rows_compile(original):
    def compile_(self, config, *read):
        unit_dtype, _, words, _, pack, vector, _, _ = read
        if (
            self.dtype_str == "bool"
            and (unit_dtype, pack, vector) == ("uint32", _PACK, _VECTOR)
            and words > _PANEL
            and _WARPS_PER_BLOCK * self.build_target.sm_count <= self.M
        ):
            return all_packed_rows.compile(self.M, words)
        return original(self, config, *read)

    return compile_
