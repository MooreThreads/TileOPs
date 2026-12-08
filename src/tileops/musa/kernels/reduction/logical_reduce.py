import tilelang
import tilelang.language as T

from tileops._kernels.constants import WARP_LANES, WARP_SHUFFLE_STAGES
from tileops._kernels.kernel_base import CompiledProgram
from tileops._kernels.reduction._primitives import down_rows_splits
from tileops._kernels.reduction.logical_reduce import _fold_program
from tileops.musa.kernels.reduction.extrema import down_rows


def logical_edge_two_pass(self, _cfg, *read):
    lead, kept = self.lead, self.kept
    if self.op_kind == "count_nonzero":
        partial_dtype = "float32"
        kind, out_dtype = "sum", "int64"
    else:
        partial_dtype = "int8"
        kind, out_dtype = ("amax" if self.op_kind == "any" else "amin"), "int8"
    rows_pass = CompiledProgram(
        _fold_program(1, lead * kept, self.trail, self.op_kind, partial_dtype, None, *read)
    )
    columns_pass = down_rows(
        lead, kept, kind, partial_dtype, out_dtype, down_rows_splits(lead, kept)
    )

    def launch(units):
        return columns_pass(rows_pass(units).reshape(lead, kept))

    return launch


@tilelang.jit(out_idx=[1], target="musa")
def logical_reduce_edge_bool(planes, rows, words, require_all):
    threads, vector = 256, 4
    warps = threads // WARP_LANES
    tile = threads * vector
    tiles = (words + tile - 1) // tile

    @T.prim_func
    def main(x: T.Tensor((planes, rows, words), "uint32"), out: T.Tensor((rows,), "int8")):
        with T.Kernel(rows, threads=threads) as row:
            lane = T.get_thread_binding()
            held = T.alloc_local((vector,), "uint32")
            decisive = T.alloc_var("uint32", 0)
            partial = T.alloc_shared((warps,), "uint32")
            for plane in T.unroll(planes):
                for group in T.unroll(tiles):
                    start = group * tile + lane * vector
                    if words % tile == 0 or start < words:
                        for word in T.vectorized(vector):
                            held[word] = x[plane, row, start + word]
                        for word in T.unroll(vector):
                            value = held[word]
                            if require_all:
                                value = (
                                    (value - T.uint32(0x01010101))
                                    & (value ^ T.uint32(0xFFFFFFFF))
                                    & T.uint32(0x80808080)
                                )
                            decisive |= value
            for stage in T.unroll(WARP_SHUFFLE_STAGES):
                decisive |= T.shfl_xor(decisive, T.int32(WARP_LANES // 2) >> stage)
            if lane % WARP_LANES == 0:
                partial[lane // WARP_LANES] = decisive
            T.sync_threads()
            if lane == 0:
                for warp in T.unroll(1, warps):
                    decisive |= partial[warp]
                out[row] = T.cast(decisive == 0 if require_all else decisive != 0, "int8")

    return main


def logical_reduce_edge_launcher(original):
    def launcher(self, cfg, *read):
        unit_dtype, _, _, _, pack, vector, _, _ = read
        planes, rows, trail = self.lead, self.kept, self.trail
        if (
            self.dtype_str == "bool"
            and (unit_dtype, pack, vector) == ("uint32", 4, 4)
            and trail % (pack * vector) == 0
            and trail >= 256 * pack * vector // 2
            and planes * trail <= 32 * 1024
            and rows >= self.build_target.sm_count
        ):
            words = trail // pack
            program = logical_reduce_edge_bool.compile(planes, rows, words, self.op_kind == "all")

            def launch(units):
                return program(units.reshape(planes, rows, words))

            return launch
        return original(self, cfg, *read)

    return launcher


@tilelang.jit(out_idx=[1], target="musa")
def any_packed_rows(rows, words, threads):
    """Stop reading a warp's run after its first nonzero packed word."""
    vector = 4
    tile = threads * vector
    warps = threads // WARP_LANES
    panels = (words + tile - 1) // tile

    @T.prim_func
    def main(x: T.Tensor((1, rows, words), "uint32"), out: T.Tensor((rows,), "int8")):
        with T.Kernel(rows, threads=threads) as row:
            thread = T.get_thread_binding()
            held = T.alloc_local((vector,), "uint32")
            settled = T.alloc_var("uint32", 0)
            warp_results = T.alloc_shared((warps,), "uint32")
            for panel in T.unroll(panels):
                if settled == 0:
                    start = (panel * threads + thread) * vector
                    found = T.alloc_var("uint32", 0)
                    if words % tile == 0 or start < words:
                        for word in T.vectorized(vector):
                            held[word] = x[0, row, start + word]
                        for word in T.unroll(vector):
                            found |= held[word]
                    settled = T.cast(T.ballot(found != 0), "uint32")
            if thread % WARP_LANES == 0:
                warp_results[thread // WARP_LANES] = settled
            T.sync_threads()
            if thread == 0:
                for warp in T.unroll(1, warps):
                    settled |= warp_results[warp]
                out[row] = T.cast(settled != 0, "int8")

    return main


def any_packed_rows_compile(original):
    def compile_(self, config, *read):
        unit_dtype, _, words, _, pack, vector, _, _ = read
        threads = 256
        tile = threads * vector
        if (
            self.dtype_str == "bool"
            and (unit_dtype, pack, vector) == ("uint32", 4, 4)
            and tile < words <= 4 * tile
            and self.build_target.sm_count <= self.M
        ):
            return any_packed_rows.compile(self.M, words, threads)
        return original(self, config, *read)

    return compile_
