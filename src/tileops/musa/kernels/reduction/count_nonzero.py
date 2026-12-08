import tilelang
import tilelang.language as T
import torch

from tileops._kernels.constants import WARP_LANES, WARP_SHUFFLE_STAGES
from tileops._kernels.kernel_base import CompiledProgram

_VECTOR = 4
_PACK = 2


@tilelang.jit(out_idx=[1], target="musa")
def count_edge_packed(planes, rows, words, threads):
    """Fold aligned 16-bit runs, keeping two halfword counts per lane."""
    warps = threads // WARP_LANES
    tile = threads * _VECTOR
    panels, tail = divmod(words, tile)

    @T.prim_func
    def main(x: T.Tensor((planes, rows, words), "uint32"), out: T.Tensor((rows,), "int64")):
        with T.Kernel(rows, threads=threads) as row:
            thread = T.get_thread_binding()
            held = T.alloc_local((_VECTOR,), "uint32")
            packed = T.alloc_var("uint32", 0)
            warp_counts = T.alloc_shared((warps,), "int32")
            for plane in T.unroll(planes):
                for panel in T.unroll(panels):
                    start = panel * tile + thread * _VECTOR
                    for word in T.vectorized(_VECTOR):
                        held[word] = x[plane, row, start + word]
                    for word in T.unroll(_VECTOR):
                        magnitude = held[word] & T.uint32(0x7FFF7FFF)
                        packed += ((magnitude + T.uint32(0x7FFF7FFF)) >> 15) & T.uint32(0x00010001)
                if tail:
                    start = panels * tile + thread * _VECTOR
                    if thread * _VECTOR < tail:
                        for word in T.vectorized(_VECTOR):
                            held[word] = x[plane, row, start + word]
                        for word in T.unroll(_VECTOR):
                            magnitude = held[word] & T.uint32(0x7FFF7FFF)
                            packed += ((magnitude + T.uint32(0x7FFF7FFF)) >> 15) & T.uint32(
                                0x00010001
                            )

            count = T.alloc_var(
                "int32", T.cast((packed & T.uint32(0xFFFF)) + (packed >> 16), "int32")
            )
            for stage in T.unroll(WARP_SHUFFLE_STAGES):
                count += T.shfl_xor(count, T.int32(WARP_LANES // 2) >> stage)
            if thread % WARP_LANES == 0:
                warp_counts[thread // WARP_LANES] = count
            T.sync_threads()
            if thread < WARP_LANES:
                count = warp_counts[thread % warps]
                for stage in T.unroll(warps.bit_length() - 1):
                    count += T.shfl_xor(count, T.int32(warps // 2) >> stage)
                if thread == 0:
                    out[row] = T.cast(count, "int64")

    return main


def count_nonzero_rows_compile(original):
    """Use the packed fold for aligned rows with enough CTAs and a short register walk."""

    def compile_(self, cfg, *read):
        unit_dtype, _, row_units, _, _, vector, _, _ = read
        if unit_dtype == "int16" and vector == _PACK * _VECTOR:
            rows, words = self.M, row_units // _PACK
            threads = min(cfg["threads"], 512)
            panels = (words + threads * _VECTOR - 1) // (threads * _VECTOR)
            if rows >= self.build_target.sm_count and panels <= 8:
                program = CompiledProgram(count_edge_packed.compile(1, rows, words, threads))

                def launch(units):
                    return program(units.view(torch.uint32).reshape(1, rows, words))

                return launch
        return original(self, cfg, *read)

    return compile_


def count_nonzero_edge_launcher(original):
    def launcher(self, cfg, *read):
        unit_dtype, _, row_units, _, _, vector, _, _ = read
        if unit_dtype == "int16" and vector == _PACK * _VECTOR:
            planes, rows, words = self.lead, self.kept, row_units // _PACK
            threads = min(512, max(128, 1 << ((words // _VECTOR).bit_length() - 1)))
            panels = (words + threads * _VECTOR - 1) // (threads * _VECTOR)
            if rows >= self.build_target.sm_count and planes * panels <= 8:
                program = CompiledProgram(count_edge_packed.compile(planes, rows, words, threads))

                def launch(units):
                    return program(units.view(torch.uint32).reshape(planes, rows, words))

                return launch
        return original(self, cfg, *read)

    return launcher
