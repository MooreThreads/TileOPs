import tilelang
import tilelang.language as T
import torch

from tileops._kernels.constants import VECTOR_ACCESS_BYTES, WARP_LANES, WARP_SHUFFLE_STAGES
from tileops._kernels.kernel_base import CompiledProgram


@tilelang.jit(target="musa", out_idx=[1])
def segment_products(rows, cols, threads, items, dtype):
    tile = threads * items
    segments = cols // tile
    warps = threads // WARP_LANES

    @T.prim_func
    def main(source: T.Tensor((rows, cols), dtype), totals: T.Tensor((rows, segments), "float32")):
        with T.Kernel(segments, rows, threads=threads) as (segment, row):
            thread = T.get_thread_binding()
            lane = thread % WARP_LANES
            parts = T.alloc_shared((warps,), "float32")
            loaded = T.alloc_local((items,), dtype)
            product = T.alloc_var("float32", 1.0)
            start = segment * tile + thread * items
            for item in T.vectorized(items):
                loaded[item] = source[row, start + item]
            for item in T.unroll(items):
                product = product * T.cast(loaded[item], "float32")
            for stage in T.unroll(WARP_SHUFFLE_STAGES):
                product = product * T.shfl_xor(product, 1 << stage)
            if lane == 0:
                parts[thread // WARP_LANES] = product
            T.sync_threads()
            if thread == 0:
                product = parts[0]
                for warp in T.unroll(1, warps):
                    product = product * parts[warp]
                totals[row, segment] = product

    return main


@tilelang.jit(target="musa", out_idx=[2])
def segmented_cumprod(rows, cols, threads, items, dtype):
    tile = threads * items
    segments = cols // tile
    warps = threads // WARP_LANES

    @T.prim_func
    def main(
        source: T.Tensor((rows, cols), dtype),
        totals: T.Tensor((rows, segments), "float32"),
        output: T.Tensor((rows, cols), dtype),
    ):
        with T.Kernel(segments, rows, threads=threads) as (segment, row):
            thread = T.get_thread_binding()
            lane = thread % WARP_LANES
            warp = thread // WARP_LANES
            parts = T.alloc_shared((warps,), "float32")
            loaded = T.alloc_local((items,), dtype)
            prefix = T.alloc_local((items,), "float32")
            stored = T.alloc_local((items,), dtype)
            running = T.alloc_var("float32", 1.0)
            carry = T.alloc_var("float32", 1.0)
            start = segment * tile + thread * items
            for item in T.vectorized(items):
                loaded[item] = source[row, start + item]
            for item in T.unroll(items):
                running = running * T.cast(loaded[item], "float32")
                prefix[item] = running
            for stage in T.unroll(WARP_SHUFFLE_STAGES):
                distance = 1 << stage
                peer = T.shfl_up(running, distance)
                running = running * T.if_then_else(lane >= distance, peer, 1.0)
            if lane == WARP_LANES - 1:
                parts[warp] = running
            carry = T.if_then_else(lane < segment, totals[row, lane], 1.0)
            for stage in T.unroll(WARP_SHUFFLE_STAGES):
                carry = carry * T.shfl_xor(carry, 1 << stage)
            preceding = T.shfl_up(running, 1)
            T.sync_threads()
            for previous in T.unroll(warps):
                carry = carry * T.if_then_else(previous < warp, parts[previous], 1.0)
            carry = carry * T.if_then_else(lane > 0, preceding, 1.0)
            for item in T.unroll(items):
                stored[item] = T.cast(carry * prefix[item], dtype)
            for item in T.vectorized(items):
                output[row, start + item] = stored[item]

    return main


def cumprod_scan_rows(original):
    """Split low-occupancy wide rows when vector tiles give every MP several CTAs."""

    def scan_rows(self, source):
        threads = 256
        items = VECTOR_ACCESS_BYTES // self._elem_bytes
        tile = threads * items
        segments, tail = divmod(self.N, tile)
        sms = self.build_target.sm_count
        if (
            self.dtype not in (torch.float16, torch.bfloat16)
            or self.out_dtype_str != self.dtype_str
            or self.N * self._elem_bytes < 32 * 1024
            or 2 * sms <= self.M
            or self.M * segments < 3 * sms
            or tail
            or segments > WARP_LANES
            or source.storage_offset() % items
        ):
            return original(self, source)

        def launcher(_config):
            args = (self.M, self.N, threads, items, self.dtype_str)
            reduce_segments = CompiledProgram(segment_products(*args))
            scan_segments = CompiledProgram(segmented_cumprod(*args))
            return lambda value: scan_segments(value, reduce_segments(value))

        return self.program(launcher)(source)

    return scan_rows
