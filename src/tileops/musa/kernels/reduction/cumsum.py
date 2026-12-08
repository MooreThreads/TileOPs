from math import gcd

import tilelang
import tilelang.language as T
import torch

from tileops._kernels.kernel_base import CompiledProgram


@tilelang.jit(target="musa", out_idx=[1])
def segment_totals(rows, cols, tile, threads, dtype):
    segments = cols // tile

    @T.prim_func
    def main(source: T.Tensor((rows, cols), dtype), totals: T.Tensor((rows, segments), "float32")):
        with T.Kernel(segments, rows, threads=threads) as (segment, row):
            values = T.alloc_fragment((tile,), "float32")
            total = T.alloc_fragment((1,), "float32")
            for col in T.Parallel(tile):
                values[col] = T.cast(source[row, segment * tile + col], "float32")
            T.reduce_sum(values, total)
            T.copy(total, totals[row, segment : segment + 1])

    return main


@tilelang.jit(target="musa", out_idx=[2])
def register_scan(rows, cols, tile, threads, chunk, dtype, out_dtype, parallel_carry=False):
    segments = cols // tile
    stripes = tile // (threads * chunk)
    warps = threads // 32
    groups = stripes * warps
    carry_steps = (groups - 1).bit_length()
    load_vec = gcd(chunk, 4 if dtype == "float32" else 8)
    store_vec = gcd(chunk, 4 if out_dtype == "float32" else 8)
    totals_cols = cols if segments == 1 else segments
    totals_dtype = dtype if segments == 1 else "float32"

    @T.prim_func
    def main(
        source: T.Tensor((rows, cols), dtype),
        totals: T.Tensor((rows, totals_cols), totals_dtype),
        output: T.Tensor((rows, cols), out_dtype),
    ):
        with T.Kernel(segments, rows, threads=threads) as (segment, row):
            thread = T.get_thread_binding()
            warp = thread // 32
            lane = thread % 32
            staged = T.alloc_shared((stripes, warps), "float32")
            loaded = T.alloc_local((stripes, chunk), dtype)
            partials = T.alloc_local((stripes, chunk), "float32")
            lane_prefix = T.alloc_local((stripes,), "float32")
            leaving = T.alloc_local((store_vec,), out_dtype)
            carry = T.alloc_var("float32", 0.0)
            if segments > 1:
                carry = T.if_then_else(lane < segment, totals[row, T.min(lane, segments - 1)], 0.0)
                for stage in T.unroll(5):
                    carry = carry + T.shfl_xor(carry, 1 << stage)
            for stripe in T.unroll(stripes):
                for vector in T.unroll(chunk // load_vec):
                    start = segment * tile + (stripe * threads + thread) * chunk + vector * load_vec
                    for item in T.vectorized(load_vec):
                        loaded[stripe, vector * load_vec + item] = source[row, start + item]
            for stripe in T.unroll(stripes):
                running = T.alloc_var("float32", 0.0)
                for item in T.unroll(chunk):
                    running = running + T.cast(loaded[stripe, item], "float32")
                    partials[stripe, item] = running
                for stage in T.unroll(5):
                    peer = T.shfl_up(running, 1 << stage)
                    running = T.if_then_else(lane >= 1 << stage, running + peer, running)
                if lane == 31:
                    staged[stripe, warp] = running
                before = T.shfl_up(running, 1)
                lane_prefix[stripe] = T.if_then_else(lane == 0, 0.0, before)
            T.sync_threads()
            if parallel_carry:
                prior = T.max(lane - 1, 0)
                group_carry = T.alloc_var(
                    "float32",
                    T.if_then_else(
                        lane > 0 and lane < groups, staged[prior // warps, prior % warps], 0.0
                    ),
                )
                for stage in T.unroll(carry_steps):
                    peer = T.shfl_up(group_carry, 1 << stage)
                    group_carry = T.if_then_else(
                        lane >= 1 << stage, group_carry + peer, group_carry
                    )
            for stripe in T.unroll(stripes):
                before = T.alloc_var("float32", carry)
                if parallel_carry:
                    before = before + T.shfl_sync(group_carry, stripe * warps + warp)
                else:
                    for prior_warp in T.unroll(warps):
                        if prior_warp < warp:
                            before = before + staged[stripe, prior_warp]
                before = before + lane_prefix[stripe]
                for vector in T.unroll(chunk // store_vec):
                    start = (
                        segment * tile + (stripe * threads + thread) * chunk + vector * store_vec
                    )
                    for item in T.unroll(store_vec):
                        leaving[item] = T.cast(
                            before + partials[stripe, vector * store_vec + item], out_dtype
                        )
                    for item in T.vectorized(store_vec):
                        output[row, start + item] = leaving[item]
                if not parallel_carry and stripe + 1 < stripes:
                    for prior_warp in T.unroll(warps):
                        carry = carry + staged[stripe, prior_warp]

    return main


def cumsum_scan_rows(original):
    """Use register scans for complete vectors and bounded warp exchanges."""

    def scan_rows(self, source):
        if self.dtype not in (torch.float16, torch.bfloat16):
            return original(self, source)
        target_rows = 2 * self.build_target.sm_count
        split = target_rows > self.M and self.N * self._elem_bytes >= 32 * 1024
        wide = self._out_elem_bytes > self._elem_bytes
        threads, chunk = (128, 16) if split or wide else (256, 8)
        parallel_carry = False
        if self.dtype == torch.float16 and not wide and target_rows <= self.M:
            smaller_stripe = (threads // 2) * chunk
            stripe_count, tail = divmod(self.N, smaller_stripe)
            if not tail and 2 <= stripe_count <= 4:
                threads //= 2
                parallel_carry = True
        stripe = threads * chunk
        tile = stripe * 2 if split else self.N
        if tile % stripe or self.N % tile or tile > stripe * 4 or self.N // tile > 32:
            return original(self, source)

        def launcher(_config):
            scan = CompiledProgram(
                register_scan(
                    self.M,
                    self.N,
                    tile,
                    threads,
                    chunk,
                    self.dtype_str,
                    self.out_dtype_str,
                    parallel_carry=parallel_carry,
                )
            )
            if not split or tile == self.N:
                return lambda value: scan(value, value)
            totals = CompiledProgram(segment_totals(self.M, self.N, tile, threads, self.dtype_str))
            return lambda value: scan(value, totals(value))

        return self.program(launcher)(source)

    return scan_rows
