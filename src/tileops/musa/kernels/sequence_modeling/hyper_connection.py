"""MUSA split-K projection and Sinkhorn mix for mHC pre."""

import math

import tilelang
import tilelang.language as T

from tileops._kernels.build_target import target_cache
from tileops._kernels.kernel_base import CompiledProgram
from tileops._kernels.sequence_modeling.hyper_connection import HyperConnectionPreKernel

_BLOCK_M = 32
_BLOCK_K = 64
_WEIGHT_TILE = 32
_PROJECTION_COLS = 4 * _WEIGHT_TILE
_MAX_ACCUMULATION_STEPS = 16


@target_cache(maxsize=32)
def _pack_projection_weights(width, mixes):
    """Split each weight once per invocation, rather than once per token tile."""
    stripe = 256

    @tilelang.jit(out_idx=[1], target="musa", compile_flags=["-O3", "-DENABLE_BF16"])
    def build():
        @T.prim_func
        def main(
            fn: T.Tensor((mixes, width), "float32"),
            packed: T.Tensor((_PROJECTION_COLS, width), "bfloat16"),
        ):
            with T.Kernel(T.ceildiv(width, stripe), _WEIGHT_TILE, threads=128) as (tile, mix):
                for col in T.Parallel(stripe):
                    column = tile * stripe + col
                    if column < width:
                        value = T.if_then_else(mix < mixes, fn[mix, column], T.float32(0))
                        hi = T.cast(value, "bfloat16")
                        rem = value - T.cast(hi, "float32")
                        lo = T.cast(rem, "bfloat16")
                        packed[mix, column] = hi
                        packed[_WEIGHT_TILE + mix, column] = lo
                        packed[2 * _WEIGHT_TILE + mix, column] = T.cast(
                            rem - T.cast(lo, "float32"), "bfloat16"
                        )
                        packed[3 * _WEIGHT_TILE + mix, column] = 0

        return main

    return build()


@target_cache(maxsize=32)
def _projection(n, c, streams, splits, block_m, num_stages, prepacked=False):
    """Project three BF16 terms of each FP32 weight together and sum them in FP32."""
    width = n * c
    mixes = n * (n + 2)
    steps = width // _BLOCK_K
    block_n = _PROJECTION_COLS
    weight_rows, weight_dtype = (block_n, "bfloat16") if prepacked else (mixes, "float32")
    rows = T.dynamic("rows")

    @tilelang.jit(out_idx=[2, 3], target="musa", compile_flags=["-O3", "-DENABLE_BF16"])
    def build():
        @T.prim_func
        def main(
            x: T.Tensor((rows, streams * c), "bfloat16"),
            fn: T.Tensor((weight_rows, width), weight_dtype),
            partial: T.Tensor((splits, rows, mixes), "float32"),
            sqr: T.Tensor((splits, rows), "float32"),
        ):
            with T.Kernel(T.ceildiv(rows, block_m), splits, threads=128) as (tile, split):
                x_s = T.alloc_shared((block_m, _BLOCK_K), "bfloat16")
                weights = T.alloc_shared((block_n, _BLOCK_K), "bfloat16")
                acc = T.alloc_fragment((block_m, block_n), "float32")
                projected = T.alloc_shared((block_m, block_n), "float32")
                squares = T.alloc_fragment((block_m, _BLOCK_K), "float32")
                totals = T.alloc_fragment((block_m,), "float32")
                T.clear(acc)
                T.clear(squares)
                first = split * steps // splits
                stop = (split + 1) * steps // splits
                for step in T.Pipelined(stop - first, num_stages=num_stages):
                    column = (first + step) * _BLOCK_K
                    T.copy(
                        x[tile * block_m, column % (streams * c)], x_s, disable_tma=not prepacked
                    )
                    if prepacked:
                        T.copy(fn[0, column], weights)
                    else:
                        for col, kk in T.Parallel(block_n, _BLOCK_K):
                            mix = col % _WEIGHT_TILE
                            term = col // _WEIGHT_TILE
                            weights[col, kk] = 0
                            if mix < mixes and term < 3:
                                value = fn[mix, column + kk]
                                hi = T.cast(value, "bfloat16")
                                rem = value - T.cast(hi, "float32")
                                lo = T.cast(rem, "bfloat16")
                                tail = T.cast(rem - T.cast(lo, "float32"), "bfloat16")
                                weights[col, kk] = T.if_then_else(
                                    term == 0, hi, T.if_then_else(term == 1, lo, tail)
                                )
                    for row, kk in T.Parallel(block_m, _BLOCK_K):
                        value = T.cast(x_s[row, kk], "float32")
                        squares[row, kk] += value * value
                    T.gemm(x_s, weights, acc, transpose_B=True)
                T.reduce_sum(squares, totals, dim=1)
                T.copy(acc, projected)
                for row, mix in T.Parallel(block_m, mixes):
                    token = tile * block_m + row
                    if token < rows:
                        partial[split, token, mix] = (
                            projected[row, mix]
                            + projected[row, _WEIGHT_TILE + mix]
                            + projected[row, 2 * _WEIGHT_TILE + mix]
                        )
                for row in T.Parallel(block_m):
                    if tile * block_m + row < rows:
                        sqr[split, tile * block_m + row] = totals[row]

        return main

    return build()


@target_cache(maxsize=32)
def _mix(n, c, streams, splits, rms_eps, pre_eps, sinkhorn_eps, post_mult, repeats):
    mixes = n * (n + 2)
    rows = T.dynamic("rows")
    block_c = math.gcd(c, 512)
    stats_tile = 1 << mixes.bit_length()
    parts = min(splits, 4)

    @tilelang.jit(out_idx=[5, 6, 7], target="musa", compile_flags=["-O3", "-DENABLE_BF16"])
    def build():
        @T.prim_func
        def main(
            x: T.Tensor((rows, streams, c), "bfloat16"),
            partial: T.Tensor((splits, rows, mixes), "float32"),
            sqr: T.Tensor((splits, rows), "float32"),
            scale: T.Tensor((3,), "float32"),
            base: T.Tensor((mixes,), "float32"),
            post: T.Tensor((rows, n), "float32"),
            comb: T.Tensor((rows, n * n), "float32"),
            layer: T.Tensor((rows, c), "bfloat16"),
        ):
            with T.Kernel(rows, threads=128) as token:
                logits = T.alloc_shared((stats_tile,), "float32")
                subtotals = T.alloc_fragment((parts, stats_tile), "float32")
                totals = T.alloc_fragment((stats_tile,), "float32")
                pre = T.alloc_shared((n,), "float32")
                matrix = T.alloc_fragment((n, n), "float32")
                row_stat = T.alloc_fragment((n,), "float32")
                col_sum = T.alloc_fragment((n,), "float32")
                T.clear(subtotals)
                for offset in T.serial(T.ceildiv(splits, parts)):
                    for part, mix in T.Parallel(parts, stats_tile):
                        split = offset * parts + part
                        if split < splits:
                            if mix < mixes:
                                subtotals[part, mix] += partial[split, token, mix]
                            elif mix == mixes:
                                subtotals[part, mix] += sqr[split, token]
                T.reduce_sum(subtotals, totals, dim=0)
                T.copy(totals, logits)
                gain = T.rsqrt(logits[mixes] / (n * c) + rms_eps)
                for idx in T.Parallel(n):
                    pre[idx] = T.sigmoid(logits[idx] * gain * scale[0] + base[idx]) + pre_eps
                    post[token, idx] = (
                        T.sigmoid(logits[n + idx] * gain * scale[1] + base[n + idx]) * post_mult
                    )
                for row, col in T.Parallel(n, n):
                    idx = 2 * n + row * n + col
                    matrix[row, col] = logits[idx] * gain * scale[2] + base[idx]
                T.reduce_max(matrix, row_stat, dim=1)
                for row, col in T.Parallel(n, n):
                    matrix[row, col] = T.exp(matrix[row, col] - row_stat[row])
                T.reduce_sum(matrix, row_stat, dim=1)
                for row, col in T.Parallel(n, n):
                    matrix[row, col] = matrix[row, col] / row_stat[row] + sinkhorn_eps
                T.reduce_sum(matrix, col_sum, dim=0)
                for row, col in T.Parallel(n, n):
                    matrix[row, col] /= col_sum[col] + sinkhorn_eps
                for _iteration in T.serial(repeats - 1):
                    T.reduce_sum(matrix, row_stat, dim=1)
                    for row, col in T.Parallel(n, n):
                        matrix[row, col] /= row_stat[row] + sinkhorn_eps
                    T.reduce_sum(matrix, col_sum, dim=0)
                    for row, col in T.Parallel(n, n):
                        matrix[row, col] /= col_sum[col] + sinkhorn_eps
                for row, col in T.Parallel(n, n):
                    comb[token, row * n + col] = matrix[row, col]
                for block in T.serial(c // block_c):
                    for col in T.Parallel(block_c):
                        value = T.alloc_var("float32")
                        value = 0
                        for stream in T.unroll(n):
                            value += pre[stream] * T.cast(
                                x[token, stream % streams, block * block_c + col], "float32"
                            )
                        layer[token, block * block_c + col] = T.cast(value, "bfloat16")

        return main

    return build()


class MusaHyperConnectionPreKernel(HyperConnectionPreKernel):
    # Use the MUSA projection/mix pair for short calls too; the inherited decode
    # program uses CUDA-specific device helpers and compiler flags.
    _DECODE_TOKENS = 0

    devices = frozenset({"musa"})
    supported_archs = [31, 32]

    def _launch(self, tokens):
        """Fill the MPs while limiting roundoff in long SQMMA accumulations.

        The TME descriptor zero-fills the last tile past the actual token count.
        """
        steps = self.n * self.c // _BLOCK_K
        tiles = (tokens + _BLOCK_M - 1) // _BLOCK_M
        precision_splits = (steps + _MAX_ACCUMULATION_STEPS - 1) // _MAX_ACCUMULATION_STEPS
        splits = min(steps, max(precision_splits, self.sm_count // tiles))
        stages = 2
        packed_smem = stages * _BLOCK_K * (_BLOCK_M + _PROJECTION_COLS) * 2
        prepacked = (
            not self.broadcast and tiles >= self.sm_count and packed_smem <= self.smem_budget
        )
        return _BLOCK_M, stages, splits, prepacked

    def _compile(self, cfg, block_m, num_stages, splits, prepacked):
        streams = 1 if self.broadcast else self.n
        args = (self.n, self.c, streams, splits, block_m, num_stages)
        projection = CompiledProgram(_projection(*args))
        if prepacked:
            pack = CompiledProgram(_pack_projection_weights(self.n * self.c, self.n * (self.n + 2)))
            tme_projection = CompiledProgram(_projection(*args, prepacked=True))

            def project(x, fn):
                if x.data_ptr() % 16 or fn.data_ptr() % 16:
                    return projection(x, fn)
                return tme_projection(x, pack(fn))

        else:
            project = projection
        mix = _mix(
            self.n,
            self.c,
            streams,
            splits,
            self.rms_eps,
            self.hc_pre_eps,
            self.hc_sinkhorn_eps,
            self.hc_post_mult_value,
            self.sinkhorn_repeat,
        )
        return project, CompiledProgram(mix)
