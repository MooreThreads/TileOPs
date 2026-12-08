import tilelang
import tilelang.language as T
import torch

from tileops._kernels.build_target import target_cache
from tileops._kernels.constants import WARP_LANES
from tileops._kernels.sequence_modeling.hyper_connection import HyperConnectionHeadKernel

_UNCHECKED = {tilelang.PassConfigKey.TL_DISABLE_SAFE_MEMORY_ACCESS: True}


@target_cache(maxsize=32)
def _projection(streams, width, block_k, group, threads, vector):
    splits = width // block_k
    sums = streams + 1
    warps = threads // WARP_LANES
    chunks = block_k // (threads * vector)
    rows = T.dynamic("rows")

    @tilelang.jit(out_idx=[-1], pass_configs=_UNCHECKED)
    def build():
        @T.prim_func
        def head_projection(
            hidden: T.Tensor[(rows, width), T.bfloat16],
            weight: T.Tensor[(streams, width), T.float32],
            partial: T.Tensor[(rows, sums, splits), T.float32],
        ):
            with T.Kernel(splits, rows // group, threads=threads) as (split, batch):
                tid = T.get_thread_binding()
                lane = tid % WARP_LANES
                warp = tid // WARP_LANES
                inputs = T.alloc_local((group, vector), T.bfloat16)
                values = T.alloc_local((group, vector), T.float32)
                coeff = T.alloc_local((vector,), T.float32)
                acc = T.alloc_local((group, sums, vector), T.float32)
                totals = T.alloc_shared((warps, group * sums), T.float32)
                for token in T.unroll(group):
                    for field in T.unroll(sums):
                        for elem in T.unroll(vector):
                            acc[token, field, elem] = 0.0
                for chunk in T.unroll(chunks):
                    col = split * block_k + (chunk * threads + tid) * vector
                    for token in T.unroll(group):
                        for elem in T.vectorized(vector):
                            inputs[token, elem] = hidden[batch * group + token, col + elem]
                        for elem in T.unroll(vector):
                            values[token, elem] = T.cast(inputs[token, elem], T.float32)
                            acc[token, streams, elem] += values[token, elem] * values[token, elem]
                    for field in T.unroll(streams):
                        for elem in T.vectorized(vector):
                            coeff[elem] = weight[field, col + elem]
                        for token in T.unroll(group):
                            for elem in T.unroll(vector):
                                acc[token, field, elem] += values[token, elem] * coeff[elem]
                for token in T.unroll(group):
                    for field in T.unroll(sums):
                        total = T.alloc_var(T.float32)
                        total = acc[token, field, 0]
                        for elem in T.unroll(1, vector):
                            total += acc[token, field, elem]
                        reduced = T.warp_reduce_sum(total)
                        if lane == 0:
                            totals[warp, token * sums + field] = reduced
                T.sync_threads()
                if tid < group * sums:
                    result = T.alloc_var(T.float32)
                    result = totals[0, tid]
                    for index in T.unroll(1, warps):
                        result += totals[index, tid]
                    partial[batch * group + tid // sums, tid % sums, split] = result

        return head_projection

    return build()


@target_cache(maxsize=32)
def _mix(streams, channels, splits, block_c, rms_eps, hc_eps):
    rows = T.dynamic("rows")
    sums = streams + 1
    width = streams * channels

    @tilelang.jit(out_idx=[-1], pass_configs=_UNCHECKED)
    def build():
        @T.prim_func
        def head_split_mix(
            hidden: T.Tensor[(rows, streams, channels), T.bfloat16],
            partial: T.Tensor[(rows, sums, splits), T.float32],
            scale: T.Tensor[(1,), T.float32],
            base: T.Tensor[(streams,), T.float32],
            output: T.Tensor[(rows, channels), T.bfloat16],
        ):
            with T.Kernel(channels // block_c, rows, threads=128) as (column, token):
                tid = T.get_thread_binding()
                pre = T.alloc_shared((streams,), T.float32)
                if tid < streams:
                    dot = T.alloc_var(T.float32)
                    square = T.alloc_var(T.float32)
                    dot = 0.0
                    square = 0.0
                    for split in T.unroll(splits):
                        dot += partial[token, tid, split]
                        square += partial[token, streams, split]
                    norm = T.rsqrt(square / width + rms_eps)
                    pre[tid] = T.sigmoid(dot * norm * scale[0] + base[tid]) + hc_eps
                T.sync_threads()
                result = T.alloc_fragment((block_c,), T.float32)
                T.clear(result)
                for stream in T.unroll(streams):
                    for col in T.Parallel(block_c):
                        result[col] += pre[stream] * T.cast(
                            hidden[token, stream, column * block_c + col], T.float32
                        )
                T.copy(result, output[token, column * block_c])

        return head_split_mix

    return build()


class HyperConnectionHeadSplitKernel(HyperConnectionHeadKernel):
    """Use spatial splits to fill MUSA MPs for wide, low-token projections."""

    def _split_launch(self, tokens):
        threads, vector, group = 128, 4, 2
        block_k = 2 * threads * vector
        block_c = threads * vector
        width = self.n * self.c
        if not tokens or self.c % block_c or width % block_k or tokens % group:
            return None
        batches, splits = tokens // group, width // block_k
        if group * (self.n + 1) * vector > 2 * WARP_LANES or splits > WARP_LANES:
            return None
        if (
            batches > self.sm_count
            or min(batches * splits, tokens * (self.c // block_c)) < 2 * self.sm_count
        ):
            return None
        return block_k, group, threads, vector, block_c

    def _compile_split(self, cfg, block_k, group, threads, vector, block_c):
        width = self.n * self.c
        return (
            _projection(self.n, width, block_k, group, threads, vector),
            _mix(self.n, self.c, width // block_k, block_c, self.rms_norm_eps, self.hc_eps),
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        hc_fn: torch.Tensor,
        hc_scale: torch.Tensor,
        hc_base: torch.Tensor,
    ) -> torch.Tensor:
        width = self.n * self.c
        if width:
            tokens = hidden_states.numel() // width
            launch = self._split_launch(tokens)
            if launch is not None and hidden_states.data_ptr() % 16 == hc_fn.data_ptr() % 16 == 0:
                project, mix = self.program(self._compile_split, *launch)
                partial = project(hidden_states.view(tokens, width), hc_fn)
                output = mix(hidden_states.view(tokens, self.n, self.c), partial, hc_scale, hc_base)
                return output.view(*hidden_states.shape[:-2], self.c)
        return super().forward(hidden_states, hc_fn, hc_scale, hc_base)
