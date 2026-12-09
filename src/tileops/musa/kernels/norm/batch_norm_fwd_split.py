import functools

import tilelang
import tilelang.language as T
import torch

from tileops._kernels.kernel_base import CompiledProgram
from tileops._kernels.norm.batch_norm import _vector_elements
from tileops._kernels.norm.batch_norm_train_split import BatchNormFwdTrainSplitKernel
from tileops.musa.kernels.norm._base import MusaNormKernel


@tilelang.jit(out_idx=[1, 2, 3], compile_flags=["-O3", "-DENABLE_BF16"])
def _batch_norm_held_plain(batch, channels, spatial, eps):
    width, threads = 8, 512
    batch_vectors = spatial // width
    channel_vectors = batch * batch_vectors
    panels = (channel_vectors + threads - 1) // threads
    inv_length = 1.0 / (batch * spatial)

    @T.prim_func
    def batch_norm_fwd_held_plain(
        x: T.Tensor((batch, channels, spatial), "bfloat16"),
        y: T.Tensor((batch, channels, spatial), "bfloat16"),
        mean_out: T.Tensor((channels,), "float32"),
        invstd_out: T.Tensor((channels,), "float32"),
    ):
        with T.Kernel(channels, threads=threads) as channel:
            lane = T.get_thread_binding()
            values = T.alloc_local((panels, width), "bfloat16")
            subtotal = T.alloc_local((width,), "float32")
            reduction = T.alloc_fragment((1, threads), "float32")
            summed = T.alloc_fragment((1,), "float32")
            anchor = T.cast(x[0, channel, 0], "float32")

            T.clear(subtotal)
            for panel in T.unroll(panels):
                vector = panel * threads + lane
                if vector < channel_vectors:
                    sample = vector // batch_vectors
                    position = vector % batch_vectors * width
                    for element in T.vectorized(width):
                        values[panel, element] = x[sample, channel, position + element]
                    for element in T.unroll(width):
                        subtotal[element] += T.cast(values[panel, element], "float32") - anchor
            for _, thread in T.Parallel(1, threads):
                reduction[0, thread] = (
                    subtotal[0]
                    + subtotal[1]
                    + subtotal[2]
                    + subtotal[3]
                    + subtotal[4]
                    + subtotal[5]
                    + subtotal[6]
                    + subtotal[7]
                )
            T.reduce_sum(reduction, summed, dim=1)
            avg_offset = summed[0] * inv_length

            T.clear(subtotal)
            for panel in T.unroll(panels):
                if panel * threads + lane < channel_vectors:
                    for element in T.unroll(width):
                        delta = (T.cast(values[panel, element], "float32") - anchor) - avg_offset
                        subtotal[element] += delta * delta
            for _, thread in T.Parallel(1, threads):
                reduction[0, thread] = (
                    subtotal[0]
                    + subtotal[1]
                    + subtotal[2]
                    + subtotal[3]
                    + subtotal[4]
                    + subtotal[5]
                    + subtotal[6]
                    + subtotal[7]
                )
            T.reduce_sum(reduction, summed, dim=1)
            invstd = T.rsqrt(summed[0] * inv_length + eps)

            if lane == 0:
                mean_out[channel] = anchor + avg_offset
                invstd_out[channel] = invstd
            for panel in T.unroll(panels):
                vector = panel * threads + lane
                if vector < channel_vectors:
                    sample = vector // batch_vectors
                    position = vector % batch_vectors * width
                    for element in T.vectorized(width):
                        delta = (T.cast(values[panel, element], "float32") - anchor) - avg_offset
                        y[sample, channel, position + element] = T.cast(delta * invstd, "bfloat16")

    return batch_norm_fwd_held_plain


@functools.lru_cache(maxsize=32)
def _stable_stages(n, channels, spatial, dtype, eps, momentum, has_weight, has_bias, has_stats):
    length = n * spatial

    @tilelang.jit
    def stats(splits, threads, num_per_thread):
        chunk = -(-length // splits)
        steps = -(-chunk // (threads * num_per_thread))

        @T.prim_func
        def main(
            x: T.Tensor((n, channels, spatial), dtype),
            means: T.Tensor((channels, splits), "float32"),
            m2s: T.Tensor((channels, splits), "float32"),
        ):
            with T.Kernel(channels * splits, threads=threads) as block:
                channel = block // splits
                start = (block % splits) * chunk
                count = T.max(0, T.min(chunk, length - start))
                anchor_pos = T.min(start, length - 1)
                anchor = T.cast(x[anchor_pos // spatial, channel, anchor_pos % spatial], "float32")
                values = T.alloc_local((steps * num_per_thread,), "float32")
                local_sum = T.alloc_local((1,), "float32")
                local_square = T.alloc_local((1,), "float32")
                partial = T.alloc_fragment((1, threads), "float32")
                total = T.alloc_fragment((1,), "float32")
                square = T.alloc_fragment((1,), "float32")
                tid = T.get_thread_binding()
                local_sum[0] = T.float32(0)
                for step in T.serial(steps):
                    base = step * threads * num_per_thread + tid * num_per_thread
                    if (
                        base + num_per_thread <= count
                        and (start + base) % spatial + num_per_thread <= spatial
                    ):
                        for elem in T.vectorized(num_per_thread):
                            pos = start + base + elem
                            values[step * num_per_thread + elem] = (
                                T.cast(x[pos // spatial, channel, pos % spatial], "float32")
                                - anchor
                            )
                    else:
                        for elem in T.serial(num_per_thread):
                            pos = start + base + elem
                            values[step * num_per_thread + elem] = T.if_then_else(
                                base + elem < count,
                                T.cast(x[pos // spatial, channel, pos % spatial], "float32")
                                - anchor,
                                T.float32(0),
                            )
                    for elem in T.serial(num_per_thread):
                        local_sum[0] += values[step * num_per_thread + elem]
                for row, col in T.Parallel(1, threads):
                    partial[row, col] = local_sum[0]
                T.reduce_sum(partial, total, dim=1)
                avg = total[0] / T.cast(T.max(count, 1), "float32")
                local_square[0] = T.float32(0)
                for step in T.serial(steps):
                    base = step * threads * num_per_thread + tid * num_per_thread
                    for elem in T.serial(num_per_thread):
                        delta = values[step * num_per_thread + elem] - avg
                        if base + elem < count:
                            local_square[0] += delta * delta
                for row, col in T.Parallel(1, threads):
                    partial[row, col] = local_square[0]
                T.reduce_sum(partial, square, dim=1)
                means[channel, block % splits] = anchor + avg
                m2s[channel, block % splits] = square[0]

        return main

    @tilelang.jit
    def finalize(splits, threads):
        chunk = -(-length // splits)

        @T.prim_func
        def main(
            means: T.Tensor((channels, splits), "float32"),
            m2s: T.Tensor((channels, splits), "float32"),
            weight: T.Tensor((channels,), "float32"),
            bias: T.Tensor((channels,), "float32"),
            running_mean: T.Tensor((channels,), "float32"),
            running_var: T.Tensor((channels,), "float32"),
            mean_out: T.Tensor((channels,), "float32"),
            rstd_out: T.Tensor((channels,), "float32"),
            coef_out: T.Tensor((channels, 4), "float32"),
        ):
            with T.Kernel(T.ceildiv(channels, threads), threads=threads) as block:
                for index in T.Parallel(threads):
                    channel = block * threads + index
                    if channel < channels:
                        anchor = means[channel, 0]
                        delta_sum = T.alloc_var("float32", 0)
                        for split in T.serial(splits):
                            count = T.max(0, T.min(chunk, length - split * chunk))
                            delta_sum += (means[channel, split] - anchor) * T.cast(count, "float32")
                        mean = anchor + delta_sum / T.float32(length)
                        m2 = T.alloc_var("float32", 0)
                        for split in T.serial(splits):
                            count = T.max(0, T.min(chunk, length - split * chunk))
                            delta = means[channel, split] - mean
                            m2 += m2s[channel, split] + delta * delta * T.cast(count, "float32")
                        var = m2 / T.float32(length)
                        rstd = T.rsqrt(var + T.float32(eps))
                        scale = rstd
                        shift = T.float32(0)
                        if has_weight:
                            scale *= weight[channel]
                        if has_bias:
                            shift = bias[channel]
                        mean_out[channel] = mean
                        rstd_out[channel] = rstd
                        coef_out[channel, 0] = mean
                        coef_out[channel, 1] = scale
                        coef_out[channel, 2] = shift
                        coef_out[channel, 3] = 0
                        if has_stats:
                            running_mean[channel] = (1 - momentum) * running_mean[
                                channel
                            ] + momentum * mean
                            running_var[channel] = (1 - momentum) * running_var[
                                channel
                            ] + momentum * m2 / (length - 1)

        return main

    return stats, finalize


class BatchNormFwdStableSplitKernel(MusaNormKernel, BatchNormFwdTrainSplitKernel):
    preferred_over = frozenset(
        {"fwd_train_split_musa", "fwd_train_wide_musa", "fwd_train_kernel_musa"}
    )

    @classmethod
    def _holder(cls, call):
        length = call.n * call.spatial
        if (
            call.dtype in (torch.float16, torch.bfloat16)
            and call.c <= 128
            and 16384 <= length <= 32768
            and length % cls._split_seed(call) == 0
        ):
            return "split"
        return "other"

    def __init__(
        self,
        N,
        C,
        S,
        dtype,
        eps,
        momentum,
        splits,
        presence=(True, True, True),
        device_index=None,
    ):
        super().__init__(N, C, S, dtype, eps, momentum, splits, presence, device_index)
        self.held_plain = None
        if (
            not any(presence)
            and dtype == torch.bfloat16
            and S % 8 == 0
            and N * S <= 512 * 8 * 8
            and self.build_target.sm_count <= C
        ):
            self.held_plain = functools.partial(_batch_norm_held_plain, N, C, S, eps)
            return
        stats, finalize = _stable_stages(N, C, S, self.dtype_str, eps, momentum, *presence)
        self.stages = (stats, finalize, self.stages[2])

    def _compile_held_plain(self, _config):
        return CompiledProgram(self.held_plain())

    def _launch_of(self, splits, threads):
        stats, finalize, apply = self.stages
        vector = _vector_elements(self.dtype)
        span = threads * vector
        blocks = -(-(self.C * self.L) // span)
        stats = CompiledProgram(stats(splits, min(2 * threads, 1024), 2 * vector))
        finalize = CompiledProgram(finalize(splits, min(256, self.C)))
        apply = CompiledProgram(apply(blocks, threads, vector))

        def launch(x, weight, bias, running_mean, running_var, mean_out, rstd_out):
            means = torch.empty((self.C, splits), device=x.device, dtype=torch.float32)
            m2s = torch.empty_like(means)
            coef = torch.empty((self.C, 4), device=x.device, dtype=torch.float32)
            stats(x, means, m2s)
            finalize(means, m2s, weight, bias, running_mean, running_var, mean_out, rstd_out, coef)
            return apply(x, coef)

        return launch

    def forward(self, x, running_mean, running_var, weight, bias):
        if self.held_plain is not None:
            y, mean, rstd = self.program(self._compile_held_plain)(x.view(x.shape[0], self.C, -1))
            return y.view(x.shape), mean, rstd
        return super().forward(x, running_mean, running_var, weight, bias)
