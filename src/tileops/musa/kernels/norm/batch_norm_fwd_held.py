import functools
import math

import tilelang
import tilelang.language as T


@functools.lru_cache(maxsize=16)
def batch_norm_held_samples(batch, channels, eps, momentum):
    samples_per_warp = 8
    tiles = (batch + samples_per_warp - 1) // samples_per_warp

    @tilelang.jit(out_idx=[5], compile_flags=["-O3"])
    def kernel():
        @T.prim_func
        def main(
            x: T.Tensor((batch, channels, 1), "float16"),
            weight: T.Tensor((channels,), "float32"),
            bias: T.Tensor((channels,), "float32"),
            running_mean: T.Tensor((channels,), "float32"),
            running_var: T.Tensor((channels,), "float32"),
            y: T.Tensor((batch, channels, 1), "float16"),
            mean_out: T.Tensor((channels,), "float32"),
            invstd_out: T.Tensor((channels,), "float32"),
        ):
            with T.Kernel(channels // 8, threads=64) as block:
                lane = T.get_thread_binding()
                channel = (block * 2 + lane // 32) * 4 + lane % 4
                sample = (lane % 32) // 4
                values = T.alloc_local((tiles,), "float32")
                total = T.alloc_var("float32", 0.0)
                squares = T.alloc_var("float32", 0.0)
                scale = weight[channel]
                shift = bias[channel]
                old_mean = T.alloc_var("float32", 0.0)
                old_var = T.alloc_var("float32", 0.0)
                if sample == 0:
                    old_mean = running_mean[channel]
                    old_var = running_var[channel]
                for tile in T.unroll(tiles):
                    index = tile * samples_per_warp + sample
                    if batch % samples_per_warp == 0 or index < batch:
                        value = T.cast(x[index, channel, 0], "float32")
                        values[tile] = value
                        total += value
                for stage in T.unroll(3):
                    total += T.shfl_xor(total, 4 << stage)
                mean = total * (1.0 / batch)
                for tile in T.unroll(tiles):
                    if batch % samples_per_warp == 0 or tile * samples_per_warp + sample < batch:
                        values[tile] -= mean
                        squares += values[tile] * values[tile]
                for stage in T.unroll(3):
                    squares += T.shfl_xor(squares, 4 << stage)
                var = squares * (1.0 / batch)
                rstd = T.rsqrt(var + eps)
                for tile in T.unroll(tiles):
                    index = tile * samples_per_warp + sample
                    if batch % samples_per_warp == 0 or index < batch:
                        y[index, channel, 0] = T.cast(
                            values[tile] * rstd * scale + shift, "float16"
                        )
                if sample == 0:
                    mean_out[channel] = mean
                    invstd_out[channel] = rstd
                    running_mean[channel] = (1 - momentum) * old_mean + momentum * mean
                    running_var[channel] = (1 - momentum) * old_var + (
                        momentum * batch / (batch - 1)
                    ) * var

        return main

    return kernel()


@functools.lru_cache(maxsize=16)
def batch_norm_held_spatial(batch, channels, spatial, dtype, eps, momentum, threads=256):
    width = 4 if dtype == "float32" else 8
    batch_vectors = spatial // width
    vectors = batch * batch_vectors
    panels = -(-vectors // threads)
    length = batch * spatial
    inv_length = 1.0 / length
    normalize = math.sqrt(inv_length) if dtype != "float16" else 1.0
    final_scale = 1.0 if dtype != "float16" else inv_length

    @tilelang.jit(out_idx=[5], compile_flags=["-O3"])
    def kernel():
        @T.prim_func
        def main(
            x: T.Tensor((batch, channels, spatial), dtype),
            weight: T.Tensor((channels,), "float32"),
            bias: T.Tensor((channels,), "float32"),
            running_mean: T.Tensor((channels,), "float32"),
            running_var: T.Tensor((channels,), "float32"),
            y: T.Tensor((batch, channels, spatial), dtype),
            mean_out: T.Tensor((channels,), "float32"),
            invstd_out: T.Tensor((channels,), "float32"),
        ):
            with T.Kernel(channels, threads=threads) as channel:
                lane = T.get_thread_binding()
                held = T.alloc_local((panels, width), dtype)
                partial = T.alloc_fragment((1, threads), "float32")
                summed = T.alloc_fragment((1,), "float32")
                subtotal = T.alloc_var("float32", 0.0)
                for panel in T.unroll(panels):
                    vector = panel * threads + lane
                    if vectors % threads == 0 or vector < vectors:
                        sample = vector // batch_vectors
                        col = vector % batch_vectors * width
                        for element in T.vectorized(width):
                            held[panel, element] = x[sample, channel, col + element]
                        for element in T.unroll(width):
                            subtotal += T.cast(held[panel, element], "float32") * inv_length
                for _, thread in T.Parallel(1, threads):
                    partial[0, thread] = subtotal
                T.reduce_sum(partial, summed, dim=1)
                mean = summed[0]
                sub_square = T.alloc_var("float32", 0.0)
                for panel in T.unroll(panels):
                    if vectors % threads == 0 or panel * threads + lane < vectors:
                        for element in T.unroll(width):
                            delta = (T.cast(held[panel, element], "float32") - mean) * normalize
                            sub_square += delta * delta
                for _, thread in T.Parallel(1, threads):
                    partial[0, thread] = sub_square
                T.reduce_sum(partial, summed, dim=1)
                var = summed[0] * final_scale
                rstd = T.rsqrt(var + eps)
                scale = rstd * weight[channel]
                shift = bias[channel]
                if lane == 0:
                    mean_out[channel] = mean
                    invstd_out[channel] = rstd
                    running_mean[channel] = (1 - momentum) * running_mean[channel] + momentum * mean
                    running_var[channel] = (1 - momentum) * running_var[channel] + (
                        momentum * length / (length - 1)
                    ) * var
                for panel in T.unroll(panels):
                    vector = panel * threads + lane
                    if vectors % threads == 0 or vector < vectors:
                        sample = vector // batch_vectors
                        col = vector % batch_vectors * width
                        for element in T.vectorized(width):
                            delta = T.cast(held[panel, element], "float32") - mean
                            y[sample, channel, col + element] = T.cast(delta * scale + shift, dtype)

        return main

    return kernel()
