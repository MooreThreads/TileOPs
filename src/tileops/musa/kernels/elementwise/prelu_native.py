import functools

import tilelang
import tilelang.language as T

from tileops._kernels.elementwise.prelu import PReLUFwdKernel as _UpstreamPReLUFwdKernel


@functools.lru_cache(maxsize=32)
def _make_prelu_kernel(N, dtype, C, inner_size, threads=256, npt=8):
    """Build PReLU kernel: y = x if x > 0 else weight[channel] * x.

    Weight is per-channel. Channel index follows PyTorch convention:
    for flat index ``idx``, channel = (idx // inner_size) % C, where
    ``inner_size`` is the product of all dimensions after the channel dim.

    Input and output move through register fragments; the weight is gathered
    per element, since its length is C rather than N.
    """

    @tilelang.jit(out_idx=[2])
    def kernel(threads, num_per_thread):
        block_size = threads * num_per_thread

        @T.prim_func
        def main(
            x: T.Tensor((N,), dtype),
            weight: T.Tensor((C,), dtype),
            y: T.Tensor((N,), dtype),
        ):
            with T.Kernel(T.ceildiv(N, block_size), threads=threads) as bx:
                x_reg = T.alloc_fragment((block_size,), dtype)
                y_reg = T.alloc_fragment((block_size,), dtype)
                T.copy(x[bx * block_size : (bx + 1) * block_size], x_reg)
                for i, j in T.Parallel(threads, num_per_thread):
                    k = i * num_per_thread + j
                    idx = bx * block_size + k
                    val = x_reg[k]
                    ch = (idx // inner_size) % C
                    zero = T.cast(0, val.dtype)
                    y_reg[k] = T.if_then_else(val > zero, val, weight[ch] * val)
                T.copy(y_reg, y[bx * block_size : (bx + 1) * block_size])

        return main

    return kernel


class PReLUFwdKernel(_UpstreamPReLUFwdKernel):
    @staticmethod
    def _builder_fn():
        return _make_prelu_kernel
