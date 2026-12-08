import tilelang
from tilelang import language as T

from tileops._kernels.constants import VECTOR_ACCESS_BYTES
from tileops._kernels.pool.avg_pool1d import AvgPool1dKernel as _UpstreamAvgPool1dKernel
from tileops._kernels.pool.avg_pool1d import AvgPoolWindow
from tileops._kernels.pool.common import ACCUM_DTYPE


def _avg_pool1d_kernel_musa(window: AvgPoolWindow, dtype: str):
    """One block per row tile, the stretch it pools staged in shared memory."""
    (l_in,), (kernel_l,), (stride_l,), (pad_l,) = (
        window.size,
        window.kernel,
        window.stride,
        window.pad,
    )
    (out_l,) = window.out
    rows = window.rows
    count_include_pad = window.count_include_pad
    whole_window_divides = window.whole_window_divides

    @tilelang.jit(out_idx=[1], compile_flags=["-O3", "-DENABLE_BF16"])
    def _avg_pool1d_musa_func(block_ol: int, threads: int):
        @T.prim_func
        def _avg_pool1d_musa_main(
            x: T.Tensor((rows, l_in), dtype),  # type: ignore
            out: T.Tensor((rows, out_l), dtype),  # type: ignore
        ):
            with T.Kernel((out_l + block_ol - 1) // block_ol, rows, threads=threads) as (
                bx,
                by,
            ):
                for j in T.Parallel(block_ol):
                    ol = bx * block_ol + j
                    if ol < out_l:
                        total = T.alloc_var(T.float32)
                        total = T.cast(0.0, ACCUM_DTYPE)
                        start = ol * stride_l - pad_l
                        for k in T.serial(kernel_l):
                            idx = start + k
                            if (idx >= 0) and (idx < l_in):
                                total += T.cast(x[by, idx], ACCUM_DTYPE)
                        if whole_window_divides:
                            divisor = kernel_l
                        elif count_include_pad:
                            divisor = T.max(
                                T.min(start + kernel_l, l_in + pad_l) - T.max(start, -pad_l),
                                1,
                            )
                        else:
                            divisor = T.max(
                                T.min(start + kernel_l, l_in) - T.max(start, 0),
                                1,
                            )
                        out[by, ol] = T.cast(total / T.cast(divisor, ACCUM_DTYPE), dtype)

        return _avg_pool1d_musa_main

    return _avg_pool1d_musa_func


@tilelang.jit(out_idx=[1], target="musa", compile_flags=["-O3", "-DENABLE_BF16"])
def _avg_pool1d_lane_window_musa(window: AvgPoolWindow, dtype: str, run: int):
    (length,), (kernel_l,), (stride_l,), (pad_l,) = (
        window.size,
        window.kernel,
        window.stride,
        window.pad,
    )
    (out_l,) = window.out
    groups = length // run
    slots = run // stride_l
    halo_right = max(0, kernel_l - stride_l - pad_l)
    counted_pad = pad_l if window.count_include_pad else 0
    threads = 128 if slots >= 4 else 256

    @T.prim_func
    def main(
        source: T.Tensor((window.rows, length), dtype),
        output: T.Tensor((window.rows, out_l), dtype),
    ):
        with T.Kernel(T.ceildiv(groups, threads), window.rows, threads=threads) as (block, row):
            group = block * threads + T.get_thread_binding()
            if groups % threads == 0 or group < groups:
                start = group * run
                values = T.alloc_local((run,), dtype)
                taps = T.alloc_local((pad_l + run + halo_right,), "float32")
                means = T.alloc_local((slots,), dtype)
                for index in T.vectorized(run):
                    values[index] = source[row, start + index]
                for index in T.unroll(run):
                    taps[pad_l + index] = T.cast(values[index], "float32")
                for index in T.unroll(pad_l):
                    taps[index] = T.if_then_else(
                        group > 0, T.cast(source[row, start - pad_l + index], "float32"), 0.0
                    )
                for index in T.unroll(halo_right):
                    taps[pad_l + run + index] = T.if_then_else(
                        group + 1 < groups,
                        T.cast(source[row, start + run + index], "float32"),
                        0.0,
                    )
                for slot in T.unroll(slots):
                    total = T.alloc_var("float32", init=0.0)
                    for tap in T.unroll(kernel_l):
                        total += taps[slot * stride_l + tap]
                    left = T.max(0, pad_l - slot * stride_l - counted_pad)
                    right = T.max(0, slot * stride_l - pad_l + kernel_l - run - counted_pad)
                    mean = T.alloc_var("float32")
                    if groups == 1:
                        mean = total / T.cast(kernel_l - left - right, "float32")
                    else:
                        mean = total / T.cast(kernel_l, "float32")
                        if left > 0:
                            mean = T.if_then_else(
                                group == 0, total / T.cast(kernel_l - left, "float32"), mean
                            )
                        if right > 0:
                            mean = T.if_then_else(
                                group + 1 == groups,
                                total / T.cast(kernel_l - right, "float32"),
                                mean,
                            )
                    means[slot] = T.cast(mean, dtype)
                for slot in T.vectorized(slots):
                    output[row, group * slots + slot] = means[slot]

    return main


class AvgPool1dKernel(_UpstreamAvgPool1dKernel):
    devices = frozenset({"musa"})
    supported_archs = [31, 32]
    _build = staticmethod(_avg_pool1d_kernel_musa)

    def _compile(self, cfg, aligned):
        (length,), (kernel_l,), (stride_l,), (pad_l,) = (
            self.window.size,
            self.window.kernel,
            self.window.stride,
            self.window.pad,
        )
        run = VECTOR_ACCESS_BYTES // self.dtype.itemsize
        if (
            aligned
            and length % run == 0
            and run % stride_l == 0
            and self.window.out[0] * stride_l == length
            and max(pad_l, kernel_l - stride_l - pad_l) <= 2
        ):
            return _avg_pool1d_lane_window_musa(self.window, self.dtype_str, run)
        return super()._compile(cfg)

    def forward(self, x):
        self._require_devices(x=x)
        source = x.contiguous()
        run = VECTOR_ACCESS_BYTES // self.dtype.itemsize
        rows = self.program(self._compile, source.storage_offset() % run == 0)(
            source.view(self.window.rows, *self.window.size)
        )
        return rows.view(self.call.n, self.call.c_in, *self.window.out)
