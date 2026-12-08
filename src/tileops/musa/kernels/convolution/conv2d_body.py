"""MUSA bodies for the Conv2d kernels."""

import functools

import tilelang
import tilelang.language as T

from tileops._kernels.build_target import current_target
from tileops.musa.kernels.convolution.conv2d_tme import conv2d_tme_program, conv2d_tme_schedule

__all__ = [
    "musa_conv2d_1x1_kernel",
    "musa_conv2d_group_kernel",
    "musa_conv2d_kernel",
]


@functools.lru_cache(maxsize=32)
def musa_conv2d_1x1_kernel(
    n: int,
    c_in: int,
    h: int,
    w: int,
    c_out: int,
    stride_h: int,
    stride_w: int,
    pad_h: int,
    pad_w: int,
    has_bias: bool,
    dtype: str = "float16",
):
    # Swizzle panel: a power of two so the block remap divides by shift, and the
    # narrowest one because long grids lose as it widens.
    swizzle_panel = 2
    accum_dtype = "float"
    if stride_h != 1 or stride_w != 1 or pad_h != 0 or pad_w != 0:
        raise ValueError("Conv2d1x1Kernel requires stride=1 and padding=0")
    hw = h * w
    shape = (n, c_in, h, w, c_out)
    geometry = (1, 1, 1, 1, 0, 0, 1, 1)

    @tilelang.jit(out_idx=[2], compile_flags=["-O3", "-DENABLE_BF16"])
    def _conv2d_1x1_func(
        block_m: int,
        block_n: int,
        block_k: int,
        num_stages: int,
        threads: int,
        enable_rasterization: bool,
    ):
        full_m = c_out % block_m == 0
        full_k = c_in % block_k == 0
        full_n = hw % block_n == 0

        @T.macro
        def _conv2d_1x1_body(x, weight, out, bias):
            x_flat = T.Tensor((n, c_in, hw), dtype, x.data)
            out_flat = T.Tensor((n, c_out, hw), dtype, out.data)
            with T.Kernel(
                T.ceildiv(hw, block_n),
                T.ceildiv(c_out, block_m),
                n,
                threads=threads,
            ) as (bx, by, bz):
                weight_shared = T.alloc_shared((block_m, block_k), dtype)
                data_shared = T.alloc_shared((block_k, block_n), dtype)
                out_shared = T.alloc_shared((block_m, block_n), dtype)
                out_local = T.alloc_fragment((block_m, block_n), accum_dtype)

                T.use_swizzle(swizzle_panel, enable=enable_rasterization)
                T.clear(out_local)

                for k_iter in T.Pipelined(T.ceildiv(c_in, block_k), num_stages=num_stages):
                    if full_m and full_k:
                        T.copy(weight[by * block_m, k_iter * block_k], weight_shared)
                    else:
                        for i, k in T.Parallel(block_m, block_k):
                            oc = by * block_m + i
                            ci = k_iter * block_k + k
                            weight_shared[i, k] = T.if_then_else(
                                (oc < c_out) & (ci < c_in),
                                weight[oc, ci],
                                T.cast(0.0, dtype),
                            )
                    if full_k and full_n:
                        T.copy(x_flat[bz, k_iter * block_k, bx * block_n], data_shared)
                    else:
                        for k, j in T.Parallel(block_k, block_n):
                            ci = k_iter * block_k + k
                            hw_idx = bx * block_n + j
                            data_shared[k, j] = T.if_then_else(
                                (ci < c_in) & (hw_idx < hw),
                                x_flat[bz, ci, hw_idx],
                                T.cast(0.0, dtype),
                            )
                    T.gemm(weight_shared, data_shared, out_local)

                for i, j in T.Parallel(block_m, block_n):
                    oc = by * block_m + i
                    hw_idx = bx * block_n + j
                    if has_bias:
                        out_shared[i, j] = T.if_then_else(
                            (oc < c_out) & (hw_idx < hw),
                            T.cast(out_local[i, j] + T.cast(bias[oc], accum_dtype), dtype),
                            T.cast(0.0, dtype),
                        )
                    else:
                        out_shared[i, j] = T.if_then_else(
                            (oc < c_out) & (hw_idx < hw),
                            T.cast(out_local[i, j], dtype),
                            T.cast(0.0, dtype),
                        )

                if full_m and full_n:
                    T.copy(out_shared, out_flat[bz, by * block_m, bx * block_n])
                else:
                    for i, j in T.Parallel(block_m, block_n):
                        oc = by * block_m + i
                        hw_idx = bx * block_n + j
                        if (oc < c_out) & (hw_idx < hw):
                            out_flat[bz, oc, hw_idx] = out_shared[i, j]

        if has_bias:

            @T.prim_func
            def _conv2d_1x1_bias_main(
                x: T.Tensor((n, c_in, h, w), dtype),  # type: ignore
                weight: T.Tensor((c_out, c_in), dtype),  # type: ignore
                out: T.Tensor((n, c_out, h, w), dtype),  # type: ignore
                bias: T.Tensor((c_out,), dtype),  # type: ignore
            ):
                _conv2d_1x1_body(x, weight, out, bias)

            return _conv2d_1x1_bias_main

        @T.prim_func
        def _conv2d_1x1_main(
            x: T.Tensor((n, c_in, h, w), dtype),  # type: ignore
            weight: T.Tensor((c_out, c_in), dtype),  # type: ignore
            out: T.Tensor((n, c_out, h, w), dtype),  # type: ignore
        ):
            _conv2d_1x1_body(x, weight, out, None)

        return _conv2d_1x1_main

    def build(**config):
        if current_target().arch == 31:
            schedule = conv2d_tme_schedule(shape, geometry, dtype)
            if schedule is not None:
                return conv2d_tme_program(shape, geometry, dtype, has_bias, schedule)
        return _conv2d_1x1_func(**config)

    return build


@functools.lru_cache(maxsize=32)
def musa_conv2d_kernel(
    n: int,
    c_in: int,
    h: int,
    w: int,
    c_out: int,
    kernel_h: int,
    kernel_w: int,
    stride_h: int,
    stride_w: int,
    pad_h: int,
    pad_w: int,
    dilation_h: int,
    dilation_w: int,
    has_bias: bool,
    dtype: str = "float16",
    pad_h_end: int | None = None,
    pad_w_end: int | None = None,
):
    # Swizzle panel: a power of two so the block remap divides by shift, and the
    # narrowest one because long grids lose as it widens.
    swizzle_panel = 2
    # The end of each axis may pad more than the start; unset, it pads the same.
    pad_h_end = pad_h if pad_h_end is None else pad_h_end
    pad_w_end = pad_w if pad_w_end is None else pad_w_end
    accum_dtype = "float"
    out_h = (h + pad_h + pad_h_end - dilation_h * (kernel_h - 1) - 1) // stride_h + 1
    out_w = (w + pad_w + pad_w_end - dilation_w * (kernel_w - 1) - 1) // stride_w + 1
    k_total = kernel_h * kernel_w * c_in
    shape = (n, c_in, h, w, c_out)
    geometry = (kernel_h, kernel_w, stride_h, stride_w, pad_h, pad_w, dilation_h, dilation_w)

    # Re-enable automatic async copy once TileLang lowers scalar cp.async
    # widening for vectorized manual data loads. Keep weight T.copy eligible for TMA.
    @tilelang.jit(
        out_idx=[2],
        compile_flags=["-O3", "-DENABLE_BF16"],
        pass_configs={"tl.enable_async_copy": False},
    )
    def _conv2d_func(
        block_m: int,
        block_n: int,
        block_k: int,
        num_stages: int,
        threads: int,
        enable_rasterization: bool,
    ):
        full_m = c_out % block_m == 0
        full_k = k_total % block_k == 0
        full_n = (out_h * out_w) % block_n == 0

        @T.macro
        def _conv2d_body(x, weight, out, bias):
            out_hw = out_h * out_w
            with T.Kernel(
                T.ceildiv(out_hw, block_n),
                T.ceildiv(c_out, block_m),
                n,
                threads=threads,
            ) as (bx, by, bz):
                weight_shared = T.alloc_shared((block_m, block_k), dtype)
                data_shared = T.alloc_shared((block_k, block_n), dtype)
                out_local = T.alloc_fragment((block_m, block_n), accum_dtype)
                out_shared = T.alloc_shared((block_m, block_n), dtype)

                weight_flat = T.Tensor((c_out, k_total), dtype, weight.data)
                out_flat = T.Tensor((n, c_out, out_hw), dtype, out.data)

                T.use_swizzle(swizzle_panel, enable=enable_rasterization)
                T.clear(out_local)

                for k_iter in T.Pipelined(T.ceildiv(k_total, block_k), num_stages=num_stages):
                    for i, j in T.Parallel(block_k, block_n):
                        k_idx = k_iter * block_k + i
                        spatial_idx = bx * block_n + j
                        ci = k_idx // (kernel_h * kernel_w)
                        kernel_idx = k_idx % (kernel_h * kernel_w)
                        kh = kernel_idx // kernel_w
                        kw = kernel_idx % kernel_w
                        oh = spatial_idx // out_w
                        ow = spatial_idx % out_w
                        ih = oh * stride_h + kh * dilation_h - pad_h
                        iw = ow * stride_w + kw * dilation_w - pad_w
                        in_bound = (
                            (spatial_idx < out_hw)
                            & (k_idx < k_total)
                            & (ih >= 0)
                            & (iw >= 0)
                            & (ih < h)
                            & (iw < w)
                        )
                        data_shared[i, j] = T.if_then_else(
                            in_bound,
                            x[bz, ci, ih, iw],
                            T.cast(0.0, dtype),
                        )

                    if full_m and full_k:
                        T.copy(weight_flat[by * block_m, k_iter * block_k], weight_shared)
                    else:
                        for i, k in T.Parallel(block_m, block_k):
                            oc = by * block_m + i
                            k_idx = k_iter * block_k + k
                            weight_shared[i, k] = T.if_then_else(
                                (oc < c_out) & (k_idx < k_total),
                                weight_flat[oc, k_idx],
                                T.cast(0.0, dtype),
                            )

                    T.gemm(weight_shared, data_shared, out_local)

                for i, j in T.Parallel(block_m, block_n):
                    oc = by * block_m + i
                    spatial_idx = bx * block_n + j
                    if has_bias:
                        out_shared[i, j] = T.if_then_else(
                            (oc < c_out) & (spatial_idx < out_hw),
                            T.cast(out_local[i, j] + T.cast(bias[oc], accum_dtype), dtype),
                            T.cast(0.0, dtype),
                        )
                    else:
                        out_shared[i, j] = T.if_then_else(
                            (oc < c_out) & (spatial_idx < out_hw),
                            T.cast(out_local[i, j], dtype),
                            T.cast(0.0, dtype),
                        )

                if full_m and full_n:
                    T.copy(out_shared, out_flat[bz, by * block_m, bx * block_n])
                else:
                    for i, j in T.Parallel(block_m, block_n):
                        oc = by * block_m + i
                        spatial_idx = bx * block_n + j
                        if (oc < c_out) & (spatial_idx < out_hw):
                            out_flat[bz, oc, spatial_idx] = out_shared[i, j]

        if has_bias:

            @T.prim_func
            def _conv2d_bias_main(
                x: T.Tensor((n, c_in, h, w), dtype),  # type: ignore
                weight: T.Tensor((c_out, c_in, kernel_h, kernel_w), dtype),  # type: ignore
                out: T.Tensor((n, c_out, out_h, out_w), dtype),  # type: ignore
                bias: T.Tensor((c_out,), dtype),  # type: ignore
            ):
                _conv2d_body(x, weight, out, bias)

            return _conv2d_bias_main

        @T.prim_func
        def _conv2d_main(
            x: T.Tensor((n, c_in, h, w), dtype),  # type: ignore
            weight: T.Tensor((c_out, c_in, kernel_h, kernel_w), dtype),  # type: ignore
            out: T.Tensor((n, c_out, out_h, out_w), dtype),  # type: ignore
        ):
            _conv2d_body(x, weight, out, None)

        return _conv2d_main

    def build(**config):
        if (pad_h, pad_w) == (pad_h_end, pad_w_end) and current_target().arch == 31:
            schedule = conv2d_tme_schedule(shape, geometry, dtype)
            if schedule is not None:
                return conv2d_tme_program(shape, geometry, dtype, has_bias, schedule)
        return _conv2d_func(**config)

    return build


@functools.lru_cache(maxsize=64)
def musa_conv2d_group_kernel(
    n: int,
    c_in: int,
    h: int,
    w: int,
    c_out: int,
    kernel_h: int,
    kernel_w: int,
    stride_h: int,
    stride_w: int,
    pad_h: int,
    pad_w: int,
    dilation_h: int,
    dilation_w: int,
    has_bias: bool,
    dtype: str = "float16",
    groups: int = 1,
    c_in_g: int = 0,
    c_out_g: int = 0,
    pad_h_end: int | None = None,
    pad_w_end: int | None = None,
):
    # Swizzle panel: a power of two so the block remap divides by shift, and the
    # narrowest one because long grids lose as it widens.
    swizzle_panel = 2
    # The end of each axis may pad more than the start; unset, it pads the same.
    pad_h_end = pad_h if pad_h_end is None else pad_h_end
    pad_w_end = pad_w if pad_w_end is None else pad_w_end
    accum_dtype = "float"
    out_h = (h + pad_h + pad_h_end - dilation_h * (kernel_h - 1) - 1) // stride_h + 1
    out_w = (w + pad_w + pad_w_end - dilation_w * (kernel_w - 1) - 1) // stride_w + 1
    out_hw = out_h * out_w
    c_in_g = c_in_g if c_in_g > 0 else c_in // groups
    c_out_g = c_out_g if c_out_g > 0 else c_out // groups
    k_total = kernel_h * kernel_w * c_in_g

    @tilelang.jit(
        out_idx=[2],
        compile_flags=["-O3", "-DENABLE_BF16"],
        pass_configs={"tl.enable_async_copy": False},
    )
    def _conv2d_group_func(
        block_m: int,
        block_n: int,
        block_k: int,
        num_stages: int,
        threads: int,
        enable_rasterization: bool,
    ):
        full_group_m = c_out_g % block_m == 0
        full_k = k_total % block_k == 0
        full_n = out_hw % block_n == 0

        @T.macro
        def _conv2d_group_body(x, weight, out, bias):
            with T.Kernel(
                T.ceildiv(out_hw, block_n),
                T.ceildiv(c_out_g, block_m),
                n * groups,
                threads=threads,
            ) as (bx, by, bz):
                weight_shared = T.alloc_shared((block_m, block_k), dtype)
                data_shared = T.alloc_shared((block_k, block_n), dtype)
                out_local = T.alloc_fragment((block_m, block_n), accum_dtype)
                out_shared = T.alloc_shared((block_m, block_n), dtype)

                # k runs over (c_in_g, kernel_h, kernel_w) in that order, which is how the
                # weight is already laid out, so staging it is a tile copy rather than a
                # gather. The rows past this group's c_out_g read the next group's weights;
                # the epilogue masks the accumulator rows they feed.
                weight_flat = T.Tensor((c_out, k_total), dtype, weight.data)
                out_flat = T.Tensor((n, c_out, out_hw), dtype, out.data)

                T.use_swizzle(swizzle_panel, enable=enable_rasterization)
                T.clear(out_local)

                batch_id = bz // groups
                group_id = bz % groups
                oc_base = group_id * c_out_g + by * block_m

                for k_iter in T.Pipelined(T.ceildiv(k_total, block_k), num_stages=num_stages):
                    if full_group_m and full_k:
                        T.copy(weight_flat[oc_base, k_iter * block_k], weight_shared)
                    else:
                        for i, k in T.Parallel(block_m, block_k):
                            oc = oc_base + i
                            k_idx = k_iter * block_k + k
                            weight_shared[i, k] = T.if_then_else(
                                (oc < c_out) & (k_idx < k_total),
                                weight_flat[oc, k_idx],
                                T.cast(0.0, dtype),
                            )

                    for k, j in T.Parallel(block_k, block_n):
                        k_idx = k_iter * block_k + k
                        spatial_idx = bx * block_n + j
                        ci_g = k_idx // (kernel_h * kernel_w)
                        ci = group_id * c_in_g + ci_g
                        kernel_idx = k_idx % (kernel_h * kernel_w)
                        kh = kernel_idx // kernel_w
                        kw = kernel_idx % kernel_w
                        oh = spatial_idx // out_w
                        ow = spatial_idx % out_w
                        ih = oh * stride_h + kh * dilation_h - pad_h
                        iw = ow * stride_w + kw * dilation_w - pad_w
                        data_shared[k, j] = T.if_then_else(
                            (spatial_idx < out_hw)
                            & (k_idx < k_total)
                            & (ih >= 0)
                            & (iw >= 0)
                            & (ih < h)
                            & (iw < w),
                            x[batch_id, ci, ih, iw],
                            T.cast(0.0, dtype),
                        )

                    T.gemm(weight_shared, data_shared, out_local)

                for i, j in T.Parallel(block_m, block_n):
                    oc_g = by * block_m + i
                    oc = group_id * c_out_g + oc_g
                    spatial_idx = bx * block_n + j
                    if has_bias:
                        out_shared[i, j] = T.if_then_else(
                            (oc_g < c_out_g) & (spatial_idx < out_hw),
                            T.cast(out_local[i, j] + T.cast(bias[oc], accum_dtype), dtype),
                            T.cast(0.0, dtype),
                        )
                    else:
                        out_shared[i, j] = T.if_then_else(
                            (oc_g < c_out_g) & (spatial_idx < out_hw),
                            T.cast(out_local[i, j], dtype),
                            T.cast(0.0, dtype),
                        )

                if full_group_m and full_n:
                    # The tile ends on this group's last channel, so the copy cannot spill
                    # into the next group's rows.
                    T.copy(out_shared, out_flat[batch_id, oc_base, bx * block_n])
                else:
                    for i, j in T.Parallel(block_m, block_n):
                        oc_g = by * block_m + i
                        oc = group_id * c_out_g + oc_g
                        spatial_idx = bx * block_n + j
                        oh = spatial_idx // out_w
                        ow = spatial_idx % out_w
                        if oc_g < c_out_g and spatial_idx < out_hw:
                            out[batch_id, oc, oh, ow] = out_shared[i, j]

        if has_bias:

            @T.prim_func
            def _conv2d_group_bias_main(
                x: T.Tensor((n, c_in, h, w), dtype),  # type: ignore
                weight: T.Tensor((c_out, c_in_g, kernel_h, kernel_w), dtype),  # type: ignore
                out: T.Tensor((n, c_out, out_h, out_w), dtype),  # type: ignore
                bias: T.Tensor((c_out,), dtype),  # type: ignore
            ):
                _conv2d_group_body(x, weight, out, bias)

            return _conv2d_group_bias_main

        @T.prim_func
        def _conv2d_group_main(
            x: T.Tensor((n, c_in, h, w), dtype),  # type: ignore
            weight: T.Tensor((c_out, c_in_g, kernel_h, kernel_w), dtype),  # type: ignore
            out: T.Tensor((n, c_out, out_h, out_w), dtype),  # type: ignore
        ):
            _conv2d_group_body(x, weight, out, None)

        return _conv2d_group_main

    return _conv2d_group_func
