"""MUSA bodies for the Conv3d kernels."""

import functools

import tilelang
import tilelang.language as T

from tileops.musa.kernels.convolution.conv3d_tme import conv3d_pack, conv3d_stem, conv3d_tme

__all__ = ["musa_conv3d_group_kernel", "musa_conv3d_kernel"]


def _conv3d_tme_schedule(c_in, c_out, in_volume, out_plane, depth, stride, dilation):
    if in_volume % 128 or c_in % 32 or c_out % 64:
        return None
    block_k = 64 if c_in % 64 == 0 else 32
    trim_depth = stride == 1 and out_plane % 128 == 0 and 2 * dilation >= depth
    if trim_depth:
        return 128, 64, block_k, 1, 128, True
    if stride > 1 and c_out % 128 == 0 and block_k == 64:
        return 256, 128, block_k, 2, 256, False
    stages = 3 if block_k == 32 else 2
    return 128, 64, block_k, stages, 128, False


@functools.lru_cache(maxsize=64)
def musa_conv3d_kernel(
    n: int,
    c_in: int,
    d_in: int,
    h_in: int,
    w_in: int,
    c_out: int,
    kernel_d: int,
    kernel_h: int,
    kernel_w: int,
    stride_d: int,
    stride_h: int,
    stride_w: int,
    pad_d: int,
    pad_h: int,
    pad_w: int,
    dilation_d: int,
    dilation_h: int,
    dilation_w: int,
    has_bias: bool,
    dtype: str = "float16",
    pad_d_end: int | None = None,
    pad_h_end: int | None = None,
    pad_w_end: int | None = None,
):
    # Swizzle panel: a power of two so the block remap divides by shift, and the
    # narrowest one because long grids lose as it widens.
    swizzle_panel = 2
    # The end of each axis may pad more than the start; unset, it pads the same.
    pad_d_end = pad_d if pad_d_end is None else pad_d_end
    pad_h_end = pad_h if pad_h_end is None else pad_h_end
    pad_w_end = pad_w if pad_w_end is None else pad_w_end
    accum_dtype = "float"
    out_d = (d_in + pad_d + pad_d_end - dilation_d * (kernel_d - 1) - 1) // stride_d + 1
    out_h = (h_in + pad_h + pad_h_end - dilation_h * (kernel_h - 1) - 1) // stride_h + 1
    out_w = (w_in + pad_w + pad_w_end - dilation_w * (kernel_w - 1) - 1) // stride_w + 1
    k_total = kernel_d * kernel_h * kernel_w * c_in

    if (
        dtype in ("float16", "bfloat16")
        and (kernel_d, kernel_h, kernel_w) == (3, 3, 3)
        and stride_d == stride_h == stride_w
        and dilation_d == dilation_h == dilation_w
        and pad_d == pad_h == pad_w == pad_d_end == pad_h_end == pad_w_end == dilation_d
    ):
        in_volume = d_in * h_in * w_in
        if stride_d == dilation_d == 1 and kernel_h * kernel_w * c_in <= 32 and c_out % 32 == 0:

            def compile_stem(**_config):
                return conv3d_stem(n, c_in, d_in, h_in, w_in, c_out, has_bias, dtype)

            return compile_stem
        tme_tile = _conv3d_tme_schedule(
            c_in, c_out, in_volume, out_h * out_w, d_in, stride_d, dilation_d
        )
        if tme_tile is not None:

            def compile_tme(**_config):
                pack = conv3d_pack(n, c_in, d_in, h_in, w_in, c_out, dtype)
                conv = conv3d_tme(
                    n,
                    c_in,
                    d_in,
                    h_in,
                    w_in,
                    c_out,
                    stride_d,
                    dilation_d,
                    pad_d,
                    has_bias,
                    dtype,
                    *tme_tile,
                )

                def run(x, weight, *bias):
                    return conv(*pack(x, weight), *bias)

                return run

            return compile_tme

    # Re-enable automatic async copy once TileLang lowers scalar cp.async
    # widening for vectorized manual data loads. Keep weight T.copy eligible for TMA.
    @tilelang.jit(
        out_idx=[2],
        compile_flags=["-O3", "-DENABLE_BF16"],
        pass_configs={"tl.enable_async_copy": False},
    )
    def _conv3d_func(
        block_m: int,
        block_n: int,
        block_k: int,
        num_stages: int,
        threads: int,
        enable_rasterization: bool,
    ):
        full_m = c_out % block_m == 0
        full_k = k_total % block_k == 0
        full_n = (out_d * out_h * out_w) % block_n == 0

        @T.macro
        def _conv3d_body(x, weight, out, bias):
            out_dhw = out_d * out_h * out_w
            with T.Kernel(
                T.ceildiv(out_dhw, block_n),
                T.ceildiv(c_out, block_m),
                n,
                threads=threads,
            ) as (bx, by, bz):
                weight_shared = T.alloc_shared((block_m, block_k), dtype)
                data_shared = T.alloc_shared((block_k, block_n), dtype)
                out_local = T.alloc_fragment((block_m, block_n), accum_dtype)
                out_shared = T.alloc_shared((block_m, block_n), dtype)

                weight_flat = T.Tensor((c_out, k_total), dtype, weight.data)
                out_flat = T.Tensor((n, c_out, out_dhw), dtype, out.data)

                T.use_swizzle(swizzle_panel, enable=enable_rasterization)
                T.clear(out_local)

                for k_iter in T.Pipelined(T.ceildiv(k_total, block_k), num_stages=num_stages):
                    for i, j in T.Parallel(block_k, block_n):
                        k_idx = k_iter * block_k + i
                        spatial_idx = bx * block_n + j
                        ci = k_idx // (kernel_d * kernel_h * kernel_w)
                        kernel_idx = k_idx % (kernel_d * kernel_h * kernel_w)
                        kd = kernel_idx // (kernel_h * kernel_w)
                        kh = (kernel_idx // kernel_w) % kernel_h
                        kw = kernel_idx % kernel_w
                        od = spatial_idx // (out_h * out_w)
                        oh = (spatial_idx // out_w) % out_h
                        ow = spatial_idx % out_w
                        id_ = od * stride_d + kd * dilation_d - pad_d
                        ih = oh * stride_h + kh * dilation_h - pad_h
                        iw = ow * stride_w + kw * dilation_w - pad_w
                        in_bound = (
                            (spatial_idx < out_dhw)
                            & (k_idx < k_total)
                            & (id_ >= 0)
                            & (ih >= 0)
                            & (iw >= 0)
                            & (id_ < d_in)
                            & (ih < h_in)
                            & (iw < w_in)
                        )
                        data_shared[i, j] = T.if_then_else(
                            in_bound,
                            x[bz, ci, id_, ih, iw],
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
                            (oc < c_out) & (spatial_idx < out_dhw),
                            T.cast(out_local[i, j] + T.cast(bias[oc], accum_dtype), dtype),
                            T.cast(0.0, dtype),
                        )
                    else:
                        out_shared[i, j] = T.if_then_else(
                            (oc < c_out) & (spatial_idx < out_dhw),
                            T.cast(out_local[i, j], dtype),
                            T.cast(0.0, dtype),
                        )

                if full_m and full_n:
                    T.copy(out_shared, out_flat[bz, by * block_m, bx * block_n])
                else:
                    for i, j in T.Parallel(block_m, block_n):
                        oc = by * block_m + i
                        spatial_idx = bx * block_n + j
                        if (oc < c_out) & (spatial_idx < out_dhw):
                            out_flat[bz, oc, spatial_idx] = out_shared[i, j]

        if has_bias:

            @T.prim_func
            def _conv3d_bias_main(
                x: T.Tensor((n, c_in, d_in, h_in, w_in), dtype),  # type: ignore
                weight: T.Tensor((c_out, c_in, kernel_d, kernel_h, kernel_w), dtype),  # type: ignore
                out: T.Tensor((n, c_out, out_d, out_h, out_w), dtype),  # type: ignore
                bias: T.Tensor((c_out,), dtype),  # type: ignore
            ):
                _conv3d_body(x, weight, out, bias)

            return _conv3d_bias_main

        @T.prim_func
        def _conv3d_main(
            x: T.Tensor((n, c_in, d_in, h_in, w_in), dtype),  # type: ignore
            weight: T.Tensor((c_out, c_in, kernel_d, kernel_h, kernel_w), dtype),  # type: ignore
            out: T.Tensor((n, c_out, out_d, out_h, out_w), dtype),  # type: ignore
        ):
            _conv3d_body(x, weight, out, None)

        return _conv3d_main

    return _conv3d_func


@functools.lru_cache(maxsize=64)
def musa_conv3d_group_kernel(
    n: int,
    c_in: int,
    d_in: int,
    h_in: int,
    w_in: int,
    c_out: int,
    kernel_d: int,
    kernel_h: int,
    kernel_w: int,
    stride_d: int,
    stride_h: int,
    stride_w: int,
    pad_d: int,
    pad_h: int,
    pad_w: int,
    dilation_d: int,
    dilation_h: int,
    dilation_w: int,
    has_bias: bool,
    dtype: str = "float16",
    groups: int = 1,
    c_in_g: int = 0,
    c_out_g: int = 0,
    pad_d_end: int | None = None,
    pad_h_end: int | None = None,
    pad_w_end: int | None = None,
):
    # Swizzle panel: a power of two so the block remap divides by shift, and the
    # narrowest one because long grids lose as it widens.
    swizzle_panel = 2
    # The end of each axis may pad more than the start; unset, it pads the same.
    pad_d_end = pad_d if pad_d_end is None else pad_d_end
    pad_h_end = pad_h if pad_h_end is None else pad_h_end
    pad_w_end = pad_w if pad_w_end is None else pad_w_end
    accum_dtype = "float"
    out_d = (d_in + pad_d + pad_d_end - dilation_d * (kernel_d - 1) - 1) // stride_d + 1
    out_h = (h_in + pad_h + pad_h_end - dilation_h * (kernel_h - 1) - 1) // stride_h + 1
    out_w = (w_in + pad_w + pad_w_end - dilation_w * (kernel_w - 1) - 1) // stride_w + 1
    out_dhw = out_d * out_h * out_w
    c_in_g = c_in_g if c_in_g > 0 else c_in // groups
    c_out_g = c_out_g if c_out_g > 0 else c_out // groups
    k_total = kernel_d * kernel_h * kernel_w * c_in_g

    @tilelang.jit(
        out_idx=[2],
        compile_flags=["-O3", "-DENABLE_BF16"],
        pass_configs={"tl.enable_async_copy": False},
    )
    def _conv3d_group_func(
        block_m: int,
        block_n: int,
        block_k: int,
        num_stages: int,
        threads: int,
        enable_rasterization: bool,
    ):
        full_group_m = c_out_g % block_m == 0
        full_k = k_total % block_k == 0
        full_n = out_dhw % block_n == 0

        @T.macro
        def _conv3d_group_body(x, weight, out, bias):
            with T.Kernel(
                T.ceildiv(out_dhw, block_n),
                T.ceildiv(c_out_g, block_m),
                n * groups,
                threads=threads,
            ) as (bx, by, bz):
                weight_shared = T.alloc_shared((block_m, block_k), dtype)
                data_shared = T.alloc_shared((block_k, block_n), dtype)
                out_local = T.alloc_fragment((block_m, block_n), accum_dtype)
                out_shared = T.alloc_shared((block_m, block_n), dtype)

                # k runs over (c_in_g, kernel_d, kernel_h, kernel_w) in that order, which is
                # how the weight is already laid out, so staging it is a tile copy rather
                # than a gather. The rows past this group's c_out_g read the next group's
                # weights; the epilogue masks the accumulator rows they feed.
                weight_flat = T.Tensor((c_out, k_total), dtype, weight.data)
                out_flat = T.Tensor((n, c_out, out_dhw), dtype, out.data)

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
                        ci_g = k_idx // (kernel_d * kernel_h * kernel_w)
                        ci = group_id * c_in_g + ci_g
                        kernel_idx = k_idx % (kernel_d * kernel_h * kernel_w)
                        kd = kernel_idx // (kernel_h * kernel_w)
                        kh = (kernel_idx // kernel_w) % kernel_h
                        kw = kernel_idx % kernel_w
                        od = spatial_idx // (out_h * out_w)
                        oh = (spatial_idx // out_w) % out_h
                        ow = spatial_idx % out_w
                        id_ = od * stride_d + kd * dilation_d - pad_d
                        ih = oh * stride_h + kh * dilation_h - pad_h
                        iw = ow * stride_w + kw * dilation_w - pad_w
                        data_shared[k, j] = T.if_then_else(
                            (spatial_idx < out_dhw)
                            & (k_idx < k_total)
                            & (id_ >= 0)
                            & (ih >= 0)
                            & (iw >= 0)
                            & (id_ < d_in)
                            & (ih < h_in)
                            & (iw < w_in),
                            x[batch_id, ci, id_, ih, iw],
                            T.cast(0.0, dtype),
                        )

                    T.gemm(weight_shared, data_shared, out_local)

                for i, j in T.Parallel(block_m, block_n):
                    oc_g = by * block_m + i
                    oc = group_id * c_out_g + oc_g
                    spatial_idx = bx * block_n + j
                    if has_bias:
                        out_shared[i, j] = T.if_then_else(
                            (oc_g < c_out_g) & (spatial_idx < out_dhw),
                            T.cast(out_local[i, j] + T.cast(bias[oc], accum_dtype), dtype),
                            T.cast(0.0, dtype),
                        )
                    else:
                        out_shared[i, j] = T.if_then_else(
                            (oc_g < c_out_g) & (spatial_idx < out_dhw),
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
                        od = spatial_idx // (out_h * out_w)
                        oh = (spatial_idx // out_w) % out_h
                        ow = spatial_idx % out_w
                        if oc_g < c_out_g and spatial_idx < out_dhw:
                            out[batch_id, oc, od, oh, ow] = out_shared[i, j]

        if has_bias:

            @T.prim_func
            def _conv3d_group_bias_main(
                x: T.Tensor((n, c_in, d_in, h_in, w_in), dtype),  # type: ignore
                weight: T.Tensor((c_out, c_in_g, kernel_d, kernel_h, kernel_w), dtype),  # type: ignore
                out: T.Tensor((n, c_out, out_d, out_h, out_w), dtype),  # type: ignore
                bias: T.Tensor((c_out,), dtype),  # type: ignore
            ):
                _conv3d_group_body(x, weight, out, bias)

            return _conv3d_group_bias_main

        @T.prim_func
        def _conv3d_group_main(
            x: T.Tensor((n, c_in, d_in, h_in, w_in), dtype),  # type: ignore
            weight: T.Tensor((c_out, c_in_g, kernel_d, kernel_h, kernel_w), dtype),  # type: ignore
            out: T.Tensor((n, c_out, out_d, out_h, out_w), dtype),  # type: ignore
        ):
            _conv3d_group_body(x, weight, out, None)

        return _conv3d_group_main

    return _conv3d_group_func
