"""MUSA bodies for the Conv1d kernels."""

import functools

import tilelang
import tilelang.language as T
import torch

__all__ = [
    "musa_conv1d_kernel",
    "musa_conv1d_pointwise_kernel",
    "musa_conv1d_unit_stride_kernel",
]


@functools.lru_cache(maxsize=64)
def musa_conv1d_kernel(
    n: int,
    c_in: int,
    l_in: int,
    c_out: int,
    kernel_l: int,
    stride_l: int,
    pad_left: int,
    dilation_l: int,
    out_l: int,
    has_bias: bool,
    dtype: str = "float16",
):
    # Swizzle panel: a power of two so the block remap divides by shift, and the
    # narrowest one because long grids lose as it widens.
    swizzle_panel = 2
    accum_dtype = "float"
    k_total = c_in * kernel_l
    filters, positions, padded_k = 64, 128, 32
    single_channel = (
        c_in == 1
        and pad_left == 0
        and out_l == (l_in - kernel_l) // stride_l + 1
        and dilation_l == 1
        and dtype in ("float16", "bfloat16")
    )
    single_channel_mma = single_channel and c_out >= filters and kernel_l <= padded_k

    @tilelang.jit(out_idx=[2], compile_flags=["-O3", "-DENABLE_BF16"])
    def _conv1d_func(
        block_m: int,
        block_n: int,
        block_k: int,
        num_stages: int,
        threads: int,
        enable_rasterization: bool,
    ):
        if single_channel and c_out < filters and kernel_l <= 8:

            @T.macro
            def _conv1d_single_channel_body(x, weight, out, bias):
                with T.Kernel(T.ceildiv(out_l, 256), T.ceildiv(c_out, 8), n, threads=128) as (
                    tile,
                    group,
                    batch,
                ):
                    lane = T.get_thread_binding()
                    samples = T.alloc_local((kernel_l,), accum_dtype)
                    for stripe in T.unroll(2):
                        position = tile * 256 + stripe * 128 + lane
                        if position < out_l:
                            for tap in T.unroll(kernel_l):
                                samples[tap] = T.cast(
                                    x[batch, 0, position * stride_l + tap], accum_dtype
                                )
                            for channel in T.unroll(8):
                                index = group * 8 + channel
                                if c_out % 8 == 0 or index < c_out:
                                    acc = T.alloc_var(accum_dtype, 0)
                                    for tap in T.unroll(kernel_l):
                                        acc = acc + samples[tap] * T.cast(
                                            weight[index, tap], accum_dtype
                                        )
                                    if has_bias:
                                        out[batch, index, position] = T.cast(
                                            acc + T.cast(bias[index], accum_dtype), dtype
                                        )
                                    else:
                                        out[batch, index, position] = T.cast(acc, dtype)

            if has_bias:

                @T.prim_func
                def _conv1d_single_channel_bias(
                    x: T.Tensor((n, c_in, l_in), dtype),
                    weight: T.Tensor((c_out, k_total), dtype),
                    out: T.Tensor((n, c_out, out_l), dtype),
                    bias: T.Tensor((c_out,), dtype),
                ):
                    _conv1d_single_channel_body(x, weight, out, bias)

                return _conv1d_single_channel_bias

            @T.prim_func
            def _conv1d_single_channel(
                x: T.Tensor((n, c_in, l_in), dtype),
                weight: T.Tensor((c_out, k_total), dtype),
                out: T.Tensor((n, c_out, out_l), dtype),
            ):
                _conv1d_single_channel_body(x, weight, out, None)

            return _conv1d_single_channel

        full_output = c_out % block_m == 0 and out_l % block_n == 0

        @T.macro
        def _single_channel_mma_body(x, weight, out, bias):
            with T.Kernel(
                T.ceildiv(out_l, positions), T.ceildiv(c_out, filters), n, threads=128
            ) as (bx, by, batch):
                lhs = T.alloc_shared((filters, padded_k), dtype)
                rhs = T.alloc_shared((padded_k, positions), dtype)
                acc = T.alloc_fragment((filters, positions), accum_dtype)
                values = T.alloc_fragment((filters, positions), dtype)
                for channel, tap in T.Parallel(filters, padded_k):
                    lhs[channel, tap] = T.if_then_else(
                        (tap < kernel_l) & (c_out % filters == 0 or by * filters + channel < c_out),
                        weight[by * filters + channel, tap],
                        T.cast(0, dtype),
                    )
                for tap, pos in T.Parallel(padded_k, positions):
                    rhs[tap, pos] = T.if_then_else(
                        (tap < kernel_l) & (bx * positions + pos < out_l),
                        x[batch, 0, (bx * positions + pos) * stride_l + tap],
                        T.cast(0, dtype),
                    )
                T.gemm(lhs, rhs, acc, clear_accum=True)
                if has_bias:
                    local_bias = T.alloc_shared((filters,), accum_dtype)
                    for channel in T.Parallel(filters):
                        local_bias[channel] = T.if_then_else(
                            c_out % filters == 0 or by * filters + channel < c_out,
                            T.cast(bias[by * filters + channel], accum_dtype),
                            T.cast(0, accum_dtype),
                        )
                    for channel, pos in T.Parallel(filters, positions):
                        values[channel, pos] = T.cast(
                            acc[channel, pos] + local_bias[channel], dtype
                        )
                else:
                    T.copy(acc, values)
                if c_out % filters == 0 and out_l >= positions:
                    T.copy(values, out[batch, by * filters, bx * positions], disable_tma=True)
                else:
                    for channel, pos in T.Parallel(filters, positions):
                        if by * filters + channel < c_out and bx * positions + pos < out_l:
                            out[batch, by * filters + channel, bx * positions + pos] = values[
                                channel, pos
                            ]

        @T.macro
        def _conv1d_body(x, weight_flat, out, bias):
            with T.Kernel(
                T.ceildiv(out_l, block_n),
                T.ceildiv(c_out, block_m),
                n,
                threads=threads,
            ) as (bx, by, bz):
                weight_shared = T.alloc_shared((block_m, block_k), dtype)
                data_shared = T.alloc_shared((block_k, block_n), dtype)
                out_local = T.alloc_fragment((block_m, block_n), accum_dtype)
                out_shared = T.alloc_shared((block_m, block_n), dtype)

                T.use_swizzle(swizzle_panel, enable=enable_rasterization)
                T.clear(out_local)

                tile_ol_start = bx * block_n
                tile_ol_end = tile_ol_start + block_n - 1
                tile_input_start = tile_ol_start * stride_l - pad_left
                tile_input_end = tile_ol_end * stride_l + (kernel_l - 1) * dilation_l - pad_left
                tile_spatial_full = (
                    (tile_ol_end < out_l) & (tile_input_start >= 0) & (tile_input_end < l_in)
                )

                for k_iter in T.Pipelined(T.ceildiv(k_total, block_k), num_stages=num_stages):
                    if k_total % block_k == 0 and c_out >= block_m:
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

                    for i, j in T.Parallel(block_k, block_n):
                        k_idx = k_iter * block_k + i
                        ol = bx * block_n + j
                        # k runs over (kernel_l, c_in): one k tile then covers a single
                        # tap across every input channel, which is one rectangle of x.
                        # The other order splits each tap across k tiles.
                        kw = k_idx // c_in
                        ci = k_idx % c_in
                        il = ol * stride_l + kw * dilation_l - pad_left
                        if tile_spatial_full & ((k_iter + 1) * block_k <= k_total):
                            data_shared[i, j] = x[bz, ci, il]
                        else:
                            in_bound = (k_idx < k_total) & (ol < out_l) & (il >= 0) & (il < l_in)
                            data_shared[i, j] = T.if_then_else(
                                in_bound,
                                x[bz, ci, il],
                                T.cast(0.0, dtype),
                            )

                    T.gemm(weight_shared, data_shared, out_local)

                for i, j in T.Parallel(block_m, block_n):
                    oc = by * block_m + i
                    ol = bx * block_n + j
                    if has_bias:
                        out_shared[i, j] = T.if_then_else(
                            (oc < c_out) & (ol < out_l),
                            T.cast(out_local[i, j] + T.cast(bias[oc], accum_dtype), dtype),
                            T.cast(0.0, dtype),
                        )
                    else:
                        out_shared[i, j] = T.if_then_else(
                            (oc < c_out) & (ol < out_l),
                            T.cast(out_local[i, j], dtype),
                            T.cast(0.0, dtype),
                        )

                if full_output:
                    T.copy(out_shared, out[bz, by * block_m, bx * block_n])
                else:
                    for i, j in T.Parallel(block_m, block_n):
                        oc = by * block_m + i
                        ol = bx * block_n + j
                        if (oc < c_out) & (ol < out_l):
                            out[bz, oc, ol] = out_shared[i, j]

        if has_bias:

            @T.prim_func
            def _conv1d_bias_main(
                x: T.Tensor((n, c_in, l_in), dtype),  # type: ignore
                weight_flat: T.Tensor((c_out, k_total), dtype),  # type: ignore
                out: T.Tensor((n, c_out, out_l), dtype),  # type: ignore
                bias: T.Tensor((c_out,), dtype),  # type: ignore
            ):
                if single_channel_mma:
                    _single_channel_mma_body(x, weight_flat, out, bias)
                else:
                    _conv1d_body(x, weight_flat, out, bias)

            return _conv1d_bias_main

        @T.prim_func
        def _conv1d_main(
            x: T.Tensor((n, c_in, l_in), dtype),  # type: ignore
            weight_flat: T.Tensor((c_out, k_total), dtype),  # type: ignore
            out: T.Tensor((n, c_out, out_l), dtype),  # type: ignore
        ):
            if single_channel_mma:
                _single_channel_mma_body(x, weight_flat, out, None)
            else:
                _conv1d_body(x, weight_flat, out, None)

        return _conv1d_main

    return _conv1d_func


@functools.lru_cache(maxsize=64)
def musa_conv1d_unit_stride_kernel(
    n: int,
    c_in: int,
    l_in: int,
    c_out: int,
    kernel_l: int,
    stride_l: int,
    pad_left: int,
    dilation_l: int,
    out_l: int,
    has_bias: bool,
    dtype: str = "float16",
):
    # Swizzle panel: a power of two so the block remap divides by shift, and the
    # narrowest one because long grids lose as it widens.
    swizzle_panel = 2
    if stride_l != 1:
        raise ValueError(f"_conv1d_unit_stride_kernel serves stride 1, got {stride_l}")
    accum_dtype = "float"
    element_bytes = torch.tensor([], dtype=getattr(torch, dtype)).element_size()
    k_total = c_in * kernel_l
    has_padding = pad_left != 0 or out_l != l_in - dilation_l * (kernel_l - 1)

    @tilelang.jit(
        out_idx=[2],
        compile_flags=["-O3", "-DENABLE_BF16"],
        pass_configs={"tl.disable_warp_specialized": has_padding},
    )
    def _conv1d_unit_stride_func(
        block_m: int,
        block_n: int,
        block_k: int,
        taps: int,
        num_stages: int,
        threads: int,
        enable_rasterization: bool,
    ):
        if taps not in (1, 2) or kernel_l % taps:
            raise ValueError(f"taps={taps} must be 1 or 2 and divide kernel_l={kernel_l}")
        channel_blocks = (c_in + block_k - 1) // block_k
        full_channels = c_in % block_k == 0
        full_output = c_out % block_m == 0 and out_l % block_n == 0

        @T.macro
        def _load_tap(
            x, weight_flat, weight_shared, data_shared, row0, kw, c0, by, bz, window_start, interior
        ):
            """Load tap ``kw``'s weight and x tiles into rows ``row0`` of the k tile."""
            # A tap's weight columns start kw * c_in elements in, a TMA source only
            # where that offset is 16-byte aligned.
            if full_channels:
                T.copy(
                    weight_flat[by * block_m, kw * c_in + c0],
                    weight_shared[0:block_m, row0 : row0 + block_k],
                    disable_tma=c_in * element_bytes % 16 != 0,
                )
            else:
                for i, k in T.Parallel(block_m, block_k):
                    oc = by * block_m + i
                    ci = c0 + k
                    weight_shared[i, row0 + k] = T.if_then_else(
                        (oc < c_out) & (ci < c_in),
                        weight_flat[oc, kw * c_in + ci],
                        T.cast(0.0, dtype),
                    )
            if full_channels and interior:
                # A tap shifts the window by one element, where no TMA box starts.
                T.copy(
                    x[bz, c0, window_start + kw * dilation_l],
                    data_shared[row0 : row0 + block_k, 0:block_n],
                    disable_tma=True,
                )
            else:
                for i, j in T.Parallel(block_k, block_n):
                    ci = c0 + i
                    il = window_start + kw * dilation_l + j
                    data_shared[row0 + i, j] = T.if_then_else(
                        (ci < c_in) & (il >= 0) & (il < l_in),
                        x[bz, ci, il],
                        T.cast(0.0, dtype),
                    )

        @T.macro
        def _conv1d_unit_stride_body(x, weight_flat, out, bias):
            with T.Kernel(
                T.ceildiv(out_l, block_n),
                T.ceildiv(c_out, block_m),
                n,
                threads=threads,
            ) as (bx, by, bz):
                weight_shared = T.alloc_shared((block_m, taps * block_k), dtype)
                data_shared = T.alloc_shared((taps * block_k, block_n), dtype)
                out_local = T.alloc_fragment((block_m, block_n), accum_dtype)
                out_shared = T.alloc_shared((block_m, block_n), dtype)

                T.use_swizzle(swizzle_panel, enable=enable_rasterization)
                T.clear(out_local)

                # A k tile is `taps` taps over block_k input channels each; each tap's x
                # tile is the rectangle it shifts the output tile onto. Rows past c_in
                # read as zero and cancel the next tap's weight columns.
                # The copy guards columns per vector, not per element, so a tile whose
                # window crosses either end of x loads element by element instead.
                window_start = bx * block_n - pad_left
                interior = (window_start >= 0) & (
                    window_start + block_n + (kernel_l - 1) * dilation_l <= l_in
                )
                for k_iter in T.Pipelined(kernel_l // taps * channel_blocks, num_stages=num_stages):
                    kw = k_iter // channel_blocks * taps
                    c0 = k_iter % channel_blocks * block_k
                    _load_tap(
                        x,
                        weight_flat,
                        weight_shared,
                        data_shared,
                        0,
                        kw,
                        c0,
                        by,
                        bz,
                        window_start,
                        interior,
                    )
                    if taps == 2:
                        _load_tap(
                            x,
                            weight_flat,
                            weight_shared,
                            data_shared,
                            block_k,
                            kw + 1,
                            c0,
                            by,
                            bz,
                            window_start,
                            interior,
                        )
                    T.gemm(weight_shared, data_shared, out_local)

                for i, j in T.Parallel(block_m, block_n):
                    oc = by * block_m + i
                    ol = bx * block_n + j
                    if has_bias:
                        out_shared[i, j] = T.if_then_else(
                            (oc < c_out) & (ol < out_l),
                            T.cast(out_local[i, j] + T.cast(bias[oc], accum_dtype), dtype),
                            T.cast(0.0, dtype),
                        )
                    else:
                        out_shared[i, j] = T.if_then_else(
                            (oc < c_out) & (ol < out_l),
                            T.cast(out_local[i, j], dtype),
                            T.cast(0.0, dtype),
                        )

                if full_output:
                    T.copy(out_shared, out[bz, by * block_m, bx * block_n])
                else:
                    for i, j in T.Parallel(block_m, block_n):
                        oc = by * block_m + i
                        ol = bx * block_n + j
                        if (oc < c_out) & (ol < out_l):
                            out[bz, oc, ol] = out_shared[i, j]

        if has_bias:

            @T.prim_func
            def _conv1d_unit_stride_bias_main(
                x: T.Tensor((n, c_in, l_in), dtype),  # type: ignore
                weight_flat: T.Tensor((c_out, k_total), dtype),  # type: ignore
                out: T.Tensor((n, c_out, out_l), dtype),  # type: ignore
                bias: T.Tensor((c_out,), dtype),  # type: ignore
            ):
                _conv1d_unit_stride_body(x, weight_flat, out, bias)

            return _conv1d_unit_stride_bias_main

        @T.prim_func
        def _conv1d_unit_stride_main(
            x: T.Tensor((n, c_in, l_in), dtype),  # type: ignore
            weight_flat: T.Tensor((c_out, k_total), dtype),  # type: ignore
            out: T.Tensor((n, c_out, out_l), dtype),  # type: ignore
        ):
            _conv1d_unit_stride_body(x, weight_flat, out, None)

        return _conv1d_unit_stride_main

    return _conv1d_unit_stride_func


@functools.lru_cache(maxsize=32)
def musa_conv1d_pointwise_kernel(
    n: int,
    c_in: int,
    l_in: int,
    c_out: int,
    has_bias: bool,
    dtype: str = "float16",
):
    # Swizzle panel: a power of two so the block remap divides by shift, and the
    # narrowest one because long grids lose as it widens.
    swizzle_panel = 2
    accum_dtype = "float"

    @tilelang.jit(out_idx=[2], compile_flags=["-O3", "-DENABLE_BF16"])
    def _conv1d_pointwise_func(
        block_m: int,
        block_n: int,
        block_k: int,
        num_stages: int,
        threads: int,
        enable_rasterization: bool,
    ):
        full_k = c_in % block_k == 0
        full_output = c_out % block_m == 0 and l_in % block_n == 0

        @T.macro
        def _conv1d_pointwise_body(x, weight, out, bias):
            with T.Kernel(
                T.ceildiv(l_in, block_n),
                T.ceildiv(c_out, block_m),
                n,
                threads=threads,
            ) as (bx, by, bz):
                weight_shared = T.alloc_shared((block_m, block_k), dtype)
                data_shared = T.alloc_shared((block_k, block_n), dtype)
                out_local = T.alloc_fragment((block_m, block_n), accum_dtype)
                out_shared = T.alloc_shared((block_m, block_n), dtype)

                T.use_swizzle(swizzle_panel, enable=enable_rasterization)
                T.clear(out_local)

                tile_l_end = bx * block_n + block_n - 1
                tile_spatial_full = tile_l_end < l_in
                for k_iter in T.Pipelined(T.ceildiv(c_in, block_k), num_stages=num_stages):
                    if full_k:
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

                    if full_k and tile_spatial_full:
                        T.copy(x[bz, k_iter * block_k, bx * block_n], data_shared)
                    else:
                        for i, j in T.Parallel(block_k, block_n):
                            ci = k_iter * block_k + i
                            l_idx = bx * block_n + j
                            data_shared[i, j] = T.if_then_else(
                                (ci < c_in) & (l_idx < l_in),
                                x[bz, ci, l_idx],
                                T.cast(0.0, dtype),
                            )

                    T.gemm(weight_shared, data_shared, out_local)

                for i, j in T.Parallel(block_m, block_n):
                    oc = by * block_m + i
                    l_idx = bx * block_n + j
                    if has_bias:
                        out_shared[i, j] = T.if_then_else(
                            (oc < c_out) & (l_idx < l_in),
                            T.cast(out_local[i, j] + T.cast(bias[oc], accum_dtype), dtype),
                            T.cast(0.0, dtype),
                        )
                    else:
                        out_shared[i, j] = T.if_then_else(
                            (oc < c_out) & (l_idx < l_in),
                            T.cast(out_local[i, j], dtype),
                            T.cast(0.0, dtype),
                        )

                if full_output:
                    T.copy(out_shared, out[bz, by * block_m, bx * block_n])
                else:
                    for i, j in T.Parallel(block_m, block_n):
                        oc = by * block_m + i
                        l_idx = bx * block_n + j
                        if (oc < c_out) & (l_idx < l_in):
                            out[bz, oc, l_idx] = out_shared[i, j]

        if has_bias:

            @T.prim_func
            def _conv1d_pointwise_bias_main(
                x: T.Tensor((n, c_in, l_in), dtype),  # type: ignore
                weight: T.Tensor((c_out, c_in), dtype),  # type: ignore
                out: T.Tensor((n, c_out, l_in), dtype),  # type: ignore
                bias: T.Tensor((c_out,), dtype),  # type: ignore
            ):
                _conv1d_pointwise_body(x, weight, out, bias)

            return _conv1d_pointwise_bias_main

        @T.prim_func
        def _conv1d_pointwise_main(
            x: T.Tensor((n, c_in, l_in), dtype),  # type: ignore
            weight: T.Tensor((c_out, c_in), dtype),  # type: ignore
            out: T.Tensor((n, c_out, l_in), dtype),  # type: ignore
        ):
            _conv1d_pointwise_body(x, weight, out, None)

        return _conv1d_pointwise_main

    return _conv1d_pointwise_func
