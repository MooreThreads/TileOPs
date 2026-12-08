import math
import operator
from functools import cached_property

import tilelang
import tilelang.language as T
import torch

from tileops._csrc import csrc_include
from tileops._kernels.build_target import target_cache
from tileops._kernels.constants import LOG2E, VECTOR_ACCESS_BYTES, WARP_LANES
from tileops._kernels.norm.rms_norm_gated import RMSNormGatedKernel as SharedRMSNormGatedKernel
from tileops._kernels.tiling import align_up
from tileops._kernels.warp_reduce import warp_reduce
from tileops.musa.kernels.norm._base import MusaNormKernel


@target_cache(maxsize=64)
def _rms_norm_gated_kernel(
    n, group, eps, norm_before_gate, activation, dtype, weight_dtype, bias_dtype, z_dtype
):
    groups = n // group
    has_bias = bias_dtype is not None
    gated = z_dtype is not None
    max_vector = VECTOR_ACCESS_BYTES // getattr(torch, dtype).itemsize
    use_scaled_gate = gated and norm_before_gate and dtype != "float32" and z_dtype != "float32"
    use_scaled_gate = use_scaled_gate or (
        gated
        and not norm_before_gate
        and activation == "silu"
        and dtype == z_dtype == "bfloat16"
        and group <= WARP_LANES * max_vector * 4
    )
    gate_function = (
        "tileops::rms_gate<true>" if activation == "silu" else "tileops::rms_gate<false>"
    )
    bias_dtype = bias_dtype or dtype
    z_dtype = z_dtype or dtype
    compile_flags = [] if use_scaled_gate else csrc_include("approx_math.h", backend="musa")

    @tilelang.jit(out_idx=[-1], compile_flags=compile_flags)
    def kernel(threads, regs_per_sm, x_stride, z_stride):
        vector = math.gcd(group, max_vector, x_stride, z_stride)
        accesses = group // vector
        lanes = min(1 << (-(-accesses // 2) - 1).bit_length(), WARP_LANES)
        while -(-accesses // lanes) > 4 and lanes < 1024:
            lanes *= 2
        steps = -(-accesses // lanes)
        whole = steps * lanes == accesses
        warp_lanes = min(lanes, WARP_LANES)
        group_warps = lanes // warp_lanes
        threads = align_up(max(threads, lanes), lanes)
        groups_per_block = threads // lanes
        blocks_per_mp = max(regs_per_sm // (threads * 64), 1)
        held = steps * vector
        rows = T.dynamic("rows", "int64")

        @T.prim_func
        def main(
            x: T.StridedTensor((rows, n), (x_stride, 1), dtype),
            weight: T.Tensor((n,), weight_dtype),
            bias: T.Tensor((n if has_bias else 1,), bias_dtype),
            z: T.StridedTensor(
                (rows, n) if gated else (1,), (z_stride, 1) if gated else (1,), z_dtype
            ),
            y: T.Tensor((rows, n), dtype),
        ):
            with T.Kernel(T.ceildiv(rows * groups, groups_per_block), threads=threads) as block:
                T.annotate_min_blocks_per_sm(blocks_per_mp)
                thread = T.get_thread_binding()
                slot = thread // lanes
                lane = thread % lanes
                group_id = T.cast(block, "int64") * groups_per_block + slot
                row = group_id // groups
                start = group_id % groups * group
                live = row < rows
                values = T.alloc_local((held,), dtype)
                weights = T.alloc_local((held,), weight_dtype)
                shifts = T.alloc_local((held,), bias_dtype)
                gate_inputs = T.alloc_local((held,), z_dtype)
                gates = T.alloc_local((held,), "float32")
                norm_inputs = T.alloc_local((held,), "float32")
                result = T.alloc_local((vector,), dtype)
                squares = T.alloc_local((1,), "float32")
                if group_warps > 1:
                    partials = T.alloc_fragment((groups_per_block, lanes), "float32")
                    totals = T.alloc_fragment((groups_per_block,), "float32")

                squares[0] = T.float32(0)
                for step in T.unroll(steps):
                    column = (step * lanes + lane) * vector
                    if live and (whole or column < group):
                        for element in T.unroll(vector):
                            value_index = step * vector + element
                            index = start + column + element
                            values[value_index] = x[row, index]
                            weights[value_index] = weight[index]
                            if has_bias:
                                shifts[value_index] = bias[index]
                            if gated:
                                gate_inputs[value_index] = z[row, index]
                        for element in T.unroll(vector):
                            value_index = step * vector + element
                            norm_inputs[value_index] = T.cast(values[value_index], "float32")
                            if gated:
                                if use_scaled_gate:
                                    gate = T.cast(gate_inputs[value_index], "float32")
                                    tail = T.exp2(T.float32(64) - T.abs(gate) * T.float32(LOG2E))
                                    unscale = T.float32(2.0**-64)
                                    recip = T.float32(1) / (T.float32(1) + tail * unscale)
                                    if activation == "silu":
                                        gates[value_index] = T.if_then_else(
                                            gate >= 0, gate * recip, (gate * tail) * recip * unscale
                                        )
                                    else:
                                        gates[value_index] = T.if_then_else(
                                            gate >= 0, recip, tail * recip * unscale
                                        )
                                else:
                                    gates[value_index] = T.call_extern(
                                        "float32",
                                        gate_function,
                                        T.cast(gate_inputs[value_index], "float32"),
                                    )
                                if not norm_before_gate:
                                    norm_inputs[value_index] *= gates[value_index]
                            value = norm_inputs[value_index]
                            squares[0] += value * value

                if group_warps > 1:
                    for group_slot, group_lane in T.Parallel(groups_per_block, lanes):
                        partials[group_slot, group_lane] = squares[0]
                    T.reduce_sum(partials, totals, dim=1)
                    squares[0] = totals[slot]
                else:
                    warp_reduce(squares, operator.add, lanes=warp_lanes)

                rstd = T.rsqrt(squares[0] / T.float32(group) + T.float32(eps))
                for step in T.unroll(steps):
                    column = (step * lanes + lane) * vector
                    if live and (whole or column < group):
                        for element in T.unroll(vector):
                            value_index = step * vector + element
                            value = (
                                norm_inputs[value_index]
                                * rstd
                                * T.cast(weights[value_index], "float32")
                            )
                            if has_bias:
                                value += T.cast(shifts[value_index], "float32")
                            if gated and norm_before_gate:
                                value *= gates[value_index]
                            result[element] = T.cast(value, dtype)
                        for element in T.vectorized(vector):
                            y[row, start + column + element] = result[element]

        return main

    return kernel


@tilelang.jit(out_idx=[3], target="musa")
def _rms_norm_pre_gate_tile(n, group, eps, weight_dtype, lanes, slots, min_blocks):
    vector = VECTOR_ACCESS_BYTES // torch.bfloat16.itemsize
    packets = group // (lanes * vector)
    warps = lanes // WARP_LANES
    rows = T.dynamic("rows", "int64")

    @T.prim_func
    def main(
        x: T.Tensor((rows, n), "bfloat16"),
        weight: T.Tensor((n,), weight_dtype),
        z: T.Tensor((rows, n), "bfloat16"),
        output: T.Tensor((rows, n), "bfloat16"),
    ):
        with T.Kernel(T.ceildiv(rows, slots), n // group, threads=lanes * slots) as (
            row_block,
            group_block,
        ):
            T.annotate_min_blocks_per_sm(min_blocks)
            thread = T.get_thread_binding()
            slot = thread // lanes
            lane = thread % lanes
            warp_lane = lane % WARP_LANES
            row = T.cast(row_block, "int64") * slots + slot
            first_col = group_block * group
            values = T.alloc_local((vector,), "bfloat16")
            gate_values = T.alloc_local((vector,), "bfloat16")
            held = T.alloc_local((packets * vector,), "float32")
            scale = T.alloc_local((vector,), weight_dtype)
            result = T.alloc_local((vector,), "bfloat16")
            total = T.alloc_local((1,), "float32")
            partials = T.alloc_shared((slots, warps), "float32")
            total[0] = 0.0
            if row < rows:
                for packet in T.unroll(packets):
                    col = first_col + (packet * lanes + lane) * vector
                    for item in T.vectorized(vector):
                        values[item] = x[row, col + item]
                        gate_values[item] = z[row, col + item]
                    for item in T.unroll(vector):
                        gate = T.cast(gate_values[item], "float32")
                        tail = T.exp2(T.float32(64) - T.abs(gate) * T.float32(LOG2E))
                        unscale = T.float32(2.0**-64)
                        inv = T.float32(1) / (T.float32(1) + tail * unscale)
                        silu = T.Select(gate >= 0, gate * inv, (gate * tail) * inv * unscale)
                        value = T.cast(values[item], "float32") * silu
                        held[packet * vector + item] = value
                        total[0] += value * value
            warp_reduce(total, operator.add, lanes=WARP_LANES)
            if warp_lane == 0:
                partials[slot, lane // WARP_LANES] = total[0]
            T.sync_threads()
            total[0] = T.if_then_else(warp_lane < warps, partials[slot, warp_lane], 0.0)
            warp_reduce(total, operator.add, lanes=WARP_LANES)
            rstd = T.rsqrt(total[0] * (1.0 / group) + eps)
            if row < rows:
                for packet in T.unroll(packets):
                    col = first_col + (packet * lanes + lane) * vector
                    for item in T.vectorized(vector):
                        scale[item] = weight[col + item]
                    for item in T.unroll(vector):
                        result[item] = (held[packet * vector + item] * rstd) * T.cast(
                            scale[item], "float32"
                        )
                    for item in T.vectorized(vector):
                        output[row, col + item] = result[item]

    return main


def _pre_gate_layout(n, group):
    """Group major tiles with whole per-lane packets and no inactive warps."""
    vector = VECTOR_ACCESS_BYTES // torch.bfloat16.itemsize
    if group % (vector * WARP_LANES):
        return None
    vectors = group // vector
    if group < n:
        block_threads = 8 * WARP_LANES
        if 2 * WARP_LANES <= vectors <= block_threads // 2 and n // group < 1 << 16:
            return vectors, block_threads // vectors
    elif vectors % (2 * WARP_LANES) == 0:
        lanes = vectors // 2
        if 8 * WARP_LANES < lanes <= 16 * WARP_LANES:
            return lanes, 1
    return None


_WARP_GATE_ROWS = 16
_WARP_GATE_VECTOR = 4


@tilelang.jit(out_idx=[-1], target="musa")
def _rms_norm_warp_gate(width, dtype, eps, use_sigmoid):
    rows = T.dynamic("rows", "int64")
    vector = _WARP_GATE_VECTOR
    rows_per_block = _WARP_GATE_ROWS
    steps = width // (WARP_LANES * vector)

    @T.prim_func
    def main(
        source: T.Tensor((rows, width), dtype),
        weight: T.Tensor((width,), dtype),
        gate: T.Tensor((rows, width), dtype),
        output: T.Tensor((rows, width), dtype),
    ):
        with T.Kernel(
            T.ceildiv(rows, rows_per_block), threads=rows_per_block * WARP_LANES
        ) as block:
            thread = T.get_thread_binding()
            row = T.cast(block, "int64") * rows_per_block + thread // WARP_LANES
            lane = thread % WARP_LANES
            values = T.alloc_local((steps, vector), dtype)
            gates = T.alloc_local((vector,), dtype)
            weights = T.alloc_local((vector,), dtype)
            result = T.alloc_local((vector,), dtype)
            if use_sigmoid:
                exponentials = T.alloc_local((vector,), "float32")
            total = T.alloc_local((1,), "float32")

            total[0] = 0.0
            for step in T.unroll(steps):
                column = (step * WARP_LANES + lane) * vector
                if row < rows:
                    for item in T.vectorized(vector):
                        values[step, item] = source[row, column + item]
                    for item in T.unroll(vector):
                        value = T.cast(values[step, item], "float32")
                        total[0] += value * value
            warp_reduce(total, operator.add, lanes=WARP_LANES, high_first=True)
            inverse = T.rsqrt(total[0] * T.float32(1.0 / width) + T.float32(eps))

            for step in T.unroll(steps):
                column = (step * WARP_LANES + lane) * vector
                if row < rows:
                    for item in T.vectorized(vector):
                        weights[item] = weight[column + item]
                        gates[item] = gate[row, column + item]
                    if use_sigmoid:
                        for item in T.unroll(vector):
                            activation = T.cast(gates[item], "float32")
                            exponentials[item] = T.exp2(
                                T.float32(64) - T.abs(activation) * T.float32(LOG2E)
                            ) * T.float32(2.0**-64)
                        for item in T.unroll(vector):
                            numerator = T.Select(gates[item] >= 0, T.float32(1), exponentials[item])
                            sigmoid = numerator * (
                                T.float32(1) / (T.float32(1) + exponentials[item])
                            )
                            normalized = (
                                T.cast(values[step, item], "float32")
                                * inverse
                                * T.cast(weights[item], "float32")
                            )
                            result[item] = T.cast(normalized * sigmoid, dtype)
                    else:
                        for item in T.unroll(vector):
                            activation = T.cast(gates[item], "float32")
                            tail = T.exp2(T.float32(64) - T.abs(activation) * T.float32(LOG2E))
                            unscale = T.float32(2.0**-64)
                            recip = T.float32(1) / (T.float32(1) + tail * unscale)
                            silu = T.if_then_else(
                                activation >= 0,
                                activation * recip,
                                (activation * tail) * recip * unscale,
                            )
                            normalized = (
                                T.cast(values[step, item], "float32")
                                * inverse
                                * T.cast(weights[item], "float32")
                            )
                            result[item] = T.cast(normalized * silu, dtype)
                    for item in T.vectorized(vector):
                        output[row, column + item] = result[item]

    return main


@tilelang.jit(out_idx=[-1], target="musa")
def _rms_norm_affine_row(width, eps, threads):
    """Hold up to two aligned vectors per lane and reduce one row per CTA."""
    rows = T.dynamic("rows", "int64")
    vector = VECTOR_ACCESS_BYTES // torch.float32.itemsize
    steps = -(-width // (threads * vector))
    warps = threads // WARP_LANES

    @T.prim_func
    def main(
        x: T.Tensor((rows, width), "float32"),
        weight: T.Tensor((width,), "float32"),
        bias: T.Tensor((width,), "float32"),
        out: T.Tensor((rows, width), "float32"),
    ):
        with T.Kernel(rows, threads=threads) as block:
            row = T.cast(block, "int64")
            thread = T.get_thread_binding()
            lane = thread % WARP_LANES
            held = T.alloc_local((steps, vector), "float32")
            total = T.alloc_local((1,), "float32")
            partials = T.alloc_shared((warps,), "float32")
            scales = T.alloc_local((vector,), "float32")
            shifts = T.alloc_local((vector,), "float32")
            result = T.alloc_local((vector,), "float32")
            total[0] = 0.0
            for step in T.unroll(steps):
                column = (step * threads + thread) * vector
                for item in T.unroll(vector):
                    held[step, item] = 0.0
                if column < width:
                    for item in T.vectorized(vector):
                        held[step, item] = x[row, column + item]
                for item in T.unroll(vector):
                    value = held[step, item]
                    total[0] += value * value
            warp_reduce(total, operator.add, lanes=WARP_LANES)
            if lane == 0:
                partials[thread // WARP_LANES] = total[0]
            T.sync_threads()
            total[0] = T.if_then_else(lane < warps, partials[T.min(lane, warps - 1)], 0.0)
            for shift in T.unroll(warps.bit_length() - 1):
                total[0] += T.shfl_xor(total[0], (warps // 2) >> shift)
            total[0] = T.shfl_sync(total[0], T.int32(0))
            inv = T.rsqrt(total[0] * (1.0 / width) + eps)
            for step in T.unroll(steps):
                column = (step * threads + thread) * vector
                if column < width:
                    for item in T.vectorized(vector):
                        scales[item] = weight[column + item]
                        shifts[item] = bias[column + item]
                    for item in T.unroll(vector):
                        result[item] = (held[step, item] * inv) * scales[item] + shifts[item]
                    for item in T.vectorized(vector):
                        out[row, column + item] = result[item]

    return main


class RMSNormGatedKernel(MusaNormKernel, SharedRMSNormGatedKernel):
    general = False

    def __init__(
        self,
        n,
        group,
        eps,
        norm_before_gate,
        activation,
        dtype,
        weight_dtype,
        bias_dtype,
        z_dtype,
        config=None,
    ):
        super().__init__(
            n,
            group,
            eps,
            norm_before_gate,
            activation,
            dtype,
            weight_dtype,
            bias_dtype,
            z_dtype,
            config,
        )
        self.kernel = _rms_norm_gated_kernel(
            n,
            group,
            eps,
            norm_before_gate,
            activation,
            self.dtype_str,
            self.dtype_to_str(weight_dtype),
            None if bias_dtype is None else self.dtype_to_str(bias_dtype),
            None if z_dtype is None else self.dtype_to_str(z_dtype),
        )
        self._pre_gate = None
        if (
            config is None
            and not norm_before_gate
            and activation == "silu"
            and dtype == z_dtype == torch.bfloat16
            and weight_dtype in (torch.bfloat16, torch.float32)
            and bias_dtype is None
            and (layout := _pre_gate_layout(n, group)) is not None
        ):
            self._pre_gate = group, eps, self.dtype_to_str(weight_dtype), *layout
        self._warp_gate = None
        warp_elements = WARP_LANES * _WARP_GATE_VECTOR
        if (
            config is None
            and norm_before_gate
            and activation in ("silu", "sigmoid")
            and bias_dtype is None
            and dtype == weight_dtype == z_dtype
            and dtype in (torch.float16, torch.bfloat16)
            and group == n
            and n % warp_elements == 0
            and 1 <= n // warp_elements <= 2
        ):
            self._warp_gate = eps, activation == "sigmoid"
        self._affine = None
        vector = VECTOR_ACCESS_BYTES // torch.float32.itemsize
        vectors = n // vector
        min_threads = -(-vectors // 2)
        if (
            z_dtype is None
            and dtype == weight_dtype == bias_dtype == torch.float32
            and group == n
            and n % vector == 0
            and WARP_LANES < min_threads <= 512
        ):
            self._affine = eps, 1 << (min_threads - 1).bit_length()

    def _compile_affine(self, cfg):
        eps, threads = self._affine
        return _rms_norm_affine_row.compile(self.n, eps, threads)

    def _compile_warp_gate(self, cfg):
        eps, use_sigmoid = self._warp_gate
        return _rms_norm_warp_gate.compile(self.n, self.dtype_str, eps, use_sigmoid)

    def _compile_pre_gate(self, cfg):
        group, eps, weight_dtype, lanes, slots = self._pre_gate
        min_blocks = max(self.build_target.regs_per_sm // (lanes * slots * 64), 1)
        return _rms_norm_pre_gate_tile.compile(
            self.n, group, eps, weight_dtype, lanes, slots, min_blocks
        )

    @cached_property
    def _warp_gate_grid_range(self):
        props = torch.musa.get_device_properties(self._build_device)
        threads = _WARP_GATE_ROWS * WARP_LANES
        ctas_per_mp = props.max_threads_per_multi_processor // threads
        return range(props.multi_processor_count, props.multi_processor_count * ctas_per_mp + 1)

    def forward(self, x, weight, bias, z):
        if (
            self._pre_gate is not None
            and z is not None
            and bias is None
            and z.shape == x.shape
            and weight.shape == (self.n,)
            and self.build_target.arch == 31
            and x.numel() // (self.n * self._pre_gate[-1]) >= self.build_target.sm_count
            and all(
                tensor.is_contiguous() and tensor.data_ptr() % VECTOR_ACCESS_BYTES == 0
                for tensor in (x, weight, z)
            )
        ):
            self._require_devices(x=x, weight=weight, z=z)
            return self.program(self._compile_pre_gate)(
                x.reshape(-1, self.n), weight, z.reshape(-1, self.n)
            ).reshape(x.shape)
        vector_bytes = _WARP_GATE_VECTOR * x.element_size()
        if (
            self._warp_gate is not None
            and z is not None
            and bias is None
            and x.shape == z.shape
            and weight.shape == (self.n,)
            and -(-x.numel() // (self.n * _WARP_GATE_ROWS)) in self._warp_gate_grid_range
            and all(
                tensor.is_contiguous() and tensor.data_ptr() % vector_bytes == 0
                for tensor in (x, weight, z)
            )
        ):
            self._require_devices(x=x, weight=weight, z=z)
            return self.program(self._compile_warp_gate)(
                x.reshape(-1, self.n), weight, z.reshape(-1, self.n)
            ).reshape(x.shape)
        if (
            self._affine is not None
            and x.numel()
            and x.is_contiguous()
            and all(tensor.data_ptr() % VECTOR_ACCESS_BYTES == 0 for tensor in (x, weight, bias))
        ):
            self._require_devices(x=x, weight=weight, bias=bias, z=z)
            return self.program(self._compile_affine)(x.reshape(-1, self.n), weight, bias).reshape(
                x.shape
            )
        return super().forward(x, weight, bias, z)
