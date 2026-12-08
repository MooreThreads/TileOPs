"""Adaptive LayerNorm with per-token scale, shift, and optional output gate.

Loads zero-fill reduction tails; centered variance excludes padding and stores
mask output tails. Selected non-aligned shapes prefetch modulation tensors
    with predicated ``cp.async``; aligned shapes use vectorized copies."""

import functools

import tilelang
import tilelang.language as T
import torch

from tileops._kernels.constants import (
    STATIC_SHARED_BYTES,
    VECTOR_ACCESS_BYTES,
    WARP_LANES,
    WARP_SHUFFLE_STAGES,
)
from tileops._kernels.kernel_base import Entry, Kernel
from tileops._kernels.norm._config import (
    select_row_config,
    select_row_configs,
)
from tileops._kernels.norm.call_spec import (
    AdaLayerNormFwdInterface,
    AdaLayerNormZeroFwdInterface,
    LayerNormCall,
)
from tileops._kernels.tiling import ALIGNMENT, align_up
from tileops.musa.kernels.norm._base import MusaNormKernel, make_row_reduce

__all__ = ["AdaLayerNormKernel", "AdaLayerNormZeroKernel"]

_VECTOR_THREADS = 128
_VECTOR_ITEMS = VECTOR_ACCESS_BYTES // 2


def _should_use_cp_async(
    n: int,
    dtype: torch.dtype,
    has_gate: bool = False,
) -> bool:
    """Select async prefetch when lowering and shared-memory limits allow it."""
    n_padded = align_up(n, ALIGNMENT)
    row_bytes = n * dtype.itemsize
    num_buffers = 4 if has_gate else 3
    shared_bytes = num_buffers * n_padded * dtype.itemsize
    return n_padded != n and row_bytes % 4 == 0 and shared_bytes <= STATIC_SHARED_BYTES


def _warp_row_vector(cols, dtype):
    """Vector width when one warp can retain the row within 40 values per lane."""
    if dtype in ("float16", "bfloat16"):
        vector = VECTOR_ACCESS_BYTES // 2
    elif dtype == "float32":
        vector = VECTOR_ACCESS_BYTES // 4
        if cols < WARP_LANES * vector:
            return 0
    else:
        return 0
    return vector if cols % vector == 0 and 0 < cols <= WARP_LANES * 40 else 0


def _make_centered_warp_row(cols, eps, vector):
    """Keep X in registers across two centered warp reductions and the gated store."""
    vectors = cols // vector
    panels = (vectors + WARP_LANES - 1) // WARP_LANES
    full_panels = vectors // WARP_LANES

    @T.macro
    def reduce_row(x, row, held, stats):
        lane = T.get_thread_binding() % WARP_LANES
        sums = T.alloc_local((vector,), "float32")
        for panel in T.unroll(panels):
            if panel < full_panels or panel * WARP_LANES + lane < vectors:
                for element in T.vectorized(vector):
                    held[panel * vector + element] = x[
                        row, (panel * WARP_LANES + lane) * vector + element
                    ]
        stats[0] = T.shfl_sync(T.cast(held[0], "float32"), 0)

        for moment in T.unroll(2):
            for element in T.unroll(vector):
                sums[element] = 0.0
            for panel in T.unroll(panels):
                if panel < full_panels or panel * WARP_LANES + lane < vectors:
                    for element in T.unroll(vector):
                        relative = T.cast(held[panel * vector + element], "float32") - stats[0]
                        if moment == 0:
                            sums[element] += relative
                        else:
                            centered = relative - stats[1]
                            sums[element] += centered * centered
            for stage in T.unroll(vector.bit_length() - 1):
                for element in T.unroll(vector // 2):
                    if element < T.shift_right(vector, stage + 1):
                        sums[element] += sums[element + T.shift_right(vector, stage + 1)]
            for stage in T.unroll(WARP_SHUFFLE_STAGES):
                sums[0] += T.shfl_xor(sums[0], T.shift_left(1, stage))
            if moment == 0:
                stats[1] = sums[0] * (1.0 / cols)
            else:
                stats[3] = T.rsqrt(sums[0] * (1.0 / cols) + eps)

    return panels * vector, reduce_row


@tilelang.jit(out_idx=[-1], target="musa")
def _ada_vector_row(rows, cols, eps, dtype, has_gate):
    """Retain narrow inputs across two centered reductions and vectorize modulation."""
    threads = _VECTOR_THREADS
    vector = _VECTOR_ITEMS
    warps = threads // WARP_LANES
    panels = cols // (threads * vector)

    @T.macro
    def block_sum(total, partials, phase, lane):
        for step in T.unroll(WARP_SHUFFLE_STAGES):
            total[0] += T.shfl_xor(total[0], 1 << step)
        if lane % WARP_LANES == 0:
            partials[phase, lane // WARP_LANES] = total[0]
        T.sync_threads()
        total[0] = partials[phase, lane % warps]
        for step in T.unroll(warps.bit_length() - 1):
            total[0] += T.shfl_xor(total[0], 1 << step)

    @T.macro
    def vector_row(x, scale, shift, gate, y):
        with T.Kernel(rows, threads=threads) as row:
            lane = T.get_thread_binding()
            held = T.alloc_local((panels * vector,), dtype)
            mul = T.alloc_local((vector,), dtype)
            bias = T.alloc_local((vector,), dtype)
            if has_gate:
                weight = T.alloc_local((vector,), dtype)
            result = T.alloc_local((vector,), dtype)
            acc = T.alloc_local((vector,), "float32")
            total = T.alloc_local((1,), "float32")
            partials = T.alloc_shared((2, warps), "float32")
            anchor = T.alloc_var("float32", T.cast(x[row, 0], "float32"))

            for item in T.unroll(vector):
                acc[item] = 0.0
            for panel in T.unroll(panels):
                col = (panel * threads + lane) * vector
                for item in T.vectorized(vector):
                    held[panel * vector + item] = x[row, col + item]
                for item in T.unroll(vector):
                    relative = T.cast(held[panel * vector + item], "float32") - anchor
                    acc[item] += relative
            total[0] = 0.0
            for item in T.unroll(vector):
                total[0] += acc[item]
            block_sum(total, partials, 0, lane)
            mean = T.alloc_var("float32", total[0] * (1.0 / cols))

            for item in T.unroll(vector):
                acc[item] = 0.0
            for panel in T.unroll(panels):
                for item in T.unroll(vector):
                    delta = (T.cast(held[panel * vector + item], "float32") - anchor) - mean
                    acc[item] += delta * delta
            total[0] = 0.0
            for item in T.unroll(vector):
                total[0] += acc[item]
            block_sum(total, partials, 1, lane)
            rstd = T.alloc_var("float32", T.rsqrt(total[0] * (1.0 / cols) + eps))

            for panel in T.unroll(panels):
                col = (panel * threads + lane) * vector
                for item in T.vectorized(vector):
                    mul[item] = scale[row, col + item]
                    bias[item] = shift[row, col + item]
                    if has_gate:
                        weight[item] = gate[row, col + item]
                for item in T.unroll(vector):
                    centered = (T.cast(held[panel * vector + item], "float32") - anchor) - mean
                    norm = centered * rstd
                    affine = norm * T.cast(mul[item], "float32") + T.cast(bias[item], "float32")
                    if has_gate:
                        affine *= T.cast(weight[item], "float32")
                    result[item] = T.cast(affine, dtype)
                for item in T.vectorized(vector):
                    y[row, col + item] = result[item]

    if has_gate:

        @T.prim_func
        def gated(
            x: T.Tensor((rows, cols), dtype),
            scale: T.Tensor((rows, cols), dtype),
            shift: T.Tensor((rows, cols), dtype),
            gate: T.Tensor((rows, cols), dtype),
            y: T.Tensor((rows, cols), dtype),
        ):
            vector_row(x, scale, shift, gate, y)

        return gated

    @T.prim_func
    def ungated(
        x: T.Tensor((rows, cols), dtype),
        scale: T.Tensor((rows, cols), dtype),
        shift: T.Tensor((rows, cols), dtype),
        y: T.Tensor((rows, cols), dtype),
    ):
        vector_row(x, scale, shift, y, y)

    return ungated


@functools.lru_cache(maxsize=32)
def _ada_layer_norm_kernel(M, N, eps, dtype, has_gate=False, use_cp_async=False, aligned=False):
    N_padded = align_up(N, ALIGNMENT)
    needs_pad = N_padded != N
    # The async policy guarantees that each source row is a whole number of
    # 4-byte cp.async transactions.
    async_copy_elems = 1 if dtype == "float32" else 2

    @tilelang.jit(out_idx=[4] if not has_gate else [5])
    def _func(block_m, threads):
        vector = _warp_row_vector(N, dtype)
        warp_rows = aligned and vector != 0 and threads == block_m * WARP_LANES
        if warp_rows:
            vectors = N // vector
            groups = (vectors + WARP_LANES - 1) // WARP_LANES
            held_size, reduce_row = _make_centered_warp_row(N, eps, vector)

        @T.macro
        def warp_body(x, scale, shift, gate, y):
            with T.Kernel(T.ceildiv(M, block_m), threads=threads) as pid_m:
                tid = T.get_thread_binding()
                row = pid_m * block_m + tid // WARP_LANES
                lane = tid % WARP_LANES
                held = T.alloc_local((held_size,), dtype)
                stats = T.alloc_local((4,), "float32")
                lane_scale = T.alloc_local((vector,), dtype)
                lane_shift = T.alloc_local((vector,), dtype)
                if has_gate:
                    lane_gate = T.alloc_local((vector,), dtype)
                result = T.alloc_local((vector,), dtype)
                if M % block_m == 0 or row < M:
                    reduce_row(x, row, held, stats)
                    for group in T.unroll(groups):
                        column = (group * WARP_LANES + lane) * vector
                        if group < vectors // WARP_LANES or column < N:
                            for element in T.vectorized(vector):
                                lane_scale[element] = scale[row, column + element]
                                lane_shift[element] = shift[row, column + element]
                                if has_gate:
                                    lane_gate[element] = gate[row, column + element]
                            for element in T.unroll(vector):
                                centered = (
                                    T.cast(held[group * vector + element], "float32")
                                    - stats[0]
                                    - stats[1]
                                )
                                value = centered * stats[3] * T.cast(
                                    lane_scale[element], "float32"
                                ) + T.cast(lane_shift[element], "float32")
                                if has_gate:
                                    result[element] = T.cast(
                                        value * T.cast(lane_gate[element], "float32"), dtype
                                    )
                                else:
                                    result[element] = T.cast(value, dtype)
                            for element in T.vectorized(vector):
                                y[row, column + element] = result[element]

        @T.macro
        def load_x_padded(x, shared_buf, x_f32, pid_m):
            for i, j in T.Parallel(block_m, N_padded):
                shared_buf[i, j] = T.if_then_else(
                    T.And(pid_m * block_m + i < M, j < N),
                    x[pid_m * block_m + i, j],
                    T.cast(0.0, dtype),
                )
                x_f32[i, j] = T.cast(shared_buf[i, j], "float32")

        @T.macro
        def load_x_aligned(x, shared_buf, x_local, x_f32, pid_m):
            T.copy(x[pid_m * block_m, 0], shared_buf)
            T.copy(shared_buf, x_local)
            for i, j in T.Parallel(block_m, N_padded):
                x_f32[i, j] = T.cast(x_local[i, j], "float32")

        compute_mean_rstd = make_row_reduce(block_m, N, N_padded, eps)

        @T.macro
        def prefetch_modulation(src, dst, pid_m):
            for i, j in T.Parallel(block_m, N_padded // async_copy_elems):
                row = pid_m * block_m + i
                col = j * async_copy_elems
                T.ptx_cp_async(
                    T.tvm_access_ptr(
                        T.type_annotation(dtype),
                        dst.data,
                        i * N_padded + col,
                        async_copy_elems,
                        2,
                    ),
                    T.tvm_access_ptr(
                        T.type_annotation(dtype),
                        src.data,
                        row * N + col,
                        async_copy_elems,
                        1,
                    ),
                    async_copy_elems,
                    predicate=T.And(row < M, col + async_copy_elems <= N),
                )
            T.async_copy_commit_group(0)

        @T.macro
        def load_aligned_modulation(src, shared_buf, local, pid_m):
            T.copy(src[pid_m * block_m, 0], shared_buf)
            T.copy(shared_buf, local)

        @T.macro
        def kernel_body(x, scale, shift, gate, y):
            with T.Kernel(T.ceildiv(M, block_m), threads=threads) as pid_m:
                shared_buf = T.alloc_shared((block_m, N_padded), dtype)
                x_f32 = T.alloc_fragment((block_m, N_padded), "float32")
                acc = T.alloc_fragment((block_m,), "float32")
                mean_val = T.alloc_fragment((block_m,), "float32")
                rstd = T.alloc_fragment((block_m,), "float32")

                if needs_pad:
                    if use_cp_async:
                        scale_shared = T.alloc_shared((block_m, N_padded), dtype)
                        shift_shared = T.alloc_shared((block_m, N_padded), dtype)
                        if has_gate:
                            gate_shared = T.alloc_shared((block_m, N_padded), dtype)
                    load_x_padded(x, shared_buf, x_f32, pid_m)
                else:
                    x_held = T.alloc_fragment((block_m, N_padded), "float32")
                    for i, j in T.Parallel(block_m, N_padded):
                        x_held[i, j] = T.cast(x[pid_m * block_m + i, j], "float32")
                        x_f32[i, j] = x_held[i, j]

                if needs_pad and use_cp_async:
                    prefetch_modulation(scale, scale_shared, pid_m)
                    prefetch_modulation(shift, shift_shared, pid_m)
                    if has_gate:
                        prefetch_modulation(gate, gate_shared, pid_m)
                compute_mean_rstd(x_f32, acc, mean_val, rstd)

                if needs_pad:
                    if use_cp_async:
                        T.async_copy_wait_group(0)
                        T.sync_threads()
                    for i, j in T.Parallel(block_m, N_padded):
                        if T.And(pid_m * block_m + i < M, j < N):
                            if use_cp_async:
                                value = T.cast(scale_shared[i, j], "float32") * (
                                    T.cast(shared_buf[i, j], "float32") - mean_val[i]
                                ) * rstd[i] + T.cast(shift_shared[i, j], "float32")
                                if has_gate:
                                    value *= T.cast(gate_shared[i, j], "float32")
                            else:
                                value = T.cast(
                                    scale[pid_m * block_m + i, j],
                                    "float32",
                                ) * (T.cast(shared_buf[i, j], "float32") - mean_val[i]) * rstd[
                                    i
                                ] + T.cast(
                                    shift[pid_m * block_m + i, j],
                                    "float32",
                                )
                                if has_gate:
                                    value *= T.cast(
                                        gate[pid_m * block_m + i, j],
                                        "float32",
                                    )
                            y[pid_m * block_m + i, j] = value
                else:
                    for i, j in T.Parallel(block_m, N_padded):
                        value = T.cast(scale[pid_m * block_m + i, j], "float32") * (
                            x_held[i, j] - mean_val[i]
                        ) * rstd[i] + T.cast(shift[pid_m * block_m + i, j], "float32")
                        if has_gate:
                            value *= T.cast(gate[pid_m * block_m + i, j], "float32")
                        y[pid_m * block_m + i, j] = value

        if not has_gate:

            @T.prim_func
            def main(
                x: T.Tensor[(M, N), dtype],
                scale: T.Tensor[(M, N), dtype],
                shift: T.Tensor[(M, N), dtype],
                # _dummy keeps the output tensor at index 4 so that out_idx=[4]
                # is consistent between the non-gated and gated variants.
                _dummy: T.Tensor[(1,), dtype],
                y: T.Tensor[(M, N), dtype],
            ):
                if warp_rows:
                    warp_body(x, scale, shift, _dummy, y)
                else:
                    kernel_body(x, scale, shift, _dummy, y)

            return main

        @T.prim_func
        def main_gated(
            x: T.Tensor[(M, N), dtype],
            scale: T.Tensor[(M, N), dtype],
            shift: T.Tensor[(M, N), dtype],
            gate: T.Tensor[(M, N), dtype],
            _dummy: T.Tensor[(1,), dtype],
            y: T.Tensor[(M, N), dtype],
        ):
            if warp_rows:
                warp_body(x, scale, shift, gate, y)
            else:
                kernel_body(x, scale, shift, gate, y)

        return main_gated

    return _func


class AdaLayerNormKernel(MusaNormKernel, Kernel, AdaLayerNormFwdInterface):
    """Adaptive LayerNorm kernel.

    Supports both AdaLN and AdaLN-Zero variants via the `has_gate` parameter.
    Uses 256-element alignment (512 bytes for fp16/bf16) for shared memory copies.

    Args:
        N: Hidden dimension (last dim).
        eps: Epsilon for numerical stability.
        dtype: Data type (float32, float16, or bfloat16).
        has_gate: If True, uses the AdaLN-Zero variant with gating.
        config: Optional kernel config override.
    """

    supported_archs: list[int] = [31, 32]

    @classmethod
    def entry_for(cls, call: LayerNormCall) -> Entry:
        identity = (call.n, call.eps, call.dtype)
        return identity, lambda: cls(*identity)

    def __init__(
        self,
        N: int,
        eps: float,
        dtype: torch.dtype,
        has_gate: bool = False,
        config: dict | None = None,
    ):
        """Build for a hidden size, dtype and variant.

        The program for a given row count is compiled on the first launch with that row count.
        """
        super().__init__()
        self.N = N
        self.eps = eps
        self.dtype = dtype
        self.has_gate = has_gate
        self.N_padded = align_up(N, ALIGNMENT)
        # Shape policy is benchmarked independently from block/thread tuning.
        self.use_cp_async = False
        self.init_config(config)

    @property
    def default_config(self) -> dict:
        if _warp_row_vector(self.N, self.dtype_str):
            return {"block_m": 4, "threads": 4 * WARP_LANES}
        config = select_row_config()
        if self._uses_wide_block():
            config["threads"] = 256
        return config

    def _uses_wide_block(self):
        bytes_per_row = self.N_padded * self.dtype.itemsize
        can_vectorize_tail = self.N_padded == self.N or self.N_padded // 256 <= 5
        return bytes_per_row > 4 * 1024 and can_vectorize_tail

    @property
    def autotune_configs(self) -> list[dict]:
        num_buffers = (4 if self.has_gate else 3) if self.use_cp_async else 1
        width = {"widths": (256,)} if self._uses_wide_block() else {}
        configs = select_row_configs(self.N_padded, self.dtype, num_buffers=num_buffers, **width)
        if _warp_row_vector(self.N, self.dtype_str):
            configs.insert(0, self.default_config)
        return configs

    def forward(
        self,
        x: torch.Tensor,
        scale: torch.Tensor,
        shift: torch.Tensor,
        gate: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Normalize and modulate ``x`` over its trailing ``N`` elements.

        Flattening to 2-D rows happens here.

        Args:
            x: Input whose trailing axis is ``N``, contiguous, on a CUDA device.
            scale: Per-row scale shaped like *x*.
            shift: Per-row shift shaped like *x*.
            gate: Per-row gate shaped like *x*, required when ``has_gate``.

        Returns:
            Tensor shaped like *x*.

        Raises:
            ValueError: An input is not on a CUDA device, or ``gate`` is missing while
                ``has_gate``.
        """
        self._require_devices(x=x, scale=scale, shift=shift, gate=gate)
        if self.has_gate and gate is None:
            raise ValueError("gate tensor is required when has_gate=True")

        original_shape = x.shape
        rows = x.reshape(-1, self.N)
        scale = scale.reshape(-1, self.N)
        shift = shift.reshape(-1, self.N)

        panel = _VECTOR_THREADS * _VECTOR_ITEMS
        use_vector_grid = (
            self.dtype in (torch.float16, torch.bfloat16)
            and self.config == {"block_m": 1, "threads": 256}
            and self.N % panel == 0
            and self.N // panel <= 4
            and self.build_target.arch == 31
            and rows.shape[0] >= 2 * self.build_target.sm_count
        )
        aligned = (use_vector_grid or _warp_row_vector(self.N, self.dtype_str) != 0) and all(
            tensor.data_ptr() % VECTOR_ACCESS_BYTES == 0
            for tensor in (rows, scale, shift, gate)
            if tensor is not None
        )
        if use_vector_grid and aligned:
            program = self.program(self._compile_vector_row, rows.shape[0])
            if self.has_gate:
                return program(rows, scale, shift, gate.reshape(-1, self.N)).reshape(original_shape)
            return program(rows, scale, shift).reshape(original_shape)

        # ``_dummy`` keeps the output at the index ``out_idx`` names; see the prim_func.
        dummy = torch.empty(1, dtype=x.dtype, device=x.device)
        program = self.program(self._compile, rows.shape[0], aligned)
        if self.has_gate:
            y = program(rows, scale, shift, gate.reshape(-1, self.N), dummy)
        else:
            y = program(rows, scale, shift, dummy)
        return y.reshape(original_shape)

    def _compile_vector_row(self, _cfg, rows):
        return _ada_vector_row.compile(rows, self.N, self.eps, self.dtype_str, self.has_gate)

    def _compile(self, cfg: dict, m: int, aligned: bool):
        """The program for *m* rows."""
        block_m, threads = cfg["block_m"], cfg["threads"]
        if (
            not aligned
            and _warp_row_vector(self.N, self.dtype_str)
            and threads == block_m * WARP_LANES
        ):
            block_m = 1
            threads = 256 if self._uses_wide_block() else select_row_config()["threads"]
        self.kernel = kernel = _ada_layer_norm_kernel(
            m,
            self.N,
            self.eps,
            self.dtype_str,
            has_gate=self.has_gate,
            use_cp_async=self.use_cp_async,
            aligned=aligned,
        )
        return kernel(block_m, threads)


class AdaLayerNormZeroKernel(AdaLayerNormKernel, AdaLayerNormZeroFwdInterface):
    """The AdaLN-Zero variant: `AdaLayerNormKernel` built with the gate."""

    @classmethod
    def entry_for(cls, call: LayerNormCall) -> Entry:
        identity = (call.n, call.eps, call.dtype)
        return identity, lambda: cls(*identity, has_gate=True)
