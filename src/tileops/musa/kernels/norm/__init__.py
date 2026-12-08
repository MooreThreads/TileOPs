import functools
from dataclasses import replace

import torch

from tileops._kernels.constants import WARP_LANES
from tileops._kernels.norm.batch_norm import _BatchNormKernel
from tileops._kernels.norm.batch_norm_bwd import BatchNormBwdSplitKernel as _BatchNormBwdSplitKernel
from tileops._kernels.norm.batch_norm_bwd import BatchNormBwdWideKernel as _BatchNormBwdWideKernel
from tileops._kernels.norm.batch_norm_infer import (
    BatchNormFwdInferKernel as _BatchNormFwdInferKernel,
)
from tileops._kernels.norm.batch_norm_train import (
    BatchNormFwdTrainKernel as _BatchNormFwdTrainKernel,
)
from tileops._kernels.norm.batch_norm_train import (
    BatchNormFwdTrainWholeKernel as _BatchNormFwdTrainWholeKernel,
)
from tileops._kernels.norm.batch_norm_train_split import (
    BatchNormFwdTrainSplitKernel as _BatchNormFwdTrainSplitKernel,
)
from tileops._kernels.norm.batch_norm_train_wide import (
    BatchNormFwdTrainWideKernel as _BatchNormFwdTrainWideKernel,
)
from tileops._kernels.norm.fused_add_norm import (
    FusedAddLayerNormHeldKernel as _FusedAddLayerNormHeldKernel,
)
from tileops._kernels.norm.fused_add_norm import (
    FusedAddLayerNormKernel as _FusedAddLayerNormKernel,
)
from tileops._kernels.norm.fused_add_norm import (
    FusedAddRMSNormKernel as _FusedAddRMSNormKernel,
)
from tileops._kernels.norm.fused_qk_norm_rope import (
    FusedQKNormRoPEKernel as _FusedQKNormRoPEKernel,
)
from tileops._kernels.norm.fused_qk_norm_rope import _fused_qk_norm_rope_kernel
from tileops._kernels.norm.instance_norm import (
    InstanceNormFwdTrainKernel as _InstanceNormFwdTrainKernel,
)
from tileops._kernels.norm.instance_norm import (
    InstanceNormFwdTrainSingleKernel as _InstanceNormFwdTrainSingleKernel,
)
from tileops._kernels.norm.layer_norm_warp_row import (
    LayerNormWarpRowKernel as _LayerNormWarpRowKernel,
)
from tileops._kernels.norm.rms_norm import RMSNormKernel as _RMSNormKernel
from tileops._kernels.norm.rms_norm import RMSNormTwoPassKernel as _RMSNormTwoPassKernel
from tileops._kernels.norm.rms_norm_grouped import RMSNormGroupedKernel as _RMSNormGroupedKernel
from tileops._kernels.norm.rms_norm_streaming import (
    RMSNormStreamingKernel as _RMSNormStreamingKernel,
)
from tileops._kernels.norm.rms_norm_streaming import _rms_norm_streaming_kernel
from tileops._kernels.tiling import ALIGNMENT, align_up
from tileops.musa.kernels.norm._base import MusaNormKernel
from tileops.musa.kernels.norm.ada_layer_norm import (
    AdaLayerNormKernel,
    AdaLayerNormZeroKernel,
)
from tileops.musa.kernels.norm.batch_norm import BatchNormBwdKernel
from tileops.musa.kernels.norm.batch_norm_fwd_held import (
    batch_norm_held_samples,
    batch_norm_held_spatial,
)
from tileops.musa.kernels.norm.batch_norm_fwd_split import BatchNormFwdStableSplitKernel
from tileops.musa.kernels.norm.fused_add_rms_norm import (
    DECODE_WIDTHS,
    fused_add_rms_norm_decode_kernel,
)
from tileops.musa.kernels.norm.fused_add_rms_norm_held import (
    HELD_THREADS,
    fused_add_rms_norm_held,
)
from tileops.musa.kernels.norm.group_norm import GroupNormKernel, GroupNormNoAffineKernel
from tileops.musa.kernels.norm.instance_norm import (
    InstanceNormKernel,
    InstanceNormNoAffineKernel,
    InstanceNormRunningStatsKernel,
)
from tileops.musa.kernels.norm.layer_norm import LayerNormKernel
from tileops.musa.kernels.norm.native_fused_add_rms_norm_quant import (
    FusedAddRMSNormPerTokenQuantKernel as _FusedAddRMSNormPerTokenQuantKernel,
)
from tileops.musa.kernels.norm.native_fused_add_rms_norm_quant import (
    FusedAddRMSNormPerTokenQuantStreamKernel as _FusedAddRMSNormPerTokenQuantStreamKernel,
)
from tileops.musa.kernels.norm.rms_norm import rms_norm_warp_row
from tileops.musa.kernels.norm.rms_norm_gated import RMSNormGatedKernel


class _MusaBatchNormJIT(MusaNormKernel):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.kernel = replace(self.kernel, target="musa", compile_flags=["-O3", "-DENABLE_BF16"])


# TileLang flattens a buffer with int32 index arithmetic, so a launch whose element count
# reaches 2**31 fails to build. Rows are run in runs that stay below that bound.
_MAX_LAUNCH_ELEMENTS = (1 << 31) - 1


def _run_in_row_chunks(run, rows, width):
    """Apply *run* to *rows*, in chunks whose element count fits TileLang's int32 flattening."""
    total = rows.shape[0]
    if total * width <= _MAX_LAUNCH_ELEMENTS:
        return run(rows)
    out = rows.new_empty((total, width))
    per_launch = max(1, _MAX_LAUNCH_ELEMENTS // width)
    for start in range(0, total, per_launch):
        stop = min(start + per_launch, total)
        out[start:stop] = run(rows[start:stop])
    return out


class _MusaRMSLaunch(MusaNormKernel):
    @functools.cached_property
    def build_target(self):
        target = super().build_target
        props = torch.musa.get_device_properties(self._build_device)
        return target._replace(threads_per_sm=props.max_threads_per_multi_processor)


class RMSNormKernel(_MusaRMSLaunch, _RMSNormKernel):
    @property
    def default_config(self):
        if self._body == "warp_rows" and self.build_target.arch == 32:
            return {"block_m": 1, "threads": 128}
        return super().default_config

    def _compile(self, cfg, m, has_weight, device_index):
        if (
            self.dtype.itemsize == 2
            and self.N % WARP_LANES == 0
            and self.N // WARP_LANES in (1, 2, 4, 8)
            and 0 < m <= 2 * self.build_target.sm_count
        ):
            return rms_norm_warp_row.compile(
                m, self.N, self.eps, self.dtype_str, has_weight, self.zero_centered
            )
        return super()._compile(cfg, m, has_weight, device_index)


class RMSNormGroupedKernel(MusaNormKernel, _RMSNormGroupedKernel):
    pass


class RMSNormStreamingKernel(MusaNormKernel, _RMSNormStreamingKernel):
    preferred_over = frozenset({"rms_norm_musa", "rms_norm_two_pass_musa"})
    # An SM holds 3072 threads; four 512-thread CTAs walk its rows.
    CTAS_PER_SM = 4

    @property
    def default_config(self):
        """A 64 KB tile, eight vectors a thread: the widest tile one pass reads.

        Measured over the rows past shared memory: 6.95 ms against 8.78 ms at the 512
        thread default on 16384 rows of 131072, and 7.31 ms against 8.21 ms on 8192
        rows of 262144.
        """
        return {"threads": 1024, "accesses": 8}

    @classmethod
    def refusal(cls, call):
        element_bytes = call.dtype.itemsize
        budget = (
            torch.get_device_module(call.device.type)
            .get_device_properties(call.device)
            .shared_memory_per_block_optin
        )
        if align_up(call.n, ALIGNMENT) * element_bytes <= budget:
            return f"a row of {call.n} elements fits the {budget}-byte shared memory of a block"
        return None

    def _compile(self, cfg: dict, m: int, has_weight: bool, device_index: int):
        ctas = min(m, self.CTAS_PER_SM * self.build_target.sm_count)
        self.kernel = _rms_norm_streaming_kernel(
            m, self.n, self.eps, self.dtype_str, has_weight, ctas
        )
        return self.kernel(**cfg)

    def forward(self, x, weight):
        rows = x.reshape(-1, self.n)
        has_weight = weight is not None
        weight = weight.reshape(self.n) if has_weight else rows.new_empty(1)
        # A row at a time: the launch is one row block and never reaches the int32
        # flattening limit a whole-tensor launch does.
        program = self.program(self._compile, rows.shape[0], has_weight, x.device.index)
        return program(rows, weight).reshape_as(x)


class RMSNormTwoPassKernel(_MusaRMSLaunch, _RMSNormTwoPassKernel):
    preferred_over = frozenset({"rms_norm_musa"})

    @classmethod
    def refusal(cls, call):
        if call.threads_per_sm == 0 and call.device.type == "musa":
            props = torch.musa.get_device_properties(call.device)
            call = replace(call, threads_per_sm=props.max_threads_per_multi_processor)
        reason = super().refusal(call)
        if reason is None and call.rows * call.n >= 1 << 31:
            return f"{call.rows} rows of {call.n} elements reach TileLang's int32 flattening limit"
        return reason

    def forward(self, x, weight):
        original_shape = x.shape
        rows = x.reshape(-1, self.N)
        has_weight = weight is not None
        weight = weight.reshape(self.N) if has_weight else rows.new_empty(1)

        def run(part):
            program = self.program(self._compile, part.shape[0], has_weight)
            return program(part, weight)

        return _run_in_row_chunks(run, rows, self.N).reshape(original_shape)


class FusedAddRMSNormKernel(MusaNormKernel, _FusedAddRMSNormKernel):
    def _compile(self, cfg: dict, m: int):
        if m == 1 and self.N in DECODE_WIDTHS and self.dtype == torch.bfloat16:
            self.kernel = fused_add_rms_norm_decode_kernel(self.N, self.eps)
            return self.kernel(512)
        target = self.build_target
        panel = HELD_THREADS * self._vec
        if (
            target.arch == 31
            and target.sm_count // 2 <= m <= 2 * target.sm_count
            and self.N_padded == self.N
            and panel < self.N <= 2 * panel
        ):
            self.kernel = fused_add_rms_norm_held(
                m, self.N, self.eps, self.dtype_str, self.zero_centered
            )
            self._tune_target = (self.kernel, {"threads": HELD_THREADS})
            return self.kernel(HELD_THREADS)
        return super()._compile(cfg, m)


class LayerNormWarpRowKernel(MusaNormKernel, _LayerNormWarpRowKernel):
    preferred_over = frozenset({"layer_norm_musa"})


class FusedAddLayerNormKernel(MusaNormKernel, _FusedAddLayerNormKernel):
    pass


class FusedAddLayerNormHeldKernel(MusaNormKernel, _FusedAddLayerNormHeldKernel):
    pass


class FusedAddRMSNormPerTokenQuantKernel(MusaNormKernel, _FusedAddRMSNormPerTokenQuantKernel):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.N % 8 != 0:
            self.vec = 1


class FusedAddRMSNormPerTokenQuantStreamKernel(
    MusaNormKernel, _FusedAddRMSNormPerTokenQuantStreamKernel
):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.N % 8 != 0:
            self.vec = 1


class BatchNormFwdTrainWholeKernel(_MusaBatchNormJIT, _BatchNormFwdTrainWholeKernel):
    pass


class BatchNormFwdTrainWideKernel(_MusaBatchNormJIT, _BatchNormFwdTrainWideKernel):
    pass


class BatchNormFwdTrainSplitKernel(MusaNormKernel, _BatchNormFwdTrainSplitKernel):
    pass


class BatchNormFwdTrainKernel(_MusaBatchNormJIT, _BatchNormFwdTrainKernel):
    general = False
    # The held variants stay behind this streamed kernel, but a channel cut across blocks
    # is the one path measured faster here: resnet-stem went 45.6 -> 22.8 us, the reference
    # time, once its 64 channels were spread over four blocks each.
    preferred_over = frozenset({"fwd_train_whole_musa", "fwd_train_wide_musa"})

    @classmethod
    def refusal(cls, call):
        if _BatchNormKernel._holder(call, 1) == "split":
            return "a channel of this call is cut across blocks, not streamed by one"
        return super().refusal(call)

    def __init__(
        self,
        N,
        C,
        S,
        dtype,
        eps,
        momentum,
        config=None,
        presence=(True, True, True),
        device_index=None,
    ):
        super().__init__(N, C, S, dtype, eps, momentum, config, presence, device_index)
        self.held = None
        if all(presence):
            if S == 1 and 8 <= N <= 64 and C % 8 == 0 and dtype == torch.float16:
                self.held = functools.partial(batch_norm_held_samples, N, C, eps, momentum)
            elif self.build_target.arch == 31:
                vector = 16 // dtype.itemsize
                vectors = N * S // vector
                panels = 4 if dtype.itemsize == 2 else 8
                threads = 128 if vectors <= 128 * panels else 256
                if (
                    S % vector == 0
                    and 128 <= vectors <= threads * panels
                    and self.build_target.sm_count <= C
                ):
                    self.held = functools.partial(
                        batch_norm_held_spatial, N, C, S, self.dtype_str, eps, momentum, threads
                    )
            elif dtype in (torch.float16, torch.float32):
                vector = 16 // dtype.itemsize
                if (
                    S % vector == 0
                    and 256 * vector <= N * S <= 4 * 256 * vector
                    and 4 * self.build_target.sm_count <= C
                ):
                    self.held = functools.partial(
                        batch_norm_held_spatial, N, C, S, self.dtype_str, eps, momentum
                    )

    def _compile(self, config):
        if self.held is not None:
            return self.held()
        return super()._compile(config)

    def forward(self, x, running_mean, running_var, weight, bias):
        if self.held is not None and x.data_ptr() % 16:
            x = x.clone()
        return super().forward(x, running_mean, running_var, weight, bias)


class BatchNormFwdInferKernel(_MusaBatchNormJIT, _BatchNormFwdInferKernel):
    general = False


class BatchNormBwdWideKernel(_MusaBatchNormJIT, _BatchNormBwdWideKernel):
    pass


class BatchNormBwdSplitKernel(MusaNormKernel, _BatchNormBwdSplitKernel):
    pass


class InstanceNormFwdTrainSingleKernel(MusaNormKernel, _InstanceNormFwdTrainSingleKernel):
    pass


class InstanceNormFwdTrainKernel(MusaNormKernel, _InstanceNormFwdTrainKernel):
    general = False
    preferred_over = frozenset({"instance_norm_train_single_musa"})


class FusedQKNormRoPEKernel(MusaNormKernel, _FusedQKNormRoPEKernel):
    _low_latency_threads = 128
    _low_latency_vec = 2
    _low_latency_waves = 12

    def __init__(
        self,
        heads,
        kv_heads,
        dim,
        rot,
        interleaved,
        eps,
        dtype,
        cache_dtype,
        config=None,
        device_index=None,
        *,
        zero_centered=False,
        mrope_ends=None,
    ):
        super().__init__(
            heads,
            kv_heads,
            dim,
            rot,
            interleaved,
            eps,
            dtype,
            cache_dtype,
            config,
            device_index,
            zero_centered=zero_centered,
            mrope_ends=mrope_ends,
        )
        self._short_launch_limit = 0
        lane_width = 2 * self._low_latency_vec
        if (
            self.build_target.arch == 31
            and config is None
            and mrope_ends is None
            and not interleaved
            and not zero_centered
            and rot == dim
            and self.vec > self._low_latency_vec
            and dim % lane_width == 0
            and lane_width * WARP_LANES >= dim
        ):
            group = 1 << (dim // lane_width - 1).bit_length()
            rows = self._low_latency_threads // group
            head_tiles = (heads + kv_heads + rows - 1) // rows
            self._short_launch_limit = (
                self._low_latency_waves * self.build_target.sm_count // head_tiles
            )
            self._low_latency_kernel = _fused_qk_norm_rope_kernel(
                heads,
                kv_heads,
                dim,
                rot,
                interleaved,
                eps,
                self.dtype_str,
                str(cache_dtype).removeprefix("torch."),
                self._low_latency_vec,
                zero_centered,
                False,
                0,
                0,
            )

    def _compile_low_latency(self, config):
        if config != self.default_config:
            return self._compile(config)
        return self._low_latency_kernel(threads=self._low_latency_threads)

    def forward(self, qkv, q_weight, k_weight, cos_sin_cache, positions):
        if 0 < qkv.shape[0] <= self._short_launch_limit:
            self.program(self._compile_low_latency)(
                qkv, q_weight, k_weight, cos_sin_cache, positions
            )
            return
        super().forward(qkv, q_weight, k_weight, cos_sin_cache, positions)


REGISTRY = {
    "RMSNormGatedFwdOp": {"rms_norm_gated": RMSNormGatedKernel},
    "RMSNormFwdOp": {
        "rms_norm_grouped": RMSNormGroupedKernel,
        "rms_norm": RMSNormKernel,
        "rms_norm_streaming": RMSNormStreamingKernel,
        "rms_norm_two_pass": RMSNormTwoPassKernel,
    },
    "LayerNormFwdOp": {
        "layer_norm": LayerNormKernel,
        "layer_norm_warp_row": LayerNormWarpRowKernel,
    },
    "AdaLayerNormFwdOp": {"ada_layer_norm": AdaLayerNormKernel},
    "AdaLayerNormZeroFwdOp": {"ada_layer_norm": AdaLayerNormZeroKernel},
    "FusedAddLayerNormFwdOp": {
        "fused_add_layer_norm": FusedAddLayerNormKernel,
        "fused_add_layer_norm_held": FusedAddLayerNormHeldKernel,
    },
    "FusedAddRMSNormFwdOp": {"fused_add_rms_norm": FusedAddRMSNormKernel},
    "FusedAddRMSNormPerTokenQuantFwdOp": {
        "fused_add_rms_norm_per_token_quant": FusedAddRMSNormPerTokenQuantKernel,
        "fused_add_rms_norm_per_token_quant_stream": (FusedAddRMSNormPerTokenQuantStreamKernel),
    },
    "BatchNormFwdOp": {
        "fwd_train_whole": BatchNormFwdTrainWholeKernel,
        "fwd_train_wide": BatchNormFwdTrainWideKernel,
        "fwd_train_split": BatchNormFwdTrainSplitKernel,
        "fwd_train_stable_split": BatchNormFwdStableSplitKernel,
        "fwd_train_kernel": BatchNormFwdTrainKernel,
        "fwd_infer_kernel": BatchNormFwdInferKernel,
    },
    "BatchNormBwdOp": {
        "bwd_wide": BatchNormBwdWideKernel,
        "bwd_split": BatchNormBwdSplitKernel,
        "bwd_kernel": BatchNormBwdKernel,
    },
    "GroupNormFwdOp": {
        "group_norm": GroupNormKernel,
        "group_norm_no_affine": GroupNormNoAffineKernel,
    },
    "InstanceNormFwdOp": {
        "instance_norm": InstanceNormKernel,
        "instance_norm_no_affine": InstanceNormNoAffineKernel,
        "instance_norm_train_single": InstanceNormFwdTrainSingleKernel,
        "instance_norm_train": InstanceNormFwdTrainKernel,
        "instance_norm_running_stats": InstanceNormRunningStatsKernel,
    },
    "FusedQKNormRoPEFwdOp": {"fused_qk_norm_rope": FusedQKNormRoPEKernel},
}
