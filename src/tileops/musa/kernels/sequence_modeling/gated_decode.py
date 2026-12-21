"""Single-token MUSA decoder stages with explicit BF16 storage boundaries."""

from dataclasses import replace

import tilelang
import tilelang.language as T

from tileops._kernels.build_target import target_cache
from tileops._kernels.kernel_base import CompiledProgram, Kernel
from tileops._kernels.sequence_modeling.gated_decode import (
    FusedGatedDeltaNetDecodeKernel,
    GatedResidualMixKernel,
    GatedResidualProjectionKernel,
    MoEResidualMergeKernel,
)


def _musa(builder):
    # Preserve header paths and their digest while dropping nvcc-only options.
    flags = [f for f in builder.compile_flags if not f.startswith(("-U__CUDA", "--expt-"))]
    return replace(builder, target="musa", compile_flags=flags)


class _MusaDecode:
    devices = frozenset({"musa"})
    supported_archs = [31, 32]

    def __init__(self, call):
        super().__init__(call)
        self.kernel = _musa(self.kernel)


class MusaGatedResidualProjectionKernel(_MusaDecode, GatedResidualProjectionKernel):
    pass


class MusaMoEResidualMergeKernel(_MusaDecode, MoEResidualMergeKernel):
    pass


class MusaFusedGatedDeltaNetDecodeKernel(_MusaDecode, FusedGatedDeltaNetDecodeKernel):
    def __init__(self, call):
        super().__init__(call)
        self.conv_kernel = _musa(self.conv_kernel)
        self.state_kernel = _musa(self.state_kernel)


@target_cache(maxsize=32)
def _normalize(streams, hidden, eps):
    @tilelang.jit(out_idx=[-1], target="musa")
    def build():
        @T.prim_func
        def main(
            x: T.Tensor((1, streams * hidden), "bfloat16"),
            weight: T.Tensor((streams, hidden), "bfloat16"),
            out: T.Tensor((1, streams * hidden), "bfloat16"),
        ):
            with T.Kernel(streams, threads=128) as stream:
                square = T.alloc_fragment((hidden,), "float32")
                total = T.alloc_fragment((1,), "float32")
                for j in T.Parallel(hidden):
                    v = T.cast(x[0, stream * hidden + j], "float32")
                    square[j] = v * v
                T.reduce_sum(square, total, dim=0)
                for j in T.Parallel(hidden):
                    out[0, stream * hidden + j] = (
                        T.cast(x[0, stream * hidden + j], "float32")
                        * T.rsqrt(total[0] / hidden + eps)
                        * (1.0 + T.cast(weight[stream, j], "float32"))
                    )

        return main

    return build()


@target_cache(maxsize=32)
def _project(width, rows, silu_rows=0):
    @tilelang.jit(out_idx=[-1], target="musa")
    def build():
        @T.prim_func
        def main(
            x: T.Tensor((1, width), "bfloat16"),
            weight: T.Tensor((rows, width), "bfloat16"),
            out: T.Tensor((1, rows), "bfloat16"),
        ):
            with T.Kernel(rows, threads=128) as row:
                acc = T.alloc_fragment((256,), "float32")
                total = T.alloc_fragment((1,), "float32")
                T.clear(acc)
                for part in T.serial(T.ceildiv(width, 256)):
                    for j in T.Parallel(256):
                        col = part * 256 + j
                        if col < width:
                            acc[j] += T.cast(x[0, col], "float32") * T.cast(
                                weight[row, col], "float32"
                            )
                T.reduce_sum(acc, total, dim=0)
                if T.get_thread_binding() == 0:
                    rounded = T.cast(total[0], "bfloat16")
                    value = T.cast(rounded, "float32")
                    out[0, row] = T.if_then_else(
                        row < silu_rows, value / (1.0 + T.exp(-value)), value
                    )

        return main

    return build()


@target_cache(maxsize=32)
def _mix_output(streams, hidden):
    @tilelang.jit(out_idx=[-1], target="musa")
    def build():
        @T.prim_func
        def main(
            x: T.Tensor((1, streams * hidden), "bfloat16"),
            mix: T.Tensor((1, streams * hidden), "bfloat16"),
            out: T.Tensor((1, hidden), "bfloat16"),
        ):
            with T.Kernel(T.ceildiv(hidden, 256), threads=128) as block:
                for j in T.Parallel(256):
                    col = block * 256 + j
                    if col < hidden:
                        total = T.alloc_var("float32", init=0)
                        for stream in T.unroll(streams):
                            index = stream * hidden + col
                            gate = T.cast(
                                1.0 / (1.0 + T.exp(-T.cast(mix[0, index], "float32"))), "bfloat16"
                            )
                            product = T.cast(
                                T.cast(gate, "float32") * T.cast(x[0, index], "float32"), "bfloat16"
                            )
                            total += T.cast(product, "float32")
                        out[0, col] = total / streams

        return main

    return build()


class MusaGatedResidualMixKernel(GatedResidualMixKernel):
    devices = frozenset({"musa"})
    supported_archs = [31, 32]
    # Separate launches replace the cooperative grid, with no minimum MP count.
    min_sms = 0

    def __init__(self, call):
        Kernel.__init__(self, device_index=call.device_index)
        self.streams, self.hidden, self.rank, self.eps = (
            call.streams,
            call.hidden,
            call.rank,
            call.eps,
        )

    def _compile(self, cfg):
        width = self.streams * self.hidden
        return tuple(
            CompiledProgram(program)
            for program in (
                _normalize(self.streams, self.hidden, self.eps),
                _project(width, self.rank + self.streams, self.rank),
                _project(self.rank, width),
                _mix_output(self.streams, self.hidden),
            )
        )

    def forward(self, residual, norm_weight, joint_weight, up_weight):
        norm, down, up, mix = self.program(self._compile)
        normalized = norm(residual, norm_weight)
        projected = down(normalized, joint_weight)
        mixed = mix(normalized, up(projected[:, : self.rank], up_weight))
        return mixed, projected[:, self.rank :]
