"""MUSA register tiling for the hyper-connection post mix."""

import tilelang
import tilelang.language as T
import torch

from tileops._kernels.kernel_base import CompiledProgram
from tileops._kernels.sequence_modeling.hyper_connection import HyperConnectionPostKernel

_LANES = 256
_VECTOR_BYTES = 8
_VECTOR = _VECTOR_BYTES // torch.bfloat16.itemsize
_TILE = _LANES * _VECTOR
_MAX_WEIGHT_REGISTERS = 32


@tilelang.jit(target="musa", compile_flags=["-O3"])
def _post_vector(streams, cols):
    rows = T.dynamic("rows")
    column_tiles = T.ceildiv(cols, _TILE)

    @T.prim_func
    def main(
        branch: T.Tensor((rows, cols), "bfloat16"),
        residual: T.Tensor((rows, streams, cols), "bfloat16"),
        post: T.Tensor((rows, streams), "bfloat16"),
        comb: T.Tensor((rows, streams, streams), "bfloat16"),
        output: T.Tensor((rows, streams, cols), "bfloat16"),
    ):
        with T.Kernel(rows * column_tiles, threads=_LANES) as tile:
            token = tile // column_tiles
            column = (tile % column_tiles) * _TILE + T.get_thread_binding() * _VECTOR
            if cols % _TILE == 0 or column < cols:
                post_weights = T.alloc_local((streams,), "float32")
                combine_weights = T.alloc_local((streams, streams), "float32")
                values = T.alloc_local((streams + 1, _VECTOR), "bfloat16")
                result = T.alloc_local((streams, _VECTOR), "bfloat16")
                for stream in T.vectorized(streams):
                    post_weights[stream] = T.cast(post[token, stream], "float32")
                for incoming in T.unroll(streams):
                    for stream in T.vectorized(streams):
                        combine_weights[incoming, stream] = T.cast(
                            comb[token, incoming, stream], "float32"
                        )
                for element in T.vectorized(_VECTOR):
                    values[0, element] = branch[token, column + element]
                for incoming in T.unroll(streams):
                    for element in T.vectorized(_VECTOR):
                        values[incoming + 1, element] = residual[token, incoming, column + element]
                for stream in T.unroll(streams):
                    for element in T.unroll(_VECTOR):
                        total = T.alloc_var("float32")
                        total = post_weights[stream] * T.cast(values[0, element], "float32")
                        for incoming in T.unroll(streams):
                            total += combine_weights[incoming, stream] * T.cast(
                                values[incoming + 1, element], "float32"
                            )
                        result[stream, element] = T.cast(total, "bfloat16")
                for stream in T.unroll(streams):
                    for element in T.vectorized(_VECTOR):
                        output[token, stream, column + element] = result[stream, element]

    return main


class HyperConnectionPostVectorKernel(HyperConnectionPostKernel):
    """Use a single short vector per lane on bandwidth-bound calls with compact weights."""

    def _compile(self, cfg, regime):
        if (
            regime != "wide"
            or cfg != self.default_config
            or self.mix_dtype != torch.bfloat16
            or self.vector < _VECTOR
            or self.c < _TILE
            or self.n & (self.n - 1)
            or self.n * (self.n + 1) > _MAX_WEIGHT_REGISTERS
        ):
            return super()._compile(cfg, regime)

        packed = CompiledProgram(_post_vector(self.n, self.c))
        original = super()._compile

        def launch(branch, residual, post, comb, output):
            if any(tensor.data_ptr() % _VECTOR_BYTES for tensor in (branch, residual, post, comb)):
                return self.program(original, regime)(branch, residual, post, comb, output)
            return packed(branch, residual, post, comb, output)

        return launch
