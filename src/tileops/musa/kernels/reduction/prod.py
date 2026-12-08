import tilelang
import tilelang.language as T

from tileops._kernels.constants import VECTOR_ACCESS_BYTES, WARP_LANES
from tileops._kernels.kernel_base import CompiledProgram

_LANES = 8 * WARP_LANES
_VECTOR = 2
_PAIR_BYTES = 2 * _VECTOR
_MAX_PLANES = VECTOR_ACCESS_BYTES // _PAIR_BYTES
_TILE = _LANES * _VECTOR


@tilelang.jit(out_idx=[1], target="musa")
def _short_leading_prod(planes, columns):
    dtype = "float16"

    @T.prim_func
    def main(source: T.Tensor((planes, columns), dtype), out: T.Tensor((columns,), dtype)):
        with T.Kernel(columns // _TILE, threads=_LANES) as block:
            first = (block * _LANES + T.get_thread_binding()) * _VECTOR
            loaded = T.alloc_local((planes, _VECTOR), dtype)
            stored = T.alloc_local((_VECTOR,), dtype)
            for plane in T.unroll(planes):
                for item in T.vectorized(_VECTOR):
                    loaded[plane, item] = source[plane, first + item]
            for item in T.unroll(_VECTOR):
                value = T.alloc_var(
                    "float32",
                    T.cast(loaded[0, item], "float32") * T.cast(loaded[1, item], "float32"),
                )
                for plane in T.unroll(2, planes - planes % 2, 2):
                    value = value * T.cast(loaded[plane, item], "float32")
                    value = value * T.cast(loaded[plane + 1, item], "float32")
                if planes % 2:
                    value = value * T.cast(loaded[planes - 1, item], "float32")
                stored[item] = T.cast(value, dtype)
            for item in T.vectorized(_VECTOR):
                out[first + item] = stored[item]

    return main


def prod_leading_launcher(original):
    """Preload at most one vector-access budget per lane for an unsplit FP16 fold."""

    def launcher(self, config):
        blocks, tail = divmod(self.M, _TILE)
        if (
            self.dtype_str != "float16"
            or self.out_dtype_str != self.dtype_str
            or self._splits != 1
            or not 2 <= self.N <= _MAX_PLANES
            or tail
            or blocks < 4 * self.call.sm_count
        ):
            return original(self, config)

        program = CompiledProgram(_short_leading_prod(self.N, self.M))

        def run(flat):
            if flat.data_ptr() % _PAIR_BYTES:
                return self.program(original.__get__(self))(flat)
            return program(flat)

        return run

    return launcher
