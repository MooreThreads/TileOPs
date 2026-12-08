import tilelang
import tilelang.language as T
from tvm import tirx
from tvm.tirx.stmt_functor import ir_transform


def _preserve_nan_check(node):
    """Test the FP32 magnitude bits before lowering folds the self-inequality away."""
    if isinstance(node, tirx.NE) and node.a.dtype == "float32" and node.a.same_as(node.b):
        bits = tirx.reinterpret("int32", node.a)
        return tirx.bitwise_and(bits, 0x7FFFFFFF) > 0x7F800000
    return None


class _ArgminProgram:
    """Reuse the inherited schedule and pair merge with a NaN-safe ordering key."""

    def __init__(self, program):
        self._program = program
        self.signature = program.signature

    def get_tir(self, *args, **kwargs):
        func = self._program.get_tir(*args, **kwargs)
        return func.with_body(ir_transform(func.body, None, _preserve_nan_check))

    def __call__(self, *args, **kwargs):
        program = self._program
        return tilelang.compile(
            self.get_tir(*args, **kwargs),
            out_idx=program.out_idx,
            execution_backend=program.execution_backend,
            target=program.target,
            target_host=program.target_host,
            verbose=program.verbose,
            pass_configs=program.pass_configs,
            compile_flags=program.compile_flags,
        )


def argmin_program(original):
    """Wrap only the input-ranking stage of the MUSA Argmin programs."""

    def program(self, call):
        return _ArgminProgram(original(self, call))

    return program


@tilelang.jit(out_idx=[1])
def argreduce_short_planes(planes: int, columns: int, take_min: bool):
    threads, width = 256 if take_min else 128, 2
    tile = threads * width

    @T.prim_func
    def main(x: T.Tensor((planes * columns,), "float16"), out: T.Tensor((columns,), "int64")):
        with T.Kernel(T.ceildiv(columns, tile), threads=threads) as block:
            lane = T.get_thread_binding()
            start = (block * threads + lane) * width
            values = T.alloc_local((planes, width), "float16")
            indices = T.alloc_local((width,), "int32")
            if columns % tile == 0 or start < columns:
                for plane in T.unroll(planes):
                    for slot in T.vectorized(width):
                        values[plane, slot] = x[plane * columns + start + slot]
                for slot in T.unroll(width):
                    best = T.alloc_local((1,), "float32")
                    best[0] = T.cast(values[0, slot], "float32")
                    indices[slot] = 0
                    for plane in T.unroll(planes - 1):
                        value = T.cast(values[plane + 1, slot], "float32")
                        better = value < best[0] if take_min else value > best[0]
                        if better or (T.isnan(value) and not T.isnan(best[0])):
                            best[0] = value
                            indices[slot] = plane + 1
                for slot in T.vectorized(width):
                    out[start + slot] = T.cast(indices[slot], "int64")

    return main
