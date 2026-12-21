from tileops._kernels.kernel_base import CompiledProgram
from tileops._kernels.reduction.softmax import _softmax_streaming_kernel, _SoftmaxKernelBase
from tileops._ops.reduction import (
    AllFwdOp,
    AmaxFwdOp,
    AminFwdOp,
    AnyFwdOp,
    ArgmaxFwdOp,
    ArgminFwdOp,
    CountNonzeroFwdOp,
    CumprodFwdOp,
    CumsumFwdOp,
    LogSoftmaxFwdOp,
    LogSumExpFwdOp,
    MeanFwdOp,
    ProdFwdOp,
    SoftmaxFwdOp,
    StdFwdOp,
    SumFwdOp,
    VarFwdOp,
    VarMeanFwdOp,
    VectorNormFwdOp,
)
from tileops.musa.kernels.reduction._base import MusaReductionKernel
from tileops.musa.kernels.reduction.all_rows import all_packed_rows_compile
from tileops.musa.kernels.reduction.any_rows import any_packed_rows_compile
from tileops.musa.kernels.reduction.argreduce import (
    argmin_program,
    argreduce_rows_program,
    argreduce_short_planes,
    argreduce_strided_program,
)
from tileops.musa.kernels.reduction.count_nonzero import (
    count_nonzero_edge_launcher,
    count_nonzero_rows_compile,
)
from tileops.musa.kernels.reduction.cumprod import cumprod_scan_rows
from tileops.musa.kernels.reduction.cumsum import cumsum_scan_rows
from tileops.musa.kernels.reduction.extrema import (
    compile_extrema_fold,
    compile_extrema_rows,
    extrema_edge_launcher,
    extrema_fold_default_config,
    extrema_leading_launcher,
)
from tileops.musa.kernels.reduction.logical_reduce import (
    logical_edge_two_pass,
    logical_reduce_edge_launcher,
)
from tileops.musa.kernels.reduction.logsumexp import logsumexp_held_edges, logsumexp_held_rows
from tileops.musa.kernels.reduction.logsumexp_wide import wide_row_launcher, wide_split_launcher
from tileops.musa.kernels.reduction.mean import mean_contiguous_compile
from tileops.musa.kernels.reduction.prod import prod_leading_launcher
from tileops.musa.kernels.reduction.softmax import (
    init_softmax_warp_rows,
    softmax_fused_split_threads,
    softmax_row_f32,
    softmax_wide_16bit,
)
from tileops.musa.kernels.reduction.softmax_held import (
    softmax_rows_compile,
    softmax_rows_forward,
    softmax_split_launcher,
)
from tileops.musa.kernels.reduction.std import STD_VECTOR_ITEMS, std_held_16bit
from tileops.musa.kernels.reduction.sum_contiguous import sum_contiguous_compile
from tileops.musa.kernels.reduction.sum_leading import sum_leading_launcher
from tileops.musa.kernels.reduction.var_mean import variance_rows
from tileops.musa.kernels.reduction.variance import (
    std_held_rows_f32,
    variance_held_edges_f16,
    variance_held_rows_f32,
    variance_mean_held_edges_f16,
    variance_mean_held_rows_f32,
)


def _clamped_block_m(getter):
    """Cap a row block at two rows, and at ``M`` so a tile never copies past the input.

    MUSA's one-tile row kernel is fastest at one or two rows a block; eight rows
    stage eight rows of shared memory per block for no reuse.
    """

    def default_config(self):
        cfg = getter(self)
        if "block_m" in cfg:
            cfg = {**cfg, "block_m": min(cfg["block_m"], 2, self.M)}
        return cfg

    return property(default_config)


def _cumulative_default(getter):
    def default_config(self):
        cfg = getter(self)
        if "block_m" in cfg:
            cfg = {**cfg, "block_m": min(cfg["block_m"], 8, self.M)}
        return cfg

    return property(default_config)


def _power_of_two_seg_n(getter):
    """Round a split's segment width up to a power of two.

    MUSA miscompiles the block reductions of a ``(1, seg_n)`` fragment at some
    non-power-of-two widths (2560, 3072 and 3584 among the aligned ones the split
    planner emits), folding each segment to the reduction's identity instead.
    """

    def split_seg_n(cls, call):
        seg_n = getter(cls, call)
        return 1 << (seg_n - 1).bit_length() if seg_n > 0 else seg_n

    return classmethod(split_seg_n)


def _argreduce_strided_default_config(self):
    block_m, wide = 512, 256
    resident = self.build_target.sm_count * (2048 // wide)
    one_wave = -(-self.M // block_m) <= resident
    long_walk = self.N * self.dtype.itemsize >= 24
    threads = wide if (one_wave and self.N >= 4) or long_walk else 128
    return {"block_m": block_m, "threads": threads}


def _argreduce_strided_compile(original):
    def compile_(self, cfg):
        if (
            2 <= self.N <= 8
            and self.M % 2 == 0
            and 512 * self.build_target.sm_count <= self.M
            and self.reduce_axes == (0,)
            and self.dtype_str == "float16"
        ):
            return argreduce_short_planes.compile(self.N, self.M, self.op_kind == "argmin")
        return original(self, cfg)

    return compile_


def _softmax_streaming_compile(original):
    def compile_(self, config):
        call = self.call
        dtype = self.dtype_str
        if call.axis == len(call.shape) - 1 and dtype == self.dtype_to_str(call.out_dtype):
            if dtype in ("float16", "bfloat16"):
                narrow = call.op_kind == "log_softmax" or call.m <= 32 * call.sm_count
                threads, held_groups = (512, 2) if narrow else (1024, 1)
                if call.n >= 32768 and call.n % (threads * 8) == 0:
                    return softmax_wide_16bit.compile(
                        call.m, call.n, dtype, call.op_kind == "log_softmax", threads, held_groups
                    )
            if (
                call.op_kind == "softmax"
                and dtype == "float32"
                and call.n >= 65536
                and call.n % 8192 == 0
            ):
                return softmax_row_f32.compile(call.m, call.n)
        return original(self, config)

    return compile_


def _log_softmax_rows_compile(original):
    """Prefer a single row in registers when each lane holds one or two 16-byte vectors."""

    def compile_(self, config):
        call = self.call
        dtype = self.dtype_str
        if (
            call.axis == len(call.shape) - 1
            and dtype in ("float16", "bfloat16")
            and call.dtype == call.out_dtype
            and call.m >= call.sm_count
        ):
            for threads in (512, 256, 128):
                groups, tail = divmod(call.n, threads * 8)
                if not tail and 1 <= groups <= 2:
                    return softmax_wide_16bit.compile(call.m, call.n, dtype, True, threads, groups)
        return original(self, config)

    return compile_


def _reduces_contiguous_suffix(call):
    rank = len(call.shape)
    return call.axes == tuple(range(rank - len(call.axes), rank))


def _held_edge_threads(planes, rows, cols, sm_count):
    vector = 8
    if planes * vector <= 64 and rows >= sm_count and cols % vector == 0:
        vectors = cols // vector
        if 128 <= vectors <= 512:
            return 1 << (vectors - 1).bit_length()
    return None


def _std_held_edge_threads(planes, rows, cols, sm_count):
    vector = STD_VECTOR_ITEMS
    if planes * vector <= 64 and rows >= sm_count and cols % vector == 0:
        vectors = cols // vector
        if 128 <= vectors <= 512 and vectors & (vectors - 1) == 0:
            return vectors
    return None


def _logsumexp_compile(original):
    def compile_(self, config):
        call = self.call
        if self.dtype_str in ("float16", "bfloat16") and _reduces_contiguous_suffix(call):
            block_rows, row_threads = (8, 64) if self.dtype_str == "float16" else (4, 128)
            if (
                2048 <= call.n <= row_threads * 64
                and call.n % 8 == 0
                and call.m >= block_rows * call.sm_count
            ):
                wide = wide_row_launcher(call, self.dtype_str, streaming=False)
                if wide is not None:
                    return wide
                return logsumexp_held_rows.compile(call.m, call.n, self.dtype_str)
        return original(self, config)

    return compile_


def _logsumexp_streaming_compile(original):
    def compile_(self, config):
        if _reduces_contiguous_suffix(self.call):
            wide = wide_row_launcher(self.call, self.dtype_str, streaming=True)
            if wide is not None:
                return wide
        return original(self, config)

    return compile_


def _logsumexp_split_launcher(original):
    def launcher(self, config):
        if _reduces_contiguous_suffix(self.call):
            wide = wide_split_launcher(self.call, self.dtype_str)
            if wide is not None:
                return wide
        return original(self, config)

    return launcher


def _logsumexp_edge_launcher(original):
    def launcher(self, config):
        if self.dtype_str == "float16":
            planes, rows, cols = self.view
            threads = _held_edge_threads(planes, rows, cols, self.call.sm_count)
            if threads is not None:
                return logsumexp_held_edges.compile(planes, rows, cols, threads)
        return original(self, config)

    return launcher


def _variance_compile(original, builder):
    def compile_(self, config):
        call = self.call
        if (
            self.dtype_str == "float32"
            and _reduces_contiguous_suffix(call)
            and 4 * 1024 <= call.n <= 16 * 1024
            and call.n % 4 == 0
            and call.m >= 2 * call.sm_count
            and call.correction < call.n
        ):
            return builder.compile(call.m, call.n, call.correction)
        return original(self, config)

    return compile_


def _variance_edge_launcher(original, *, with_mean=False):
    def launcher(self, config):
        call = self.call
        if self.dtype_str == "float16" and call.correction < call.n:
            planes, rows, cols, *_ = self.edge_plan(call)
            threads = _std_held_edge_threads(planes, rows, cols, call.sm_count)
            if threads is not None:
                builder = variance_mean_held_edges_f16 if with_mean else variance_held_edges_f16
                program = CompiledProgram(
                    builder.compile(planes, rows, cols, threads, call.correction)
                )
                if with_mean:
                    return lambda x: program(x.reshape(planes, rows, cols))
                return lambda x: (program(x.reshape(planes, rows, cols)), None)
        return original(self, config)

    return launcher


def _std_rows_compile(original):
    f32_compile = _variance_compile(original, std_held_rows_f32)

    def compile_(self, config):
        call = self.call
        if (
            self.dtype_str in ("float16", "bfloat16")
            and _reduces_contiguous_suffix(call)
            and call.n % STD_VECTOR_ITEMS == 0
            and call.correction < call.n
        ):
            if call.m >= 2 * call.sm_count:
                vectors_per_lane = 2
                lanes = -(-call.n // (vectors_per_lane * STD_VECTOR_ITEMS))
                threads = 1 << (lanes - 1).bit_length()
                if (
                    128 <= threads <= 512
                    and call.n == threads * vectors_per_lane * STD_VECTOR_ITEMS
                ):
                    return std_held_16bit.compile(
                        1, call.m, call.n, threads, call.correction, self.dtype_str, False
                    )
            else:
                threads = 512
                vector_tile = threads * STD_VECTOR_ITEMS
                vectors_per_thread = call.n // vector_tile
                if 2 <= vectors_per_thread <= 8 and call.n % vector_tile == 0:
                    return std_held_16bit.compile(
                        1, call.m, call.n, threads, call.correction, self.dtype_str, False
                    )
        return f32_compile(self, config)

    return compile_


def _std_edges_launcher(original):
    def launcher(self, config):
        call = self.call
        if self.dtype_str in ("float16", "bfloat16") and call.correction < call.n:
            planes, rows, cols, *_ = self.edge_plan(call)
            threads = _held_edge_threads(planes, rows, cols, call.sm_count)
            if threads is not None:
                program = CompiledProgram(
                    std_held_16bit.compile(
                        planes, rows, cols, threads, call.correction, self.dtype_str, True
                    )
                )
                return lambda x: (program(x.reshape(planes, rows, cols)), None)
        return original(self, config)

    return launcher


_OPS = (
    AllFwdOp,
    AmaxFwdOp,
    AminFwdOp,
    AnyFwdOp,
    ArgmaxFwdOp,
    ArgminFwdOp,
    CountNonzeroFwdOp,
    CumprodFwdOp,
    CumsumFwdOp,
    LogSoftmaxFwdOp,
    LogSumExpFwdOp,
    MeanFwdOp,
    ProdFwdOp,
    SoftmaxFwdOp,
    StdFwdOp,
    SumFwdOp,
    VarFwdOp,
    VarMeanFwdOp,
    VectorNormFwdOp,
)
_ARCHS = (80, 86, 89)
_EXCLUDE: set[str] = set()


def _kernels(op_cls):
    types = op_cls.kernel_types
    general = next(key for key, base in types.items() if base.general)
    included = {
        key: base
        for key, base in types.items()
        if key not in _EXCLUDE and any(arch in _ARCHS for arch in (base.supported_archs or ()))
    }
    kernels = {}
    for key, base in included.items():
        preferred = {f"{name}_musa" for name in base.preferred_over if name in included}
        preferred.add(f"{general}_musa" if key != general else general)
        namespace = {"general": False, "preferred_over": frozenset(preferred)}
        if op_cls is CumsumFwdOp and key == "cumulative_row_scan":
            namespace["_scan_rows"] = cumsum_scan_rows(base._scan_rows)
        if op_cls is CumprodFwdOp and key == "cumulative_row_scan":
            namespace["_scan_rows"] = cumprod_scan_rows(base._scan_rows)
        if op_cls in (AllFwdOp, AnyFwdOp) and key == "logical_reduce_edge_two_pass":
            namespace["_launcher"] = logical_reduce_edge_launcher(logical_edge_two_pass)
        if op_cls is CountNonzeroFwdOp and key == "logical_reduce_edge_two_pass":
            namespace["_launcher"] = count_nonzero_edge_launcher(logical_edge_two_pass)
        if op_cls in (AmaxFwdOp, AminFwdOp):
            if key == "reduce_fold":
                namespace["_compile"] = compile_extrema_fold
                namespace["default_config"] = property(extrema_fold_default_config)
            elif key == "reduce_leading":
                namespace["_launcher"] = extrema_leading_launcher
            elif key == "reduce_edge":
                namespace["_launcher"] = extrema_edge_launcher
            elif key == general:
                namespace["_compile"] = compile_extrema_rows
        if op_cls is CountNonzeroFwdOp and key == "logical_reduce":
            namespace["_compile"] = count_nonzero_rows_compile(base._compile)
        if op_cls is AnyFwdOp and key == "logical_reduce":
            namespace["_compile"] = any_packed_rows_compile(base._compile)
        if op_cls is AllFwdOp and key == "logical_reduce":
            namespace["_compile"] = all_packed_rows_compile(base._compile)
        if op_cls is SumFwdOp and key == "reduce_leading":
            namespace["_launcher"] = sum_leading_launcher(base._launcher)
        if op_cls is ProdFwdOp and key == "reduce_leading":
            namespace["_launcher"] = prod_leading_launcher(base._launcher)
        if op_cls is SumFwdOp and key == "reduce_fold":
            namespace["_compile"] = sum_contiguous_compile(
                base._compile, _reduces_contiguous_suffix
            )
        if op_cls is MeanFwdOp and key == "reduce_fold":
            namespace["_compile"] = mean_contiguous_compile(
                base._compile, _reduces_contiguous_suffix
            )
        if base.__name__ == "ArgreduceKernel":
            namespace["_program"] = argreduce_rows_program(base._program)
        elif base.__name__ == "ArgreduceStridedKernel":
            namespace["_program"] = argreduce_strided_program
        if op_cls is ArgminFwdOp:
            namespace["_program"] = argmin_program(namespace.get("_program", base._program))
        if base.__name__ == "ArgreduceStridedKernel":
            namespace["default_config"] = property(_argreduce_strided_default_config)
            namespace["_compile"] = _argreduce_strided_compile(base._compile)
        if base.__name__.startswith("LogSumExp"):
            namespace["default_config"] = _clamped_block_m(base.default_config.fget)
        if base.__name__ == "LogSumExpKernel":
            namespace["_compile"] = _logsumexp_compile(base._compile)
        if base.__name__ == "LogSumExpStreamingKernel":
            namespace["_compile"] = _logsumexp_streaming_compile(base._compile)
        if base.__name__ == "LogSumExpSplitKernel":
            namespace["_launcher"] = _logsumexp_split_launcher(base._launcher)
        if base.__name__ == "LogSumExpEdgeSplitKernel":
            namespace["_launcher"] = _logsumexp_edge_launcher(base._launcher)
        if op_cls is VarFwdOp and base.__name__ == "WelfordReduceKernel":
            namespace["_compile"] = _variance_compile(base._compile, variance_held_rows_f32)
            namespace["_reduce_rows"] = variance_rows(base._reduce_rows, _reduces_contiguous_suffix)
        if op_cls is VarFwdOp and base.__name__ == "WelfordEdgeKernel":
            namespace["_launcher"] = _variance_edge_launcher(base._launcher)
        if op_cls is StdFwdOp and base.__name__ == "WelfordReduceKernel":
            namespace["_compile"] = _std_rows_compile(base._compile)
        if op_cls is StdFwdOp and base.__name__ == "WelfordEdgeKernel":
            namespace["_launcher"] = _std_edges_launcher(base._launcher)
        if op_cls is VarMeanFwdOp and base.__name__ == "WelfordReduceKernel":
            namespace["_compile"] = _variance_compile(base._compile, variance_mean_held_rows_f32)
            namespace["_reduce_rows"] = variance_rows(
                base._reduce_rows, _reduces_contiguous_suffix, with_mean=True
            )
        if op_cls is VarMeanFwdOp and base.__name__ == "WelfordEdgeKernel":
            namespace["_launcher"] = _variance_edge_launcher(base._launcher, with_mean=True)
        if base.__name__ == "CumulativeKernel":
            namespace["default_config"] = _cumulative_default(base.default_config.fget)
        if base.__name__ == "SoftmaxWarpRowsKernel":
            namespace["__init__"] = init_softmax_warp_rows
        if base.__name__ == "SoftmaxSplitKernel":
            namespace["fused_split_threads"] = classmethod(softmax_fused_split_threads)
        if op_cls in (SoftmaxFwdOp, LogSoftmaxFwdOp):
            if base.__name__ == "SoftmaxKernel" or (
                op_cls is SoftmaxFwdOp and base.__name__ == "SoftmaxWarpRowsKernel"
            ):
                namespace["forward"] = softmax_rows_forward(base.forward)
            if op_cls is SoftmaxFwdOp and base.__name__ == "SoftmaxKernel":
                namespace["_compile"] = softmax_rows_compile(base._compile)
            if base.__name__ == "SoftmaxSplitKernel":
                namespace["_launcher"] = softmax_split_launcher(base._launcher)
        if base.__name__ == "SoftmaxStreamingKernel":
            namespace["_compile"] = _softmax_streaming_compile(base._compile)
            original_refusal = base.refusal

            def refusal(cls, call, _original=original_refusal):
                """Serve only the rows a second read beats a row fragment on.

                A 16-bit row of 32768 columns and any row of 65536 take less than half
                this kernel's time than the one-tile kernel's fragment: 4.8 against 15.7
                ms, 11.7 against 23.5, and 30.9 against 33.6 in float32. Below that the
                one-tile kernel wins with the threads the config below gives it, 3.3
                against 8.7 ms at 16384 columns in float32.
                """
                wide = (call.dtype.itemsize == 2 and call.n >= 32768) or call.n >= 65536
                if wide and cls.split_seg_n(call) == 0:
                    return None
                return _original(call)

            namespace["refusal"] = classmethod(refusal)
            # An SM holds 3072 threads; 2048 keeps every thread the 64 registers the
            # streaming schedule is planned around, twice the CUDA figure it started from.
            namespace["THREADS_PER_SM"] = 2048

            def initialize(self, call):
                _SoftmaxKernelBase.__init__(self, call)
                ctas_per_sm = type(self).THREADS_PER_SM // self.default_config["threads"]
                self.kernel = _softmax_streaming_kernel(
                    call.m,
                    call.n,
                    call.op_kind,
                    self.dtype_str,
                    self.dtype_to_str(call.out_dtype),
                    min(call.m, ctas_per_sm * call.sm_count),
                    ctas_per_sm,
                    call.smem_budget // ctas_per_sm - 1024,
                )
                self.init_config(None)

            namespace["__init__"] = initialize
            # An 8 KB tile, two vectors a thread, walks a row faster here than the 16 KB
            # one the CUDA schedule is built around: measured over the 32768-column rows,
            # 4.7 ms against 5.6 ms at the CUDA tile and 15.3 ms in one tile.
            namespace["default_config"] = property(
                lambda self: {
                    "threads": 8192 // (2 * (16 // self.call.dtype.itemsize)),
                    "accesses": 2,
                }
            )
        if base.__name__ == "SoftmaxKernel":
            if op_cls is LogSoftmaxFwdOp:
                namespace["_compile"] = _log_softmax_rows_compile(base._compile)
            base_default = base.default_config.fget
            base_configs = base.autotune_configs.fget

            def default_config(self, _base=base_default):
                """One row a block on a wide row, at the threads its fragment needs.

                16384 columns: 1.87 ms at 512 threads against 3.36 at 256 in bfloat16;
                in float32 3.26 at 1024 against 3.32 at 256.
                """
                cfg = dict(_base(self))
                if self.N >= 16384:
                    cfg.update(
                        block_m=1,
                        tile_n=0,
                        threads=1024 if self.dtype.itemsize == 4 else 512,
                    )
                return cfg

            def autotune_configs(self, _base=base_configs):
                """One candidate on a wide row: the tuner's back-to-back runs read the row
                out of L2 and rank the narrow block first, which the flushed timing does
                not."""
                if self.N >= 16384:
                    return [self.default_config]
                return _base(self)

            namespace["default_config"] = property(default_config)
            namespace["autotune_configs"] = property(autotune_configs)
        if hasattr(base, "split_seg_n"):
            namespace["split_seg_n"] = _power_of_two_seg_n(base.split_seg_n.__func__)
        kernels[key] = type(base.__name__, (MusaReductionKernel, base), namespace)
    return kernels


REGISTRY = {op.__name__: _kernels(op) for op in _OPS}
