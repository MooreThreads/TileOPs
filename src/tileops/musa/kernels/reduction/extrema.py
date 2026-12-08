import tilelang
import tilelang.language as T
from tvm import tirx
from tvm.tirx.stmt_functor import ir_transform

from tileops._kernels.constants import VECTOR_ACCESS_BYTES, WARP_LANES, WARP_SHUFFLE_STAGES
from tileops._kernels.kernel_base import CompiledProgram
from tileops._kernels.reduction._primitives import (
    _LEADING_POLICY,
    _down_rows_kernel,
    _down_rows_vector_kernel,
    _vector_tiles,
    down_rows_splits,
)
from tileops._kernels.reduction.reduce import _extrema_rows_kernel
from tileops._kernels.tiling import ALIGNMENT, align_up


def _replace_extrema_combine(node):
    if isinstance(node, tirx.Call) and node.args and isinstance(node.args[0], tirx.StringImm):
        name = node.args[0].value
        if name in ("tileops::max_nan", "tileops::min_nan"):
            left, peer = node.args[1:]
            right = tirx.Var("extrema_peer", peer.dtype)
            left_magnitude = tirx.bitwise_and(tirx.reinterpret("uint32", left), 0x7FFFFFFF)
            right_magnitude = tirx.bitwise_and(tirx.reinterpret("uint32", right), 0x7FFFFFFF)
            has_nan = (
                tirx.bitwise_or(
                    tirx.Cast("uint32", left_magnitude > 0x7F800000),
                    tirx.Cast("uint32", right_magnitude > 0x7F800000),
                )
                != 0
            )
            nan = tirx.reinterpret("float32", tirx.const(0x7FC00000, "uint32"))
            combine = tirx.Max if name == "tileops::max_nan" else tirx.Min
            return tirx.Let(right, peer, tirx.Select(has_nan, nan, combine(left, right)))
    return None


def _compile_extrema(program, *config):
    func = program.get_tir(*config)
    func = func.with_body(ir_transform(func.body, None, _replace_extrema_combine))
    flags = list(program.compile_flags)
    header = next(index for index, flag in enumerate(flags) if flag.endswith("/nan_extrema.h"))
    del flags[header - 1 : header + 1]
    return tilelang.compile(
        func,
        out_idx=program.out_idx,
        execution_backend=program.execution_backend,
        target="musa",
        target_host=program.target_host,
        verbose=program.verbose,
        pass_configs=program.pass_configs,
        compile_flags=flags,
    )


@tilelang.jit(out_idx=[1], target="musa", compile_flags=["-O3"])
def _extrema_fold(segments, rows, cols, lanes, group, dtype, vector, minimum, sticky=False):
    identity = float("inf") if minimum else -float("inf")
    tile = lanes * vector
    panels, tail = divmod(cols, tile)
    warps = lanes // WARP_LANES

    def combine(left, right):
        if sticky:
            return T.if_then_else((left < right) | T.isnan(left), left, right)
        return T.min(left, right) if minimum else T.max(left, right)

    @T.prim_func
    def main(source: T.Tensor((segments, rows, cols), dtype), output: T.Tensor((rows,), dtype)):
        with T.Kernel(rows // group, threads=lanes * group) as block:
            thread = T.get_thread_binding()
            local_row = thread // lanes
            row = block * group + local_row
            lane = thread % lanes
            held = T.alloc_local((vector,), dtype)
            slots = T.alloc_local((vector,), dtype)
            invalid = T.alloc_local((vector,), "int32")
            partials = T.alloc_shared((group, warps), dtype)
            nan_partials = T.alloc_shared((group, warps), "int32")
            best = T.alloc_local((1,), dtype)
            any_nan = T.alloc_local((1,), "int32")
            if sticky:
                for item in T.vectorized(vector):
                    slots[item] = source[0, row, lane * vector + item]
            else:
                for item in T.unroll(vector):
                    slots[item] = T.cast(identity, dtype)
                    invalid[item] = 0
            for segment in T.unroll(segments):
                for panel in T.unroll(int(sticky), panels, unroll_factor=4 if sticky else 8):
                    for item in T.vectorized(vector):
                        held[item] = source[segment, row, panel * tile + lane * vector + item]
                    for item in T.unroll(vector):
                        slots[item] = combine(slots[item], held[item])
                        if not sticky:
                            invalid[item] |= T.cast(T.isnan(T.cast(held[item], "float32")), "int32")
                if tail > 0 and lane * vector < tail:
                    for item in T.vectorized(vector):
                        held[item] = source[segment, row, panels * tile + lane * vector + item]
                    for item in T.unroll(vector):
                        slots[item] = combine(slots[item], held[item])
                        if not sticky:
                            invalid[item] |= T.cast(T.isnan(T.cast(held[item], "float32")), "int32")
            best[0] = slots[0]
            if not sticky:
                any_nan[0] = invalid[0]
            for item in T.unroll(1, vector):
                best[0] = combine(best[0], slots[item])
                if not sticky:
                    any_nan[0] |= invalid[item]
            for stage in T.unroll(WARP_SHUFFLE_STAGES):
                peer = T.shfl_xor(best[0], (WARP_LANES // 2) >> stage)
                best[0] = combine(best[0], peer)
            if not sticky:
                any_nan[0] = T.cast(T.ballot(any_nan[0] != 0) != 0, "int32")
            if warps > 1:
                if lane % WARP_LANES == 0:
                    partials[local_row, lane // WARP_LANES] = best[0]
                    if not sticky:
                        nan_partials[local_row, lane // WARP_LANES] = any_nan[0]
                T.sync_threads()
                if lane < WARP_LANES:
                    best[0] = partials[local_row, lane % warps]
                    for stage in T.unroll(warps.bit_length() - 1):
                        peer = T.shfl_xor(best[0], (warps // 2) >> stage)
                        best[0] = combine(best[0], peer)
                    if not sticky:
                        any_nan[0] = nan_partials[local_row, lane % warps]
                        any_nan[0] = T.cast(T.ballot(any_nan[0] != 0) != 0, "int32")
            if lane == 0:
                if sticky:
                    output[row] = best[0]
                else:
                    output[row] = T.if_then_else(
                        any_nan[0] != 0, T.cast(float("nan"), dtype), best[0]
                    )

    return main


def _extrema_placement(rows, segments, vectors, sm_count, itemsize):
    """Widen lanes on sparse grids; on full grids group short half-precision rows."""
    lane_floor = 4 * WARP_LANES
    row_vectors = segments * vectors
    if rows < sm_count * 4:
        lanes = lane_floor
        while lanes < 1024 and row_vectors > lanes * 4:
            lanes *= 2
        return lanes, 1
    if itemsize == 2 and row_vectors <= lane_floor * 4 and rows % 2 == 0:
        return lane_floor, 2
    return 2 * lane_floor, 1


def _has_native_extrema(self):
    return (
        self.dtype_str in ("float16", "bfloat16", "float32")
        and self.dtype_str == self.out_dtype_str
    )


def extrema_fold_default_config(self):
    if not _has_native_extrema(self):
        return {"threads": self._default_threads(self.call)}
    segments = self._lead
    cols = self.N // segments
    vector = VECTOR_ACCESS_BYTES // self.dtype.itemsize
    lanes, group = _extrema_placement(
        self.M, segments, cols // vector, self.call.sm_count, self.dtype.itemsize
    )
    return {"threads": lanes * group, "group": group}


def compile_extrema_fold(self, cfg):
    if not _has_native_extrema(self):
        return _compile_extrema(self.kernel, cfg["threads"])
    segments = self._lead
    cols = self.N // segments
    vector = VECTOR_ACCESS_BYTES // self.dtype.itemsize
    group = cfg.get("group", 1)
    lanes = cfg["threads"] // group

    def compile_width(_config, width):
        sticky = (
            self.op_kind == "amin"
            and self.dtype_str == "float32"
            and segments == group == 1
            and width == vector
            and self.call.sm_count * 4 <= self.M
            and cols >= 2 * lanes * width
        )
        return CompiledProgram(
            _extrema_fold(
                segments,
                self.M,
                cols,
                lanes,
                group,
                self.dtype_str,
                width,
                self.op_kind == "amin",
                sticky,
            )
        )

    program = compile_width(cfg, vector)

    def launch(source):
        rows = source.reshape(segments, self.M, cols)
        if source.data_ptr() % VECTOR_ACCESS_BYTES:
            return self.program(compile_width, 1)(rows)
        return program(rows)

    return launch


def _row_extrema(rows, columns, kind, dtype, out_dtype, tile, block_rows, threads):
    if tile > columns:
        tile = 1 << (columns.bit_length() - 1)
    program = _extrema_rows_kernel(rows, columns, kind, dtype, out_dtype, tile)
    return _compile_extrema(program, min(rows, block_rows), threads)


def compile_extrema_rows(self, cfg):
    tile = cfg["tile_n"] if self._needs_tiling else align_up(self.N, ALIGNMENT)
    return _row_extrema(
        self.M,
        self.N,
        self.op_kind,
        self.dtype_str,
        self.out_dtype_str,
        tile,
        cfg["block_m"],
        cfg["threads"],
    )


def down_rows(reduced, kept, kind, dtype, out_dtype, splits):
    threads = _LEADING_POLICY.threads
    if splits == 1 and _vector_tiles(kept, dtype):
        program = _down_rows_vector_kernel(reduced, kept, kind, dtype, out_dtype, 0.0, "")
        return CompiledProgram(_compile_extrema(program))
    if splits == 1:
        program = _down_rows_kernel(reduced, kept, kind, dtype, out_dtype, threads, 1, 0.0, "")
        return CompiledProgram(_compile_extrema(program))
    partial = _down_rows_kernel(reduced, kept, kind, dtype, "float32", threads, splits, 0.0, "")
    finish = _down_rows_kernel(splits, kept, kind, "float32", out_dtype, threads, 1, 0.0, "")
    partial_pass = CompiledProgram(_compile_extrema(partial))
    finish_pass = CompiledProgram(_compile_extrema(finish))

    def launch(flat):
        return finish_pass(partial_pass(flat).reshape(splits, kept))

    return launch


def extrema_leading_launcher(self, _cfg):
    return down_rows(self.N, self.M, self.op_kind, self.dtype_str, self.out_dtype_str, self._splits)


def extrema_edge_launcher(self, _cfg):
    lead, kept, trail, planner, config = self.edge_plan(self.call)
    tile = config["tile_n"] if planner.needs_tiling else align_up(trail, ALIGNMENT)
    rows_pass = CompiledProgram(
        _row_extrema(
            lead * kept,
            trail,
            self.op_kind,
            self.dtype_str,
            "float32",
            tile,
            config["block_m"],
            config["threads"],
        )
    )
    columns_pass = down_rows(
        lead, kept, self.op_kind, "float32", self.out_dtype_str, down_rows_splits(lead, kept)
    )

    def launch(x):
        return columns_pass(rows_pass(x.reshape(lead * kept, trail)).reshape(lead, kept))

    return launch
