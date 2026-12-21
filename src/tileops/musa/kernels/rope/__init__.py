import tilelang
import torch
from tilelang import tvm
from tvm import tirx

from tileops._kernels.constants import MAX_GRID_YZ_BLOCKS, VECTOR_ACCESS_BYTES, WARP_LANES
from tileops._kernels.rope_cos_sin import RoPECosSinKernel as _RoPECosSinKernel
from tileops._kernels.rope_cos_sin import (  # lint: import-boundary allow: rewrite the shared program's 64-bit shuffles for MUSA.
    _rope_cos_sin_kernel,
)
from tileops._kernels.rope_positions import RoPENeoxPositionIdsKernel as _RoPENeoxPositionIdsKernel
from tileops._kernels.rope_positions import RoPENonNeoxKernel as _RoPENonNeoxKernel
from tileops.musa.kernels.rope._base import MusaRopeKernel
from tileops.musa.kernels.rope.cos_sin import (
    DENSE_ROPE_VECTOR,
    PARTIAL_ROPE_VECTOR,
    dense_partial_rows,
    dense_rope_rows,
)
from tileops.musa.kernels.rope.longrope import LongRoPENeoxKernel
from tileops.musa.kernels.rope.query_neox import QueryOnlyRoPENeoxKernel


class RoPENonNeoxKernel(MusaRopeKernel, _RoPENonNeoxKernel):
    pass


class RoPENeoxPositionIdsKernel(MusaRopeKernel, _RoPENeoxPositionIdsKernel):
    pass


class RoPECosSinKernel(MusaRopeKernel, _RoPECosSinKernel):
    def _dense_threads(self, x, cos, sin, cu_seqlens, offset):
        if (
            self.call.inplace
            or self.call.interleaved
            or cu_seqlens is not None
            or not isinstance(offset, int)
            or self.dtype != torch.bfloat16
            or self.call.cos_dtype != torch.float32
            or self.call.sin_dtype != torch.float32
            or self.config != self.default_config
            or self.build_target.arch != 31
            or not x.is_contiguous()
        ):
            return 0

        partial = self.call.head_dim > 2 * self.call.rotary_half
        vector = PARTIAL_ROPE_VECTOR if partial else DENSE_ROPE_VECTOR
        if self.call.rotary_half % vector or self.call.head_dim % vector:
            return 0
        if (
            not partial
            and self.call.rotary_half % (VECTOR_ACCESS_BYTES // self.dtype.itemsize) == 0
        ):
            return 0

        batches, tokens = x.shape[:2]
        if (
            not 0 < batches <= MAX_GRID_YZ_BLOCKS
            or tokens == 0
            or not 0 <= offset <= min(cos.shape[0], sin.shape[0]) - tokens
            or x.data_ptr() % (vector * x.element_size())
            or cos.data_ptr() % VECTOR_ACCESS_BYTES
            or sin.data_ptr() % VECTOR_ACCESS_BYTES
        ):
            return 0

        slots = self.call.rotary_half // vector
        if partial:
            threads = 2 * WARP_LANES
            units = self.call.heads * slots
            if not 0 < units <= threads:
                return 0
            rows = threads // units
            blocks = -(-tokens // rows) * batches
            return threads if blocks >= 2 * self.build_target.sm_count else 0

        units = ((self.call.heads + 1) // 2) * slots
        if (
            batches * tokens < 2 * self.build_target.sm_count
            or not WARP_LANES <= units <= 8 * WARP_LANES
        ):
            return 0
        return -(-units // WARP_LANES) * WARP_LANES

    def _compile_dense_rows(self, cfg, threads):
        if self.call.head_dim > 2 * self.call.rotary_half:
            return dense_partial_rows(
                self.call.heads, self.call.head_dim, self.call.rotary_half, threads
            )
        return dense_rope_rows(self.call.heads, self.call.rotary_half, threads)

    def forward(self, x, cos, sin, cu_seqlens, seqlen_offsets):
        threads = self._dense_threads(x, cos, sin, cu_seqlens, seqlen_offsets)
        if not threads:
            return super().forward(x, cos, sin, cu_seqlens, seqlen_offsets)
        end = seqlen_offsets + x.shape[1]
        launch = self.program(self._compile_dense_rows, threads)
        return launch(x, cos[seqlen_offsets:end], sin[seqlen_offsets:end])

    def _compile(
        self,
        cfg: dict,
        vec: int,
        unit_columns: bool,
        wide: bool,
        contiguous: bool,
        in_table: bool,
        index: str,
    ):
        if self.call.seqlens_dtype is None or self.call.offset_dtype is None:
            return super()._compile(cfg, vec, unit_columns, wide, contiguous, in_table, index)
        builder = _rope_cos_sin_kernel(
            self.call.heads,
            self.call.head_dim,
            self.call.rotary_half,
            self.call.interleaved,
            self.call.inplace,
            self.dtype_str,
            self.dtype_to_str(self.call.cos_dtype),
            self.dtype_to_str(self.call.sin_dtype),
            self.dtype_to_str(self.call.seqlens_dtype),
            self.dtype_to_str(self.call.offset_dtype),
            vec,
            unit_columns,
            contiguous,
            in_table,
            index,
        )
        prim = builder.get_tir(cfg["threads"], 1 if wide else cfg["heads"])
        body = tirx.stmt_functor.ir_transform(prim.body, None, _musa_shuffle64, ["tirx.Call"])
        return tilelang.compile(
            prim.with_body(body), target="musa", pass_configs=builder.pass_configs
        )


def _musa_shuffle64(node):
    """Keep 64-bit offsets intact even when MUSA narrows the shuffle's input."""
    if not isinstance(node, tirx.Call) or node.dtype != "int64":
        return None
    if not node.op.same_as(tvm.ir.Op.get("tl.shfl_sync")):
        return None
    mask, value, lane, width = node.args
    bits = tirx.Cast("uint64", value)
    low = tirx.Call("uint32", node.op, [mask, tirx.Cast("uint32", bits), lane, width])
    high = tirx.Call("uint32", node.op, [mask, tirx.Cast("uint32", bits >> 32), lane, width])
    return tirx.Cast("int64", (tirx.Cast("uint64", high) << 32) | tirx.Cast("uint64", low))


REGISTRY = {
    op: {
        "rope_neox_positions": RoPENeoxPositionIdsKernel,
        "rope_gptj": RoPENonNeoxKernel,
    }
    for op in ("RoPEFwdOp", "RoPELlama31FwdOp", "YaRNFwdOp")
}
REGISTRY["RoPEFwdOp"]["rope_neox_positions"] = QueryOnlyRoPENeoxKernel
REGISTRY["LongRoPEFwdOp"] = {
    "rope_neox_positions": LongRoPENeoxKernel,
    "rope_gptj": RoPENonNeoxKernel,
}
REGISTRY["RoPECosSinFwdOp"] = {"rope_cos_sin": RoPECosSinKernel}
