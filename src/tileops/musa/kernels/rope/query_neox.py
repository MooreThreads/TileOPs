"""Paired register vectors for out-of-place query-only NeoX RoPE."""

import tilelang
import tilelang.language as T
import torch

from tileops._kernels.build_target import target_cache
from tileops._kernels.constants import WARP_LANES
from tileops._kernels.rope_positions import RoPENeoxPositionIdsKernel
from tileops.musa.kernels.constants import MAX_GRID_X_BLOCKS
from tileops.musa.kernels.rope._base import MusaRopeKernel

_PAIR_THREADS = 2 * WARP_LANES
_PAIR_VECTOR = 4
_MAX_SEGMENTS = 8


@target_cache(maxsize=64)
@tilelang.jit(target="musa", out_idx=[4])
def _query_rope(heads, head_size, half, rows, position_dtype, threads, vector):
    tokens = T.dynamic("tokens")
    slots = half // vector
    units = heads * slots
    tails = (head_size - 2 * half) // half
    shape = (tokens, heads * head_size)

    @T.prim_func
    def rotate(
        positions: T.Tensor((tokens,), position_dtype),
        query: T.Tensor(shape, "bfloat16"),
        cosine: T.Tensor((rows, half), "bfloat16"),
        sine: T.Tensor((rows, half), "bfloat16"),
        output: T.Tensor(shape, "bfloat16"),
    ):
        with T.Kernel(tokens * T.ceildiv(units, threads), threads=threads) as block:
            parts = T.ceildiv(units, threads)
            token = block // parts
            unit = block % parts * threads + T.get_thread_binding()
            if unit < units:
                column = unit % slots * vector
                start = unit // slots * head_size + column
                row = T.max(0, T.min(positions[token], rows - 1))
                low = T.alloc_local((vector,), "bfloat16")
                high = T.alloc_local((vector,), "bfloat16")
                cos_values = T.alloc_local((vector,), "bfloat16")
                sin_values = T.alloc_local((vector,), "bfloat16")
                for item in T.vectorized(vector):
                    low[item] = query[token, start + item]
                    high[item] = query[token, start + half + item]
                    cos_values[item] = cosine[row, column + item]
                    sin_values[item] = sine[row, column + item]
                for item in T.unroll(vector):
                    qlo, qhi = T.cast(low[item], "float32"), T.cast(high[item], "float32")
                    cos_value = T.cast(cos_values[item], "float32")
                    sin_value = T.cast(sin_values[item], "float32")
                    low[item] = T.cast(qlo * cos_value - qhi * sin_value, "bfloat16")
                    high[item] = T.cast(qhi * cos_value + qlo * sin_value, "bfloat16")
                for item in T.vectorized(vector):
                    output[token, start + item] = low[item]
                    output[token, start + half + item] = high[item]
                for segment in T.unroll(tails):
                    for item in T.vectorized(vector):
                        column_tail = start + (2 + segment) * half + item
                        output[token, column_tail] = query[token, column_tail]

    return rotate


class QueryOnlyRoPENeoxKernel(MusaRopeKernel, RoPENeoxPositionIdsKernel):
    def __init__(
        self,
        query_heads,
        key_heads,
        head_size,
        rotary_dim,
        max_position,
        dtype,
        config=None,
        *,
        position_dtype=torch.int64,
        offset_dtype=None,
        **device_terms,
    ):
        super().__init__(
            query_heads,
            key_heads,
            head_size,
            rotary_dim,
            max_position,
            dtype,
            config,
            position_dtype=position_dtype,
            offset_dtype=offset_dtype,
            **device_terms,
        )
        half = rotary_dim // 2
        units = query_heads * (half // _PAIR_VECTOR)
        self._paired_parts = units // _PAIR_THREADS
        self._can_pair = (
            not self.inplace
            and not key_heads
            and offset_dtype is None
            and dtype == torch.bfloat16
            and half % _PAIR_VECTOR == 0
            and head_size % half == 0
            and 2 < head_size // half <= _MAX_SEGMENTS
            and units > 0
            and units % _PAIR_THREADS == 0
            and self.build_target.arch == 31
        )
        self._paired_build = (
            query_heads,
            head_size,
            half,
            max_position,
            self.dtype_to_str(position_dtype),
            _PAIR_THREADS,
            _PAIR_VECTOR,
        )

    def _compile_paired(self, cfg):
        return _query_rope(*self._paired_build)

    def forward(self, positions, query, key, offsets, cos, sin):
        tokens = positions.numel()
        blocks = tokens * self._paired_parts
        alignment = _PAIR_VECTOR * query.element_size()
        if (
            not self._can_pair
            or key is not None
            or offsets is not None
            or self.config != self.default_config
            or tokens == 0
            or self._shape(tokens)
            or not 2 * self._sm_count <= blocks <= MAX_GRID_X_BLOCKS
            or not query.is_contiguous()
            or any(tensor.data_ptr() % alignment for tensor in (query, cos, sin))
        ):
            return super().forward(positions, query, key, offsets, cos, sin)
        launch = self.program(self._compile_paired)
        output = launch(positions.view(-1), query.view(tokens, query.shape[-1]), cos, sin)
        return output.view(query.shape), None
