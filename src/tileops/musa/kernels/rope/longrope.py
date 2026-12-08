"""Low-wave NeoX rotation sharing one table lookup between a Q/K vector pair."""

import tilelang
import tilelang.language as T
import torch

from tileops._kernels.build_target import target_cache
from tileops._kernels.constants import MAX_GRID_YZ_BLOCKS
from tileops._kernels.rope_positions import RoPENeoxPositionIdsKernel
from tileops.musa.kernels.rope._base import MusaRopeKernel

_THREADS = 192
_VECTOR = 4


@target_cache(maxsize=64)
def _paired_positions(heads, head_size, rows, dtype, position_dtype, offset_dtype, threads, vec):
    tokens = T.dynamic("tokens")
    half = head_size // 2
    slots = half // vec
    units = heads * slots
    shape = (tokens, heads * head_size)
    tables = (rows, half)

    @T.prim_func
    def rotate(
        positions: T.Tensor((tokens,), position_dtype),
        query: T.Tensor(shape, dtype),
        key: T.Tensor(shape, dtype),
        offsets: T.Tensor((tokens,), offset_dtype),
        cosine: T.Tensor(tables, dtype),
        sine: T.Tensor(tables, dtype),
        query_out: T.Tensor(shape, dtype),
        key_out: T.Tensor(shape, dtype),
    ):
        with T.Kernel(tokens, T.ceildiv(units, threads), threads=threads) as (token, part):
            unit = part * threads + T.get_thread_binding()
            if unit < units:
                slot = unit % slots * vec
                col = unit // slots * head_size + slot
                ql = T.alloc_local((vec,), dtype)
                qh = T.alloc_local((vec,), dtype)
                kl = T.alloc_local((vec,), dtype)
                kh = T.alloc_local((vec,), dtype)
                cs = T.alloc_local((vec,), dtype)
                sn = T.alloc_local((vec,), dtype)
                for lane in T.vectorized(vec):
                    ql[lane] = query[token, col + lane]
                    qh[lane] = query[token, col + half + lane]
                    kl[lane] = key[token, col + lane]
                    kh[lane] = key[token, col + half + lane]
                pos = T.Cast("int64", positions[token]) + T.Cast("int64", offsets[token])
                row = T.Cast("int32", T.max(0, T.min(pos, rows - 1)))
                for lane in T.vectorized(vec):
                    cs[lane] = cosine[row, slot + lane]
                    sn[lane] = sine[row, slot + lane]
                for lane in T.unroll(vec):
                    c, s = T.Cast("float32", cs[lane]), T.Cast("float32", sn[lane])
                    q_low, q_high = T.Cast("float32", ql[lane]), T.Cast("float32", qh[lane])
                    k_low, k_high = T.Cast("float32", kl[lane]), T.Cast("float32", kh[lane])
                    ql[lane] = T.Cast(dtype, q_low * c - q_high * s)
                    qh[lane] = T.Cast(dtype, q_high * c + q_low * s)
                    kl[lane] = T.Cast(dtype, k_low * c - k_high * s)
                    kh[lane] = T.Cast(dtype, k_high * c + k_low * s)
                for lane in T.vectorized(vec):
                    query_out[token, col + lane] = ql[lane]
                    query_out[token, col + half + lane] = qh[lane]
                    key_out[token, col + lane] = kl[lane]
                    key_out[token, col + half + lane] = kh[lane]

    return tilelang.compile(
        rotate,
        out_idx=[6, 7],
        target="musa",
        pass_configs={tilelang.PassConfigKey.TL_DISABLE_SAFE_MEMORY_ACCESS: True},
    )


class LongRoPENeoxKernel(MusaRopeKernel, RoPENeoxPositionIdsKernel):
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
        self._paired_units = query_heads * (half // _VECTOR)
        self._paired_parts = -(-self._paired_units // _THREADS)
        self._can_pair = (
            query_heads == key_heads
            and rotary_dim == head_size
            and not self.inplace
            and half % _VECTOR == 0
            and max_position <= 1 << 31
            and dtype == torch.bfloat16
            and offset_dtype is not None
            and self._paired_units >= _THREADS
            and self._paired_parts <= MAX_GRID_YZ_BLOCKS
            and self.build_target.arch == 31
        )
        if self._can_pair:
            self._paired_build = (
                query_heads,
                head_size,
                max_position,
                self.dtype_str,
                self.dtype_to_str(position_dtype),
                self.dtype_to_str(offset_dtype),
            )

    def _use_paired(self, tokens: int) -> bool:
        if not self._can_pair or tokens == 0 or self.config != self.default_config:
            return False
        threads, units = self.config["threads"], self.config["units"]
        old_parts = self._shape(tokens) or -(-self._token_units // (threads * units))
        return tokens * old_parts <= 2 * self._sm_count and self._paired_parts > old_parts

    def _compile_paired(self, cfg):
        return _paired_positions(*self._paired_build, _THREADS, _VECTOR)

    def forward(self, positions, query, key, offsets, cos, sin):
        tokens = positions.numel()
        if (
            not self._use_paired(tokens)
            or key is None
            or offsets is None
            or any(
                tensor.data_ptr() % (_VECTOR * query.element_size())
                for tensor in (query, key, cos, sin)
            )
        ):
            return super().forward(positions, query, key, offsets, cos, sin)
        program = self.program(self._compile_paired)
        q, k = program(
            positions.view(-1),
            query.view(tokens, query.shape[-1]),
            key.view(tokens, key.shape[-1]),
            offsets.view(-1),
            cos,
            sin,
        )
        return q.view(query.shape), k.view(key.shape)
