import tilelang
import tilelang.language as T
import torch

from tileops._kernels.constants import VECTOR_ACCESS_BYTES, WARP_LANES, WARP_SHUFFLE_STAGES
from tileops._kernels.sampling.min_p_mask import MinPMaskFwdKernel as _MinPMaskFwdKernel
from tileops._kernels.sampling.row_tiles import vector_width
from tileops.musa.kernels.sampling._base import MusaSamplingKernel


def _key_ops(dtype):
    bits, infinity = {
        "float16": (16, 0x7C00),
        "bfloat16": (16, 0x7F80),
        "float32": (32, 0x7F800000),
    }[dtype]
    storage = f"uint{bits}"
    sign, mask = 1 << (bits - 1), (1 << bits) - 1

    @T.macro
    def encode(value):
        raw = T.cast(T.reinterpret(value, storage), "uint32")
        flip = ((T.uint32(0) - (raw >> T.uint32(bits - 1))) & T.uint32(sign - 1)) | T.uint32(sign)
        ordered = raw ^ flip
        return T.Select(raw & T.uint32(sign - 1) > T.uint32(infinity), T.uint32(mask), ordered)

    @T.macro
    def decode(ordered):
        raw = ordered ^ T.if_then_else(
            ordered & T.uint32(sign) != 0, T.uint32(sign), T.uint32(mask)
        )
        return T.cast(T.reinterpret(T.cast(raw, storage), dtype), "float32")

    return bits, encode, decode


@tilelang.jit(target="musa")
def partial_max(batch, vocab, dtype, tile, threads):
    """Reduce disjoint row tiles to one NaN-propagating ordered key per CTA."""
    bits, encode, _ = _key_ops(dtype)
    vec = vector_width(vocab, bits // 8)
    parts = T.ceildiv(vocab, tile)
    warps = threads // WARP_LANES

    @T.prim_func
    def main(
        logits: T.Tensor[(batch, vocab), dtype],
        partial: T.Tensor((batch, parts), "uint32"),
    ):
        with T.Kernel(parts, batch, threads=threads) as (part, row):
            thread = T.get_thread_binding()
            lane = thread % WARP_LANES
            held = T.alloc_local((vec,), dtype)
            peak = T.alloc_local((1,), "uint32")
            warp_peaks = T.alloc_shared((warps,), "uint32")
            peak[0] = T.uint32(0)
            for step in T.unroll(tile // (threads * vec)):
                start = part * tile + (step * threads + thread) * vec
                if start < vocab:
                    for item in T.vectorized(vec):
                        held[item] = logits[row, start + item]
                    for item in T.unroll(vec):
                        peak[0] = T.max(peak[0], encode(held[item]))
            for step in T.serial(WARP_SHUFFLE_STAGES):
                peer = T.shfl_xor(peak[0], 16 >> step, width=WARP_LANES)
                peak[0] = T.max(peak[0], peer)
            if lane == 0:
                warp_peaks[thread // WARP_LANES] = peak[0]
            T.sync_threads()
            if thread == 0:
                peak[0] = warp_peaks[0]
                for warp in T.unroll(1, warps):
                    peak[0] = T.max(peak[0], warp_peaks[warp])
                partial[row, part] = peak[0]

    return main


@tilelang.jit(target="musa")
def mask_from_partial(batch, vocab, dtype, reduce_tile, tile, threads):
    """Merge the partial keys once per mask CTA and broadcast its row cutoff."""
    bits, _, decode = _key_ops(dtype)
    vec = vector_width(vocab, bits // 8)
    parts = T.ceildiv(vocab, reduce_tile)

    @T.prim_func
    def main(
        logits: T.Tensor[(batch, vocab), dtype],
        min_p: T.Tensor((batch,), "float32"),
        partial: T.Tensor((batch, parts), "uint32"),
        masked: T.Tensor[(batch, vocab), dtype],
    ):
        with T.Kernel(T.ceildiv(vocab, tile), batch, threads=threads) as (block, row):
            thread = T.get_thread_binding()
            cutoff = T.alloc_shared((1,), "float32")
            peak = T.alloc_local((1,), "uint32")
            held = T.alloc_local((vec,), dtype)
            if thread < WARP_LANES:
                peak[0] = T.uint32(0)
                for step in T.unroll(T.ceildiv(parts, WARP_LANES)):
                    part = step * WARP_LANES + thread
                    if part < parts:
                        peak[0] = T.max(peak[0], partial[row, part])
                for step in T.serial(WARP_SHUFFLE_STAGES):
                    peer = T.shfl_xor(peak[0], 16 >> step, width=WARP_LANES)
                    peak[0] = T.max(peak[0], peer)
                if thread == 0:
                    cutoff[0] = decode(peak[0]) + T.log(min_p[row])
            T.sync_threads()
            bound = cutoff[0]
            for step in T.unroll(tile // (threads * vec)):
                start = block * tile + (step * threads + thread) * vec
                if start < vocab:
                    for item in T.vectorized(vec):
                        held[item] = logits[row, start + item]
                    for item in T.unroll(vec):
                        held[item] = T.if_then_else(
                            T.cast(held[item], "float32") < bound,
                            T.cast(-T.infinity("float32"), dtype),
                            held[item],
                        )
                    for item in T.vectorized(vec):
                        masked[row, start + item] = held[item]

    return main


class MinPMaskFwdKernel(MusaSamplingKernel, _MinPMaskFwdKernel):
    """Split long vector-aligned rows and shrink byte tiles to fill small grids."""

    general = False
    supported_archs = [31, 32]
    preferred_over = frozenset({"min_p_mask_fwd"})

    _REDUCE_TILE_BYTES = 8192
    _MASK_TILE_BYTES = 4096
    _TARGET_REDUCE_WAVES = 2
    _MIN_SPLIT_TILES = 16
    _THREADS_SPLIT = 128

    def _tile_bytes(self):
        row_bytes = self.call.vocab * self.dtype.itemsize
        reduce_bytes = self._REDUCE_TILE_BYTES
        mask_bytes = self._MASK_TILE_BYTES
        reduce_parts = -(-row_bytes // reduce_bytes)
        if self.call.batch * reduce_parts < self.call.sm_count * self._TARGET_REDUCE_WAVES:
            reduce_bytes //= 2
            mask_bytes //= 2
        return reduce_bytes, mask_bytes

    def _compile_split(self, _cfg):
        batch, vocab, dtype = self.call.batch, self.call.vocab, self.dtype_str
        reduce_bytes, mask_bytes = self._tile_bytes()
        reduce_tile = reduce_bytes // self.dtype.itemsize
        mask_tile = mask_bytes // self.dtype.itemsize
        return (
            partial_max.compile(batch, vocab, dtype, reduce_tile, self._THREADS_SPLIT),
            mask_from_partial.compile(
                batch, vocab, dtype, reduce_tile, mask_tile, self._THREADS_SPLIT
            ),
        )

    def forward(self, logits, min_p):
        row_bytes = self.call.vocab * self.dtype.itemsize
        prefer_split = (
            row_bytes >= self._MIN_SPLIT_TILES * self._REDUCE_TILE_BYTES
            and row_bytes % VECTOR_ACCESS_BYTES == 0
        )
        if self._parts == 1 and not prefer_split:
            return super().forward(logits, min_p)
        self._require_devices(logits=logits, min_p=min_p)
        reduce, mask = self.program(self._compile_split)
        reduce_bytes, _ = self._tile_bytes()
        parts = -(-row_bytes // reduce_bytes)
        partial = torch.empty((self.call.batch, parts), dtype=torch.uint32, device=logits.device)
        masked = torch.empty_like(logits)
        reduce(logits, partial)
        mask(logits, min_p, partial, masked)
        return masked
