import tilelang
import tilelang.language as T
import torch

from tileops._kernels.constants import LOG2E
from tileops._kernels.sampling.row_tiles import INF_BITS, vector_width
from tileops._kernels.sampling.top_p_mask import TopPMaskFwdKernel as _TopPMaskFwdKernel
from tileops.musa.kernels.sampling._base import MusaSamplingKernel
from tileops.musa.kernels.sampling.min_p_mask import _key_ops, partial_max

_BINS = 256
_DIGIT_BITS = 8
_POSITIVE_INF_KEY = (1 << 31) | INF_BITS


@T.macro
def _load_row_max(top, partial, row, parts, decode):
    if T.get_thread_binding() == 0:
        peak = T.alloc_local((1,), "uint32")
        peak[0] = T.uint32(0)
        for part in T.serial(parts):
            peak[0] = T.max(peak[0], partial[row, part])
        top[0] = decode(peak[0])
    T.sync_threads()


@T.macro
def _finite_max(value):
    return (T.reinterpret(value, "uint32") & T.uint32(0x7FFFFFFF)) < T.uint32(INF_BITS)


@tilelang.jit(target="musa")
def _tally_weights(batch, vocab, dtype, tile, level, fraction_bits):
    """Publish one weighted radix histogram per row tile, without a grid barrier.

    Split fixed-point weights into limbs narrow enough for every logit of a tile to
    land in one uint32 bin, then reassemble the exact sum without 64-bit atomics.
    """
    _, _, decode = _key_ops(dtype)
    parts = -(-vocab // tile)
    step = 32 - _DIGIT_BITS * (level + 1)
    width = 32 - tile.bit_length()
    fixed = fraction_bits > 0
    pieces = -(-fraction_bits // width) if fixed else 1
    last_width = fraction_bits - width * (pieces - 1)
    weight_dtype = "uint64" if fixed else "float32"

    @T.prim_func
    def main(
        logits: T.Tensor((batch, vocab), dtype),
        p: T.Tensor((batch,), "float32"),
        partial: T.Tensor((batch, parts), "uint32"),
        bracket: T.Tensor((batch,), "uint32"),
        weights: T.Tensor((batch, parts, _BINS), weight_dtype),
    ):
        with T.Kernel(parts, batch, threads=_BINS) as (part, row):
            thread = T.get_thread_binding()
            hist = T.alloc_shared((pieces, _BINS), "uint32" if fixed else "float32")
            top = T.alloc_shared((1,), "float32")
            scaled = T.alloc_local((1,), "float32")
            total = T.alloc_local((1,), "uint64")
            for piece in T.unroll(pieces):
                hist[piece, thread] = T.cast(0, "uint32" if fixed else "float32")
            _load_row_max(top, partial, row, parts, decode)

            if _finite_max(top[0]) and p[row] > T.float32(0) and p[row] < T.float32(1):
                prefix = T.uint32(0) if level == 0 else bracket[row] >> (step + _DIGIT_BITS)
                for item in T.serial(tile // _BINS):
                    column = part * tile + item * _BINS + thread
                    if column < vocab:
                        value = T.cast(logits[row, column], "float32")
                        raw = T.reinterpret(value, "uint32")
                        key = raw ^ T.if_then_else(raw >> 31 != 0, ~T.uint32(0), T.uint32(1 << 31))
                        moved = key >> step
                        if moved >> _DIGIT_BITS == prefix:
                            bin_id = T.cast(moved & T.uint32(_BINS - 1), "int32")
                            scaled[0] = T.exp2((value - top[0]) * T.float32(LOG2E))
                            if fixed:
                                for piece in T.unroll(pieces):
                                    scaled[0] *= T.if_then_else(
                                        piece == pieces - 1,
                                        T.float32(2.0**last_width),
                                        T.float32(2.0**width),
                                    )
                                    limb = T.cast(scaled[0], "uint32")
                                    T.atomic_add(hist[piece, bin_id], limb)
                                    scaled[0] -= T.cast(limb, "float32")
                            else:
                                T.atomic_add(hist[0, bin_id], scaled[0])
            T.sync_threads()

            if fixed:
                total[0] = T.uint64(0)
                for piece in T.unroll(pieces):
                    shift = T.max(0, fraction_bits - (piece + 1) * width)
                    total[0] += T.cast(hist[piece, thread], "uint64") << shift
                weights[row, part, thread] = total[0]
            else:
                weights[row, part, thread] = hist[0, thread]

    return main


@tilelang.jit(target="musa")
def _choose_bin(batch, parts, level, fraction_bits):
    """Fold tile bins, then follow the highest bin that reaches the row's target mass."""
    step = 32 - _DIGIT_BITS * (level + 1)
    fixed = fraction_bits > 0
    weight_dtype = "uint64" if fixed else "float32"

    @T.prim_func
    def main(
        weights: T.Tensor((batch, parts, _BINS), weight_dtype),
        p: T.Tensor((batch,), "float32"),
        bracket: T.Tensor((batch,), "uint32"),
        mass: T.Tensor((batch, 2), "float32"),
    ):
        with T.Kernel(batch, threads=_BINS) as row:
            thread = T.get_thread_binding()
            subtotal = T.alloc_local((1,), weight_dtype)
            neighbor = T.alloc_local((1,), "float32")
            suffix = T.alloc_shared((_BINS + 1,), "float32")
            picked = T.alloc_shared((1,), "int32")

            subtotal[0] = T.cast(0, weight_dtype)
            for part in T.serial(parts):
                subtotal[0] += weights[row, part, thread]
            suffix[thread] = T.cast(subtotal[0], "float32") * T.float32(2.0**-fraction_bits)
            if thread == 0:
                suffix[_BINS] = T.float32(0)
                picked[0] = 0
            T.sync_threads()
            for stage in T.serial(_DIGIT_BITS):
                index = thread + (1 << stage)
                neighbor[0] = T.float32(0)
                if index < _BINS:
                    neighbor[0] = suffix[index]
                T.sync_threads()
                suffix[thread] += neighbor[0]
                T.sync_threads()

            carried = T.float32(0) if level == 0 else mass[row, 0]
            target = suffix[0] * p[row] if level == 0 else mass[row, 1]
            if carried + suffix[thread] >= target:
                T.atomic_max(picked[0], thread)
            T.sync_threads()
            if thread == 0:
                prefix = T.uint32(0) if level == 0 else bracket[row]
                bracket[row] = prefix + (T.cast(picked[0], "uint32") << step)
                mass[row, 0] = carried + suffix[picked[0] + 1]
                mass[row, 1] = target

    return main


@tilelang.jit(target="musa")
def _write_mask(batch, vocab, dtype, tile):
    _, _, decode = _key_ops(dtype)
    parts = -(-vocab // tile)

    @T.prim_func
    def main(
        logits: T.Tensor((batch, vocab), dtype),
        p: T.Tensor((batch,), "float32"),
        partial: T.Tensor((batch, parts), "uint32"),
        bracket: T.Tensor((batch,), "uint32"),
        masked: T.Tensor((batch, vocab), dtype),
    ):
        with T.Kernel(parts, batch, threads=_BINS) as (part, row):
            thread = T.get_thread_binding()
            top = T.alloc_shared((1,), "float32")
            _load_row_max(top, partial, row, parts, decode)
            key = bracket[row]
            raw = key ^ T.if_then_else(key >> 31 != 0, T.uint32(1 << 31), ~T.uint32(0))
            cut = T.if_then_else(
                key > T.uint32(_POSITIVE_INF_KEY),
                T.infinity("float32"),
                T.reinterpret(raw, "float32"),
            )
            for item in T.serial(tile // _BINS):
                column = part * tile + item * _BINS + thread
                if column < vocab:
                    value = logits[row, column]
                    remove = _finite_max(top[0]) and (
                        p[row] == T.float32(0)
                        or (p[row] < T.float32(1) and T.cast(value, "float32") < cut)
                    )
                    masked[row, column] = T.if_then_else(
                        remove, T.cast(-T.infinity("float32"), dtype), value
                    )

    return main


class TopPMaskFwdKernel(MusaSamplingKernel, _TopPMaskFwdKernel):
    """Use kernel boundaries for split-row radix passes and reuse the one-CTA path."""

    general = False
    preferred_over = frozenset({"top_p_mask_fwd"})

    @property
    def autotune_configs(self) -> list[dict] | None:
        """Only the inherited one-CTA program has tuning knobs."""
        return None if self._parts > 1 else super().autotune_configs

    def _split_shape(self):
        vocab = self.call.vocab
        alignment = _BINS * vector_width(vocab, self.dtype.itemsize)
        tile = -(-vocab // (self._parts * alignment)) * alignment
        bits = vocab.bit_length()
        fraction_bits = bits + 24 if 2 * bits + 24 <= 64 else 0
        return tile, -(-vocab // tile), fraction_bits

    def _compile_split(self, _config):
        batch, vocab, dtype = self.call.batch, self.call.vocab, self.dtype_str
        tile, parts, fraction_bits = self._split_shape()
        return (
            partial_max.compile(batch, vocab, dtype, tile, _BINS),
            tuple(
                (
                    _tally_weights.compile(batch, vocab, dtype, tile, level, fraction_bits),
                    _choose_bin.compile(batch, parts, level, fraction_bits),
                )
                for level in range(self._passes)
            ),
            _write_mask.compile(batch, vocab, dtype, tile),
        )

    def forward(self, logits, p):
        if self._parts == 1:
            return super().forward(logits, p)
        self._require_devices(logits=logits, p=p)
        reduce, passes, mask = self.program(self._compile_split)
        batch = self.call.batch
        _, parts, fraction_bits = self._split_shape()
        partial = logits.new_empty((batch, parts), dtype=torch.uint32)
        weights = logits.new_empty(
            (batch, parts, _BINS), dtype=torch.uint64 if fraction_bits else torch.float32
        )
        bracket = logits.new_empty((batch,), dtype=torch.uint32)
        mass = logits.new_empty((batch, 2), dtype=torch.float32)
        masked = torch.empty_like(logits)
        reduce(logits, partial)
        for tally, choose in passes:
            tally(logits, p, partial, bracket, weights)
            choose(weights, p, bracket, mass)
        mask(logits, p, partial, bracket, masked)
        return masked
