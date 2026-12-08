import operator

import tilelang
import tilelang.language as T

from tileops._csrc import csrc_include
from tileops._kernels.constants import WARP_LANES
from tileops._kernels.philox import draw, uniform_of
from tileops._kernels.sampling.row_tiles import load_vector, pick_entry, vector_width
from tileops._kernels.sampling.sampling_from_probs import (
    SamplingFromProbsFwdKernel as _SamplingFromProbsFwdKernel,
)
from tileops._kernels.warp_reduce import warp_reduce
from tileops.musa.kernels.sampling._base import MusaSamplingKernel


def _split_draw(batch, vocab, vec, threads, parts, pace):
    """Publish part totals in one launch, then descend the winning part in the next.

    Match the shared kernel's float32 vector/warp folds and float64 descent. Only the winning
    CTA rebuilds its segment sums, so the same per-part total and prefix are used at both levels.
    """
    full = vocab // vec
    row_tiles = -(-full // threads)
    chunk = -(-row_tiles // parts)
    warps = threads // WARP_LANES
    grid = batch * parts
    leaves = chunk * warps
    leaf_span = -(-leaves // WARP_LANES)
    part_span = -(-parts // WARP_LANES)
    rounds = -(-chunk // pace)

    @T.macro
    def take(dst, slot, src, spot, inside):
        for col in T.unroll(vec):
            dst[slot, col] = T.float32(0)
        if inside:
            load_vector(dst, slot, src, spot, vec, True)

    @T.macro
    def fold(dst, src, slot):
        dst[0] = src[slot, 0]
        for col in T.serial(1, vec):
            dst[0] = dst[0] + src[slot, col]

    @T.macro
    def fold_part(probs, row, head, seg, cur, warp, spot):
        tx = T.get_thread_binding()
        for step in T.serial(rounds):
            for slot in T.unroll(pace):
                if step * pace + slot < chunk:
                    spot[0] = ((head + step * pace + slot) * threads + tx) * vec
                    take(cur, slot, probs, row + spot[0], spot[0] < full * vec)
            for slot in T.unroll(pace):
                if step * pace + slot < chunk:
                    fold(warp, cur, slot)
                    warp_reduce(warp, operator.add, high_first=True)
                    if tx % WARP_LANES == 0:
                        seg[(step * pace + slot) * warps + tx // WARP_LANES] = T.cast(
                            warp[0], "float64"
                        )
        T.sync_threads()

    @T.macro
    def sum_lanes(src, count, span, lane, acc):
        tx = T.get_thread_binding()
        if tx < WARP_LANES:
            acc[0] = T.float64(0)
            for item in T.serial(span):
                if tx * span + item < count:
                    acc[0] = acc[0] + src[tx * span + item]
            lane[tx] = acc[0]
        T.sync_threads()

    @T.macro
    def locate(src, count, span, frac, base, lane, pick, edge, acc, idx):
        tx = T.get_thread_binding()
        sum_lanes(src, count, span, lane, acc)
        if tx == 0:
            acc[0] = T.float64(0)
            for item in T.serial(WARP_LANES):
                edge[item + 1] = acc[0]
                acc[0] = acc[0] + lane[item]
            edge[0] = acc[0]
        T.sync_threads()
        if tx < WARP_LANES:
            acc[0] = edge[tx + 1]
            acc[1] = frac * edge[0] + base
            idx[0] = count
            idx[1] = -1
            for item in T.serial(span):
                entry = tx * span + item
                if entry < count:
                    if (idx[0] == count) & (acc[0] + src[entry] > acc[1]):
                        idx[0] = entry
                    if src[entry] > T.float64(0):
                        idx[1] = entry
                    acc[0] = acc[0] + src[entry]
            pick_entry(idx, pick, count)
        T.sync_threads()
        if tx == 0:
            acc[1] = frac * edge[0] + base
            acc[0] = edge[pick[0] // span + 1]
            for item in T.serial(span):
                entry = (pick[0] // span) * span + item
                if entry < pick[0]:
                    acc[0] = acc[0] + src[entry]
            edge[0] = acc[1] - acc[0]
        T.sync_threads()

    @T.prim_func
    def sampling_part_totals(
        probs: T.Tensor((batch * vocab,), "float32"),
        partial: T.Tensor((grid,), "float64"),
    ):
        with T.Kernel(grid, threads=threads) as bx:
            seg = T.alloc_shared((leaves,), "float64")
            lane = T.alloc_shared((WARP_LANES,), "float64")
            cur = T.alloc_local((pace, vec), "float32")
            warp = T.alloc_local((1,), "float32")
            spot = T.alloc_local((1,), "int32")
            acc = T.alloc_local((1,), "float64")

            fold_part(probs, bx // parts * vocab, bx % parts * chunk, seg, cur, warp, spot)
            sum_lanes(seg, leaves, leaf_span, lane, acc)
            if T.get_thread_binding() == 0:
                acc[0] = T.float64(0)
                for item in T.serial(WARP_LANES):
                    acc[0] = acc[0] + lane[item]
                partial[bx] = acc[0]

    @T.prim_func
    def sampling_draw_from_parts(
        probs: T.Tensor((batch * vocab,), "float32"),
        seed: T.Tensor((1,), "int64"),
        offset: T.Tensor((1,), "int64"),
        partial: T.Tensor((grid,), "float64"),
        samples: T.Tensor((batch,), "int32"),
    ):
        with T.Kernel(grid, threads=threads) as bx:
            tx = T.get_thread_binding()
            seg = T.alloc_shared((leaves,), "float64")
            chunks = T.alloc_shared((parts,), "float64")
            tail = T.alloc_shared((WARP_LANES,), "float64")
            lane = T.alloc_shared((WARP_LANES,), "float64")
            edge = T.alloc_shared((WARP_LANES + 1,), "float64")
            pick = T.alloc_shared((1,), "int32")
            warp_start = T.alloc_shared((1,), "int32")
            cur = T.alloc_local((pace, vec), "float32")
            warp = T.alloc_local((1,), "float32")
            acc = T.alloc_local((2,), "float64")
            idx = T.alloc_local((2,), "int32")
            counter = T.alloc_local((4,), "uint32")
            bump = T.alloc_local((2,), "uint32")
            key = T.alloc_local((2,), "uint32")
            spot = T.alloc_local((1,), "int32")
            aim = T.alloc_local((1,), "float64")

            line = bx // parts
            row = line * vocab
            head = bx % parts * chunk
            for step in T.serial(-(-parts // threads)):
                part = step * threads + tx
                if part < parts:
                    chunks[part] = partial[line * parts + part]
            T.sync_threads()
            draw(counter, key, bump, seed, offset, T.uint32(0), line)
            uniform = T.cast(uniform_of(counter[0]), "float64")
            locate(chunks, parts, part_span, uniform, T.float64(0), lane, pick, edge, acc, idx)

            if pick[0] == bx % parts:
                aim[0] = edge[0]
                fold_part(probs, row, head, seg, cur, warp, spot)
                locate(seg, leaves, leaf_span, T.float64(0), aim[0], lane, pick, edge, acc, idx)
                aim[0] = edge[0]
                if tx == 0:
                    warp_start[0] = (
                        row
                        + ((head + pick[0] // warps) * threads + pick[0] % warps * WARP_LANES) * vec
                    )
                T.sync_threads()
                if tx < WARP_LANES:
                    spot[0] = warp_start[0] + tx * vec
                    take(cur, 0, probs, spot[0], spot[0] - row < full * vec)
                    fold(warp, cur, 0)
                    tail[tx] = T.cast(warp[0], "float64")
                T.sync_threads()
                locate(tail, WARP_LANES, 1, T.float64(0), aim[0], lane, pick, edge, acc, idx)
                if tx == 0:
                    spot[0] = warp_start[0] + pick[0] * vec
                    acc[0] = edge[0]
                    idx[0] = -1
                    idx[1] = 0
                    for col in T.serial(vec):
                        if spot[0] - row + col < full * vec:
                            acc[1] = T.cast(probs[spot[0] + col], "float64")
                            if acc[1] > T.float64(0):
                                idx[1] = col
                                if (idx[0] < 0) & (acc[1] > acc[0]):
                                    idx[0] = col
                            acc[0] = acc[0] - acc[1]
                    samples[line] = spot[0] - row + T.if_then_else(idx[0] >= 0, idx[0], idx[1])

    return sampling_part_totals, sampling_draw_from_parts


class SamplingFromProbsFwdKernel(MusaSamplingKernel, _SamplingFromProbsFwdKernel):
    general = False
    preferred_over = frozenset({"sampling_from_probs"})

    def _compile(self, cfg: dict):
        if self._parts == 1:
            return super()._compile(cfg)

        vocab = self.call.vocab
        vec = vector_width(vocab, self.call.dtype.itemsize)
        totals, sample = _split_draw(
            self.call.batch, vocab, vec, self._THREADS, self._parts, self._PACE
        )
        target = {"kind": "musa", "arch": f"mp_{self.call.arch}"}
        flags = csrc_include("streaming_load.h", backend="musa")
        build_totals = tilelang.compile(totals, target=target, compile_flags=flags)
        draw_samples = tilelang.compile(sample, target=target, compile_flags=flags)

        def run(probs, seed, offset, partial, samples):
            build_totals(probs, partial)
            draw_samples(probs, seed, offset, partial, samples)

        return run
