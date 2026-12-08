import tilelang
import tilelang.language as T

from tileops._kernels.constants import WARP_LANES, WARP_SHUFFLE_STAGES

THREADS = 256
BINS = 256
TILE = 2048
WARPS = THREADS // WARP_LANES


def _key_ops(dtype):
    bits, infinity = {
        "float16": (16, 0x7C00),
        "bfloat16": (16, 0x7F80),
        "float32": (32, 0x7F800000),
    }[dtype]
    sign, mask = 1 << (bits - 1), (1 << bits) - 1
    storage = f"uint{bits}"

    @T.macro
    def key(value):
        raw = T.cast(T.reinterpret(value, storage), "uint32")
        ordered = raw ^ T.if_then_else(raw & T.uint32(sign) != 0, T.uint32(mask), T.uint32(sign))
        return T.if_then_else(
            raw & T.uint32(sign - 1) > T.uint32(infinity), T.uint32(mask), ordered
        )

    return bits, sign, mask, key


@tilelang.jit(target="musa")
def radix_count(batch, vocab, dtype, digit):
    """Count one descending digit, with independent histograms per warp."""
    bits, _, _, key = _key_ops(dtype)
    shift = bits - 8 * (digit + 1)
    blocks = (vocab + TILE - 1) // TILE
    items = TILE // THREADS

    @T.prim_func
    def main(
        logits: T.Tensor((batch, vocab), dtype),
        state: T.Tensor((batch, 2), "uint32"),
        counts: T.Tensor((batch, blocks, BINS), "int32"),
    ):
        with T.Kernel(blocks, batch, threads=THREADS) as (block, row):
            lane = T.get_thread_binding()
            histogram = T.alloc_shared((WARPS, BINS), "int32")
            values = T.alloc_local((items,), dtype)
            subtotal = T.alloc_local((1,), "int32")
            prefix = T.uint32(0) if digit == 0 else state[row, 0] >> T.uint32(shift + 8)
            start = block * TILE + lane * items

            for warp in T.unroll(WARPS):
                histogram[warp, lane] = 0
            for item in T.vectorized(items):
                if start + item < vocab:
                    values[item] = logits[row, start + item]
            T.sync_threads()

            for item in T.unroll(items):
                if start + item < vocab:
                    moved = key(values[item]) >> T.uint32(shift)
                    if moved >> T.uint32(8) == prefix:
                        bin_id = T.cast(moved & T.uint32(BINS - 1), "int32")
                        T.atomic_add(histogram[lane // WARP_LANES, bin_id], 1)
            T.sync_threads()

            subtotal[0] = 0
            for warp in T.unroll(WARPS):
                subtotal[0] += histogram[warp, lane]
            counts[row, block, lane] = subtotal[0]

    return main


@tilelang.jit(target="musa")
def radix_choose(batch, vocab, bits, digit):
    """Find the bin containing k, and carry only the settled key and residual rank."""
    shift = bits - 8 * (digit + 1)
    blocks = (vocab + TILE - 1) // TILE

    @T.prim_func
    def main(
        counts: T.Tensor((batch, blocks, BINS), "int32"),
        k: T.Tensor((batch,), "int32"),
        previous: T.Tensor((batch, 2), "uint32"),
        selected: T.Tensor((batch, 2), "uint32"),
    ):
        with T.Kernel(batch, threads=THREADS) as row:
            thread = T.get_thread_binding()
            bin_id = BINS - 1 - thread
            lane = thread % WARP_LANES
            warp = thread // WARP_LANES
            warp_totals = T.alloc_shared((WARPS,), "int32")
            count = T.alloc_local((1,), "int32")
            inclusive = T.alloc_local((1,), "int32")
            prefix = T.uint32(0) if digit == 0 else previous[row, 0]
            rank = T.min(k[row], vocab) if digit == 0 else T.cast(previous[row, 1], "int32")

            count[0] = 0
            for block in T.unroll(blocks):
                count[0] += counts[row, block, bin_id]
            inclusive[0] = count[0]
            for step in T.unroll(WARP_SHUFFLE_STAGES):
                offset = T.int32(1) << step
                prior = T.shfl_up(inclusive[0], offset)
                inclusive[0] += T.if_then_else(lane >= offset, prior, 0)
            if lane == WARP_LANES - 1:
                warp_totals[warp] = inclusive[0]
            T.sync_threads()
            for other in T.unroll(WARPS - 1):
                if other < warp:
                    inclusive[0] += warp_totals[other]

            above = inclusive[0] - count[0]
            if above < rank and rank <= inclusive[0]:
                selected[row, 0] = prefix | (T.cast(bin_id, "uint32") << T.uint32(shift))
                selected[row, 1] = T.cast(rank - above, "uint32")

    return main


@tilelang.jit(out_idx=[3], target="musa")
def radix_mask(batch, vocab, dtype):
    _, sign, nan_key, key = _key_ops(dtype)
    items = TILE // THREADS
    blocks = (vocab + TILE - 1) // TILE

    @T.prim_func
    def main(
        logits: T.Tensor((batch, vocab), dtype),
        k: T.Tensor((batch,), "int32"),
        state: T.Tensor((batch, 2), "uint32"),
        out: T.Tensor((batch, vocab), dtype),
    ):
        with T.Kernel(blocks, batch, threads=THREADS) as (block, row):
            lane = T.get_thread_binding()
            start = block * TILE + lane * items
            values = T.alloc_local((items,), dtype)
            cutoff = T.if_then_else(
                state[row, 0] == T.uint32(sign), T.uint32(sign - 1), state[row, 0]
            )
            whole = k[row] >= vocab

            for item in T.vectorized(items):
                if start + item < vocab:
                    values[item] = logits[row, start + item]
            for item in T.unroll(items):
                if start + item < vocab:
                    ordered = key(values[item])
                    if not whole and (ordered < cutoff or ordered == T.uint32(nan_key)):
                        values[item] = T.cast(-T.infinity("float32"), dtype)
            for item in T.vectorized(items):
                if start + item < vocab:
                    out[row, start + item] = values[item]

    return main
