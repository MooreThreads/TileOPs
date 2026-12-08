import tilelang
import tilelang.language as T

from tileops._kernels.constants import WARP_LANES

LANES = WARP_LANES
WARPS = 2


@tilelang.jit(
    out_idx=[], target="musa", pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True}
)
def paired_ungrouped_topk(tokens, experts, picks, scale, dtype):
    """Select within two warp partitions and merge their sorted shortlists."""
    width = experts // (WARPS * LANES)
    merge_steps = picks.bit_length()

    @T.prim_func
    def route(
        logits: T.Tensor((tokens, experts), dtype),
        bias: T.Tensor((experts,), "float32"),
        weights: T.Tensor((tokens, picks), "float32"),
        indices: T.Tensor((tokens, picks), "int32"),
    ):
        with T.Kernel(tokens, threads=WARPS * LANES) as token:
            thread = T.get_thread_binding()
            lane, warp = thread % LANES, thread // LANES
            scores = T.alloc_local((width,), "float32")
            ranked = T.alloc_local((width,), "uint32")
            shortlist_scores = T.alloc_shared((WARPS, picks), "float32")
            shortlist_ranks = T.alloc_shared((WARPS, picks), "uint32")
            shortlist_ids = T.alloc_shared((WARPS, picks), "int32")

            for slot in T.unroll(width):
                expert = thread * width + slot
                logit = T.cast(logits[token, expert], "float32")
                scores[slot] = T.Select(
                    logit < -87.3365447505531,
                    0.0,
                    1.0 / (1.0 + T.exp2(logit * -1.4426950408889634)),
                )
                bits = T.reinterpret(scores[slot] + bias[expert], "uint32")
                magnitude = bits & T.uint32(0x7FFFFFFF)
                ordered = T.Select(bits >> 31 != 0, ~bits, bits ^ T.uint32(0x80000000))
                ranked[slot] = T.Select(
                    magnitude > T.uint32(0x7F800000),
                    T.uint32(0xFFFFFFFF),
                    T.Select(magnitude == 0, T.uint32(0x80000000), ordered),
                )
            for item in T.serial(picks):
                peak = T.alloc_var("uint32", 0)
                expert_id = T.alloc_var("int32", experts)
                payload = T.alloc_var("float32", 0.0)
                for slot in T.unroll(width):
                    better = ranked[slot] > peak
                    expert_id = T.Select(better, thread * width + slot, expert_id)
                    payload = T.Select(better, scores[slot], payload)
                    peak = T.max(peak, ranked[slot])
                best = T.warp_reduce_max(peak)
                winner = T.__ffs(T.cast(T.ballot(peak == best), "uint32")) - 1
                chosen = T.shfl_sync(expert_id, winner)
                chosen_score = T.shfl_sync(payload, winner)
                if lane == 0:
                    shortlist_ranks[warp, item] = best
                    shortlist_scores[warp, item] = chosen_score
                    shortlist_ids[warp, item] = chosen
                for slot in T.unroll(width):
                    ranked[slot] = T.Select(
                        thread * width + slot == chosen, T.uint32(0), ranked[slot]
                    )

            T.sync_threads()
            if warp == 0:
                position = lane % (WARPS * picks)
                half = position // picks
                slot = T.Select(half == 0, position, WARPS * picks - 1 - position)
                rank = T.alloc_var("uint32", shortlist_ranks[half, slot])
                expert_id = T.alloc_var("int32", shortlist_ids[half, slot])
                score = T.alloc_var("float32", shortlist_scores[half, slot])
                for step in T.unroll(merge_steps):
                    stride = T.int32(picks) >> step
                    peer_rank = T.shfl_xor(rank, stride)
                    peer_id = T.shfl_xor(expert_id, stride)
                    peer_score = T.shfl_xor(score, stride)
                    peer_first = (peer_rank > rank) or (
                        (peer_rank == rank) and (peer_id < expert_id)
                    )
                    swap = peer_first == ((position & stride) == 0)
                    rank = T.Select(swap, peer_rank, rank)
                    expert_id = T.Select(swap, peer_id, expert_id)
                    score = T.Select(swap, peer_score, score)
                total = T.alloc_var("float32", score)
                for step in T.unroll(merge_steps - 1):
                    total += T.shfl_xor(total, T.int32(picks // 2) >> step)
                if lane < picks:
                    weights[token, lane] = score * (scale / total)
                    indices[token, lane] = expert_id

    return route
