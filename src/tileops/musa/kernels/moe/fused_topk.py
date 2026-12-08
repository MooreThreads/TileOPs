"""MUSA sigmoid routing using contiguous expert vectors per warp lane."""

import functools

import tilelang
import tilelang.language as T
from tvm import ir, tirx

from tileops._kernels.moe import FusedTopKKernel as _FusedTopKKernel
from tileops.musa.kernels.moe.fused_topk_pair import paired_ungrouped_topk

_LOG_FLOAT32_TINY = -87.3365447505531


def _flush_sigmoid_scores(node):
    if not isinstance(node, tirx.Div) or not _is_one(node.a):
        return None
    denominator = node.b
    if not isinstance(denominator, tirx.Add) or not _is_one(denominator.a):
        return None
    exponential = denominator.b
    if not isinstance(exponential, tirx.Call) or not exponential.op.same_as(ir.Op.get("tirx.exp")):
        return None
    return tirx.Select(exponential.args[0] > -_LOG_FLOAT32_TINY, tirx.const(0, "float32"), node)


def _is_one(value):
    return isinstance(value, tirx.FloatImm) and value.value == 1.0


def _compact_ungrouped_selection(groups, dtype, top_k, width):
    return groups == 1 and dtype == "float32" and top_k * width > 64


@functools.lru_cache(maxsize=32)
def _grouped_topk(tokens, groups, kept_groups, top_k, scale, dtype):
    experts = groups * 32
    group_slots = (top_k + 1) // 2 * 2
    half_slots = group_slots // 2
    merge_lanes = groups * half_slots
    network_merge = (
        merge_lanes == 32 and group_slots == top_k and not group_slots & (group_slots - 1)
    )
    merge_levels = groups.bit_length() - 1
    sort_levels = group_slots.bit_length() - 1
    masked_score = -float("inf")

    @tilelang.jit(out_idx=[], target="musa")
    def compile_kernel():
        @T.prim_func
        def main(
            logits: T.Tensor((tokens, experts), dtype),
            bias: T.Tensor((experts,), "float32"),
            weights: T.Tensor((tokens, top_k), "float32"),
            indices: T.Tensor((tokens, top_k), "int32"),
        ):
            with T.Kernel(tokens, threads=experts) as token:
                thread = T.get_thread_binding()
                group = thread // 32
                lane = thread % 32
                group_scores = T.alloc_shared((groups,), "float32")
                picked_scores = T.alloc_shared((groups, group_slots), "float32")
                picked_ids = T.alloc_shared((groups, group_slots), "int32")
                raw_scores = T.alloc_shared((experts,), "float32")
                keep_group = T.alloc_shared((groups,), "int32")
                logit = T.cast(logits[token, thread], "float32")
                score = T.if_then_else(
                    logit < _LOG_FLOAT32_TINY,
                    0.0,
                    1.0 / (1.0 + T.exp2(logit * -1.4426950408889634)),
                )
                raw_scores[thread] = score
                ordered = T.alloc_var("float32", score + bias[thread])
                identifier = T.alloc_var("int32", lane)
                for level in T.unroll(5):
                    for step in T.unroll(level + 1):
                        stride = 1 << (level - step)
                        ascending_lane = ((lane & (2 << level)) == 0) == ((lane & stride) == 0)
                        other = T.shfl_xor(ordered, stride)
                        peer = T.shfl_xor(identifier, stride)
                        other_is_first = (other > ordered) or (
                            (other == ordered) and (peer < identifier)
                        )
                        swap = other_is_first == ascending_lane
                        ordered = T.Select(swap, other, ordered)
                        identifier = T.Select(swap, peer, identifier)
                next_score = T.shfl_xor(ordered, 1)
                if lane == 0:
                    group_scores[group] = ordered + next_score
                if lane < group_slots:
                    picked_scores[group, lane] = ordered
                    picked_ids[group, lane] = group * 32 + identifier
                T.sync_threads()
                if thread == 0:
                    for group_id in T.unroll(groups):
                        group_value = group_scores[group_id]
                        rank = T.alloc_var("int32", 0)
                        for other_group in T.unroll(groups):
                            other = group_scores[other_group]
                            better = (other > group_value) or (
                                (other == group_value) and (other_group < group_id)
                            )
                            rank = rank + T.cast(better, "int32")
                        keep_group[group_id] = T.cast(rank < kept_groups, "int32")
                T.sync_threads()
                if thread < 32:
                    if network_merge:
                        slot = lane * 2
                        pair_group = slot // group_slots
                        retained = keep_group[pair_group] != 0
                        first = T.alloc_var(
                            "float32",
                            T.Select(
                                retained,
                                picked_scores[pair_group, slot % group_slots],
                                masked_score,
                            ),
                        )
                        second = T.alloc_var(
                            "float32",
                            T.Select(
                                retained,
                                picked_scores[pair_group, slot % group_slots + 1],
                                masked_score,
                            ),
                        )
                        first_id = T.alloc_var(
                            "int32",
                            T.Select(
                                retained, picked_ids[pair_group, slot % group_slots], experts + slot
                            ),
                        )
                        second_id = T.alloc_var(
                            "int32",
                            T.Select(
                                retained,
                                picked_ids[pair_group, slot % group_slots + 1],
                                experts + slot + 1,
                            ),
                        )
                        for merge_level in T.unroll(merge_levels):
                            cross = (half_slots << merge_level) | (half_slots - 1)
                            peer_first = T.shfl_xor(second, cross)
                            peer_first_id = T.shfl_xor(second_id, cross)
                            peer_second = T.shfl_xor(first, cross)
                            peer_second_id = T.shfl_xor(first_id, cross)
                            take_first = (peer_first > first) or (
                                (peer_first == first) and (peer_first_id < first_id)
                            )
                            take_second = (peer_second > second) or (
                                (peer_second == second) and (peer_second_id < second_id)
                            )
                            first = T.Select(take_first, peer_first, first)
                            first_id = T.Select(take_first, peer_first_id, first_id)
                            second = T.Select(take_second, peer_second, second)
                            second_id = T.Select(take_second, peer_second_id, second_id)
                            for sort_level in T.unroll(sort_levels - 1):
                                distance = half_slots >> sort_level
                                peer_first = T.shfl_xor(first, distance // 2)
                                peer_first_id = T.shfl_xor(first_id, distance // 2)
                                peer_second = T.shfl_xor(second, distance // 2)
                                peer_second_id = T.shfl_xor(second_id, distance // 2)
                                high = (slot & distance) == 0
                                take_first = (
                                    (peer_first > first)
                                    or ((peer_first == first) and (peer_first_id < first_id))
                                ) == high
                                take_second = (
                                    (peer_second > second)
                                    or ((peer_second == second) and (peer_second_id < second_id))
                                ) == high
                                first = T.Select(take_first, peer_first, first)
                                first_id = T.Select(take_first, peer_first_id, first_id)
                                second = T.Select(take_second, peer_second, second)
                                second_id = T.Select(take_second, peer_second_id, second_id)
                            reverse_pair = (second > first) or (
                                (second == first) and (second_id < first_id)
                            )
                            low_score = T.Select(reverse_pair, first, second)
                            low_id = T.Select(reverse_pair, first_id, second_id)
                            first = T.Select(reverse_pair, second, first)
                            first_id = T.Select(reverse_pair, second_id, first_id)
                            second = low_score
                            second_id = low_id
                        raw_first = T.alloc_var("float32", 0.0)
                        raw_second = T.alloc_var("float32", 0.0)
                        if lane < half_slots:
                            raw_first = raw_scores[first_id]
                            raw_second = raw_scores[second_id]
                        total = T.warp_reduce_sum(raw_first + raw_second)
                        if lane < half_slots:
                            multiplier = scale / total
                            indices[token, slot] = first_id
                            indices[token, slot + 1] = second_id
                            weights[token, slot] = raw_first * multiplier
                            weights[token, slot + 1] = raw_second * multiplier
                    else:
                        slot = lane * 2
                        pair_group = slot // group_slots
                        first = T.alloc_var("float32", masked_score)
                        second = T.alloc_var("float32", masked_score)
                        first_valid = T.alloc_var("bool", False)
                        second_valid = T.alloc_var("bool", False)
                        if merge_lanes == 32 or lane < merge_lanes:
                            first_valid = keep_group[pair_group] != 0
                            second_valid = first_valid and slot % group_slots + 1 < top_k
                            if first_valid:
                                first = picked_scores[pair_group, slot % group_slots]
                            if second_valid:
                                second = picked_scores[pair_group, slot % group_slots + 1]
                        selected = T.alloc_local((top_k,), "float32")
                        total = T.alloc_var("float32", 0.0)
                        for pick in T.serial(top_k):
                            choose_first = first_valid and ((first >= second) or not second_valid)
                            own_best = T.max(first, second)
                            winning = T.warp_reduce_max(own_best)
                            winning_mask = T.cast(
                                T.ballot((first_valid or second_valid) and own_best == winning),
                                "uint32",
                            )
                            first_mask = T.cast(T.ballot(choose_first), "uint32")
                            winner = T.__ffs(winning_mask) - 1
                            if lane == winner:
                                first = T.Select(choose_first, masked_score, first)
                                second = T.Select(choose_first, second, masked_score)
                                first_valid = first_valid and not choose_first
                                second_valid = second_valid and choose_first
                            if lane == 0:
                                winner_slot = (
                                    winner * 2 + 1 - T.cast((first_mask >> winner) & 1, "int32")
                                )
                                index = picked_ids[
                                    winner_slot // group_slots, winner_slot % group_slots
                                ]
                                value = raw_scores[index]
                                total = total + value
                                selected[pick] = value
                                indices[token, pick] = index
                        if lane == 0:
                            multiplier = scale / total
                            for pick in T.unroll(top_k):
                                weights[token, pick] = selected[pick] * multiplier

        return main

    return compile_kernel()


@functools.lru_cache(maxsize=32)
def _contiguous_topk(tokens, experts, groups, kept_groups, top_k, scale, warps, dtype):
    width = experts // 32
    group_lanes = 32 // groups
    group_steps = group_lanes.bit_length() - 1
    masked_score = -3.4028234663852886e38
    compact_selection = _compact_ungrouped_selection(groups, dtype, top_k, width)
    pick_loop = T.serial if compact_selection else T.unroll
    parallel_emit = groups > 1 and warps > 1 and top_k <= 32
    warp_score_cache = parallel_emit and warps == 8 and dtype in ("bfloat16", "float16")

    levels = width.bit_length() - 1

    @tilelang.jit(
        out_idx=[],
        target="musa",
        pass_configs={
            tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
            tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: warp_score_cache,
        },
    )
    def compile_kernel():
        @T.prim_func
        def main(
            logits: T.Tensor((tokens, experts), dtype),
            bias: T.Tensor((experts,), "float32"),
            weights: T.Tensor((tokens, top_k), "float32"),
            indices: T.Tensor((tokens, top_k), "int32"),
        ):
            with T.Kernel(T.ceildiv(tokens, warps), threads=warps * 32) as block:
                thread = T.get_thread_binding()
                token = block * warps + thread // 32
                source = T.min(token, tokens - 1) if tokens % warps else token
                lane = thread % 32
                scores = T.alloc_local((width,), "float32")
                biased = T.alloc_local((width,), "float32")
                expert = T.alloc_var("int32", 0)
                winners = T.alloc_local((top_k,), "float32")
                total = T.alloc_var("float32", 0.0)
                if warp_score_cache:
                    raw_scores = T.alloc_shared((warps, width, 32), "float32")

                if groups == 1:
                    for slot in T.unroll(width):
                        scores[slot] = T.cast(logits[source, lane * width + slot], "float32")
                        biased[slot] = bias[lane * width + slot]
                else:
                    for chunk in T.unroll(width // 4):
                        for element in T.vectorized(4):
                            slot = 4 * chunk + element
                            scores[slot] = T.cast(logits[source, lane * width + slot], "float32")
                            biased[slot] = bias[lane * width + slot]
                for slot in T.unroll(width):
                    logit = scores[slot]
                    if warp_score_cache:
                        scores[slot] = T.if_then_else(
                            logit < _LOG_FLOAT32_TINY,
                            0.0,
                            1.0 / (1.0 + T.exp2(logit * -1.4426950408889634)),
                        )
                        raw_scores[thread // 32, slot, lane] = scores[slot]
                    elif compact_selection:
                        scores[slot] = T.Select(
                            logit < _LOG_FLOAT32_TINY,
                            0.0,
                            1.0 / (1.0 + T.exp2(logit * -1.4426950408889634)),
                        )
                    else:
                        scores[slot] = T.if_then_else(
                            logit < _LOG_FLOAT32_TINY, 0.0, 1.0 / (1.0 + T.exp(-logit))
                        )
                    biased[slot] = biased[slot] + scores[slot]

                if groups > 1:
                    first = T.alloc_var("float32", masked_score)
                    second = T.alloc_var("float32", masked_score)
                    for slot in T.unroll(width):
                        second = T.max(second, T.min(first, biased[slot]))
                        first = T.max(first, biased[slot])
                    for step in T.unroll(group_steps):
                        peer_first = T.shfl_xor(first, 1 << step)
                        peer_second = T.shfl_xor(second, 1 << step)
                        second = T.max(T.max(second, peer_second), T.min(first, peer_first))
                        first = T.max(first, peer_first)
                    group_score = first + second
                    group_id = lane // group_lanes
                    rank = T.alloc_var("int32", 0)
                    for group in T.unroll(groups):
                        peer_score = T.shfl_sync(group_score, group * group_lanes)
                        beats = (peer_score > group_score) or (
                            (peer_score == group_score) and (group < group_id)
                        )
                        rank = rank + T.Select(beats, 1, 0)
                    for slot in T.unroll(width):
                        biased[slot] = T.Select(rank < kept_groups, biased[slot], masked_score)

                if parallel_emit:
                    if warp_score_cache and not width & (width - 1):
                        queue_ids = T.alloc_local((width,), "int32")
                        for slot in T.unroll(width):
                            queue_ids[slot] = lane * width + slot
                        for level in T.unroll(levels):
                            for step in T.unroll(level + 1):
                                stride = T.int32(1) << (level - step)
                                for pair in T.unroll(width // 2):
                                    left = (pair // stride) * (2 * stride) + pair % stride
                                    right = left + stride
                                    left_score = T.alloc_var("float32", biased[left])
                                    right_score = T.alloc_var("float32", biased[right])
                                    left_id = T.alloc_var("int32", queue_ids[left])
                                    right_id = T.alloc_var("int32", queue_ids[right])
                                    before = (right_score > left_score) or (
                                        right_score == left_score and right_id < left_id
                                    )
                                    swap = before == ((left & (T.int32(2) << level)) == 0)
                                    biased[left] = T.Select(swap, right_score, left_score)
                                    biased[right] = T.Select(swap, left_score, right_score)
                                    queue_ids[left] = T.Select(swap, right_id, left_id)
                                    queue_ids[right] = T.Select(swap, left_id, right_id)
                        for pick in T.unroll(top_k):
                            head = biased[0]
                            warp_best = T.warp_reduce_max(head)
                            winner_mask = T.cast(T.ballot(head == warp_best), "uint32")
                            winner_lane = T.__ffs(winner_mask) - 1
                            winner = T.shfl_sync(queue_ids[0], winner_lane)
                            expert = T.Select(lane == pick, winner, expert)
                            if pick + 1 < top_k:
                                advance = lane == winner_lane
                                for slot in T.unroll(width - 1):
                                    biased[slot] = T.Select(advance, biased[slot + 1], biased[slot])
                                    queue_ids[slot] = T.Select(
                                        advance, queue_ids[slot + 1], queue_ids[slot]
                                    )
                                biased[width - 1] = T.Select(
                                    advance, masked_score, biased[width - 1]
                                )
                                queue_ids[width - 1] = T.Select(
                                    advance, experts, queue_ids[width - 1]
                                )
                    else:
                        for pick in pick_loop(top_k):
                            best = T.alloc_var("float32", masked_score)
                            index = T.alloc_var("int32", experts)
                            for slot in T.unroll(width):
                                better = biased[slot] > best
                                index = T.Select(better, lane * width + slot, index)
                                best = T.max(best, biased[slot])
                            warp_best = T.warp_reduce_max(best)
                            winner_mask = T.cast(T.ballot(best == warp_best), "uint32")
                            winner_lane = T.__ffs(winner_mask) - 1
                            winner = T.shfl_sync(index, winner_lane)
                            expert = T.Select(lane == pick, winner, expert)
                            for slot in T.unroll(width):
                                biased[slot] = T.Select(
                                    lane * width + slot == winner, masked_score, biased[slot]
                                )
                    result = T.alloc_var("float32", 0.0)
                    if warp_score_cache:
                        T.sync_warp()
                        if lane < top_k:
                            result = raw_scores[thread // 32, expert % width, expert // width]
                    else:
                        if lane < top_k:
                            logit = T.cast(logits[source, expert], "float32")
                            result = T.if_then_else(
                                logit < _LOG_FLOAT32_TINY, 0.0, 1.0 / (1.0 + T.exp(-logit))
                            )
                    total = T.warp_reduce_sum(result)
                    if lane < top_k and (tokens % warps == 0 or token < tokens):
                        indices[token, lane] = expert
                        weights[token, lane] = result * (scale / total)
                else:
                    for pick in pick_loop(top_k):
                        best = T.alloc_var("float32", masked_score)
                        index = T.alloc_var("int32", experts)
                        local_score = T.alloc_var("float32", 0.0)
                        for slot in T.unroll(width):
                            better = biased[slot] > best
                            index = T.Select(better, lane * width + slot, index)
                            local_score = T.Select(better, scores[slot], local_score)
                            best = T.max(best, biased[slot])
                        warp_best = T.warp_reduce_max(best)
                        winner_mask = T.cast(T.ballot(best == warp_best), "uint32")
                        winner_lane = T.__ffs(winner_mask) - 1
                        winner = T.shfl_sync(index, winner_lane)
                        picked = T.shfl_sync(local_score, winner_lane)
                        winners[pick] = picked
                        total = total + picked
                        if lane == 0 and (tokens % warps == 0 or token < tokens):
                            indices[token, pick] = winner
                        for slot in T.unroll(width):
                            biased[slot] = T.Select(
                                lane * width + slot == winner, masked_score, biased[slot]
                            )
                    if lane == 0 and (tokens % warps == 0 or token < tokens):
                        multiplier = scale / total
                        for pick in T.unroll(top_k):
                            weights[token, pick] = winners[pick] * multiplier

        return main

    return compile_kernel()


class FusedTopKKernel(_FusedTopKKernel):
    devices = frozenset({"musa"})
    supported_archs = [31, 32]
    general = False

    def _compile(self, cfg: dict):
        tokens, experts, groups = self.num_tokens, self.num_experts, self.num_expert_group
        width = experts // 32
        grouped = groups > 1
        if (
            self.with_correction_bias
            and self.renormalize
            and self.scoring_func == "sigmoid"
            and 1 <= self.top_k <= 8
            and self.dtype_str in ("bfloat16", "float16", "float32")
            and experts % 32 == 0
            and 1 <= width <= 16
            and 32 % groups == 0
            and (not grouped or width % 4 == 0)
            and (grouped or tokens >= self.sm_count)
        ):
            group_slots = (self.top_k + 1) // 2 * 2
            if (
                grouped
                and experts == groups * 32
                and groups * group_slots <= 64
                and tokens <= 2 * self.sm_count
            ):
                return _grouped_topk(
                    tokens,
                    groups,
                    self.topk_group,
                    self.top_k,
                    self.routed_scaling_factor,
                    self.dtype_str,
                )
            warps = 2
            if grouped:
                rows_per_sm = tokens // self.sm_count
                if self.dtype_str in ("bfloat16", "float16") and rows_per_sm >= 4 * 8:
                    warps = 8
                else:
                    warps = 4 if rows_per_sm >= 8 else 2 if rows_per_sm >= 4 else 1
            elif width % 2 == 0 and self.top_k * width > 64 and not self.top_k & (self.top_k - 1):
                return paired_ungrouped_topk.compile(
                    tokens, experts, self.top_k, self.routed_scaling_factor, self.dtype_str
                )
            elif _compact_ungrouped_selection(groups, self.dtype_str, self.top_k, width):
                warps = 1
            return _contiguous_topk(
                tokens,
                experts,
                groups,
                self.topk_group,
                self.top_k,
                self.routed_scaling_factor,
                warps,
                self.dtype_str,
            )
        if self.scoring_func == "sigmoid":
            builder = self._kernel_fn
            prim = builder.get_tir(cfg["TOKENS_PER_BLOCK"])
            body = tirx.stmt_functor.ir_transform(
                prim.body, None, _flush_sigmoid_scores, ["tirx.Div"]
            )
            return tilelang.compile(
                prim.with_body(body),
                target="musa",
                out_idx=builder.out_idx,
                pass_configs=builder.pass_configs,
            )
        return super()._compile(cfg)
