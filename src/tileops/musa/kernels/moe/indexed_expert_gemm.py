"""MUSA-specific indexed expert GEMM factory."""

import functools

import tilelang
import tilelang.language as T
import torch
from tilelang.transform import PassConfigKey

from tileops._kernels.kernel_base import Kernel
from tileops._kernels.moe.indexed_expert_gemm import (
    IndexedExpertDownKernel as _UpstreamIndexedExpertDownKernel,
)
from tileops._kernels.moe.indexed_expert_gemm import (
    IndexedExpertGateUpKernel as _UpstreamIndexedExpertGateUpKernel,
)
from tileops._kernels.moe.indexed_expert_gemm import IndexedRouteStatsKernel
from tileops._kernels.moe.indexed_expert_gemm import (
    IndexedWeightedReduceKernel as _UpstreamIndexedWeightedReduceKernel,
)

__all__ = [
    "IndexedExpertDownKernel",
    "IndexedExpertGateUpKernel",
    "IndexedRouteStatsKernel",
    "IndexedWeightedReduceKernel",
]


def _route_metadata_size(num_experts: int, num_routes: int, num_tokens: int) -> int:
    """Per-expert route counts, per-route ranks, then up to num_tokens routes listed per expert."""
    return num_experts + num_routes + num_experts * num_tokens


@functools.lru_cache(maxsize=32)
def _indexed_expert_gemm(
    num_tokens: int,
    top_k: int,
    num_experts: int,
    n: int,
    k: int,
    dtype: str,
    activation: str,
    route_input: bool,
    dispatch_mode: str,
    disable_tma: bool,
    musa_passes: bool,
):
    num_routes = num_tokens * top_k
    gated = activation != "none"
    weight_n = 2 * n if gated else n
    a_shape = (num_tokens, top_k, k) if route_input else (num_tokens, k)
    metadata_size = (
        _route_metadata_size(num_experts, num_routes, num_tokens)
        if dispatch_mode == "grouped"
        else 1
    )
    rank_base = num_experts
    list_base = num_experts + num_routes

    @tilelang.jit(
        out_idx=[],
        compile_flags=["-O3", "-DENABLE_BF16"],
        # The A tile is rewritten inside the K loop, so producer/consumer WS would race.
        pass_configs={
            PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
            **(
                {
                    PassConfigKey.TL_ENABLE_ASYNC_COPY: False,
                    "tl.disable_vectorize_single_side": True,
                    "tl.disable_fragment_vectorize": True,
                }
                if musa_passes
                else {}
            ),
        },
    )
    def _kernel(block_n: int, block_k: int, threads: int, num_stages: int):
        block_m = 32 if musa_passes else 16

        @T.prim_func
        def main(
            a: T.Tensor(a_shape, dtype),
            weights: T.Tensor((num_experts, weight_n, k), dtype),
            expert_ids: T.Tensor((num_tokens, top_k), "int32"),
            route_metadata: T.Tensor((metadata_size,), "int32"),
            out: T.Tensor((num_tokens, top_k, n), dtype),
        ):
            n_blocks = T.ceildiv(n, block_n)
            with T.Kernel(num_routes * n_blocks, threads=threads) as pid:
                route = pid // n_blocks
                n_block = pid % n_blocks
                route_count = T.alloc_var("int32", init=1)
                is_leader = T.alloc_var("int32", init=1)
                group_start = T.alloc_var("int32", init=0)
                token = route // top_k
                slot = route % top_k
                expert = expert_ids[token, slot]
                if dispatch_mode == "grouped":
                    # The first route in each block_m-sized group computes that group.
                    # Unlisted duplicate routes are computed independently.
                    rank = route_metadata[rank_base + route]
                    if rank < num_tokens:
                        group_start = rank - rank % block_m
                        if rank != group_start:
                            is_leader = 0
                        route_count = T.min(
                            block_m, T.min(route_metadata[expert], num_tokens) - group_start
                        )

                a_shared = T.alloc_shared((block_m, block_k), dtype)
                weight_shared = T.alloc_shared((2 * block_n if gated else block_n, block_k), dtype)
                acc = T.alloc_fragment((block_m, 2 * block_n if gated else block_n), "float32")
                acc_out = T.alloc_shared((block_m, 2 * block_n if gated else block_n), "float32")

                if is_leader != 0:
                    T.clear(acc)
                    for ko in T.serial(T.ceildiv(k, block_k)):
                        if dispatch_mode == "direct" or route_count == 1:
                            for ki in T.Parallel(block_k):
                                offset = ko * block_k + ki
                                if offset < k:
                                    if route_input:
                                        a_shared[0, ki] = a[token, slot, offset]
                                    else:
                                        a_shared[0, ki] = a[token, offset]
                                else:
                                    a_shared[0, ki] = T.Cast(dtype, 0)
                        else:
                            for mi, ki in T.Parallel(block_m, block_k):
                                offset = ko * block_k + ki
                                if mi < route_count:
                                    selected_route = route_metadata[
                                        list_base + expert * num_tokens + group_start + mi
                                    ]
                                    selected_token = selected_route // top_k
                                    selected_slot = selected_route % top_k
                                    if offset < k:
                                        if route_input:
                                            a_shared[mi, ki] = a[
                                                selected_token, selected_slot, offset
                                            ]
                                        else:
                                            a_shared[mi, ki] = a[selected_token, offset]
                                    else:
                                        a_shared[mi, ki] = T.Cast(dtype, 0)
                                else:
                                    a_shared[mi, ki] = T.Cast(dtype, 0)
                        for ni, ki in T.Parallel(block_n, block_k):
                            weight_n_index = n_block * block_n + ni
                            if (weight_n_index < weight_n) & (ko * block_k + ki < k):
                                weight_shared[ni, ki] = weights[
                                    expert, weight_n_index, ko * block_k + ki
                                ]
                            else:
                                weight_shared[ni, ki] = T.Cast(dtype, 0)
                        if gated:
                            for ni, ki in T.Parallel(block_n, block_k):
                                weight_n_index = n + n_block * block_n + ni
                                if (weight_n_index < weight_n) & (ko * block_k + ki < k):
                                    weight_shared[block_n + ni, ki] = weights[
                                        expert, weight_n_index, ko * block_k + ki
                                    ]
                                else:
                                    weight_shared[block_n + ni, ki] = T.Cast(dtype, 0)
                        T.sync_threads()
                        T.gemm(a_shared, weight_shared, acc, transpose_B=True)

                    for mi, ni in T.Parallel(block_m, 2 * block_n if gated else block_n):
                        acc_out[mi, ni] = acc[mi, ni]
                    if dispatch_mode == "direct" or route_count == 1:
                        for j in T.Parallel(block_n):
                            col = n_block * block_n + j
                            if col < n:
                                if gated:
                                    gate = acc_out[0, j]
                                    value = gate * T.sigmoid(gate) * acc_out[0, block_n + j]
                                else:
                                    value = acc_out[0, j]
                                out[token, slot, col] = T.Cast(dtype, value)
                    else:
                        for mi, j in T.Parallel(block_m, block_n):
                            col = n_block * block_n + j
                            if mi < route_count and col < n:
                                selected_route = route_metadata[
                                    list_base + expert * num_tokens + group_start + mi
                                ]
                                selected_token = selected_route // top_k
                                selected_slot = selected_route % top_k
                                if gated:
                                    gate = acc_out[mi, j]
                                    value = gate * T.sigmoid(gate) * acc_out[mi, block_n + j]
                                else:
                                    value = acc_out[mi, j]
                                out[selected_token, selected_slot, col] = T.Cast(dtype, value)

        return main

    return _kernel


@functools.lru_cache(maxsize=32)
def _weighted_reduce(
    num_tokens: int,
    top_k: int,
    hidden_size: int,
    dtype: str,
    scaling: float,
):
    @tilelang.jit(out_idx=[])
    def _kernel(threads: int):
        @T.prim_func
        def main(
            expert_output: T.Tensor((num_tokens, top_k, hidden_size), dtype),
            topk_weights: T.Tensor((num_tokens, top_k), "float32"),
            output: T.Tensor((num_tokens, hidden_size), dtype),
        ):
            with T.Kernel(T.ceildiv(num_tokens * hidden_size, threads), threads=threads) as bid:
                tid = T.get_thread_binding()
                index = bid * threads + tid
                if index < num_tokens * hidden_size:
                    token = index // hidden_size
                    col = index % hidden_size
                    acc = T.alloc_local((1,), "float32")
                    acc[0] = 0
                    for slot in T.serial(top_k):
                        acc[0] += (
                            T.Cast("float32", expert_output[token, slot, col])
                            * topk_weights[token, slot]
                        )
                    output[token, col] = T.Cast(dtype, acc[0] * scaling)

        return main

    return _kernel


class _MusaIndexedExpertGEMM:
    disable_tma = True
    musa_passes = True

    def __init__(
        self,
        num_tokens: int,
        num_experts: int,
        top_k: int,
        n: int,
        k: int,
        dtype: torch.dtype,
        *,
        activation: str = "none",
        route_input: bool = False,
        dispatch_mode: str = "direct",
        config: dict | None = None,
        device_index: int | None = None,
    ) -> None:
        Kernel.__init__(self, device_index=device_index)
        if activation not in ("none", "silu_and_mul"):
            raise ValueError("activation must be 'none' or 'silu_and_mul'")
        if dispatch_mode not in ("direct", "grouped"):
            raise ValueError("dispatch_mode must be 'direct' or 'grouped'")
        self.num_tokens = num_tokens
        self.num_experts = num_experts
        self.top_k = top_k
        self.n = n
        self.k = k
        self.dtype = dtype
        self.activation = activation
        self.route_input = route_input
        self.dispatch_mode = dispatch_mode
        self.kernel = _indexed_expert_gemm(
            num_tokens,
            top_k,
            num_experts,
            n,
            k,
            self.dtype_str,
            activation,
            route_input,
            dispatch_mode,
            self.disable_tma,
            self.musa_passes,
        )
        self.init_config(config)


class IndexedExpertDownKernel(_MusaIndexedExpertGEMM, _UpstreamIndexedExpertDownKernel):
    pass


class IndexedExpertGateUpKernel(_MusaIndexedExpertGEMM, _UpstreamIndexedExpertGateUpKernel):
    pass


class IndexedWeightedReduceKernel(_UpstreamIndexedWeightedReduceKernel):
    pass
