"""MP31 batched FP8 GEMM without materializing a contiguous KN operand as NK."""

from abc import abstractmethod

import tilelang
import tilelang.language as T
import torch

from tileops._kernels.gemm import BMMFP8Call
from tileops._kernels.kernel_base import Kernel, KernelInterface

_KN_CONFIGS = ((256, 256, 128, 2, 512, 64), (64, 64, 128, 4, 128, 64))


def _kn_config(call: BMMFP8Call) -> tuple[int, int, int, int, int, int] | None:
    for config in _KN_CONFIGS:
        block_m, block_n, block_k, stages, _, store_rows = config
        if call.m % block_m or call.n % block_n or call.k % block_k:
            continue
        smem_bytes = stages * (block_m + block_n) * block_k + store_rows * block_n * 2
        tiles = call.batch * (call.m // block_m) * (call.n // block_n)
        if smem_bytes <= call.smem_budget and tiles >= call.sm_count and call.k >= stages * block_k:
            return config
    return None


@tilelang.jit(
    out_idx=-1,
    target="musa",
    pass_configs={
        "tl.disable_warp_specialized": True,
        "tl.disable_shared_memory_reuse": True,
        "tl.disable_thread_storage_sync": True,
        "tl.enable_fast_math": True,
    },
)
def _bmm_fp8_kn(batch, m, n, k, block_m, block_n, block_k, stages, consumers, store_rows):
    groups = tuple(range(1, consumers // 128 + 1))
    dtype = "float8_e4m3fn"

    @T.prim_func
    def gemm(
        a: T.Tensor((batch, m, k), dtype),
        b: T.Tensor((batch, k, n), dtype),
        scale_a: T.Tensor((1,), "float32"),
        scale_b: T.Tensor((1,), "float32"),
        out: T.Tensor((batch, m, n), "bfloat16"),
    ):
        with T.Kernel(n // block_n, m // block_m, batch, threads=128 + consumers) as (bx, by, bz):
            left = T.alloc_shared((stages, block_m, block_k), dtype)
            right = T.alloc_shared((stages, block_k, block_n), dtype)
            result = T.alloc_fragment((block_m, block_n), "float32")
            ready = T.alloc_barrier([1] * stages)
            released = T.alloc_barrier([consumers] * stages)
            row, col = by * block_m, bx * block_n

            with T.ws(0):
                if T.get_thread_binding() == 0:
                    for step in T.serial(k // block_k):
                        slot, phase = step % stages, step // stages % 2
                        depth = step * block_k
                        if step >= stages:
                            T.barrier_wait(released[slot], phase ^ 1)
                        T.tma_copy(
                            a[bz, row : row + block_m, depth : depth + block_k],
                            left[slot, :, :],
                            barrier=ready[slot],
                        )
                        T.tma_copy(
                            b[bz, depth : depth + block_k, col : col + block_n],
                            right[slot, :, :],
                            barrier=ready[slot],
                        )
                        T.barrier_arrive(ready[slot])
            with T.ws(*groups):
                T.clear(result)
                for step in T.serial(k // block_k):
                    slot, phase = step % stages, step // stages % 2
                    T.barrier_wait(ready[slot], phase)
                    T.gemm(
                        left[slot, :, :],
                        right[slot, :, :],
                        result,
                        transpose_B=False,
                        policy=T.GemmWarpPolicy.Square,
                        wg_wait=-1,
                    )
                    T.wait_sqmma()
                    T.barrier_arrive(released[slot])
                alpha = scale_a[0] * scale_b[0]
                output_tile = T.alloc_shared((store_rows, block_n), "bfloat16")
                for stripe in T.serial(block_m // store_rows):
                    for local_row, local_col in T.Parallel(block_m, block_n):
                        if local_row // store_rows == stripe:
                            output_tile[local_row % store_rows, local_col] = (
                                result[local_row, local_col] * alpha
                            )
                    T.sync_threads(8, consumers)
                    start = row + stripe * store_rows
                    T.tma_copy(
                        output_tile, out[bz, start : start + store_rows, col : col + block_n]
                    )
                    if T.get_thread_binding() == 128:
                        T.tma_store_wait()
                    T.sync_threads(8, consumers)

    return gemm


class BMMFP8KNFwdInterface(KernelInterface):
    """Batched FP8 matmul reading a contiguous right operand in KN layout."""

    request = BMMFP8Call

    @abstractmethod
    def forward(
        self, a: torch.Tensor, b: torch.Tensor, scale_a: torch.Tensor, scale_b: torch.Tensor
    ) -> torch.Tensor:
        """Multiply the two batches and apply their per-tensor scales."""


class MusaBMMFP8KNKernel(Kernel, BMMFP8KNFwdInterface):
    devices = frozenset({"musa"})
    supported_archs = [31]

    @classmethod
    def refusal(cls, call: BMMFP8Call) -> str | None:
        if call.dtype != torch.float8_e4m3fn or call.out_dtype != torch.bfloat16:
            return "requires FP8 E4M3FN input and BF16 output"
        if _kn_config(call) is None:
            return "no whole KN tile with enough pipeline depth, shared memory and CTA coverage"
        return super().refusal(call)

    def __init__(self, call: BMMFP8Call) -> None:
        super().__init__(device_index=call.device.index)
        config = _kn_config(call)
        assert config is not None
        self.kernel = _bmm_fp8_kn(call.batch, call.m, call.n, call.k, *config)

    def forward(
        self, a: torch.Tensor, b: torch.Tensor, scale_a: torch.Tensor, scale_b: torch.Tensor
    ) -> torch.Tensor:
        return self.kernel(a, b, scale_a, scale_b)
