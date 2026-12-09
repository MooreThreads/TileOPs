from dataclasses import replace

import tilelang
import tilelang.language as T
import torch

from tileops._kernels.moe.shared_expert_mlp import (
    SharedExpertMLPKernel as _UpstreamSharedExpertMLPKernel,
)
from tileops._kernels.moe.shared_expert_mlp import _silu_mul_fused_kernel
from tileops.backend._dispatch import device_facts_of

_REGISTER_THREADS = 256
_REGISTER_WIDTH = 8


@tilelang.jit(
    target="musa",
    out_idx=[1],
    pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True},
    compile_flags=["-O3", "-DNDEBUG", "-DENABLE_BF16"],
)
def _register_silu_mul(elements_m, elements_n, dtype):
    threads, width = _REGISTER_THREADS, _REGISTER_WIDTH

    @T.prim_func
    def main(
        gate_up: T.Tensor((elements_m, elements_n * 2), dtype),
        output: T.Tensor((elements_m, elements_n), dtype),
    ):
        work = elements_m * elements_n
        block = threads * width
        with T.Kernel(T.ceildiv(work, block), threads=threads) as (bx,):
            lane = T.get_thread_binding()
            for item in T.vectorized(width):
                linear = (bx * threads + lane) * width + item
                if linear < work:
                    row = linear // elements_n
                    col = linear - row * elements_n
                    gate = T.cast(gate_up[row, col], "float32")
                    up = T.cast(gate_up[row, col + elements_n], "float32")
                    output[row, col] = T.cast(gate * T.sigmoid(gate) * up, dtype)

    return main


def _short_projection_tile(gemm, sm_count):
    """Trade output width for more CTAs on one-row tiles with a long reduction."""
    schedule = gemm._mp31_config
    if gemm.m != schedule["block_M"] or schedule["block_M"] > 32 or gemm.k % 128:
        return
    if gemm.n % 64:
        return
    wide_tile = gemm.n % 128 == 0 and 3 * (gemm.n // 128) >= 2 * sm_count
    reduction_tiles = gemm.k // 128
    stages = 4 if reduction_tiles >= 4 * 4 else 3
    schedule.update(block_N=128 if wide_tile else 64, block_K=128, num_stages=stages)


class SharedExpertMLPKernel(_UpstreamSharedExpertMLPKernel):
    devices = frozenset({"musa"})
    supported_archs = None
    supported_archs_by_device = {"musa": frozenset({31, 32})}
    general = True

    @classmethod
    def unavailable(cls, call):
        device = getattr(call, "device", None)
        if device is None or device.type != "musa":
            return f"requires a MUSA device, got {getattr(device, 'type', None)}"
        if call.arch not in cls.supported_archs_by_device["musa"]:
            return (
                f"built for architectures {sorted(cls.supported_archs_by_device['musa'])}, "
                f"device reports {call.arch}"
            )
        return None

    def _runtime_device_type(self) -> str:
        return "musa"

    def _check_arch(self) -> None:
        from tileops.backend import OpNotAvailableError

        arch = device_facts_of(torch.device("musa", self.device_index)).arch
        if arch not in self.supported_archs_by_device["musa"]:
            raise OpNotAvailableError(
                f"{type(self).__name__} is built for architectures "
                f"{sorted(self.supported_archs_by_device['musa'])}, but musa:{self.device_index} reports {arch}"
            )

    def _decompose(self, cfg: dict) -> tuple:
        from tileops.musa.kernels.gemm.dense import MusaGEMMKernel
        from tileops.musa.kernels.gemm.mp31 import Mp31GemmKernel

        pinned = dict(cfg) != self.default_config
        musa_config = dict(cfg) if pinned else None
        use_generic = pinned or (self.num_tokens == 1 and self.dtype != torch.bfloat16)
        gemm_kernel = MusaGEMMKernel if use_generic else Mp31GemmKernel
        gate_up = gemm_kernel(
            self.num_tokens,
            self.ffn_size * 2,
            self.hidden_size,
            self.dtype,
            config=musa_config,
            trans_b=True,
            device_index=self.device_index,
        )
        down = gemm_kernel(
            self.num_tokens,
            self.hidden_size,
            self.ffn_size,
            self.dtype,
            config=musa_config,
            trans_b=True,
            device_index=self.device_index,
        )
        if gemm_kernel is Mp31GemmKernel and self.dtype == torch.bfloat16:
            facts = device_facts_of(torch.device("musa", self.device_index))
            if facts.arch == 31:
                _short_projection_tile(gate_up, facts.sm_count)
                _short_projection_tile(down, facts.sm_count)
        return gate_up, down, None, False

    def _silu_mul(self, cfg: dict):
        block_m = self._DEFAULT_TILE["block_m"] if cfg["block_m"] is None else cfg["block_m"]
        block_n = self._DEFAULT_TILE["block_n"] if cfg["block_n"] is None else cfg["block_n"]
        if (
            self.dtype == torch.bfloat16
            and cfg == self.default_config
            and self.num_tokens % block_m == 0
            and self.ffn_size % block_n == 0
        ):
            facts = device_facts_of(torch.device("musa", self.device_index))
            block = _REGISTER_THREADS * _REGISTER_WIDTH
            if (
                facts.arch == 31
                and facts.sm_count > 0
                and self.num_tokens * self.ffn_size >= 4 * facts.sm_count * block
            ):
                return _register_silu_mul.compile(self.num_tokens, self.ffn_size, self.dtype_str)
        builder = _silu_mul_fused_kernel(self.num_tokens, self.ffn_size, self.dtype_str)
        return replace(
            builder, target="musa", compile_flags=["-O3", "-DNDEBUG", "-DENABLE_BF16"]
        ).compile(block_m, block_n, cfg["threads"])
