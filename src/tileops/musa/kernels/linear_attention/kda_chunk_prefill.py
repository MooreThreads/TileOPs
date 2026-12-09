import torch

from tileops._kernels.linear_attention.call_spec import KDACall
from tileops._kernels.linear_attention.kda.prefill import (
    KDAChunkPrefillFwdKernel as _KDAChunkPrefillFwdKernel,
)
from tileops.musa.kernels.linear_attention.chunk_prefill import run_chunk_prefill_musa
from tileops.musa.kernels.linear_attention.kda_prefill import read_state_pool, write_state_pool


class MusaKDAChunkPrefillFwdKernel(_KDAChunkPrefillFwdKernel):
    devices = frozenset({"musa"})
    supported_archs = [31, 32]
    general = False
    preferred_over = frozenset({"kda_prefill_musa"})

    @classmethod
    def refusal(cls, call):
        if call.dim_k < 32 or call.dim_k % 16 or call.dim_v < 32 or call.dim_v % 16:
            return "needs dimensions aligned to an MMA tile"
        return super().refusal(call)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        initial_state: torch.Tensor | None = None,
        cu_seqlens: torch.Tensor | None = None,
        cu_seqlens_cpu: torch.Tensor | None = None,
        A_log: torch.Tensor | None = None,
        dt_bias: torch.Tensor | None = None,
        state_indices: torch.Tensor | None = None,
        num_accepted_tokens: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del cu_seqlens_cpu
        self._require_devices(q=q, k=k, v=v, g=g, beta=beta)
        batch, seq_len = q.shape[:2]
        heads, dim_k = q.shape[2], q.shape[3]
        value_heads, dim_v = v.shape[2], v.shape[3]
        call = KDACall(
            batch=batch,
            seq_len=seq_len,
            sequences=batch if cu_seqlens is None else cu_seqlens.shape[0] - 1,
            has_initial_state=initial_state is not None,
            varlen=cu_seqlens is not None,
            heads=heads,
            value_heads=value_heads,
            dim_k=dim_k,
            dim_v=dim_v,
            dtype=self.dtype,
            scale=self.scale,
            l2norm=self.l2norm,
            gate_in_kernel=self.gate_in_kernel,
            has_dt_bias=self.has_dt_bias,
            lower_bound=self.lower_bound,
            state_v_first=self.state_v_first,
            device=q.device,
        )
        state = read_state_pool(initial_state, state_indices)
        inputs = (q, k, v, g, beta, state, cu_seqlens, A_log, dt_bias)
        output, final_state = run_chunk_prefill_musa(self, call, inputs, gate_mode="channel")
        return output, write_state_pool(initial_state, state_indices, final_state)
