"""DeltaNet prefill on MUSA: the in-tree chunked driver (the ungated delta rule).

DeltaNet is the delta rule with no decay, which is exactly the driver's ``gate_mode="none"``
path, so the chunk kernels the GDN prefill already runs serve it once the shared programs
stop pinning one layout per GEMM role. The scalar per-timestep kernel this replaces ran
22 ms on 2x1024 where the chunked path takes 0.63 ms.
"""

from tileops._kernels.linear_attention.deltanet.chunk_prefill import (
    DeltaNetChunkPrefillFwdKernel as _DeltaNetChunkPrefillFwdKernel,
)
from tileops.musa.kernels.linear_attention.chunk_prefill import run_chunk_prefill_musa
from tileops.musa.kernels.linear_attention.deltanet_paired_scan import (
    paired_plan,
    run_paired_scan,
)
from tileops.musa.kernels.linear_attention.deltanet_split_prefill import run


class MusaDeltaNetChunkPrefillFwdKernel(_DeltaNetChunkPrefillFwdKernel):
    devices = frozenset({"musa"})
    supported_archs = [31, 32]
    general = False
    preferred_over = frozenset({"deltanet_chunk_prefill_musa"})

    def forward(self, q, k, v, beta, initial_state=None, cu_seqlens=None, cu_seqlens_cpu=None):
        self._require_devices(q=q, k=k, v=v, beta=beta)
        if self.call.varlen:
            plan = paired_plan(self.call, initial_state, cu_seqlens)
            if plan is not None:
                return run_paired_scan(
                    self, self.call, q, k, v, beta, initial_state, cu_seqlens, plan
                )
            inputs = (q, k, v, None, beta, initial_state, cu_seqlens, None, None)
            return run_chunk_prefill_musa(self, self.call, inputs, gate_mode="none")
        if self.call.dim_k == self.call.dim_v and (
            (not self.call.varlen and self.call.dim_k == 64)
            or (self.call.dim_k == 128 and self.call.seq_len >= 128)
        ):
            return run(self, self.call, q, k, v, beta, initial_state, cu_seqlens)
        return super().forward(q, k, v, beta, initial_state, cu_seqlens, cu_seqlens_cpu)
