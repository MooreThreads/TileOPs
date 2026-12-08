import torch

from tileops._kernels.kernel_base import Kernel
from tileops._kernels.linear_attention.gla.call_spec import GLAFwdInterface, dense_refusal
from tileops.musa.kernels.linear_attention.gla_chunk_fwd import gla_chunk_fwd


class GLADensePrefillFwdKernel(Kernel, GLAFwdInterface):
    devices = frozenset({"musa"})
    supported_archs = [31, 32]

    @classmethod
    def refusal(cls, call):
        return dense_refusal(call) or ("serves prefill only" if call.seq_len <= 1 else None)

    @classmethod
    def entry_for(cls, call):
        return call, lambda: cls(call)

    def __init__(self, call):
        super().__init__(device_index=call.device.index)
        self.call = call
        self.init_config()

    @property
    def default_config(self):
        return {}

    def forward(self, q, k, v, g, initial_state=None, cu_seqlens=None, cu_seqlens_cpu=None):
        call = self.call
        if initial_state is None:
            initial_state = torch.empty(
                (call.batch, call.heads, call.dim_k, call.dim_v),
                dtype=torch.float32,
                device=q.device,
            )
        program = gla_chunk_fwd(
            call.batch,
            call.seq_len,
            call.heads,
            call.dim_k,
            call.dim_v,
            call.seq_len,
            call.scale,
            str(call.dtype).removeprefix("torch."),
            call.has_initial_state,
        )
        output, final_state, _history = program(q, k, v, g, initial_state)
        return output, final_state
