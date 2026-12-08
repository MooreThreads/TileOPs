import torch

from tileops._kernels.autotune import TUNING_FATAL
from tileops._kernels.constants import VECTOR_ACCESS_BYTES
from tileops._kernels.kernel_base import Kernel
from tileops._kernels.linear_attention import DeltaNetDecodeFP32Kernel as _DeltaNetDecodeFP32Kernel
from tileops._kernels.linear_attention import DeltaNetDecodeKernel as _DeltaNetDecodeKernel
from tileops._kernels.linear_attention import GLADecodeKernel as _GLADecodeKernel
from tileops._kernels.linear_attention.chunk_prefill import chunk_refusal
from tileops._kernels.linear_attention.deltanet.dense_decode import (
    DeltaNetDenseDecodeFwdKernel as _DeltaNetDenseDecodeFwdKernel,
)
from tileops._kernels.linear_attention.gdn.chunk_prefill import (
    GDNChunkPrefillFwdKernel as _GDNChunkPrefillFwdKernel,
)
from tileops._kernels.linear_attention.gdn.decode import (
    GDNDenseDecodeFwdKernel as _GDNDenseDecodeFwdKernel,
)
from tileops._kernels.linear_attention.gdn.prefill import (
    GDNDensePrefillFwdKernel as _GDNDensePrefillFwdKernel,
)
from tileops._kernels.linear_attention.gla.dense_decode import (
    GLADenseDecodeFwdKernel as _GLADenseDecodeFwdKernel,
)
from tileops.musa.kernels.linear_attention.chunk_prefill import run_chunk_prefill_musa
from tileops.musa.kernels.linear_attention.delta_decode import (
    decode_launch_musa,
    delta_decode,
    delta_decode_vector_warp,
    delta_decode_warp,
)
from tileops.musa.kernels.linear_attention.deltanet_chunk_bwd import DeltaNetChunkBwdKernel
from tileops.musa.kernels.linear_attention.deltanet_chunk_fwd import DeltaNetChunkFwdKernel
from tileops.musa.kernels.linear_attention.deltanet_chunk_prefill import (
    MusaDeltaNetChunkPrefillFwdKernel,
)
from tileops.musa.kernels.linear_attention.deltanet_decode import coalesced_decode, vector_decode
from tileops.musa.kernels.linear_attention.deltanet_prefill import DeltaNetChunkPrefillFwdKernel
from tileops.musa.kernels.linear_attention.gdn.decode import gdn_decode_program, gdn_decode_vector
from tileops.musa.kernels.linear_attention.gdn.prefill import MusaGDNDensePrefillMixin
from tileops.musa.kernels.linear_attention.gla_chunk_bwd import GLAChunkBwdKernel
from tileops.musa.kernels.linear_attention.gla_chunk_fwd import GLAChunkFwdKernel
from tileops.musa.kernels.linear_attention.gla_chunk_fwd_intree import MusaGLAChunkFwdKernel
from tileops.musa.kernels.linear_attention.gla_decode import gla_decode, gla_dense_decode
from tileops.musa.kernels.linear_attention.gla_dense_prefill import GLADensePrefillFwdKernel
from tileops.musa.kernels.linear_attention.gla_prefill_chunked import MusaGLAPrefillFwdKernel
from tileops.musa.kernels.linear_attention.gla_varlen_prefill import GLAVarlenPrefillFwdKernel
from tileops.musa.kernels.linear_attention.kda.decode import (
    KDAWideDecodeFwdKernel,
    MusaKDARecurrentDecodeFwdKernel,
)
from tileops.musa.kernels.linear_attention.kda.rollback import MusaKDARollbackFwdKernel
from tileops.musa.kernels.linear_attention.kda_chunk_prefill import MusaKDAChunkPrefillFwdKernel
from tileops.musa.kernels.linear_attention.kda_prefill import (
    KDAPrefillFwdKernel,
    read_state_pool,
    write_state_pool,
)


class DeltaNetDenseDecodeFwdKernel(_DeltaNetDenseDecodeFwdKernel):
    devices = frozenset({"musa"})
    supported_archs = [31, 32]
    general = False

    def __init__(
        self, batch, heads, dim, scale, dtype, l2norm, has_initial_state, *, device_index=None
    ):
        Kernel.__init__(self, device_index=device_index)
        self.batch = batch
        self.heads = heads
        self.dim = dim
        self.scale = scale
        self.dtype = dtype
        self.l2norm = l2norm
        self.has_initial_state = has_initial_state
        self.init_config()
        self.program(self._compile)
        device = torch.device("musa", device_index)
        self._unread_gate = torch.empty(1, dtype=dtype, device=device)
        self._unread = torch.empty(1, dtype=torch.float32, device=device)

    def _compile(self, cfg):
        if not 0 < self.dim <= 128 or self.dim % 32:
            return super()._compile(cfg)
        warps, value_lanes, width = 2, 4, 4
        cta_columns = warps * value_lanes * width
        ctas = self.batch * self.heads * (self.dim // cta_columns)
        if self.has_initial_state and ctas >= 3 * self.build_target.sm_count:
            compiled = vector_decode.compile(
                self.batch,
                self.heads,
                self.dim,
                self.scale,
                self.dtype_str,
                warps,
                value_lanes,
                width,
                self.l2norm,
            )

            def run(query, key, value, gate, beta, decay, bias, state):
                if state.data_ptr() % VECTOR_ACCESS_BYTES == 0:
                    return compiled(query, key, value, beta, state)
                return self._coalesced_decode()(query, key, value, gate, beta, decay, bias, state)

            return run
        return self._coalesced_decode()

    def _coalesced_decode(self):
        return coalesced_decode(
            self.batch,
            self.heads,
            self.dim,
            self.scale,
            self.dtype_str,
            self.l2norm,
            self.has_initial_state,
        )()


class GDNDenseDecodeFwdKernel(_GDNDenseDecodeFwdKernel):
    devices = frozenset({"musa"})
    supported_archs = [31, 32]
    general = False

    def _compile(self, cfg):
        vector_warp_columns = 16
        available_warps = self.batch * self.value_heads * (self.dim // vector_warp_columns)
        if (
            self.has_initial_state
            and not self.pooled
            and not (self.state_v_first or self.l2norm or self.gate_in_kernel or self.beta_sigmoid)
            and available_warps >= 6 * self.build_target.sm_count
        ):
            compiled = gdn_decode_vector.compile(
                self.batch, self.heads, self.value_heads, self.dim, self.scale, self.dtype_str
            )
            return lambda q_in, k_in, v_in, gate, beta, _log, _bias, state: compiled(
                q_in, k_in, v_in, gate, beta, state
            )
        return gdn_decode_program(self, cfg)


class GDNDensePrefillFwdKernel(MusaGDNDensePrefillMixin, _GDNDensePrefillFwdKernel):
    devices = frozenset({"musa"})
    supported_archs = [31, 32]
    general = False


class GDNChunkPrefillFwdKernel(_GDNChunkPrefillFwdKernel):
    devices = frozenset({"musa"})
    supported_archs = [31, 32]
    general = False

    @classmethod
    def refusal(cls, call):
        return GDNDensePrefillFwdKernel.refusal(call) or chunk_refusal(call, call.num_sequences)

    def forward(
        self,
        q,
        k,
        v,
        g,
        beta,
        initial_state=None,
        cu_seqlens=None,
        cu_seqlens_cpu=None,
        A_log=None,
        dt_bias=None,
        state_indices=None,
        num_accepted_tokens=None,
    ):
        del cu_seqlens_cpu, num_accepted_tokens
        self._require_devices(q=q, k=k, v=v, g=g, beta=beta)
        q, k, v, g, beta = (tensor.contiguous() for tensor in (q, k, v, g, beta))
        state = read_state_pool(initial_state, state_indices)
        inputs = (q, k, v, g, beta, state, cu_seqlens, A_log, dt_bias)
        output, final_state = run_chunk_prefill_musa(self, self.call, inputs, gate_mode="head")
        return output, write_state_pool(initial_state, state_indices, final_state)

    preferred_over = frozenset({"gdn_dense_prefill_musa"})


class GLADenseDecodeFwdKernel(_GLADenseDecodeFwdKernel):
    devices = frozenset({"musa"})
    supported_archs = [31, 32]
    general = False

    def __init__(
        self, batch, heads, dim_k, dim_v, scale, dtype, has_initial_state=False, device_index=None
    ):
        Kernel.__init__(self, device_index=device_index)
        if dim_k not in (64, 128) or dim_v not in (64, 128):
            raise ValueError("GLA dense decode requires K and V dimensions of 64 or 128")
        if dtype not in (torch.float16, torch.bfloat16):
            raise ValueError("GLA dense decode requires float16 or bfloat16 activations")
        self.batch = batch
        self.heads = heads
        self.dim_k = dim_k
        self.dim_v = dim_v
        self.scale = scale
        self.dtype = dtype
        self.has_initial_state = has_initial_state
        self.init_config()
        self.program(self._compile)
        device = torch.device("musa", device_index)
        self._unread_gate = torch.empty(1, dtype=dtype, device=device)
        self._unread_state = torch.empty(1, dtype=torch.float32, device=device)

    def _compile(self, cfg):
        return gla_dense_decode(
            self.batch,
            self.heads,
            self.dim_k,
            self.dim_v,
            self.dtype_to_str(self.dtype),
            self.scale,
            self.has_initial_state,
            cfg["lane_group"],
        )


class MusaDeltaDecode:
    devices = frozenset({"musa"})
    supported_archs = [31, 32]
    general = False

    @property
    def default_config(self):
        call = self.call
        return decode_launch_musa(
            call.batch,
            call.heads,
            call.dim_k,
            False,
            self.device_index,
        ) | {"block_v": 128}

    def _compile(self, cfg):
        call = self.call
        warp_tile_v = 16
        if (
            self.dtype_str == "bfloat16"
            and call.dim_k <= 128
            and call.dim_k % 8 == call.dim_v % warp_tile_v == 0
            and call.batch * call.heads * (call.dim_v // warp_tile_v)
            >= 6 * self.build_target.sm_count
        ):
            return delta_decode_vector_warp.compile(call.batch, call.heads, call.dim_k, call.dim_v)
        if (
            call.batch * call.heads <= 32
            and call.dim_k == 128
            and call.dim_v == 128
            and self.dtype_str == "bfloat16"
        ):
            return delta_decode_warp(call.batch, call.heads, call.dim_k, call.dim_v, self.dtype_str)
        return delta_decode(
            call.batch,
            call.heads,
            call.dim_k,
            call.dim_v,
            self.dtype_str,
            cfg["block_v"],
            cfg["threads"],
        )

    def autotune(self, warmup=10, rep=20):
        from tilelang.profiler import do_bench

        call = self.call
        rows = (call.batch, call.heads)
        options = {"device": self._build_device, "dtype": call.dtype}
        query = torch.randn(*rows, call.dim_k, **options)
        key = torch.randn_like(query)
        value = torch.randn(*rows, call.dim_v, **options)
        beta = torch.rand(*rows, **options)
        state = torch.randn(*rows, call.dim_k, call.dim_v, **options)
        best_time = float("inf")
        best_config = None
        for config in self.tuning_candidates(
            [{"block_v": block_v, "threads": 128} for block_v in (32, 64, 128)]
        ):
            try:
                program = self._compile(config)
                elapsed = do_bench(
                    lambda compiled=program: compiled(query, key, value, beta, state),
                    warmup=warmup,
                    rep=rep,
                )
                if elapsed < best_time:
                    best_time = elapsed
                    best_config = config
            except TUNING_FATAL:
                raise
            except Exception:
                continue
        if best_config is None:
            raise RuntimeError("No valid MUSA DeltaNet decode autotune configuration")
        self._publish(best_config, self._compile)


class DeltaNetDecodeKernel(MusaDeltaDecode, _DeltaNetDecodeKernel):
    pass


class DeltaNetDecodeFP32Kernel(MusaDeltaDecode, _DeltaNetDecodeFP32Kernel):
    preferred_over = frozenset({"deltanet_decode_musa"})


class GLADecodeKernel(_GLADecodeKernel):
    devices = frozenset({"musa"})
    supported_archs = [31, 32]
    general = False
    # Threads one block may hold; a value slice times its key groups fills the block.
    _MAX_THREADS = 1024
    # Partial sums one output element reduces over: more groups shorten the serial key run
    # but lengthen the reduction.
    _MAX_KEY_SPLITS = 8

    def _compile(self, cfg):
        call = self.call
        return gla_decode(
            call.batch,
            call.heads,
            call.dim_k,
            call.dim_v,
            self.dtype_str,
            call.scale,
            min(call.dim_k, 64),
            cfg["block_v"],
            cfg["threads"],
            cfg.get("key_splits", 1),
        )

    @property
    def default_config(self):
        """As many key groups as the value slice leaves threads for, capped at the key count."""
        config = super().default_config
        block_v = config["block_v"]
        headroom = max(1, self._MAX_THREADS // block_v)
        config["key_splits"] = max(1, min(headroom, self._MAX_KEY_SPLITS, self.call.dim_k))
        config["threads"] = min(self._MAX_THREADS, block_v * config["key_splits"])
        return config

    def autotune(self, warmup=10, rep=20):
        from tilelang.profiler import do_bench

        call = self.call
        rows = (call.batch, call.heads)
        options = {"device": self._build_device, "dtype": call.dtype}
        q = torch.randn(*rows, call.dim_k, **options)
        k = torch.randn_like(q)
        v = torch.randn(*rows, call.dim_v, **options)
        gate = -torch.rand_like(q)
        state = torch.randn(*rows, call.dim_k, call.dim_v, **options)
        candidates = self.tuning_candidates(
            [
                {
                    "block_v": block_v,
                    "key_splits": key_splits,
                    "threads": min(self._MAX_THREADS, block_v * key_splits),
                }
                for block_v in self._block_v_options()
                for key_splits in (1, 2, 4, 8)
                if block_v * key_splits <= self._MAX_THREADS
            ]
        )
        best_time = float("inf")
        best_config = None
        for config in candidates:
            try:
                program = self._compile(config)
                elapsed = do_bench(
                    lambda compiled=program: compiled(q, k, v, gate, state), warmup=warmup, rep=rep
                )
                if elapsed < best_time:
                    best_time = elapsed
                    best_config = config
            except TUNING_FATAL:
                raise
            except Exception:
                continue
        if best_config is None:
            raise RuntimeError("No valid MUSA GLA decode autotune configuration")
        self._publish(best_config, self._compile)


REGISTRY = {
    "DeltaNetFwdOp": {
        "deltanet_dense_decode": DeltaNetDenseDecodeFwdKernel,
        "deltanet_chunk_prefill": DeltaNetChunkPrefillFwdKernel,
        "deltanet_chunk_prefill_chunked": MusaDeltaNetChunkPrefillFwdKernel,
    },
    "DeltaNetChunkFwdOp": {"deltanet_chunk_fwd": DeltaNetChunkFwdKernel},
    "DeltaNetChunkBwdOp": {"deltanet_chunk_bwd": DeltaNetChunkBwdKernel},
    "KDAFwdOp": {
        "kda_recurrent_decode": MusaKDARecurrentDecodeFwdKernel,
        "kda_chunk_prefill": MusaKDAChunkPrefillFwdKernel,
        "kda_prefill": KDAPrefillFwdKernel,
        "kda_wide_decode": KDAWideDecodeFwdKernel,
        "kda_rollback": MusaKDARollbackFwdKernel,
    },
    "GLAChunkBwdOp": {"gla_chunk_bwd": GLAChunkBwdKernel},
    "GLAChunkFwdOp": {
        "gla_chunk_fwd": GLAChunkFwdKernel,
        "gla_chunk_fwd_chunked": MusaGLAChunkFwdKernel,
    },
    "GDNFwdOp": {
        "gdn_dense_decode": GDNDenseDecodeFwdKernel,
        "gdn_dense_prefill": GDNDensePrefillFwdKernel,
        "gdn_chunk_prefill": GDNChunkPrefillFwdKernel,
    },
    "GLAFwdOp": {
        "gla_dense_decode": GLADenseDecodeFwdKernel,
        "gla_dense_prefill": GLADensePrefillFwdKernel,
        "gla_prefill_chunked": MusaGLAPrefillFwdKernel,
        "gla_varlen_prefill": GLAVarlenPrefillFwdKernel,
    },
    "DeltaNetRecurrentFwdOp": {
        "deltanet_decode": DeltaNetDecodeKernel,
        "deltanet_decode_fp32": DeltaNetDecodeFP32Kernel,
    },
    "GLARecurrentFwdOp": {
        "gla_decode": GLADecodeKernel,
    },
}
