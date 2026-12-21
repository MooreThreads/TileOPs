"""MUSA schedules for the portable TileLang sparse-attention programs."""

from dataclasses import replace

import torch
from tilelang import PassConfigKey

from tileops._kernels.attention.dsa.decode import DSADecodeBasicKernel
from tileops._kernels.attention.nsa.compressed_varlen import NSACompressedFwdVarlenKernel
from tileops._kernels.attention.nsa.topk_varlen import NSATopKVarlenKernel
from tileops._kernels.attention.topk_select import TopKSelectKernel
from tileops.musa.kernels.attention.dsa_decode import _dsa_decode_basic_kernel, parallel_gather
from tileops.musa.kernels.attention.nsa_sparse import MusaNSASparseKernel
from tileops.musa.kernels.attention.topk_select import topk_select_fill


class MusaSparseKernel:
    devices = frozenset({"musa"})
    supported_archs = [31, 32]
    general = False


class MusaTopKSelectKernel(MusaSparseKernel, TopKSelectKernel):
    """Keep the bin cache and refinement state disjoint across the barrier-free handoff."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self._fill_only and not self.append_tail:
            self.kernel = topk_select_fill(
                self.batch,
                self.seq_len,
                self.seq_len_kv,
                self.kv_group,
                self.topk,
                self.fill_value,
                self.offset_tensor,
                self.dtype_str,
                self.out_dtype_str,
            )
            return
        self.kernel = replace(
            self.kernel,
            pass_configs={
                **self.kernel.pass_configs,
                PassConfigKey.TL_DISABLE_SHARED_MEMORY_REUSE: True,
            },
        )

    @property
    def _fill_only(self):
        return self.topk >= self.seq_len_kv

    @property
    def default_config(self):
        return {"BLOCK_SIZE": 128} if self._fill_only else super().default_config

    @property
    def autotune_configs(self):
        rows = self.batch * self.seq_len * self.kv_group
        if self._fill_only or (
            rows <= 4 * self.build_target.sm_count and self.default_config["BLOCK_SIZE"] == 512
        ):
            return None
        return super().autotune_configs


class MusaDSADenseKernel(MusaSparseKernel, DSADecodeBasicKernel):
    """Plain MMA sparse gathers, without CUDA warp-specialized instructions."""

    serves_attn_sink = True
    _build = None

    def __init__(self, *args, has_attn_sink=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.kernel = _dsa_decode_basic_kernel(
            self.batch,
            self.seq_len,
            self.seq_len_kv,
            self.heads,
            self.dim,
            self.tail_dim,
            self.topk,
            self.kv_stride,
            self.q_start_index_s,
            self.kv_group,
            self.sm_scale,
            self.is_causal,
            self.dtype_str,
            has_attn_sink=has_attn_sink,
            separate_value_tile=True,
        )
        self.init_config()

    @staticmethod
    def shape_refusal(dim, tail_dim, heads, kv_group, is_causal):
        return DSADecodeBasicKernel.shape_refusal(dim, tail_dim, heads, kv_group, True)

    @property
    def default_config(self):
        if self.heads // self.kv_group >= 64 and parallel_gather(
            64, self.dim, self.tail_dim, 32, 256
        ):
            return {"block_i": 32, "threads": 256, "num_stages": 1, "block_h": 64}
        return {"block_i": 32, "threads": 128, "num_stages": 1, "block_h": 16}

    @property
    def autotune_configs(self):
        return [self.default_config]

    def forward(self, q, kv, indices, attn_sink=None):
        self._require_devices(q=q, kv=kv, indices=indices, attn_sink=attn_sink)
        if attn_sink is None:
            attn_sink = self._workspace(
                "sinkless", lambda: torch.empty(self.heads, dtype=torch.float32, device=q.device)
            )
        return self.program(self._compile)(q, kv, indices, attn_sink)

    def supply_prog(self):
        device = torch.device("musa", self.device_index)
        q = torch.randn(
            (self.batch, self.seq_len, self.heads, self.dim + self.tail_dim),
            device=device,
            dtype=self.dtype,
        )
        kv = torch.randn(
            (self.batch, self.seq_len_kv, self.kv_group, self.dim + self.tail_dim),
            device=device,
            dtype=self.dtype,
        )
        positions = torch.arange(self.seq_len, device=device)
        if self.is_causal:
            lengths = ((positions + self.q_start_index_s + 1) // self.kv_stride).clamp(
                min=0, max=self.seq_len_kv
            )
        else:
            lengths = torch.full_like(positions, self.seq_len_kv)
        selected = torch.arange(self.topk, device=device)
        indices = torch.where(selected[None, :] < lengths[:, None], selected, self.seq_len_kv)
        indices = (
            indices[None, :, None, :]
            .expand(self.batch, self.seq_len, self.kv_group, self.topk)
            .to(torch.int32)
            .contiguous()
        )
        return q, kv, indices, torch.zeros(self.heads, dtype=torch.float32, device=device)


class MusaNSACompressedKernel(MusaSparseKernel, NSACompressedFwdVarlenKernel):
    @property
    def default_config(self):
        return {"threads": 128}

    @property
    def autotune_configs(self):
        return [self.default_config]

    def forward(self, q, k_cmp, v_cmp, offsets, chunk_offsets, token_indices):
        from tileops.backend._dispatch import device_facts_of
        from tileops.musa.kernels.attention.nsa_compressed import _compressed, _compressed_mma

        build = _compressed
        if device_facts_of(q.device).arch == 31 and max(self.dim_k, self.dim_v) <= 128:
            build = _compressed_mma
        kernel = build(
            self.seq_num,
            self.c_seq_len,
            self.heads,
            self.heads // self.group,
            self.dim_k,
            self.dim_v,
            self.chunk_num,
            self.bs,
            self.scale,
            self.dtype_str,
        )
        output = torch.empty(
            (self.c_seq_len, self.heads, self.dim_v), dtype=q.dtype, device=q.device
        )
        lse = torch.empty((self.heads, self.c_seq_len), dtype=torch.float32, device=q.device)
        kernel(q, k_cmp, v_cmp, offsets, chunk_offsets, token_indices, output, lse)
        return output, lse


class MusaNSAVarlenKernel(MusaSparseKernel, MusaNSASparseKernel):
    """Native MUSA attention over packed queries and their selected key blocks."""


class MusaNSATopKKernel(MusaSparseKernel, NSATopKVarlenKernel):
    """Compressed-block scoring and selection with MUSA-inferred shared layouts."""

    def _compile(self, cfg, arch):
        if not self._tiles(self.group):
            from tileops.musa.kernels.attention.nsa_topk_varlen import _compile_nsa_topk_pool

            return _compile_nsa_topk_pool(
                cfg["threads"],
                self.seq_num,
                self.c_seq_len,
                self.heads,
                self.dim,
                self.chunk_num,
                self.group,
                self.scale,
                self.selected_block_num,
                self.bs,
                self.dtype_str,
                "float32",
            )
        from tileops.musa.kernels.attention.nsa_topk_varlen import _nsa_topk_varlen_kernel

        return _nsa_topk_varlen_kernel(
            self.seq_num,
            self.c_seq_len,
            self.heads,
            self.dim,
            self.chunk_num,
            self.group,
            self.scale,
            self.selected_block_num,
            self._BLOCK_N,
            self.bs,
            self._TILE_ROWS,
            self.dtype_str,
            "float32",
            infer_shared_layout=True,
        )
