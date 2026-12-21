import tilelang
import tilelang.language as T
import torch
import tvm.tirx as tirx

from tileops._kernels.attention.merge_states import (
    MergeAttentionStatesKernel as _MergeAttentionStatesKernel,
)
from tileops._kernels.attention.merge_states import _merge_states_kernel
from tileops._kernels.attention.mla_cache_write import (
    MLAKVCacheWriteKernel as _MLAKVCacheWriteKernel,
)
from tileops._kernels.attention.paged_cache_gather import (
    PagedKVCacheGatherKernel as _PagedKVCacheGatherKernel,
)
from tileops._kernels.attention.paged_cache_write import (
    PagedKVCacheWriteKernel as _PagedKVCacheWriteKernel,
)
from tileops.musa.kernels.attention.fp8_lightning_index_query import (
    MusaFP8LightningIndexQueryKernel,
)
from tileops.musa.kernels.attention.gated_pool_compress import MusaGatedPoolCompressKernel
from tileops.musa.kernels.attention.gqa_decode import MusaGQADecodeKernel
from tileops.musa.kernels.attention.gqa_paged import MusaGQAPagedDecodeKernel
from tileops.musa.kernels.attention.gqa_paged_multi import MusaGQAPagedMultiKernel
from tileops.musa.kernels.attention.gqa_prefill import MusaGQAPrefillKernel
from tileops.musa.kernels.attention.gqa_varlen import MusaGQAVarlenKernel
from tileops.musa.kernels.attention.index_prepare import (
    MusaBlockIndexPrepareKernel,
    MusaReLUIndexScoresKernel,
)
from tileops.musa.kernels.attention.mla_decode import MusaMLADecodeKernel
from tileops.musa.kernels.attention.mla_dense_bwd import MusaMLADenseBwdKernel
from tileops.musa.kernels.attention.mla_paged import MusaMLAPagedKernel
from tileops.musa.kernels.attention.mla_varlen import MusaMLAVarlenKernel
from tileops.musa.kernels.attention.mla_varlen_bwd import MusaMLAVarlenBwdKernel
from tileops.musa.kernels.attention.portable import (
    MusaDSAPagedKernel,
    MusaFP8LightningIndexerKernel,
    MusaGQABwdKernel,
    MusaGQABwdPreprocessKernel,
    MusaMHAPagedKernel,
)
from tileops.musa.kernels.attention.sparse import (
    MusaDSADenseKernel,
    MusaNSACompressedKernel,
    MusaNSATopKKernel,
    MusaNSAVarlenKernel,
    MusaTopKSelectKernel,
)


class MusaAttentionKernel:
    devices = frozenset({"musa"})
    supported_archs = [31, 32]
    general = False


class MergeAttentionStatesKernel(MusaAttentionKernel, _MergeAttentionStatesKernel):
    def _compile(self, cfg: dict, tail: bool, one_wave: bool):
        run = self._vector
        if one_wave:
            cfg = {"block_rows": 4 * cfg["block_rows"], "threads": 2 * cfg["threads"]}
            run *= 2
        builder = _merge_states_kernel(
            self.dim, self.dtype_str, self._cols, run, tail, self.lse_base == "2"
        )
        return tilelang.compile(
            builder.get_tir(**cfg),
            target="musa",
            out_idx=builder.out_idx,
            pass_configs=builder.pass_configs,
            compile_flags=["-O3", "-DNDEBUG", "--use_fast_math"],
        )


class MLAKVCacheWriteKernel(MusaAttentionKernel, _MLAKVCacheWriteKernel):
    def _compile(self, cfg):
        if not self.quantized:
            return super()._compile(cfg)
        prim = self.kernel.get_tir(**cfg)

        def exact_scale(expr):
            if expr.dtype == "float32":
                return T.ieee_fdiv(expr.a, expr.b)
            return expr

        body = tirx.stmt_functor.ir_transform(prim.body, None, exact_scale, ["tirx.Div"])
        return tilelang.compile(
            prim.with_body(body),
            target="musa",
            out_idx=self.kernel.out_idx,
            pass_configs=self.kernel.pass_configs,
            compile_flags=self.kernel.compile_flags,
        )

    @property
    def autotune_supply_prog(self):
        def supply(params):
            device = torch.device("musa", self.device_index)
            tokens = min(32, self.physical_tokens)
            kv_c = torch.zeros((tokens, self.latent_dim), dtype=self.dtype, device=device)
            k_pe = torch.zeros((tokens, self.rope_dim), dtype=self.dtype, device=device)
            cache = torch.zeros(
                (self.physical_tokens, self.row_width), dtype=self.cache_dtype, device=device
            )
            args = [kv_c, k_pe, cache, torch.arange(tokens, dtype=torch.int64, device=device)]
            if self.quantized:
                args.append(torch.ones(1, dtype=torch.float32, device=device))
            if self.rope_layout is not None:
                positions = torch.arange(tokens, dtype=torch.int64, device=device)
                cos_sin = torch.zeros(
                    (self.max_position, self.rope_dim), dtype=self.cos_sin_dtype, device=device
                )
                args += [positions % self.max_position, cos_sin]
            return args

        return supply


class PagedKVCacheGatherKernel(MusaAttentionKernel, _PagedKVCacheGatherKernel):
    @property
    def autotune_supply_prog(self):
        def supply(params):
            device = torch.device("musa", self.device_index)
            batch, length = 8, 16384
            table_width = (length + int(self.has_starts) + self.page_size - 1) // self.page_size
            num_pages = batch * table_width
            cache = torch.zeros(
                (num_pages * self.page_size, self.row_width), dtype=self.dtype, device=device
            )
            cu = torch.arange(batch + 1, device=device, dtype=torch.int32) * length
            table = torch.arange(num_pages, device=device, dtype=torch.int32).view(
                batch, table_width
            )
            return [
                torch.empty((batch * length, self.row_width), dtype=self.out_dtype, device=device),
                cache,
                table,
                cu,
                torch.ones(batch, dtype=torch.int32, device=device) if self.has_starts else cu,
                torch.ones(1, dtype=torch.float32, device=device)
                if self.dtype == torch.float8_e4m3fn
                else cache,
            ]

        return supply


class PagedKVCacheWriteKernel(MusaAttentionKernel, _PagedKVCacheWriteKernel):
    @property
    def autotune_supply_prog(self):
        def supply(params):
            device = torch.device("musa", self.device_index)
            tokens = min(32, self.physical_tokens)
            rows = torch.zeros((tokens, self.row_width), dtype=self.dtype, device=device)
            pages = torch.zeros(
                (self.physical_tokens, self.row_width), dtype=self.cache_dtype, device=device
            )
            slots = torch.arange(tokens, dtype=torch.int64, device=device) % self.physical_tokens
            if not self.quantized:
                return [rows, rows.clone(), pages, pages.clone(), slots]
            scale = torch.ones(1, dtype=torch.float32, device=device)
            return [rows, rows.clone(), pages, pages.clone(), slots, scale, scale.clone()]

        return supply


REGISTRY = {
    "BlockIndexPrepareFwdOp": {"prepare": MusaBlockIndexPrepareKernel},
    "ReLUIndexScoresFwdOp": {"relu_index_scores": MusaReLUIndexScoresKernel},
    "FP8LightningIndexQueryFwdOp": {"fp8_lightning_index_query": MusaFP8LightningIndexQueryKernel},
    "GatedPoolCompressFwdOp": {"gated_pool_compress": MusaGatedPoolCompressKernel},
    "DSAPagedFwdOp": {"dsa_paged_mma_kernel": MusaDSAPagedKernel},
    "FP8LightningIndexerFwdOp": {"fp8_lightning_indexer_kernel": MusaFP8LightningIndexerKernel},
    "GQADenseBwdOp": {
        "gqa_bwd_preprocess_kernel": MusaGQABwdPreprocessKernel,
        "gqa_bwd_mma_kernel": MusaGQABwdKernel,
    },
    "MHAPagedFwdOp": {"mha_decode_paged_kernel": MusaMHAPagedKernel},
    "DSADenseFwdOp": {"dsa_decode_basic_kernel": MusaDSADenseKernel},
    "NSACompressedVarlenFwdOp": {"nsa_compressed_fwd_varlen_kernel": MusaNSACompressedKernel},
    "NSAVarlenFwdOp": {"nsa_fwd_varlen_kernel": MusaNSAVarlenKernel},
    "NSATopKVarlenFwdOp": {"nsa_topk_varlen_kernel": MusaNSATopKKernel},
    "GQAVarlenFwdOp": {"gqa_varlen": MusaGQAVarlenKernel},
    "MLADenseDecodeFwdOp": {"mla_decode_kernel": MusaMLADecodeKernel},
    "MLADenseBwdOp": {"mla_dense_bwd": MusaMLADenseBwdKernel},
    "MLAPagedFwdOp": {"mla_paged": MusaMLAPagedKernel},
    "MLAVarlenFwdOp": {"mla_varlen_fwd": MusaMLAVarlenKernel},
    "MLAVarlenBwdOp": {"mla_varlen_bwd": MusaMLAVarlenBwdKernel},
    "GQADenseFwdOp": {
        "gqa_dense_decode": MusaGQADecodeKernel,
        "gqa_dense_prefill": MusaGQAPrefillKernel,
    },
    "GQADenseWithLSEFwdOp": {"gqa_dense_decode": MusaGQADecodeKernel},
    "GQAPagedFwdOp": {
        "gqa_paged_decode": MusaGQAPagedDecodeKernel,
        "gqa_paged_multi": MusaGQAPagedMultiKernel,
    },
    "MergeAttentionStatesFwdOp": {"merge_attention_states_kernel": MergeAttentionStatesKernel},
    "MLAKVCacheWriteFwdOp": {"mla_cache_write_kernel": MLAKVCacheWriteKernel},
    "PagedKVCacheGatherFwdOp": {"paged_cache_gather_kernel": PagedKVCacheGatherKernel},
    "PagedKVCacheWriteFwdOp": {"paged_cache_write_kernel": PagedKVCacheWriteKernel},
    "TopKSelectFwdOp": {"topk_select_kernel": MusaTopKSelectKernel},
}
