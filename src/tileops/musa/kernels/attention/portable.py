"""MUSA implementations of the remaining portable attention contracts."""

import tilelang
import torch

from tileops._kernels.attention.dsa.paged import DSAPagedKernelBase
from tileops._kernels.attention.fp8_lightning_indexer import (
    FP8LightningIndexerKernel,
    _clean_logits_,
)
from tileops._kernels.attention.gqa.bwd import (
    GQABwdPreprocessKernel,
)
from tileops._kernels.attention.mha.decode_paged import MHADecodePagedKernel
from tileops._kernels.kernel_base import CompiledProgram, Kernel
from tileops.musa.kernels.attention.dsa_paged_mma import _dsa_paged_mma, _dsa_paged_musa_combine
from tileops.musa.kernels.attention.fp8_lightning_indexer import _fp8_lightning_indexer_kernel
from tileops.musa.kernels.attention.gqa_bwd import NativeGQABwdKernel
from tileops.musa.kernels.attention.sparse import MusaSparseKernel


class MusaGQABwdPreprocessKernel(MusaSparseKernel, GQABwdPreprocessKernel):
    """Native row reductions and zeroing for the MMA backward."""


class MusaGQABwdKernel(MusaSparseKernel, NativeGQABwdKernel):
    """MUSA GEMM backward and float32 KV-group reduction."""


class MusaDSAPagedKernel(MusaSparseKernel, DSAPagedKernelBase):
    """FP8 or BF16 cache decode with separate QK and PV shared layouts."""

    cluster = 1

    def __init__(self, call, split):
        Kernel.__init__(self, device_index=call.device_index)
        self.call = call
        self.split = split
        self._sinkless = None
        self.program(self._compile)

    @classmethod
    def _split_for(cls, call):
        """Split only when the saved key-tile waves outweigh the merge."""
        ctas = call.batch * call.seq_len * (call.heads // 64)
        key_tiles = tilelang.cdiv(call.topk, 64)
        split = 1
        cta_waves = tilelang.cdiv(ctas, call.sm_count)
        work = cta_waves * key_tiles
        merge_launch_cost = 4
        for candidate in (2, 4):
            if key_tiles % candidate == 0:
                waves = tilelang.cdiv(candidate * ctas, call.sm_count)
                candidate_work = waves * (key_tiles // candidate)
                merge_cost = (candidate - 2) * cta_waves
                if work - candidate_work >= merge_launch_cost + merge_cost:
                    split, work = candidate, candidate_work
        return split

    @classmethod
    def entry_for(cls, call):
        split = cls._split_for(call)
        return (call, split), lambda: cls(call, split)

    def _compile(self, cfg):
        from tileops.musa.kernels.attention.dsa_paged_request_packed import (
            request_packed,
            request_packed_workers,
        )

        call = self.call
        fp8 = call.cache_dtype == torch.uint8
        workers = (
            request_packed_workers(
                call.batch, call.seq_len, call.heads, call.topk, self.split, call.sm_count
            )
            if fp8
            else 0
        )
        partials = 2 if workers else self.split
        kernel_args = dict(
            batch=call.batch,
            seq_len=call.seq_len,
            heads=call.heads,
            topk=call.topk,
            page_size=call.page_size,
            sm_scale=call.sm_scale,
            split=partials,
        )
        if workers:
            self.kernel = request_packed(workers=workers, **kernel_args)
        else:
            self.kernel = _dsa_paged_mma(
                fp8=fp8, rope=call.dim_tail, sink=call.has_attn_sink, **kernel_args
            )
        combine = (
            CompiledProgram(
                _dsa_paged_musa_combine(
                    call.batch, call.seq_len, call.heads, partials, call.has_attn_sink
                )
            )
            if self.split > 1
            else None
        )
        return CompiledProgram(self.kernel), combine, bool(workers)

    def forward(self, q, kv_cache, block_table, cache_seqlens, indices, attn_sink=None):
        self._require_devices(
            q=q,
            kv_cache=kv_cache,
            block_table=block_table,
            cache_seqlens=cache_seqlens,
            indices=indices,
            attn_sink=attn_sink,
        )
        if kv_cache.nbytes >= 2**32:
            raise ValueError("kv_cache must contain fewer than 2^32 bytes")
        call = self.call
        tokens = call.batch * call.seq_len
        main, combine, packed = self.program(self._compile)
        sink = self._sink(attn_sink, call.heads, q.device)
        out, lse = main(
            q.view(tokens, call.heads, -1),
            kv_cache.view(-1, kv_cache.shape[-1]),
            block_table,
            cache_seqlens,
            indices.view(tokens, call.topk),
            *(() if packed else (sink,)),
        )
        if combine is not None:
            output = torch.empty((tokens, call.heads, call.dim), dtype=q.dtype, device=q.device)
            final = torch.empty(
                (call.batch, call.heads, call.seq_len), dtype=torch.float32, device=q.device
            )
            combine(out, lse, sink, output, final)
            out, lse = output, final
        else:
            lse = lse[0]
        return out.view(call.batch, call.seq_len, call.heads, call.dim), lse


class MusaMHAPagedKernel(MusaSparseKernel, MHADecodePagedKernel):
    """Paged MMA decode with tuning metadata allocated on MUSA."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        from tileops.musa.kernels.attention.gqa_paged_decode import _gqa_decode_split_paged_kernel
        from tileops.musa.kernels.attention.mha_paged import CHANNEL_LANES, KEY_TILE, THREADS

        self.sm_scale, self.softcap = self.dim**-0.5, 0.0
        self.kernel = _gqa_decode_split_paged_kernel(*self._builder_args, shared_probabilities=True)
        head_ctas = self.batch * self.heads
        mp_count = self.build_target.sm_count
        self._simt_tile = next(
            tile
            for tile in (KEY_TILE, 32, 16, 8)
            if self.page_size % tile == 0 and tile * self.dim <= 64 * THREADS
        )
        splits = tilelang.cdiv(self.max_pages_per_req * self.page_size, self._simt_tile)
        sqmma_columns = 256 // self.dtype.itemsize
        requires_simt = self.dim % sqmma_columns != 0 or self.config["threads"] > THREADS
        self._simt_splits = (
            splits
            if requires_simt
            or (
                self.rows == 1
                and self._simt_tile == KEY_TILE
                and self.dim % CHANNEL_LANES == 0
                and head_ctas < mp_count
                and splits > 1
                and head_ctas * splits <= 4 * mp_count
            )
            else 0
        )

    def _compile_simt(self, cfg):
        from tileops.musa.kernels.attention.mha_paged import mha_paged_simt

        return mha_paged_simt(
            self.batch,
            self.heads,
            self.seqlen_q,
            self.dim,
            self.seqlen_kv,
            self.page_size,
            self.max_pages_per_req,
            self._simt_tile,
            self._simt_splits,
            self.dtype_str,
            self.sm_scale,
            self.is_causal,
        )

    def _compact_eligible(self, query, keys, values, lengths, table):
        itemsize = query.element_size()
        native = 64 <= self.dim <= 256 and self.dim & (self.dim - 1) == 0
        oob = 64 < self.dim < 128 and self.dim * itemsize % 16 == 0
        width = 128 if oob else self.dim
        shared = ((16 + 2 * 64) * width + 16 * 64) * itemsize
        return (
            self.build_target.arch == 31
            and 0 < self.rows <= 16
            and (native or oob)
            and self.page_size % 64 == 0
            and self.batch * self.heads >= 2 * self.build_target.sm_count
            and shared + 4096 <= self.build_target.smem_budget
            and self.softcap == 0.0
            and self.sm_scale == self.dim**-0.5
            and query.dtype == keys.dtype == values.dtype == torch.float16
            and lengths.dtype == table.dtype == torch.int32
            and all(
                tensor.is_contiguous() and tensor.numel() < 2**31
                for tensor in (query, keys, values, lengths, table)
            )
            and keys.data_ptr() % 256 == values.data_ptr() % 256 == 0
        )

    def _compile_compact(self, cfg):
        options = {}
        if self.dim & (self.dim - 1):
            from tileops.musa.kernels.attention.mha_paged_compact_oob import (
                compact_channel_oob as build,
            )
        else:
            from tileops.musa.kernels.attention.mha_paged_compact import compact_direct as build

            if self.dim * self.dtype.itemsize > 256:
                if self.is_causal and self.rows > 1:
                    from tileops.musa.kernels.attention.mha_paged_wide_producer import build
                else:
                    options["split_kv_ready"] = True

        return build(
            self.batch,
            self.heads,
            self.rows,
            self.seqlen_kv,
            self.dim,
            self.page_size,
            self.max_pages_per_req,
            self.is_causal,
            self.sm_scale,
            self.dtype_str,
            **options,
        )

    def _producer_eligible(self, query, keys, values, lengths, table):
        block_m, block_n, stages = 16, 64, 2
        if not (
            self._simt_splits
            and self.build_target.arch == 31
            and self.is_causal
            and 1 < self.rows <= block_m
            and self.batch * self.heads < self.build_target.sm_count
            and self.page_size % block_n == 0
            and self.max_pages_per_req * self.page_size >= stages * block_n
            and self.softcap == 0.0
            and self.sm_scale == self.dim**-0.5
            and query.dtype == keys.dtype == values.dtype == torch.float16
        ):
            return False
        itemsize = query.element_size()
        channel_bytes = self.dim * itemsize
        shared = ((block_m + 2 * stages * block_n) * self.dim + block_m * block_n) * itemsize
        return (
            channel_bytes == 128
            and shared + 4096 <= self.build_target.smem_budget
            and lengths.dtype == table.dtype == torch.int32
            and all(
                tensor.is_contiguous() and tensor.numel() < 2**31
                for tensor in (query, keys, values, lengths, table)
            )
            and query.data_ptr() % 16 == 0
            and keys.data_ptr() % 256 == values.data_ptr() % 256 == 0
        )

    def _compile_producer(self, cfg):
        from tileops.musa.kernels.attention.mha_paged_compact_producer import compact_producer

        return compact_producer(
            self.batch,
            self.heads,
            self.rows,
            self.seqlen_kv,
            self.dim,
            self.page_size,
            self.max_pages_per_req,
            self.is_causal,
            self.sm_scale,
            self.dtype_str,
        )

    def _single_cta_eligible(self, query, keys, values, lengths, table):
        block_m, block_n, stages = 16, 64, 3
        target = self.build_target
        head_ctas = self.batch * self.heads
        panels = tilelang.cdiv(self.max_pages_per_req * self.page_size, block_n)
        itemsize = query.element_size()
        shared = ((block_m + 2 * stages * block_n) * self.dim + block_m * block_n) * itemsize
        return (
            self._simt_splits
            and target.arch == 31
            and self.rows == 1
            and not self.is_causal
            and self.softcap == 0.0
            and self.page_size % block_n == 0
            and 0 < head_ctas < target.sm_count
            and stages <= panels <= stages * stages
            and head_ctas * panels <= stages * target.sm_count
            and self.dim * itemsize % 256 == 0
            and shared + 4096 <= target.smem_budget
            and query.dtype == keys.dtype == values.dtype == torch.float16
            and lengths.dtype == table.dtype == torch.int32
            and all(
                tensor.is_contiguous() and tensor.numel() < 2**31
                for tensor in (query, keys, values, lengths, table)
            )
            and keys.data_ptr() % 256 == values.data_ptr() % 256 == 0
        )

    def _compile_single_cta(self, cfg):
        from tileops.musa.kernels.attention.mha_paged_single import single_cta

        return single_cta(
            self.batch,
            self.heads,
            self.rows,
            self.seqlen_kv,
            self.dim,
            self.page_size,
            self.max_pages_per_req,
            self.is_causal,
            self.sm_scale,
            self.dtype_str,
        )

    def forward(self, query, keys, values, lengths, table):
        if self._compact_eligible(query, keys, values, lengths, table):
            return self.program(self._compile_compact)(query, keys, values, lengths, table)
        if self._producer_eligible(query, keys, values, lengths, table):
            return self.program(self._compile_producer)(query, keys, values, lengths, table)
        if self._single_cta_eligible(query, keys, values, lengths, table):
            return self.program(self._compile_single_cta)(query, keys, values, lengths, table)
        if not self._simt_splits:
            config = self.config
            capacity = self.max_pages_per_req * self.page_size
            splits = config["num_split"]
            run = self.program(self._compile)
            if capacity < splits * config["block_N"]:
                return run(query, keys, values, lengths, table)
            shape = (self.batch, self.heads_kv, splits, self.rows)
            lse = query.new_empty(shape, dtype=torch.float32)
            partial = query.new_empty((*shape, self.dim), dtype=self.dtype)
            return run(query, keys, values, lengths, table, lse, partial)
        attention, merge = self.program(self._compile_simt)
        shape = (self.batch, self.seqlen_q * self.heads, self._simt_splits)
        partial = torch.empty((*shape, self.dim), dtype=torch.float32, device=query.device)
        stats = torch.empty((*shape, 2), dtype=torch.float32, device=query.device)
        attention(query, keys, values, lengths, table, partial, stats)
        return merge(partial, stats)

    def _compile(self, cfg):
        from tileops.musa.kernels.attention.gqa_paged_decode import gqa_decode_no_split_paged_kernel

        if self.max_pages_per_req * self.page_size < cfg["num_split"] * cfg["block_N"]:
            return gqa_decode_no_split_paged_kernel(*self._builder_args, shared_probabilities=True)(
                cfg["block_M"], cfg["block_N"], cfg["num_stages"], cfg["threads"]
            )
        return self.kernel(
            cfg["block_M"], cfg["block_N"], cfg["num_split"], cfg["num_stages"], cfg["threads"]
        )

    @property
    def autotune_configs(self):
        if self._simt_splits:
            return None
        block_m = self._block_M_choices()[0]
        return [
            {
                "block_M": block_m,
                "block_N": block_n,
                "num_split": split,
                "num_stages": 1,
                "threads": 128,
            }
            for block_n in self._supported_block_ns
            if block_n <= 64
            for split in (4, 16)
        ]

    def _shared_bytes(self, config):
        element = getattr(torch, self.dtype_str).itemsize
        tail = 16 if config["block_N"] % 16 == 0 else config["block_N"]
        probabilities = config["block_M"] * (config["block_N"] + tail) * element
        return super()._shared_bytes(config) + probabilities

    def tuning_candidates(self, configs, untuned=None):
        budget = self.build_target.smem_budget
        return [
            config
            for config in super().tuning_candidates(configs, untuned)
            if self._shared_bytes(config) <= budget
        ]

    def _make_supply_prog(self):
        import tilelang
        from tilelang.utils.tensor import get_tensor_supply

        supply_tensor = get_tensor_supply(tilelang.TensorSupplyType.Auto)

        def supply(params):
            device = torch.device("musa", self.device_index)
            length = self.max_pages_per_req * self.page_size
            args = []
            for index, param in enumerate(params):
                if index == 3:
                    value = torch.full((self.batch,), length, dtype=torch.int32, device=device)
                elif index == 4:
                    value = (
                        torch.arange(
                            self.batch * self.max_pages_per_req, dtype=torch.int32, device=device
                        )
                        .remainder(self.seqlen_kv // self.page_size)
                        .view(self.batch, self.max_pages_per_req)
                    )
                else:
                    value = supply_tensor(param)
                args.append(value)
            return args

        return supply

    @property
    def autotune_supply_prog(self):
        return self._make_supply_prog()


class MusaFP8LightningIndexerKernel(MusaSparseKernel, FP8LightningIndexerKernel):
    """Stage native E4M3 operands in shared memory for SQMMA."""

    _MIN_PIPELINED_BLOCK_Q = 2
    _TARGET_CTAS = 120
    _MAX_KEY_SPLITS = 64

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.kernel = _fp8_lightning_indexer_kernel(
            self.batch,
            self.seq_len,
            self.heads,
            self.index_dim,
            self.seq_len_kv,
            self.kv_group,
            self._MIN_PIPELINED_BLOCK_Q,
            self.clean_logits,
            operand_dtype="float8_e4m3fn",
        )

    def _key_splits(self, block_q: int, block_n: int) -> int:
        """CTAs that share the key range, so a short query grid still fills the device.

        The grid is ``(ceil(seq_len / block_q), batch, key_splits)`` and each logit is
        independent across keys, so splitting the key range needs no reduction; it only
        decides how many blocks a query row's keys are spread over. Prefill already has
        enough query blocks and keeps ``key_splits == 1``; a decode row goes from one
        block for the whole card to ``_MAX_KEY_SPLITS``.
        """
        query_blocks = max(1, -(-self.seq_len // max(1, block_q)) * max(1, self.batch))
        key_tiles = max(1, -(-self.seq_len_kv // max(1, block_n)))
        want = -(-self._TARGET_CTAS // query_blocks)
        return max(1, min(want, self._MAX_KEY_SPLITS, key_tiles))

    def _compile(self, cfg: dict):
        """The indexer program compiled from *cfg* and, when logits are cleaned, the pass that
        writes -inf outside each query's window."""
        main = self.kernel(
            cfg["block_N"],
            cfg["num_stages"],
            cfg["threads"],
            cfg["block_Q"],
            cfg.get("key_splits", 1),
        )
        clean = (
            CompiledProgram(_clean_logits_(threads=cfg["threads"])) if self.clean_logits else None
        )
        return CompiledProgram(main), clean

    @property
    def default_config(self):
        return {
            "block_N": 32,
            "num_stages": 0,
            "threads": 128,
            "block_Q": 1,
            "key_splits": self._key_splits(1, 32),
        }

    @property
    def autotune_configs(self):
        return [self.default_config]

    def supply_prog(self, *args, **kwargs):
        device = torch.device("musa", self.device_index)

        def codes(shape):
            return torch.randn(shape, device=device, dtype=torch.float16).to(torch.float8_e4m3fn)

        return (
            codes((self.batch, self.seq_len * self.heads, self.index_dim)),
            codes((self.batch, self.seq_len_kv, self.kv_group, self.index_dim)),
            torch.ones((self.batch, self.seq_len_kv, self.kv_group), device=device),
            torch.empty((self.batch, self.seq_len, self.seq_len_kv, self.kv_group), device=device),
            torch.randn((self.seq_len, self.heads), device=device),
            torch.zeros((self.seq_len,), dtype=torch.int32, device=device),
            torch.full((self.seq_len,), self.seq_len_kv, dtype=torch.int32, device=device),
        )

    @property
    def autotune_supply_prog(self):
        return self.supply_prog
