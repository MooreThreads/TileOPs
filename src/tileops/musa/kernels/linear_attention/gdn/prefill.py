from typing import Any

import torch

from tileops._kernels.kernel_base import CompiledProgram
from tileops._kernels.linear_attention.gdn.prefill import (
    correct_initial_states_program,
    fused_gdr_fwd_program,
    fused_gdr_h_program,
    fused_gdr_prefill_program,
    prefill_solve_warpgroup_tl,
    warmup_chunks_program,
)
from tileops.musa.kernels.linear_attention.gdn.prefill_prepare import (
    prefill_blocksolve_A_bthd_tl,
    prefill_chunk_local_cumsum_bthd_tl,
)


class MusaGDNDensePrefillMixin:
    @staticmethod
    def _partition_metadata(
        raw_sequence_lengths: tuple[int, ...],
        num_heads: int,
        chunk_size: int,
        max_local_chunks: int,
        use_partition: bool,
        device_idx: int | None,
        device_type: str = "cuda",
    ) -> tuple[
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
    ]:
        """Build shape-only partition metadata once per static workload."""
        device = torch.device(device_type, device_idx)
        raw_offsets = [0]
        for length in raw_sequence_lengths:
            raw_offsets.append(raw_offsets[-1] + length)
        raw_cu_seqlens = torch.tensor(
            raw_offsets, dtype=torch.int32, device=device, requires_grad=False
        )
        if not use_partition:
            return raw_cu_seqlens, None, None, None, None
        cp_cu_seqlens = []
        ht_mask = []
        seq_map_c2r = []
        seq_map_r2c = [0]
        split_tokens = max_local_chunks * chunk_size
        for raw_idx, (raw_start, raw_end) in enumerate(
            zip(raw_offsets, raw_offsets[1:], strict=False)
        ):
            start = raw_start
            while start < raw_end:
                cp_cu_seqlens.append(start)
                ht_mask.append(False)
                seq_map_c2r.append(raw_idx)
                start += split_tokens
            ht_mask[-1] = True
            seq_map_r2c.append(len(cp_cu_seqlens))
        cp_cu_seqlens.append(raw_offsets[-1])
        return (
            raw_cu_seqlens,
            torch.tensor(cp_cu_seqlens, dtype=torch.int32, device=device),
            torch.tensor(seq_map_c2r, dtype=torch.int32, device=device),
            torch.tensor(seq_map_r2c, dtype=torch.int32, device=device),
            torch.tensor(ht_mask, dtype=torch.bool, device=device),
        )

    def _split(
        self,
        num_tokens: int,
        num_heads: int,
        sequence_lengths: tuple[int, ...] | None,
        device_index: int | None,
    ) -> tuple[torch.Tensor, ...] | None:
        """Where the sequences split, or ``None`` when they are walked whole.

        Partitioning splits a long sequence at a chunk boundary and replays each piece from
        a corrected state, which asks for every length on the host. A packed call that
        passes no host copy of the offsets keeps its sequences whole instead.

        A sequence that is not a whole number of chunks still partitions: every split lands
        on a chunk boundary by construction, so only a sequence's last partition is short,
        and the warmup pass that floors a partition's chunk count is the one pass that
        skips a last partition.
        """
        width = self._width(num_tokens, num_heads, sequence_lengths)
        if width is None:
            return None
        device_type = "musa" if "musa" in self.devices else "cuda"
        return self._partition_metadata(
            sequence_lengths, num_heads, 64, width, True, device_index, device_type
        )

    def _programs(
        self,
        cfg: dict[str, Any],
        offsets_dtype: torch.dtype,
        beta_dtype: torch.dtype,
        state_dtype: torch.dtype | None,
        solve: str,
        uniform: int,
        partitions: int,
        strides: tuple,
    ) -> tuple:
        """The programs one launch runs, ``None`` for a pass it skips: the gate cumsum, the
        one-kernel prefill or the block solve, the warmup, partition and correction passes,
        and the forward.

        *solve* is ``"fused"`` for the one-kernel prefill, else ``"warpgroup"`` or
        ``"blocksolve"`` for the solve pass over rows of length *uniform* (0 when they
        differ); *partitions* is how many partitions the sequences are split into, 0 when
        they are walked whole; *state_dtype* is the initial state's dtype, ``None`` without
        one.
        """
        q_stride, k_stride, v_stride, g_stride, beta_stride = strides
        total = self.batch * self.seq_len
        heads, value_heads, dim, dtype = self.heads, self.value_heads, self.dim, self.dtype
        dtype_name, offsets_name = self.dtype_to_str(dtype), self.dtype_to_str(offsets_dtype)
        # The cumsum writes the gate in float32, which every later pass reads.
        gate_dtype = torch.float32
        cumsum = prefill_chunk_local_cumsum_bthd_tl(
            total,
            self.num_sequences,
            value_heads,
            64,
            dtype_name,
            offsets_name,
            self.gate_in_kernel,
            g_stride,
        )
        if solve == "fused":
            prefill = fused_gdr_prefill_program(
                value_heads,
                heads,
                self.scale,
                dtype,
                gate_dtype,
                beta_dtype,
                offsets_dtype,
                state_dtype is not None,
                False,
                state_v_first=self.state_v_first,
                beta_sigmoid=self.beta_sigmoid,
                allow_neg_eigval=self.allow_neg_eigval,
                pooled=self.pooled,
            )
            return CompiledProgram(cumsum), CompiledProgram(prefill), None, None, None, None
        if solve == "warpgroup":
            inverse = prefill_solve_warpgroup_tl(
                total,
                total // uniform,
                value_heads,
                heads,
                dim,
                dtype_name,
                self.beta_sigmoid,
                self.allow_neg_eigval,
                uniform,
                k_stride,
                beta_stride,
            )
        else:
            inverse = prefill_blocksolve_A_bthd_tl(
                total,
                self.num_sequences,
                value_heads,
                heads,
                64,
                dim,
                dtype_name,
                offsets_name,
                use_gate=False,
                l2norm=self.l2norm,
                beta_sigmoid=self.beta_sigmoid,
                allow_neg_eigval=self.allow_neg_eigval,
                uniform_seq_len=uniform,
                musa="musa" in self.devices,
                k_stride=k_stride,
                beta_stride=beta_stride,
            )
        warmup = states = correct = None
        start_dtype = state_dtype
        if partitions:
            start_dtype = torch.float32 if state_dtype is None else state_dtype
            warmup = CompiledProgram(
                warmup_chunks_program(value_heads, gate_dtype, torch.bool, torch.int32)
            )
            states = CompiledProgram(
                fused_gdr_h_program(
                    value_heads,
                    heads,
                    dim,
                    dtype,
                    gate_dtype,
                    beta_dtype,
                    torch.int32,
                    l2norm=self.l2norm,
                    beta_sigmoid=self.beta_sigmoid,
                    allow_neg_eigval=self.allow_neg_eigval,
                    k_stride=k_stride,
                    v_stride=v_stride,
                    b_stride=beta_stride,
                )
            )
            correct = CompiledProgram(
                correct_initial_states_program(
                    value_heads,
                    dim,
                    start_dtype,
                    dtype,
                    torch.int32,
                    torch.bool,
                    state_dtype is not None,
                    self.state_v_first,
                    pooled=self.pooled,
                )
            )
        forward = fused_gdr_fwd_program(
            value_heads,
            heads,
            dim,
            partitions or self.num_sequences,
            self.scale,
            dtype,
            gate_dtype,
            beta_dtype,
            torch.int32 if partitions else offsets_dtype,
            h0_dtype=start_dtype,
            is_cp=bool(partitions),
            state_v_first=self.state_v_first,
            l2norm=self.l2norm,
            beta_sigmoid=self.beta_sigmoid,
            allow_neg_eigval=self.allow_neg_eigval,
            pooled=self.pooled,
            sm_count=self.build_target.sm_count,
            q_stride=q_stride,
            k_stride=k_stride,
            v_stride=v_stride,
            b_stride=beta_stride,
        )
        return (
            CompiledProgram(cumsum),
            CompiledProgram(inverse),
            warmup,
            states,
            correct,
            CompiledProgram(forward),
        )
