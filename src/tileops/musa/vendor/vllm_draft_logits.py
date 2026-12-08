# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Single-rank draft logits cache from vLLM v0.34.0."""

import torch


class DraftLogitsCache:
    """Pre-temperature draft logits, cached by a draft step for the next
    verification.

    A replicated cache holds every request on every TP rank, at row
    req_state_idx.

    """

    def __init__(
        self,
        max_num_reqs: int,
        num_steps: int,
        vocab_size: int,
        *,
        dtype: torch.dtype,
        fill: float,
        device: torch.device | str,
    ):
        # [max_num_reqs] Each request's row in values, -1 if another rank
        # caches it. None for a replicated cache.
        self.row_mapping: torch.Tensor | None = None
        # [num_rows, num_steps, vocab_size]
        self.values = torch.full(
            (max_num_reqs, num_steps, vocab_size), fill, dtype=dtype, device=device
        )
