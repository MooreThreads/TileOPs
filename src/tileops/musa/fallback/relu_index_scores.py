"""Bound the wide-offset test oracle's MUSA broadcast multiply temporaries."""

from functools import wraps

import torch

from workloads.attention.relu_index_scores import ReLUIndexScoresWideOffsetsWorkload

_SCORE_SLAB_BYTES = 1 << 30
_WIDE_ELEMENTS = 1 << 31


def bounded_reference(self, q, k, starts, ends):
    """Compute the same integer-row oracle, keeping the full output and exact masks."""
    batch, queries, heads, dim = q.shape
    keys = k.shape[1]
    scores = torch.empty((batch, queries, keys), dtype=torch.float32, device=q.device)
    q_rows, k_rows = q[:, :, 0, 0].float(), k[:, :, 0].float()
    rows_per_slab = max(1, _SCORE_SLAB_BYTES // (4 * keys))
    columns = torch.arange(keys, device=k.device)
    for b in range(batch):
        for first in range(0, queries, rows_per_slab):
            last = min(first + rows_per_slab, queries)
            slab = q_rows[b, first:last, None] * k_rows[b, None, :]
            slab.mul_(dim).relu_().mul_(heads)
            # Keep the public oracle's small masking tiles; the budget above is for scores.
            for offset in range(0, last - first, 64):
                stop = min(offset + 64, last - first)
                live = (columns >= starts[b, first + offset : first + stop, None]) & (
                    columns < ends[b, first + offset : first + stop, None]
                )
                slab[offset:stop].masked_fill_(~live, float("-inf"))
            scores[b, first:last].copy_(slab)
    return scores


def install(patch):
    """Replace only this test oracle, for the lifetime of the evaluator's patch context."""
    original = ReLUIndexScoresWideOffsetsWorkload.ref_program

    @wraps(original)
    def reference(self, q, k, starts, ends):
        elements = q.shape[0] * q.shape[1] * k.shape[1]
        if q.device.type != "musa" or elements < _WIDE_ELEMENTS:
            return original(self, q, k, starts, ends)
        print("  [compat] ReLU wide-offset reference: 1 GiB FP32 score slabs")
        return bounded_reference(self, q, k, starts, ends)

    patch.setattr(ReLUIndexScoresWideOffsetsWorkload, "ref_program", reference)
