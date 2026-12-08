"""Bound MUSA compiler fallback for dense GQA's explicit sink logits."""

from copy import copy

from workloads.attention.gqa.dense import GQADensePrefillCall

_SCORE_SLAB_BYTES = 1 << 30


def eager_reference_reason(workload):
    """Return a reason to skip compile when the FP32 sink logits need wide indexing."""
    if not isinstance(workload, GQADensePrefillCall) or not workload.has_sinks:
        return None
    score_elements = (
        workload.batch * workload.heads * workload.seq_len_q * (workload.seq_len_kv + 1)
    )
    if score_elements < 2**31:
        return None
    return "explicit FP32 sink logits exceed signed int32 indexing"


def with_bounded_reference(case):
    """Keep case inputs and evidence; use the eager program on independent head slabs."""
    workload = case.workload
    group_size = workload.heads // workload.heads_kv
    head_bytes = 4 * workload.seq_len_q * (workload.seq_len_kv + 1)
    groups_per_slab = max(1, _SCORE_SLAB_BYTES // (head_bytes * group_size))

    def reference(q, k, v, q_scale, k_scale, v_scale, rope_cos, rope_sin, sinks):
        out = q.new_empty(q.shape, dtype=workload.out_dtype)
        for batch in range(workload.batch):
            batch_slice = slice(batch, batch + 1)
            for start in range(0, workload.heads_kv, groups_per_slab):
                stop = min(start + groups_per_slab, workload.heads_kv)
                kv_heads = slice(start, stop)
                q_heads = slice(start * group_size, stop * group_size)
                slab = copy(workload)
                slab.batch = 1
                slab.heads_kv = stop - start
                slab.heads = slab.heads_kv * group_size
                out[batch_slice, :, q_heads] = slab.ref_program(
                    q[batch_slice, :, q_heads],
                    k[batch_slice, :, kv_heads],
                    v[batch_slice, :, kv_heads],
                    None if q_scale is None else q_scale[batch_slice, kv_heads],
                    None if k_scale is None else k_scale[batch_slice, kv_heads],
                    None if v_scale is None else v_scale[batch_slice, kv_heads],
                    rope_cos,
                    rope_sin,
                    None if sinks is None else sinks[q_heads],
                )
        return out

    bounded = copy(case)
    bounded.__dict__["reference"] = reference
    return bounded
