"""Keep large request loops out of the MUSA Inductor fallback."""

from workloads.attention.gqa.varlen import GQAVarlenCall

_MAX_UNROLLED_REQUESTS = 128
_MAX_UNROLLED_ROPE_REQUESTS = 32


def eager_reference_reason(workload):
    """Bound full-graph expansion of the per-request offset reads and attention."""
    if not isinstance(workload, GQAVarlenCall):
        return None
    if workload.batch > _MAX_UNROLLED_REQUESTS:
        return "the packed reference expands too many request bodies for a static compiled graph"
    if workload.pos_encoding_mode == "rope" and workload.batch > _MAX_UNROLLED_ROPE_REQUESTS:
        return "per-request Q/K rotations make the unrolled packed reference too slow to compile"
    return None
