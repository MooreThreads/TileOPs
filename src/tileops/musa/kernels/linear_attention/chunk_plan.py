from tileops._kernels.linear_attention.chunk_plan import scan_value_tile as _scan_value_tile


def scan_value_tile(value_tile, arch, *, total, num_seqs, value_heads, dim):
    if arch in (31, 32) and dim <= 64:
        return min(value_tile, 32)
    return _scan_value_tile(
        value_tile,
        arch,
        total=total,
        num_seqs=num_seqs,
        value_heads=value_heads,
        dim=dim,
    )
