import tilelang.language as T


class MusaNormKernel:
    devices = frozenset({"musa"})
    supported_archs = [31, 32]


def make_row_reduce(block_m, n, n_padded, eps):
    """Compute the mean and reciprocal standard deviation of a padded row block."""

    @T.macro
    def row_reduce(x_f32, acc, mean_val, rstd):
        T.reduce_sum(x_f32, acc, dim=1)
        for row in T.Parallel(block_m):
            mean_val[row] = acc[row] / float(n)
        for row, col in T.Parallel(block_m, n_padded):
            centred = x_f32[row, col] - mean_val[row]
            x_f32[row, col] = T.if_then_else(col < n, centred * centred, 0.0)
        T.reduce_sum(x_f32, acc, dim=1)
        for row in T.Parallel(block_m):
            rstd[row] = T.rsqrt(acc[row] / float(n) + eps)

    return row_reduce
