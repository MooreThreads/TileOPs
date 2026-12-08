import tilelang.language as T

from tileops._kernels.linear_attention.channel_gate import log_decay


def raw_gate_prefix(chunk_size, dim_k, has_bias, lower_bound):
    """An FP32 inclusive prefix whose padded rows contribute zero log decay."""

    @T.macro
    def prefix(g, a_log, dt_bias, destination, running, base, head, rows):
        for token, channel in T.Parallel(chunk_size, dim_k):
            if token < rows:
                bias = dt_bias[head * dim_k + channel] if has_bias else T.float32(0.0)
                destination[token, channel] = log_decay(
                    g[0, base + token, head, channel], a_log[head], bias, lower_bound
                )
            else:
                destination[token, channel] = 0.0
        T.sync_threads()
        T.clear(running)
        for token in T.serial(chunk_size):
            for channel in T.Parallel(dim_k):
                running[channel] += destination[token, channel]
                destination[token, channel] = running[channel]
        T.sync_threads()

    return prefix
