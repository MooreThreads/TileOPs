import functools

import tilelang
import tilelang.language as T
import torch

from tileops.musa.kernels.linear_attention.gdn.prefill_prepare import (
    prefill_blocksolve_A_bthd_tl,
)


def prefer_head_major_prepare(batch, heads, seq_len, dim_k, dim_v, sm_count):
    chunk_size = 64
    chunks = batch * heads * (seq_len // chunk_size)
    return (
        dim_k == dim_v == 2 * chunk_size
        and seq_len % chunk_size == 0
        and sm_count // 2 <= chunks <= 2 * sm_count
    )


@functools.lru_cache(maxsize=32)
def _pack(batch, heads, seq_len, dim_k, dtype):
    @tilelang.jit(out_idx=[-2, -1])
    def build():
        @T.prim_func
        def main(
            keys: T.Tensor((batch, heads, seq_len, dim_k), dtype),
            beta: T.Tensor((batch, heads, seq_len), dtype),
            packed_keys: T.Tensor((1, batch * seq_len, heads, dim_k), dtype),
            packed_beta: T.Tensor((1, batch * seq_len, heads), dtype),
        ):
            with T.Kernel(seq_len // 64, heads, batch, threads=128) as (chunk, head, bid):
                for row, col in T.Parallel(64, dim_k):
                    packed_keys[0, bid * seq_len + chunk * 64 + row, head, col] = keys[
                        bid, head, chunk * 64 + row, col
                    ]
                for row in T.Parallel(64):
                    packed_beta[0, bid * seq_len + chunk * 64 + row, head] = beta[
                        bid, head, chunk * 64 + row
                    ]

        return main

    return build()


@functools.lru_cache(maxsize=32)
def _project(batch, heads, seq_len, dim_k, dim_v, dtype, head_major=False):
    inverse_shape = (
        (1, batch * heads * seq_len, 1, 64) if head_major else (1, batch * seq_len, heads, 64)
    )

    @tilelang.jit(out_idx=[-4, -3, -2, -1], compile_flags=["-O3", "-DENABLE_BF16"])
    def build():
        @T.prim_func
        def main(
            keys: T.Tensor((batch, heads, seq_len, dim_k), dtype),
            values: T.Tensor((batch, heads, seq_len, dim_v), dtype),
            beta: T.Tensor((batch, heads, seq_len), dtype),
            inverse: T.Tensor(inverse_shape, dtype),
            aw: T.Tensor((batch, heads, seq_len, 64), dtype),
            au: T.Tensor((batch, heads, seq_len, 64), dtype),
            w: T.Tensor((batch, heads, seq_len, dim_k), dtype),
            u: T.Tensor((batch, heads, seq_len, dim_v), dtype),
        ):
            with T.Kernel(seq_len // 64, heads, batch, threads=128) as (chunk, head, bid):
                inverse_shared = T.alloc_shared((64, 64), dtype)
                keys_shared = T.alloc_shared((64, dim_k), dtype)
                values_shared = T.alloc_shared((64, dim_v), dtype)
                w_acc = T.alloc_fragment((64, dim_k), "float32")
                u_acc = T.alloc_fragment((64, dim_v), "float32")
                base = chunk * 64
                for row, col in T.Parallel(64, 64):
                    if head_major:
                        value = inverse[0, (bid * heads + head) * seq_len + base + row, 0, col]
                    else:
                        value = inverse[0, bid * seq_len + base + row, head, col]
                    inverse_shared[row, col] = value
                    aw[bid, head, base + row, col] = value
                    au[bid, head, base + row, col] = value
                for row, col in T.Parallel(64, dim_k):
                    keys_shared[row, col] = T.cast(
                        T.cast(keys[bid, head, base + row, col], "float32")
                        * T.cast(beta[bid, head, base + row], "float32"),
                        dtype,
                    )
                for row, col in T.Parallel(64, dim_v):
                    values_shared[row, col] = T.cast(
                        T.cast(values[bid, head, base + row, col], "float32")
                        * T.cast(beta[bid, head, base + row], "float32"),
                        dtype,
                    )
                T.clear(w_acc)
                T.clear(u_acc)
                T.gemm(inverse_shared, keys_shared, w_acc)
                T.gemm(inverse_shared, values_shared, u_acc)
                T.copy(w_acc, w[bid, head, base : base + 64, :])
                T.copy(u_acc, u[bid, head, base : base + 64, :])

        return main

    return build()


@functools.lru_cache(maxsize=32)
def _head_major_prepare(batch, heads, seq_len, dim_k, dim_v, dtype):
    sequences = batch * heads
    total = sequences * seq_len
    solver = prefill_blocksolve_A_bthd_tl
    if dim_k == 2 * 64 and dtype == "bfloat16":
        from tileops.musa.kernels.linear_attention.deltanet_chunk_biggram import (
            prefill_blocksolve_A_bthd_tl as solver,
        )
    solve = solver(
        total,
        sequences,
        1,
        1,
        64,
        dim_k,
        dtype,
        "int64",
        use_gate=False,
        uniform_seq_len=seq_len,
        musa=True,
    )
    project = _project(batch, heads, seq_len, dim_k, dim_v, dtype, head_major=True)

    def run(keys, values, beta):
        inverse = torch.empty((1, total, 1, 64), dtype=keys.dtype, device=keys.device)
        gate = torch.empty((1, total, 1), dtype=torch.float32, device=keys.device)
        offsets = torch.empty((sequences + 1,), dtype=torch.int64, device=keys.device)
        rnorm = torch.empty((1, 1, 1), dtype=torch.float32, device=keys.device)
        solve(keys.view(1, total, 1, dim_k), gate, beta.view(1, total, 1), offsets, inverse, rnorm)
        return project(keys, values, beta, inverse)

    return run


def fast_prepare(batch, heads, seq_len, dim_k, dim_v, dtype, *, head_major=False):
    pack = _pack(batch, heads, seq_len, dim_k, dtype)
    solve = prefill_blocksolve_A_bthd_tl(
        batch * seq_len,
        batch,
        heads,
        heads,
        64,
        dim_k,
        dtype,
        "int64",
        use_gate=False,
        uniform_seq_len=seq_len,
        musa=True,
    )
    project = _project(batch, heads, seq_len, dim_k, dim_v, dtype)

    def run(keys, values, beta):
        if head_major and keys.is_contiguous() and beta.is_contiguous():
            return _head_major_prepare(batch, heads, seq_len, dim_k, dim_v, dtype)(
                keys, values, beta
            )
        packed_keys, packed_beta = pack(keys, beta)
        inverse = torch.empty((1, batch * seq_len, heads, 64), dtype=keys.dtype, device=keys.device)
        gate = torch.empty((1, batch * seq_len, heads), dtype=torch.float32, device=keys.device)
        offsets = torch.empty((batch + 1,), dtype=torch.int64, device=keys.device)
        rnorm = torch.empty((1, 1, heads), dtype=torch.float32, device=keys.device)
        solve(packed_keys, gate, packed_beta, offsets, inverse, rnorm)
        return project(keys, values, beta, inverse)

    return run
