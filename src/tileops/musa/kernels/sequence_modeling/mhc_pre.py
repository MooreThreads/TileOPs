import functools

import tilelang
import tilelang.language as T


@functools.lru_cache(maxsize=32)
def _musa_mhc_pre_kernel(batch: int, n_expand: int, c_x: int, x_dtype: str = "bfloat16"):
    """Build the mHC pre step as two launches over a split-K workspace.

    ``_project`` gives each ``block_K`` slice of ``x @ phi`` its own CTA and writes that
    slice's partial products, plus its partial ``sum(x * x)`` in the last column, to
    ``partial``. ``_mix`` reduces those partials per batch row, derives ``H_pre`` and the
    Sinkhorn-normalised ``H_res``, and applies them to one ``block_C`` column tile of ``x``;
    the first column tile also writes ``H_post``.
    """
    dtype = "float32"
    x_dim = n_expand * c_x
    phi_dim = n_expand * n_expand + 2 * n_expand
    res_off = 2 * n_expand

    @tilelang.jit(
        pass_configs={
            tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
        },
        compile_flags=["-O3", "-DENABLE_BF16"],
    )
    def _mhc_func(block_K, block_b, block_C):
        num_splits = T.ceildiv(x_dim, block_K)
        block_b = min(batch, block_b)

        @T.macro
        def _project(
            phi: T.Tensor([x_dim, phi_dim], dtype),
            x: T.Tensor([batch, x_dim], x_dtype),
            partial: T.Tensor([batch, num_splits, phi_dim + 1], dtype),
        ):
            with T.Kernel(num_splits, T.ceildiv(batch, block_b), threads=128) as (bk, bb):
                x_shared = T.alloc_shared([block_b, block_K], dtype)
                phi_shared = T.alloc_shared([block_K, phi_dim], dtype)
                acc = T.alloc_fragment([block_b, phi_dim + 1], dtype)

                for i, k in T.Parallel(block_b, block_K):
                    x_shared[i, k] = T.if_then_else(
                        bb * block_b + i < batch and bk * block_K + k < x_dim,
                        x[bb * block_b + i, bk * block_K + k],
                        0,
                    )
                for k, j in T.Parallel(block_K, phi_dim):
                    phi_shared[k, j] = T.if_then_else(
                        bk * block_K + k < x_dim, phi[bk * block_K + k, j], 0
                    )
                for i, j in T.Parallel(block_b, phi_dim + 1):
                    acc[i, j] = 0
                    for k in T.Serial(block_K):
                        if j < phi_dim:
                            acc[i, j] += x_shared[i, k] * phi_shared[k, j]
                        else:
                            acc[i, j] += x_shared[i, k] * x_shared[i, k]
                for i, j in T.Parallel(block_b, phi_dim + 1):
                    if bb * block_b + i < batch:
                        partial[bb * block_b + i, bk, j] = acc[i, j]

        @T.macro
        def _mix(
            partial: T.Tensor([batch, num_splits, phi_dim + 1], dtype),
            x: T.Tensor([batch, x_dim], x_dtype),
            b: T.Tensor([phi_dim], dtype),
            alpha_pre: T.float,
            alpha_post: T.float,
            alpha_res: T.float,
            sinkhorn_repeat: T.int,
            sinkhorn_eps: T.float,
            x_res: T.Tensor([batch, x_dim], x_dtype),
            x_layer: T.Tensor([batch, c_x], x_dtype),
            h_post: T.Tensor([batch, n_expand], dtype),
        ):
            with T.Kernel(T.ceildiv(c_x, block_C), batch, threads=128) as (bc, bx):
                h_shared = T.alloc_shared([phi_dim + 1], dtype)
                h_res = T.alloc_fragment([n_expand, n_expand], dtype)
                row = T.alloc_fragment([n_expand], dtype)
                col = T.alloc_fragment([n_expand], dtype)
                h_res_shared = T.alloc_shared([n_expand, n_expand], dtype)
                h_pre_shared = T.alloc_shared([n_expand], dtype)
                x_shared = T.alloc_shared([n_expand, block_C], dtype)
                partial_sum = T.alloc_fragment([phi_dim + 1], dtype)
                layer_sum = T.alloc_fragment([block_C], dtype)
                residual_sum = T.alloc_fragment([n_expand, block_C], dtype)

                for i, c in T.Parallel(n_expand, block_C):
                    x_shared[i, c] = T.if_then_else(
                        bc * block_C + c < c_x, x[bx, i * c_x + bc * block_C + c], 0
                    )
                for j in T.Parallel(phi_dim + 1):
                    partial_sum[j] = 0
                    for s in T.Serial(num_splits):
                        partial_sum[j] += partial[bx, s, j]
                    h_shared[j] = partial_sum[j]

                inv_r = 1 / (T.sqrt(h_shared[phi_dim]) / x_dim**0.5 + 0.0001)
                for j in T.Parallel(n_expand):
                    h_pre_shared[j] = T.sigmoid(alpha_pre * inv_r * h_shared[j] + b[j])
                if bc == 0:
                    for j in T.Parallel(n_expand):
                        h_post[bx, j] = 2 * T.sigmoid(
                            alpha_post * inv_r * h_shared[n_expand + j] + b[n_expand + j]
                        )
                for i, k in T.Parallel(n_expand, n_expand):
                    h_res[i, k] = (
                        alpha_res * inv_r * h_shared[res_off + i * n_expand + k]
                        + b[res_off + i * n_expand + k]
                    )
                T.reduce_max(h_res, row, dim=1)
                for i, k in T.Parallel(n_expand, n_expand):
                    h_res[i, k] = T.exp(h_res[i, k] - row[i])
                for _ in T.Serial(sinkhorn_repeat):
                    T.reduce_sum(h_res, row, dim=1)
                    for i, k in T.Parallel(n_expand, n_expand):
                        h_res[i, k] /= row[i] + sinkhorn_eps
                    T.reduce_sum(h_res, col, dim=0)
                    for i, k in T.Parallel(n_expand, n_expand):
                        h_res[i, k] /= col[k] + sinkhorn_eps
                T.copy(h_res, h_res_shared)

                for c in T.Parallel(block_C):
                    layer_sum[c] = 0
                    for j in T.Serial(n_expand):
                        layer_sum[c] += h_pre_shared[j] * x_shared[j, c]
                    if bc * block_C + c < c_x:
                        x_layer[bx, bc * block_C + c] = layer_sum[c]
                for i, c in T.Parallel(n_expand, block_C):
                    residual_sum[i, c] = 0
                    for k in T.Serial(n_expand):
                        residual_sum[i, c] += h_res_shared[i, k] * x_shared[k, c]
                    if bc * block_C + c < c_x:
                        x_res[bx, i * c_x + bc * block_C + c] = residual_sum[i, c]

        @T.prim_func
        def mhc_pre(
            phi: T.Tensor([x_dim, phi_dim], dtype),
            x: T.Tensor([batch, x_dim], x_dtype),
            b: T.Tensor([phi_dim], dtype),
            alpha_pre: T.float,
            alpha_post: T.float,
            alpha_res: T.float,
            sinkhorn_repeat: T.int,
            sinkhorn_eps: T.float,
            partial: T.Tensor([batch, num_splits, phi_dim + 1], dtype),
            x_res: T.Tensor([batch, x_dim], x_dtype),
            x_layer: T.Tensor([batch, c_x], x_dtype),
            h_post: T.Tensor([batch, n_expand], dtype),
        ):
            _project(phi, x, partial)
            _mix(
                partial,
                x,
                b,
                alpha_pre,
                alpha_post,
                alpha_res,
                sinkhorn_repeat,
                sinkhorn_eps,
                x_res,
                x_layer,
                h_post,
            )

        return mhc_pre

    return _mhc_func
