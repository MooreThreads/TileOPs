import functools

import tilelang
import tilelang.language as T


@functools.lru_cache(maxsize=32)
def _output_o_tl(
    batch: int,
    head: int,
    seq_len: int,
    chunk_size: int,
    dim_k: int,
    dim_v: int,
    dtype: str = "float32",
    late_loads: bool = False,
    from_walk: bool = False,
    use_tma: bool = False,
):
    """Output projection: (q, k, S, v_new) -> o.

    Grid: (num_chunks, batch, head) -- fully parallel across chunks.
    Each chunk reads h = S[t] (boundary state at start of chunk) and v_new[t].

    *from_walk* takes (q, k, w, u, S) instead and forms v_new = u - w h itself, since the state
    walk writes no v_new.

    *late_loads* loads k once h is spent and v_new once q and k are, so each product holds
    only its own operands; it costs the loads their overlap, so only a chunk that does not
    fit otherwise takes it. Under *from_walk* only k loads late.
    """
    accum_dtype = "float32"
    block_C = chunk_size
    num_chunks = seq_len // block_C

    @tilelang.jit(
        out_idx=[-1],
        pass_configs={
            tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False,
            "tl.disable_sqmma": block_C < 32,
        },
        compile_flags=["-O3", "-DENABLE_BF16"],
    )
    def _func(threads=128):
        @T.macro
        def _output_body(q, k, w, u, S, v_new, o):
            with T.Kernel(num_chunks, batch, head, threads=threads) as (tid, bid, hid):
                q_c = T.alloc_shared([block_C, dim_k], dtype)
                k_c = T.alloc_shared([block_C, dim_k], dtype)
                h_c = T.alloc_shared([dim_k, dim_v], dtype)
                v_new_c = T.alloc_shared([block_C, dim_v], dtype)
                attn = T.alloc_shared([block_C, block_C], dtype)

                o_frag = T.alloc_fragment([block_C, dim_v], accum_dtype)
                attn_frag = T.alloc_fragment([block_C, block_C], accum_dtype)

                r0 = tid * block_C
                T.copy(q[bid, hid, r0 : r0 + block_C, :], q_c, disable_tma=not use_tma)
                if not late_loads:
                    T.copy(k[bid, hid, r0 : r0 + block_C, :], k_c, disable_tma=not use_tma)
                T.copy(S[bid, hid, tid, :, :], h_c, disable_tma=not use_tma)
                if from_walk:
                    w_c = T.alloc_shared([block_C, dim_k], dtype)
                    ws_frag = T.alloc_fragment([block_C, dim_v], accum_dtype)
                    T.copy(w[bid, hid, r0 : r0 + block_C, :], w_c, disable_tma=True)
                    T.copy(u[bid, hid, r0 : r0 + block_C, :], v_new_c, disable_tma=True)
                elif not late_loads:
                    T.copy(v_new[bid, hid, r0 : r0 + block_C, :], v_new_c, disable_tma=not use_tma)

                # o = q @ h (no exp(g) scaling)
                T.clear(o_frag)
                T.gemm(q_c, h_c, o_frag)

                if from_walk:
                    # v_new = u - w @ h
                    T.clear(ws_frag)
                    T.gemm(w_c, h_c, ws_frag)
                    for i, j in T.Parallel(block_C, dim_v):
                        v_new_c[i, j] = v_new_c[i, j] - ws_frag[i, j]

                if late_loads:
                    T.copy(k[bid, hid, r0 : r0 + block_C, :], k_c, disable_tma=not use_tma)

                # attn = causal(q @ k^T) (no Gamma weighting)
                T.clear(attn_frag)
                T.gemm(q_c, k_c, attn_frag, transpose_B=True)
                for i, j in T.Parallel(block_C, block_C):
                    attn[i, j] = T.if_then_else(i >= j, attn_frag[i, j], T.float32(0.0))

                if late_loads and not from_walk:
                    T.copy(v_new[bid, hid, r0 : r0 + block_C, :], v_new_c, disable_tma=not use_tma)

                # o += attn @ v_new
                T.gemm(attn, v_new_c, o_frag)
                T.copy(o_frag, o[bid, hid, r0 : r0 + block_C, :], disable_tma=True)

        if from_walk:

            @T.prim_func
            def output_o_from_walk_kernel(
                q: T.Tensor([batch, head, seq_len, dim_k], dtype),
                k: T.Tensor([batch, head, seq_len, dim_k], dtype),
                w: T.Tensor([batch, head, seq_len, dim_k], dtype),
                u: T.Tensor([batch, head, seq_len, dim_v], dtype),
                S: T.Tensor([batch, head, num_chunks + 1, dim_k, dim_v], accum_dtype),
                o: T.Tensor([batch, head, seq_len, dim_v], dtype),
            ):
                _output_body(q, k, w, u, S, None, o)

            return output_o_from_walk_kernel

        @T.prim_func
        def output_o_kernel(
            q: T.Tensor([batch, head, seq_len, dim_k], dtype),
            k: T.Tensor([batch, head, seq_len, dim_k], dtype),
            S: T.Tensor([batch, head, num_chunks + 1, dim_k, dim_v], accum_dtype),
            v_new: T.Tensor([batch, head, seq_len, dim_v], dtype),
            o: T.Tensor([batch, head, seq_len, dim_v], dtype),
        ):
            _output_body(q, k, None, None, S, v_new, o)

        return output_o_kernel

    return _func
