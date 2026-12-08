"""MUSA indexer builder with configurable operands and split key reductions."""

import functools

import tilelang
from tilelang import language as T


@functools.lru_cache(maxsize=32)
def _fp8_lightning_indexer_kernel(
    batch,
    seq_len,
    heads,
    index_dim,
    seq_len_kv,
    kv_group,
    min_pipelined_block_q,
    clean_logits=True,
    operand_dtype="float8_e4m3fn",
):
    @tilelang.jit(
        pass_configs={
            tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
        },
    )
    def _fp8_lightning_indexer_func(
        block_N=256,
        num_stages=3,
        threads=512,
        block_Q=None,
        key_splits=1,
    ):
        if block_Q is None:
            block_Q = max(1, 128 // heads)
        # Guards every entry point, incl. the default block_Q == 1 for heads >= 65.
        if block_Q < min_pipelined_block_q:
            num_stages = 0
        dtype = T.float8_e4m3fn
        accum_dtype = T.float32
        index_dtype = T.int32

        seq_len = T.dynamic("seq_len")
        seq_len_kv = T.dynamic("seq_len_kv")

        index_q_shape = [batch, seq_len * heads, index_dim]
        index_k_shape = [batch, seq_len_kv, kv_group, index_dim]
        index_k_scale_shape = [batch, seq_len_kv, kv_group]
        logits_shape = [batch, seq_len, seq_len_kv, kv_group]

        @T.prim_func
        def _fp8_lightning_indexer_main(
            IndexQ: T.Tensor(index_q_shape, dtype),  # type: ignore
            IndexK: T.Tensor(index_k_shape, dtype),  # type: ignore
            IndexKScale: T.Tensor(index_k_scale_shape, accum_dtype),  # type: ignore
            Logits: T.Tensor(logits_shape, accum_dtype),  # type: ignore
            Weights: T.Tensor([seq_len, heads], accum_dtype),  # type: ignore
            CuSeqLenKS: T.Tensor([seq_len], index_dtype),  # type: ignore
            CuSeqLenKE: T.Tensor([seq_len], index_dtype),  # type: ignore
        ):
            heads_per_group = heads // kv_group
            with T.Kernel(T.ceildiv(seq_len, block_Q), batch, key_splits, threads=threads) as (
                bx,
                by,
                bz,
            ):
                index_q_shared = T.alloc_shared([block_Q * heads, index_dim], operand_dtype)
                index_k_scale_fragment = T.alloc_fragment([block_N, kv_group], accum_dtype)
                s = T.alloc_fragment([block_N, block_Q * heads], accum_dtype)  #
                s_reshaped = T.reshape(s, (block_N, block_Q, heads_per_group, kv_group))
                logits = T.alloc_fragment([block_N, block_Q, kv_group], accum_dtype)
                weights = T.alloc_fragment([block_Q, heads], accum_dtype)
                index_k_group_shared = T.alloc_shared([block_N, index_dim], operand_dtype)
                if kv_group > 1:
                    index_k_shared = T.alloc_shared([block_N, kv_group, index_dim], operand_dtype)
                    index_q_group_shared = T.alloc_shared(
                        [block_Q * heads_per_group, index_dim], operand_dtype
                    )
                    s_tmp = T.alloc_fragment([block_N, block_Q * heads_per_group], accum_dtype)

                seq_len_i = bx * block_Q
                b_i = by

                cu_k_s_min = T.alloc_var(index_dtype)
                cu_k_e_max = T.alloc_var(index_dtype)

                cu_k_s_min = 2147483647
                cu_k_e_max = -2147483648

                for bq_i in T.serial(block_Q):
                    cu_k_s_min = T.min(cu_k_s_min, T.min(CuSeqLenKS[seq_len_i + bq_i], seq_len_kv))
                for bq_i in T.serial(block_Q):
                    cu_k_e_max = T.max(cu_k_e_max, T.min(CuSeqLenKE[seq_len_i + bq_i], seq_len_kv))

                T.copy(IndexQ[b_i, seq_len_i * heads, 0], index_q_shared)
                T.copy(Weights[seq_len_i, 0], weights)

                # Split the key range over ``key_splits`` CTAs. Without it a single
                # query row (decode) keeps the whole device on one block: the grid is
                # (query blocks, batch), and each logit is independent across keys.
                key_tiles = T.alloc_var(index_dtype)
                tiles_per_split = T.alloc_var(index_dtype)
                tile_begin = T.alloc_var(index_dtype)
                tile_end = T.alloc_var(index_dtype)
                key_tiles = T.ceildiv(cu_k_e_max - cu_k_s_min, block_N)
                tiles_per_split = T.ceildiv(key_tiles, key_splits)
                tile_begin = bz * tiles_per_split
                tile_end = T.min(tile_begin + tiles_per_split, key_tiles)

                for nbn_i in T.Pipelined(tile_end - tile_begin, num_stages=num_stages):
                    if kv_group > 1:
                        T.copy(
                            IndexK[b_i, cu_k_s_min + (tile_begin + nbn_i) * block_N, 0, 0],
                            index_k_shared,
                        )
                    T.copy(
                        IndexKScale[b_i, cu_k_s_min + (tile_begin + nbn_i) * block_N, 0],
                        index_k_scale_fragment,
                    )

                    if kv_group == 1:
                        T.copy(
                            IndexK[
                                b_i,
                                cu_k_s_min + (tile_begin + nbn_i) * block_N : cu_k_s_min
                                + (tile_begin + nbn_i + 1) * block_N,
                                0,
                                0:index_dim,
                            ],
                            index_k_group_shared,
                        )
                        T.gemm(
                            index_k_group_shared,
                            index_q_shared,
                            s,
                            transpose_B=True,
                            clear_accum=True,
                            policy=T.GemmWarpPolicy.FullCol,
                        )
                    else:
                        for g in T.Serial(kv_group):
                            for bn_i, d_i in T.Parallel(block_N, index_dim):
                                index_k_group_shared[bn_i, d_i] = index_k_shared[bn_i, g, d_i]  #
                            for bq_i, h_i, d_i in T.Parallel(block_Q, heads_per_group, index_dim):
                                index_q_group_shared[bq_i * heads_per_group + h_i, d_i] = (
                                    index_q_shared[bq_i * heads + g * heads_per_group + h_i, d_i]
                                )
                            T.gemm(
                                index_k_group_shared,
                                index_q_group_shared,
                                s_tmp,
                                transpose_B=True,
                                clear_accum=True,
                                policy=T.GemmWarpPolicy.FullCol,
                            )
                            for bn_i, bq_i, h_i in T.Parallel(block_N, block_Q, heads_per_group):
                                s_reshaped[bn_i, bq_i, h_i, g] = s_tmp[
                                    bn_i, bq_i * heads_per_group + h_i
                                ]

                    for bn_i, bq_i, h_i, g in T.Parallel(
                        block_N, block_Q, heads_per_group, kv_group
                    ):
                        s_reshaped[bn_i, bq_i, h_i, g] = (
                            T.max(s_reshaped[bn_i, bq_i, h_i, g], 0)
                            * weights[bq_i, g * heads_per_group + h_i]
                        ) * index_k_scale_fragment[bn_i, g]

                    T.reduce_sum(s_reshaped, logits, dim=-2, clear=True)

                    for bq_i, bn_i, g in T.Parallel(block_Q, block_N, kv_group):
                        Logits[
                            b_i,
                            seq_len_i + bq_i,
                            cu_k_s_min + (tile_begin + nbn_i) * block_N + bn_i,
                            g,
                        ] = logits[bn_i, bq_i, g]

        return _fp8_lightning_indexer_main

    return _fp8_lightning_indexer_func
