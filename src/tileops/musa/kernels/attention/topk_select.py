import tilelang
import tilelang.language as T

from tileops._kernels.build_target import target_cache


@target_cache(maxsize=32)
def topk_select_fill(
    batch, seq_len, seq_len_kv, kv_group, topk, fill_value, offset_tensor, in_dtype, out_dtype
):
    fill = seq_len_kv if fill_value is None else fill_value
    lanes = 4 if topk % 4 == 0 else 1

    @tilelang.jit(out_idx=[1])
    def build(BLOCK_SIZE):
        tile = BLOCK_SIZE * lanes
        tiles = T.ceildiv(topk, tile)

        @T.prim_func
        def topk_fill(
            scores: T.Tensor[(batch, seq_len, seq_len_kv, kv_group), in_dtype],
            indices: T.Tensor[(batch, seq_len, kv_group, topk), out_dtype],
            starts: T.Tensor[(batch, seq_len), out_dtype],
            ends: T.Tensor[(batch, seq_len), out_dtype],
            offset: T.Tensor((batch,), out_dtype) if offset_tensor else T.int32,
        ):
            with T.Kernel(batch * seq_len * kv_group * tiles, threads=BLOCK_SIZE) as block:
                row = block // tiles // kv_group
                group = block // tiles % kv_group
                batch_id, query = row // seq_len, row % seq_len
                start = starts[batch_id, query]
                end = ends[batch_id, query]
                shift = offset[batch_id] if offset_tensor else offset
                base = block % tiles * tile + T.get_thread_binding() * lanes
                if base < topk:
                    values = T.alloc_local((lanes,), out_dtype)
                    for lane in T.unroll(lanes):
                        rank = base + lane
                        values[lane] = T.if_then_else(
                            rank < end - start, start + rank + shift, fill
                        )
                    for lane in T.vectorized(lanes):
                        indices[batch_id, query, group, base + lane] = values[lane]

        return topk_fill

    return build
