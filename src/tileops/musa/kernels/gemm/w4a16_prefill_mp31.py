import tilelang
import tilelang.language as T
from tilelang.tileop.base import GemmWarpPolicy


@tilelang.jit(
    out_idx=[-1],
    target="musa",
    pass_configs={
        tilelang.PassConfigKey.TL_ENABLE_MUSA_TMA_PREFETCH: False,
        tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
    },
)
def w4a16_prefill_mp31(m, n, k):
    @T.prim_func
    def main(
        activation: T.Tensor((m, k), "float16"),
        weight: T.Tensor((n, k), "float16"),
        output: T.Tensor((m, n), "float16"),
    ):
        with T.Kernel(T.ceildiv(n, 320), m // 256, threads=512) as (bx, by):
            activation_shared = T.alloc_shared((256, 64), "float16")
            weight_main = T.alloc_shared((256, 64), "float16")
            weight_tail = T.alloc_shared((64, 64), "float16")
            accum_main = T.alloc_fragment((256, 256), "float32")
            accum_tail = T.alloc_fragment((256, 64), "float32")
            output_main = T.alloc_shared((256, 256), "float16")
            output_tail = T.alloc_shared((256, 64), "float16")
            T.clear(accum_main)
            T.clear(accum_tail)
            for ki in T.Pipelined(k // 64, num_stages=2):
                T.copy(activation[by * 256, ki * 64], activation_shared)
                T.copy(weight[bx * 320, ki * 64], weight_main)
                T.copy(weight[bx * 320 + 256, ki * 64], weight_tail)
                T.gemm(
                    activation_shared,
                    weight_main,
                    accum_main,
                    transpose_B=True,
                    policy=GemmWarpPolicy.Square,
                )
                T.gemm(
                    activation_shared,
                    weight_tail,
                    accum_tail,
                    transpose_B=True,
                    policy=GemmWarpPolicy.FullRow,
                )
            T.copy(accum_main, output_main)
            T.sync_threads(7, 512)
            T.copy(output_main, output[by * 256, bx * 320], outer_cache_policy="cache_none")
            T.sync_threads(7, 512)
            T.copy(accum_tail, output_tail)
            T.sync_threads(7, 512)
            T.copy(output_tail, output[by * 256, bx * 320 + 256], outer_cache_policy="cache_none")

    return main
