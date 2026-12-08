import tilelang
import tilelang.language as T

DECODE_TILE_COLS = 16
DECODE_GROUP = 128
DECODE_SPLITS = 8


@tilelang.jit(
    out_idx=[-1],
    target="musa",
    pass_configs={"tl.disable_warp_specialized": True},
    compile_flags=["-O3"],
)
def split_pair(n, k):
    cols, group_size, splits = DECODE_TILE_COLS, DECODE_GROUP, DECODE_SPLITS
    groups = k // group_size
    assert n % cols == k % group_size == groups % splits == 0
    span = groups // splits
    words_per_group = group_size // 8

    @T.prim_func
    def w4a16_split_pair(
        a: T.Tensor((1, k), "float16"),
        packed: T.Tensor((n, k // 8), "uint32"),
        scale: T.Tensor((n, groups), "float16"),
        zero: T.Tensor((n, groups), "uint8"),
        partial: T.Tensor((n, splits), "float32"),
    ):
        apairs = T.decl_buffer((k // 2,), "uint32", data=a.data)
        with T.Kernel(n // cols, splits, threads=128) as (tile, part):
            thread = T.get_thread_binding()
            word = thread % words_per_group
            col = tile * cols + thread // words_per_group * 2
            acc = T.alloc_local((2, 2), "float32")
            bits = T.alloc_local((2,), "uint32")
            factor = T.alloc_local((2,), "uint32")
            offset = T.alloc_local((2,), "uint32")
            T.clear(acc)
            for step in T.serial(span):
                group = part * span + step
                for subcol in T.unroll(2):
                    bits[subcol] = packed[col + subcol, group * words_per_group + word]
                    factor[subcol] = T.cast(
                        T.reinterpret(scale[col + subcol, group], "uint16"), "uint32"
                    ) * T.uint32(0x10001)
                    offset[subcol] = (
                        T.uint32(0x6400) + T.cast(zero[col + subcol, group], "uint32")
                    ) * T.uint32(0x10001)
                for pair in T.unroll(4):
                    position = group * (group_size // 2) + word % 4 * 16 + pair * 4 + word // 4
                    activation = apairs[position]
                    low = T.cast(T.reinterpret(T.cast(activation, "uint16"), "float16"), "float32")
                    high = T.cast(
                        T.reinterpret(T.cast(activation >> 16, "uint16"), "float16"), "float32"
                    )
                    for subcol in T.unroll(2):
                        quant = ((bits[subcol] >> (4 * pair)) & T.uint32(0x000F000F)) | T.uint32(
                            0x64006400
                        )
                        value = (
                            T.reinterpret(quant, "float16x2")
                            - T.reinterpret(offset[subcol], "float16x2")
                        ) * T.reinterpret(factor[subcol], "float16x2")
                        coded = T.reinterpret(value, "uint32")
                        weight_low = T.cast(
                            T.reinterpret(T.cast(coded, "uint16"), "float16"), "float32"
                        )
                        weight_high = T.cast(
                            T.reinterpret(T.cast(coded >> 16, "uint16"), "float16"), "float32"
                        )
                        acc[subcol, 0] += weight_low * low
                        acc[subcol, 1] += weight_high * high
            for subcol in T.unroll(2):
                value = T.alloc_var("float32", init=acc[subcol, 0] + acc[subcol, 1])
                for shift in T.unroll(4):
                    value += T.shfl_down(value, 1 << shift, width=words_per_group)
                if word == 0:
                    partial[col + subcol, part] = value

    return w4a16_split_pair
