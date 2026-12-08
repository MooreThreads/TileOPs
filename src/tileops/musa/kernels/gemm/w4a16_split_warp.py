import tilelang
import tilelang.language as T


def w4a16_split_warp(n: int, k: int, dtype: str, splits: int = 8):
    groups_per_split, remainder = divmod(k // 128, splits)

    @tilelang.jit(
        out_idx=[-1],
        pass_configs={"tl.disable_warp_specialized": True},
        compile_flags=["-O3", "-DENABLE_BF16"],
    )
    def build():
        @T.prim_func
        def main(
            a: T.Tensor((1, k), dtype),
            packed: T.Tensor((n, k // 8), "uint32"),
            scale: T.Tensor((n, k // 128), dtype),
            zero: T.Tensor((n, k // 128), "uint8"),
            partial: T.Tensor((n, splits), "float32"),
        ):
            with T.Kernel(T.ceildiv(n, 16), splits, threads=128) as (block, part):
                thread = T.get_thread_binding()
                lane = thread % 32
                warp = thread // 32
                word = lane % 16
                half = lane // 16
                row = block * 16 + warp * 4
                acc = T.alloc_local((4,), "float32")
                words = T.alloc_local((4,), "uint32")
                factors = T.alloc_local((4,), "float32")
                offsets = T.alloc_local((4,), "float32")
                for r in T.unroll(4):
                    acc[r] = 0
                start = part * groups_per_split + (T.min(part, remainder) if remainder else 0)
                count = groups_per_split + (T.cast(part < remainder, "int32") if remainder else 0)
                for group_offset in T.serial(count):
                    group = start + group_offset
                    for r in T.unroll(4):
                        if row + r < n:
                            words[r] = packed[row + r, group * 16 + word]
                            factors[r] = T.cast(scale[row + r, group], "float32")
                            offsets[r] = T.cast(zero[row + r, group], "float32")
                    for pair in T.unroll(4):
                        index = group * 128 + 2 * (16 * (word % 4) + 4 * pair + word // 4) + half
                        activation = T.cast(a[0, index], "float32")
                        for r in T.unroll(4):
                            if row + r < n:
                                quant = T.cast(
                                    (words[r] >> (4 * pair + 16 * half)) & T.uint32(15), "float32"
                                )
                                weight = T.cast((quant - offsets[r]) * factors[r], dtype)
                                acc[r] += T.cast(weight, "float32") * activation
                for shift in T.serial(5):
                    for r in T.unroll(4):
                        acc[r] += T.shfl_down(acc[r], 1 << shift, width=32)
                if lane == 0:
                    for r in T.unroll(4):
                        if row + r < n:
                            partial[row + r, part] = acc[r]

        return main

    return build


def w4a16_split_warp_reduce(n: int, dtype: str, splits: int = 8):
    @tilelang.jit(out_idx=[-1], compile_flags=["-O3", "-DENABLE_BF16"])
    def build():
        @T.prim_func
        def main(partial: T.Tensor((n, splits), "float32"), out: T.Tensor((1, n), dtype)):
            with T.Kernel(T.ceildiv(n, 128), threads=128) as block:
                for index in T.Parallel(128):
                    row = block * 128 + index
                    if row < n:
                        value = T.alloc_var("float32", init=0)
                        for part in T.serial(splits):
                            value += partial[row, part]
                        out[0, row] = T.cast(value, dtype)

        return main

    return build
