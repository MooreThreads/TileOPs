import tilelang
import tilelang.language as T


def w4a16_dequant(n: int, k: int, dtype: str):
    if (
        dtype == "float16"
        and k % 128 == 0
        and n * k >= 32 * 1024 * 1024
        and (n * (k // 128)) % 64 == 0
    ):
        return _w4a16_dequant_tiled(n, k)
    tile = 4096 if n * k >= 32 * 1024 * 1024 else 2048

    @tilelang.jit(
        out_idx=[-1],
        pass_configs={"tl.disable_warp_specialized": True},
        compile_flags=["-O3"],
    )
    def build():
        @T.prim_func
        def main(
            packed: T.Tensor((n, k // 8), "uint32"),
            scale: T.Tensor((n, k // 128), dtype),
            zero: T.Tensor((n, k // 128), "uint8"),
            out: T.Tensor((n, k), dtype),
        ):
            with T.Kernel(T.ceildiv(n * k, tile), threads=256) as block:
                for local in T.Parallel(tile):
                    index = block * tile + local
                    if index < n * k:
                        row = index // k
                        col = index % k
                        group = col // 128
                        within = col % 128
                        byte = within // 2
                        word = byte % 4 * 4 + byte // 16
                        shift = 4 * (byte % 16 // 4) + 16 * (within % 2)
                        bits = packed[row, group * 16 + word]
                        quant = T.cast((bits >> shift) & T.uint32(15), "float32")
                        value = (quant - T.cast(zero[row, group], "float32")) * T.cast(
                            scale[row, group], "float32"
                        )
                        out[row, col] = T.cast(value, dtype)

        return main

    return build


def _w4a16_dequant_tiled(n: int, k: int):
    """Stage packed groups once and stream each expanded tile through TMA."""
    groups = n * (k // 128)
    tile_groups = 64

    @tilelang.jit(
        out_idx=[-1],
        target="musa",
        pass_configs={"tl.disable_warp_specialized": True},
        compile_flags=["-O3"],
    )
    def build():
        @T.prim_func
        def main(
            packed: T.Tensor((n, k // 8), "uint32"),
            scale: T.Tensor((n, k // 128), "float16"),
            zero: T.Tensor((n, k // 128), "uint8"),
            out: T.Tensor((n, k), "float16"),
        ):
            packed_groups = T.decl_buffer((groups, 16), "uint32", data=packed.data)
            scale_groups = T.decl_buffer((groups,), "float16", data=scale.data)
            zero_groups = T.decl_buffer((groups,), "uint8", data=zero.data)
            out_groups = T.decl_buffer((groups, 64), "uint32", data=out.data)
            with T.Kernel(T.ceildiv(groups, tile_groups), threads=256) as block:
                words = T.alloc_shared((tile_groups, 16), "uint32")
                factors = T.alloc_shared((tile_groups,), "float16")
                offsets = T.alloc_shared((tile_groups,), "uint8")
                values = T.alloc_shared((tile_groups, 64), "uint32")
                T.copy(
                    packed_groups[block * tile_groups, 0],
                    words,
                    prefer_instruction="tma",
                    outer_cache_policy="cache_persist",
                )
                T.copy(scale_groups[block * tile_groups], factors)
                T.copy(zero_groups[block * tile_groups], offsets)
                for group, pair in T.Parallel(tile_groups, 64):
                    word = pair % 4 * 4 + pair // 16
                    shift = 4 * (pair // 4 % 4)
                    # 0x6400 encodes 1024 in FP16: OR in each nibble to
                    # form 1024 + q in both halves with one packed mask.
                    quant = T.reinterpret(
                        ((words[group, word] >> shift) & T.uint32(0x000F000F))
                        | T.uint32(0x64006400),
                        "float16x2",
                    )
                    # q - zero is an exact integer in FP16 (zero is uint8).
                    # The half2 product rounds once, as does the FP32 product
                    # followed by the original FP16 cast.
                    offset = T.cast(1024.0 + T.cast(offsets[group], "float32"), "float16x2")
                    factor = T.cast(factors[group], "float16x2")
                    values[group, pair] = T.reinterpret((quant - offset) * factor, "uint32")
                T.copy(
                    values, out_groups[block * tile_groups, 0], outer_cache_policy="cache_normal"
                )

        return main

    return build
