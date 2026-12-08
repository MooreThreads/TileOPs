"""Materialize bounded groups of live MLA pages for MUSA SQMMA."""

import functools

import tilelang
import tilelang.language as T


@functools.lru_cache(maxsize=32)
def decode_fp8_pages(width):
    @tilelang.jit(out_idx=[], target="musa")
    def build():
        batch = T.dynamic("batch")
        pages = T.dynamic("pages")
        rows = 8

        @T.prim_func
        def main(
            cache: T.Tensor((pages, 64, 576), "float8_e4m3fn"),
            table: T.Tensor((batch, width), "int32"),
            lengths: T.Tensor((batch,), "int32"),
            decoded: T.Tensor((batch * width, 64, 576), "bfloat16"),
        ):
            with T.Kernel(width * (64 // rows), batch, threads=128) as (tile, request):
                page = tile // (64 // rows)
                first_row = tile % (64 // rows) * rows
                length = lengths[request]
                if page * 64 < length:
                    physical = table[request, page]
                    for row, channel in T.Parallel(rows, 576):
                        source_row = first_row + row
                        decoded[request * width + page, source_row, channel] = T.if_then_else(
                            page * 64 + source_row < length,
                            T.cast(cache[physical, source_row, channel], "bfloat16"),
                            T.bfloat16(0),
                        )

        return main

    return build()
