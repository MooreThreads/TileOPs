"""Page task mapping and cache copies from vLLM v0.34.0 csrc/cache_kernels.cu."""

from math import prod

import triton
import triton.language as tl


@triton.jit
def _gather_pages(
    cache,
    output,
    block_table,
    cu_seqlens,
    starts,
    scale,
    requests: tl.constexpr,
    tokens: tl.constexpr,
    page_size: tl.constexpr,
    entry_size: tl.constexpr,
    table_stride: tl.constexpr,
    cache_block_stride: tl.constexpr,
    cache_entry_stride: tl.constexpr,
    out_entry_stride: tl.constexpr,
    block: tl.constexpr,
):
    relative_page = tl.program_id(0)
    request = 0
    source = 0
    length = 0
    out_begin = 0
    first = 0
    found = False
    while (request < requests) & ~found:
        out_begin = tl.minimum(tl.load(cu_seqlens + request), tokens)
        out_end = tl.minimum(tl.load(cu_seqlens + request + 1), tokens)
        if starts is not None:
            source = tl.load(starts + request)
        length = tl.maximum(out_end - out_begin, 0)
        first = source // page_size
        pages = tl.cdiv(source + length, page_size) - first
        found = relative_page < pages
        relative_page -= tl.where(found, 0, pages)
        request += tl.where(found, 0, 1)

    if found:
        logical = first + relative_page
        page_start = logical * page_size
        begin = tl.maximum(page_start, source)
        end = tl.minimum(page_start + page_size, source + length)
        physical = tl.load(block_table + request * table_stride + logical).to(tl.int64)
        for chunk in range(tl.cdiv((end - begin) * entry_size, block)):
            item = chunk * block + tl.arange(0, block)
            position, column = begin + item // entry_size, item % entry_size
            source_offset = (
                physical * cache_block_stride + (position - page_start) * cache_entry_stride
            )
            target_offset = (out_begin.to(tl.int64) + position - source) * out_entry_stride
            value = tl.load(cache + source_offset + column, position < end)
            if scale is not None:
                value = value.to(tl.float32) * tl.load(scale)
            tl.store(output + target_offset + column, value, position < end)


def _gather(cache, output, block_table, cu_seqlens, starts, scale, tokens, requests):
    page_size = cache.shape[1]
    if tokens:
        _gather_pages[(triton.cdiv(tokens, page_size) + 2 * requests,)](
            cache,
            output,
            block_table,
            cu_seqlens,
            starts,
            scale,
            requests,
            tokens,
            page_size,
            prod(cache.shape[2:]),
            block_table.stride(0),
            cache.stride(0),
            cache.stride(1),
            output.stride(0),
            256,
        )


def gather_and_maybe_dequant_cache(
    cache, output, block_table, cu_seqlens, token_to_seq, tokens, dtype, scale, starts=None
):
    _gather(
        cache,
        output,
        block_table,
        cu_seqlens,
        starts,
        scale if dtype != "auto" else None,
        tokens,
        cu_seqlens.numel() - 1,
    )


def cp_gather_cache(cache, output, block_table, cu_seqlens, requests, starts=None):
    _gather(cache, output, block_table, cu_seqlens, starts, None, output.shape[0], requests)
