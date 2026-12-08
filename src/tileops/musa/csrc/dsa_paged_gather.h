#pragma once

#include <tl_templates/musa/common/value_vector.h>
#include <tl_templates/musa/mp31/cvt.h>

namespace tileops {
using DsaPackedWords = tl::native_vector<unsigned, 4>;
using DsaBf16Quad = tl::native_vector<tl::local_bfloat16_t, 4>;
using DsaBf16Pack = tl::native_vector<tl::local_bfloat16_t, 8>;

__device__ __forceinline__ DsaBf16Quad dsa_paged_dequantize(unsigned codes, float scale) {
#if defined(__MUSA_ARCH__)
    using HalfQuad = tl::native_vector<tl::local_half_t, 4>;
    using FloatQuad = tl::native_vector<float, 4>;
    const auto half_values = tl::fp8_to_fp16<1, HalfQuad>(codes);
    return __builtin_convertvector(__builtin_convertvector(half_values, FloatQuad) * scale,
                                   DsaBf16Quad);
#else
    __builtin_unreachable();
#endif
}

__device__ __forceinline__ unsigned char* dsa_paged_cache_address(const unsigned char* cache) {
    return const_cast<unsigned char*>(cache);
}

template <bool StageValue = false>
__device__ __forceinline__ void dsa_paged_gather_row_packs_impl(
    const unsigned char* cache, int row, unsigned col, void* low, void* high,
    const void* next_low, void* rope, void* value_first, void* value_second) {
    auto* first_low = static_cast<unsigned char*>(low);
    auto* first_high = static_cast<unsigned char*>(high);
    const auto stride = static_cast<const unsigned char*>(next_low) - first_low;
    DsaBf16Pack* value[2] = {
        static_cast<DsaBf16Pack*>(value_first), static_cast<DsaBf16Pack*>(value_second)};
    if (row >= 0) {
        const auto* src = cache + unsigned(row) * 656u;
        DsaPackedWords raw[4];
        #pragma unroll
        for (int group = 0; group < 4; ++group) {
            raw[group] = *reinterpret_cast<const DsaPackedWords*>(src + col + group * 128);
        }
        auto scales = *reinterpret_cast<const DsaPackedWords*>(src + 512);
        auto rope_bits = *reinterpret_cast<const DsaPackedWords*>(src + 528 + col);
        asm volatile("" : "+R"(raw[0]), "+R"(raw[1]), "+R"(raw[2]), "+R"(raw[3]),
                     "+R"(scales), "+R"(rope_bits));
        *static_cast<DsaPackedWords*>(rope) = rope_bits;
        #pragma unroll
        for (int group = 0; group < 4; ++group) {
            DsaBf16Quad decoded[4];
            const float group_scale = tl::bit_cast<float>(scales[group]);
            #pragma unroll
            for (int word = 0; word < 4; ++word) {
                decoded[word] = dsa_paged_dequantize(raw[group][word], group_scale);
            }
            const auto packed_low = __builtin_shufflevector(decoded[0], decoded[1], 0, 1, 2, 3, 4, 5, 6, 7);
            const auto packed_high = __builtin_shufflevector(decoded[2], decoded[3], 0, 1, 2, 3, 4, 5, 6, 7);
            *reinterpret_cast<DsaBf16Pack*>(first_low + group * stride) = packed_low;
            *reinterpret_cast<DsaBf16Pack*>(first_high + group * stride) = packed_high;
            if constexpr (StageValue) {
                if (group < 2) {
                    value[group][0] = packed_low;
                    value[group][1] = packed_high;
                }
            }
        }
    } else {
        *static_cast<DsaPackedWords*>(rope) = DsaPackedWords{};
        #pragma unroll
        for (int group = 0; group < 4; ++group) {
            *reinterpret_cast<DsaBf16Pack*>(first_low + group * stride) = DsaBf16Pack{};
            *reinterpret_cast<DsaBf16Pack*>(first_high + group * stride) = DsaBf16Pack{};
        }
        if constexpr (StageValue) {
            value[0][0] = value[0][1] = value[1][0] = value[1][1] = DsaBf16Pack{};
        }
    }
}

__device__ __forceinline__ void dsa_paged_gather_row_packs(
    const unsigned char* cache, int row, unsigned col, void* low, void* high,
    const void* next_low, void* rope) {
    dsa_paged_gather_row_packs_impl(cache, row, col, low, high, next_low, rope, nullptr, nullptr);
}

__device__ __forceinline__ void dsa_paged_gather_and_stage_value(
    const unsigned char* cache, int row, unsigned col, void* low, void* high,
    const void* next_low, void* rope, void* value_first, void* value_second) {
    dsa_paged_gather_row_packs_impl<true>(
        cache, row, col, low, high, next_low, rope, value_first, value_second);
}

__device__ __forceinline__ void dsa_paged_stage_right(void* latent) {
    auto* storage = static_cast<uint4*>(latent);
    const unsigned lane = threadIdx.x;
    #pragma unroll
    for (unsigned step = 0; step < 4; ++step) {
        const unsigned source_row = step * 16 + (lane >> 5);
        const unsigned source_panel = 2 + ((lane & 31) >> 4);
        const unsigned source_pack = (lane & 15) ^ (source_row & 15);
        const unsigned target_row = step * 8 + (lane >> 6);
        const unsigned target_panel = (lane & 31) >> 3;
        const unsigned target_pack =
            (((lane & 63) >> 5) * 4 + ((lane & 7) >> 1)) ^ (target_row & 7);
        storage[target_panel * 512 + target_row * 16 + target_pack * 2 + (lane & 1)] =
            storage[source_panel * 1024 + source_row * 16 + source_pack];
    }
}
}
