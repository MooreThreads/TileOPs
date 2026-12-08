#pragma once

#include <musa_bf16.h>

namespace tileops {

using fp8_store_address = unsigned short __attribute__((address_space(1)));
using fp8_store_payload = unsigned __attribute__((ext_vector_type(16)));

extern "C" __device__ void fp8_lsu_st_2d(
    fp8_store_payload, fp8_store_address*, int, int, int)
    asm("llvm.musa.lsu.st.2d.v16i32.i16");

__device__ __forceinline__ unsigned fp8_bf16_bits(float value) {
    return __bfloat16_as_ushort(__float2bfloat16_rn(value));
}

__device__ __forceinline__ void fp8_store_bf16_16(
    void* addr, float alpha,
    float v0, float v1, float v2, float v3, float v4, float v5, float v6, float v7,
    float v8, float v9, float v10, float v11, float v12, float v13, float v14, float v15) {
    fp8_store_payload packet = {
        fp8_bf16_bits(v0 * alpha), fp8_bf16_bits(v1 * alpha),
        fp8_bf16_bits(v2 * alpha), fp8_bf16_bits(v3 * alpha),
        fp8_bf16_bits(v4 * alpha), fp8_bf16_bits(v5 * alpha),
        fp8_bf16_bits(v6 * alpha), fp8_bf16_bits(v7 * alpha),
        fp8_bf16_bits(v8 * alpha), fp8_bf16_bits(v9 * alpha),
        fp8_bf16_bits(v10 * alpha), fp8_bf16_bits(v11 * alpha),
        fp8_bf16_bits(v12 * alpha), fp8_bf16_bits(v13 * alpha),
        fp8_bf16_bits(v14 * alpha), fp8_bf16_bits(v15 * alpha),
    };
    auto* gmem = reinterpret_cast<fp8_store_address*>(reinterpret_cast<unsigned long long>(addr));
    fp8_lsu_st_2d(packet, gmem, 2, 16, 16);
}

}
