
#include <musa_fp16.h>

namespace tileops {
using store_payload = unsigned __attribute__((ext_vector_type(16)));
using half_lanes = unsigned short __attribute__((ext_vector_type(16)));
using global_half = unsigned short __attribute__((address_space(1)));

extern "C" __device__ void store_strided_half(store_payload, global_half*, int, int, int)
    asm("llvm.musa.lsu.st.2d.v16i32.i16");

__device__ __forceinline__ void store_wgrad_row(void* dst, const float* items) {
    half_lanes narrow;
    #pragma unroll
    for (int beat = 0; beat < 16; ++beat) {
        narrow[beat] = __half_as_ushort(__float2half_rn(items[beat]));
    }
    auto padded = __builtin_shufflevector(narrow, narrow,
        0, -1, 1, -1, 2, -1, 3, -1, 4, -1, 5, -1, 6, -1, 7, -1,
        8, -1, 9, -1, 10, -1, 11, -1, 12, -1, 13, -1, 14, -1, 15, -1);
    auto* global_dst = reinterpret_cast<global_half*>(reinterpret_cast<unsigned long long>(dst));
    store_strided_half(__builtin_bit_cast(store_payload, padded), global_dst, 2, 16, 16);
}
}
