#pragma once

namespace tileops {
using mla_global_u16 = unsigned short __attribute__((address_space(1)));
using mla_packet4 = unsigned __attribute__((ext_vector_type(4)));
using mla_packet8 = unsigned __attribute__((ext_vector_type(8)));

extern "C" __device__ void mla_lsu_store4(mla_packet4, mla_global_u16*, int, int, int)
    asm("llvm.musa.lsu.st.2d.v4i32.i16");
extern "C" __device__ void mla_lsu_store8(mla_packet8, mla_global_u16*, int, int, int)
    asm("llvm.musa.lsu.st.2d.v8i32.i16");

__device__ __forceinline__ void mla_store4(void* dst, const void* packet) {
    const auto* elements = static_cast<const unsigned short*>(packet);
    mla_packet4 bits = {elements[0], elements[1], elements[2], elements[3]};
    auto* global_dst = reinterpret_cast<mla_global_u16*>(reinterpret_cast<unsigned long long>(dst));
    mla_lsu_store4(bits, global_dst, 2, 4, 16);
}

__device__ __forceinline__ void mla_store8(void* dst, const void* packet) {
    const auto* elements = static_cast<const unsigned short*>(packet);
    mla_packet8 bits = {elements[0], elements[1], elements[2], elements[3],
                        elements[4], elements[5], elements[6], elements[7]};
    auto* global_dst = reinterpret_cast<mla_global_u16*>(reinterpret_cast<unsigned long long>(dst));
    mla_lsu_store8(bits, global_dst, 2, 8, 16);
}
}
