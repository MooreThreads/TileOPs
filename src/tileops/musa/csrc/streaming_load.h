#pragma once

#include <cstdint>

namespace tileops {

__device__ __forceinline__ void load16_nc_evict_first(void* dst, const void* src) {
  __builtin_memcpy(dst, src, 16);
}

__device__ __forceinline__ void load16_evict_first(void* dst, const void* src) {
  __builtin_memcpy(dst, src, 16);
}

template <typename T>
__device__ __forceinline__ T load_evict_first(const T* src) {
  return *src;
}

template <typename T>
__device__ __forceinline__ T load_evict_last(const T* src) {
  return *src;
}

__device__ __forceinline__ float load_f32_evict_last(const float* src) {
  return *src;
}

__device__ __forceinline__ void load16_evict_last(void* dst, const void* src) {
  __builtin_memcpy(dst, src, 16);
}

// Match the shared helper: a false predicate zeroes dst without reading src.
__device__ __forceinline__ void load16_evict_last_if(void* dst, const void* src,
                                                   bool pred) {
  if (pred) {
    __builtin_memcpy(dst, src, 16);
  } else {
    __builtin_memset(dst, 0, 16);
  }
}

__device__ __forceinline__ void cp_async16_evict_last(void* dst,
                                                      const void* src) {
  __builtin_memcpy(dst, src, 16);
}

__device__ __forceinline__ void load16(void* dst, const void* src) {
  __builtin_memcpy(dst, src, 16);
}

__device__ __forceinline__ void prefetch_l2(const void* src) {}

}
