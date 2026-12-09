#pragma once

namespace tileops {

// Copy a held 16-byte vector to global memory on MUSA.
__device__ __forceinline__ void store16(void* dst, const void* src) {
  __builtin_memcpy(dst, src, 16);
}

}  // namespace tileops
