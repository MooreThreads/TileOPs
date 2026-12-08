
#include <musa_fp16.h>
namespace tileops {
__device__ __forceinline__ unsigned w4_decode_pair(unsigned word, unsigned short scale_bits, unsigned zero, unsigned shift) {
  const unsigned bits = ((word >> shift) & 0x000f000fu) | 0x64006400u;
  const __half q0 = __ushort_as_half(static_cast<unsigned short>(bits));
  const __half q1 = __ushort_as_half(static_cast<unsigned short>(bits >> 16));
  const __half z = __ushort_as_half(static_cast<unsigned short>(0x6400u + zero));
  const __half scale = __ushort_as_half(scale_bits);
  const __half2 result = __hmul2(__hsub2(__halves2half2(q0, q1), __halves2half2(z, z)), __halves2half2(scale, scale));
  return static_cast<unsigned>(__half_as_ushort(__low2half(result))) |
         (static_cast<unsigned>(__half_as_ushort(__high2half(result))) << 16);
}
}
