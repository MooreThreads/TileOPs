#include <tl_templates/musa/common/value_vector.h>
#include <tl_templates/musa/mp31/cvt.h>

namespace tileops {
__device__ __forceinline__ unsigned long long w4a8_decode_quad(
    unsigned low, unsigned high, float scale) {
#if defined(__MUSA_ARCH__) && __MUSA_ARCH__ >= 310
  auto dequantize = [scale](unsigned bits) {
    return (static_cast<int>(bits ^ 8u) - 8) * scale;
  };
  const tl::native_vector<float, 4> decoded = {
      dequantize(low & 15u), dequantize(low >> 4),
      dequantize(high & 15u), dequantize(high >> 4)};
  const auto rounded = tl::bit_cast<unsigned>(__musa_f2e4m3_rn_bst4(decoded));
  return tl::fp8_to_fp16<1, unsigned long long>(rounded);
#else
  __builtin_unreachable();
#endif
}
}
