#pragma once

namespace tileops {

__device__ __forceinline__ float approx_exp2(float x) { return exp2f(x); }

__device__ __forceinline__ float approx_tanh(float x) { return tanhf(x); }

__device__ __forceinline__ float approx_rcp(float x) { return 1.0f / x; }

template <bool Silu>
__device__ __forceinline__ float rms_gate(float x) {
  if (x < -80.0f) {
    double wide = x;
    double tail = exp(wide);
    return static_cast<float>((Silu ? wide * tail : tail) / (1.0 + tail));
  }
  float tail = expf(-fabsf(x));
  float sigmoid = (x >= 0.0f ? 1.0f : tail) / (1.0f + tail);
  return Silu ? x * sigmoid : sigmoid;
}

}  // namespace tileops
