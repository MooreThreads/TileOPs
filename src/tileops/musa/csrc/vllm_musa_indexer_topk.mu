#include <cstdint>

#include <ATen/ATen.h>
#include <musa_fp16.h>
#include <musa_runtime.h>
#include <torch/library.h>
#include "torch_musa/csrc/core/MUSAGuard.h"
#include "torch_musa/csrc/core/MUSAStream.h"

namespace tileops {
namespace {
constexpr int kThreads = 256;
constexpr int kIndexInt32 = 1;
constexpr int kIndexInt64 = 2;

__device__ __forceinline__ int64_t load_index(const void *ptr, int kind,
                                              int64_t idx) {
  if (kind == kIndexInt32) {
    return static_cast<int64_t>(static_cast<const int32_t *>(ptr)[idx]);
  }
  return static_cast<int64_t>(static_cast<const int64_t *>(ptr)[idx]);
}
template <typename OutT>
__device__ __forceinline__ void fill_all_indices(
    OutT *__restrict__ topk_indices, int64_t topk_stride0,
    int64_t topk_stride1, int64_t row, int64_t row_len, int64_t topk) {
  for (int64_t rank = threadIdx.x; rank < topk; rank += blockDim.x) {
    topk_indices[row * topk_stride0 + rank * topk_stride1] =
        static_cast<OutT>(rank < row_len ? rank : -1);
  }
}

constexpr int kRadixThreads = 512;
constexpr int kRadixWarps = kRadixThreads / 32;
constexpr int kRadixBins = 256;
constexpr int kRadixHistGroups = 4;
constexpr int kRadixCandidates = 4096;
constexpr int kRadixTies = 512;
static_assert(kRadixThreads == 2 * kThreads,
              "two radix threads per sparse_indexer_topk_kernel output owner");

__device__ __forceinline__ uint32_t score_bits(float value) {
  const uint32_t bits = __float_as_uint(value);
  const uint32_t magnitude = bits & 0x7FFFFFFFU;
  if (magnitude > 0x7F800000U) {
    return 0xFF800000U;
  }
  return magnitude == 0U ? 0U : bits;
}

__device__ __forceinline__ uint32_t score_key(uint32_t bits) {
  return (bits & 0x80000000U) ? ~bits : (bits | 0x80000000U);
}

__device__ __forceinline__ uint32_t coarse_score_bin(uint32_t bits) {
  const uint16_t half_bits = __half_as_ushort(__float2half_rn(__uint_as_float(bits)));
  const uint16_t key = (half_bits & 0x8000U)
                           ? static_cast<uint16_t>(~half_bits)
                           : static_cast<uint16_t>(half_bits | 0x8000U);
  return static_cast<uint32_t>(key >> 8);
}

__device__ __forceinline__ uint32_t warp_inclusive_sum(uint32_t lane,
                                                       uint32_t value) {
#pragma unroll
  for (uint32_t offset = 1; offset < 32; offset <<= 1) {
    const uint32_t other = __shfl_up_sync(0xFFFFFFFFU, value, offset);
    if (lane >= offset) {
      value += other;
    }
  }
  return value;
}

struct RadixSelection {
  uint32_t bin;
  uint32_t above;
  uint32_t in_bin;
};

__device__ __forceinline__ void radix_find_bin(
    uint32_t (*__restrict__ hist)[kRadixBins], uint32_t need,
    uint32_t *__restrict__ warp_sums, RadixSelection *__restrict__ selection) {
  const uint32_t tid = threadIdx.x;
  const uint32_t lane = tid & 31U;
  uint32_t count = 0;
  uint32_t inclusive = 0;
  if (tid < kRadixBins) {
#pragma unroll
    for (int group = 0; group < kRadixHistGroups; ++group) {
      count += hist[group][tid];
      hist[group][tid] = 0;
    }
    inclusive = warp_inclusive_sum(lane, count);
    if (lane == 31U) {
      warp_sums[tid >> 5] = inclusive;
    }
  }
  __syncthreads();
  if (tid < kRadixBins) {
    uint32_t total = 0;
    uint32_t before = 0;
#pragma unroll
    for (uint32_t warp = 0; warp < kRadixBins / 32; ++warp) {
      const uint32_t part = warp_sums[warp];
      total += part;
      before += warp < (tid >> 5) ? part : 0U;
    }
    const uint32_t at_or_above = total - (before + inclusive) + count;
    const uint32_t above = at_or_above - count;
    if (at_or_above >= need && above < need) {
      selection->bin = tid;
      selection->above = above;
      selection->in_bin = count;
    }
  }
  __syncthreads();
}

template <typename OutT>
__global__ void sparse_indexer_topk_radix_kernel(
    const float *__restrict__ logits, int64_t logits_stride0,
    int64_t logits_stride1, int64_t columns, const void *__restrict__ row_ends,
    int row_ends_kind, int64_t row_ends_stride, OutT *__restrict__ topk_indices,
    int64_t topk_stride0, int64_t topk_stride1, int64_t rows, int64_t topk) {
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  if (row >= rows) {
    return;
  }

  __shared__ uint32_t hist[kRadixHistGroups][kRadixBins];
  __shared__ uint32_t warp_sums[kRadixWarps];
  __shared__ uint32_t cand_keys[kRadixCandidates];
  __shared__ int32_t cand_pos[kRadixCandidates];
  __shared__ int32_t tie_pos[kRadixTies];
  __shared__ uint32_t thread_counts[kRadixThreads];
  __shared__ uint32_t owner_counts[kThreads];
  __shared__ RadixSelection selection;
  __shared__ uint32_t s_num_cand;
  __shared__ uint32_t s_num_ties;
  __shared__ int64_t s_cutoff;

  const int tid = threadIdx.x;
  int64_t row_len = load_index(row_ends, row_ends_kind, row * row_ends_stride);
  row_len = row_len < 0 ? 0 : (row_len > columns ? columns : row_len);
  if (row_len <= topk) {
    fill_all_indices(topk_indices, topk_stride0, topk_stride1, row, row_len,
                     topk);
    return;
  }

  const float *row_logits = logits + row * logits_stride0;
  const int group = tid / (kRadixThreads / kRadixHistGroups);
  for (int i = tid; i < kRadixHistGroups * kRadixBins; i += kRadixThreads) {
    hist[i / kRadixBins][i % kRadixBins] = 0;
  }
  if (tid == 0) {
    s_num_cand = 0;
    s_num_ties = 0;
    s_cutoff = INT64_MAX;
  }
  __syncthreads();

  for (int64_t pos = tid; pos < row_len; pos += kRadixThreads) {
    const uint32_t bits = score_bits(row_logits[pos * logits_stride1]);
    atomicAdd(&hist[group][coarse_score_bin(bits)], 1U);
  }
  __syncthreads();
  uint32_t need = static_cast<uint32_t>(topk);
  radix_find_bin(hist, need, warp_sums, &selection);
  const uint32_t coarse_bin = selection.bin;
  need -= selection.above;

  uint32_t selected = 0;
  for (int64_t pos = tid; pos < row_len; pos += kRadixThreads) {
    const uint32_t bits = score_bits(row_logits[pos * logits_stride1]);
    const uint32_t bin = coarse_score_bin(bits);
    if (bin > coarse_bin) {
      ++selected;
    } else if (bin == coarse_bin) {
      const uint32_t slot = atomicAdd(&s_num_cand, 1U);
      if (slot < kRadixCandidates) {
        cand_keys[slot] = score_key(bits);
        cand_pos[slot] = static_cast<int32_t>(pos);
      }
    }
  }
  thread_counts[tid] = selected;
  __syncthreads();
  const uint32_t num_cand = s_num_cand;
  const bool staged = num_cand <= static_cast<uint32_t>(kRadixCandidates);

  uint32_t prefix = 0U;
  uint32_t prefix_mask = 0U;
  uint32_t num_ties = 0U;
#pragma unroll 1
  for (int shift = 24; shift >= 0; shift -= 8) {
    if (staged) {
      for (uint32_t i = tid; i < num_cand; i += kRadixThreads) {
        const uint32_t key = cand_keys[i];
        if ((key & prefix_mask) == prefix) {
          atomicAdd(&hist[group][(key >> shift) & 0xFFU], 1U);
        }
      }
    } else {
      for (int64_t pos = tid; pos < row_len; pos += kRadixThreads) {
        const uint32_t bits = score_bits(row_logits[pos * logits_stride1]);
        const uint32_t key = score_key(bits);
        if (coarse_score_bin(bits) == coarse_bin &&
            (key & prefix_mask) == prefix) {
          atomicAdd(&hist[group][(key >> shift) & 0xFFU], 1U);
        }
      }
    }
    __syncthreads();
    radix_find_bin(hist, need, warp_sums, &selection);
    prefix |= selection.bin << shift;
    prefix_mask |= 0xFFU << shift;
    need -= selection.above;
    num_ties = selection.in_bin;
  }
  const uint32_t threshold = prefix;
  const uint32_t ties_needed = need;

  if (ties_needed < num_ties) {
    if (staged && num_ties <= static_cast<uint32_t>(kRadixTies)) {
      for (uint32_t i = tid; i < num_cand; i += kRadixThreads) {
        if (cand_keys[i] == threshold) {
          tie_pos[atomicAdd(&s_num_ties, 1U)] = cand_pos[i];
        }
      }
      __syncthreads();
      for (uint32_t i = tid; i < num_ties; i += kRadixThreads) {
        const int32_t pos = tie_pos[i];
        uint32_t rank = 0;
        for (uint32_t j = 0; j < num_ties; ++j) {
          rank += tie_pos[j] < pos ? 1U : 0U;
        }
        if (rank + 1 == ties_needed) {
          s_cutoff = pos;
        }
      }
    } else if (tid == 0) {
      uint32_t remaining = ties_needed;
      int64_t cutoff = -1;
      for (int64_t pos = 0; pos < row_len && remaining > 0; ++pos) {
        if (score_key(score_bits(row_logits[pos * logits_stride1])) ==
            threshold) {
          cutoff = pos;
          --remaining;
        }
      }
      s_cutoff = cutoff;
    }
    __syncthreads();
  }
  const int64_t cutoff = s_cutoff;

  if (!staged) {
    for (int64_t pos = tid; pos < row_len; pos += kRadixThreads) {
      const uint32_t bits = score_bits(row_logits[pos * logits_stride1]);
      const uint32_t key = score_key(bits);
      if (coarse_score_bin(bits) == coarse_bin &&
          (key > threshold || (key == threshold && pos <= cutoff))) {
        ++selected;
      }
    }
    thread_counts[tid] = selected;
  }
  __syncthreads();
  if (tid < kThreads) {
    owner_counts[tid] = thread_counts[tid] + thread_counts[tid + kThreads];
  }
  __syncthreads();
  if (staged) {
    for (uint32_t i = tid; i < num_cand; i += kRadixThreads) {
      const uint32_t key = cand_keys[i];
      const int64_t pos = cand_pos[i];
      if (key > threshold || (key == threshold && pos <= cutoff)) {
        atomicAdd(&owner_counts[pos % kThreads], 1U);
      }
    }
    __syncthreads();
  }

  const uint32_t lane = static_cast<uint32_t>(tid) & 31U;
  uint32_t owned = 0;
  uint32_t inclusive = 0;
  if (tid < kThreads) {
    owned = owner_counts[tid];
    inclusive = warp_inclusive_sum(lane, owned);
    if (lane == 31U) {
      warp_sums[tid >> 5] = inclusive;
    }
  }
  __syncthreads();
  if (tid >= kThreads) {
    return;
  }
  uint32_t before = 0;
  for (int warp = 0; warp < (tid >> 5); ++warp) {
    before += warp_sums[warp];
  }
  int64_t slot = static_cast<int64_t>(before + inclusive - owned);
  for (int64_t pos = tid; pos < row_len; pos += kThreads) {
    const uint32_t key = score_key(score_bits(row_logits[pos * logits_stride1]));
    if (key > threshold || (key == threshold && pos <= cutoff)) {
      if (slot < topk) {
        topk_indices[row * topk_stride0 + slot * topk_stride1] =
            static_cast<OutT>(pos);
      }
      ++slot;
    }
  }
}
}  // namespace

void vllm_musa_indexer_topk(const at::Tensor& logits, const at::Tensor& lengths,
                            at::Tensor output, int64_t topk) {
  const c10::musa::OptionalMUSAGuard guard(logits.device());
  const musaStream_t stream = c10::musa::getCurrentMUSAStream();
  const int index_type = lengths.scalar_type() == at::kInt ? kIndexInt32 : kIndexInt64;
  sparse_indexer_topk_radix_kernel<int32_t><<<logits.size(0), kRadixThreads, 0, stream>>>(
      logits.const_data_ptr<float>(), logits.stride(0), logits.stride(1), logits.size(1),
      lengths.const_data_ptr(), index_type, lengths.stride(0),
      output.mutable_data_ptr<int32_t>(), output.stride(0), output.stride(1),
      logits.size(0), topk);
  const auto error = musaGetLastError();
  TORCH_CHECK(error == musaSuccess, "vLLM MUSA indexer Top-K: ", musaGetErrorString(error));
}

TORCH_LIBRARY_FRAGMENT(tileops_vllm_musa, library) {
  library.def("indexer_topk(Tensor logits, Tensor lengths, Tensor(a!) output, int topk) -> ()");
}

TORCH_LIBRARY_IMPL(tileops_vllm_musa, PrivateUse1, library) {
  library.impl("indexer_topk", &vllm_musa_indexer_topk);
}
}
