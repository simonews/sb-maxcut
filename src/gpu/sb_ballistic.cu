// G6 launches. Same grid and INT64 reduction as dSB, no host work in a step.
#include <cuda_runtime.h>

#include "gpu/check.hpp"
#include "gpu/sb_ballistic.hpp"

namespace sbmc::gpu::detail {
namespace {

constexpr unsigned kFullMask = 0xffffffffu;

__device__ long long warp_sum(long long value) {
  for (int offset = 16; offset > 0; offset /= 2) {
    value += __shfl_down_sync(kFullMask, value, offset);
  }
  return value;
}

// Sum of `value` over the kSbFp32Threads threads of the block, valid in thread 0. Every thread of
// the block must call it; it ends with __syncthreads, so that `partial` can be used again.
__device__ long long block_sum(long long value, long long* partial) {
  const int lane = static_cast<int>(threadIdx.x % 32);
  const int warp = static_cast<int>(threadIdx.x / 32);
  value = warp_sum(value);
  if (lane == 0) {
    partial[warp] = value;
  }
  __syncthreads();
  long long total = 0;
  if (warp == 0) {
    total = lane < kSbFp32Threads / 32 ? partial[lane] : 0;
    total = warp_sum(total);
  }
  __syncthreads();
  return total;
}

template <class S>
__global__ void bsb_init(SbDevice<S, float> d, std::uint64_t seed, std::int64_t first_replica) {
  const std::int64_t total = d.n_pad * d.replicas;
  const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
  const std::int64_t start = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  for (std::int64_t e = start; e < total; e += stride) {
    bsb_init_element(d, e, seed, first_replica);
  }
  for (std::int64_t r = start; r < d.replicas; r += stride) {
    sb_fp32_init_replica(d, r);
  }
}

template <class S>
__global__ void bsb_balance(SbDevice<S, float> d, int m, bool final_evaluation) {
  const std::int64_t r = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (r < d.replicas) {
    sb_fp32_balance_replica(d, r, m, final_evaluation);
  }
}

template <class S>
__global__ void bsb_signs(SbDevice<S, float> d) {
  const auto first = static_cast<std::int64_t>(blockIdx.x) * kSbFp32RowsPerBlock;
  for (std::int64_t r = blockIdx.y; r < d.replicas; r += gridDim.y) {
    for (auto i = first + threadIdx.x; i < first + kSbFp32RowsPerBlock && i < d.n;
         i += kSbFp32Threads) {
      const auto e = i + r * d.n_pad;
      bsb_sign_element(d, e);
    }
  }
}

template <class S>
__global__ void bsb_energy(SbDevice<S, float> d) {
  __shared__ long long partial[kSbFp32Threads / 32];
  const auto first = static_cast<std::int64_t>(blockIdx.x) * kSbFp32RowsPerBlock;
  for (std::int64_t r = blockIdx.y; r < d.replicas; r += gridDim.y) {
    long long sum = 0;
    for (auto i = first + threadIdx.x; i < first + kSbFp32RowsPerBlock && i < d.n;
         i += kSbFp32Threads) {
      const auto e = i + r * d.n_pad;
      sum += bsb_energy_element(d, e);
    }
    const auto total = block_sum(sum, partial);
    if (threadIdx.x == 0) {
      atomicAdd(reinterpret_cast<unsigned long long*>(d.e_acc + r),
                static_cast<unsigned long long>(total));
    }
  }
}

template <class S>
__global__ void bsb_step(SbDevice<S, float> d, int m, float dt, float c0, float dt_a0) {
  const auto first = static_cast<std::int64_t>(blockIdx.x) * kSbFp32RowsPerBlock;
  for (std::int64_t r = blockIdx.y; r < d.replicas; r += gridDim.y) {
    for (auto i = first + threadIdx.x; i < first + kSbFp32RowsPerBlock && i < d.n;
         i += kSbFp32Threads) {
      const auto e = i + r * d.n_pad;
      bsb_step_element(d, e, m, dt, c0, dt_a0);
    }
  }
}

template <class S>
__global__ void bsb_copy_best(SbDevice<S, float> d) {
  const auto first = static_cast<std::int64_t>(blockIdx.x) * kSbFp32RowsPerBlock;
  for (std::int64_t r = blockIdx.y; r < d.replicas; r += gridDim.y) {
    for (auto i = first + threadIdx.x; i < first + kSbFp32RowsPerBlock && i < d.n;
         i += kSbFp32Threads) {
      const auto e = i + r * d.n_pad;
      bsb_copy_element(d, e, r);
    }
  }
}

template <class S>
__global__ void bsb_check_load(SbDevice<S, float> d) {
  const auto first = static_cast<std::int64_t>(blockIdx.x) * kSbFp32RowsPerBlock;
  for (std::int64_t r = blockIdx.y; r < d.replicas; r += gridDim.y) {
    for (auto i = first + threadIdx.x; i < first + kSbFp32RowsPerBlock && i < d.n;
         i += kSbFp32Threads) {
      const auto e = i + r * d.n_pad;
      bsb_load_element(d, e);
    }
  }
}

template <class S>
dim3 grid(const SbDevice<S, float>& d) {
  const auto g = sb_fp32_rows_grid(d.n, d.replicas);
  return dim3(g.x, g.y);
}

}  // namespace

template <class S>
void BallisticLaunch<S>::init(State d, std::uint64_t seed, std::int64_t first, int sms,
                              cudaStream_t stream) {
  const auto blocks = sb_fp32_init_blocks(d.n_pad, d.replicas, sms);
  bsb_init<<<blocks, kSbFp32Threads, 0, stream>>>(d, seed, first);
  SBMC_CUDA_CHECK_LAUNCH();
}

template <class S>
void BallisticLaunch<S>::balance(State d, int m, bool final, cudaStream_t stream) {
  const auto blocks = sb_fp32_balance_blocks(d.replicas);
  bsb_balance<<<blocks, kSbFp32Threads, 0, stream>>>(d, m, final);
  SBMC_CUDA_CHECK_LAUNCH();
}

template <class S>
void BallisticLaunch<S>::step(State d, int m, float dt, float c0, float dt_a0,
                              cudaStream_t stream) {
  bsb_step<<<grid(d), kSbFp32Threads, 0, stream>>>(d, m, dt, c0, dt_a0);
  SBMC_CUDA_CHECK_LAUNCH();
}

template <class S>
void BallisticLaunch<S>::signs(State d, cudaStream_t stream) {
  bsb_signs<<<grid(d), kSbFp32Threads, 0, stream>>>(d);
  SBMC_CUDA_CHECK_LAUNCH();
}

template <class S>
void BallisticLaunch<S>::energy(State d, cudaStream_t stream) {
  bsb_energy<<<grid(d), kSbFp32Threads, 0, stream>>>(d);
  SBMC_CUDA_CHECK_LAUNCH();
}

template <class S>
void BallisticLaunch<S>::copy_best(State d, cudaStream_t stream) {
  bsb_copy_best<<<grid(d), kSbFp32Threads, 0, stream>>>(d);
  SBMC_CUDA_CHECK_LAUNCH();
}

template <class S>
void BallisticLaunch<S>::check_load(State d, cudaStream_t stream) {
  bsb_check_load<<<grid(d), kSbFp32Threads, 0, stream>>>(d);
  SBMC_CUDA_CHECK_LAUNCH();
}

template struct BallisticLaunch<float>;
template struct BallisticLaunch<__half>;
template struct BallisticLaunch<__nv_bfloat16>;

}  // namespace sbmc::gpu::detail
