// The shared kernels of G1 and G2 (src/gpu/sb_fp32.hpp, namespace detail): the initial state, the
// step (energy term, copy of the best signs, update, new signs), the energy balance per replica and
// the copy of the best signs and the final check. The SBMC_HD functions of sb_fp32.hpp contain
// the work of one thread, shared with the host emulation that checks the engine without a GPU.
// This file contains the grids, the block sum and the launches; the host side of the engine is
// in sb_fp32_host.cpp.
//
// Grids (sb_fp32_rows_grid, sb_fp32_init_blocks, sb_fp32_balance_blocks). Step and copy:
// blockIdx.x is a chunk of 1024 rows (256 threads, 4 rows each), blockIdx.y a replica; with
// R > 65535 a block takes the replicas blockIdx.y, blockIdx.y + gridDim.y, ..., so that every
// (chunk, replica) is visited once for every R >= 1. Only the rows i < n are touched: the padding
// rows keep their zeros. Init: grid-stride over the N_pad R elements. Balance: one thread per
// replica. Element indices are int64 (i + r N_pad can exceed 2^31).
//
// Floating point: the update runs sb_update and sb_sign of sbmc/sb.hpp and no other operation on
// x and y, so that in the strict builds (--fmad=false) it gives the bits of C0. The energy term is
// (int64)s * (int64)f, exact: s is +-1 and f an integer with |f| <= L (2^24 for G1,
// INT32_MAX for G2). The block sum of the
// int64 terms is exact in any order, and so is the 64-bit atomic of every block and replica.
#include <cuda_runtime.h>

#include <cstdint>

#include "gpu/check.hpp"
#include "gpu/sb_fp32.hpp"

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

template <class S, class F>
__global__ void init_kernel(SbDevice<S, F> d, std::uint64_t seed, std::int64_t first_replica) {
  const std::int64_t total = d.n_pad * d.replicas;
  const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
  const std::int64_t start = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  for (std::int64_t e = start; e < total; e += stride) {
    sb_fp32_init_element(d, e, seed, first_replica);
  }
  for (std::int64_t r = start; r < d.replicas; r += stride) {
    sb_fp32_init_replica(d, r);
  }
}

template <bool kUpdate, class S, class F>
__global__ void step_kernel(SbDevice<S, F> d, int cur, int m, float dt, float c0, float dt_a0) {
  __shared__ long long partial[kSbFp32Threads / 32];
  const std::int64_t first = static_cast<std::int64_t>(blockIdx.x) * kSbFp32RowsPerBlock;
  const float pm = kUpdate ? d.p[m] : 0.0f;  // p[M] does not exist
  for (std::int64_t r = blockIdx.y; r < d.replicas; r += gridDim.y) {
    const long long sum = sb_fp32_step_thread<kUpdate>(d, r, first, static_cast<int>(threadIdx.x),
                                                       cur, pm, dt, c0, dt_a0);
    const long long total = block_sum(sum, partial);
    if (threadIdx.x == 0) {
      atomicAdd(reinterpret_cast<unsigned long long*>(d.e_acc + r),
                static_cast<unsigned long long>(total));
    }
  }
}

template <class S, class F>
__global__ void balance_kernel(SbDevice<S, F> d, int m, bool final_evaluation) {
  const std::int64_t r = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (r < d.replicas) {
    sb_fp32_balance_replica(d, r, m, final_evaluation);
  }
}

template <class S, class F>
__global__ void copy_best_kernel(SbDevice<S, F> d, int from) {
  const std::int64_t first = static_cast<std::int64_t>(blockIdx.x) * kSbFp32RowsPerBlock;
  for (std::int64_t r = blockIdx.y; r < d.replicas; r += gridDim.y) {
    if (d.flag[r] != 0) {
      sb_fp32_copy_thread(d, r, first, static_cast<int>(threadIdx.x), from);
    }
  }
}

template <class S, class F>
__global__ void check_load_kernel(SbDevice<S, F> d, int k) {
  const std::int64_t first = static_cast<std::int64_t>(blockIdx.x) * kSbFp32RowsPerBlock;
  for (std::int64_t r = blockIdx.y; r < d.replicas; r += gridDim.y) {
    sb_fp32_check_load_thread(d, r, first, static_cast<int>(threadIdx.x), k);
  }
}

template <class S, class F>
__global__ void check_energy_kernel(SbDevice<S, F> d, int k) {
  __shared__ long long partial[kSbFp32Threads / 32];
  const std::int64_t first = static_cast<std::int64_t>(blockIdx.x) * kSbFp32RowsPerBlock;
  for (std::int64_t r = blockIdx.y; r < d.replicas; r += gridDim.y) {
    const long long sum = sb_fp32_check_thread(d, r, first, static_cast<int>(threadIdx.x), k);
    const long long total = block_sum(sum, partial);
    if (threadIdx.x == 0) {
      atomicAdd(reinterpret_cast<unsigned long long*>(d.e_acc + r),
                static_cast<unsigned long long>(total));
    }
  }
}

template <class S, class F>
dim3 rows_grid(const SbDevice<S, F>& d) {
  const SbFp32Grid grid = sb_fp32_rows_grid(d.n, d.replicas);
  return dim3(grid.x, grid.y);
}

}  // namespace

template <class S, class F>
void launch_sb_fp32_init(const SbDevice<S, F>& d, std::uint64_t seed, std::int64_t first_replica,
                         int sm_count, cudaStream_t stream) {
  init_kernel<S, F>
      <<<sb_fp32_init_blocks(d.n_pad, d.replicas, sm_count), kSbFp32Threads, 0, stream>>>(
          d, seed, first_replica);
  SBMC_CUDA_CHECK_LAUNCH();
}

template <class S, class F>
void launch_sb_fp32_step(const SbDevice<S, F>& d, int cur, int m, float dt, float c0, float dt_a0,
                         bool update, cudaStream_t stream) {
  if (update) {
    step_kernel<true, S, F><<<rows_grid(d), kSbFp32Threads, 0, stream>>>(d, cur, m, dt, c0, dt_a0);
  } else {
    step_kernel<false, S, F><<<rows_grid(d), kSbFp32Threads, 0, stream>>>(d, cur, m, dt, c0, dt_a0);
  }
  SBMC_CUDA_CHECK_LAUNCH();
}

template <class S, class F>
void launch_sb_fp32_balance(const SbDevice<S, F>& d, int m, bool final_evaluation,
                            cudaStream_t stream) {
  balance_kernel<S, F>
      <<<sb_fp32_balance_blocks(d.replicas), kSbFp32Threads, 0, stream>>>(d, m, final_evaluation);
  SBMC_CUDA_CHECK_LAUNCH();
}

template <class S, class F>
void launch_sb_fp32_copy_best(const SbDevice<S, F>& d, int from, cudaStream_t stream) {
  copy_best_kernel<S, F><<<rows_grid(d), kSbFp32Threads, 0, stream>>>(d, from);
  SBMC_CUDA_CHECK_LAUNCH();
}

template <class S, class F>
void launch_sb_fp32_check_load(const SbDevice<S, F>& d, int k, cudaStream_t stream) {
  check_load_kernel<S, F><<<rows_grid(d), kSbFp32Threads, 0, stream>>>(d, k);
  SBMC_CUDA_CHECK_LAUNCH();
}

template <class S, class F>
void launch_sb_fp32_check_energy(const SbDevice<S, F>& d, int k, cudaStream_t stream) {
  check_energy_kernel<S, F><<<rows_grid(d), kSbFp32Threads, 0, stream>>>(d, k);
  SBMC_CUDA_CHECK_LAUNCH();
}

template void launch_sb_fp32_check_load(const SbFp32Device&, int, cudaStream_t);
template void launch_sb_fp32_check_load(const SbInt8Device&, int, cudaStream_t);
template void launch_sb_fp32_check_energy(const SbFp32Device&, int, cudaStream_t);
template void launch_sb_fp32_check_energy(const SbInt8Device&, int, cudaStream_t);
template void launch_sb_fp32_init(const SbFp32Device&, std::uint64_t, std::int64_t, int,
                                  cudaStream_t);
template void launch_sb_fp32_step(const SbFp32Device&, int, int, float, float, float, bool,
                                  cudaStream_t);
template void launch_sb_fp32_balance(const SbFp32Device&, int, bool, cudaStream_t);
template void launch_sb_fp32_copy_best(const SbFp32Device&, int, cudaStream_t);
template void launch_sb_fp32_init(const SbInt8Device&, std::uint64_t, std::int64_t, int,
                                  cudaStream_t);
template void launch_sb_fp32_step(const SbInt8Device&, int, int, float, float, float, bool,
                                  cudaStream_t);
template void launch_sb_fp32_balance(const SbInt8Device&, int, bool, cudaStream_t);
template void launch_sb_fp32_copy_best(const SbInt8Device&, int, cudaStream_t);

}  // namespace sbmc::gpu::detail
