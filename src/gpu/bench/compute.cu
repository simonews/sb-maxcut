// Compute kernels of sbmc_bench (src/gpu/bench/bench_kernels.hpp): FFMA FP32, DP4A, XOR + POPC,
// and the tensor cores through WMMA (IMMA s8 -> s32, HMMA FP16 -> FP32), with independent chains
// in registers and exact results.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>

#include <cstddef>
#include <cstdint>

#include "gpu/bench/bench_kernels.hpp"
#include "gpu/bench/clock_probe.cuh"
#include "gpu/check.hpp"

namespace sbmc::gpu::bench {
namespace {

namespace wmma = nvcuda::wmma;

constexpr int kScalarThreads = 256;  // ffma, dp4a, popc
constexpr int kTensorThreads = 128;  // imma, hmma: 4 warps per block

__device__ __forceinline__ long long global_thread() {
  return static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
}

__global__ void ffma_kernel(float b, float c, int iterations, double* out, BlockClock* clocks) {
  ClockProbe probe;
  probe.begin();
  const long long t = global_thread();
  float a[kChains];
#pragma unroll
  for (int q = 0; q < kChains; ++q) {
    a[q] = static_cast<float>(t % 1024 + q);
  }
#pragma unroll 16
  for (int it = 0; it < iterations; ++it) {
#pragma unroll
    for (int q = 0; q < kChains; ++q) {
      a[q] = __fmaf_rn(a[q], b, c);
    }
  }
  double total = 0.0;
#pragma unroll
  for (int q = 0; q < kChains; ++q) {
    total += static_cast<double>(a[q]);
  }
  out[t] = total;
  probe.end(clocks);
}

__global__ void dp4a_kernel(int x_bytes, int y, int iterations, long long* out,
                            BlockClock* clocks) {
  ClockProbe probe;
  probe.begin();
  const long long t = global_thread();
  const int last_byte = (static_cast<int>(t & 3) - 1) & 0xff;
  const int x = (x_bytes & 0x00ffffff) | static_cast<int>(static_cast<unsigned>(last_byte) << 24);
  int accumulator[kChains];
#pragma unroll
  for (int q = 0; q < kChains; ++q) {
    accumulator[q] = 1000 * q + static_cast<int>(t % 256);
  }
#pragma unroll 16
  for (int it = 0; it < iterations; ++it) {
#pragma unroll
    for (int q = 0; q < kChains; ++q) {
      accumulator[q] = __dp4a(x, y, accumulator[q]);
    }
  }
  long long total = 0;
#pragma unroll
  for (int q = 0; q < kChains; ++q) {
    total += accumulator[q];
  }
  out[t] = total;
  probe.end(clocks);
}

__global__ void popc_kernel(std::uint32_t key, int log2_iterations, std::uint32_t* out,
                            BlockClock* clocks) {
  ClockProbe probe;
  probe.begin();
  const long long t = global_thread();
  const auto t32 = static_cast<std::uint32_t>(t);
  const std::uint32_t k = bench_hash(t32 ^ key);
  std::uint32_t base[kChains];
  std::uint32_t accumulator[kChains];
#pragma unroll
  for (int q = 0; q < kChains; ++q) {
    base[q] = bench_hash(8u * t32 + static_cast<std::uint32_t>(q) + 1u) << log2_iterations;
    accumulator[q] = 0;
  }
  const std::uint32_t words = 1u << log2_iterations;
#pragma unroll 8
  for (std::uint32_t i = 0; i < words; ++i) {
#pragma unroll
    for (int q = 0; q < kChains; ++q) {
      accumulator[q] += static_cast<std::uint32_t>(__popc((base[q] + i) ^ k));
    }
  }
  std::uint32_t total = 0;
#pragma unroll
  for (int q = 0; q < kChains; ++q) {
    total += accumulator[q];
  }
  out[t] = total;
  probe.end(clocks);
}

__global__ void imma_kernel(const signed char* a, const signed char* b, int iterations, int* out,
                            BlockClock* clocks) {
  ClockProbe probe;
  probe.begin();
  wmma::fragment<wmma::matrix_a, 16, 16, 16, signed char, wmma::row_major> a_fragment;
  wmma::fragment<wmma::matrix_b, 16, 16, 16, signed char, wmma::col_major> b_fragment;
  wmma::fragment<wmma::accumulator, 16, 16, 16, int> accumulator[kTensorAccumulators];
  wmma::load_matrix_sync(a_fragment, a, 16);
  wmma::load_matrix_sync(b_fragment, b, 16);
#pragma unroll
  for (int q = 0; q < kTensorAccumulators; ++q) {
    wmma::fill_fragment(accumulator[q], q);
  }
  for (int it = 0; it < iterations; ++it) {
#pragma unroll
    for (int q = 0; q < kTensorAccumulators; ++q) {
      wmma::mma_sync(accumulator[q], a_fragment, b_fragment, accumulator[q]);
    }
  }
  const long long warp = global_thread() / 32;
#pragma unroll
  for (int q = 0; q < kTensorAccumulators; ++q) {
    wmma::store_matrix_sync(out + (warp * kTensorAccumulators + q) * kTileElements, accumulator[q],
                            16, wmma::mem_row_major);
  }
  probe.end(clocks);
}

__global__ void hmma_kernel(const __half* a, const __half* b, int iterations, float* out,
                            BlockClock* clocks) {
  ClockProbe probe;
  probe.begin();
  wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_fragment;
  wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b_fragment;
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> accumulator[kTensorAccumulators];
  wmma::load_matrix_sync(a_fragment, a, 16);
  wmma::load_matrix_sync(b_fragment, b, 16);
#pragma unroll
  for (int q = 0; q < kTensorAccumulators; ++q) {
    wmma::fill_fragment(accumulator[q], static_cast<float>(q));
  }
  for (int it = 0; it < iterations; ++it) {
#pragma unroll
    for (int q = 0; q < kTensorAccumulators; ++q) {
      wmma::mma_sync(accumulator[q], a_fragment, b_fragment, accumulator[q]);
    }
  }
  const long long warp = global_thread() / 32;
#pragma unroll
  for (int q = 0; q < kTensorAccumulators; ++q) {
    wmma::store_matrix_sync(out + (warp * kTensorAccumulators + q) * kTileElements, accumulator[q],
                            16, wmma::mem_row_major);
  }
  probe.end(clocks);
}

template <class KernelFunction>
Shape persistent_shape(KernelFunction kernel, int threads, int sm_count) {
  int blocks_per_sm = 0;
  SBMC_CUDA_CHECK(
      cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_sm, kernel, threads, 0));
  return Shape{blocks_per_sm * sm_count, threads};
}

}  // namespace

Shape compute_kernel_shape(Kernel kernel, int sm_count) {
  switch (kernel) {
    case Kernel::ffma:
      return persistent_shape(ffma_kernel, kScalarThreads, sm_count);
    case Kernel::dp4a:
      return persistent_shape(dp4a_kernel, kScalarThreads, sm_count);
    case Kernel::popc:
      return persistent_shape(popc_kernel, kScalarThreads, sm_count);
    case Kernel::imma:
      return persistent_shape(imma_kernel, kTensorThreads, sm_count);
    case Kernel::hmma:
      return persistent_shape(hmma_kernel, kTensorThreads, sm_count);
    default:
      throw InvalidArgument("compute_kernel_shape: not a compute kernel");
  }
}

void launch_ffma(Shape shape, float b, float c, int iterations, double* out, BlockClock* clocks,
                 cudaStream_t stream) {
  ffma_kernel<<<shape.blocks, shape.threads, 0, stream>>>(b, c, iterations, out, clocks);
  SBMC_CUDA_CHECK_LAUNCH();
}

void launch_dp4a(Shape shape, int x_bytes, int y, int iterations, long long* out,
                 BlockClock* clocks, cudaStream_t stream) {
  dp4a_kernel<<<shape.blocks, shape.threads, 0, stream>>>(x_bytes, y, iterations, out, clocks);
  SBMC_CUDA_CHECK_LAUNCH();
}

void launch_popc(Shape shape, std::uint32_t key, int log2_iterations, std::uint32_t* out,
                 BlockClock* clocks, cudaStream_t stream) {
  popc_kernel<<<shape.blocks, shape.threads, 0, stream>>>(key, log2_iterations, out, clocks);
  SBMC_CUDA_CHECK_LAUNCH();
}

void launch_imma(Shape shape, const std::int8_t* a, const std::int8_t* b, int iterations,
                 std::int32_t* out, BlockClock* clocks, cudaStream_t stream) {
  imma_kernel<<<shape.blocks, shape.threads, 0, stream>>>(
      reinterpret_cast<const signed char*>(a), reinterpret_cast<const signed char*>(b), iterations,
      reinterpret_cast<int*>(out), clocks);
  SBMC_CUDA_CHECK_LAUNCH();
}

void launch_hmma(Shape shape, const std::uint16_t* a, const std::uint16_t* b, int iterations,
                 float* out, BlockClock* clocks, cudaStream_t stream) {
  hmma_kernel<<<shape.blocks, shape.threads, 0, stream>>>(reinterpret_cast<const __half*>(a),
                                                          reinterpret_cast<const __half*>(b),
                                                          iterations, out, clocks);
  SBMC_CUDA_CHECK_LAUNCH();
}

}  // namespace sbmc::gpu::bench
