// Bandwidth kernels of sbmc_bench (src/gpu/bench/bench_kernels.hpp): read, write and copy of
// 32-bit words as 128-bit vectors, with persistent grids, and the fill of the read array.
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "gpu/bench/bench_kernels.hpp"
#include "gpu/bench/clock_probe.cuh"
#include "gpu/check.hpp"

namespace sbmc::gpu::bench {
namespace {

constexpr int kThreads = 256;

__device__ __forceinline__ std::size_t first_index() {
  return static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
}

__device__ __forceinline__ std::size_t grid_stride() {
  return static_cast<std::size_t>(gridDim.x) * blockDim.x;
}

__global__ void iota_kernel(uint4* data, std::size_t vectors) {
  for (std::size_t i = first_index(); i < vectors; i += grid_stride()) {
    const auto word = static_cast<std::uint32_t>(4 * i);
    data[i] = make_uint4(word, word + 1, word + 2, word + 3);
  }
}

__global__ void read_kernel(const uint4* __restrict__ data, std::size_t vectors,
                            unsigned long long* sum, BlockClock* clocks) {
  ClockProbe probe;
  probe.begin();
  unsigned long long accumulator = 0;
  for (std::size_t i = first_index(); i < vectors; i += grid_stride()) {
    const uint4 value = data[i];
    accumulator += static_cast<unsigned long long>(value.x) + value.y + value.z + value.w;
  }
  for (int offset = 16; offset > 0; offset /= 2) {
    accumulator += __shfl_down_sync(0xffffffffu, accumulator, offset);
  }
  if ((threadIdx.x & 31u) == 0) {
    atomicAdd(sum, accumulator);
  }
  probe.end(clocks);
}

__global__ void write_kernel(uint4* __restrict__ data, std::size_t vectors, std::uint32_t salt,
                             BlockClock* clocks) {
  ClockProbe probe;
  probe.begin();
  for (std::size_t i = first_index(); i < vectors; i += grid_stride()) {
    const auto word = static_cast<std::uint32_t>(4 * i);
    data[i] = make_uint4(word ^ salt, (word + 1) ^ salt, (word + 2) ^ salt, (word + 3) ^ salt);
  }
  probe.end(clocks);
}

__global__ void copy_kernel(uint4* __restrict__ destination, const uint4* __restrict__ source,
                            std::size_t vectors, BlockClock* clocks) {
  ClockProbe probe;
  probe.begin();
  for (std::size_t i = first_index(); i < vectors; i += grid_stride()) {
    destination[i] = source[i];
  }
  probe.end(clocks);
}

template <class KernelFunction>
Shape persistent_shape(KernelFunction kernel, int sm_count) {
  int blocks_per_sm = 0;
  SBMC_CUDA_CHECK(
      cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_sm, kernel, kThreads, 0));
  return Shape{blocks_per_sm * sm_count, kThreads};
}

}  // namespace

Shape bandwidth_kernel_shape(Kernel kernel, int sm_count) {
  switch (kernel) {
    case Kernel::read:
      return persistent_shape(read_kernel, sm_count);
    case Kernel::write:
      return persistent_shape(write_kernel, sm_count);
    case Kernel::copy:
      return persistent_shape(copy_kernel, sm_count);
    default:
      throw InvalidArgument("bandwidth_kernel_shape: not a bandwidth kernel");
  }
}

void fill_iota(Shape shape, std::uint32_t* data, std::size_t words, cudaStream_t stream) {
  iota_kernel<<<shape.blocks, shape.threads, 0, stream>>>(reinterpret_cast<uint4*>(data),
                                                          words / 4);
  SBMC_CUDA_CHECK_LAUNCH();
}

void launch_read(Shape shape, const std::uint32_t* data, std::size_t words, unsigned long long* sum,
                 BlockClock* clocks, cudaStream_t stream) {
  read_kernel<<<shape.blocks, shape.threads, 0, stream>>>(reinterpret_cast<const uint4*>(data),
                                                          words / 4, sum, clocks);
  SBMC_CUDA_CHECK_LAUNCH();
}

void launch_write(Shape shape, std::uint32_t* data, std::size_t words, std::uint32_t salt,
                  BlockClock* clocks, cudaStream_t stream) {
  write_kernel<<<shape.blocks, shape.threads, 0, stream>>>(reinterpret_cast<uint4*>(data),
                                                           words / 4, salt, clocks);
  SBMC_CUDA_CHECK_LAUNCH();
}

void launch_copy(Shape shape, std::uint32_t* destination, const std::uint32_t* source,
                 std::size_t words, BlockClock* clocks, cudaStream_t stream) {
  copy_kernel<<<shape.blocks, shape.threads, 0, stream>>>(reinterpret_cast<uint4*>(destination),
                                                          reinterpret_cast<const uint4*>(source),
                                                          words / 4, clocks);
  SBMC_CUDA_CHECK_LAUNCH();
}

}  // namespace sbmc::gpu::bench
