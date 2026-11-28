// The empty kernel of the launch benchmark of sbmc_bench: no work and no clock probe, so that it
// measures only the cost of a launch.
#include <cuda_runtime.h>

#include "gpu/bench/bench_kernels.hpp"
#include "gpu/check.hpp"

namespace sbmc::gpu::bench {
namespace {

__global__ void empty_kernel() {}

}  // namespace

void launch_empty(cudaStream_t stream) {
  empty_kernel<<<1, 32, 0, stream>>>();
  SBMC_CUDA_CHECK_LAUNCH();
}

}  // namespace sbmc::gpu::bench
