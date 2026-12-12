// Only initialization differs from G2: Philox uses the global row, while addresses use
// local rows. All subsequent launches use the existing SbInt8Device kernels of sb_fp32.cu.
#include <cuda_runtime.h>

#include "gpu/sb_fp32.hpp"

namespace sbmc::multi::detail {
namespace {

using gpu::detail::SbInt8Device;

__global__ void init_kernel(SbInt8Device d, std::uint64_t seed, std::int64_t first_replica,
                            std::int64_t first_row) {
  const auto stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
  for (auto e = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       e < d.n_pad * d.replicas; e += stride) {
    const auto r = e / d.n_pad;
    const auto i = e - r * d.n_pad;
    float x = 0.0f;
    if (i < d.n) {
      x = initial_position(seed, static_cast<std::uint32_t>(first_replica + r),
                           static_cast<std::uint32_t>(first_row + i));
    }
    d.x[e] = x;
    d.y[e] = 0.0f;
    d.s[0][e] = i < d.n ? sb_sign(x) : 0;
    d.s[1][e] = 0;
    d.best[e] = 0;
    if (e < d.replicas) {
      gpu::detail::sb_fp32_init_replica(d, e);
    }
  }
}

}  // namespace

void launch_m2_init(const SbInt8Device& d, std::uint64_t seed, std::int64_t first_replica,
                    std::int64_t first_row, int sms, cudaStream_t stream) {
  const auto blocks = gpu::detail::sb_fp32_init_blocks(d.n_pad, d.replicas, sms);
  init_kernel<<<blocks, gpu::detail::kSbFp32Threads, 0, stream>>>(d, seed, first_replica,
                                                                  first_row);
  SBMC_CUDA_CHECK_LAUNCH();
}

}  // namespace sbmc::multi::detail
