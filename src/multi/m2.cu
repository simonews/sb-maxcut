// Philox uses global rows with local addresses. M3 reuses G4 packing and restores
// gathered signs (including zero padding) before each G2 product.
#include <cuda_runtime.h>

#include "multi/m2.hpp"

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

__global__ void unpack_kernel(const std::uint32_t* bits, std::int8_t* signs, M2Layout l, int rc,
                              std::int64_t n) {
  const auto stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
  for (auto e = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; e < l.padded * rc;
       e += stride) {
    signs[e] = m3_sign(bits[e / 32], e, l.rows, rc, n);
  }
}

}  // namespace

void launch_m3_unpack(const std::uint32_t* bits, std::int8_t* signs, M2Layout l, int rc,
                      std::int64_t n, cudaStream_t stream) {
  constexpr int threads = 256;
  const auto blocks = (l.padded * rc + threads - 1) / threads;
  unpack_kernel<<<static_cast<unsigned>(blocks > 65535 ? 65535 : blocks), threads, 0, stream>>>(
      bits, signs, l, rc, n);
  SBMC_CUDA_CHECK_LAUNCH();
}

void launch_m2_init(const SbInt8Device& d, std::uint64_t seed, std::int64_t first_replica,
                    std::int64_t first_row, int sms, cudaStream_t stream) {
  const auto blocks = gpu::detail::sb_fp32_init_blocks(d.n_pad, d.replicas, sms);
  init_kernel<<<blocks, gpu::detail::kSbFp32Threads, 0, stream>>>(d, seed, first_replica,
                                                                  first_row);
  SBMC_CUDA_CHECK_LAUNCH();
}

}  // namespace sbmc::multi::detail
