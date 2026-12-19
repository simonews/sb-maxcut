// G9: 16 words per stage. Lane 4g+t takes a uint4 from row g of each eight-row
// fragment of A and column g of each eight-replica fragment of B. Both operands
// use the SAME permutation: k128 step j takes word 4t+j, k256 step j takes
// 4t+2j and 4t+2j+1. The union over t and j is exactly [0,16). Missing uint4s
// are zero on both sides. Every partial count is <= n, even with a padded tail.
// Warp tile 32x16 or 32x32: 16 or 32 int32 accumulators per lane. Shared bytes
// (rows + replicas) * 64 = 6144 or 12288. Actual register use is reported by
// test_sb_bmma on the loaded binary. No per-thread arrays with dynamic indices.
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>

#include <sbmc/error.hpp>

#include "gpu/check.hpp"
#include "gpu/sb_bmma.hpp"

namespace sbmc::gpu::detail {
namespace {

template <int Rows, int Threads>
__device__ __forceinline__ void stage(uint4* tile, const unsigned* data, std::int64_t start,
                                      std::int64_t limit, int words, int base) {
  static_assert((Rows * 4) % Threads == 0);
#pragma unroll
  for (int step = 0; step < Rows * 4 / Threads; ++step) {
    const int q = threadIdx.x + step * Threads;
    const auto row = start + q / 4;
    const int w = base + 4 * (q % 4);
    // W and w are multiples of four, so every vector load is aligned and complete.
    tile[q] = row < limit && w < words ? *reinterpret_cast<const uint4*>(data + row * words + w)
                                       : make_uint4(0, 0, 0, 0);
  }
}

template <int K>
__device__ __forceinline__ void accumulate(int* d, uint4 a, uint4 lower, uint4 b) {
  if constexpr (K == 128) {
    xor128(d[0], d[1], a.x, b.x);
    xor128(d[0], d[1], a.y, b.y);
    xor128(d[0], d[1], a.z, b.z);
    xor128(d[0], d[1], a.w, b.w);
  } else {
#if __CUDA_ARCH__ >= 800
    xor256(d[0], d[1], d[2], d[3], a.x, lower.x, a.y, lower.y, b.x, b.y);
    xor256(d[0], d[1], d[2], d[3], a.z, lower.z, a.w, lower.w, b.z, b.w);
#endif
  }
}

template <int K, int Rows, int Cols, int Threads>
__global__ void bmma_field(const unsigned* __restrict__ j, const unsigned* __restrict__ bits,
                           int* __restrict__ f, std::int64_t n, std::int64_t pad, int words,
                           int replicas) {
#if __CUDA_ARCH__ < 800
  if constexpr (K == 256) {
    return;  // Attribute query only. Host dispatch excludes this specialization.
  }
#endif
  constexpr int height = K / 16;  // 8 or 16 rows per instruction
  constexpr int width = Cols / 2;
  static_assert(Rows * Cols == (Threads / 32) * 32 * width && 128 % Rows == 0);
  __shared__ uint4 a[Rows * 4];
  __shared__ uint4 b[Cols * 4];
  const int warp = threadIdx.x / 32;
  const int lane = threadIdx.x % 32;
  const int g = lane / 4, t = lane % 4;
  const int y = (warp / 2) * 32 + g;
  const int x = (warp % 2) * width;
  const auto r0 = std::int64_t{blockIdx.x} * Cols;
  for (auto i0 = std::int64_t{blockIdx.y} * Rows; i0 < pad; i0 += std::int64_t{gridDim.y} * Rows) {
    int count[32 / height][width / 8][height / 4] = {};
    for (int w = 0; w < words; w += 16) {
      stage<Rows, Threads>(a, j, i0, pad, words, w);
      stage<Cols, Threads>(b, bits, r0, replicas, words, w);
      __syncthreads();
#pragma unroll
      for (int u = 0; u < 32 / height; ++u) {
        const int offset = 4 * (y + height * u) + t;
        const uint4 top = a[offset];
        const uint4 lower = K == 256 ? a[offset + 32] : top;
#pragma unroll
        for (int v = 0; v < width / 8; ++v) {
          accumulate<K>(count[u][v], top, lower, b[4 * (x + 8 * v + g) + t]);
        }
      }
      __syncthreads();  // No overwrite while another warp still reads this stage.
    }
#pragma unroll
    for (int v = 0; v < width / 8; ++v) {
#pragma unroll
      for (int q = 0; q < 2; ++q) {
        const auto r = r0 + x + 8 * v + 2 * t + q;
        if (r < replicas) {
          const unsigned diagonal = bits[r * words + (i0 + y) / 32];
#pragma unroll
          for (int u = 0; u < 32 / height; ++u) {
#pragma unroll
            for (int h = 0; h < height / 8; ++h) {
              const auto i = i0 + y + height * u + 8 * h;
              const unsigned sign = (diagonal >> (i % 32)) & 1u;
              f[i + r * pad] = sb_bits_finish_b1(n, i, count[u][v][2 * h + q], sign);
            }
          }
        }
      }
    }
  }
}

template <int Index>
struct Launch {
  static constexpr auto tile = kSbBmmaConfigs[Index];
  static constexpr int k = tile.form == BmmaForm::k128 ? 128 : 256;

  static BmmaResources resources() {
    cudaFuncAttributes attr{};
    SBMC_CUDA_CHECK(
        cudaFuncGetAttributes(&attr, bmma_field<k, tile.rows, tile.replicas, tile.threads>));
    return {attr.binaryVersion, attr.numRegs, attr.sharedSizeBytes, attr.localSizeBytes,
            attr.ptxVersion};
  }

  static void run(const BitsMatrix& j, const unsigned* bits, int* f, int replicas,
                  cudaStream_t stream) {
    const auto cols = (std::int64_t{replicas} + tile.replicas - 1) / tile.replicas;
    const auto rows = std::min<std::int64_t>(kSbBitsMaxGridY, j.n_pad / tile.rows);
    const dim3 grid(static_cast<unsigned>(cols), static_cast<unsigned>(rows));
    bmma_field<k, tile.rows, tile.replicas, tile.threads><<<grid, tile.threads, 0, stream>>>(
        j.value.data(), bits, f, j.n, j.n_pad, static_cast<int>(j.words), replicas);
  }
};

}  // namespace

BmmaResources sb_bmma_resources(int config) {
  switch (config) {
    case 0:
      return Launch<0>::resources();
    case 1:
      return Launch<1>::resources();
    case 2:
      return Launch<2>::resources();
    case 3:
      return Launch<3>::resources();
    default:
      throw InvalidArgument("sb_bmma_resources: invalid configuration");
  }
}

int sb_bmma_loaded_version() {
  const BmmaResources code = Launch<2>::resources();
  return std::min(code.sass, code.ptx);
}

void launch_sb_bmma_field(int config, int sass, const BitsMatrix& j, const std::uint32_t* bits,
                          std::int32_t* f, int replicas, cudaStream_t stream) {
  if (config < 0 || config >= kSbBmmaConfigCount || replicas < 1 ||
      j.encoding != SbBitEncoding::one_bit || j.n_pad % 128 != 0 ||
      (kSbBmmaConfigs[config].form == BmmaForm::k256 && sass < 80)) {
    throw InvalidArgument("launch_sb_bmma_field: invalid configuration, matrix or binary");
  }
  switch (config) {
    case 0:
      Launch<0>::run(j, bits, f, replicas, stream);
      break;
    case 1:
      Launch<1>::run(j, bits, f, replicas, stream);
      break;
    case 2:
      Launch<2>::run(j, bits, f, replicas, stream);
      break;
    case 3:
      Launch<3>::run(j, bits, f, replicas, stream);
      break;
  }
  SBMC_CUDA_CHECK_LAUNCH();
}

}  // namespace sbmc::gpu::detail
