// The kernels of G4 (src/gpu/sb_bits.hpp, namespace detail): the packing of the INT8 signs and the
// field with XOR, AND and popcount in three configurations. The work of one word and of one output
// is in the SBMC_HD functions of sb_bits.hpp (pack, term, finish), shared with the host emulation.
//
// pack: one thread per word (r, w), grid-stride; a warp reads 32 contiguous segments of 32 bytes
// (1 KiB) and writes 32 contiguous words.
// warp_rows (R <= 32): a warp per row i of J. The lanes take the words w = lane, lane + 32, ...;
// each word of J is read once and used for the R replicas, whose counts stay in 32 registers
// (loops unrolled on the bound 32 with the guard r < R); then a butterfly sum over the lanes and
// lane r writes F(i, r). 256 threads, 8 rows per block, grid N_pad / 8.
// tile_small and tile_large: a GEMM in blocks of kRows rows x kReplicas replicas. Per stage, 4
// words of every row of the tile (one uint4 load per row and plane, 16-byte aligned: W and the
// stage start are multiples of 4) and 4 words of every replica of the tile (zero beyond R) go to
// shared memory; every thread accumulates rows_per_thread x replicas_per_thread counts in
// registers, so that a word of J is used for replicas_per_thread replicas and a word of the signs
// for rows_per_thread rows without reloading. tile_small: 64 x 32, 128 threads, 4 x 4 counts per
// thread (2.5 KiB of shared memory with two_bit); tile_large: 128 x 64, 256 threads, 8 x 4 counts
// (5 KiB), for large R. Rows of a thread are tx + 16 k, so that the writes of F are coalesced.
// Grid: replicas tiles on x (ceil(R / kReplicas) <= 2^31 - 1 for every R), row tiles on y,
// min(N_pad / kRows, 65535) with a loop for larger N_pad. No stack, no local memory: every array
// of a thread has constant indices after unrolling.
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>

#include "gpu/check.hpp"
#include "gpu/sb_bits.hpp"

namespace sbmc::gpu::detail {
namespace {

constexpr unsigned kFullMask = 0xffffffffu;
constexpr std::int64_t kMaxPackBlocks = std::int64_t{1} << 20;

__global__ void pack_kernel(const std::int8_t* s, std::uint32_t* bits, std::int64_t n_pad,
                            std::int64_t words, int replicas) {
  const std::int64_t total = words * replicas;
  const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
  for (std::int64_t e = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; e < total;
       e += stride) {
    const std::int64_t r = e / words;
    const std::int64_t w = e - r * words;
    bits[e] = sb_bits_pack_word(s + r * n_pad, w);
  }
}

template <bool kTwoBit>
__global__ void warp_rows_kernel(const std::uint32_t* value, const std::uint32_t* mask,
                                 const std::int32_t* degree, const std::uint32_t* bits,
                                 std::int32_t* f, std::int64_t n, std::int64_t n_pad,
                                 std::int64_t words, int replicas) {
  const std::int64_t i =
      static_cast<std::int64_t>(blockIdx.x) * kSbBitsWarpRowsPerBlock + threadIdx.x / 32;
  const int lane = static_cast<int>(threadIdx.x % 32);
  if (i >= n_pad) {
    return;  // the whole warp
  }
  int count[32];
#pragma unroll
  for (int r = 0; r < 32; ++r) {
    count[r] = 0;
  }
  const std::uint32_t* const row_v = value + i * words;
  for (std::int64_t w = lane; w < words; w += 32) {
    const std::uint32_t v = row_v[w];
    std::uint32_t m = 0;
    if constexpr (kTwoBit) {
      m = mask[i * words + w];
    }
#pragma unroll
    for (int r = 0; r < 32; ++r) {
      if (r < replicas) {
        const std::uint32_t b = bits[r * words + w];
        count[r] += kTwoBit ? sb_bits_term_b2(v, m, b) : sb_bits_term_b1(v, b);
      }
    }
  }
  int mine = 0;
#pragma unroll
  for (int r = 0; r < 32; ++r) {
    if (r < replicas) {
      int total = count[r];
      for (int offset = 16; offset > 0; offset /= 2) {
        total += __shfl_xor_sync(kFullMask, total, offset);
      }
      if (r == lane) {
        mine = total;
      }
    }
  }
  if (lane < replicas) {
    std::int32_t field = 0;
    if constexpr (kTwoBit) {
      field = sb_bits_finish_b2(degree[i], mine);
    } else {
      const std::uint32_t b_i = (bits[lane * words + i / 32] >> (i % 32)) & 1u;
      field = sb_bits_finish_b1(n, i, mine, b_i);
    }
    f[i + lane * n_pad] = field;
  }
}

template <int kRm, int kRn, int kTx, int kTy, bool kTwoBit>
__global__ void __launch_bounds__(kTx* kTy)
    tile_kernel(const std::uint32_t* value, const std::uint32_t* mask, const std::int32_t* degree,
                const std::uint32_t* bits, std::int32_t* f, std::int64_t n, std::int64_t n_pad,
                std::int64_t words, int replicas) {
  constexpr int kThreads = kTx * kTy;
  constexpr int kRows = kRm * kTx;
  constexpr int kReps = kRn * kTy;
  constexpr int kPlanes = kTwoBit ? 2 : 1;
  __shared__ std::uint32_t tile_j[kPlanes][kSbBitsWords][kRows];
  __shared__ std::uint32_t tile_b[kSbBitsWords][kReps];
  const int tid = static_cast<int>(threadIdx.x);
  const int tx = tid % kTx;
  const int ty = tid / kTx;
  const std::int64_t r0 = static_cast<std::int64_t>(blockIdx.x) * kReps;
  const std::int64_t row_tiles = n_pad / kRows;
  for (std::int64_t rt = blockIdx.y; rt < row_tiles; rt += gridDim.y) {
    const std::int64_t i0 = rt * kRows;
    int count[kRm][kRn];
#pragma unroll
    for (int a = 0; a < kRm; ++a) {
#pragma unroll
      for (int c = 0; c < kRn; ++c) {
        count[a][c] = 0;
      }
    }
    for (std::int64_t w0 = 0; w0 < words; w0 += kSbBitsWords) {
      for (int e = tid; e < kPlanes * kRows; e += kThreads) {
        const int plane = e / kRows;
        const int row = e - plane * kRows;
        const std::uint32_t* const source = plane == 0 ? value : mask;
        const uint4 q = *reinterpret_cast<const uint4*>(source + (i0 + row) * words + w0);
        tile_j[plane][0][row] = q.x;
        tile_j[plane][1][row] = q.y;
        tile_j[plane][2][row] = q.z;
        tile_j[plane][3][row] = q.w;
      }
      for (int e = tid; e < kReps; e += kThreads) {
        uint4 q = make_uint4(0u, 0u, 0u, 0u);
        if (r0 + e < replicas) {
          q = *reinterpret_cast<const uint4*>(bits + (r0 + e) * words + w0);
        }
        tile_b[0][e] = q.x;
        tile_b[1][e] = q.y;
        tile_b[2][e] = q.z;
        tile_b[3][e] = q.w;
      }
      __syncthreads();
#pragma unroll
      for (int k = 0; k < kSbBitsWords; ++k) {
        std::uint32_t v[kRm];
        std::uint32_t m[kRm] = {};
        std::uint32_t b[kRn];
#pragma unroll
        for (int a = 0; a < kRm; ++a) {
          v[a] = tile_j[0][k][tx + kTx * a];
          if constexpr (kTwoBit) {
            m[a] = tile_j[1][k][tx + kTx * a];
          }
        }
#pragma unroll
        for (int c = 0; c < kRn; ++c) {
          b[c] = tile_b[k][ty + kTy * c];
        }
#pragma unroll
        for (int a = 0; a < kRm; ++a) {
#pragma unroll
          for (int c = 0; c < kRn; ++c) {
            count[a][c] +=
                kTwoBit ? sb_bits_term_b2(v[a], m[a], b[c]) : sb_bits_term_b1(v[a], b[c]);
          }
        }
      }
      __syncthreads();
    }
#pragma unroll
    for (int c = 0; c < kRn; ++c) {
      const std::int64_t r = r0 + ty + kTy * c;
      if (r < replicas) {
#pragma unroll
        for (int a = 0; a < kRm; ++a) {
          const std::int64_t i = i0 + tx + kTx * a;
          std::int32_t field = 0;
          if constexpr (kTwoBit) {
            field = sb_bits_finish_b2(degree[i], count[a][c]);
          } else {
            const std::uint32_t b_i = (bits[r * words + i / 32] >> (i % 32)) & 1u;
            field = sb_bits_finish_b1(n, i, count[a][c], b_i);
          }
          f[i + r * n_pad] = field;
        }
      }
    }
  }
}

template <int kRm, int kRn, int kTx, int kTy, bool kTwoBit>
void launch_tile(const BitsMatrix& j, const std::uint32_t* bits, std::int32_t* f, int replicas,
                 cudaStream_t stream) {
  const std::int64_t replica_tiles = (std::int64_t{replicas} + kRn * kTy - 1) / (kRn * kTy);
  const std::int64_t row_tiles = j.n_pad / (kRm * kTx);
  const dim3 grid(static_cast<unsigned>(replica_tiles),
                  static_cast<unsigned>(std::min<std::int64_t>(row_tiles, kSbBitsMaxGridY)));
  tile_kernel<kRm, kRn, kTx, kTy, kTwoBit><<<grid, kTx * kTy, 0, stream>>>(
      j.value.data(), j.mask.data(), j.degree.data(), bits, f, j.n, j.n_pad, j.words, replicas);
}

// launch_tile with the shape of a tile of sb_bits.hpp.
template <const SbBitsTile& kTile, bool kTwoBit>
void launch_shape(const BitsMatrix& j, const std::uint32_t* bits, std::int32_t* f, int replicas,
                  cudaStream_t stream) {
  launch_tile<kTile.rows_per_thread, kTile.replicas_per_thread, kTile.thread_rows,
              kTile.thread_replicas, kTwoBit>(j, bits, f, replicas, stream);
}

}  // namespace

void launch_sb_bits_pack(const std::int8_t* s, std::uint32_t* bits, std::int64_t n_pad,
                         int replicas, cudaStream_t stream) {
  sb_bits_check_pack(n_pad, replicas);
  const std::int64_t words = n_pad / 32;
  const std::int64_t total = words * replicas;
  const auto blocks = static_cast<unsigned>(
      std::min<std::int64_t>((total + kSbBitsThreads - 1) / kSbBitsThreads, kMaxPackBlocks));
  pack_kernel<<<blocks, kSbBitsThreads, 0, stream>>>(s, bits, n_pad, words, replicas);
  SBMC_CUDA_CHECK_LAUNCH();
}

void launch_sb_bits_field(int config, const BitsMatrix& j, const std::uint32_t* bits,
                          std::int32_t* f, int replicas, cudaStream_t stream) {
  sb_bits_check_field(config, j, replicas);
  const bool two_bit = j.encoding == SbBitEncoding::two_bit;
  if (config == 0) {
    const auto blocks = static_cast<unsigned>(j.n_pad / kSbBitsWarpRowsPerBlock);
    if (two_bit) {
      warp_rows_kernel<true><<<blocks, kSbBitsThreads, 0, stream>>>(
          j.value.data(), j.mask.data(), j.degree.data(), bits, f, j.n, j.n_pad, j.words, replicas);
    } else {
      warp_rows_kernel<false><<<blocks, kSbBitsThreads, 0, stream>>>(
          j.value.data(), j.mask.data(), j.degree.data(), bits, f, j.n, j.n_pad, j.words, replicas);
    }
  } else if (config == 1) {
    two_bit ? launch_shape<kSbBitsTileSmall, true>(j, bits, f, replicas, stream)
            : launch_shape<kSbBitsTileSmall, false>(j, bits, f, replicas, stream);
  } else {
    two_bit ? launch_shape<kSbBitsTileLarge, true>(j, bits, f, replicas, stream)
            : launch_shape<kSbBitsTileLarge, false>(j, bits, f, replicas, stream);
  }
  SBMC_CUDA_CHECK_LAUNCH();
}

}  // namespace sbmc::gpu::detail
