// G3b/G3bc: CTA-local INT8 WMMA with a staged global-to-shared pipeline.
#include <cuda_pipeline.h>
#include <cuda_runtime.h>
#include <mma.h>

#include <map>
#include <mutex>

#include "gpu/check.hpp"
#include "gpu/sb_wmma.hpp"

namespace sbmc::gpu::detail {
namespace {

namespace wmma = nvcuda::wmma;

template <int TM, int TR, int TK, bool Panels>
__device__ __forceinline__ void copy_stage(signed char* dst, const signed char* j,
                                           const signed char* s, long long row, long long rep,
                                           long long k, long long pitch, int replicas) {
  constexpr int chunks = TK / 16;
  for (int v = threadIdx.x; v < (TM + TR) * chunks; v += blockDim.x) {
    int line, col;
    signed char* out;
    if constexpr (Panels) {
      // Adjacent lanes read a 32-byte sector. Eight pairs span eight shared rows
      // in each of two panels, distributing the destinations over eight bank groups.
      line = (v / (8 * chunks)) * 8 + (v / 2) % 8;
      const int chunk = (v / 16) % (chunks / 2) * 2 + v % 2;
      col = 16 * chunk;
      out = dst + (chunk * (TM + TR) + line) * 16;
    } else {
      line = v / chunks;
      col = 16 * (v % chunks);
      out = dst + line * (TK + 16) + col;
    }
    if (line < TM) {
      __pipeline_memcpy_async(out, j + (row + line) * pitch + k + col, 16);
    } else if (rep + (line - TM) < replicas) {
      __pipeline_memcpy_async(out, s + (rep + (line - TM)) * pitch + k + col, 16);
    } else {
      *reinterpret_cast<int4*>(out) = make_int4(0, 0, 0, 0);
    }
  }
}

template <bool Fused, int TM, int TR, int Warps>
__device__ __forceinline__ void epilogue(const int* field, const SbInt8Device& d, int cur,
                                         long long row, long long rep, float pm, float dt, float c0,
                                         float dt_a0) {
  const int lane = threadIdx.x % 32;
  // A warp owns a whole column of the output tile, including the reduction of its energy.
  for (int rr = threadIdx.x / 32; rr < TR && rep + rr < d.replicas; rr += Warps) {
    const long long r = rep + rr;
    long long energy = 0;
    for (int ii = lane; ii < TM; ii += 32) {
      if (row + ii < d.n) {
        const auto e = r * d.n_pad + row + ii;
        const int f = field[rr * (TM + 4) + ii];
        if constexpr (Fused) {
          auto* next = sb_fp32_signs(d, 1 - cur);
          energy += static_cast<long long>(sb_fp32_signs(d, cur)[e]) * f;
          if (d.flag[r]) {
            d.best[e] = next[e];
          }
          float x = d.x[e];
          float y = d.y[e];
          sb_update(x, y, static_cast<float>(f), pm, dt, c0, dt_a0);
          d.x[e] = x;
          d.y[e] = y;
          next[e] = static_cast<std::int8_t>(sb_sign(x));
        } else {
          d.f[e] = f;
        }
      }
    }
    if constexpr (Fused) {
#pragma unroll
      for (int delta = 16; delta > 0; delta /= 2) {
        energy += __shfl_down_sync(0xffffffffu, energy, delta);
      }
      if (lane == 0) {
        atomicAdd(reinterpret_cast<unsigned long long*>(d.e_acc + r),
                  static_cast<unsigned long long>(energy));
      }
    }
  }
}

// The template prefix wmma_kernelILi<K>E matches both variants of configuration K.
template <int K, bool Fused>
__global__ void wmma_kernel(const signed char* j, const signed char* s, SbInt8Device d, int cur,
                            float pm, float dt, float c0, float dt_a0) {
  constexpr int TM = kSbWmmaConfigs[K].rows;
  constexpr int TR = kSbWmmaConfigs[K].replicas;
  constexpr int TK = kSbWmmaConfigs[K].depth;
  constexpr int stages = kSbWmmaConfigs[K].stages;
  constexpr int wm = kSbWmmaConfigs[K].row_warps;
  constexpr int wr = kSbWmmaConfigs[K].replica_warps;
  constexpr int mfrags = TM / (16 * wm);
  constexpr int rfrags = TR / (16 * wr);
  constexpr bool panels = kSbWmmaConfigs[K].panels;
  constexpr int stride = panels ? 16 : TK + 16;
  constexpr int stage_bytes = (TM + TR) * (panels ? TK : stride);
  const long long row = static_cast<long long>(blockIdx.x) * TM;
  const long long rep = (blockIdx.y + static_cast<long long>(gridDim.y) * blockIdx.z) * TR;
  if (rep >= d.replicas) {
    return;
  }
  extern __shared__ __align__(32) unsigned char storage[];
  auto* ring = reinterpret_cast<signed char*>(storage);
  const int warp = threadIdx.x / 32;
  const int mi = (warp % wm) * (16 * mfrags);
  const int ri = (warp / wm) * (16 * rfrags);
  using Acc = wmma::fragment<wmma::accumulator, 16, 16, 16, int>;
  Acc acc[mfrags][rfrags];
#pragma unroll
  for (int m = 0; m < mfrags; ++m) {
#pragma unroll
    for (int r = 0; r < rfrags; ++r) {
      wmma::fill_fragment(acc[m][r], 0);
    }
  }
  const int tiles = static_cast<int>(d.n_pad / TK);
#pragma unroll
  for (int t = 0; t < stages - 1; ++t) {
    if (t < tiles) {
      copy_stage<TM, TR, TK, panels>(ring + t * stage_bytes, j, s, row, rep, t * TK, d.n_pad,
                                     d.replicas);
    }
    __pipeline_commit();
  }
  for (int t = 0; t < tiles; ++t) {
    __pipeline_wait_prior(stages - 2);
    __syncthreads();
    const int next = t + stages - 1;
    if (next < tiles) {
      copy_stage<TM, TR, TK, panels>(ring + (next % stages) * stage_bytes, j, s, row, rep,
                                     static_cast<long long>(next) * TK, d.n_pad, d.replicas);
    }
    // Empty groups in the drain keep wait_prior valid even when tiles < stages.
    __pipeline_commit();
    auto* stage = ring + (t % stages) * stage_bytes;
#pragma unroll
    for (int k = 0; k < TK; k += 16) {
      // Odd K fragments start 16 bytes past a 32-byte boundary. Move their 16-byte
      // vectors into the trailing slot of each line for the aligned WMMA base pointer.
      const bool odd = !panels && k % 32 != 0;
      if (odd) {
        for (int line = threadIdx.x; line < TM + TR; line += blockDim.x) {
          auto* ptr = stage + line * stride;
          *reinterpret_cast<int4*>(ptr + TK) = *reinterpret_cast<const int4*>(ptr + k);
        }
        __syncthreads();
      }
      const int offset = panels ? k * (TM + TR) : (odd ? TK : k);
      wmma::fragment<wmma::matrix_a, 16, 16, 16, signed char, wmma::row_major> a[mfrags];
      wmma::fragment<wmma::matrix_b, 16, 16, 16, signed char, wmma::col_major> b[rfrags];
#pragma unroll
      for (int m = 0; m < mfrags; ++m) {
        wmma::load_matrix_sync(a[m], stage + (mi + m * 16) * stride + offset, stride);
      }
#pragma unroll
      for (int r = 0; r < rfrags; ++r) {
        wmma::load_matrix_sync(b[r], stage + (TM + ri + r * 16) * stride + offset, stride);
      }
#pragma unroll
      for (int m = 0; m < mfrags; ++m) {
#pragma unroll
        for (int r = 0; r < rfrags; ++r) {
          wmma::mma_sync(acc[m][r], a[m], b[r], acc[m][r]);
        }
      }
      if (odd) {
        __syncthreads();  // finish all WMMA loads before reusing the trailing slots
      }
    }
    __syncthreads();  // release this stage before the next iteration can overwrite it
  }
  __pipeline_wait_prior(0);
  __syncthreads();
  auto* field = reinterpret_cast<int*>(storage);
#pragma unroll
  for (int m = 0; m < mfrags; ++m) {
#pragma unroll
    for (int r = 0; r < rfrags; ++r) {
      auto* out = field + (ri + 16 * r) * (TM + 4) + mi + 16 * m;
      wmma::store_matrix_sync(out, acc[m][r], TM + 4, wmma::mem_col_major);
    }
  }
  __syncthreads();
  epilogue<Fused, TM, TR, wm * wr>(field, d, cur, row, rep, pm, dt, c0, dt_a0);
}

// CUDA function attributes are device-specific. Avoid repeated attribute writes and serialize
// first use by concurrent callers. The hot path needs only a current-device query.
template <int K, bool Fused>
void enable_shared(int bytes) {
  static std::mutex mutex;
  static std::map<int, bool> enabled;
  static thread_local int last_device = -1;
  int device = -1;
  SBMC_CUDA_CHECK(cudaGetDevice(&device));
  if (device != last_device) {
    std::lock_guard lock(mutex);
    if (!enabled[device]) {
      SBMC_CUDA_CHECK(cudaFuncSetAttribute(wmma_kernel<K, Fused>,
                                           cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
      enabled[device] = true;
    }
    last_device = device;
  }
}

template <int K, bool Fused>
void dispatch(int config, const signed char* j, const signed char* s, const SbInt8Device& d,
              int cur, float pm, float dt, float c0, float dt_a0, cudaStream_t stream) {
  if (config == K) {
    constexpr auto shape = kSbWmmaConfigs[K];
    constexpr int bytes = shape.shared_bytes();
    const auto g = sb_wmma_grid(K, d.n_pad, d.replicas);
    enable_shared<K, Fused>(bytes);
    wmma_kernel<K, Fused>
        <<<dim3(g.x, g.y, g.z), shape.row_warps * shape.replica_warps * 32, bytes, stream>>>(
            j, s, d, cur, pm, dt, c0, dt_a0);
    SBMC_CUDA_CHECK_LAUNCH();
  } else if constexpr (K + 1 < kSbWmmaConfigCount) {
    dispatch<K + 1, Fused>(config, j, s, d, cur, pm, dt, c0, dt_a0, stream);
  }
}
}  // namespace

void launch_sb_wmma_field(int config, const std::int8_t* j, const std::int8_t* s, std::int32_t* f,
                          std::int64_t n, std::int64_t n_pad, int replicas, cudaStream_t stream) {
  sb_wmma_check_launch("launch_sb_wmma_field", config, n_pad, replicas);
  SbInt8Device d;
  d.n = n;
  d.n_pad = n_pad;
  d.replicas = replicas;
  d.f = f;
  dispatch<0, false>(config, j, s, d, 0, 0, 0, 0, 0, stream);
}

void launch_sb_wmma_step(int config, const std::int8_t* j, const SbInt8Device& d, int cur, float pm,
                         float dt, float c0, float dt_a0, cudaStream_t stream) {
  sb_wmma_check_step(config, d);
  dispatch<0, true>(config, j, sb_fp32_signs(d, cur), d, cur, pm, dt, c0, dt_a0, stream);
}

}  // namespace sbmc::gpu::detail
