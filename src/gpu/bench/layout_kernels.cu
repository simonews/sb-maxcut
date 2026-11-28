// Kernels of sbmc_bench layout (src/gpu/bench/layout.hpp): the data, the dSB update with the
// reduction per replica, the transposes and the packing of the signs, in both layouts.
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>

#include <sbmc/sb.hpp>

#include "gpu/bench/layout.hpp"
#include "gpu/check.hpp"

namespace sbmc::gpu::bench {
namespace {

constexpr int kThreads = 256;
constexpr int kBlocksPerSm = 8;  // grid-stride kernels: at most 8 blocks of 256 threads per SM
constexpr int kTile = 32;
constexpr int kTileRows = 8;
constexpr unsigned kFullMask = 0xffffffffu;

int grid_for(std::int64_t work, int sm_count) {
  const std::int64_t blocks = (work + kThreads - 1) / kThreads;
  return static_cast<int>(std::max<std::int64_t>(
      1, std::min<std::int64_t>(blocks, std::int64_t{kBlocksPerSm} * std::max(1, sm_count))));
}

__device__ std::int64_t global_thread() {
  return static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
}

__device__ std::int64_t grid_threads() {
  return static_cast<std::int64_t>(gridDim.x) * blockDim.x;
}

// (i, r) of flat element e of the layout.
__device__ void element_of(Layout layout, std::int64_t e, std::int64_t n_pad, int replicas,
                           std::int64_t& i, std::int64_t& r) {
  if (layout == Layout::col) {
    i = e % n_pad;
    r = e / n_pad;
  } else {
    i = e / replicas;
    r = e % replicas;
  }
}

__global__ void fill_signs_kernel(Layout layout, std::int64_t n, std::int64_t n_pad, int replicas,
                                  std::int8_t* s_i8, float* s_f32) {
  const std::int64_t total = n_pad * replicas;
  for (std::int64_t e = global_thread(); e < total; e += grid_threads()) {
    std::int64_t i = 0;
    std::int64_t r = 0;
    element_of(layout, e, n_pad, replicas, i, r);
    const std::int8_t s = i < n ? sign_value(r, i) : std::int8_t{0};
    if (s_i8 != nullptr) {
      s_i8[e] = s;
    }
    if (s_f32 != nullptr) {
      s_f32[e] = static_cast<float>(s);
    }
  }
}

__global__ void fill_state_kernel(Layout layout, std::int64_t n, std::int64_t n_pad, int replicas,
                                  float* x, float* y) {
  const std::int64_t total = n_pad * replicas;
  for (std::int64_t e = global_thread(); e < total; e += grid_threads()) {
    std::int64_t i = 0;
    std::int64_t r = 0;
    element_of(layout, e, n_pad, replicas, i, r);
    x[e] = i < n ? position_value(r, i) : 0.0f;
    y[e] = i < n ? momentum_value(r, i) : 0.0f;
  }
}

__global__ void fill_field_kernel(Layout layout, std::int64_t n, std::int64_t n_pad, int replicas,
                                  std::int32_t bound, std::int32_t* f_i32, float* f_f32) {
  const std::int64_t total = n_pad * replicas;
  for (std::int64_t e = global_thread(); e < total; e += grid_threads()) {
    std::int64_t i = 0;
    std::int64_t r = 0;
    element_of(layout, e, n_pad, replicas, i, r);
    const std::int32_t f = i < n ? field_value(r, i, bound) : 0;
    if (f_i32 != nullptr) {
      f_i32[e] = f;
    }
    if (f_f32 != nullptr) {
      f_f32[e] = static_cast<float>(f);
    }
  }
}

__global__ void int8_to_float_kernel(const std::int8_t* in, float* out, std::int64_t count) {
  for (std::int64_t e = global_thread(); e < count; e += grid_threads()) {
    out[e] = static_cast<float>(in[e]);
  }
}

// --- The update ------------------------------------------------------------------------------

__device__ long long product_of(float s, float f) {
  return static_cast<long long>(s) * static_cast<long long>(f);
}

__device__ long long product_of(std::int8_t s, std::int32_t f) {
  return static_cast<long long>(s) * static_cast<long long>(f);
}

__device__ float sign_out(float x, bool real, float /*tag*/) {
  return real ? static_cast<float>(sb_sign(x)) : 0.0f;
}

__device__ std::int8_t sign_out(float x, bool real, std::int8_t /*tag*/) {
  return real ? sb_sign(x) : std::int8_t{0};
}

// One element: the dSB step, the new sign, and its term of e_r.
template <class Field, class Sign>
__device__ long long update_element(std::int64_t e, bool real, const UpdateParams& params, float* x,
                                    float* y, const Field* field, const Sign* s, Sign* s_out) {
  float xe = x[e];
  float ye = y[e];
  const Field f = field[e];
  sb_update(xe, ye, static_cast<float>(f), params.p, params.dt, params.c0, params.dt_a0);
  x[e] = xe;
  y[e] = ye;
  s_out[e] = sign_out(xe, real, Sign{});
  return product_of(s[e], f);
}

__device__ long long warp_sum(long long value) {
  for (int offset = 16; offset > 0; offset /= 2) {
    value += __shfl_down_sync(kFullMask, value, offset);
  }
  return value;
}

// col: blockIdx.y is the replica, blockIdx.x a chunk of kUpdateChunk rows.
template <class Field, class Sign>
__global__ void update_col_kernel(std::int64_t n, std::int64_t n_pad, UpdateParams params, float* x,
                                  float* y, const Field* field, const Sign* s, Sign* s_out,
                                  long long* e_accumulate, long long* e_clear) {
  __shared__ long long partial[kThreads / 32];
  const std::int64_t r = blockIdx.y;
  const std::int64_t first = static_cast<std::int64_t>(blockIdx.x) * kUpdateChunk;
  const std::int64_t last = min(first + kUpdateChunk, n_pad);
  long long sum = 0;
  for (std::int64_t i = first + threadIdx.x; i < last; i += blockDim.x) {
    sum += update_element(i + r * n_pad, i < n, params, x, y, field, s, s_out);
  }
  sum = warp_sum(sum);
  const int lane = static_cast<int>(threadIdx.x % 32);
  const int warp = static_cast<int>(threadIdx.x / 32);
  if (lane == 0) {
    partial[warp] = sum;
  }
  __syncthreads();
  if (warp == 0) {
    sum = lane < kThreads / 32 ? partial[lane] : 0;
    sum = warp_sum(sum);
    if (lane == 0) {
      atomicAdd(reinterpret_cast<unsigned long long*>(e_accumulate + r),
                static_cast<unsigned long long>(sum));
      if (e_clear != nullptr && blockIdx.x == 0) {
        e_clear[r] = 0;
      }
    }
  }
}

// row: a flat grid of `stride` active threads, stride a multiple of R: thread t handles the
// elements t, t + stride, ..., all of replica t mod R.
template <class Field, class Sign>
__global__ void update_row_kernel(std::int64_t n, std::int64_t n_pad, int replicas,
                                  std::int64_t stride, UpdateParams params, float* x, float* y,
                                  const Field* field, const Sign* s, Sign* s_out,
                                  long long* e_accumulate, long long* e_clear) {
  const std::int64_t t = global_thread();
  const bool active = t < stride;
  const std::int64_t total = n_pad * replicas;
  long long sum = 0;
  if (active) {
    for (std::int64_t e = t; e < total; e += stride) {
      sum += update_element(e, e / replicas < n, params, x, y, field, s, s_out);
    }
    if (e_clear != nullptr && t < replicas) {
      e_clear[t] = 0;
    }
  }
  // Lanes with the same replica: their sum goes to the lowest of them, which adds it to e_r.
  const int key = active ? static_cast<int>(t % replicas) : -1;
  const unsigned peers = __match_any_sync(kFullMask, key);
  const int lane = static_cast<int>(threadIdx.x % 32);
  long long total_of_peers = 0;
  for (int source = 0; source < 32; ++source) {
    const long long value = __shfl_sync(kFullMask, sum, source);
    if (((peers >> source) & 1u) != 0) {
      total_of_peers += value;
    }
  }
  if (active && lane == __ffs(static_cast<int>(peers)) - 1) {
    atomicAdd(reinterpret_cast<unsigned long long*>(e_accumulate + key),
              static_cast<unsigned long long>(total_of_peers));
  }
}

template <class Field, class Sign>
void launch_update(Layout layout, std::int64_t n, std::int64_t n_pad, int replicas,
                   const UpdateParams& params, float* x, float* y, const Field* field,
                   const Sign* s, Sign* s_out, long long* e_accumulate, long long* e_clear,
                   int sm_count, cudaStream_t stream) {
  if (layout == Layout::col) {
    const dim3 grid(static_cast<unsigned>((n_pad + kUpdateChunk - 1) / kUpdateChunk),
                    static_cast<unsigned>(replicas));
    update_col_kernel<<<grid, kThreads, 0, stream>>>(n, n_pad, params, x, y, field, s, s_out,
                                                     e_accumulate, e_clear);
  } else {
    // At most the threads that fit on the device at once (2048 per SM), at least R, and not more
    // than about one per 4 elements; rounded down to a multiple of R.
    const std::int64_t total = n_pad * replicas;
    const std::int64_t wanted = std::max<std::int64_t>(
        replicas,
        std::min<std::int64_t>(std::int64_t{2048} * std::max(1, sm_count), (total + 3) / 4));
    const std::int64_t stride = std::max<std::int64_t>(1, wanted / replicas) * replicas;
    const auto blocks = static_cast<unsigned>((stride + kThreads - 1) / kThreads);
    update_row_kernel<<<blocks, kThreads, 0, stream>>>(n, n_pad, replicas, stride, params, x, y,
                                                       field, s, s_out, e_accumulate, e_clear);
  }
  SBMC_CUDA_CHECK_LAUNCH();
}

// --- Transposes and pack ----------------------------------------------------------------------

template <class T>
__global__ void transpose_kernel(const T* in, T* out, std::int64_t rows, std::int64_t cols) {
  __shared__ T tile[kTile][kTile + 1];
  const std::int64_t row0 = static_cast<std::int64_t>(blockIdx.y) * kTile;
  const std::int64_t col0 = static_cast<std::int64_t>(blockIdx.x) * kTile;
  for (int k = static_cast<int>(threadIdx.y); k < kTile; k += kTileRows) {
    const std::int64_t row = row0 + k;
    const std::int64_t col = col0 + threadIdx.x;
    if (row < rows && col < cols) {
      tile[k][threadIdx.x] = in[row * cols + col];
    }
  }
  __syncthreads();
  for (int k = static_cast<int>(threadIdx.y); k < kTile; k += kTileRows) {
    const std::int64_t out_row = col0 + k;            // a column of `in`
    const std::int64_t out_col = row0 + threadIdx.x;  // a row of `in`
    if (out_row < cols && out_col < rows) {
      out[out_row * rows + out_col] = tile[threadIdx.x][k];
    }
  }
}

template <class T>
void launch_transpose(const T* in, T* out, std::int64_t rows, std::int64_t cols,
                      cudaStream_t stream) {
  const dim3 grid(static_cast<unsigned>((cols + kTile - 1) / kTile),
                  static_cast<unsigned>((rows + kTile - 1) / kTile));
  transpose_kernel<T><<<grid, dim3(kTile, kTileRows), 0, stream>>>(in, out, rows, cols);
  SBMC_CUDA_CHECK_LAUNCH();
}

// col: one warp per word; lane k reads spin 32 w + k of replica r.
__global__ void pack_col_kernel(const std::int8_t* s, std::uint32_t* words, std::int64_t n_pad,
                                int replicas) {
  const std::int64_t per_replica = n_pad / 32;
  const std::int64_t total = per_replica * replicas;
  const int lane = static_cast<int>(threadIdx.x % 32);
  const std::int64_t warps = grid_threads() / 32;
  for (std::int64_t word = global_thread() / 32; word < total; word += warps) {
    const std::int64_t r = word / per_replica;
    const std::int64_t w = word % per_replica;
    const unsigned bits = __ballot_sync(kFullMask, s[r * n_pad + 32 * w + lane] < 0);
    if (lane == 0) {
      words[word] = bits;
    }
  }
}

// row: one thread per word, consecutive threads on consecutive replicas.
__global__ void pack_row_kernel(const std::int8_t* s, std::uint32_t* words, std::int64_t n_pad,
                                int replicas) {
  const std::int64_t per_replica = n_pad / 32;
  const std::int64_t total = per_replica * replicas;
  for (std::int64_t t = global_thread(); t < total; t += grid_threads()) {
    const std::int64_t r = t % replicas;
    const std::int64_t w = t / replicas;
    const std::int8_t* const first = s + 32 * w * replicas + r;
    std::uint32_t bits = 0;
    for (int k = 0; k < 32; ++k) {
      bits |= static_cast<std::uint32_t>(first[k * replicas] < 0) << k;
    }
    words[r * per_replica + w] = bits;
  }
}

}  // namespace

void launch_fill_signs(Layout layout, std::int64_t n, std::int64_t n_pad, int replicas,
                       std::int8_t* s_i8, float* s_f32, int sm_count, cudaStream_t stream) {
  fill_signs_kernel<<<grid_for(n_pad * replicas, sm_count), kThreads, 0, stream>>>(
      layout, n, n_pad, replicas, s_i8, s_f32);
  SBMC_CUDA_CHECK_LAUNCH();
}

void launch_fill_state(Layout layout, std::int64_t n, std::int64_t n_pad, int replicas, float* x,
                       float* y, int sm_count, cudaStream_t stream) {
  fill_state_kernel<<<grid_for(n_pad * replicas, sm_count), kThreads, 0, stream>>>(layout, n, n_pad,
                                                                                   replicas, x, y);
  SBMC_CUDA_CHECK_LAUNCH();
}

void launch_fill_field(Layout layout, std::int64_t n, std::int64_t n_pad, int replicas,
                       std::int32_t bound, std::int32_t* f_i32, float* f_f32, int sm_count,
                       cudaStream_t stream) {
  fill_field_kernel<<<grid_for(n_pad * replicas, sm_count), kThreads, 0, stream>>>(
      layout, n, n_pad, replicas, bound, f_i32, f_f32);
  SBMC_CUDA_CHECK_LAUNCH();
}

void launch_int8_to_float(const std::int8_t* in, float* out, std::size_t count, int sm_count,
                          cudaStream_t stream) {
  const auto total = static_cast<std::int64_t>(count);
  int8_to_float_kernel<<<grid_for(total, sm_count), kThreads, 0, stream>>>(in, out, total);
  SBMC_CUDA_CHECK_LAUNCH();
}

void launch_update_f32(Layout layout, std::int64_t n, std::int64_t n_pad, int replicas,
                       const UpdateParams& params, float* x, float* y, const float* field,
                       const float* s, float* s_out, long long* e_accumulate, long long* e_clear,
                       int sm_count, cudaStream_t stream) {
  launch_update(layout, n, n_pad, replicas, params, x, y, field, s, s_out, e_accumulate, e_clear,
                sm_count, stream);
}

void launch_update_i32(Layout layout, std::int64_t n, std::int64_t n_pad, int replicas,
                       const UpdateParams& params, float* x, float* y, const std::int32_t* field,
                       const std::int8_t* s, std::int8_t* s_out, long long* e_accumulate,
                       long long* e_clear, int sm_count, cudaStream_t stream) {
  launch_update(layout, n, n_pad, replicas, params, x, y, field, s, s_out, e_accumulate, e_clear,
                sm_count, stream);
}

void launch_transpose_s8(const std::int8_t* in, std::int8_t* out, std::int64_t rows,
                         std::int64_t cols, cudaStream_t stream) {
  launch_transpose(in, out, rows, cols, stream);
}

void launch_transpose_i32(const std::int32_t* in, std::int32_t* out, std::int64_t rows,
                          std::int64_t cols, cudaStream_t stream) {
  launch_transpose(in, out, rows, cols, stream);
}

void launch_pack(Layout layout, const std::int8_t* s, std::uint32_t* words, std::int64_t n_pad,
                 int replicas, int sm_count, cudaStream_t stream) {
  const std::int64_t total = n_pad / 32 * replicas;
  if (layout == Layout::col) {
    pack_col_kernel<<<grid_for(total * 32, sm_count), kThreads, 0, stream>>>(s, words, n_pad,
                                                                             replicas);
  } else {
    pack_row_kernel<<<grid_for(total, sm_count), kThreads, 0, stream>>>(s, words, n_pad, replicas);
  }
  SBMC_CUDA_CHECK_LAUNCH();
}

}  // namespace sbmc::gpu::bench
