// The CUDA Tile kernels of G3 (src/gpu/sb_tile.hpp, namespace detail): the field F = J s with
// ct::mma and the fused step of dSB. Compiled only for sm_89 with -enable-tile (target
// sbmc_gpu_tile of src/gpu/CMakeLists.txt) and the options of sbmc::flags: in the strict presets
// --fmad=false reaches the Tile code too, so the update has no FMA. The launches check their
// arguments on the host (sb_tile_check_launch, sb_tile_host.cpp) and compute the grid with
// sb_tile_grid (sb_tile.hpp), both shared with the host emulation of the kernels.
//
// Views (CUDA Tile C++ 13.4, ct::tensor_span and ct::partition_view). Every block offsets the
// base pointers by its row tile (J) or by its replica tile (signs, x, y, best, F, e_acc, flag)
// in int64 scalar arithmetic, so that the 32-bit offsets of a view stay below TR N_pad
// (resp. TM N_pad) elements whatever N_pad R is; count = min(TR, R - t TR) are the replicas of
// the tile. J: rows of the tile, extents (TM, N_pad), row-major (layout_right). Signs of the
// product: extents (N_pad, count), column-major (layout_left: column stride N_pad), tiles TK x TR
// loaded masked (replicas >= count read as 0). F: extents (N_pad, count), column-major, stored
// masked. Epilogue of the fused step: extents (n, count) with strides (1, N_pad)
// (layout_strided), so that the masked loads give 0 and the masked stores skip the rows i >= n
// and the replicas >= count; e_acc and flag through tiles of TR pointers with the mask
// lane < count. The memory model of CUDA Tile C++ runs a tile block as one thread of execution
// whose API calls are sequenced; the end of every memory operation of a call synchronizes with
// the end of the call: a load sequenced before a store to the same element of the same block
// happens before it. The fused step relies on it for s[1 - cur] (read for the copy of the best
// signs, then overwritten) and for x and y.
//
// Exactness: J and the signs are INT8, acc INT32. Every partial sum of a row has |.| <= L and
// the engine requires L <= 2^31 - 1 (precondition (f) of G2 and G3), so the saturation of IMMA
// (.SAT) never happens and acc is the exact F in any order of the sums. The energy terms are
// int64 products, summed exactly in any order.
#include <cuda_runtime.h>
#include <cuda_tile.h>

#include <cstdint>

#include "gpu/check.hpp"
#include "gpu/sb_tile.hpp"

namespace sbmc::gpu::detail {

namespace ct = cuda::tiles;

// J s for the tile shape TM x TR x TK.
template <int TM, int TR, int TK>
__tile_global__ void sb_tile_field_kernel(const std::int8_t* j_in, const std::int8_t* s_in,
                                          std::int32_t* f_in, int n_pad_in, int replicas,
                                          int replica_tiles) {
  using namespace ct::literals;
  const auto block = ct::bid();
  const auto grid = ct::num_blocks();
  const long long tile = static_cast<long long>(block.y) + static_cast<long long>(grid.y) * block.z;
  if (tile >= replica_tiles) {
    return;
  }
  const int n_pad = ct::assume_divisible(n_pad_in, 128_ic);
  const long long first = tile * TR;
  const int left = replicas - static_cast<int>(first);
  const int count = left < TR ? left : TR;
  const long long column = first * n_pad;
  const std::int8_t* j =
      ct::assume_aligned(j_in + static_cast<long long>(block.x) * TM * n_pad, 16_ic);
  const std::int8_t* s = ct::assume_aligned(s_in + column, 16_ic);
  std::int32_t* f = ct::assume_aligned(f_in + column, 16_ic);

  const auto j_view = ct::partition_view{
      ct::tensor_span{j, ct::extents{ct::integral_constant<TM>{}, n_pad}}, ct::shape<TM, TK>{}};
  const auto s_view = ct::partition_view{
      ct::tensor_span{s, ct::extents{n_pad, count}, ct::layout_left{}}, ct::shape<TK, TR>{}};
  const auto f_view = ct::partition_view{
      ct::tensor_span{f, ct::extents{n_pad, count}, ct::layout_left{}}, ct::shape<TM, TR>{}};

  auto acc = ct::zeros<ct::tile<std::int32_t, ct::shape<TM, TR>>>();
  for (auto k : ct::irange(0, n_pad / TK)) {
    acc = ct::mma(j_view.load(0, k), s_view.load_masked(k, 0), acc);
  }
  f_view.store_masked(acc, block.x, 0);
}

// The fused step: the loop of sb_tile_field_kernel, then the epilogue on acc.
template <int TM, int TR, int TK>
__tile_global__ void sb_tile_step_kernel(const std::int8_t* j_in, const std::int8_t* s_now_in,
                                         std::int8_t* s_next_in, float* x_in, float* y_in,
                                         std::int8_t* best_in, long long* e_acc_in,
                                         const unsigned char* flag_in, int n, int n_pad_in,
                                         int replicas, int replica_tiles, float pm, float dt,
                                         float c0, float dt_a0) {
  using namespace ct::literals;
  using Float = ct::tile<float, ct::shape<TM, TR>>;
  using Sign = ct::tile<std::int8_t, ct::shape<TM, TR>>;
  const auto block = ct::bid();
  const auto grid = ct::num_blocks();
  const long long tile = static_cast<long long>(block.y) + static_cast<long long>(grid.y) * block.z;
  if (tile >= replica_tiles) {
    return;
  }
  const int n_pad = ct::assume_divisible(n_pad_in, 128_ic);
  const long long first = tile * TR;
  const int left = replicas - static_cast<int>(first);
  const int count = left < TR ? left : TR;
  const long long column = first * n_pad;
  const std::int8_t* j =
      ct::assume_aligned(j_in + static_cast<long long>(block.x) * TM * n_pad, 16_ic);
  const std::int8_t* s_now = ct::assume_aligned(s_now_in + column, 16_ic);
  std::int8_t* s_next = ct::assume_aligned(s_next_in + column, 16_ic);
  float* x = ct::assume_aligned(x_in + column, 16_ic);
  float* y = ct::assume_aligned(y_in + column, 16_ic);
  std::int8_t* best = ct::assume_aligned(best_in + column, 16_ic);

  // F = J s(m) for the tile, in registers.
  const auto j_view = ct::partition_view{
      ct::tensor_span{j, ct::extents{ct::integral_constant<TM>{}, n_pad}}, ct::shape<TM, TK>{}};
  const auto s_view = ct::partition_view{
      ct::tensor_span{s_now, ct::extents{n_pad, count}, ct::layout_left{}}, ct::shape<TK, TR>{}};
  auto acc = ct::zeros<ct::tile<std::int32_t, ct::shape<TM, TR>>>();
  for (auto k : ct::irange(0, n_pad / TK)) {
    acc = ct::mma(j_view.load(0, k), s_view.load_masked(k, 0), acc);
  }

  // The rows i < n and the replicas of the tile.
  const auto state = ct::layout_strided_mapping{ct::extents{n, count}, ct::strides{1_ic, n_pad}};
  const auto shape = ct::shape<TM, TR>{};
  const auto now_view = ct::partition_view{ct::tensor_span{s_now, state}, shape};
  const auto next_view = ct::partition_view{ct::tensor_span{s_next, state}, shape};
  const auto x_view = ct::partition_view{ct::tensor_span{x, state}, shape};
  const auto y_view = ct::partition_view{ct::tensor_span{y, state}, shape};
  const auto best_view = ct::partition_view{ct::tensor_span{best, state}, shape};
  const unsigned row_tile = block.x;
  const auto lane = ct::iota<ct::tile<int, ct::shape<TR>>>();
  const auto in_range = lane < count;

  // The energy term of s(m): sum over the rows of (int64)s (int64)F, one atomic per replica.
  const auto terms = ct::element_cast<long long>(now_view.load_masked(row_tile, 0)) *
                     ct::element_cast<long long>(acc);
  const auto energy = ct::reshape<ct::shape<TR>>(ct::sum(terms, 0_ic));
  (void)ct::atomic_add_masked(e_acc_in + first + lane, energy, in_range,
                              ct::memory_order_relaxed_t{}, ct::thread_scope_device_t{});

  // Where flag[r]: best = (int8)s(m - 1), read from s[1 - cur] before s(m + 1) replaces it.
  const auto flags =
      ct::load_masked(flag_in + first + lane, in_range, static_cast<unsigned char>(0));
  const auto copy = ct::reshape<ct::shape<1, TR>>(flags != static_cast<unsigned char>(0));
  const auto previous = next_view.load_masked(row_tile, 0);
  best_view.store_masked(ct::select(copy, previous, best_view.load_masked(row_tile, 0)), row_tile,
                         0);

  // sb_update (sbmc/sb.hpp) element by element, the same operations in the same order.
  const auto field = ct::element_cast<float>(acc);
  auto xv = x_view.load_masked(row_tile, 0);
  auto yv = y_view.load_masked(row_tile, 0);
  yv = yv + dt * (c0 * field - pm * xv);
  xv = xv + dt_a0 * yv;
  const auto wall = (xv > 1.0f) || (xv < -1.0f);
  xv = ct::select(wall, ct::select(xv < 0.0f, ct::full<Float>(-1.0f), ct::full<Float>(1.0f)), xv);
  yv = ct::select(wall, ct::zeros<Float>(), yv);
  x_view.store_masked(xv, row_tile, 0);
  y_view.store_masked(yv, row_tile, 0);
  // sb_sign: -1 for x < 0, +1 otherwise (also x = 0).
  next_view.store_masked(ct::select(xv < 0.0f, ct::full<Sign>(-1), ct::full<Sign>(1)), row_tile, 0);
}

namespace {

template <int kConfig>
void field_for(const std::int8_t* j, const std::int8_t* s, std::int32_t* f, std::int64_t n_pad,
               int replicas, cudaStream_t stream) {
  constexpr SbTileConfig c = kSbTileConfigs[kConfig];
  const SbTileGrid grid = sb_tile_grid(kConfig, n_pad, replicas);
  sb_tile_field_kernel<c.rows, c.replicas, c.depth><<<dim3(grid.x, grid.y, grid.z), 1, 0, stream>>>(
      j, s, f, static_cast<int>(n_pad), replicas, grid.replica_tiles);
  SBMC_CUDA_CHECK_LAUNCH();
}

template <int kConfig>
void step_for(const std::int8_t* j, const SbInt8Device& d, int cur, float pm, float dt, float c0,
              float dt_a0, cudaStream_t stream) {
  constexpr SbTileConfig c = kSbTileConfigs[kConfig];
  const SbTileGrid grid = sb_tile_grid(kConfig, d.n_pad, d.replicas);
  sb_tile_step_kernel<c.rows, c.replicas, c.depth><<<dim3(grid.x, grid.y, grid.z), 1, 0, stream>>>(
      j, sb_fp32_signs(d, cur), sb_fp32_signs(d, 1 - cur), d.x, d.y, d.best, d.e_acc, d.flag,
      static_cast<int>(d.n), static_cast<int>(d.n_pad), d.replicas, grid.replica_tiles, pm, dt, c0,
      dt_a0);
  SBMC_CUDA_CHECK_LAUNCH();
}

static_assert(kSbTileConfigCount == 3, "update the dispatch of the launches");

}  // namespace

void launch_sb_tile_field(int config, const std::int8_t* j, const std::int8_t* s, std::int32_t* f,
                          std::int64_t n_pad, int replicas, cudaStream_t stream) {
  sb_tile_check_launch("launch_sb_tile_field", config, n_pad, replicas);
  switch (config) {
    case 0:
      field_for<0>(j, s, f, n_pad, replicas, stream);
      break;
    case 1:
      field_for<1>(j, s, f, n_pad, replicas, stream);
      break;
    default:
      field_for<2>(j, s, f, n_pad, replicas, stream);
      break;
  }
}

void launch_sb_tile_step(int config, const std::int8_t* j, const SbInt8Device& d, int cur, float pm,
                         float dt, float c0, float dt_a0, cudaStream_t stream) {
  sb_tile_check_step(config, d);
  switch (config) {
    case 0:
      step_for<0>(j, d, cur, pm, dt, c0, dt_a0, stream);
      break;
    case 1:
      step_for<1>(j, d, cur, pm, dt, c0, dt_a0, stream);
      break;
    default:
      step_for<2>(j, d, cur, pm, dt, c0, dt_a0, stream);
      break;
  }
}

}  // namespace sbmc::gpu::detail
