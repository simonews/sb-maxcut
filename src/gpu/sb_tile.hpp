// G3, dSB on the GPU with CUDA Tile C++ (phase 13): the INT8 product F = J s with ct::mma
// (int8 x int8 -> int32 on the Tensor Cores) fused with the update of dSB in one kernel per step,
// as a product of the engine of G1, G2 and G4 (D3: INT8 signs, INT32 field, the init, balance,
// copy and check kernels of sb_fp32.cu). Variant (c) of section 12.7 of the reference document
// (tile_fused = false) keeps only the product in Tile and updates with the kernels of the engine.
// Internal header of sbmc_gpu (CUDA types, no Tile types); also included by
// tests/gpu/test_sb_tile.cu. sb_tile.cu: the Tile kernels and their launches (sm_89 only, built
// only when 89 is in CMAKE_CUDA_ARCHITECTURES: SBMC_WITH_TILE); sb_tile_host.cpp: the checks of
// the launches and the product of the engine.
//
// Layout: the one of the engine (sb_fp32.hpp). J dense INT8, N_pad x N_pad, row-major and
// symmetric (upload_dense_j_int8, the matrix of G2); the signs, x, y and the best signs
// column-major N_pad x R, element (i, r) at i + r N_pad; e_acc and flag, R elements.
//
// Kernels (one Tile block per output tile, launched as <<<grid, 1>>>: the compiler chooses the
// threads of a block), templates on the index of their configuration in kSbTileConfigs. Block
// (bx, by, bz), of linear index b = bx + X (by + Y bz), computes the row tile p and the replica
// tile t given by sb_tile_block(b, X, T, G) (with G = 1, p = bx and t = by + Y bz): rows
// [p TM, p TM + TM) and replicas [t TR, t TR + TR) of the tile shape of the configuration:
//   acc = 0 (int32, TM x TR); for k < N_pad / TK: acc = ct::mma(J(bx, k), S(k, t), acc);
// the loop carries only acc (no loaded tile carried between iterations, no manual prefetch: the
// known issue of loops in Tile IR 13.4, section 12.6). Field kernel: acc stored into F for every
// row of the tile (the padding rows of J are 0, so are those of F) and the replicas r < R only.
// Fused step kernel: on acc, element by element, the epilogue of the step of the engine (see
// launch_sb_tile_step). The replica tiles use the true R through masked accesses (MD4): the views
// have the extents of the replicas of the tile, the gathers and the atomic on e_acc a mask
// r < R; no buffer of the engine changes.
#pragma once

#include <cuda_runtime_api.h>

#include <cstdint>
#include <span>

#include <sbmc/instance.hpp>
#include <sbmc/sb.hpp>
#include <sbmc/sb_gpu.hpp>

#include "gpu/resources.hpp"
#include "gpu/sb_fp32.hpp"

namespace sbmc::gpu {

// The configurations of the kernels (D4; F13-C5 for 3-10), fixed at compile time, in this
// order; chosen is an index of this table and the name is the value of --tile-config and of
// algorithm=. TM rows of J and of F, TR replicas, TK the depth of one ct::mma; the optimization
// hints of CUDA Tile C++ 13.4 (only where the table asks for one, see sb_tile.cu): occupancy, the
// desired active blocks per SM (0: no hint); warps, the worker warps per block (4: no hint, or 8);
// latency, on the loads of J and of the signs in the loop over K (0: no hint, else 1-10, a
// higher value may deepen the prefetch); group, the order of the blocks (1: the order of F13-R1;
// G > 1: groups of G row tiles, sb_tile_block). 0-2 are the shapes of F13-R1: 64x64x32 for many
// replicas (the tile of D4), 64x32x32 for few replicas, 32x32x32 for small n. 3-10 (F13-C5, with
// 8 worker warps as approved by Simone: with the default 4 the fused step kernel of 64x64x64,
// 64x64x128, 128x64x64, 128x64x128 and their o2, l8 and g8 variants uses the stack, from 16 bytes
// to about 1 KiB) change one factor at a time against 64x64x128w8: deeper tiles (rows of J read
// 64 or 128 bytes at a time), TM 128 (the signs reread half as often), the 8 warps on the shape
// 64x64x32, then one hint or the grouped order. Every kernel of every configuration has no stack,
// no local memory and at most 99 KiB of shared memory per block on sm_89 in the production and
// strict presets with the toolkit of the project (cuobjdump -res-usage, F13-R1 and F13-R5).
struct SbTileConfig {
  const char* name;
  int rows;       // TM
  int replicas;   // TR
  int depth;      // TK
  int occupancy;  // 0, or 1-32
  int warps;      // 4 or 8
  int latency;    // 0, or 1-10
  int group;      // 1, or a power of 2
};
inline constexpr int kSbTileConfigCount = 11;
inline constexpr SbTileConfig kSbTileConfigs[kSbTileConfigCount] = {
    {"64x64x32", 64, 64, 32, 0, 4, 0, 1},        // 0
    {"64x32x32", 64, 32, 32, 0, 4, 0, 1},        // 1
    {"32x32x32", 32, 32, 32, 0, 4, 0, 1},        // 2
    {"64x64x64w8", 64, 64, 64, 0, 8, 0, 1},      // 3
    {"64x64x128w8", 64, 64, 128, 0, 8, 0, 1},    // 4
    {"128x64x64w8", 128, 64, 64, 0, 8, 0, 1},    // 5
    {"128x64x128w8", 128, 64, 128, 0, 8, 0, 1},  // 6
    {"64x64x128w8o2", 64, 64, 128, 2, 8, 0, 1},  // 7
    {"64x64x32w8", 64, 64, 32, 0, 8, 0, 1},      // 8
    {"64x64x128w8l8", 64, 64, 128, 0, 8, 8, 1},  // 9
    {"64x64x128w8g8", 64, 64, 128, 0, 8, 0, 8},  // 10
};

// Functions shared by the Tile kernels and the host (the launches, the emulation, the tests): host
// and tile functions when the translation unit is compiled with -enable-tile.
#if defined(__CUDACC_TILE__)
#define SBMC_TILE_HOST_FUNCTION __host__ __tile__
#else
#define SBMC_TILE_HOST_FUNCTION
#endif

namespace detail {

constexpr bool sb_tile_power_of_two(int v) {
  return v > 0 && (v & (v - 1)) == 0;
}

constexpr bool sb_tile_configs_valid() {
  for (const SbTileConfig& c : kSbTileConfigs) {
    // Tile extents are powers of two; TM and TK divide N_pad, a multiple of 128.
    if (!sb_tile_power_of_two(c.rows) || !sb_tile_power_of_two(c.replicas) ||
        !sb_tile_power_of_two(c.depth) || 128 % c.rows != 0 || 128 % c.depth != 0) {
      return false;
    }
  }
  return true;
}
static_assert(sb_tile_configs_valid(), "TM and TK must be powers of two dividing 128");

constexpr bool sb_tile_hints_valid() {
  for (const SbTileConfig& c : kSbTileConfigs) {
    if (c.occupancy < 0 || c.occupancy > 32 || (c.warps != 4 && c.warps != 8) || c.latency < 0 ||
        c.latency > 10 || !sb_tile_power_of_two(c.group)) {
      return false;
    }
  }
  return true;
}
static_assert(sb_tile_hints_valid(),
              "occupancy 0 or 1-32, warps 4 or 8, latency 0 or 1-10, group a power of 2");

constexpr bool sb_tile_same_name(const char* a, const char* b) {
  for (; *a != '\0' && *a == *b; ++a, ++b) {
  }
  return *a == *b;
}

constexpr bool sb_tile_names_distinct() {
  for (int a = 0; a < kSbTileConfigCount; ++a) {
    for (int b = 0; b < a; ++b) {
      if (sb_tile_same_name(kSbTileConfigs[a].name, kSbTileConfigs[b].name)) {
        return false;
      }
    }
  }
  return true;
}
static_assert(sb_tile_names_distinct(), "the names of the configurations must be distinct");
static_assert(kSbFp32PadMultiple == 128, "the tile shapes assume N_pad a multiple of 128");

// Grid of the launches: x the row tiles N_pad / TM; the replica tiles T = ceil(R / TR) on y,
// min(T, 65535), and on z, ceil(T / y), so that every R accepted by the memory has its tiles;
// the blocks with t >= T return at once.
inline constexpr unsigned kSbTileMaxGridY = 65535;

struct SbTileGrid {
  unsigned x = 1;
  unsigned y = 1;
  unsigned z = 1;
  int replica_tiles = 1;  // T
};

// The block of linear index b = bx + X (by + Y bz) of a launch with X = row_tiles row tiles and
// T = replica_tiles replica tiles: the row tile and the replica tile it computes, or valid false
// for the blocks b >= X T, which return at once (the grid has X Y Z >= X T blocks). Group 1: the
// order of F13-R1, row = b mod X and tile = b / X (that is bx and by + Y bz). Group G > 1: the
// pairs in groups of G consecutive row tiles (the last group may be shorter), one group after the
// other; in a group the row varies faster than the replica tile, so that the G row tiles of J of
// a group are read by the blocks of every replica tile close in time. Every pair (row < X,
// tile < T) is the image of exactly one b < X T. Preconditions (not checked): b >= 0,
// row_tiles >= 1, replica_tiles >= 1, group >= 1, row_tiles * replica_tiles in int64.
struct SbTileBlock {
  long long row = 0;
  long long tile = 0;
  bool valid = false;
};

SBMC_TILE_HOST_FUNCTION constexpr SbTileBlock sb_tile_block(long long b, long long row_tiles,
                                                            long long replica_tiles,
                                                            int group) noexcept {
  SbTileBlock block;
  if (b >= row_tiles * replica_tiles) {
    return block;
  }
  block.valid = true;
  if (group == 1) {
    block.row = b % row_tiles;
    block.tile = b / row_tiles;
    return block;
  }
  const long long first = b / (group * replica_tiles) * group;  // first row tile of the group
  const long long left = row_tiles - first;
  const long long size = left < group ? left : group;  // rows of the group
  const long long within = b - first * replica_tiles;
  block.row = first + within % size;
  block.tile = within / size;
  return block;
}

// Preconditions (not checked): config in [0, K), n_pad a positive multiple of 128 in int32,
// replicas >= 1.
constexpr SbTileGrid sb_tile_grid(int config, std::int64_t n_pad, int replicas) noexcept {
  const SbTileConfig& c = kSbTileConfigs[config];
  const std::int64_t tiles = (std::int64_t{replicas} + c.replicas - 1) / c.replicas;
  const std::int64_t y = tiles < kSbTileMaxGridY ? tiles : kSbTileMaxGridY;
  SbTileGrid grid;
  grid.x = static_cast<unsigned>(n_pad / c.rows);
  grid.y = static_cast<unsigned>(y);
  grid.z = static_cast<unsigned>((tiles + y - 1) / y);
  grid.replica_tiles = static_cast<int>(tiles);
  return grid;
}

// The checks of the two launches below, on the host (shared with the host emulation of the
// kernels): InvalidArgument "<function>: ..." when config is outside [0, K), n_pad is not a
// positive multiple of 128 or exceeds 2^31 - 1, or replicas < 1; for the step
// ("launch_sb_tile_step: ..."), also when d.n is outside [1, d.n_pad].
void sb_tile_check_launch(const char* function, int config, std::int64_t n_pad, int replicas);
void sb_tile_check_step(int config, const SbInt8Device& d);

// The Tile kernels of sb_tile.cu, launched on `stream` and checked with SBMC_CUDA_CHECK_LAUNCH;
// no synchronization. Defined only in the builds with SBMC_WITH_TILE. Every configuration gives
// the same results: the product is exact and the epilogue is the same code.
//
// f (column-major n_pad x R, stride n_pad) = J s, J n_pad x n_pad and s n_pad x R INT8, with the
// tile shape `config`: every row of the replicas r < R written (padding rows 0 when the padding
// rows of J are 0), the elements of f beyond replica R - 1 never touched.
void launch_sb_tile_field(int config, const std::int8_t* j, const std::int8_t* s, std::int32_t* f,
                          std::int64_t n_pad, int replicas, cudaStream_t stream);

// The step of the engine for the rows i < n and the replicas r < R of d, with F = J s[cur]
// computed in registers and never stored: e_acc[r] += sum_i (int64)s[cur](i, r) (int64)F(i, r)
// (one masked 64-bit atomic per block and replica); where flag[r], best(i, r) =
// (int8)s[1 - cur](i, r), read before the write below; y = y + dt (c0 F - pm x); x = x + dt_a0 y;
// the walls of sb_update; s[1 - cur](i, r) = sb_sign(x). The same operations, in the same order
// and with the same types as sb_update (B2); no explicit ct::fma (with --fmad=true the front end
// may contract them, as in the SIMT kernels). Rows i >= n and replicas r >= R are never written;
// best is rewritten with its own value where flag[r] is 0 (MD5). InvalidArgument as above.
void launch_sb_tile_step(int config, const std::int8_t* j, const SbInt8Device& d, int cur, float pm,
                         float dt, float c0, float dt_a0, cudaStream_t stream);

}  // namespace detail

// The product of G3 (kFused) and of variant (c) (!kFused) for the engine of sb_fp32_host.cpp: it
// owns J (INT8, as G2) and the chosen tile shape. run computes the field with the Tile product
// (final evaluation and device check of both, every step of (c)); with kFused, step replaces the
// product and the step kernel of the engine in the loop of the steps (MD2). The choice in prep
// (MD3): tile_config -1, for every shape one unmeasured and three measured runs (EventTimer on
// the stream), the cost is the minimum, the smallest cost wins, the smallest index on ties; G3
// measures the fused step on the true state (prepare_step; the engine then runs the init
// again), (c) the field (prepare). The static members are the parts of the preconditions that
// depend on the product.
template <bool kFused>
class TileProduct {
 public:
  using S = std::int8_t;
  using F = std::int32_t;
  static constexpr const char* kRun = "run_sb_gpu_tile";
  struct Plan {};
  // (c), after the checks common to G1, G2 and G4: -1 <= tile_config <= K - 1.
  static void check_options(const SbGpuOptions& options, const SbParams& params);
  // (f): the checks of G2 (weights in INT8, L <= 2^31 - 1).
  static Plan check_instance(const Instance& inst, const SbGpuOptions& options);
  // (h0): a build with the Tile kernels.
  static void check_build();
  // (h1), after (h): compute capability 8.9.
  static void check_device(int device);
  // (i): sb_int8_device_bytes, the bytes of G2.
  static std::int64_t device_bytes(const Plan& plan, std::int64_t n_pad, int replicas, int steps);

  TileProduct(const Instance& inst, const Plan& plan, std::int64_t n_pad, int replicas,
              const SbGpuOptions& options, std::span<const std::int8_t> dense_rows,
              cudaStream_t stream);
  // (c): the choice of the shape on the field.
  void prepare(const S* s, F* f)
    requires(!kFused);
  // G3: the choice of the shape on the fused step with cur = 0 and pm0 = p[0].
  void prepare_step(const detail::SbDevice<S, F>& d, float pm0, float dt, float c0, float dt_a0,
                    cudaStream_t stream)
    requires kFused;
  void run(const S* s, F* f) const;
  // G3: step m on s[cur] (pm = p[m]).
  void step(const detail::SbDevice<S, F>& d, int cur, int m, float pm, float dt, float c0,
            float dt_a0, cudaStream_t stream) const
    requires kFused;
  SbGpuReport report() const;

 private:
  // The choice of the shape: forced, or measured with run_once (one launch of shape chosen_).
  template <class Run>
  void choose(const Run& run_once);

  DeviceBuffer<std::int8_t> j_;
  std::int64_t n_pad_;
  int replicas_;
  cudaStream_t stream_;
  int forced_;
  int chosen_ = 0;
  int candidates_ = 1;
  double tuning_ms_ = 0.0;
};

}  // namespace sbmc::gpu
