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
// threads of a block). Block (bx, by, bz) computes rows [bx TM, bx TM + TM) and replicas
// [t TR, t TR + TR), t = by + gridDim.y bz, of the tile shape `config` of kSbTileConfigs:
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

// The tile shapes of the kernels (D4), fixed at compile time, in this order; chosen is an index
// of this table. TM rows of J and of F, TR replicas, TK the depth of one ct::mma. On sm_89, built
// with the toolkit of the project (cuobjdump -res-usage, F13-R1): every kernel of every shape has
// no stack and no local memory. 64x64x32 for many replicas (the tile of D4); 64x32x32 for few
// replicas, with fewer registers; 32x32x32 for small n, with twice the row blocks.
struct SbTileConfig {
  const char* name;
  int rows;      // TM
  int replicas;  // TR
  int depth;     // TK
};
inline constexpr int kSbTileConfigCount = 3;
inline constexpr SbTileConfig kSbTileConfigs[kSbTileConfigCount] = {
    {"64x64x32", 64, 64, 32},
    {"64x32x32", 64, 32, 32},
    {"32x32x32", 32, 32, 32},
};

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
// no synchronization. Defined only in the builds with SBMC_WITH_TILE.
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
