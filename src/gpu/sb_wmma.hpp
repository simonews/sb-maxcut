// Classic CUDA WMMA product and fused dSB step. Internal interface of the GPU engine.
#pragma once

#include <cuda_runtime_api.h>

#include <cstdint>
#include <span>
#include <string_view>

#include <sbmc/instance.hpp>
#include <sbmc/sb.hpp>
#include <sbmc/sb_gpu.hpp>

#include "gpu/resources.hpp"
#include "gpu/sb_fp32.hpp"

namespace sbmc::gpu {

struct SbWmmaConfig {
  const char* name;
  int rows;
  int replicas;
  int depth;
  int row_warps;
  int replica_warps;
  int stages;
  bool panels;

  constexpr int shared_bytes() const {
    const int operands = stages * (rows + replicas) * (panels ? depth : depth + 16);
    const int epilogue = (rows + 4) * replicas * 4;
    return operands > epilogue ? operands : epilogue;
  }
};

inline constexpr SbWmmaConfig kSbWmmaConfigs[] = {
    {"64x64x64s3", 64, 64, 64, 2, 2, 3, false},      // 0
    {"64x64x128s2", 64, 64, 128, 2, 2, 2, false},    // 1
    {"128x64x64s3", 128, 64, 64, 4, 2, 3, false},    // 2
    {"64x128x64s3", 64, 128, 64, 2, 4, 3, false},    // 3
    {"128x16x128s3", 128, 16, 128, 4, 1, 3, false},  // 4
    {"64x64x64s3p", 64, 64, 64, 2, 2, 3, true},      // 5
    {"64x64x128s2p", 64, 64, 128, 2, 2, 2, true},    // 6
    {"128x64x64s3p", 128, 64, 64, 4, 2, 3, true},    // 7
    {"64x128x64s3p", 64, 128, 64, 2, 4, 3, true},    // 8
    {"128x16x128s3p", 128, 16, 128, 4, 1, 3, true},  // 9
};
inline constexpr int kSbWmmaConfigCount = sizeof(kSbWmmaConfigs) / sizeof(SbWmmaConfig);

namespace detail {

constexpr bool sb_wmma_configs_valid() {
  for (int k = 0; k < kSbWmmaConfigCount; ++k) {
    const auto& c = kSbWmmaConfigs[k];
    if (c.rows <= 0 || c.depth <= 0 || 128 % c.rows || 128 % c.depth || c.depth % 16 ||
        c.replicas <= 0 || c.row_warps <= 0 || c.replica_warps <= 0 ||
        c.rows % (16 * c.row_warps) || c.replicas % (16 * c.replica_warps) ||
        c.row_warps * c.replica_warps > 32 || (c.stages != 2 && c.stages != 3) ||
        (c.panels && ((c.rows + c.replicas) % 8 != 0 || c.depth % 32 != 0 ||
                      (c.rows + c.replicas) * 16 % 32 != 0)) ||
        c.shared_bytes() > 65536) {
      return false;
    }
    for (int j = 0; j < k; ++j) {
      if (std::string_view(c.name) == kSbWmmaConfigs[j].name) {
        return false;
      }
    }
  }
  return true;
}
static_assert(kSbFp32PadMultiple == 128 && sb_wmma_configs_valid());

inline constexpr unsigned kSbWmmaMaxGridY = 65535;

struct SbWmmaGrid {
  unsigned x = 1;
  unsigned y = 1;
  unsigned z = 1;
  int replica_tiles = 1;  // T
};

// Preconditions (not checked): config in [0, K), n_pad a positive multiple of 128 in int32,
// replicas >= 1.
constexpr SbWmmaGrid sb_wmma_grid(int config, std::int64_t n_pad, int replicas) noexcept {
  const SbWmmaConfig& c = kSbWmmaConfigs[config];
  const std::int64_t tiles = (std::int64_t{replicas} + c.replicas - 1) / c.replicas;
  const std::int64_t y = tiles < kSbWmmaMaxGridY ? tiles : kSbWmmaMaxGridY;
  SbWmmaGrid grid;
  grid.x = static_cast<unsigned>(n_pad / c.rows);
  grid.y = static_cast<unsigned>(y);
  grid.z = static_cast<unsigned>((tiles + y - 1) / y);
  grid.replica_tiles = static_cast<int>(tiles);
  return grid;
}

void sb_wmma_check_launch(const char* function, int config, std::int64_t n_pad, int replicas);
void sb_wmma_check_step(int config, const SbInt8Device& d);

void launch_sb_wmma_field(int config, const std::int8_t* j, const std::int8_t* s, std::int32_t* f,
                          std::int64_t n, std::int64_t n_pad, int replicas, cudaStream_t stream);

void launch_sb_wmma_step(int config, const std::int8_t* j, const SbInt8Device& d, int cur, float pm,
                         float dt, float c0, float dt_a0, cudaStream_t stream);

}  // namespace detail

template <bool kFused>
class WmmaProduct {
 public:
  using S = std::int8_t;
  using F = std::int32_t;
  static constexpr const char* kRun = "run_sb_gpu_wmma";
  struct Plan {};
  // (c), after the checks common to G1, G2 and G4: -1 <= wmma_config <= K - 1.
  static void check_options(const SbGpuOptions& options, const SbParams& params);
  // (f): the checks of G2 (weights in INT8, L <= 2^31 - 1).
  static Plan check_instance(const Instance& inst, const SbGpuOptions& options);
  // (h1), after (h): compute capability at least 7.5.
  static void check_device(int device);
  // (i): sb_int8_device_bytes, the bytes of G2.
  static std::int64_t device_bytes(const Plan& plan, std::int64_t n_pad, int replicas, int steps);

  WmmaProduct(const Instance& inst, const Plan& plan, std::int64_t n_pad, int replicas,
              const SbGpuOptions& options, std::span<const std::int8_t> dense_rows,
              cudaStream_t stream);
  // G3bc: the choice of the shape on the field.
  void prepare(const S* s, F* f)
    requires(!kFused);
  // G3b: the choice of the shape on the fused step with cur = 0 and pm0 = p[0].
  void prepare_step(const detail::SbDevice<S, F>& d, float pm0, float dt, float c0, float dt_a0,
                    cudaStream_t stream)
    requires kFused;
  void run(const S* s, F* f) const;
  // G3b: step m on s[cur] (pm = p[m]).
  void step(const detail::SbDevice<S, F>& d, int cur, int m, float pm, float dt, float c0,
            float dt_a0, cudaStream_t stream) const
    requires kFused;
  SbGpuReport report() const;

 private:
  // The choice of the shape: forced, or measured with run_once (one launch of shape chosen_).
  template <class Run>
  void choose(const Run& run_once);

  DeviceBuffer<std::int8_t> j_;
  std::int64_t n_;
  std::int64_t n_pad_;
  int replicas_;
  cudaStream_t stream_;
  int forced_;
  int chosen_ = 0;
  int candidates_ = 1;
  double tuning_ms_ = 0.0;
};

}  // namespace sbmc::gpu
