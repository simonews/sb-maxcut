// G3, the host side (src/gpu/sb_tile.hpp): the checks of the launches of the Tile kernels and the
// product of the engine of sb_fp32_host.cpp (which owns J and chooses the tile shape in prep).
// Compiled in every CUDA build; the launches of sb_tile.cu exist only with SBMC_WITH_TILE (89 in
// CMAKE_CUDA_ARCHITECTURES): without it, check_build stops every run at precondition (h0) and the
// members that would launch a kernel are never reached.
#include <cuda_runtime_api.h>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <string>
#include <variant>

#include <sbmc/error.hpp>
#include <sbmc/instance.hpp>
#include <sbmc/sb.hpp>
#include <sbmc/sb_gpu.hpp>

#include "gpu/check.hpp"
#include "gpu/resources.hpp"
#include "gpu/sb_fp32.hpp"
#include "gpu/sb_int8.hpp"
#include "gpu/sb_tile.hpp"

namespace sbmc::gpu {
namespace {

using Clock = std::chrono::steady_clock;

[[noreturn]] void invalid(const char* function, const std::string& reason) {
  throw InvalidArgument(std::string(function) + ": " + reason);
}

double milliseconds(Clock::time_point from, Clock::time_point to) {
  return std::chrono::duration<double, std::milli>(to - from).count();
}

// The text of an edge, as in sb_fp32_host.cpp.
std::string edge_text(std::size_t index, const Edge& e) {
  return "edge " + std::to_string(index) + " (u = " + std::to_string(e.u) +
         ", v = " + std::to_string(e.v) + ", w = " + std::to_string(e.w) + ")";
}

#ifndef SBMC_WITH_TILE
[[noreturn]] void no_tile_kernels() {
  throw Error("run_sb_gpu_tile: internal error: this build has no CUDA Tile kernels");
}
#endif

}  // namespace

namespace detail {

void sb_tile_check_launch(const char* function, int config, std::int64_t n_pad, int replicas) {
  if (config < 0 || config >= kSbTileConfigCount) {
    invalid(function, "config = " + std::to_string(config) + " is outside [0, " +
                          std::to_string(kSbTileConfigCount) + ")");
  }
  if (n_pad < kSbFp32PadMultiple || n_pad % kSbFp32PadMultiple != 0 ||
      n_pad > std::numeric_limits<std::int32_t>::max()) {
    invalid(function, "n_pad = " + std::to_string(n_pad) +
                          " must be a positive multiple of 128 not above 2147483647");
  }
  if (replicas < 1) {
    invalid(function, "replicas = " + std::to_string(replicas) + " must be at least 1");
  }
}

void sb_tile_check_step(int config, const SbInt8Device& d) {
  sb_tile_check_launch("launch_sb_tile_step", config, d.n_pad, d.replicas);
  if (d.n < 1 || d.n > d.n_pad) {
    invalid("launch_sb_tile_step", "n = " + std::to_string(d.n) +
                                       " is outside [1, n_pad = " + std::to_string(d.n_pad) + "]");
  }
}

}  // namespace detail

// --- The product of the engine -----------------------------------------------------------------

template <bool kFused>
void TileProduct<kFused>::check_options(const SbGpuOptions& options, const SbParams&) {
  if (options.tile_config < -1 || options.tile_config > kSbTileConfigCount - 1) {
    invalid(kRun, "tile_config = " + std::to_string(options.tile_config) + " is outside [-1, " +
                      std::to_string(kSbTileConfigCount - 1) + "]");
  }
}

// The checks of Int8Product (sb_fp32_host.cpp), same conditions, same order, same text.
template <bool kFused>
typename TileProduct<kFused>::Plan TileProduct<kFused>::check_instance(const Instance& inst,
                                                                       const SbGpuOptions&) {
  if (const auto* g = std::get_if<Graph>(&inst)) {
    for (std::size_t k = 0; k < g->edges.size(); ++k) {
      const Edge& e = g->edges[k];
      if (e.w < -127 || e.w > 127) {
        invalid(kRun, edge_text(k, e) + ": weights must fit in INT8 (|w| <= 127)");
      }
    }
  }
  const std::int64_t norm = coupling_row_norm_max(inst);
  if (norm > std::numeric_limits<std::int32_t>::max()) {
    invalid(kRun, "L = max_i sum_j |J_ij| = " + std::to_string(norm) +
                      " exceeds 2^31 - 1: the INT32 product would not be exact");
  }
  return {};
}

template <bool kFused>
void TileProduct<kFused>::check_build() {
#ifndef SBMC_WITH_TILE
  invalid(kRun, "built without CUDA Tile kernels (sm_89 is not in CMAKE_CUDA_ARCHITECTURES)");
#endif
}

template <bool kFused>
void TileProduct<kFused>::check_device(int device) {
  int major = 0;
  int minor = 0;
  SBMC_CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device));
  SBMC_CUDA_CHECK(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device));
  if (major != 8 || minor != 9) {
    invalid(kRun, "CUDA Tile kernels are built for sm_89 only; device " + std::to_string(device) +
                      " has compute capability " + std::to_string(major) + "." +
                      std::to_string(minor));
  }
}

template <bool kFused>
std::int64_t TileProduct<kFused>::device_bytes(const Plan&, std::int64_t n_pad, int replicas,
                                               int steps) {
  return sb_int8_device_bytes(n_pad, replicas, steps);
}

template <bool kFused>
TileProduct<kFused>::TileProduct(const Instance& inst, const Plan&, std::int64_t n_pad,
                                 int replicas, const SbGpuOptions& options,
                                 std::span<const std::int8_t> dense_rows, cudaStream_t stream)
    : j_(upload_dense_j_int8(inst, n_pad, dense_rows)),
      n_pad_(n_pad),
      replicas_(replicas),
      stream_(stream),
      forced_(options.tile_config) {}

template <bool kFused>
template <class Run>
void TileProduct<kFused>::choose(const Run& run_once) {
  const auto start = Clock::now();
  if (forced_ >= 0) {
    chosen_ = forced_;
    candidates_ = 1;
  } else {
    candidates_ = kSbTileConfigCount;
    EventTimer timer;
    double best = std::numeric_limits<double>::infinity();
    int selected = 0;
    for (int k = 0; k < kSbTileConfigCount; ++k) {
      chosen_ = k;
      run_once();  // not measured
      double cost = std::numeric_limits<double>::infinity();
      for (int rep = 0; rep < 3; ++rep) {
        timer.start(stream_);
        run_once();
        timer.stop(stream_);
        cost = std::min(cost, timer.elapsed_ms());
      }
      if (cost < best) {
        best = cost;
        selected = k;
      }
    }
    chosen_ = selected;
  }
  tuning_ms_ = milliseconds(start, Clock::now());
}

template <bool kFused>
void TileProduct<kFused>::prepare(const S* s, F* f)
  requires(!kFused)
{
  choose([&] { run(s, f); });
}

template <bool kFused>
void TileProduct<kFused>::prepare_step(const detail::SbDevice<S, F>& d, float pm0, float dt,
                                       float c0, float dt_a0, cudaStream_t)
  requires kFused
{
  // Step 0 (cur = 0) on the state of the init; the engine runs the init again afterwards.
  choose([&] { step(d, 0, 0, pm0, dt, c0, dt_a0, stream_); });
}

template <bool kFused>
void TileProduct<kFused>::run(const S* s, F* f) const {
#ifdef SBMC_WITH_TILE
  detail::launch_sb_tile_field(chosen_, j_.data(), s, f, n_pad_, replicas_, stream_);
#else
  (void)s;
  (void)f;
  no_tile_kernels();
#endif
}

template <bool kFused>
void TileProduct<kFused>::step(const detail::SbDevice<S, F>& d, int cur, int, float pm, float dt,
                               float c0, float dt_a0, cudaStream_t stream) const
  requires kFused
{
#ifdef SBMC_WITH_TILE
  detail::launch_sb_tile_step(chosen_, j_.data(), d, cur, pm, dt, c0, dt_a0, stream);
#else
  (void)d, (void)cur, (void)pm, (void)dt, (void)c0, (void)dt_a0, (void)stream;
  no_tile_kernels();
#endif
}

template <bool kFused>
SbGpuReport TileProduct<kFused>::report() const {
  return {kFused ? "tile_fused" : "tile_int8", kSbTileConfigs[chosen_].name, candidates_, chosen_,
          tuning_ms_};
}

template class TileProduct<true>;
template class TileProduct<false>;

}  // namespace sbmc::gpu
