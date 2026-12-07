// G3b and G3bc: validation, dense INT8 matrix ownership and tuning on the engine stream.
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
#include "gpu/sb_wmma.hpp"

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

}  // namespace

namespace detail {

void sb_wmma_check_launch(const char* function, int config, std::int64_t n_pad, int replicas) {
  if (config < 0 || config >= kSbWmmaConfigCount) {
    invalid(function, "config = " + std::to_string(config) + " is outside [0, " +
                          std::to_string(kSbWmmaConfigCount) + ")");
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

void sb_wmma_check_step(int config, const SbInt8Device& d) {
  sb_wmma_check_launch("launch_sb_wmma_step", config, d.n_pad, d.replicas);
  if (d.n < 1 || d.n > d.n_pad) {
    invalid("launch_sb_wmma_step", "n = " + std::to_string(d.n) +
                                       " is outside [1, n_pad = " + std::to_string(d.n_pad) + "]");
  }
}

}  // namespace detail

// --- The product of the engine -----------------------------------------------------------------

template <bool kFused>
void WmmaProduct<kFused>::check_options(const SbGpuOptions& options, const SbParams&) {
  if (options.wmma_config < -1 || options.wmma_config > kSbWmmaConfigCount - 1) {
    invalid(kRun, "wmma_config = " + std::to_string(options.wmma_config) + " is outside [-1, " +
                      std::to_string(kSbWmmaConfigCount - 1) + "]");
  }
}

// The checks of Int8Product (sb_fp32_host.cpp), same conditions, same order, same text.
template <bool kFused>
typename WmmaProduct<kFused>::Plan WmmaProduct<kFused>::check_instance(const Instance& inst,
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
void WmmaProduct<kFused>::check_device(int device) {
  int major = 0;
  int minor = 0;
  SBMC_CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device));
  SBMC_CUDA_CHECK(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device));
  if (major < 7 || (major == 7 && minor < 5)) {
    invalid(kRun, "WMMA INT8 kernels need compute capability 7.5 or newer; device " +
                      std::to_string(device) + " has " + std::to_string(major) + "." +
                      std::to_string(minor));
  }
}

template <bool kFused>
std::int64_t WmmaProduct<kFused>::device_bytes(const Plan&, std::int64_t n_pad, int replicas,
                                               int steps) {
  return sb_int8_device_bytes(n_pad, replicas, steps);
}

template <bool kFused>
WmmaProduct<kFused>::WmmaProduct(const Instance& inst, const Plan&, std::int64_t n_pad,
                                 int replicas, const SbGpuOptions& options,
                                 std::span<const std::int8_t> dense_rows, cudaStream_t stream)
    : j_(upload_dense_j_int8(inst, n_pad, dense_rows)),
      n_(num_spins(inst)),
      n_pad_(n_pad),
      replicas_(replicas),
      stream_(stream),
      forced_(options.wmma_config) {}

template <bool kFused>
template <class Run>
void WmmaProduct<kFused>::choose(const Run& run_once) {
  const auto start = Clock::now();
  if (forced_ >= 0) {
    chosen_ = forced_;
    candidates_ = 1;
  } else {
    candidates_ = kSbWmmaConfigCount;
    EventTimer timer;
    double best = std::numeric_limits<double>::infinity();
    int selected = 0;
    for (int k = 0; k < kSbWmmaConfigCount; ++k) {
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
void WmmaProduct<kFused>::prepare(const S* s, F* f)
  requires(!kFused)
{
  choose([&] { run(s, f); });
}

template <bool kFused>
void WmmaProduct<kFused>::prepare_step(const detail::SbDevice<S, F>& d, float pm0, float dt,
                                       float c0, float dt_a0, cudaStream_t)
  requires kFused
{
  // Step 0 (cur = 0) on the state of the init; the engine runs the init again afterwards.
  choose([&] { step(d, 0, 0, pm0, dt, c0, dt_a0, stream_); });
}

template <bool kFused>
void WmmaProduct<kFused>::run(const S* s, F* f) const {
  detail::launch_sb_wmma_field(chosen_, j_.data(), s, f, n_, n_pad_, replicas_, stream_);
}

template <bool kFused>
void WmmaProduct<kFused>::step(const detail::SbDevice<S, F>& d, int cur, int, float pm, float dt,
                               float c0, float dt_a0, cudaStream_t stream) const
  requires kFused
{
  detail::launch_sb_wmma_step(chosen_, j_.data(), d, cur, pm, dt, c0, dt_a0, stream);
}

template <bool kFused>
SbGpuReport WmmaProduct<kFused>::report() const {
  return {kFused ? "wmma_fused" : "wmma_int8", kSbWmmaConfigs[chosen_].name, candidates_, chosen_,
          tuning_ms_};
}

template class WmmaProduct<true>;
template class WmmaProduct<false>;

}  // namespace sbmc::gpu
