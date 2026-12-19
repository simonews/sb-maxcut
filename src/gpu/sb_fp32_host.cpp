// O1 owns its rows. The product builds resident and pinned panels and streams the latter
// into the same INT32 field used by G2. No full host J is needed for dense validation.
//
// G6 instantiates the same engine for bSB. Its product and launches live in sb_ballistic*.
// It uses a separate sign product for every evaluation and an immediate copy of the best
// signs. The double buffering and delayed copy described below apply to dSB only.
//
// Common host engine of G1, G2, G3/G3c, G3b/G3bc and G4: the
// preconditions, the field product (FP32, INT8 or bits; the product owns J, built in panels and
// uploaded), the loop of the steps with the kernels of sb_fp32.cu, the copies of the results and
// the final check with OpenMP (this file is compiled as C++ with the OpenMP flags; the kernels are
// in sb_fp32.cu). run_engine<Product> is generic in the product (phase 12, MD4): G1 and G2 are
// defined here, G4 in sb_bits.hpp and sb_bits_host.cpp, G3 (phase 13) in sb_tile.hpp and
// sb_tile_host.cpp. G3b uses a fused WMMA step and G3bc supplies its field to the engine
// (sb_wmma.hpp, sb_wmma_host.cpp). A product may also provide a fused step (concept
// FusedStepProduct below: prepare_step and step), which replaces the product and the step kernel
// in the loop of the steps only, and the checks (h0) before (h) and (h1) after it (check_build and
// check_device). They are detected at compile time; G1, G2 and G4 provide none of them, so their
// code paths, texts, order and calls are those of phase 12.
//
// Preparation [t0, t1): the preconditions (a)-(i) of sbmc/sb_gpu.hpp, with (c) completed by
// Product::check_options, (f) by Product::check_instance and (i) by Product::device_bytes; for a
// DenseSpinGlass its INT8 rows n x N_pad on the host (dense_rows_int8 with ld N_pad), used for the
// panels of J and for the final check; stream (non-blocking); the product (J uploaded, its
// handles); the device buffers, p, the outputs on the host, the init kernel, then
// cudaStreamSynchronize and Product::prepare (the algorithm or configuration chosen by G2 and G4);
// for a product with a fused step, Product::prepare_step with p[0] (it may run the fused step on
// the state of the init to measure it), then the init kernel again (deterministic, N1) and
// cudaStreamSynchronize, so that step 0 starts from the state of the init.
// The instance is checked by total_weight (e) and, with automatic c0, by auto_c0 (g), as in C0.
// The panel fill and the final check use unchecked code; INT8 graph panels use dense_rows_int8.
// G7 captures the same sequence before t1 and launches it once at t1. No trace in G7.
// Run [t1, t2): for m = 0, ..., M - 1 with cur = m mod 2, the field product
// on s[cur] and the step kernel (or the fused step of the product with p[m] read from the host
// copy of p), the balance kernel, and with m < trace_steps the copies of x and
// y into the trace; then the final evaluation of s(M), cur = M mod 2: product on s[cur], the
// step kernel without update (energy of s(M) and, where flag, the copy of s(M - 1) =
// s[1 - cur]), the balance with m = M (also final_e), the copy of s(M) where flag; then
// cudaStreamSynchronize. Check [t2, t3): in device mode, load best signs into the unused buffer,
// recompute the field and reduce energies. Copy results (including those energies in device mode)
// and synchronize; check direct cuts of up to three selected replicas, or all in host mode.
// A mismatch is thrown after t3, with device energy mismatches taking precedence.
#include <cublas_v2.h>
#include <cuda_runtime_api.h>
#include <omp.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <string>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include <sbmc/error.hpp>
#include <sbmc/gpu_info.hpp>
#include <sbmc/instance.hpp>
#include <sbmc/sb.hpp>
#include <sbmc/sb_gpu.hpp>

#include "gpu/check.hpp"
#include "gpu/resources.hpp"
#include "gpu/sb_ballistic.hpp"
#include "gpu/sb_bits.hpp"
#include "gpu/sb_bmma.hpp"
#include "gpu/sb_fp32.hpp"
#include "gpu/sb_int8.hpp"
#include "gpu/sb_rows.hpp"
#include "gpu/sb_sparse.hpp"
#include "gpu/sb_stream.hpp"
#include "gpu/sb_tile.hpp"
#include "gpu/sb_wmma.hpp"

namespace sbmc::gpu {
namespace {

constexpr std::int64_t kMaxSpins = std::numeric_limits<std::int32_t>::max();  // 2^31 - 1
constexpr std::int64_t kMaxAbsWeight = std::int64_t{1} << 24;                 // -w exact in FP32
constexpr std::int64_t kMaxRowNorm = std::int64_t{1} << 24;  // L: exact FP32 product
constexpr std::int64_t kMaxDenseSpins = 32768;               // INT8 rows on the host: 1 GiB
constexpr std::int64_t kReplicaIndexLimit = std::int64_t{1} << 32;
constexpr std::int64_t kMiB = std::int64_t{1} << 20;
constexpr std::int64_t kCublasMargin = 64 * kMiB;
constexpr std::int64_t kPanelBytes = 64 * kMiB;      // panels of J on the host
constexpr std::int64_t kInt8ChunkBytes = 16 * kMiB;  // INT8 rows of a DenseSpinGlass per chunk

using Clock = std::chrono::steady_clock;

double milliseconds(Clock::time_point from, Clock::time_point to) {
  return std::chrono::duration<double, std::milli>(to - from).count();
}

[[noreturn]] void invalid(const char* function, const std::string& reason) {
  throw InvalidArgument(std::string(function) + ": " + reason);
}

[[noreturn]] void invalid_run(const char* kRun, const std::string& reason) {
  invalid(kRun, reason);
}

bool finite_positive(float v) {
  return std::isfinite(v) && v > 0.0f;
}

std::int64_t spins_of(const Instance& inst) {
  return std::visit([](const auto& g) { return g.n; }, inst);
}

// --- Checks: copies of those of src/core/instance.cpp and src/cpu/sb_sequential.cpp -----------

std::string edge_text(std::size_t index, const Edge& e) {
  return "edge " + std::to_string(index) + " (u = " + std::to_string(e.u) +
         ", v = " + std::to_string(e.v) + ", w = " + std::to_string(e.w) + ")";
}

void check_spin_count(std::int64_t n, const char* function) {
  if (n < 1 || n > kMaxSpins) {
    invalid(function, "number of spins n = " + std::to_string(n) + " is outside [1, 2147483647]");
  }
}

// Full check of a Graph, as check_graph of instance.cpp.
void check_graph(const Graph& g, const char* function) {
  check_spin_count(g.n, function);
  for (std::size_t k = 0; k < g.edges.size(); ++k) {
    const Edge& e = g.edges[k];
    if (e.u < 0 || e.u >= e.v || e.v >= g.n) {
      invalid(function, edge_text(k, e) + ": expected 0 <= u < v < n = " + std::to_string(g.n));
    }
    if (e.w == 0) {
      invalid(function, edge_text(k, e) + ": the weight must not be 0");
    }
    if (e.w == std::numeric_limits<std::int32_t>::min()) {
      invalid(function, edge_text(k, e) + ": the weight must not be INT32_MIN");
    }
    if (k > 0) {
      const Edge& prev = g.edges[k - 1];
      if (prev.u > e.u || (prev.u == e.u && prev.v >= e.v)) {
        invalid(function, edge_text(k, e) + " does not follow " + edge_text(k - 1, prev) +
                              ": edges must be in strictly increasing (u, v) order");
      }
    }
  }
}

// The shape of dense_rows_*, as check_rows of instance.cpp.
void check_rows(std::int64_t n, std::int64_t row_begin, std::int64_t row_end, std::int64_t ld,
                std::size_t out_size, const char* function) {
  if (ld < n || ld > kMaxSpins) {
    invalid(function, "the leading dimension ld = " + std::to_string(ld) +
                          " is outside [n = " + std::to_string(n) + ", 2147483647]");
  }
  if (row_begin < 0 || row_begin > row_end || row_end > ld) {
    invalid(function,
            "the row range [" + std::to_string(row_begin) + ", " + std::to_string(row_end) +
                ") does not satisfy 0 <= row_begin <= row_end <= ld = " + std::to_string(ld));
  }
  const auto needed =
      static_cast<std::uint64_t>(row_end - row_begin) * static_cast<std::uint64_t>(ld);
  if (static_cast<std::uint64_t>(out_size) < needed) {
    invalid(function, "the output has " + std::to_string(out_size) +
                          " elements, (row_end - row_begin) * ld = " + std::to_string(needed) +
                          " are needed");
  }
}

// The instance and the shape for dense_rows_fp32, in the order of dense_rows_int8.
void check_dense_rows_fp32(const Instance& inst, std::int64_t row_begin, std::int64_t row_end,
                           std::int64_t n_pad, std::size_t out_size, const char* function) {
  if (const auto* g = std::get_if<Graph>(&inst)) {
    check_graph(*g, function);
    for (std::size_t k = 0; k < g->edges.size(); ++k) {
      const Edge& e = g->edges[k];
      if (e.w < -kMaxAbsWeight || e.w > kMaxAbsWeight) {
        invalid(function,
                edge_text(k, e) + ": |w| must be at most 2^24, so that J = -w is exact in FP32");
      }
    }
    check_rows(g->n, row_begin, row_end, n_pad, out_size, function);
  } else {
    const auto& dense = std::get<DenseSpinGlass>(inst);
    check_spin_count(dense.n, function);
    check_rows(dense.n, row_begin, row_end, n_pad, out_size, function);
  }
}

// The checks of check_params of sb_sequential.cpp, same conditions, same order, same text.
void check_params(const SbParams& p, int trace_steps, const char* kRun) {
  if (p.algorithm != SbAlgorithm::ballistic && p.algorithm != SbAlgorithm::discrete) {
    invalid_run(kRun, "algorithm " + std::to_string(static_cast<int>(p.algorithm)) +
                          " is neither ballistic (0) nor discrete (1)");
  }
  if (p.replicas < 1) {
    invalid_run(kRun, "replicas = " + std::to_string(p.replicas) + " must be at least 1");
  }
  if (p.steps < 1) {
    invalid_run(kRun, "steps = " + std::to_string(p.steps) + " must be at least 1");
  }
  if (!finite_positive(p.dt)) {
    invalid_run(kRun, "dt = " + std::to_string(p.dt) + " must be finite and > 0");
  }
  if (!finite_positive(p.a0)) {
    invalid_run(kRun, "a0 = " + std::to_string(p.a0) + " must be finite and > 0");
  }
  if (!std::isfinite(p.c0) || p.c0 < 0.0f) {
    invalid_run(kRun, "c0 = " + std::to_string(p.c0) + " must be finite and >= 0 (0: automatic)");
  }
  if (p.eval_every < 0) {
    invalid_run(kRun, "eval_every = " + std::to_string(p.eval_every) + " must be >= 0");
  }
  if (p.first_replica < 0) {
    invalid_run(kRun, "first_replica = " + std::to_string(p.first_replica) + " is negative");
  }
  if (p.first_replica > kReplicaIndexLimit - p.replicas) {
    invalid_run(kRun, "first_replica + replicas = " + std::to_string(p.first_replica) + " + " +
                          std::to_string(p.replicas) + " exceeds 2^32");
  }
  if (trace_steps < 0 || trace_steps > p.steps) {
    invalid_run(kRun, "trace_steps = " + std::to_string(trace_steps) +
                          " is outside [0, steps = " + std::to_string(p.steps) + "]");
  }
}

// Runs `call`; an InvalidArgument gets the prefix of the selected solver.
template <class Call>
auto with_run_prefix(const char* kRun, const Call& call) {
  try {
    return call();
  } catch (const InvalidArgument& error) {
    invalid_run(kRun, error.what());
  }
}

// --- Dense J panels
// ---------------------------------------------------------------------------------

// Rows [row_begin, row_end) of J, stride ld, without any check (the caller has checked the
// instance, |w| <= 2^24 and the shape).
void fill_rows_unchecked(const Graph& g, std::int64_t row_begin, std::int64_t row_end,
                         std::int64_t ld, float* out) {
  std::fill(out, out + (row_end - row_begin) * ld, 0.0f);
  for (const Edge& e : g.edges) {
    const auto j_uv = static_cast<float>(-static_cast<std::int64_t>(e.w));  // exact: |w| <= 2^24
    if (e.u >= row_begin && e.u < row_end) {
      out[(e.u - row_begin) * ld + e.v] = j_uv;
    }
    if (e.v >= row_begin && e.v < row_end) {
      out[(e.v - row_begin) * ld + e.u] = j_uv;
    }
  }
}

// The INT8 rows of dense_rows_int8, in chunks of at most kInt8ChunkBytes (at least one row; a
// multiple of four rows, the groups of dense_rows_int8, when four fit), converted to float.
void fill_rows_unchecked(const DenseSpinGlass& g, std::int64_t row_begin, std::int64_t row_end,
                         std::int64_t ld, float* out) {
  std::int64_t chunk_rows = std::max<std::int64_t>(1, kInt8ChunkBytes / ld);
  if (chunk_rows >= 4) {
    chunk_rows = chunk_rows / 4 * 4;
  }
  std::vector<std::int8_t> rows(
      static_cast<std::size_t>(std::min(chunk_rows, row_end - row_begin) * ld));
  for (std::int64_t begin = row_begin; begin < row_end; begin += chunk_rows) {
    const std::int64_t end = std::min(begin + chunk_rows, row_end);
    const std::int64_t count = (end - begin) * ld;
    dense_rows_int8(g, begin, end, ld, std::span<std::int8_t>(rows.data(), rows.size()));
    float* const target = out + (begin - row_begin) * ld;
    for (std::int64_t k = 0; k < count; ++k) {
      target[k] = static_cast<float>(rows[static_cast<std::size_t>(k)]);
    }
  }
}

template <class T>
void fill_rows_unchecked(const Instance& inst, std::int64_t row_begin, std::int64_t row_end,
                         std::int64_t ld, T* out) {
  if constexpr (std::is_same_v<T, std::int8_t>) {
    dense_rows_int8(
        inst, row_begin, row_end, ld,
        std::span<std::int8_t>(out, static_cast<std::size_t>((row_end - row_begin) * ld)));
  } else {
    std::visit([&](const auto& g) { fill_rows_unchecked(g, row_begin, row_end, ld, out); }, inst);
  }
}

// J n_pad x n_pad on the current device, in panels of at most kPanelBytes. The callers check
// the instance, weights and shape. dense_rows: INT8 rows n x n_pad, or empty.
template <class T>
DeviceBuffer<T> upload_unchecked(const Instance& inst, std::int64_t n_pad,
                                 std::span<const std::int8_t> dense_rows) {
  const std::int64_t n = spins_of(inst);
  const auto un_pad = static_cast<std::size_t>(n_pad);
  DeviceBuffer<T> j(un_pad * un_pad);
  const std::int64_t panel_rows = std::clamp<std::int64_t>(
      kPanelBytes / (static_cast<std::int64_t>(sizeof(T)) * n_pad), std::int64_t{1}, n_pad);
  std::vector<T> panel(static_cast<std::size_t>(panel_rows) * un_pad);
  for (std::int64_t begin = 0; begin < n_pad; begin += panel_rows) {
    const std::int64_t end = std::min(begin + panel_rows, n_pad);
    if (dense_rows.empty()) {
      fill_rows_unchecked(inst, begin, end, n_pad, panel.data());
    } else {
      for (std::int64_t i = begin; i < end; ++i) {
        T* const row = panel.data() + (i - begin) * n_pad;
        if (i < n) {
          const std::int8_t* const source = dense_rows.data() + i * n_pad;
          for (std::int64_t c = 0; c < n_pad; ++c) {
            row[c] = static_cast<T>(source[c]);
          }
        } else {
          std::fill(row, row + n_pad, T{0});
        }
      }
    }
    SBMC_CUDA_CHECK(cudaMemcpy(j.data() + begin * n_pad, panel.data(),
                               static_cast<std::size_t>((end - begin) * n_pad) * sizeof(T),
                               cudaMemcpyHostToDevice));
  }
  // A copy from pageable memory may return before its DMA ends, on the legacy stream, which the
  // non-blocking stream of the engine does not wait for.
  SBMC_CUDA_CHECK(cudaDeviceSynchronize());
  return j;
}

// --- Device and final check --------------------------------------------------------------------

// Restores the current device of the thread at the end of the scope.
class CurrentDeviceGuard {
 public:
  CurrentDeviceGuard() { SBMC_CUDA_CHECK(cudaGetDevice(&device_)); }
  ~CurrentDeviceGuard() { gpu::detail::forget_release_error(cudaSetDevice(device_)); }
  CurrentDeviceGuard(const CurrentDeviceGuard&) = delete;
  CurrentDeviceGuard& operator=(const CurrentDeviceGuard&) = delete;

 private:
  int device_ = 0;
};

std::string mebibytes_up(std::uint64_t bytes) {
  return std::to_string((bytes + static_cast<std::uint64_t>(kMiB) - 1) /
                        static_cast<std::uint64_t>(kMiB));
}

std::string mebibytes_down(std::uint64_t bytes) {
  return std::to_string(bytes / static_cast<std::uint64_t>(kMiB));
}

struct CheckStatus {
  bool mismatch = false;
  std::int64_t cut = 0;
};

// Direct cuts of selected replicas (empty selection means all), in a parallel region.
// Returns the size of the team.
template <class DirectCut>
int check_cuts(const SbResult& result, int threads_requested, const DirectCut& direct_cut,
               std::vector<CheckStatus>& status, std::span<const int> selected) {
  const int replicas = selected.empty() ? result.replicas : static_cast<int>(selected.size());
  const auto n = static_cast<std::size_t>(result.n);
  const int team_request = std::min(threads_requested, replicas);
  int team = 0;
#pragma omp parallel num_threads(team_request)
  {
#pragma omp single
    team = omp_get_num_threads();
#pragma omp for schedule(static)
    for (int k = 0; k < replicas; ++k) {
      const auto ur = static_cast<std::size_t>(selected.empty() ? k : selected[k]);
      const std::int64_t cut =
          direct_cut(std::span<const Spin>(result.best_spins.data() + ur * n, n));
      if (cut != result.per_replica[ur].best_cut) {
        status[ur].mismatch = true;
        status[ur].cut = cut;
      }
    }
  }
  return team;
}

// Column-major rows [0, n) of the R columns (stride n_pad elements) into a replica-major vector.
template <class T>
void copy_columns(std::vector<T>& host, const T* device, std::int64_t n, std::int64_t n_pad,
                  int replicas, cudaStream_t stream) {
  SBMC_CUDA_CHECK(cudaMemcpy2DAsync(
      host.data(), static_cast<std::size_t>(n) * sizeof(T), device,
      static_cast<std::size_t>(n_pad) * sizeof(T), static_cast<std::size_t>(n) * sizeof(T),
      static_cast<std::size_t>(replicas), cudaMemcpyDeviceToHost, stream));
}

}  // namespace

namespace detail {

std::int64_t first_energy_mismatch(std::span<const long long> best_energy,
                                   std::span<const long long> check_energy) {
  if (best_energy.size() != check_energy.size()) {
    throw InvalidArgument("first_energy_mismatch: different sizes");
  }
  for (std::size_t r = 0; r < best_energy.size(); ++r) {
    if (best_energy[r] != check_energy[r]) {
      return static_cast<std::int64_t>(r);
    }
  }
  return -1;
}

std::vector<int> host_check_replicas(std::span<const std::int64_t> best_cut) {
  if (best_cut.empty()) {
    throw InvalidArgument("host_check_replicas: no replicas");
  }
  const auto best = std::max_element(best_cut.begin(), best_cut.end());
  std::vector<int> selected{0, static_cast<int>(best - best_cut.begin()),
                            static_cast<int>(best_cut.size() - 1)};
  std::sort(selected.begin(), selected.end());
  selected.erase(std::unique(selected.begin(), selected.end()), selected.end());
  return selected;
}

}  // namespace detail

// --- Public parts of sb_fp32.hpp ---------------------------------------------------------------

std::int64_t coupling_row_norm_max(const Instance& inst) {
  if (const auto* dense = std::get_if<DenseSpinGlass>(&inst)) {
    return dense->n - 1;
  }
  const Graph& g = std::get<Graph>(inst);
  const std::size_t m = g.edges.size();
  if (m == 0) {
    return 0;
  }
  std::int64_t best = 0;
  if (g.n <= static_cast<std::int64_t>(2 * m) + 1024) {
    std::vector<std::int64_t> sum(static_cast<std::size_t>(g.n), 0);
    for (const Edge& e : g.edges) {
      const std::int64_t a = e.w < 0 ? -static_cast<std::int64_t>(e.w) : e.w;
      sum[static_cast<std::size_t>(e.u)] += a;
      sum[static_cast<std::size_t>(e.v)] += a;
    }
    best = *std::max_element(sum.begin(), sum.end());
  } else {
    // Few edges for many nodes: the (node, |w|) pairs sorted by node, summed run by run.
    std::vector<std::pair<std::int32_t, std::int64_t>> pairs;
    pairs.reserve(2 * m);
    for (const Edge& e : g.edges) {
      const std::int64_t a = e.w < 0 ? -static_cast<std::int64_t>(e.w) : e.w;
      pairs.emplace_back(e.u, a);
      pairs.emplace_back(e.v, a);
    }
    std::sort(pairs.begin(), pairs.end());
    for (std::size_t k = 0; k < pairs.size();) {
      std::int64_t sum = 0;
      const std::int32_t node = pairs[k].first;
      for (; k < pairs.size() && pairs[k].first == node; ++k) {
        sum += pairs[k].second;
      }
      best = std::max(best, sum);
    }
  }
  return best;
}

void dense_rows_fp32(const Instance& inst, std::int64_t row_begin, std::int64_t row_end,
                     std::int64_t n_pad, std::span<float> out) {
  check_dense_rows_fp32(inst, row_begin, row_end, n_pad, out.size(), "dense_rows_fp32");
  fill_rows_unchecked(inst, row_begin, row_end, n_pad, out.data());
}

static std::int64_t device_bytes(std::int64_t n_pad, int replicas, int steps, bool int8,
                                 const char* kFunction) {
  if (n_pad < 1) {
    invalid(kFunction, "n_pad = " + std::to_string(n_pad) + " must be at least 1");
  }
  if (replicas < 1) {
    invalid(kFunction, "replicas = " + std::to_string(replicas) + " must be at least 1");
  }
  if (steps < 1) {
    invalid(kFunction, "steps = " + std::to_string(steps) + " must be at least 1");
  }
  const std::int64_t r = replicas;
  const std::int64_t terms[][3] = {
      {int8 ? 1 : 4, n_pad, n_pad}, {int8 ? 15 : 21, n_pad, r}, {29, r, 1}, {4, steps, 1}};
  std::int64_t total = kCublasMargin + (int8 ? 32 * kMiB : 0);
  for (const auto& term : terms) {
    std::int64_t product = 0;
    if (__builtin_mul_overflow(term[0], term[1], &product) ||
        __builtin_mul_overflow(product, term[2], &product) ||
        __builtin_add_overflow(total, product, &total)) {
      return std::numeric_limits<std::int64_t>::max();
    }
  }
  return total;
}

std::int64_t sb_fp32_device_bytes(std::int64_t n_pad, int replicas, int steps) {
  return device_bytes(n_pad, replicas, steps, false, "sb_fp32_device_bytes");
}

std::int64_t sb_int8_device_bytes(std::int64_t n_pad, int replicas, int steps) {
  return device_bytes(n_pad, replicas, steps, true, "sb_int8_device_bytes");
}

static void check_int8_weights(const Instance& inst, const char* function, bool upload = false) {
  if (const auto* g = std::get_if<Graph>(&inst)) {
    for (std::size_t k = 0; k < g->edges.size(); ++k) {
      const Edge& e = g->edges[k];
      if (e.w < -127 || e.w > 127) {
        invalid(function,
                edge_text(k, e) + (upload ? ": |w| must be at most 127, so that J = -w fits INT8"
                                          : ": weights must fit in INT8 (|w| <= 127)"));
      }
    }
  }
}

// Share G2's weight checks and diagnostics without imposing its single-matrix span limit.
StreamProduct::Plan StreamProduct::check_instance(const Instance& inst, const SbGpuOptions& o) {
  check_int8_weights(inst, kRun);
  const auto norm = coupling_row_norm_max(inst);
  if (norm > INT32_MAX) {
    invalid_run(kRun, "L = max_i sum_j |J_ij| = " + std::to_string(norm) +
                          " exceeds 2^31 - 1: the INT32 product would not be exact");
  }
  return {o.stream_panel_bytes, o.stream_buffers, o.stream_resident_bytes};
}

DeviceBuffer<std::int8_t> upload_dense_j_int8(const Instance& inst, std::int64_t n_pad,
                                              std::span<const std::int8_t> dense_rows) {
  constexpr const char* fn = "upload_dense_j_int8";
  if (const auto* g = std::get_if<Graph>(&inst)) {
    check_graph(*g, fn);
    check_int8_weights(inst, fn, true);
  } else {
    check_spin_count(spins_of(inst), fn);
  }
  // Validate the shape without allocating the full matrix on the host.
  check_rows(spins_of(inst), 0, n_pad, n_pad, std::numeric_limits<std::size_t>::max(), fn);
  if (!dense_rows.empty() &&
      (!std::holds_alternative<DenseSpinGlass>(inst) ||
       dense_rows.size() != static_cast<std::uint64_t>(spins_of(inst)) * n_pad)) {
    invalid(fn, "dense_rows must contain exactly n * n_pad elements of a DenseSpinGlass");
  }
  return with_run_prefix(fn,
                         [&] { return upload_unchecked<std::int8_t>(inst, n_pad, dense_rows); });
}

DeviceBuffer<float> upload_dense_j_fp32(const Instance& inst, std::int64_t n_pad,
                                        std::span<const std::int8_t> dense_rows) {
  constexpr const char* kFunction = "upload_dense_j_fp32";
  const auto elements = static_cast<std::uint64_t>(std::max<std::int64_t>(n_pad, 0)) *
                        static_cast<std::uint64_t>(std::max<std::int64_t>(n_pad, 0));
  check_dense_rows_fp32(inst, 0, n_pad, n_pad,
                        static_cast<std::size_t>(std::min<std::uint64_t>(
                            elements, std::numeric_limits<std::size_t>::max())),
                        kFunction);
  if (!dense_rows.empty()) {
    if (!std::holds_alternative<DenseSpinGlass>(inst)) {
      invalid(kFunction, "dense_rows is only for a DenseSpinGlass");
    }
    const auto needed =
        static_cast<std::uint64_t>(spins_of(inst)) * static_cast<std::uint64_t>(n_pad);
    if (dense_rows.size() != needed) {
      invalid(kFunction, "dense_rows has " + std::to_string(dense_rows.size()) +
                             " elements, n * n_pad = " + std::to_string(needed) + " expected");
    }
  }
  return upload_unchecked<float>(inst, n_pad, dense_rows);
}

void field_fp32(cublasHandle_t handle, const float* j, const float* s, float* f, std::int64_t n_pad,
                int replicas) {
  if (n_pad > std::numeric_limits<int>::max()) {
    invalid("field_fp32", "n_pad = " + std::to_string(n_pad) + " exceeds 2^31 - 1");
  }
  const float alpha = 1.0f;
  const float beta = 0.0f;
  const auto m = static_cast<int>(n_pad);
  SBMC_CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, m, replicas, m, &alpha, j, m, s,
                                m, &beta, f, m));
}

// --- The products of the engine ----------------------------------------------------------------
//
// A product (MD4) gives the engine: S and F, the types of the signs and of the field; kRun, the
// name of the solver in the messages; Plan, what (f) decides for the run (G4: the effective
// encoding); check_options, the checks of (c) after those common to every product; check_instance,
// the checks of (f); device_bytes, the bytes of (i). An object owns J (uploaded by its constructor,
// in prep) and the state of the product; prepare(s, f) and run(s, f) are the only calls in the loop
// and in the device check. G1 and G2 here; G4 in sb_bits.hpp.

namespace {

class Fp32Product {
 public:
  using S = float;
  using F = float;
  static constexpr const char* kRun = "run_sb_gpu_fp32";
  struct Plan {
    std::int64_t workspace_bytes;
  };
  static void check_options(const SbGpuOptions&, const SbParams&) {}
  static Plan check_instance(const Instance& inst, const SbGpuOptions& options) {
    const std::int64_t norm = coupling_row_norm_max(inst);
    if (norm > kMaxRowNorm) {
      invalid_run(kRun, "L = max_i sum_j |J_ij| = " + std::to_string(norm) +
                            " exceeds 2^24: the FP32 product would not be exact");
    }
    return {options.cuda_graph ? 32 * kMiB : 0};
  }
  static std::int64_t device_bytes(const Plan& plan, std::int64_t n_pad, int replicas, int steps) {
    const auto bytes = sb_fp32_device_bytes(n_pad, replicas, steps);
    return std::min(bytes, INT64_MAX - plan.workspace_bytes) + plan.workspace_bytes;
  }

  Fp32Product(const Instance& inst, const Plan& plan, std::int64_t n_pad, int replicas,
              const SbGpuOptions&, std::span<const std::int8_t> dense_rows, cudaStream_t stream)
      : j_(upload_unchecked<float>(inst, n_pad, dense_rows)), n_(n_pad), r_(replicas) {
    SBMC_CUBLAS_CHECK(cublasSetStream(handle_.get(), stream));
    SBMC_CUBLAS_CHECK(cublasSetMathMode(handle_.get(), CUBLAS_DEFAULT_MATH));
    SBMC_CUBLAS_CHECK(cublasSetPointerMode(handle_.get(), CUBLAS_POINTER_MODE_HOST));
    if (plan.workspace_bytes != 0) {
      // cublasSetStream resets the workspace. Install it afterwards, before capture.
      workspace_ = DeviceBuffer<unsigned char>(static_cast<std::size_t>(plan.workspace_bytes));
      SBMC_CUBLAS_CHECK(cublasSetWorkspace(handle_.get(), workspace_.data(), workspace_.bytes()));
    }
  }
  void prepare(const float*, float*) const {}
  void run(const float* s, float* f) const { field_fp32(handle_.get(), j_.data(), s, f, n_, r_); }
  SbGpuReport report() const { return {"sgemm_fp32", "NN", 1, 0, 0.0}; }

 private:
  DeviceBuffer<float> j_;
  DeviceBuffer<unsigned char> workspace_;
  CublasHandle handle_;
  std::int64_t n_;
  int r_;
};

class Int8Product {
 public:
  using S = std::int8_t;
  using F = std::int32_t;
  static constexpr const char* kRun = "run_sb_gpu_int8";
  struct Plan {};
  static void check_options(const SbGpuOptions&, const SbParams&) {}
  static Plan check_instance(const Instance& inst, const SbGpuOptions&) {
    check_int8_weights(inst, kRun);
    const std::int64_t norm = coupling_row_norm_max(inst);
    if (norm > std::numeric_limits<std::int32_t>::max()) {
      invalid_run(kRun, "L = max_i sum_j |J_ij| = " + std::to_string(norm) +
                            " exceeds 2^31 - 1: the INT32 product would not be exact");
    }
    const auto n = sb_fp32_padded(spins_of(inst));
    if (n * n > INT32_MAX) {
      invalid_run(kRun, "J of " + std::to_string(n * n) +
                            " bytes exceeds 2^31 - 1: cuBLASLt faults beyond (phase 16); "
                            "use sbmc_multi --mode m2");
    }
    return {};
  }
  static std::int64_t device_bytes(const Plan&, std::int64_t n_pad, int replicas, int steps) {
    return sb_int8_device_bytes(n_pad, replicas, steps);
  }

  Int8Product(const Instance& inst, const Plan&, std::int64_t n_pad, int replicas,
              const SbGpuOptions& options, std::span<const std::int8_t> dense_rows,
              cudaStream_t stream)
      : j_(upload_unchecked<std::int8_t>(inst, n_pad, dense_rows)),
        field_(handle_.get(), n_pad, replicas, options.lt_candidates),
        stream_(stream) {}
  void prepare(const std::int8_t* s, std::int32_t* f) {
    const auto start = Clock::now();
    if (field_.candidates() > 1) {
      EventTimer timer;
      double best = std::numeric_limits<double>::infinity();
      for (int k = 0; k < field_.candidates(); ++k) {
        field_.run(k, j_.data(), s, f, workspace_.data(), stream_);
        double cost = std::numeric_limits<double>::infinity();
        for (int rep = 0; rep < 3; ++rep) {
          timer.start(stream_);
          field_.run(k, j_.data(), s, f, workspace_.data(), stream_);
          timer.stop(stream_);
          cost = std::min(cost, timer.elapsed_ms());
        }
        if (cost < best) {
          best = cost;
          chosen_ = k;
        }
      }
    }
    tuning_ms_ = milliseconds(start, Clock::now());
  }
  void run(const std::int8_t* s, std::int32_t* f) const {
    field_.run(chosen_, j_.data(), s, f, workspace_.data(), stream_);
  }
  SbGpuReport report() const {
    return {"lt_int8", field_.description(chosen_), field_.candidates(), chosen_, tuning_ms_};
  }

 private:
  DeviceBuffer<std::int8_t> j_;
  CublasLtHandle handle_;
  LtInt8Field field_;
  DeviceBuffer<unsigned char> workspace_{kSbInt8WorkspaceBytes};
  cudaStream_t stream_;
  int chosen_ = 0;
  double tuning_ms_ = 0.0;
};

}  // namespace

namespace {

// The optional parts of a product (phase 13), detected at compile time.
template <class P>
concept Ballistic = requires { requires P::kBallistic; };

template <class P>
concept OwnRowsProduct = requires { requires P::kOwnRows; };

template <class P>
concept ShapeCheckedProduct = requires(typename P::Plan& plan, std::int64_t n, const SbParams& p) {
  P::check_shape(plan, n, p);
};

template <class P>
concept RowMajorProduct = requires { requires P::kRowMajor; };

template <class P>
concept FusedStepProduct =
    requires(P& product, const detail::SbDevice<typename P::S, typename P::F>& d, int cur, int m,
             float v, cudaStream_t stream) {
      product.prepare_step(d, v, v, v, v, stream);
      product.step(d, cur, m, v, v, v, v, stream);
    };
template <class P>
concept BuildCheckedProduct = requires { P::check_build(); };
template <class P>
concept DeviceCheckedProduct = requires(int device) { P::check_device(device); };

}  // namespace

template <class Product>
SbResult run_engine(const Instance& inst, const SbParams& params, const SbGpuOptions& options,
                    int trace_steps) {
  using S = typename Product::S;
  using F = typename Product::F;
  constexpr const char* kRun = Product::kRun;
  const Clock::time_point t0 = Clock::now();
  const int max_threads = omp_get_max_threads();

  // (a) - (c): the parameters.
  check_params(params, trace_steps, kRun);
  if constexpr (Ballistic<Product>) {
    if (params.algorithm != SbAlgorithm::ballistic) {
      invalid_run(kRun, "only bSB (dSB on the GPU: G1-G5)");
    }
  } else if (params.algorithm != SbAlgorithm::discrete) {
    invalid_run(kRun, "only dSB (bSB on the GPU: phase 18)");
  }
  if (options.device < 0) {
    invalid_run(kRun, "device = " + std::to_string(options.device) + " must be >= 0");
  }
  if (options.check_threads < 0) {
    invalid_run(kRun, "check_threads = " + std::to_string(options.check_threads) +
                          " must be >= 0 (0: the default number of OpenMP threads)");
  }
  if (options.lt_candidates < 1 || options.lt_candidates > 8) {
    invalid_run(kRun,
                "lt_candidates = " + std::to_string(options.lt_candidates) + " is outside [1, 8]");
  }
  Product::check_options(options, params);
  if (options.cuda_graph && trace_steps > 0) {
    invalid_run(kRun, "cuda_graph needs trace_steps = 0 (trace copies go to host memory)");
  }
  // (d) - (g): the instance.
  const auto* dense = std::get_if<DenseSpinGlass>(&inst);
  if constexpr (!OwnRowsProduct<Product>) {
    if (dense != nullptr && dense->n > kMaxDenseSpins) {
      invalid_run(
          kRun,
          "n = " + std::to_string(dense->n) +
              ": the final check uses the INT8 rows of a DenseSpinGlass on the host and accepts "
              "n <= 32768");
    }
  }
  const std::int64_t total = with_run_prefix(kRun, [&] { return total_weight(inst); });
  using Plan = typename Product::Plan;
  std::conditional_t<ShapeCheckedProduct<Product>, Plan, const Plan> plan =
      Product::check_instance(inst, options);
  if constexpr (ShapeCheckedProduct<Product>) {
    Product::check_shape(plan, sb_fp32_padded(spins_of(inst)), params);
  }
  const float c0 =
      params.c0 > 0.0f ? params.c0 : with_run_prefix(kRun, [&] { return auto_c0(inst); });
  // (h) - (i): the device, with (h0) before (h) and (h1) after it for the products that have them.
  if constexpr (BuildCheckedProduct<Product>) {
    Product::check_build();
  }
  const int devices = gpu_device_count();
  if (devices == 0) {
    invalid_run(kRun, "no CUDA device (or no usable driver)");
  }
  if (options.device >= devices) {
    invalid_run(kRun, "device = " + std::to_string(options.device) + " is outside [0, " +
                          std::to_string(devices) + "), the CUDA devices of the machine");
  }
  if constexpr (DeviceCheckedProduct<Product>) {
    Product::check_device(options.device);
  }
  const CurrentDeviceGuard guard;  // declared first: restores the device after every release
  SBMC_CUDA_CHECK(cudaSetDevice(options.device));
  const std::int64_t n = spins_of(inst);
  const std::int64_t n_pad = sb_fp32_padded(n);
  const int replicas = params.replicas;
  const int steps = params.steps;
  std::size_t free_bytes = 0;
  std::size_t device_bytes = 0;
  SBMC_CUDA_CHECK(cudaMemGetInfo(&free_bytes, &device_bytes));
  const auto needed =
      static_cast<std::uint64_t>(Product::device_bytes(plan, n_pad, replicas, steps));
  if (needed > free_bytes) {
    invalid_run(kRun, "the run needs " + mebibytes_up(needed) + " MiB on device " +
                          std::to_string(options.device) + ", " + mebibytes_down(free_bytes) +
                          " MiB are free (N_pad = " + std::to_string(n_pad) + ", R = " +
                          std::to_string(replicas) + ", M = " + std::to_string(steps) + ")");
  }

  // Preparation after the preconditions.
  const int threads_requested = options.check_threads > 0 ? options.check_threads : max_threads;
  const std::vector<float> p_host = pressure_schedule(params.a0, steps);
  const float dt = params.dt;
  const float dt_a0 = params.dt * params.a0;
  const auto un = static_cast<std::size_t>(n);
  const auto un_pad = static_cast<std::size_t>(n_pad);
  const auto ur = static_cast<std::size_t>(replicas);
  const std::size_t elements = un_pad * ur;

  std::vector<std::int8_t> dense_rows;
  if constexpr (!OwnRowsProduct<Product>) {
    if (dense != nullptr) {
      dense_rows.resize(un * un_pad);
      dense_rows_int8(*dense, 0, n, n_pad, dense_rows);
    }
  }
  const Stream stream;
  Product product(inst, plan, n_pad, replicas, options, dense_rows, stream.get());
  int sm_count = 0;
  SBMC_CUDA_CHECK(
      cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, options.device));

  const DeviceBuffer<float> x(elements);
  const DeviceBuffer<float> y(elements);
  constexpr bool alias = Ballistic<Product> && std::is_same_v<S, float>;
  const DeviceBuffer<S> s0(alias ? 0 : elements);
  const DeviceBuffer<S> s1(elements);
  const DeviceBuffer<F> f(elements);
  const DeviceBuffer<std::int8_t> best(elements);
  const DeviceBuffer<long long> e_acc(ur);
  const DeviceBuffer<long long> best_e(ur);
  const DeviceBuffer<long long> final_e(ur);
  const DeviceBuffer<int> best_step(ur);
  const DeviceBuffer<unsigned char> flag(ur);
  const DeviceBuffer<float> p(static_cast<std::size_t>(steps));
  copy_to_device_async(p, std::span<const float>(p_host), stream);

  detail::SbDevice<S, F> d;
  d.n = n;
  d.n_pad = n_pad;
  d.replicas = replicas;
  d.x = x.data();
  d.y = y.data();
  if constexpr (alias) {
    d.s[0] = d.x;
  } else {
    d.s[0] = s0.data();
  }
  d.s[1] = s1.data();
  d.f = f.data();
  d.best = best.data();
  d.e_acc = e_acc.data();
  d.best_e = best_e.data();
  d.final_e = final_e.data();
  d.best_step = best_step.data();
  d.flag = flag.data();
  d.p = p.data();

  SbResult result;
  result.n = n;
  result.replicas = replicas;
  result.steps = steps;
  result.first_replica = params.first_replica;
  result.c0 = c0;
  result.total_weight = total;
  result.trace_steps = trace_steps;
  result.per_replica.resize(ur);
  result.best_spins.resize(un * ur);
  if (options.keep_final_state) {
    result.final_x.resize(un * ur);
    result.final_y.resize(un * ur);
  }
  result.trace_x.resize(static_cast<std::size_t>(trace_steps) * un * ur);
  result.trace_y.resize(static_cast<std::size_t>(trace_steps) * un * ur);
  std::vector<long long> host_best_e(ur);
  std::vector<long long> host_final_e(ur);
  std::vector<int> host_best_step(ur);
  std::vector<CheckStatus> status(ur);

  using Bsb = detail::BallisticLaunch<S>;
  if constexpr (Ballistic<Product>) {
    Bsb::init(d, params.seed, params.first_replica, sm_count, stream.get());
  } else if constexpr (RowMajorProduct<Product>) {
    detail::launch_sb_rows_init(d, params.seed, params.first_replica, sm_count, stream.get());
  } else {
    detail::launch_sb_fp32_init(d, params.seed, params.first_replica, sm_count, stream.get());
  }
  SBMC_CUDA_CHECK(cudaStreamSynchronize(stream.get()));

  if constexpr (FusedStepProduct<Product>) {
    product.prepare_step(d, p_host[0], dt, c0, dt_a0, stream.get());
    detail::launch_sb_fp32_init(d, params.seed, params.first_replica, sm_count, stream.get());
    SBMC_CUDA_CHECK(cudaStreamSynchronize(stream.get()));
  } else {
    product.prepare(d.s[0], d.f);
  }

  // Keep the entire evaluation on the same stream. The sign buffer is reused only
  // after copying improved signs, including on the final evaluation.
  const auto evaluate = [&](int m, bool final) {
    if constexpr (Ballistic<Product>) {
      Bsb::signs(d, stream.get());
      product.run(d.s[1], d.f);
      Bsb::energy(d, stream.get());
      Bsb::balance(d, m, final, stream.get());
      Bsb::copy_best(d, stream.get());
    }
  };

  const int last = steps % 2;  // s(M)
  const auto enqueue = [&] {
    for (int m = 0; m < steps; ++m) {
      if constexpr (Ballistic<Product>) {
        if (params.eval_every > 0 && m % params.eval_every == 0) {
          evaluate(m, false);
        }
        product.run(d.s[0], d.f);
        Bsb::step(d, m, dt, c0, dt_a0, stream.get());
      } else {
        const int cur = m % 2;
        if constexpr (FusedStepProduct<Product>) {
          product.step(d, cur, m, p_host[static_cast<std::size_t>(m)], dt, c0, dt_a0, stream.get());
        } else {
          product.run(d.s[cur], d.f);
          if constexpr (RowMajorProduct<Product>) {
            detail::launch_sb_rows_step(d, cur, m, dt, c0, dt_a0, true, sm_count, stream.get());
          } else {
            detail::launch_sb_fp32_step(d, cur, m, dt, c0, dt_a0, true, stream.get());
          }
        }
        detail::launch_sb_fp32_balance(d, m, false, stream.get());
      }
      if (m < trace_steps) {
        const std::size_t at = static_cast<std::size_t>(m) * un * ur;
        if constexpr (RowMajorProduct<Product>) {
          const auto bytes = un * ur * sizeof(float);
          SBMC_CUDA_CHECK(cudaMemcpyAsync(result.trace_x.data() + at, d.x, bytes,
                                          cudaMemcpyDeviceToHost, stream.get()));
          SBMC_CUDA_CHECK(cudaMemcpyAsync(result.trace_y.data() + at, d.y, bytes,
                                          cudaMemcpyDeviceToHost, stream.get()));
        } else {
          SBMC_CUDA_CHECK(cudaMemcpy2DAsync(result.trace_x.data() + at, un * sizeof(float), d.x,
                                            un_pad * sizeof(float), un * sizeof(float), ur,
                                            cudaMemcpyDeviceToHost, stream.get()));
          SBMC_CUDA_CHECK(cudaMemcpy2DAsync(result.trace_y.data() + at, un * sizeof(float), d.y,
                                            un_pad * sizeof(float), un * sizeof(float), ur,
                                            cudaMemcpyDeviceToHost, stream.get()));
        }
      }
    }
    if constexpr (Ballistic<Product>) {
      evaluate(steps, true);
    } else {
      product.run(d.s[last], d.f);
      if constexpr (RowMajorProduct<Product>) {
        detail::launch_sb_rows_step(d, last, steps, dt, c0, dt_a0, false, sm_count, stream.get());
      } else {
        detail::launch_sb_fp32_step(d, last, steps, dt, c0, dt_a0, false, stream.get());
      }
      detail::launch_sb_fp32_balance(d, steps, true, stream.get());
      if constexpr (RowMajorProduct<Product>) {
        detail::launch_sb_rows_copy_best(d, last, sm_count, stream.get());
      } else {
        detail::launch_sb_fp32_copy_best(d, last, stream.get());
      }
    }
  };

  RunGraph graph;
  std::size_t graph_nodes = 0;
  double graph_ms = 0.0;
  if (options.cuda_graph) {
    const auto start = Clock::now();
    graph_nodes = graph.capture(stream.get(), kRun, enqueue);
    graph_ms = milliseconds(start, Clock::now());
  }

  // Run.
  const Clock::time_point t1 = Clock::now();
  if (options.cuda_graph) {
    graph.launch(stream.get());
  } else {
    enqueue();
  }
  SBMC_CUDA_CHECK(cudaStreamSynchronize(stream.get()));
  const Clock::time_point t2 = Clock::now();

  // Check: recompute every best energy on the device, then independently check selected cuts.
  const bool device_check = options.check == SbGpuCheck::device;
  std::vector<long long> host_check_e;
  if (device_check) {
    host_check_e.resize(ur);
    if constexpr (Ballistic<Product>) {
      Bsb::check_load(d, stream.get());
      product.run(d.s[1], d.f);
      Bsb::energy(d, stream.get());
    } else {
      const int k = 1 - last;
      if constexpr (RowMajorProduct<Product>) {
        detail::launch_sb_rows_check_load(d, k, sm_count, stream.get());
      } else {
        detail::launch_sb_fp32_check_load(d, k, stream.get());
      }
      product.run(detail::sb_fp32_signs(d, k), d.f);
      if constexpr (RowMajorProduct<Product>) {
        detail::launch_sb_rows_check_energy(d, k, sm_count, stream.get());
      } else {
        detail::launch_sb_fp32_check_energy(d, k, stream.get());
      }
    }
    copy_to_host_async(std::span<long long>(host_check_e), e_acc, stream);
  }
  copy_to_host_async(std::span<long long>(host_best_e), best_e, stream);
  copy_to_host_async(std::span<int>(host_best_step), best_step, stream);
  copy_to_host_async(std::span<long long>(host_final_e), final_e, stream);
  const auto copy_state = [&](auto& host, const auto* device) {
    if constexpr (RowMajorProduct<Product>) {
      SBMC_CUDA_CHECK(cudaMemcpyAsync(host.data(), device, un * ur * sizeof(*device),
                                      cudaMemcpyDeviceToHost, stream.get()));
    } else {
      copy_columns(host, device, n, n_pad, replicas, stream.get());
    }
  };
  copy_state(result.best_spins, best.data());
  if (options.keep_final_state) {
    copy_state(result.final_x, d.x);
    copy_state(result.final_y, d.y);
  }
  SBMC_CUDA_CHECK(cudaStreamSynchronize(stream.get()));
  if constexpr (RowMajorProduct<Product>) {
    detail::sb_rows_transpose(result.trace_x, un, ur);
    detail::sb_rows_transpose(result.trace_y, un, ur);
    detail::sb_rows_transpose(result.best_spins, un, ur);
    detail::sb_rows_transpose(result.final_x, un, ur);
    detail::sb_rows_transpose(result.final_y, un, ur);
  }
  for (std::size_t r = 0; r < ur; ++r) {
    SbReplicaResult& out = result.per_replica[r];
    out.best_energy = host_best_e[r];
    out.best_cut = (total - host_best_e[r]) / 2;
    out.best_step = host_best_step[r];
    out.final_cut = (total - host_final_e[r]) / 2;
  }
  std::int64_t energy_mismatch = -1;
  std::vector<int> selected;
  if (device_check) {
    for (auto& energy : host_check_e) {
      energy = -energy / 2;
    }
    energy_mismatch = detail::first_energy_mismatch(host_best_e, host_check_e);
    std::vector<std::int64_t> cuts(ur);
    for (std::size_t r = 0; r < ur; ++r) {
      cuts[r] = result.per_replica[r].best_cut;
    }
    selected = detail::host_check_replicas(cuts);
  }
  if (energy_mismatch < 0 && dense != nullptr) {
    if constexpr (OwnRowsProduct<Product>) {
      result.threads = check_cuts(
          result, threads_requested, [&](std::span<const Spin> s) { return cut_direct(*dense, s); },
          status, selected);
    } else {
      const std::span<const std::int8_t> rows(dense_rows);
      result.threads = check_cuts(
          result, threads_requested,
          [&](std::span<const Spin> s) {
            return sbmc::detail::cut_dense_rows_unchecked(rows, n, n_pad, s);
          },
          status, selected);
    }
  } else if (energy_mismatch < 0) {
    const Graph& g = std::get<Graph>(inst);
    result.threads = check_cuts(
        result, threads_requested,
        [&](std::span<const Spin> s) { return sbmc::detail::cut_edges_unchecked(g, s); }, status,
        selected);
  }
  const Clock::time_point t3 = Clock::now();
  if (energy_mismatch >= 0) {
    const auto r = static_cast<std::size_t>(energy_mismatch);
    throw Error(std::string(kRun) + ": internal error: replica " + std::to_string(r) +
                ": the device check gives energy " + std::to_string(host_check_e[r]) +
                ", best_energy is " + std::to_string(host_best_e[r]));
  }
  for (std::size_t r = 0; r < ur; ++r) {
    if (status[r].mismatch) {
      throw Error(std::string(kRun) + ": internal error: replica " + std::to_string(r) +
                  ": the direct cut gives " + std::to_string(status[r].cut) +
                  ", (W - best_energy) / 2 gives " +
                  std::to_string(result.per_replica[r].best_cut));
    }
  }
  result.times.prep_ms = milliseconds(t0, t1);
  result.times.run_ms = milliseconds(t1, t2);
  result.times.check_ms = milliseconds(t2, t3);
  if (options.report != nullptr) {
    *options.report = product.report();
    if (options.cuda_graph) {
      options.report->graph = true;
      options.report->graph_nodes = static_cast<std::int64_t>(graph_nodes);
      options.report->graph_ms = graph_ms;
    }
  }
  return result;
}

SbResult run_sb_gpu_ballistic(const Instance& inst, const SbParams& params,
                              const SbGpuOptions& options, int trace_steps) {
  switch (options.precision) {
    case SbPrecision::tf32:
      return run_engine<BallisticProduct<SbPrecision::tf32>>(inst, params, options, trace_steps);
    case SbPrecision::fp16:
      return run_engine<BallisticProduct<SbPrecision::fp16>>(inst, params, options, trace_steps);
    case SbPrecision::bf16:
      return run_engine<BallisticProduct<SbPrecision::bf16>>(inst, params, options, trace_steps);
    case SbPrecision::fp32:
    default:  // check_options rejects invalid values in (c), after (a) and (b).
      return run_engine<BallisticProduct<SbPrecision::fp32>>(inst, params, options, trace_steps);
  }
}

SbResult run_sb_gpu_fp32(const Instance& inst, const SbParams& params, const SbGpuOptions& options,
                         int trace_steps) {
  return run_engine<Fp32Product>(inst, params, options, trace_steps);
}

SbResult run_sb_gpu_int8(const Instance& inst, const SbParams& params, const SbGpuOptions& options,
                         int trace_steps) {
  return run_engine<Int8Product>(inst, params, options, trace_steps);
}

SbResult run_sb_gpu_bits(const Instance& inst, const SbParams& params, const SbGpuOptions& options,
                         int trace_steps) {
  return run_engine<BitsProduct>(inst, params, options, trace_steps);
}

SbResult run_sb_gpu_bmma(const Instance& inst, const SbParams& params, const SbGpuOptions& options,
                         int trace_steps) {
  return run_engine<BmmaProduct>(inst, params, options, trace_steps);
}

// G3 (tile_fused) and variant (c): the same preconditions, in the same order, for both products.
SbResult run_sb_gpu_tile(const Instance& inst, const SbParams& params, const SbGpuOptions& options,
                         int trace_steps) {
  if (options.tile_fused) {
    return run_engine<TileProduct<true>>(inst, params, options, trace_steps);
  }
  return run_engine<TileProduct<false>>(inst, params, options, trace_steps);
}

SbResult run_sb_gpu_wmma(const Instance& inst, const SbParams& params, const SbGpuOptions& options,
                         int trace_steps) {
  if (options.wmma_fused) {
    return run_engine<WmmaProduct<true>>(inst, params, options, trace_steps);
  }
  return run_engine<WmmaProduct<false>>(inst, params, options, trace_steps);
}

SbResult run_sb_gpu_sparse(const Instance& inst, const SbParams& params,
                           const SbGpuOptions& options, int trace_steps) {
  return run_engine<SparseProduct>(inst, params, options, trace_steps);
}

SbResult run_sb_gpu_stream(const Instance& inst, const SbParams& params,
                           const SbGpuOptions& options, int trace_steps) {
  return run_engine<StreamProduct>(inst, params, options, trace_steps);
}

}  // namespace sbmc::gpu
