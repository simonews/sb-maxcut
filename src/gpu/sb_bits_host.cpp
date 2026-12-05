// G4, the host side (src/gpu/sb_bits.hpp): the rows of J in bits, the device bytes, the upload in
// panels, the candidates and the product of the engine of sb_fp32_host.cpp (which owns J and the
// packed signs, and chooses the configuration in prep).
#include <cuda_runtime_api.h>

#include <algorithm>
#include <bit>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <limits>
#include <span>
#include <string>
#include <variant>
#include <vector>

#include <sbmc/error.hpp>
#include <sbmc/instance.hpp>
#include <sbmc/sb.hpp>
#include <sbmc/sb_gpu.hpp>

#include "gpu/check.hpp"
#include "gpu/resources.hpp"
#include "gpu/sb_bits.hpp"
#include "gpu/sb_fp32.hpp"

namespace sbmc::gpu {
namespace {

constexpr std::int64_t kMaxSpins = std::numeric_limits<std::int32_t>::max();  // 2^31 - 1
constexpr std::int64_t kMiB = std::int64_t{1} << 20;
constexpr std::int64_t kMargin = 64 * kMiB;
constexpr std::int64_t kPanelBytes = 64 * kMiB;      // panels of J on the host
constexpr std::int64_t kInt8ChunkBytes = 16 * kMiB;  // INT8 rows of a DenseSpinGlass per chunk
constexpr const char* kWeightText = ": weights must be +1 or -1 for the bit product";
constexpr const char* kCompleteText =
    "the 1-bit encoding requires every off-diagonal coupling to be +1 or -1";

using Clock = std::chrono::steady_clock;

[[noreturn]] void invalid(const char* function, const std::string& reason) {
  throw InvalidArgument(std::string(function) + ": " + reason);
}

std::int64_t spins_of(const Instance& inst) {
  return std::visit([](const auto& g) { return g.n; }, inst);
}

// --- Checks: copies of those of src/core/instance.cpp, with the prefix of the caller ----------

std::string edge_text(std::size_t index, const Edge& e) {
  return "edge " + std::to_string(index) + " (u = " + std::to_string(e.u) +
         ", v = " + std::to_string(e.v) + ", w = " + std::to_string(e.w) + ")";
}

void check_spin_count(std::int64_t n, const char* function) {
  if (n < 1 || n > kMaxSpins) {
    invalid(function, "number of spins n = " + std::to_string(n) + " is outside [1, 2147483647]");
  }
}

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

// |w| = 1 on every edge of a Graph (valid edges).
void check_unit_weights(const Instance& inst, const char* function) {
  if (const auto* g = std::get_if<Graph>(&inst)) {
    for (std::size_t k = 0; k < g->edges.size(); ++k) {
      if (g->edges[k].w != 1 && g->edges[k].w != -1) {
        invalid(function, edge_text(k, g->edges[k]) + kWeightText);
      }
    }
  }
}

// Every off-diagonal coupling is +-1: a DenseSpinGlass, or a Graph (valid, unit weights) with
// n (n - 1) / 2 edges, which are then all the pairs.
bool complete(const Instance& inst) {
  if (const auto* g = std::get_if<Graph>(&inst)) {
    const auto n = static_cast<std::uint64_t>(g->n);
    return static_cast<std::uint64_t>(g->edges.size()) == n * (n - 1) / 2;
  }
  return true;
}

bool known_encoding(SbBitEncoding encoding) {
  return encoding == SbBitEncoding::automatic || encoding == SbBitEncoding::one_bit ||
         encoding == SbBitEncoding::two_bit;
}

// The instance, the weights, the encoding and the completeness, as bits_rows (first part).
void check_matrix(const Instance& inst, SbBitEncoding encoding, const char* function) {
  if (const auto* g = std::get_if<Graph>(&inst)) {
    check_graph(*g, function);
  } else {
    check_spin_count(spins_of(inst), function);
  }
  check_unit_weights(inst, function);
  if (encoding != SbBitEncoding::one_bit && encoding != SbBitEncoding::two_bit) {
    invalid(function,
            "the encoding must be one_bit or two_bit (automatic is resolved by run_sb_gpu_bits)");
  }
  if (encoding == SbBitEncoding::one_bit && !complete(inst)) {
    invalid(function, kCompleteText);
  }
}

void check_n_pad(std::int64_t n, std::int64_t n_pad, const char* function) {
  if (n_pad < n || n_pad > kMaxSpins) {
    invalid(function, "n_pad = " + std::to_string(n_pad) + " is outside [n = " + std::to_string(n) +
                          ", 2147483647]");
  }
  if (n_pad % 32 != 0) {
    invalid(function, "n_pad = " + std::to_string(n_pad) + " must be a multiple of 32");
  }
}

// --- Rows in bits ------------------------------------------------------------------------------

// Packs one row of INT8 couplings (n_pad elements): value, and mask with its popcount (two_bit).
void pack_row(const std::int8_t* row, std::int64_t words, bool two_bit, std::uint32_t* value,
              std::uint32_t* mask, std::int32_t* degree) {
  std::int32_t count = 0;
  for (std::int64_t w = 0; w < words; ++w) {
    value[w] = detail::sb_bits_pack_word(row, w);
    if (two_bit) {
      std::uint32_t m = 0;
      for (int t = 0; t < 32; ++t) {
        m |= static_cast<std::uint32_t>(row[32 * w + t] != 0) << t;
      }
      mask[w] = m;
      count += std::popcount(m);
    }
  }
  if (two_bit) {
    *degree = count;
  }
}

// Rows [row_begin, row_end) without checks (the caller has checked instance, weights, encoding and
// shape); mask and degree are null with one_bit.
void rows_unchecked(const Instance& inst, std::int64_t row_begin, std::int64_t row_end,
                    std::int64_t n_pad, bool two_bit, std::uint32_t* value, std::uint32_t* mask,
                    std::int32_t* degree) {
  const std::int64_t words = n_pad / 32;
  const std::int64_t rows = row_end - row_begin;
  if (rows <= 0) {
    return;
  }
  if (const auto* g = std::get_if<Graph>(&inst)) {
    std::fill(value, value + rows * words, 0u);
    if (two_bit) {
      std::fill(mask, mask + rows * words, 0u);
      std::fill(degree, degree + rows, 0);
    }
    const auto set = [&](std::int64_t i, std::int64_t j, bool minus_one) {
      if (i < row_begin || i >= row_end) {
        return;
      }
      const std::int64_t at = (i - row_begin) * words + j / 32;
      const std::uint32_t bit = std::uint32_t{1} << (j % 32);
      if (minus_one) {
        value[at] |= bit;
      }
      if (two_bit) {
        mask[at] |= bit;
        ++degree[i - row_begin];
      }
    };
    for (const Edge& e : g->edges) {
      const bool minus_one = e.w == 1;  // J = -w = -1
      set(e.u, e.v, minus_one);
      set(e.v, e.u, minus_one);
    }
    return;
  }
  const auto& dense = std::get<DenseSpinGlass>(inst);
  std::int64_t chunk_rows = std::max<std::int64_t>(1, kInt8ChunkBytes / n_pad);
  if (chunk_rows >= 4) {
    chunk_rows = chunk_rows / 4 * 4;
  }
  std::vector<std::int8_t> chunk(static_cast<std::size_t>(std::min(chunk_rows, rows) * n_pad));
  for (std::int64_t begin = row_begin; begin < row_end; begin += chunk_rows) {
    const std::int64_t end = std::min(begin + chunk_rows, row_end);
    dense_rows_int8(dense, begin, end, n_pad, std::span<std::int8_t>(chunk.data(), chunk.size()));
    for (std::int64_t i = begin; i < end; ++i) {
      const std::int64_t k = i - row_begin;
      pack_row(chunk.data() + (i - begin) * n_pad, words, two_bit, value + k * words,
               two_bit ? mask + k * words : nullptr, two_bit ? degree + k : nullptr);
    }
  }
}

// J on the device in panels; no checks (see upload_bits_j).
BitsMatrix upload_unchecked(const Instance& inst, std::int64_t n_pad, SbBitEncoding encoding,
                            std::span<const std::int8_t> dense_rows) {
  const bool two_bit = encoding == SbBitEncoding::two_bit;
  BitsMatrix j;
  j.encoding = encoding;
  j.n = spins_of(inst);
  j.n_pad = n_pad;
  j.words = n_pad / 32;
  const auto un_pad = static_cast<std::size_t>(n_pad);
  const auto uwords = static_cast<std::size_t>(j.words);
  j.value = DeviceBuffer<std::uint32_t>(un_pad * uwords);
  if (two_bit) {
    j.mask = DeviceBuffer<std::uint32_t>(un_pad * uwords);
    j.degree = DeviceBuffer<std::int32_t>(un_pad);
  }
  const std::int64_t row_bytes = 4 * j.words * (two_bit ? 2 : 1) + (two_bit ? 4 : 0);
  const std::int64_t panel_rows = std::clamp<std::int64_t>(kPanelBytes / row_bytes, 1, n_pad);
  std::vector<std::uint32_t> value(static_cast<std::size_t>(panel_rows) * uwords);
  std::vector<std::uint32_t> mask(two_bit ? value.size() : 0);
  std::vector<std::int32_t> degree(two_bit ? static_cast<std::size_t>(panel_rows) : 0);
  for (std::int64_t begin = 0; begin < n_pad; begin += panel_rows) {
    const std::int64_t end = std::min(begin + panel_rows, n_pad);
    const std::int64_t rows = end - begin;
    if (dense_rows.empty()) {
      rows_unchecked(inst, begin, end, n_pad, two_bit, value.data(), mask.data(), degree.data());
    } else {
      for (std::int64_t i = begin; i < end; ++i) {
        const std::int64_t k = i - begin;
        std::uint32_t* const v = value.data() + k * j.words;
        std::uint32_t* const m = two_bit ? mask.data() + k * j.words : nullptr;
        std::int32_t* const d = two_bit ? degree.data() + k : nullptr;
        if (i < j.n) {
          pack_row(dense_rows.data() + i * n_pad, j.words, two_bit, v, m, d);
        } else {
          std::fill(v, v + j.words, 0u);
          if (two_bit) {
            std::fill(m, m + j.words, 0u);
            *d = 0;
          }
        }
      }
    }
    const auto words_bytes = static_cast<std::size_t>(rows * j.words) * sizeof(std::uint32_t);
    SBMC_CUDA_CHECK(cudaMemcpy(j.value.data() + begin * j.words, value.data(), words_bytes,
                               cudaMemcpyHostToDevice));
    if (two_bit) {
      SBMC_CUDA_CHECK(cudaMemcpy(j.mask.data() + begin * j.words, mask.data(), words_bytes,
                                 cudaMemcpyHostToDevice));
      SBMC_CUDA_CHECK(cudaMemcpy(j.degree.data() + begin, degree.data(),
                                 static_cast<std::size_t>(rows) * sizeof(std::int32_t),
                                 cudaMemcpyHostToDevice));
    }
  }
  // A copy from pageable memory may return before its DMA ends, on the legacy stream.
  SBMC_CUDA_CHECK(cudaDeviceSynchronize());
  return j;
}

double milliseconds(Clock::time_point from, Clock::time_point to) {
  return std::chrono::duration<double, std::milli>(to - from).count();
}

}  // namespace

// --- Public parts of sb_bits.hpp ---------------------------------------------------------------

std::vector<int> sb_bits_candidates(int replicas) {
  if (replicas < 1) {
    invalid("sb_bits_candidates", "replicas = " + std::to_string(replicas) + " must be at least 1");
  }
  std::vector<int> candidates;
  for (int k = 0; k < static_cast<int>(std::size(kSbBitsConfigs)); ++k) {
    if (replicas <= kSbBitsConfigs[k].max_replicas) {
      candidates.push_back(k);
    }
  }
  return candidates;
}

void bits_rows(const Instance& inst, std::int64_t row_begin, std::int64_t row_end,
               std::int64_t n_pad, SbBitEncoding encoding, std::span<std::uint32_t> value,
               std::span<std::uint32_t> mask, std::span<std::int32_t> degree) {
  constexpr const char* kFunction = "bits_rows";
  check_matrix(inst, encoding, kFunction);
  check_n_pad(spins_of(inst), n_pad, kFunction);
  if (row_begin < 0 || row_begin > row_end || row_end > n_pad) {
    invalid(kFunction,
            "the row range [" + std::to_string(row_begin) + ", " + std::to_string(row_end) +
                ") does not satisfy 0 <= row_begin <= row_end <= n_pad = " + std::to_string(n_pad));
  }
  const auto rows = static_cast<std::uint64_t>(row_end - row_begin);
  const std::uint64_t words = rows * static_cast<std::uint64_t>(n_pad / 32);
  if (value.size() < words) {
    invalid(kFunction, "value has " + std::to_string(value.size()) +
                           " elements, (row_end - row_begin) * W = " + std::to_string(words) +
                           " are needed");
  }
  const bool two_bit = encoding == SbBitEncoding::two_bit;
  if (two_bit && mask.size() < words) {
    invalid(kFunction, "mask has " + std::to_string(mask.size()) + " elements, " +
                           std::to_string(words) + " are needed with two_bit");
  }
  if (two_bit && degree.size() < rows) {
    invalid(kFunction, "degree has " + std::to_string(degree.size()) +
                           " elements, row_end - row_begin = " + std::to_string(rows) +
                           " are needed with two_bit");
  }
  if (!two_bit && (!mask.empty() || !degree.empty())) {
    invalid(kFunction, "mask and degree must be empty with one_bit");
  }
  rows_unchecked(inst, row_begin, row_end, n_pad, two_bit, value.data(),
                 two_bit ? mask.data() : nullptr, two_bit ? degree.data() : nullptr);
}

std::int64_t sb_bits_device_bytes(std::int64_t n_pad, int replicas, int steps,
                                  SbBitEncoding encoding) {
  constexpr const char* kFunction = "sb_bits_device_bytes";
  if (n_pad < 1) {
    invalid(kFunction, "n_pad = " + std::to_string(n_pad) + " must be at least 1");
  }
  if (n_pad % 32 != 0) {
    invalid(kFunction, "n_pad = " + std::to_string(n_pad) + " must be a multiple of 32");
  }
  if (replicas < 1) {
    invalid(kFunction, "replicas = " + std::to_string(replicas) + " must be at least 1");
  }
  if (steps < 1) {
    invalid(kFunction, "steps = " + std::to_string(steps) + " must be at least 1");
  }
  if (encoding != SbBitEncoding::one_bit && encoding != SbBitEncoding::two_bit) {
    invalid(kFunction, "the encoding must be one_bit or two_bit");
  }
  constexpr std::int64_t kSaturated = std::numeric_limits<std::int64_t>::max();
  std::int64_t square = 0;
  if (__builtin_mul_overflow(n_pad, n_pad, &square)) {
    return kSaturated;
  }
  const bool two_bit = encoding == SbBitEncoding::two_bit;
  std::int64_t total = kMargin + (two_bit ? square / 4 + 4 * n_pad : square / 8);
  const std::int64_t r = replicas;
  const std::int64_t terms[][2] = {{15 * n_pad, r}, {n_pad / 8, r}, {29, r}, {4, steps}};
  for (const auto& term : terms) {
    std::int64_t product = 0;
    if (__builtin_mul_overflow(term[0], term[1], &product) ||
        __builtin_add_overflow(total, product, &total)) {
      return kSaturated;
    }
  }
  return total;
}

BitsMatrix upload_bits_j(const Instance& inst, std::int64_t n_pad, SbBitEncoding encoding,
                         std::span<const std::int8_t> dense_rows) {
  constexpr const char* kFunction = "upload_bits_j";
  check_matrix(inst, encoding, kFunction);
  check_n_pad(spins_of(inst), n_pad, kFunction);
  if (!dense_rows.empty() &&
      (!std::holds_alternative<DenseSpinGlass>(inst) ||
       dense_rows.size() != static_cast<std::uint64_t>(spins_of(inst)) * n_pad)) {
    invalid(kFunction, "dense_rows must contain exactly n * n_pad elements of a DenseSpinGlass");
  }
  return upload_unchecked(inst, n_pad, encoding, dense_rows);
}

namespace detail {

void sb_bits_check_pack(std::int64_t n_pad, int replicas) {
  if (n_pad < 32 || n_pad % 32 != 0 || replicas < 1) {
    invalid("launch_sb_bits_pack", "n_pad = " + std::to_string(n_pad) +
                                       " must be a positive multiple of 32 and replicas = " +
                                       std::to_string(replicas) + " at least 1");
  }
}

void sb_bits_check_field(int config, const BitsMatrix& j, int replicas) {
  const std::vector<int> candidates = sb_bits_candidates(replicas);
  if (std::find(candidates.begin(), candidates.end(), config) == candidates.end()) {
    invalid("launch_sb_bits_field",
            "configuration " + std::to_string(config) +
                " is not available with replicas = " + std::to_string(replicas));
  }
  const bool two_bit = j.encoding == SbBitEncoding::two_bit;
  if ((!two_bit && j.encoding != SbBitEncoding::one_bit) || j.n < 1 || j.n > j.n_pad ||
      j.n_pad % kSbFp32PadMultiple != 0 || j.words != j.n_pad / 32 ||
      j.value.size() != static_cast<std::size_t>(j.n_pad * j.words) ||
      (two_bit &&
       (j.mask.size() != j.value.size() || j.degree.size() != static_cast<std::size_t>(j.n_pad)))) {
    invalid("launch_sb_bits_field",
            "j is not a matrix of upload_bits_j with N_pad a multiple of 128");
  }
}

}  // namespace detail

// --- The product of the engine -----------------------------------------------------------------

void BitsProduct::check_options(const SbGpuOptions& options, const SbParams& params) {
  if (!known_encoding(options.bit_encoding)) {
    invalid(kRun, "bit_encoding = " + std::to_string(static_cast<int>(options.bit_encoding)) +
                      " is not automatic (0), one_bit (1) or two_bit (2)");
  }
  if (options.bit_config < -1 || options.bit_config > 2) {
    invalid(kRun, "bit_config = " + std::to_string(options.bit_config) + " is outside [-1, 2]");
  }
  if (options.bit_config == 0 && params.replicas > kSbBitsConfigs[0].max_replicas) {
    invalid(kRun, "bit_config 0 (warp_rows) requires replicas <= 32");
  }
}

BitsProduct::Plan BitsProduct::check_instance(const Instance& inst, const SbGpuOptions& options) {
  check_unit_weights(inst, kRun);
  const bool full = complete(inst);
  if (options.bit_encoding == SbBitEncoding::one_bit && !full) {
    invalid(kRun, kCompleteText);
  }
  Plan plan;
  plan.encoding = options.bit_encoding == SbBitEncoding::automatic
                      ? (full ? SbBitEncoding::one_bit : SbBitEncoding::two_bit)
                      : options.bit_encoding;
  return plan;
}

std::int64_t BitsProduct::device_bytes(const Plan& plan, std::int64_t n_pad, int replicas,
                                       int steps) {
  return sb_bits_device_bytes(n_pad, replicas, steps, plan.encoding);
}

BitsProduct::BitsProduct(const Instance& inst, const Plan& plan, std::int64_t n_pad, int replicas,
                         const SbGpuOptions& options, std::span<const std::int8_t> dense_rows,
                         cudaStream_t stream)
    : j_(upload_unchecked(inst, n_pad, plan.encoding, dense_rows)),
      bits_(static_cast<std::size_t>(replicas) * static_cast<std::size_t>(n_pad / 32)),
      stream_(stream),
      replicas_(replicas),
      forced_(options.bit_config) {}

void BitsProduct::prepare(const S* s, F* f) {
  const auto start = Clock::now();
  if (forced_ >= 0) {
    chosen_ = forced_;
    candidates_ = 1;
  } else {
    const std::vector<int> candidates = sb_bits_candidates(replicas_);
    candidates_ = static_cast<int>(candidates.size());
    EventTimer timer;
    double best = std::numeric_limits<double>::infinity();
    int selected = candidates.front();
    for (const int k : candidates) {
      chosen_ = k;
      run(s, f);  // not measured
      double cost = std::numeric_limits<double>::infinity();
      for (int rep = 0; rep < 3; ++rep) {
        timer.start(stream_);
        run(s, f);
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

void BitsProduct::run(const S* s, F* f) const {
  detail::launch_sb_bits_pack(s, bits_.data(), j_.n_pad, replicas_, stream_);
  detail::launch_sb_bits_field(chosen_, j_, bits_.data(), f, replicas_, stream_);
}

SbGpuReport BitsProduct::report() const {
  return {j_.encoding == SbBitEncoding::one_bit ? "popc_b1" : "popc_b2",
          kSbBitsConfigs[chosen_].name, candidates_, chosen_, tuning_ms_};
}

}  // namespace sbmc::gpu
