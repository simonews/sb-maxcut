// G4 (phase 12): run_sb_gpu_bits of sbmc/sb_gpu.hpp and the bit product of src/gpu/sb_bits.hpp.
// Seed 1 and the automatic c0 where a case does not say otherwise. Matrices: "random" is
// random_pm1_graph(n) (J in {-1, 0, +1}, density about 50%, as in test_sb_gpu); "complete" is the
// complete Graph with weights +-1 from the same generator without the presence bit;
// DenseSpinGlass{1031, 3}.
//
// H, in every build and also without a GPU: sb_bits_device_bytes on the values of F12-C1 and on its
// errors; sb_bits_candidates; T5: bits_rows decoded equal to dense_rows_int8 element by element
// (padding and diagonal 0, degree = nonzeros of the row) on four_nodes, sparse_24_unit,
// torus_4x6_pm1, G1, random 1031, complete 200 and DenseSpinGlass{1031, 3}, partial row ranges up
// to n_pad, one_bit where allowed, elements after the range untouched; the preconditions of
// bits_rows and upload_bits_j; sb_bits_pack_word there and back on random columns with padding;
// the preconditions (a)-(g) of run_sb_gpu_bits with their messages and order, without a GPU also
// (h); G1 and G2 ignore bit_encoding and bit_config.
// T4 host, always: the SBMC_HD functions (pack, term, finish) against the naive int64 product on
// dense_rows_int8, two_bit on random and complete, one_bit on complete and DenseSpinGlass{1031, 3},
// n 1000 and 1031, R 1, 3, 32, 33.
// With a CUDA device: T4 GPU, the same cases with upload_bits_j, launch_sb_bits_pack (bits equal to
// the emulation: T5 on the GPU) and launch_sb_bits_field with every configuration of
// sb_bits_candidates(R), F poisoned with 0x7f before every run, every element equal to the
// expected one, padding rows 0; and n 1031 with R 1031 (two_bit random, one_bit complete,
// configurations 1 and 2). T7, strict presets only: G4 against run_sb_sequential, every field but
// threads and times bit for bit. EQ, every preset: G4 against run_sb_gpu_int8 on the same cases,
// bit for bit. INV: the split of the replicas, the forced configurations, one_bit against two_bit,
// the report (an INFO G4 CHOSEN line per case), memory, device, check_threads, check modes,
// device restored.
// Lines "<PART> G4 <case>: PASS|FAIL (<detail>)" and "INFO G4 ..."; then
// "SB_BITS_SUMMARY: H=p/t T4=p/t T7=p/t EQ=p/t INV=p/t" and "SB_BITS_VERDICT: PASS|FAIL|SKIP".
// Exit status: 0 passed, 1 failed, 77 no CUDA device with H and the host T4 passed.
#include <cuda_runtime.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <functional>
#include <iterator>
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
#include <sbmc/philox.hpp>
#include <sbmc/rudy.hpp>
#include <sbmc/sb.hpp>
#include <sbmc/sb_gpu.hpp>
#include <sbmc/sb_sequential.hpp>

#include "gpu/check.hpp"
#include "gpu/resources.hpp"
#include "gpu/sb_bits.hpp"
#include "gpu/sb_fp32.hpp"

#ifndef SBMC_TEST_DATA_DIR
#error "SBMC_TEST_DATA_DIR must be defined by CMake (absolute path of tests/data)"
#endif
#ifndef SBMC_DATA_DIR
#error "SBMC_DATA_DIR must be defined by CMake (absolute path of data/)"
#endif
#ifndef SBMC_STRICT_FP_BUILD
#error "SBMC_STRICT_FP_BUILD must be defined by CMake (1 in the strict presets, 0 otherwise)"
#endif

namespace {

using sbmc::DenseSpinGlass;
using sbmc::Edge;
using sbmc::Graph;
using sbmc::Instance;
using sbmc::SbAlgorithm;
using sbmc::SbParams;
using sbmc::SbResult;
using sbmc::gpu::BitsMatrix;
using sbmc::gpu::DeviceBuffer;
using sbmc::gpu::SbBitEncoding;
using sbmc::gpu::SbGpuCheck;
using sbmc::gpu::SbGpuOptions;
using sbmc::gpu::SbGpuReport;

constexpr bool kStrict = SBMC_STRICT_FP_BUILD != 0;
constexpr std::uint64_t kGraphSeed = 9001;  // random graphs (couplings stream), as test_sb_gpu
constexpr std::uint64_t kSignSeed = 9002;   // random signs, as test_sb_gpu
constexpr int kReplicas[] = {1, 3, 32, 33};
constexpr const char* kRun = "run_sb_gpu_bits";

enum Part { kH = 0, kT4 = 1, kT7 = 2, kEq = 3, kInv = 4 };
const char* const kPartNames[] = {"H", "T4", "T7", "EQ", "INV"};

struct Tally {
  int passed = 0;
  int total = 0;
};
Tally g_tally[5];

void report(Part part, const std::string& key, bool ok, const std::string& detail = {}) {
  std::printf("%s G4 %s: %s%s%s\n", kPartNames[part], key.c_str(), ok ? "PASS" : "FAIL",
              detail.empty() ? "" : " (", detail.empty() ? "" : (detail + ")").c_str());
  ++g_tally[part].total;
  if (ok) {
    ++g_tally[part].passed;
  }
}

int failures() {
  int count = 0;
  for (const Tally& t : g_tally) {
    count += t.total - t.passed;
  }
  return count;
}

// Runs `check`; an exception is a FAIL of `key`.
void guarded(Part part, const std::string& key, const std::function<void()>& check) {
  try {
    check();
  } catch (const std::exception& error) {
    report(part, key, false, std::string("unexpected exception: ") + error.what());
  }
}

std::uint32_t bits(float value) {
  std::uint32_t word = 0;
  std::memcpy(&word, &value, sizeof(word));
  return word;
}

Graph rudy(const char* name) {
  return sbmc::read_rudy(std::string(SBMC_TEST_DATA_DIR) + "/" + name);
}

Graph gset_g1() {
  return sbmc::read_rudy(std::string(SBMC_DATA_DIR) + "/gset/G1");
}

// random: edge (i, j) when bit 30 of a word of the couplings stream of kGraphSeed is 1, weight
// from its top bit; complete: every pair, weight from the top bit of the same word.
Graph pm1_graph(std::int64_t n, bool complete) {
  Graph g;
  g.n = n;
  for (std::int64_t i = 0; i < n; ++i) {
    for (std::int64_t j = i + 1; j < n; ++j) {
      const std::uint32_t word =
          sbmc::stream_word(kGraphSeed, sbmc::RngDomain::couplings, static_cast<std::uint32_t>(i),
                            static_cast<std::uint64_t>(j));
      if (complete || ((word >> 30) & 1u) != 0) {
        g.edges.push_back({static_cast<std::int32_t>(i), static_cast<std::int32_t>(j),
                           (word >> 31) != 0 ? -1 : 1});
      }
    }
  }
  return g;
}

Graph random_graph(std::int64_t n) {
  return pm1_graph(n, false);
}

Graph complete_graph(std::int64_t n) {
  return pm1_graph(n, true);
}

Graph two_nodes(std::int32_t w) {
  return Graph{2, {Edge{0, 1, w}}};
}

SbParams params(int replicas, int steps, float dt, float c0 = 0.0f,
                std::int64_t first_replica = 0) {
  SbParams p;
  p.algorithm = SbAlgorithm::discrete;
  p.replicas = replicas;
  p.steps = steps;
  p.dt = dt;
  p.a0 = 1.0f;
  p.c0 = c0;
  p.seed = 1;
  p.first_replica = first_replica;
  return p;
}

std::int64_t spins(const Instance& inst) {
  return std::visit([](const auto& g) { return g.n; }, inst);
}

SbGpuOptions bit_options(SbBitEncoding encoding, int config = -1) {
  SbGpuOptions options;
  options.bit_encoding = encoding;
  options.bit_config = config;
  return options;
}

SbResult run_bits(const Instance& inst, const SbParams& p, const SbGpuOptions& options = {},
                  int trace_steps = 0) {
  return sbmc::gpu::run_sb_gpu_bits(inst, p, options, trace_steps);
}

enum class Match { exact, prefix, contains };

// `call` must throw InvalidArgument whose message matches `expected`.
template <class Call>
void expect_invalid(Part part, const std::string& key, const Call& call,
                    const std::string& expected, Match match = Match::exact) {
  std::string message;
  std::string other;
  bool thrown = false;
  try {
    call();
  } catch (const sbmc::InvalidArgument& error) {
    thrown = true;
    message = error.what();
  } catch (const std::exception& error) {
    other = std::string("other exception: ") + error.what();
  }
  bool ok = false;
  if (thrown) {
    switch (match) {
      case Match::exact:
        ok = message == expected;
        break;
      case Match::prefix:
        ok = message.rfind(expected, 0) == 0;
        break;
      case Match::contains:
        ok = message.find(expected) != std::string::npos;
        break;
    }
  }
  std::string detail = thrown ? message : (other.empty() ? "no exception" : other);
  if (!ok && thrown) {
    detail += " | expected " + std::string(match == Match::exact ? "" : "~") + expected;
  }
  report(part, key, ok, detail.substr(0, 200));
}

// The message of an InvalidArgument of `call`, or "" when it throws nothing.
template <class Call>
std::string invalid_message(const Call& call) {
  try {
    call();
  } catch (const sbmc::InvalidArgument& error) {
    return error.what();
  }
  return {};
}

// Random INT8 signs, column-major n_pad x R: +-1 for i < n from the top bit of a word, 0 in the
// padding.
std::vector<std::int8_t> random_signs(std::int64_t n, std::int64_t n_pad, int replicas) {
  std::vector<std::int8_t> s(static_cast<std::size_t>(n_pad * replicas), 0);
  for (int r = 0; r < replicas; ++r) {
    for (std::int64_t i = 0; i < n; ++i) {
      const std::uint32_t word =
          sbmc::stream_word(kSignSeed, sbmc::RngDomain::couplings, static_cast<std::uint32_t>(r),
                            static_cast<std::uint64_t>(i));
      s[static_cast<std::size_t>(i + r * n_pad)] = (word >> 31) != 0 ? -1 : 1;
    }
  }
  return s;
}

template <class T>
std::vector<T> to_host(const DeviceBuffer<T>& device) {
  std::vector<T> host(device.size());
  if (!host.empty()) {
    SBMC_CUDA_CHECK(cudaMemcpy(host.data(), device.data(), device.bytes(), cudaMemcpyDeviceToHost));
  }
  return host;
}

// The host image of J in bits: the planes and the degrees of the whole matrix.
struct HostBits {
  std::int64_t n = 0;
  std::int64_t n_pad = 0;
  std::int64_t words = 0;
  bool two_bit = true;
  std::vector<std::uint32_t> value, mask;
  std::vector<std::int32_t> degree;
};

HostBits host_bits(const Instance& inst, SbBitEncoding encoding) {
  HostBits h;
  h.n = spins(inst);
  h.n_pad = sbmc::gpu::sb_fp32_padded(h.n);
  h.words = h.n_pad / 32;
  h.two_bit = encoding == SbBitEncoding::two_bit;
  h.value.resize(static_cast<std::size_t>(h.n_pad * h.words));
  if (h.two_bit) {
    h.mask.resize(h.value.size());
    h.degree.resize(static_cast<std::size_t>(h.n_pad));
  }
  sbmc::gpu::bits_rows(inst, 0, h.n_pad, h.n_pad, encoding, h.value, h.mask, h.degree);
  return h;
}

// Packed signs R x W with sb_bits_pack_word.
std::vector<std::uint32_t> pack_host(const std::vector<std::int8_t>& s, std::int64_t n_pad,
                                     int replicas) {
  const std::int64_t words = n_pad / 32;
  std::vector<std::uint32_t> packed(static_cast<std::size_t>(words * replicas));
  for (int r = 0; r < replicas; ++r) {
    for (std::int64_t w = 0; w < words; ++w) {
      packed[static_cast<std::size_t>(r * words + w)] =
          sbmc::gpu::detail::sb_bits_pack_word(s.data() + r * n_pad, w);
    }
  }
  return packed;
}

// F (column-major n_pad x R) with term and finish, from the host image of J.
std::vector<std::int32_t> field_host(const HostBits& h, const std::vector<std::uint32_t>& packed,
                                     int replicas) {
  using namespace sbmc::gpu::detail;
  std::vector<std::int32_t> f(static_cast<std::size_t>(h.n_pad * replicas));
  for (int r = 0; r < replicas; ++r) {
    const std::uint32_t* const b = packed.data() + r * h.words;
    for (std::int64_t i = 0; i < h.n_pad; ++i) {
      std::int32_t count = 0;
      for (std::int64_t w = 0; w < h.words; ++w) {
        const std::size_t at = static_cast<std::size_t>(i * h.words + w);
        count += h.two_bit ? sb_bits_term_b2(h.value[at], h.mask[at], b[w])
                           : sb_bits_term_b1(h.value[at], b[w]);
      }
      const std::uint32_t b_i = (b[i / 32] >> (i % 32)) & 1u;
      f[static_cast<std::size_t>(i + r * h.n_pad)] =
          h.two_bit ? sb_bits_finish_b2(h.degree[static_cast<std::size_t>(i)], count)
                    : sb_bits_finish_b1(h.n, i, count, b_i);
    }
  }
  return f;
}

// The naive product in int64 with the INT8 rows of J (n_pad x n_pad).
std::vector<std::int64_t> field_reference(const std::vector<std::int8_t>& rows,
                                          const std::vector<std::int8_t>& s, std::int64_t n_pad,
                                          int replicas) {
  std::vector<std::int64_t> f(static_cast<std::size_t>(n_pad * replicas));
  for (int r = 0; r < replicas; ++r) {
    const std::int8_t* const column = s.data() + r * n_pad;
    for (std::int64_t i = 0; i < n_pad; ++i) {
      const std::int8_t* const row = rows.data() + i * n_pad;
      std::int64_t sum = 0;
      for (std::int64_t c = 0; c < n_pad; ++c) {
        sum += std::int64_t{row[c]} * column[c];
      }
      f[static_cast<std::size_t>(i + r * n_pad)] = sum;
    }
  }
  return f;
}

// "" when f equals the reference on every element and the padding rows are 0.
std::string field_difference(const std::vector<std::int32_t>& f,
                             const std::vector<std::int64_t>& expected, std::int64_t n,
                             std::int64_t n_pad) {
  if (f.size() != expected.size()) {
    return "sizes";
  }
  for (std::size_t k = 0; k < f.size(); ++k) {
    const std::int64_t i = static_cast<std::int64_t>(k) % n_pad;
    if (f[k] != expected[k] || (i >= n && f[k] != 0)) {
      return "F(" + std::to_string(i) + ", " +
             std::to_string(static_cast<std::int64_t>(k) / n_pad) + ") = " + std::to_string(f[k]) +
             " instead of " + std::to_string(expected[k]);
    }
  }
  return {};
}

// --- H -------------------------------------------------------------------------------------------

void part_h_bytes_and_candidates() {
  using sbmc::gpu::sb_bits_device_bytes;
  // 1152^2 / 8 + 15 * 1152 * 33 + 1152 * 33 / 8 + 29 * 33 + 4 * 100 + 64 MiB
  // = 165888 + 570240 + 4752 + 957 + 400 + 67108864 = 67851101; two_bit: 1152^2 / 4 + 4 * 1152
  // = 336384 in place of 165888: 68021597.
  const std::int64_t one = sb_bits_device_bytes(1152, 33, 100, SbBitEncoding::one_bit);
  const std::int64_t two = sb_bits_device_bytes(1152, 33, 100, SbBitEncoding::two_bit);
  const std::int64_t saturated =
      sb_bits_device_bytes(std::int64_t{1} << 40, 1, 1, SbBitEncoding::one_bit);
  report(
      kH, "DEVICE_BYTES",
      one == 67851101 && two == 68021597 && saturated == std::numeric_limits<std::int64_t>::max(),
      std::to_string(one) + ", " + std::to_string(two) + ", saturated " +
          std::to_string(saturated));
  expect_invalid(
      kH, "DEVICE_BYTES_PRE n_pad 0",
      [] { (void)sb_bits_device_bytes(0, 1, 1, SbBitEncoding::two_bit); },
      "sb_bits_device_bytes: n_pad = 0 must be at least 1");
  expect_invalid(
      kH, "DEVICE_BYTES_PRE n_pad 48",
      [] { (void)sb_bits_device_bytes(48, 1, 1, SbBitEncoding::two_bit); },
      "sb_bits_device_bytes: n_pad = 48 must be a multiple of 32");
  expect_invalid(
      kH, "DEVICE_BYTES_PRE replicas",
      [] { (void)sb_bits_device_bytes(32, 0, 1, SbBitEncoding::two_bit); },
      "sb_bits_device_bytes: replicas = 0 must be at least 1");
  expect_invalid(
      kH, "DEVICE_BYTES_PRE steps",
      [] { (void)sb_bits_device_bytes(32, 1, 0, SbBitEncoding::two_bit); },
      "sb_bits_device_bytes: steps = 0 must be at least 1");
  expect_invalid(
      kH, "DEVICE_BYTES_PRE automatic",
      [] { (void)sb_bits_device_bytes(32, 1, 1, SbBitEncoding::automatic); },
      "sb_bits_device_bytes: the encoding must be one_bit or two_bit");

  using sbmc::gpu::sb_bits_candidates;
  report(kH, "CANDIDATES",
         sb_bits_candidates(1) == std::vector<int>{0, 1, 2} &&
             sb_bits_candidates(32) == std::vector<int>{0, 1, 2} &&
             sb_bits_candidates(33) == std::vector<int>{1, 2} &&
             sb_bits_candidates(1 << 30) == std::vector<int>{1, 2},
         "R 1, 32: {0, 1, 2}; R 33, 2^30: {1, 2}");
  expect_invalid(
      kH, "CANDIDATES_PRE", [] { (void)sb_bits_candidates(0); },
      "sb_bits_candidates: replicas = 0 must be at least 1");
  report(kH, "CONFIGS",
         std::string(sbmc::gpu::kSbBitsConfigs[0].name) == "warp_rows" &&
             sbmc::gpu::kSbBitsConfigs[0].max_replicas == 32 &&
             std::string(sbmc::gpu::kSbBitsConfigs[1].name) == "tile_small" &&
             std::string(sbmc::gpu::kSbBitsConfigs[2].name) == "tile_large");
}

// T5 on the host: bits_rows decoded against dense_rows_int8 on partial row ranges.
void check_bits_rows(const std::string& name, const Instance& inst, SbBitEncoding encoding) {
  const std::int64_t n = spins(inst);
  const std::int64_t n_pad = sbmc::gpu::sb_fp32_padded(n);
  const std::int64_t words = n_pad / 32;
  const bool two_bit = encoding == SbBitEncoding::two_bit;
  const std::pair<std::int64_t, std::int64_t> ranges[] = {
      {0, n_pad},
      {0, 1},
      {1, std::min<std::int64_t>(6, n)},
      {n - 1, n_pad},
      {n / 2, n / 2 + 3 <= n_pad ? n / 2 + 3 : n_pad},
      {n_pad, n_pad}};
  constexpr std::size_t kTail = 5;
  constexpr std::uint32_t kSentinel = 0xA5A5A5A5u;
  int ranges_ok = 0;
  std::string first;
  for (const auto& [begin, end] : ranges) {
    const auto rows = static_cast<std::size_t>(end - begin);
    std::vector<std::int8_t> reference(rows * static_cast<std::size_t>(n_pad));
    sbmc::dense_rows_int8(inst, begin, end, n_pad, reference);
    std::vector<std::uint32_t> value(rows * static_cast<std::size_t>(words) + kTail, kSentinel);
    std::vector<std::uint32_t> mask(two_bit ? value.size() : 0, kSentinel);
    std::vector<std::int32_t> degree(two_bit ? rows + kTail : 0, -7);
    sbmc::gpu::bits_rows(inst, begin, end, n_pad, encoding, value, mask, degree);
    bool ok = true;
    for (std::size_t k = 0; k < rows && ok; ++k) {
      const std::int64_t i = begin + static_cast<std::int64_t>(k);
      std::int32_t nonzero = 0;
      for (std::int64_t j = 0; j < n_pad && ok; ++j) {
        const std::int8_t J =
            reference[k * static_cast<std::size_t>(n_pad) + static_cast<std::size_t>(j)];
        const std::size_t at =
            k * static_cast<std::size_t>(words) + static_cast<std::size_t>(j / 32);
        const bool v = ((value[at] >> (j % 32)) & 1u) != 0;
        ok = v == (J == -1);
        if (two_bit) {
          const bool m = ((mask[at] >> (j % 32)) & 1u) != 0;
          ok = ok && m == (J != 0);
        }
        if (i >= n || j >= n || i == j) {
          ok = ok && J == 0 && !v;
        }
        nonzero += J != 0 ? 1 : 0;
      }
      if (two_bit) {
        ok = ok && degree[k] == nonzero;
      }
      if (!ok && first.empty()) {
        first =
            "[" + std::to_string(begin) + ", " + std::to_string(end) + ") row " + std::to_string(i);
      }
    }
    for (std::size_t k = rows * static_cast<std::size_t>(words); k < value.size() && ok; ++k) {
      ok = value[k] == kSentinel && (!two_bit || mask[k] == kSentinel);
    }
    for (std::size_t k = rows; two_bit && k < degree.size() && ok; ++k) {
      ok = degree[k] == -7;
    }
    if (!ok && first.empty()) {
      first = "[" + std::to_string(begin) + ", " + std::to_string(end) + ") tail touched";
    }
    ranges_ok += ok ? 1 : 0;
  }
  const int total = static_cast<int>(std::size(ranges));
  report(kH, std::string("T5 ") + (two_bit ? "two_bit " : "one_bit ") + name, ranges_ok == total,
         "n " + std::to_string(n) + ", n_pad " + std::to_string(n_pad) + ", " +
             std::to_string(ranges_ok) + "/" + std::to_string(total) + " ranges" +
             (first.empty() ? "" : ", first difference " + first));
}

void part_h_rows() {
  struct Case {
    const char* name;
    std::function<Instance()> make;
    bool complete;
  };
  const Case cases[] = {
      {"four_nodes", [] { return Instance{rudy("four_nodes.rudy")}; }, false},
      {"sparse_24_unit", [] { return Instance{rudy("sparse_24_unit.rudy")}; }, false},
      {"torus_4x6_pm1", [] { return Instance{rudy("torus_4x6_pm1.rudy")}; }, false},
      {"G1", [] { return Instance{gset_g1()}; }, false},
      {"random_1031", [] { return Instance{random_graph(1031)}; }, false},
      {"complete_200", [] { return Instance{complete_graph(200)}; }, true},
      {"dense_1031_3", [] { return Instance{DenseSpinGlass{1031, 3}}; }, true},
  };
  for (const Case& c : cases) {
    const Instance inst = c.make();
    guarded(kH, std::string("T5 two_bit ") + c.name,
            [&] { check_bits_rows(c.name, inst, SbBitEncoding::two_bit); });
    if (c.complete) {
      guarded(kH, std::string("T5 one_bit ") + c.name,
              [&] { check_bits_rows(c.name, inst, SbBitEncoding::one_bit); });
    }
  }
}

void part_h_rows_preconditions() {
  using sbmc::gpu::bits_rows;
  const Graph four = rudy("four_nodes.rudy");
  std::vector<std::uint32_t> value(16, 7u), mask(16, 7u);
  std::vector<std::int32_t> degree(16, 7);
  const auto untouched_v = value;
  const auto two = SbBitEncoding::two_bit;
  const auto one = SbBitEncoding::one_bit;
  expect_invalid(
      kH, "ROWS_PRE invalid graph",
      [&] { bits_rows(Graph{3, {Edge{1, 1, 1}}}, 0, 1, 32, two, value, mask, degree); },
      "bits_rows: edge 0 (u = 1, v = 1, w = 1): expected 0 <= u < v < n = 3");
  expect_invalid(
      kH, "ROWS_PRE weight 2", [&] { bits_rows(two_nodes(2), 0, 1, 32, two, value, mask, degree); },
      "bits_rows: edge 0 (u = 0, v = 1, w = 2): weights must be +1 or -1 for the bit product");
  expect_invalid(
      kH, "ROWS_PRE automatic",
      [&] { bits_rows(four, 0, 1, 32, SbBitEncoding::automatic, value, mask, degree); },
      "bits_rows: the encoding must be one_bit or two_bit (automatic is resolved by "
      "run_sb_gpu_bits)");
  expect_invalid(
      kH, "ROWS_PRE one_bit incomplete", [&] { bits_rows(four, 0, 1, 32, one, value, {}, {}); },
      "bits_rows: the 1-bit encoding requires every off-diagonal coupling to be +1 or -1");
  expect_invalid(
      kH, "ROWS_PRE n_pad < n", [&] { bits_rows(four, 0, 1, 0, two, value, mask, degree); },
      "bits_rows: n_pad = 0 is outside [n = 4, 2147483647]");
  expect_invalid(
      kH, "ROWS_PRE n_pad 48", [&] { bits_rows(four, 0, 1, 48, two, value, mask, degree); },
      "bits_rows: n_pad = 48 must be a multiple of 32");
  expect_invalid(
      kH, "ROWS_PRE range", [&] { bits_rows(four, 2, 33, 32, two, value, mask, degree); },
      "bits_rows: the row range [2, 33) does not satisfy 0 <= row_begin <= row_end <= n_pad = 32");
  expect_invalid(
      kH, "ROWS_PRE value", [&] { bits_rows(four, 0, 17, 32, two, value, mask, degree); },
      "bits_rows: value has 16 elements, (row_end - row_begin) * W = 17 are needed");
  expect_invalid(
      kH, "ROWS_PRE mask",
      [&] { bits_rows(four, 0, 3, 64, two, value, std::span(mask).first(5), degree); },
      "bits_rows: mask has 5 elements, 6 are needed with two_bit");
  expect_invalid(
      kH, "ROWS_PRE degree",
      [&] { bits_rows(four, 0, 3, 64, two, value, mask, std::span(degree).first(2)); },
      "bits_rows: degree has 2 elements, row_end - row_begin = 3 are needed with two_bit");
  expect_invalid(
      kH, "ROWS_PRE one_bit with mask",
      [&] { bits_rows(DenseSpinGlass{4, 1}, 0, 1, 32, one, value, mask, {}); },
      "bits_rows: mask and degree must be empty with one_bit");
  report(kH, "ROWS_PRE output untouched", value == untouched_v);
  expect_invalid(
      kH, "UPLOAD_PRE automatic",
      [&] { (void)sbmc::gpu::upload_bits_j(four, 128, SbBitEncoding::automatic); },
      "upload_bits_j: the encoding must be one_bit or two_bit", Match::prefix);
  expect_invalid(
      kH, "UPLOAD_PRE n_pad",
      [&] { (void)sbmc::gpu::upload_bits_j(four, 40, SbBitEncoding::two_bit); },
      "upload_bits_j: n_pad = 40 must be a multiple of 32");
  expect_invalid(
      kH, "UPLOAD_PRE dense_rows",
      [&] {
        const std::vector<std::int8_t> rows(10);
        (void)sbmc::gpu::upload_bits_j(DenseSpinGlass{4, 1}, 128, SbBitEncoding::one_bit, rows);
      },
      "upload_bits_j: dense_rows must contain exactly n * n_pad elements of a DenseSpinGlass");
}

// sb_bits_pack_word there and back: random columns with padding.
void part_h_pack() {
  bool ok = true;
  for (const std::int64_t n : {1, 31, 33, 1000, 1031}) {
    const std::int64_t n_pad = sbmc::gpu::sb_fp32_padded(n);
    const auto s = random_signs(n, n_pad, 3);
    const auto packed = pack_host(s, n_pad, 3);
    for (int r = 0; r < 3; ++r) {
      for (std::int64_t i = 0; i < n_pad; ++i) {
        const std::uint32_t bit =
            (packed[static_cast<std::size_t>(r * (n_pad / 32) + i / 32)] >> (i % 32)) & 1u;
        const std::int8_t back = i < n ? (bit != 0 ? -1 : 1) : 0;
        ok = ok && back == s[static_cast<std::size_t>(i + r * n_pad)] && (i < n || bit == 0);
      }
    }
  }
  report(kH, "PACK there and back", ok, "n 1, 31, 33, 1000, 1031; R 3; padding bits 0");
}

void expect_like_c0(const std::string& key, const Instance& inst, const SbParams& p,
                    int trace_steps) {
  const std::string c0 =
      invalid_message([&] { (void)sbmc::run_sb_sequential(inst, p, trace_steps); });
  const std::string prefix = "run_sb_sequential: ";
  if (c0.rfind(prefix, 0) != 0) {
    report(kH, "PRE " + key, false, "run_sb_sequential did not reject the case: '" + c0 + "'");
    return;
  }
  expect_invalid(
      kH, "PRE " + key, [&] { (void)run_bits(inst, p, {}, trace_steps); },
      std::string(kRun) + ": " + c0.substr(prefix.size()));
}

void part_h_preconditions(bool has_gpu) {
  const Graph four = rudy("four_nodes.rudy");
  const SbParams ok = params(3, 50, 0.5f, 0.3f);
  struct ParamCase {
    const char* name;
    std::function<void(SbParams&)> change;
    int trace_steps;
  };
  const ParamCase cases[] = {
      {"(a) algorithm 7", [](SbParams& p) { p.algorithm = static_cast<SbAlgorithm>(7); }, 0},
      {"(a) replicas 0", [](SbParams& p) { p.replicas = 0; }, 0},
      {"(a) steps 0", [](SbParams& p) { p.steps = 0; }, 0},
      {"(a) dt 0", [](SbParams& p) { p.dt = 0.0f; }, 0},
      {"(a) c0 -1", [](SbParams& p) { p.c0 = -1.0f; }, 0},
      {"(a) first_replica + replicas > 2^32",
       [](SbParams& p) { p.first_replica = (std::int64_t{1} << 32) - 2; }, 0},
      {"(a) trace_steps 51", [](SbParams&) {}, 51},
  };
  for (const ParamCase& c : cases) {
    SbParams p = ok;
    c.change(p);
    expect_like_c0(c.name, four, p, c.trace_steps);
  }
  const auto run = [](const Instance& inst, const SbParams& p, SbGpuOptions options = {}) {
    return [inst, p, options] { (void)sbmc::gpu::run_sb_gpu_bits(inst, p, options); };
  };
  const std::string prefix = std::string(kRun) + ": ";
  SbParams ballistic = ok;
  ballistic.algorithm = SbAlgorithm::ballistic;
  SbParams r33 = ok;
  r33.replicas = 33;
  SbGpuOptions o;
  // (b), (c).
  expect_invalid(kH, "PRE (b) ballistic", run(four, ballistic),
                 prefix + "only dSB (bSB on the GPU: phase 18)");
  o = {};
  o.device = -1;
  expect_invalid(kH, "PRE (c) device -1", run(four, ok, o), prefix + "device = -1 must be >= 0");
  o = {};
  o.check_threads = -2;
  expect_invalid(kH, "PRE (c) check_threads -2", run(four, ok, o),
                 prefix +
                     "check_threads = -2 must be >= 0 (0: the default number of OpenMP "
                     "threads)");
  o = {};
  o.lt_candidates = 9;
  expect_invalid(kH, "PRE (c) lt_candidates 9", run(four, ok, o),
                 prefix + "lt_candidates = 9 is outside [1, 8]");
  o = {};
  o.bit_encoding = static_cast<SbBitEncoding>(7);
  expect_invalid(kH, "PRE (c) bit_encoding 7", run(four, ok, o),
                 prefix + "bit_encoding = 7 is not automatic (0), one_bit (1) or two_bit (2)");
  o = bit_options(SbBitEncoding::automatic, 3);
  expect_invalid(kH, "PRE (c) bit_config 3", run(four, ok, o),
                 prefix + "bit_config = 3 is outside [-1, 2]");
  o = bit_options(SbBitEncoding::automatic, -2);
  expect_invalid(kH, "PRE (c) bit_config -2", run(four, ok, o),
                 prefix + "bit_config = -2 is outside [-1, 2]");
  o = bit_options(SbBitEncoding::automatic, 0);
  expect_invalid(kH, "PRE (c) bit_config 0 with R 33", run(four, r33, o),
                 prefix + "bit_config 0 (warp_rows) requires replicas <= 32");
  o = bit_options(SbBitEncoding::automatic, 3);
  o.lt_candidates = 9;
  expect_invalid(kH, "PRE order lt_candidates before bit_config", run(four, ok, o),
                 prefix + "lt_candidates = 9 is outside [1, 8]");
  o = bit_options(static_cast<SbBitEncoding>(5), 3);
  expect_invalid(kH, "PRE order bit_encoding before bit_config", run(four, ok, o),
                 prefix + "bit_encoding = 5", Match::prefix);
  o = bit_options(SbBitEncoding::automatic, 0);
  expect_invalid(kH, "PRE order (b) before (c)", run(four, ballistic, o),
                 prefix + "only dSB (bSB on the GPU: phase 18)");
  // (d), (e).
  if (!has_gpu) {
    expect_invalid(kH, "PRE (h) dense 32769", run(DenseSpinGlass{32769, 1}, ok),
                   prefix + "no CUDA device (or no usable driver)");
  }
  o = bit_options(SbBitEncoding::automatic, 3);
  expect_invalid(kH, "PRE (c) large dense", run(DenseSpinGlass{32769, 1}, ok, o),
                 prefix + "bit_config = 3 is outside [-1, 2]");
  expect_invalid(
      kH, "PRE (e) invalid edge", run(Graph{3, {Edge{1, 1, 1}}}, ok),
      prefix + "total_weight: edge 0 (u = 1, v = 1, w = 1): expected 0 <= u < v < n = 3");
  // (f).
  const Graph weighted = rudy("weighted_isolated_13.rudy");
  expect_invalid(kH, "PRE (f) weighted_isolated_13", run(weighted, ok),
                 prefix + "edge 0 (u = " + std::to_string(weighted.edges[0].u) +
                     ", v = " + std::to_string(weighted.edges[0].v) +
                     ", w = " + std::to_string(weighted.edges[0].w) +
                     "): weights must be +1 or -1 for the bit product");
  expect_invalid(kH, "PRE (f) one_bit on G1",
                 run(gset_g1(), ok, bit_options(SbBitEncoding::one_bit)),
                 prefix + "the 1-bit encoding requires every off-diagonal coupling to be +1 or -1");
  expect_invalid(kH, "PRE (f) one_bit on four_nodes",
                 run(four, ok, bit_options(SbBitEncoding::one_bit)),
                 prefix + "the 1-bit encoding requires every off-diagonal coupling to be +1 or -1");
  expect_invalid(kH, "PRE order (e) before (f)", run(Graph{3, {Edge{0, 1, 5}, Edge{0, 0, 1}}}, ok),
                 prefix + "total_weight: edge 1", Match::prefix);
  expect_invalid(kH, "PRE order weights before one_bit",
                 run(Graph{3, {Edge{0, 1, 2}}}, ok, bit_options(SbBitEncoding::one_bit)),
                 prefix + "edge 0 (u = 0, v = 1, w = 2): weights must be +1 or -1", Match::prefix);
  // (g).
  const SbParams automatic = params(3, 50, 0.5f);
  expect_invalid(kH, "PRE (g) auto_c0 n 1", run(Graph{1, {}}, automatic),
                 prefix + "auto_c0: n = 1: at least 2 spins are needed");
  expect_invalid(kH, "PRE order (f) before (g)", run(two_nodes(2), automatic),
                 prefix + "edge 0 (u = 0, v = 1, w = 2): weights", Match::prefix);
  // (h).
  if (!has_gpu) {
    expect_invalid(kH, "PRE (h) no CUDA device", run(four, ok), "no CUDA device", Match::contains);
    expect_invalid(kH, "PRE (h) complete Graph with one_bit",
                   run(complete_graph(5), ok, bit_options(SbBitEncoding::one_bit)),
                   prefix + "no CUDA device", Match::prefix);
  }
  // G1 and G2 ignore the bit options.
  guarded(kH, "G1_G2 ignore bit options", [&] {
    SbGpuOptions bad = bit_options(static_cast<SbBitEncoding>(9), 7);
    bool ok_all = true;
    std::string detail;
    for (const auto solver : {sbmc::gpu::run_sb_gpu_fp32, sbmc::gpu::run_sb_gpu_int8}) {
      const std::string message = invalid_message([&] { (void)solver(four, ok, bad, 0); });
      const bool passed = message.empty() || message.find("no CUDA device") != std::string::npos;
      ok_all = ok_all && passed;
      detail += (detail.empty() ? "" : "; ") + (message.empty() ? std::string("ran") : message);
    }
    report(kH, "G1_G2 ignore bit options", ok_all, detail.substr(0, 150));
  });
}

// --- T4 ------------------------------------------------------------------------------------------

struct FieldCase {
  std::string name;
  Instance inst;
  SbBitEncoding encoding;
};

std::vector<FieldCase> field_cases() {
  std::vector<FieldCase> cases;
  for (const std::int64_t n : {1000, 1031}) {
    const std::string suffix = "_" + std::to_string(n);
    cases.push_back({"two_bit random" + suffix, random_graph(n), SbBitEncoding::two_bit});
    const Graph complete = complete_graph(n);
    cases.push_back({"two_bit complete" + suffix, complete, SbBitEncoding::two_bit});
    cases.push_back({"one_bit complete" + suffix, complete, SbBitEncoding::one_bit});
  }
  cases.push_back({"one_bit dense_1031_3", DenseSpinGlass{1031, 3}, SbBitEncoding::one_bit});
  return cases;
}

void t4_host(const FieldCase& c) {
  const HostBits h = host_bits(c.inst, c.encoding);
  std::vector<std::int8_t> rows(static_cast<std::size_t>(h.n_pad * h.n_pad));
  sbmc::dense_rows_int8(c.inst, 0, h.n_pad, h.n_pad, rows);
  for (const int r : kReplicas) {
    const std::string key = "host " + c.name + " R=" + std::to_string(r);
    guarded(kT4, key, [&] {
      const auto s = random_signs(h.n, h.n_pad, r);
      const auto f = field_host(h, pack_host(s, h.n_pad, r), r);
      const std::string d = field_difference(f, field_reference(rows, s, h.n_pad, r), h.n, h.n_pad);
      report(kT4, key, d.empty(),
             d.empty() ? std::to_string(h.n_pad * r) + " elements exact, padding 0" : d);
    });
  }
}

// The GPU: J uploaded equal to the host image, the packed signs equal to the emulation, the
// field of every configuration of candidates (or of `configs`) equal to the reference.
void t4_gpu(const FieldCase& c, const std::vector<int>& replica_counts,
            const std::vector<int>& configs = {}) {
  const HostBits h = host_bits(c.inst, c.encoding);
  std::vector<std::int8_t> rows(static_cast<std::size_t>(h.n_pad * h.n_pad));
  sbmc::dense_rows_int8(c.inst, 0, h.n_pad, h.n_pad, rows);
  const bool dense = std::holds_alternative<DenseSpinGlass>(c.inst);
  const BitsMatrix j = sbmc::gpu::upload_bits_j(c.inst, h.n_pad, c.encoding);
  bool upload_ok = to_host(j.value) == h.value && to_host(j.mask) == h.mask &&
                   to_host(j.degree) == h.degree && j.words == h.words && j.n == h.n;
  if (dense) {
    const std::span<const std::int8_t> first_rows(rows.data(),
                                                  static_cast<std::size_t>(h.n * h.n_pad));
    const BitsMatrix from_rows = sbmc::gpu::upload_bits_j(c.inst, h.n_pad, c.encoding, first_rows);
    upload_ok = upload_ok && to_host(from_rows.value) == h.value;
  }
  report(kT4, "gpu " + c.name + " upload", upload_ok,
         dense ? "panels and INT8 rows equal to bits_rows" : "equal to bits_rows");
  const sbmc::gpu::Stream stream;
  for (const int r : replica_counts) {
    const std::string key = "gpu " + c.name + " R=" + std::to_string(r);
    guarded(kT4, key, [&] {
      const auto s = random_signs(h.n, h.n_pad, r);
      const auto packed = pack_host(s, h.n_pad, r);
      const auto expected = field_reference(rows, s, h.n_pad, r);
      DeviceBuffer<std::int8_t> s_device(s.size());
      DeviceBuffer<std::uint32_t> bits_device(packed.size());
      DeviceBuffer<std::int32_t> f_device(expected.size());
      sbmc::gpu::copy_to_device(s_device, std::span<const std::int8_t>(s));
      SBMC_CUDA_CHECK(cudaMemset(bits_device.data(), 0x7f, bits_device.bytes()));
      SBMC_CUDA_CHECK(cudaDeviceSynchronize());
      sbmc::gpu::detail::launch_sb_bits_pack(s_device.data(), bits_device.data(), h.n_pad, r,
                                             stream.get());
      SBMC_CUDA_CHECK(cudaStreamSynchronize(stream.get()));
      report(kT4, key + " pack", to_host(bits_device) == packed, "T5 on the GPU");
      const auto list = configs.empty() ? sbmc::gpu::sb_bits_candidates(r) : configs;
      for (const int config : list) {
        SBMC_CUDA_CHECK(cudaMemset(f_device.data(), 0x7f, f_device.bytes()));
        SBMC_CUDA_CHECK(cudaDeviceSynchronize());
        sbmc::gpu::detail::launch_sb_bits_field(config, j, bits_device.data(), f_device.data(), r,
                                                stream.get());
        SBMC_CUDA_CHECK(cudaStreamSynchronize(stream.get()));
        const std::string d = field_difference(to_host(f_device), expected, h.n, h.n_pad);
        report(kT4, key + " " + sbmc::gpu::kSbBitsConfigs[config].name, d.empty(),
               d.empty() ? std::to_string(h.n_pad * r) + " elements exact, padding 0" : d);
      }
    });
  }
  expect_invalid(
      kT4, "gpu " + c.name + " config 0 with R 33",
      [&] { sbmc::gpu::detail::launch_sb_bits_field(0, j, nullptr, nullptr, 33, stream.get()); },
      "launch_sb_bits_field: configuration 0 is not available with replicas = 33");
}

// --- T7, EQ, INV
// -----------------------------------------------------------------------------------

template <class T>
std::string vector_difference(const char* what, const std::vector<T>& a, const std::vector<T>& b) {
  if (a.size() != b.size()) {
    return std::string(what) + " sizes " + std::to_string(a.size()) + " and " +
           std::to_string(b.size());
  }
  for (std::size_t k = 0; k < a.size(); ++k) {
    bool equal = false;
    if constexpr (std::is_same_v<T, float>) {
      equal = bits(a[k]) == bits(b[k]);
    } else {
      equal = a[k] == b[k];
    }
    if (!equal) {
      return std::string(what) + "[" + std::to_string(k) + "]";
    }
  }
  return {};
}

// The first field where b differs from a, threads and times excluded; "" when none. With
// final_state = false, b must have empty final_x and final_y.
std::string first_difference(const SbResult& a, const SbResult& b, bool final_state = true) {
  if (a.n != b.n || a.replicas != b.replicas || a.steps != b.steps ||
      a.first_replica != b.first_replica || a.trace_steps != b.trace_steps) {
    return "n, replicas, steps, first_replica or trace_steps";
  }
  if (bits(a.c0) != bits(b.c0)) {
    return "c0 " + std::to_string(a.c0) + " and " + std::to_string(b.c0);
  }
  if (a.total_weight != b.total_weight) {
    return "total_weight";
  }
  if (a.per_replica.size() != b.per_replica.size()) {
    return "per_replica size";
  }
  for (std::size_t r = 0; r < a.per_replica.size(); ++r) {
    const sbmc::SbReplicaResult& x = a.per_replica[r];
    const sbmc::SbReplicaResult& y = b.per_replica[r];
    if (x.best_energy != y.best_energy || x.best_cut != y.best_cut || x.best_step != y.best_step ||
        x.final_cut != y.final_cut) {
      return "replica " + std::to_string(r) + ": best_energy " + std::to_string(x.best_energy) +
             "/" + std::to_string(y.best_energy) + ", best_step " + std::to_string(x.best_step) +
             "/" + std::to_string(y.best_step) + ", final_cut " + std::to_string(x.final_cut) +
             "/" + std::to_string(y.final_cut);
    }
  }
  std::string d = vector_difference("best_spins", a.best_spins, b.best_spins);
  if (d.empty() && final_state) {
    d = vector_difference("final_x", a.final_x, b.final_x);
  }
  if (d.empty() && final_state) {
    d = vector_difference("final_y", a.final_y, b.final_y);
  }
  if (d.empty() && !final_state && !(b.final_x.empty() && b.final_y.empty())) {
    d = "final_x or final_y not empty with keep_final_state = false";
  }
  if (d.empty()) {
    d = vector_difference("trace_x", a.trace_x, b.trace_x);
  }
  if (d.empty()) {
    d = vector_difference("trace_y", a.trace_y, b.trace_y);
  }
  return d;
}

struct RunCase {
  std::string name;
  Instance inst;
  SbParams p;
  int trace_steps = 0;
  bool keep_final_state = true;
};

// T7 (strict) and EQ on the cases of T7 of G2, with random 300 in place of the weighted graph,
// plus complete 200 (one_bit from the Graph path).
void part_t7_eq() {
  const Graph four = rudy("four_nodes.rudy");
  const Graph g1 = gset_g1();
  const RunCase cases[] = {
      {"four_nodes_R3", four, params(3, 50, 0.5f, 0.3f), 50},
      {"four_nodes_R1", four, params(1, 1, 0.5f, 0.3f)},
      {"torus_4x6_pm1", rudy("torus_4x6_pm1.rudy"), params(33, 200, 0.5f), 20},
      {"sparse_24_unit", rudy("sparse_24_unit.rudy"), params(32, 300, 0.5f)},
      {"G1_R33", g1, params(33, 300, 0.5f, 0.0f, 7), 5},
      {"G1_no_final", g1, params(33, 300, 0.5f, 0.0f, 7), 5, false},
      {"dense_1031_R1", DenseSpinGlass{1031, 3}, params(1, 100, 1.25f), 10},
      {"dense_1031_R16", DenseSpinGlass{1031, 3}, params(16, 100, 1.25f), 10},
      {"dense_1031_R32", DenseSpinGlass{1031, 3}, params(32, 100, 1.25f), 10},
      {"dense_1031_R33", DenseSpinGlass{1031, 3}, params(33, 100, 1.25f), 10},
      {"dense_2000_R3", DenseSpinGlass{2000, 1}, params(3, 50, 1.25f)},
      {"random_300_R33", random_graph(300), params(33, 200, 0.5f)},
      {"complete_200_R33", complete_graph(200), params(33, 200, 0.5f)},
  };
  for (const RunCase& c : cases) {
    guarded(kEq, c.name, [&] {
      SbGpuOptions options;
      options.keep_final_state = c.keep_final_state;
      SbGpuReport r;
      options.report = &r;
      const SbResult g4 = run_bits(c.inst, c.p, options, c.trace_steps);
      options.report = nullptr;
      const SbResult g2 = sbmc::gpu::run_sb_gpu_int8(c.inst, c.p, options, c.trace_steps);
      const std::string eq = first_difference(g2, g4, c.keep_final_state);
      report(kEq, c.name, eq.empty(),
             eq.empty() ? r.product + " " + r.algorithm + ", bit for bit with G2"
                        : "first difference: " + eq);
      if (kStrict) {
        const SbResult reference = sbmc::run_sb_sequential(c.inst, c.p, c.trace_steps);
        const std::string d = first_difference(reference, g4, c.keep_final_state);
        report(kT7, c.name, d.empty(),
               d.empty() ? "bit for bit with C0" : "first difference: " + d);
      }
    });
  }
}

// The run with all the replicas against the runs of the parts (first_replica, replicas): every
// field per replica, the best signs, the final state and the trace, bit for bit.
void split_case(const std::string& name, const Instance& inst, const SbParams& base,
                int trace_steps, const std::vector<std::pair<std::int64_t, int>>& parts) {
  guarded(kInv, "SPLIT " + name, [&] {
    SbParams all = base;
    all.first_replica = parts.front().first;
    all.replicas = 0;
    for (const auto& part : parts) {
      all.replicas += part.second;
    }
    const SbResult whole = run_bits(inst, all, {}, trace_steps);
    const auto n = static_cast<std::size_t>(whole.n);
    const auto ur = static_cast<std::size_t>(whole.replicas);
    std::string d;
    std::size_t offset = 0;
    for (const auto& [first, count] : parts) {
      SbParams p = base;
      p.first_replica = first;
      p.replicas = count;
      const SbResult piece = run_bits(inst, p, {}, trace_steps);
      if (bits(piece.c0) != bits(whole.c0) || piece.total_weight != whole.total_weight ||
          piece.first_replica != first) {
        d = "c0, total_weight or first_replica of the part at " + std::to_string(first);
        break;
      }
      for (std::size_t r = 0; r < static_cast<std::size_t>(count) && d.empty(); ++r) {
        const sbmc::SbReplicaResult& x = whole.per_replica[offset + r];
        const sbmc::SbReplicaResult& y = piece.per_replica[r];
        if (x.best_energy != y.best_energy || x.best_cut != y.best_cut ||
            x.best_step != y.best_step || x.final_cut != y.final_cut) {
          d = "replica " + std::to_string(offset + r) + ": per-replica fields";
        }
        const auto row = [&](const auto& a, const auto& b, std::size_t at_a, std::size_t at_b) {
          return std::memcmp(a.data() + at_a, b.data() + at_b, n * sizeof(a[0])) == 0;
        };
        if (d.empty() && !row(whole.best_spins, piece.best_spins, (offset + r) * n, r * n)) {
          d = "replica " + std::to_string(offset + r) + ": best_spins";
        }
        if (d.empty() && (!row(whole.final_x, piece.final_x, (offset + r) * n, r * n) ||
                          !row(whole.final_y, piece.final_y, (offset + r) * n, r * n))) {
          d = "replica " + std::to_string(offset + r) + ": final state";
        }
        for (int k = 0; k < trace_steps && d.empty(); ++k) {
          const std::size_t at_whole = (static_cast<std::size_t>(k) * ur + offset + r) * n;
          const std::size_t at_piece =
              (static_cast<std::size_t>(k) * static_cast<std::size_t>(count) + r) * n;
          if (!row(whole.trace_x, piece.trace_x, at_whole, at_piece) ||
              !row(whole.trace_y, piece.trace_y, at_whole, at_piece)) {
            d = "replica " + std::to_string(offset + r) + ": trace step " + std::to_string(k);
          }
        }
      }
      if (!d.empty()) {
        break;
      }
      offset += static_cast<std::size_t>(count);
    }
    report(kInv, "SPLIT " + name, d.empty(),
           d.empty() ? "R " + std::to_string(all.replicas) : "first difference: " + d);
  });
}

void part_inv() {
  const Graph g1 = gset_g1();
  const Graph complete = complete_graph(200);
  split_case("G1 R=33", g1, params(33, 100, 0.5f), 5, {{7, 16}, {23, 17}});
  split_case("dense_1031 R=33", DenseSpinGlass{1031, 3}, params(33, 100, 1.25f), 10,
             {{0, 1}, {1, 32}});

  // Forced configurations: the same results; the report names the forced one.
  const std::pair<std::string, Instance> forced_cases[] = {
      {"G1 R=32", Instance{g1}}, {"dense_1031 R=32", Instance{DenseSpinGlass{1031, 3}}}};
  for (const auto& [name, inst] : forced_cases) {
    guarded(kInv, "FORCED " + name, [&] {
      const SbParams p =
          std::holds_alternative<Graph>(inst) ? params(32, 100, 0.5f) : params(32, 100, 1.25f);
      std::vector<SbResult> results;
      bool reports_ok = true;
      for (int config = 0; config < 3; ++config) {
        SbGpuReport r;
        SbGpuOptions o = bit_options(SbBitEncoding::automatic, config);
        o.report = &r;
        results.push_back(run_bits(inst, p, o, 3));
        reports_ok = reports_ok && r.chosen == config && r.candidates == 1 &&
                     r.algorithm == sbmc::gpu::kSbBitsConfigs[config].name;
      }
      const std::string d01 = first_difference(results[0], results[1]);
      const std::string d02 = first_difference(results[0], results[2]);
      report(kInv, "FORCED " + name, d01.empty() && d02.empty() && reports_ok,
             d01.empty() && d02.empty() ? "configurations 0, 1, 2 equal" : d01 + " " + d02);
    });
  }

  // one_bit against two_bit.
  const std::pair<std::string, Instance> encoding_cases[] = {
      {"dense_1031 R=33", Instance{DenseSpinGlass{1031, 3}}},
      {"complete_200 R=33", Instance{complete}}};
  for (const auto& [name, inst] : encoding_cases) {
    guarded(kInv, "ENCODINGS " + name, [&] {
      const SbParams p =
          std::holds_alternative<Graph>(inst) ? params(33, 100, 0.5f) : params(33, 100, 1.25f);
      SbGpuReport r1, r2;
      SbGpuOptions o1 = bit_options(SbBitEncoding::one_bit);
      o1.report = &r1;
      SbGpuOptions o2 = bit_options(SbBitEncoding::two_bit);
      o2.report = &r2;
      const SbResult a = run_bits(inst, p, o1, 3);
      const SbResult b = run_bits(inst, p, o2, 3);
      const std::string d = first_difference(a, b);
      report(kInv, "ENCODINGS " + name,
             d.empty() && r1.product == "popc_b1" && r2.product == "popc_b2",
             d.empty() ? "one_bit = two_bit" : "first difference: " + d);
    });
  }

  // Reports with the automatic choice; one INFO line per case.
  struct ReportCase {
    std::string name;
    Instance inst;
    int replicas;
    const char* product;
  };
  const ReportCase report_cases[] = {
      {"G1", Instance{g1}, 1, "popc_b2"},
      {"G1", Instance{g1}, 32, "popc_b2"},
      {"G1", Instance{g1}, 33, "popc_b2"},
      {"G1", Instance{g1}, 1024, "popc_b2"},
      {"dense_1031", Instance{DenseSpinGlass{1031, 3}}, 1, "popc_b1"},
      {"dense_1031", Instance{DenseSpinGlass{1031, 3}}, 32, "popc_b1"},
      {"dense_1031", Instance{DenseSpinGlass{1031, 3}}, 33, "popc_b1"},
      {"dense_1031", Instance{DenseSpinGlass{1031, 3}}, 1024, "popc_b1"},
      {"complete_200", Instance{complete}, 33, "popc_b1"},
  };
  for (const ReportCase& c : report_cases) {
    const std::string key = "REPORT " + c.name + " R=" + std::to_string(c.replicas);
    guarded(kInv, key, [&] {
      SbGpuReport r;
      SbGpuOptions o;
      o.report = &r;
      (void)run_bits(c.inst, params(c.replicas, 20, 0.5f), o);
      const auto candidates = sbmc::gpu::sb_bits_candidates(c.replicas);
      const bool chosen_ok =
          std::find(candidates.begin(), candidates.end(), r.chosen) != candidates.end();
      std::printf("INFO G4 CHOSEN %s R=%d product=%s config=%s candidates=%d tuning_ms=%.3f\n",
                  c.name.c_str(), c.replicas, r.product.c_str(), r.algorithm.c_str(), r.candidates,
                  r.tuning_ms);
      report(kInv, key,
             r.product == c.product && chosen_ok &&
                 r.candidates == static_cast<int>(candidates.size()) &&
                 r.algorithm == sbmc::gpu::kSbBitsConfigs[r.chosen].name &&
                 std::isfinite(r.tuning_ms) && r.tuning_ms >= 0.0,
             r.product + " " + r.algorithm);
    });
  }

  guarded(kInv, "MEMORY", [] {
    int before = -1, after = -1;
    SBMC_CUDA_CHECK(cudaGetDevice(&before));
    std::size_t free_before = 0, free_after = 0, total = 0;
    SBMC_CUDA_CHECK(cudaMemGetInfo(&free_before, &total));
    const auto message = invalid_message(
        [] { (void)run_bits(DenseSpinGlass{1024, 1}, params(1 << 30, 10, 1.25f)); });
    SBMC_CUDA_CHECK(cudaMemGetInfo(&free_after, &total));
    SBMC_CUDA_CHECK(cudaGetDevice(&after));
    report(kInv, "MEMORY",
           message.rfind("run_sb_gpu_bits: the run needs ", 0) == 0 &&
               message.find(" MiB are free") != std::string::npos && before == after &&
               free_after + (std::size_t{64} << 20) >= free_before,
           message.substr(0, 150));
  });
  const int count = sbmc::gpu_device_count();
  expect_invalid(
      kInv, "DEVICE",
      [count] {
        SbGpuOptions o;
        o.device = count;
        (void)run_bits(rudy("four_nodes.rudy"), params(1, 10, 0.5f, 0.3f), o);
      },
      "run_sb_gpu_bits: device = " + std::to_string(count) + " is outside [0, " +
          std::to_string(count) + "), the CUDA devices of the machine");

  guarded(kInv, "CHECK_THREADS", [&] {
    const SbParams p = params(33, 100, 0.5f);
    SbGpuOptions one, three;
    one.check_threads = 1;
    one.check = SbGpuCheck::host;
    three.check_threads = 3;
    three.check = SbGpuCheck::host;
    const SbResult a = run_bits(g1, p, one, 3);
    const SbResult b = run_bits(g1, p, three, 3);
    const std::string d = first_difference(a, b);
    report(kInv, "CHECK_THREADS", d.empty() && a.threads == 1 && b.threads == 3,
           "threads " + std::to_string(a.threads) + " and " + std::to_string(b.threads) +
               (d.empty() ? ", same results" : ", first difference: " + d));
  });

  const Instance mode_instances[] = {rudy("four_nodes.rudy"), g1, DenseSpinGlass{1031, 3}};
  for (const auto& inst : mode_instances) {
    for (const int r : {1, 33, 1024}) {
      const auto key = "CHECK_MODES n=" + std::to_string(spins(inst)) + " R=" + std::to_string(r);
      guarded(kInv, key, [&] {
        const auto p = params(r, 10, 0.5f);
        SbGpuOptions host, device;
        host.check_threads = 4;
        host.check = SbGpuCheck::host;
        device.check_threads = 4;
        const SbResult a = run_bits(inst, p, host, 3);
        const SbResult b = run_bits(inst, p, device, 3);
        std::vector<std::int64_t> cuts;
        for (const auto& rep : a.per_replica) {
          cuts.push_back(rep.best_cut);
        }
        const auto selected = sbmc::gpu::detail::host_check_replicas(cuts);
        const std::string d = first_difference(a, b);
        report(kInv, key,
               d.empty() && a.threads == std::min(4, r) &&
                   b.threads == std::min(4, static_cast<int>(selected.size())),
               d);
      });
    }
  }

  guarded(kInv, "DEVICE_RESTORE", [count] {
    int before = -1, after = -1;
    SBMC_CUDA_CHECK(cudaGetDevice(&before));
    SbGpuOptions o;
    o.device = count > 1 ? (before + 1) % count : before;
    const SbResult r = run_bits(rudy("four_nodes.rudy"), params(3, 10, 0.5f, 0.3f), o);
    SBMC_CUDA_CHECK(cudaGetDevice(&after));
    report(kInv, "DEVICE_RESTORE",
           before == after && r.times.prep_ms >= 0 && r.times.run_ms >= 0 && r.times.check_ms >= 0,
           "device " + std::to_string(before) + ", run on " + std::to_string(o.device));
  });
}

void print_summary(const char* verdict) {
  std::printf("SB_BITS_SUMMARY:");
  for (int part = 0; part < 5; ++part) {
    std::printf(" %s=%d/%d", kPartNames[part], g_tally[part].passed, g_tally[part].total);
  }
  std::printf("%s\n", kStrict ? "" : " (T7 only in the strict presets)");
  std::printf("SB_BITS_VERDICT: %s\n", verdict);
}

}  // namespace

int main() {
  // Flush each test line when the laptop script pipes output to tee.
  std::setvbuf(stdout, nullptr, _IOLBF, 0);
  const int devices = sbmc::gpu_device_count();
  std::printf("test_sb_bits: %s build, %d CUDA device(s)\n", kStrict ? "strict" : "production",
              devices);
  guarded(kH, "PART_H", [devices] {
    part_h_bytes_and_candidates();
    part_h_rows();
    part_h_rows_preconditions();
    part_h_pack();
    part_h_preconditions(devices > 0);
  });
  const std::vector<FieldCase> cases = field_cases();
  guarded(kT4, "T4_HOST", [&cases] {
    for (const FieldCase& c : cases) {
      t4_host(c);
    }
  });
  if (devices == 0) {
    std::printf("skip_reason: no CUDA device (or no usable driver): only H and the host T4 ran\n");
    print_summary(failures() == 0 ? "SKIP" : "FAIL");
    return failures() == 0 ? 77 : 1;
  }
  guarded(kInv, "GPU_PARTS", [&cases] {
    SBMC_CUDA_CHECK(cudaSetDevice(0));
    SBMC_CUDA_CHECK(cudaFree(nullptr));  // the context, before the measures of free memory
    for (const FieldCase& c : cases) {
      t4_gpu(c, {1, 3, 32, 33});
    }
    t4_gpu({"two_bit random_1031 large R", random_graph(1031), SbBitEncoding::two_bit}, {1031},
           {1, 2});
    t4_gpu({"one_bit complete_1031 large R", complete_graph(1031), SbBitEncoding::one_bit}, {1031},
           {1, 2});
    part_t7_eq();
    if (!kStrict) {
      std::printf("T7: SKIP (production build: T7 runs in the strict presets)\n");
    }
    part_inv();
  });
  const bool ok = failures() == 0;
  print_summary(ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
