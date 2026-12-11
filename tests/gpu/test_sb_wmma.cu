// G3b/G3bc validation. The normal entry runs H before checking device availability.
// --race-config K runs one field and one fused step, in that order, for filtered racecheck.
#include <cuda_runtime.h>

#include <algorithm>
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
#include "gpu/sb_fp32.hpp"
#include "gpu/sb_int8.hpp"
#include "gpu/sb_wmma.hpp"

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
using sbmc::gpu::DeviceBuffer;
using sbmc::gpu::kSbWmmaConfigCount;
using sbmc::gpu::kSbWmmaConfigs;
using sbmc::gpu::SbGpuCheck;
using sbmc::gpu::SbGpuOptions;
using sbmc::gpu::SbGpuReport;

constexpr bool kStrict = SBMC_STRICT_FP_BUILD != 0;
constexpr const char* kRun = "run_sb_gpu_wmma";

enum Part { kH = 0, kT3 = 1, kT7 = 2, kEq = 3, kInv = 4 };
const char* const kPartNames[] = {"H", "T3", "T7", "EQ", "INV"};

struct Tally {
  int passed = 0;
  int total = 0;
};
Tally g_tally[5];

void report(Part part, const std::string& key, bool ok, const std::string& detail = {}) {
  std::printf("%s G3B %s: %s%s%s\n", kPartNames[part], key.c_str(), ok ? "PASS" : "FAIL",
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

Graph rudy(const char* name) {
  return sbmc::read_rudy(std::string(SBMC_TEST_DATA_DIR) + "/" + name);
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

constexpr std::uint64_t kGraphSeed = 9001;  // random graphs (couplings stream), as test_sb_gpu
constexpr std::uint64_t kSignSeed = 9002;   // random signs, as test_sb_gpu

std::uint32_t bits(float value) {
  std::uint32_t word = 0;
  std::memcpy(&word, &value, sizeof(word));
  return word;
}

Graph gset_g1() {
  return sbmc::read_rudy(std::string(SBMC_DATA_DIR) + "/gset/G1");
}

// random_pm1_graph of test_sb_gpu: edge (i, j) when bit 30 of a word of the couplings stream of
// kGraphSeed is 1, weight from its top bit.
Graph random_pm1_graph(std::int64_t n) {
  Graph g;
  g.n = n;
  for (std::int64_t i = 0; i < n; ++i) {
    for (std::int64_t j = i + 1; j < n; ++j) {
      const std::uint32_t word =
          sbmc::stream_word(kGraphSeed, sbmc::RngDomain::couplings, static_cast<std::uint32_t>(i),
                            static_cast<std::uint64_t>(j));
      if (((word >> 30) & 1u) != 0) {
        g.edges.push_back({static_cast<std::int32_t>(i), static_cast<std::int32_t>(j),
                           (word >> 31) != 0 ? -1 : 1});
      }
    }
  }
  return g;
}

// weighted_graph of test_sb_gpu (complete = false): |w| in [1, 127].
Graph weighted_graph(std::int64_t n) {
  Graph g;
  g.n = n;
  for (std::int64_t i = 0; i < n; ++i) {
    for (std::int64_t j = i + 1; j < n; ++j) {
      const auto word =
          sbmc::stream_word(kGraphSeed, sbmc::RngDomain::couplings, static_cast<std::uint32_t>(i),
                            static_cast<std::uint64_t>(j));
      if (((word >> 30) & 1u) != 0) {
        const int magnitude = 1 + static_cast<int>(word % 127);
        g.edges.push_back({static_cast<std::int32_t>(i), static_cast<std::int32_t>(j),
                           (word >> 31) != 0 ? -magnitude : magnitude});
      }
    }
  }
  return g;
}

std::int64_t spins(const Instance& inst) {
  return std::visit([](const auto& g) { return g.n; }, inst);
}

SbGpuOptions wmma_options(bool fused, int config = -1) {
  SbGpuOptions options;
  options.wmma_fused = fused;
  options.wmma_config = config;
  return options;
}

SbResult run_wmma(const Instance& inst, const SbParams& p, const SbGpuOptions& options = {},
                  int trace_steps = 0) {
  return sbmc::gpu::run_sb_gpu_wmma(inst, p, options, trace_steps);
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

// --- H -------------------------------------------------------------------------------------------

void part_h_table() {
  constexpr int expected_bytes[] = {30720, 36864, 46080, 46080, 62208,
                                    24576, 32768, 36864, 36864, 55296};
  constexpr const char* names[] = {"64x64x64s3",   "64x64x128s2",  "128x64x64s3",  "64x128x64s3",
                                   "128x16x128s3", "64x64x64s3p",  "64x64x128s2p", "128x64x64s3p",
                                   "64x128x64s3p", "128x16x128s3p"};
  static_assert(std::size(expected_bytes) == kSbWmmaConfigCount);
  static_assert(std::size(names) == kSbWmmaConfigCount);
  for (int k = 0; k < kSbWmmaConfigCount; ++k) {
    const auto& c = kSbWmmaConfigs[k];
    const std::string name = std::to_string(c.rows) + "x" + std::to_string(c.replicas) + "x" +
                             std::to_string(c.depth) + "s" + std::to_string(c.stages) +
                             (k >= 5 ? "p" : "");
    report(kH, name,
           sbmc::gpu::detail::sb_wmma_configs_valid() && name == names[k] && name == c.name &&
               c.panels == (k >= 5) && c.shared_bytes() == expected_bytes[k] &&
               c.shared_bytes() <= 65536,
           std::to_string(c.shared_bytes()) + " bytes of shared memory");
  }
}

void part_h_launch_checks() {
  using sbmc::gpu::detail::sb_wmma_check_launch;
  using sbmc::gpu::detail::sb_wmma_check_step;
  const std::string field = "launch_sb_wmma_field: ";
  expect_invalid(
      kH, "LAUNCH_PRE config -1", [] { sb_wmma_check_launch("launch_sb_wmma_field", -1, 128, 1); },
      field + "config = -1 is outside [0, " + std::to_string(kSbWmmaConfigCount) + ")");
  expect_invalid(
      kH, "LAUNCH_PRE config K",
      [] { sb_wmma_check_launch("launch_sb_wmma_field", kSbWmmaConfigCount, 128, 1); },
      field + "config = " + std::to_string(kSbWmmaConfigCount) + " is outside [0, " +
          std::to_string(kSbWmmaConfigCount) + ")");
  expect_invalid(
      kH, "LAUNCH_PRE n_pad 100", [] { sb_wmma_check_launch("launch_sb_wmma_field", 0, 100, 1); },
      field + "n_pad = 100 must be a positive multiple of 128 not above 2147483647");
  expect_invalid(
      kH, "LAUNCH_PRE n_pad 0", [] { sb_wmma_check_launch("launch_sb_wmma_field", 0, 0, 1); },
      field + "n_pad = 0 must be a positive multiple of 128 not above 2147483647");
  expect_invalid(
      kH, "LAUNCH_PRE n_pad 2^31",
      [] { sb_wmma_check_launch("launch_sb_wmma_field", 0, std::int64_t{1} << 31, 1); },
      field + "n_pad = 2147483648 must be a positive multiple of 128 not above 2147483647");
  expect_invalid(
      kH, "LAUNCH_PRE replicas 0", [] { sb_wmma_check_launch("launch_sb_wmma_field", 0, 128, 0); },
      field + "replicas = 0 must be at least 1");
  guarded(kH, "LAUNCH_PRE valid", [] {
    sb_wmma_check_launch("launch_sb_wmma_field", kSbWmmaConfigCount - 1, 1152, 1031);
    report(kH, "LAUNCH_PRE valid", true, "config K - 1, n_pad 1152, R 1031");
  });
  sbmc::gpu::detail::SbInt8Device d;
  d.n = 0;
  d.n_pad = 128;
  d.replicas = 3;
  expect_invalid(
      kH, "LAUNCH_PRE step n 0", [&] { sb_wmma_check_step(0, d); },
      "launch_sb_wmma_step: n = 0 is outside [1, n_pad = 128]");
  d.n = 129;
  expect_invalid(
      kH, "LAUNCH_PRE step n 129", [&] { sb_wmma_check_step(0, d); },
      "launch_sb_wmma_step: n = 129 is outside [1, n_pad = 128]");
  d.n = 100;
  expect_invalid(
      kH, "LAUNCH_PRE step config", [&] { sb_wmma_check_step(kSbWmmaConfigCount + 2, d); },
      "launch_sb_wmma_step: config = " + std::to_string(kSbWmmaConfigCount + 2) +
          " is outside [0, " + std::to_string(kSbWmmaConfigCount) + ")");

  // The grid: row tiles on x, replica tiles on y and z (y at most 65535), T = ceil(R / TR).
  using sbmc::gpu::detail::sb_wmma_grid;
  bool ok = true;
  std::string detail;
  for (int k = 0; k < kSbWmmaConfigCount; ++k) {
    const auto& c = kSbWmmaConfigs[k];
    for (const int r : {1, c.replicas, c.replicas + 1, 65535 * c.replicas + 1}) {
      const auto g = sb_wmma_grid(k, 1152, r);
      const std::int64_t tiles = (std::int64_t{r} + c.replicas - 1) / c.replicas;
      ok = ok && g.x == static_cast<unsigned>(1152 / c.rows) && g.replica_tiles == tiles &&
           g.y >= 1 && g.y <= 65535 && std::int64_t{g.y} * g.z >= tiles &&
           std::int64_t{g.y} * (g.z - 1) < tiles;
    }
    const auto big = sb_wmma_grid(k, 1152, 65535 * c.replicas + 1);
    detail += (detail.empty() ? "" : "; ") + std::string(c.name) + " z " + std::to_string(big.z);
  }
  report(kH, "GRID", ok, detail);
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
      kH, "PRE " + key, [&] { (void)run_wmma(inst, p, {}, trace_steps); },
      std::string(kRun) + ": " + c0.substr(prefix.size()));
}

void part_h_preconditions(int devices) {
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
    return [inst, p, options] { (void)sbmc::gpu::run_sb_gpu_wmma(inst, p, options); };
  };
  const std::string prefix = std::string(kRun) + ": ";
  const int k_max = kSbWmmaConfigCount - 1;
  const std::string range = " is outside [-1, " + std::to_string(k_max) + "]";
  SbParams ballistic = ok;
  ballistic.algorithm = SbAlgorithm::ballistic;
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
  o = wmma_options(true, -2);
  expect_invalid(kH, "PRE (c) wmma_config -2", run(four, ok, o),
                 prefix + "wmma_config = -2" + range);
  o = wmma_options(true, kSbWmmaConfigCount);
  expect_invalid(kH, "PRE (c) wmma_config K", run(four, ok, o),
                 prefix + "wmma_config = " + std::to_string(kSbWmmaConfigCount) + range);
  o = wmma_options(false, kSbWmmaConfigCount);
  expect_invalid(kH, "PRE (c) wmma_config K with wmma_fused false", run(four, ok, o),
                 prefix + "wmma_config = " + std::to_string(kSbWmmaConfigCount) + range);
  o = wmma_options(true, kSbWmmaConfigCount);
  o.lt_candidates = 9;
  expect_invalid(kH, "PRE order lt_candidates before wmma_config", run(four, ok, o),
                 prefix + "lt_candidates = 9 is outside [1, 8]");
  o = wmma_options(true, -2);
  expect_invalid(kH, "PRE order (b) before (c)", run(four, ballistic, o),
                 prefix + "only dSB (bSB on the GPU: phase 18)");
  // (d), (e).
  expect_invalid(kH, "PRE (d) dense 32769", run(DenseSpinGlass{32769, 1}, ok),
                 prefix + "n = 32769: the final check", Match::prefix);
  o = wmma_options(true, kSbWmmaConfigCount);
  expect_invalid(kH, "PRE order (c) before (d)", run(DenseSpinGlass{32769, 1}, ok, o),
                 prefix + "wmma_config = " + std::to_string(kSbWmmaConfigCount) + range);
  expect_invalid(
      kH, "PRE (e) invalid edge", run(Graph{3, {Edge{1, 1, 1}}}, ok),
      prefix + "total_weight: edge 0 (u = 1, v = 1, w = 1): expected 0 <= u < v < n = 3");
  // (f): the weights of G2.
  expect_invalid(kH, "PRE (f) weight 128", run(two_nodes(128), ok),
                 prefix + "edge 0 (u = 0, v = 1, w = 128): weights must fit in INT8 (|w| <= 127)");
  expect_invalid(kH, "PRE (f) weight -128 with wmma_fused false",
                 run(two_nodes(-128), ok, wmma_options(false)),
                 prefix + "edge 0 (u = 0, v = 1, w = -128): weights must fit in INT8 (|w| <= 127)");
  expect_invalid(kH, "PRE order (e) before (f)",
                 run(Graph{3, {Edge{0, 1, 500}, Edge{0, 0, 1}}}, ok),
                 prefix + "total_weight: edge 1", Match::prefix);
  // (g).
  const SbParams automatic = params(3, 50, 0.5f);
  expect_invalid(kH, "PRE (g) auto_c0 n 1", run(Graph{1, {}}, automatic),
                 prefix + "auto_c0: n = 1: at least 2 spins are needed");
  expect_invalid(kH, "PRE order (f) before (g)", run(two_nodes(200), automatic),
                 prefix + "edge 0 (u = 0, v = 1, w = 200): weights", Match::prefix);
  if (devices == 0) {
    expect_invalid(kH, "PRE (h) no CUDA device", run(four, ok), "no CUDA device", Match::contains);
    expect_invalid(kH, "PRE (h) no CUDA device with wmma_fused false",
                   run(four, ok, wmma_options(false)), prefix + "no CUDA device", Match::prefix);
  } else {
    SbGpuOptions far;
    far.device = devices;
    expect_invalid(kH, "PRE (h) device out of range", run(four, ok, far),
                   prefix + "device = " + std::to_string(devices) + " is outside [0, " +
                       std::to_string(devices) + "), the CUDA devices of the machine");
  }
  // An unrelated product option cannot precede (h), including in a build without Tile.
  for (const auto solver : {sbmc::gpu::run_sb_gpu_fp32, sbmc::gpu::run_sb_gpu_int8,
                            sbmc::gpu::run_sb_gpu_bits, sbmc::gpu::run_sb_gpu_tile}) {
    SbGpuOptions unrelated;
    unrelated.wmma_config = 27;
    unrelated.device = devices;
    const auto baseline = invalid_message([&] {
      SbGpuOptions original;
      original.device = devices;
      (void)solver(four, ok, original, 0);
    });
    const auto actual = invalid_message([&] { (void)solver(four, ok, unrelated, 0); });
    report(kH, "unrelated product ignores WMMA options", !baseline.empty() && actual == baseline);
  }
}

// The compute capability of device 0, or {0, 0}.
std::pair<int, int> capability() {
  int major = 0;
  int minor = 0;
  if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0) != cudaSuccess ||
      cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, 0) != cudaSuccess) {
    (void)cudaGetLastError();
    return {0, 0};
  }
  return {major, minor};
}

// --- T7, EQ, INV: comparisons of results ---------------------------------------------------------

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

// --- T3, product -------------------------------------------------------------------------------

template <class T>
std::vector<T> to_host(const DeviceBuffer<T>& device) {
  std::vector<T> host(device.size());
  if (!host.empty()) {
    SBMC_CUDA_CHECK(cudaMemcpy(host.data(), device.data(), device.bytes(), cudaMemcpyDeviceToHost));
  }
  return host;
}

// Random INT8 signs, column-major n_pad x R: +-1 for i < n from the top bit of a word, 0 in the
// padding (the signs of test_sb_gpu and test_sb_bits).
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

// The naive product with the INT8 rows of J (n_pad x n_pad), exact: |sum| <= n_pad 127 < 2^31,
// stored as int64.
std::vector<std::int64_t> field_reference(const std::vector<std::int8_t>& rows,
                                          const std::vector<std::int8_t>& s, std::int64_t n_pad,
                                          int replicas) {
  std::vector<std::int64_t> f(static_cast<std::size_t>(n_pad * replicas));
  for (int r = 0; r < replicas; ++r) {
    const std::int8_t* const column = s.data() + r * n_pad;
    for (std::int64_t i = 0; i < n_pad; ++i) {
      const std::int8_t* const row = rows.data() + i * n_pad;
      std::int32_t sum = 0;
      for (std::int64_t c = 0; c < n_pad; ++c) {
        sum += std::int32_t{row[c]} * std::int32_t{column[c]};
      }
      f[static_cast<std::size_t>(i + r * n_pad)] = sum;
    }
  }
  return f;
}

constexpr std::int32_t kPoison = 0x7f7f7f7f;

// "" when f (R + 1 columns) equals the reference on the R columns, with untouched padding, and the
// last column is still poisoned.
std::string field_difference(const std::vector<std::int32_t>& f,
                             const std::vector<std::int64_t>& expected, std::int64_t n,
                             std::int64_t n_pad) {
  if (f.size() != expected.size() + static_cast<std::size_t>(n_pad)) {
    return "sizes";
  }
  for (std::size_t k = 0; k < expected.size(); ++k) {
    const std::int64_t i = static_cast<std::int64_t>(k) % n_pad;
    const auto want = i < n ? expected[k] : kPoison;
    if (f[k] != want) {
      return "F(" + std::to_string(i) + ", " +
             std::to_string(static_cast<std::int64_t>(k) / n_pad) + ") = " + std::to_string(f[k]) +
             " instead of " + std::to_string(want);
    }
  }
  for (std::size_t k = expected.size(); k < f.size(); ++k) {
    if (f[k] != kPoison) {
      return "the column after the last replica was written at row " +
             std::to_string(k - expected.size());
    }
  }
  return {};
}

void t3_field(const std::string& name, const Instance& inst, const std::vector<int>& replicas,
              const std::vector<int>& configs) {
  const std::int64_t n = spins(inst);
  const std::int64_t n_pad = sbmc::gpu::sb_fp32_padded(n);
  std::vector<std::int8_t> rows(static_cast<std::size_t>(n_pad * n_pad));
  sbmc::dense_rows_int8(inst, 0, n_pad, n_pad, rows);
  const auto j = sbmc::gpu::upload_dense_j_int8(inst, n_pad);
  report(kT3, "field " + name + " upload", to_host(j) == rows, "J of G2");
  const sbmc::gpu::Stream stream;
  for (const int r : replicas) {
    const std::string key = "field " + name + " R=" + std::to_string(r);
    guarded(kT3, key, [&] {
      const auto s = random_signs(n, n_pad, r);
      const auto expected = field_reference(rows, s, n_pad, r);
      DeviceBuffer<std::int8_t> s_device(s.size());
      DeviceBuffer<std::int32_t> f_device(expected.size() + static_cast<std::size_t>(n_pad));
      sbmc::gpu::copy_to_device(s_device, std::span<const std::int8_t>(s));
      for (const int config : configs) {
        SBMC_CUDA_CHECK(cudaMemset(f_device.data(), 0x7f, f_device.bytes()));
        SBMC_CUDA_CHECK(cudaDeviceSynchronize());
        sbmc::gpu::detail::launch_sb_wmma_field(config, j.data(), s_device.data(), f_device.data(),
                                                n, n_pad, r, stream.get());
        SBMC_CUDA_CHECK(cudaStreamSynchronize(stream.get()));
        const std::string d = field_difference(to_host(f_device), expected, n, n_pad);
        report(kT3, key + " " + kSbWmmaConfigs[config].name, d.empty(),
               d.empty() ? std::to_string(n_pad * r) + " elements checked, guards intact" : d);
      }
    });
  }
}

// --- T3, fused step ------------------------------------------------------------------------------

constexpr std::uint64_t kStateSeed = 9003;  // random states of the step checks
constexpr float kFloatSentinel = 7.25f;
constexpr std::int8_t kSignSentinel = 5;
constexpr long long kEnergySentinel = 0x5a5a5a5a5a5a;

// A word of the state stream: replica-major, (k, r, i) -> word.
std::uint32_t state_word(int k, int r, std::int64_t i) {
  return sbmc::stream_word(kStateSeed, sbmc::RngDomain::couplings,
                           static_cast<std::uint32_t>(k * 4096 + r), static_cast<std::uint64_t>(i));
}

// The state of one step, column-major n_pad x (R + 1): x in [-1.25, 1.25) (some beyond the walls),
// y in [-0.5, 0.5), random signs in both buffers and in best for i < n; the padding rows and the
// column after the last replica hold sentinels. flag[r] = r mod 2, e_acc[r] = 1000 r; the element
// R of e_acc and flag is a sentinel.
struct HostStep {
  std::vector<float> x, y;
  std::vector<std::int8_t> s[2], best;
  std::vector<long long> e_acc;
  std::vector<unsigned char> flag;
};

HostStep make_step_state(std::int64_t n, std::int64_t n_pad, int replicas) {
  HostStep h;
  const auto elements = static_cast<std::size_t>(n_pad * (replicas + 1));
  h.x.assign(elements, kFloatSentinel);
  h.y.assign(elements, -kFloatSentinel);
  h.s[0].assign(elements, kSignSentinel);
  h.s[1].assign(elements, kSignSentinel);
  h.best.assign(elements, kSignSentinel);
  for (int r = 0; r < replicas; ++r) {
    for (std::int64_t i = 0; i < n; ++i) {
      const auto at = static_cast<std::size_t>(i + r * n_pad);
      h.x[at] = static_cast<float>(state_word(0, r, i) >> 8) * (2.5f / 16777216.0f) - 1.25f;
      h.y[at] = static_cast<float>(state_word(1, r, i) >> 8) * (1.0f / 16777216.0f) - 0.5f;
      h.s[0][at] = (state_word(2, r, i) >> 31) != 0 ? -1 : 1;
      h.s[1][at] = (state_word(3, r, i) >> 31) != 0 ? -1 : 1;
      h.best[at] = (state_word(4, r, i) >> 31) != 0 ? -1 : 1;
    }
  }
  h.e_acc.assign(static_cast<std::size_t>(replicas + 1), kEnergySentinel);
  h.flag.assign(static_cast<std::size_t>(replicas + 1), 0xa5);
  for (int r = 0; r < replicas; ++r) {
    h.e_acc[static_cast<std::size_t>(r)] = 1000LL * r;
    h.flag[static_cast<std::size_t>(r)] = static_cast<unsigned char>(r % 2);
  }
  return h;
}

// Run either update on a fresh copy. The SIMT reference reads the independently computed
// integer field from device memory and p[0] from the same pressure value as the fused kernel.
HostStep take_step(const HostStep& h, const std::int8_t* j, std::span<const std::int32_t> field,
                   std::int64_t n, std::int64_t pitch, int replicas, int cur, int config,
                   cudaStream_t stream) {
  constexpr float pm = 0.37f, dt = 0.5f, c0 = 0.0625f;
  DeviceBuffer<float> x(h.x.size()), y(h.y.size()), pressure(1);
  DeviceBuffer<std::int8_t> s0(h.s[0].size()), s1(h.s[1].size()), best(h.best.size());
  DeviceBuffer<long long> energy(h.e_acc.size());
  DeviceBuffer<unsigned char> flag(h.flag.size());
  DeviceBuffer<std::int32_t> f(field.size());
  using sbmc::gpu::copy_to_device;
  copy_to_device(x, std::span<const float>(h.x));
  copy_to_device(y, std::span<const float>(h.y));
  copy_to_device(s0, std::span<const std::int8_t>(h.s[0]));
  copy_to_device(s1, std::span<const std::int8_t>(h.s[1]));
  copy_to_device(best, std::span<const std::int8_t>(h.best));
  copy_to_device(energy, std::span<const long long>(h.e_acc));
  copy_to_device(flag, std::span<const unsigned char>(h.flag));
  copy_to_device(f, field);
  copy_to_device(pressure, std::span<const float>(&pm, 1));
  SBMC_CUDA_CHECK(cudaDeviceSynchronize());
  sbmc::gpu::detail::SbInt8Device d;
  d.n = n;
  d.n_pad = pitch;
  d.replicas = replicas;
  d.x = x.data();
  d.y = y.data();
  d.s[0] = s0.data();
  d.s[1] = s1.data();
  d.f = f.data();
  d.p = pressure.data();
  d.best = best.data();
  d.e_acc = energy.data();
  d.flag = flag.data();
  if (config < 0) {
    sbmc::gpu::detail::launch_sb_fp32_step(d, cur, 0, dt, c0, dt, true, stream);
  } else {
    sbmc::gpu::detail::launch_sb_wmma_step(config, j, d, cur, pm, dt, c0, dt, stream);
  }
  SBMC_CUDA_CHECK(cudaStreamSynchronize(stream));
  return {to_host(x),    to_host(y),      {to_host(s0), to_host(s1)},
          to_host(best), to_host(energy), to_host(flag)};
}

void t3_step(const Instance& inst, int replicas, int cur, const std::vector<int>& configs) {
  const auto n = spins(inst);
  const auto pitch = sbmc::gpu::sb_fp32_padded(n);
  const auto before = make_step_state(n, pitch, replicas);
  const sbmc::gpu::Stream stream;
  const auto j = sbmc::gpu::upload_dense_j_int8(inst, pitch);
  const auto ref = field_reference(to_host(j), before.s[cur], pitch, replicas);
  const std::vector<std::int32_t> field(ref.begin(), ref.end());
  const auto expected =
      take_step(before, j.data(), field, n, pitch, replicas, cur, -1, stream.get());
  for (const int k : configs) {
    const auto actual =
        take_step(before, j.data(), field, n, pitch, replicas, cur, k, stream.get());
    const bool integers = actual.e_acc == expected.e_acc && actual.flag == expected.flag &&
                          actual.best == expected.best && actual.s[cur] == expected.s[cur];
    bool guards = true;
    for (std::size_t e = 0; e < before.x.size(); ++e) {
      if (static_cast<std::int64_t>(e) % pitch >= n ||
          static_cast<std::int64_t>(e) / pitch >= replicas) {
        guards = guards && bits(actual.x[e]) == bits(before.x[e]) &&
                 bits(actual.y[e]) == bits(before.y[e]) &&
                 actual.s[1 - cur][e] == before.s[1 - cur][e];
      }
    }
    const bool same = integers && actual.s[1 - cur] == expected.s[1 - cur] &&
                      vector_difference("x", actual.x, expected.x).empty() &&
                      vector_difference("y", actual.y, expected.y).empty();
    const std::string key = std::string("SIMT ") + kSbWmmaConfigs[k].name +
                            " R=" + std::to_string(replicas) + " cur=" + std::to_string(cur);
    report(kT3, key, guards && integers && (!kStrict || same));
    if (!kStrict) {
      std::printf("INFO G3B_SIMT %s: %s\n", key.c_str(), same ? "EQUAL" : "DIFFERENT");
    }
  }
}

// --- T3, solver, and T7 --------------------------------------------------------------------------

struct RunCase {
  std::string name;
  Instance inst;
  SbParams p;
  int trace_steps = 0;
  bool keep_final_state = true;
};

int g_info_g2_equal = 0;
int g_info_g2_total = 0;

void part_t3_t7() {
  const Graph four = rudy("four_nodes.rudy");
  const Graph g1 = gset_g1();
  const DenseSpinGlass dense{1031, 3};
  const RunCase cases[] = {
      {"four_nodes_R3", four, params(3, 50, 0.5f, 0.3f), 50},
      {"four_nodes_R1", four, params(1, 1, 0.5f, 0.3f)},
      {"torus_4x6_pm1", rudy("torus_4x6_pm1.rudy"), params(33, 200, 0.5f), 20},
      {"sparse_24_unit", rudy("sparse_24_unit.rudy"), params(32, 300, 0.5f)},
      {"G1_R33", g1, params(33, 300, 0.5f, 0.0f, 7), 5},
      {"G1_no_final", g1, params(33, 300, 0.5f, 0.0f, 7), 5, false},
      {"weighted_300_R33", weighted_graph(300), params(33, 200, 0.5f)},
      {"dense_1031_R1", dense, params(1, 100, 1.25f), 10},
      {"dense_1031_R16", dense, params(16, 100, 1.25f), 10},
      {"dense_1031_R32", dense, params(32, 100, 1.25f), 10},
      {"dense_1031_R33", dense, params(33, 100, 1.25f), 10},
      {"dense_1031_R65", dense, params(65, 100, 1.25f), 10},
      {"dense_2000_R3", DenseSpinGlass{2000, 1}, params(3, 50, 1.25f)},
      {"dense_1031_R1031", dense, params(1031, 20, 1.25f)},
  };
  for (const RunCase& c : cases) {
    guarded(kT3, "solver " + c.name, [&] {
      SbGpuOptions options;
      options.keep_final_state = c.keep_final_state;
      const SbResult g2 = sbmc::gpu::run_sb_gpu_int8(c.inst, c.p, options, c.trace_steps);
      SbGpuReport fused_report;
      SbGpuOptions fused = options;
      fused.report = &fused_report;
      const SbResult g3 = run_wmma(c.inst, c.p, fused, c.trace_steps);
      SbGpuReport field_report;
      SbGpuOptions field = options;
      field.wmma_fused = false;
      field.report = &field_report;
      const SbResult product = run_wmma(c.inst, c.p, field, c.trace_steps);
      const std::string d3 = first_difference(g2, g3, c.keep_final_state);
      if (kStrict) {
        report(kT3, "solver " + c.name + " G3B=G2", d3.empty(),
               d3.empty() ? fused_report.algorithm + ", bit for bit" : "first difference: " + d3);
      } else {
        ++g_info_g2_total;
        g_info_g2_equal += d3.empty() ? 1 : 0;
        std::printf("INFO G3B_G2 %s: %s%s\n", c.name.c_str(), d3.empty() ? "EQUAL" : "DIFFERENT",
                    d3.empty() ? "" : (" (first difference: " + d3 + ")").c_str());
      }
      const std::string dc = first_difference(g2, product, c.keep_final_state);
      report(kT3, "solver " + c.name + " G3BC=G2", dc.empty(),
             dc.empty() ? field_report.algorithm + ", bit for bit" : "first difference: " + dc);
      if (kStrict) {
        const SbResult reference = sbmc::run_sb_sequential(c.inst, c.p, c.trace_steps);
        const std::string t3 = first_difference(reference, g3, c.keep_final_state);
        report(kT7, c.name + " G3B", t3.empty(),
               t3.empty() ? "bit for bit with C0" : "first difference: " + t3);
        const std::string tc = first_difference(reference, product, c.keep_final_state);
        report(kT7, c.name + " G3BC", tc.empty(),
               tc.empty() ? "bit for bit with C0" : "first difference: " + tc);
      }
    });
  }
}

// --- EQ ------------------------------------------------------------------------------------------

void part_eq() {
  const std::pair<std::string, RunCase> cases[] = {
      {"G1_R33", {"G1_R33", gset_g1(), params(33, 100, 0.5f), 3}},
      {"dense_1031_R65", {"dense_1031_R65", DenseSpinGlass{1031, 3}, params(65, 100, 1.25f), 3}},
  };
  for (const auto& [name, c] : cases) {
    SbResult g2;
    guarded(kEq, name + " G2",
            [&] { g2 = sbmc::gpu::run_sb_gpu_int8(c.inst, c.p, {}, c.trace_steps); });
    for (const bool fused : {false, true}) {
      const std::string variant = fused ? "G3B" : "G3BC";
      guarded(kEq, name + " " + variant, [&] {
        const SbResult automatic = run_wmma(c.inst, c.p, wmma_options(fused), c.trace_steps);
        for (int config = 0; config < kSbWmmaConfigCount; ++config) {
          SbGpuReport r;
          SbGpuOptions o = wmma_options(fused, config);
          o.report = &r;
          const SbResult forced = run_wmma(c.inst, c.p, o, c.trace_steps);
          const std::string d = first_difference(g2, forced);
          const std::string key = name + " " + variant + " " + kSbWmmaConfigs[config].name;
          report(kEq, key + " forced vs automatic",
                 first_difference(automatic, forced).empty() && r.chosen == config &&
                     r.candidates == 1);
          if (fused && !kStrict) {
            std::printf("INFO G3B EQ_FORCED %s against G2: %s\n", key.c_str(),
                        d.empty() ? "EQUAL" : "DIFFERENT");
          } else {
            report(kEq, key, d.empty() && r.chosen == config && r.candidates == 1,
                   d.empty() ? "bit for bit with G2" : "first difference: " + d);
          }
        }
      });
    }
  }
}

// --- INV -----------------------------------------------------------------------------------------

// The run with all the replicas against the runs of the parts (first_replica, replicas): every
// field per replica, the best signs, the final state and the trace, bit for bit.
void split_case(const std::string& name, const Instance& inst, const SbParams& base,
                int trace_steps, const std::vector<std::pair<std::int64_t, int>>& parts,
                const SbGpuOptions& options) {
  guarded(kInv, "SPLIT " + name, [&] {
    SbParams all = base;
    all.first_replica = parts.front().first;
    all.replicas = 0;
    for (const auto& part : parts) {
      all.replicas += part.second;
    }
    const SbResult whole = run_wmma(inst, all, options, trace_steps);
    const auto n = static_cast<std::size_t>(whole.n);
    const auto ur = static_cast<std::size_t>(whole.replicas);
    std::string d;
    std::size_t offset = 0;
    for (const auto& [first, count] : parts) {
      SbParams p = base;
      p.first_replica = first;
      p.replicas = count;
      const SbResult piece = run_wmma(inst, p, options, trace_steps);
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
           d.empty() ? "R " + std::to_string(all.replicas) + ", shape " +
                           kSbWmmaConfigs[options.wmma_config].name
                     : "first difference: " + d);
  });
}

void part_inv() {
  const Graph g1 = gset_g1();
  const Graph four = rudy("four_nodes.rudy");
  const DenseSpinGlass dense{1031, 3};
  split_case("G1 field R=33", g1, params(33, 100, 0.5f), 5, {{7, 16}, {23, 17}},
             wmma_options(false, 0));
  split_case("G1 R=33", g1, params(33, 100, 0.5f), 5, {{7, 16}, {23, 17}}, wmma_options(true, 0));
  split_case("dense_1031 R=65", dense, params(65, 100, 1.25f), 10, {{0, 1}, {1, 64}},
             wmma_options(true, 0));

  // Reports with the automatic choice; one INFO line per case.
  struct ReportCase {
    std::string name;
    Instance inst;
    int replicas;
    bool fused;
  };
  const ReportCase report_cases[] = {
      {"dense_1031", Instance{dense}, 1024, true},
      {"dense_1031", Instance{dense}, 1024, false},
  };
  for (const ReportCase& c : report_cases) {
    const std::string key = std::string("REPORT ") + (c.fused ? "G3B " : "G3BC ") + c.name +
                            " R=" + std::to_string(c.replicas);
    guarded(kInv, key, [&] {
      SbGpuReport r;
      SbGpuOptions o = wmma_options(c.fused);
      o.report = &r;
      (void)run_wmma(c.inst, params(c.replicas, 20, 0.5f), o);
      const bool chosen_ok = r.chosen >= 0 && r.chosen < kSbWmmaConfigCount;
      std::printf("INFO %s CHOSEN %s R=%d product=%s config=%s candidates=%d tuning_ms=%.3f\n",
                  c.fused ? "G3B" : "G3BC", c.name.c_str(), c.replicas, r.product.c_str(),
                  r.algorithm.c_str(), r.candidates, r.tuning_ms);
      report(kInv, key,
             r.product == (c.fused ? "wmma_fused" : "wmma_int8") && chosen_ok &&
                 r.candidates == kSbWmmaConfigCount &&
                 r.algorithm == kSbWmmaConfigs[chosen_ok ? r.chosen : 0].name &&
                 std::isfinite(r.tuning_ms) && r.tuning_ms >= 0.0,
             r.product + " " + r.algorithm);
    });
  }
  guarded(kInv, "REPORT forced", [&] {
    SbGpuReport r;
    SbGpuOptions o = wmma_options(true, kSbWmmaConfigCount - 1);
    o.report = &r;
    (void)run_wmma(four, params(3, 10, 0.5f, 0.3f), o);
    report(kInv, "REPORT forced",
           r.product == "wmma_fused" && r.chosen == kSbWmmaConfigCount - 1 && r.candidates == 1 &&
               r.algorithm == kSbWmmaConfigs[kSbWmmaConfigCount - 1].name && r.tuning_ms >= 0.0,
           r.product + " " + r.algorithm + " candidates " + std::to_string(r.candidates));
  });

  for (const bool fused : {true, false}) {
    const std::string key = std::string("MEMORY ") + (fused ? "G3B" : "G3BC");
    guarded(kInv, key, [&] {
      int before = -1, after = -1;
      SBMC_CUDA_CHECK(cudaGetDevice(&before));
      std::size_t free_before = 0, free_after = 0, total = 0;
      SBMC_CUDA_CHECK(cudaMemGetInfo(&free_before, &total));
      const auto message = invalid_message([&] {
        (void)run_wmma(DenseSpinGlass{1024, 1}, params(1 << 30, 10, 1.25f), wmma_options(fused));
      });
      SBMC_CUDA_CHECK(cudaMemGetInfo(&free_after, &total));
      SBMC_CUDA_CHECK(cudaGetDevice(&after));
      report(kInv, key,
             message.rfind("run_sb_gpu_wmma: the run needs ", 0) == 0 &&
                 message.find(" MiB are free") != std::string::npos && before == after &&
                 free_after + (std::size_t{64} << 20) >= free_before,
             message.substr(0, 150));
    });
  }
  const int count = sbmc::gpu_device_count();
  expect_invalid(
      kInv, "DEVICE",
      [&] {
        SbGpuOptions o;
        o.device = count;
        (void)run_wmma(four, params(1, 10, 0.5f, 0.3f), o);
      },
      "run_sb_gpu_wmma: device = " + std::to_string(count) + " is outside [0, " +
          std::to_string(count) + "), the CUDA devices of the machine");

  guarded(kInv, "CHECK_THREADS", [&] {
    const SbParams p = params(33, 100, 0.5f);
    SbGpuOptions one = wmma_options(true, 0);
    SbGpuOptions three = wmma_options(true, 0);
    one.check_threads = 1;
    one.check = SbGpuCheck::host;
    three.check_threads = 3;
    three.check = SbGpuCheck::host;
    const SbResult a = run_wmma(g1, p, one, 3);
    const SbResult b = run_wmma(g1, p, three, 3);
    const std::string d = first_difference(a, b);
    report(kInv, "CHECK_THREADS", d.empty() && a.threads == 1 && b.threads == 3,
           "threads " + std::to_string(a.threads) + " and " + std::to_string(b.threads) +
               (d.empty() ? ", same results" : ", first difference: " + d));
  });

  for (const bool fused : {false, true}) {
    auto o = wmma_options(fused, 1);
    const auto p = params(17, 10, 0.5f, 0.3f);
    const auto full = run_wmma(four, p, o, 3);
    o.keep_final_state = false;
    const auto lean = run_wmma(four, p, o, 3);
    report(kInv, "KEEP_FINAL_STATE", first_difference(full, lean, false).empty());
  }
  const Instance mode_instances[] = {four, g1, dense};
  for (const auto& inst : mode_instances) {
    for (const int r : {1, 33, 1024}) {
      const auto key = "CHECK_MODES n=" + std::to_string(spins(inst)) + " R=" + std::to_string(r);
      guarded(kInv, key, [&] {
        const auto p = params(r, 10, 0.5f);
        SbGpuOptions host = wmma_options(true, 0);
        SbGpuOptions device = wmma_options(true, 0);
        host.check_threads = 4;
        host.check = SbGpuCheck::host;
        device.check_threads = 4;
        const SbResult a = run_wmma(inst, p, host, 3);
        const SbResult b = run_wmma(inst, p, device, 3);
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

  guarded(kInv, "DEVICE_RESTORE", [&] {
    int before = -1, after = -1;
    SBMC_CUDA_CHECK(cudaGetDevice(&before));
    SbGpuOptions o;
    o.device = count > 1 ? (before + 1) % count : before;
    const SbResult r = run_wmma(four, params(3, 10, 0.5f, 0.3f), o);
    SBMC_CUDA_CHECK(cudaGetDevice(&after));
    report(kInv, "DEVICE_RESTORE",
           before == after && r.times.prep_ms >= 0 && r.times.run_ms >= 0 && r.times.check_ms >= 0,
           "device " + std::to_string(before) + ", run on " + std::to_string(o.device));
  });

  // prepare_step runs the fused step on the state of the init; the engine initializes again, so
  // the automatic choice gives the results of the chosen shape forced (no measured step).
  const std::pair<std::string, RunCase> prep_cases[] = {
      {"G1_R33", {"G1_R33", g1, params(33, 50, 0.5f), 3}},
      {"dense_1031_R65", {"dense_1031_R65", dense, params(65, 50, 1.25f), 3}},
  };
  for (const auto& [name, c] : prep_cases) {
    guarded(kInv, "PREPARE_STEP " + name, [&] {
      SbGpuReport r;
      SbGpuOptions automatic = wmma_options(true);
      automatic.report = &r;
      const SbResult a = run_wmma(c.inst, c.p, automatic, c.trace_steps);
      const SbResult b = run_wmma(c.inst, c.p, wmma_options(true, r.chosen), c.trace_steps);
      const std::string d = first_difference(b, a);
      report(kInv, "PREPARE_STEP " + name, d.empty() && r.candidates == kSbWmmaConfigCount,
             d.empty() ? "automatic (" + r.algorithm + ") = forced" : "first difference: " + d);
    });
  }
}

void print_summary(const char* verdict) {
  std::printf("SB_WMMA_SUMMARY:");
  for (int part = 0; part < 5; ++part) {
    std::printf(" %s=%d/%d", kPartNames[part], g_tally[part].passed, g_tally[part].total);
  }
  std::printf("%s\n", kStrict ? "" : " (T7 only in the strict presets)");
  std::printf("SB_WMMA_VERDICT: %s\n", verdict);
}

int skip(const char* reason) {
  std::printf("skip_reason: %s: only H ran\n", reason);
  print_summary(failures() == 0 ? "SKIP" : "FAIL");
  return failures() == 0 ? 77 : 1;
}

}  // namespace

int main(int argc, char** argv) {
  // Flush each test line when the laptop script pipes output to tee.
  std::setvbuf(stdout, nullptr, _IOLBF, 0);
  const int devices = sbmc::gpu_device_count();
  std::printf("test_sb_wmma: %s build, %d device(s)\n", kStrict ? "strict" : "production", devices);
  if (argc != 1) {
    if (argc != 3 || std::string(argv[1]) != "--race-config" || std::strlen(argv[2]) != 1 ||
        argv[2][0] < '0' || argv[2][0] >= '0' + kSbWmmaConfigCount) {
      return 2;
    }
    if (!devices) {
      return 77;
    }
    const int k = argv[2][0] - '0';
    guarded(kT3, "race sample", [&] {
      const auto graph = random_pm1_graph(385);
      t3_field("sample", graph, {3}, {k});
      t3_step(graph, 3, 1, {k});
    });
    const bool ok = failures() == 0;
    std::printf("WMMA_RACE_SAMPLE config=%d field=1 fused=1 %s\n", k, ok ? "PASS" : "FAIL");
    print_summary(ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
  }
  guarded(kH, "PART_H", [devices] {
    part_h_table();
    part_h_launch_checks();
    part_h_preconditions(devices);
  });
  if (devices == 0) {
    return skip("no CUDA device (or no usable driver)");
  }
  const auto [major, minor] = capability();
  std::printf("test_sb_wmma: device 0 has compute capability %d.%d\n", major, minor);
  if (major < 7 || (major == 7 && minor < 5)) {
    expect_invalid(
        kH, "PRE (h1) compute capability",
        [] { (void)run_wmma(rudy("four_nodes.rudy"), params(3, 10, 0.5f, 0.3f)); },
        "run_sb_gpu_wmma: WMMA INT8 kernels need compute capability 7.5 or newer; device 0 has " +
            std::to_string(major) + "." + std::to_string(minor));
    return skip("device 0 needs compute capability 7.5 or newer");
  }
  guarded(kT3, "GPU_PARTS", [] {
    SBMC_CUDA_CHECK(cudaSetDevice(0));
    SBMC_CUDA_CHECK(cudaFree(nullptr));  // the context, before the measures of free memory
    std::vector<int> configs;
    for (int k = 0; k < kSbWmmaConfigCount; ++k) {
      configs.push_back(k);
    }
    const Graph random = random_pm1_graph(1031);
    t3_field("random_1031", random, {1, 15, 16, 17, 65, 130}, configs);
    t3_field("G1", gset_g1(), {33}, configs);
    t3_step(random, 17, 0, configs);
    t3_step(gset_g1(), 33, 1, configs);
    part_t3_t7();
    if (!kStrict) {
      std::printf("INFO G3B_G2_COUNT: %d/%d\n", g_info_g2_equal, g_info_g2_total);
      std::printf("T7: SKIP (production build: T7 runs in the strict presets)\n");
    }
    part_eq();
    part_inv();
  });
  const bool ok = failures() == 0;
  print_summary(ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
