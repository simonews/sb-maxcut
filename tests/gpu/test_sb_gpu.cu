// G1 (phase 09), and G2 (phase 10, see additional tests below): run_sb_gpu_fp32 of sbmc/sb_gpu.hpp
// and the parts of its engine (src/gpu/sb_fp32.hpp). Seed 1 and the automatic c0 where a case does
// not say otherwise.
//
// Part H, on the host, in every build and also without a GPU:
// - dense_rows_fp32 = (float)dense_rows_int8, bit for bit, on four_nodes, sparse_24_unit, G1
//   (data/gset/), the random +-1 graph with n 1031 of T3 and DenseSpinGlass{1031, 3}, with
//   n_pad = sb_fp32_padded(n) and partial row ranges, also up to n_pad; padding rows and columns
//   0; the elements after the range untouched; a Graph with |w| > 127 gives (float)(-w); its
//   preconditions;
// - coupling_row_norm_max on four_nodes, weighted_isolated_13 and a graph with 10^6 nodes and few
//   edges (expected values from a loop over the edges), DenseSpinGlass{100, 1} (99);
// - sb_fp32_padded and sb_fp32_device_bytes on fixed cases, the values written by hand;
// - the preconditions (a)-(g) of run_sb_gpu_fp32 with their messages ((a) against the text of
//   run_sb_sequential) and their order; without a GPU also (h), "no CUDA device".
// With a CUDA device, in addition:
// - T3: field_fp32 on J from upload_dense_j_fp32 against the naive product in int64 on every
//   element, random graphs with J in {-1, 0, +1} (density about 50%), n 1000 and 1031, random
//   signs (padding 0), R 1, 3, 32, 33; padding rows of F at 0; for DenseSpinGlass{1031, 3} also J
//   from its INT8 rows against J generated in panels;
// - T7, strict presets only: run_sb_gpu_fp32 against run_sb_sequential, every field except threads
//   and times bit for bit (floats compared as bits);
// - INV, every preset: the split of the replicas (every field per replica, best signs, final state
//   and trace bit for bit), L > 2^24, the memory precondition without allocating, an invalid
//   device, check_threads 1 and 3, keep_final_state, the times.
// G2 adds H for INT8 memory, preconditions, weights and exact integer energy; T3 checks every
// usable cuBLASLt candidate against the int64 reference, poisoning F first, including padded
// rows, random graphs, full +/-127 weights and DenseSpinGlass. INFO G2 ... candidates= reports
// the count per shape. T7 compares G2 with C0 and G1 with G2 in strict presets; otherwise
// INFO G1_G2_<case>: EQUAL|DIFFERENT is informational. INV checks splitting replicas,
// candidate counts 1 and 8, reports, weights, memory, device and check_threads.
// Phase 11: H emulates the final check kernels; INV compares host and device check modes.
// One line per check: "<PART> G1|G2 <case>: PASS|FAIL (<detail>)". SB_GPU_SUMMARY contains
// H, T3, T7, INV totals plus the same keys prefixed G1_ and G2_. SB_GPU_VERDICT: PASS|FAIL|SKIP.
// Exit status: 0 passed, 1 failed, 77 no CUDA device with part H passed.
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <functional>
#include <iterator>
#include <limits>
#include <map>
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
using sbmc::gpu::SbGpuCheck;
using sbmc::gpu::SbGpuOptions;

constexpr bool kStrict = SBMC_STRICT_FP_BUILD != 0;
constexpr std::uint64_t kGraphSeed = 9001;  // random graphs of T3 (couplings stream)
constexpr std::uint64_t kSignSeed = 9002;   // random signs of T3
constexpr int kReplicas[] = {1, 3, 32, 33};
constexpr std::int32_t kWeight24 = std::int32_t{1} << 24;

enum Part { kH = 0, kT3 = 1, kT7 = 2, kInv = 3 };
const char* const kPartNames[] = {"H", "T3", "T7", "INV"};

struct Tally {
  int passed = 0;
  int total = 0;
};
Tally g_tally[2][4];
int g_variant = 0;

SbResult run_gpu(const Instance& inst, const SbParams& p, const SbGpuOptions& options = {},
                 int trace_steps = 0) {
  return g_variant == 0 ? sbmc::gpu::run_sb_gpu_fp32(inst, p, options, trace_steps)
                        : sbmc::gpu::run_sb_gpu_int8(inst, p, options, trace_steps);
}

void report(Part part, const std::string& key, bool ok, const std::string& detail = {}) {
  std::printf("%s G%d %s: %s%s%s\n", kPartNames[part], g_variant + 1, key.c_str(),
              ok ? "PASS" : "FAIL", detail.empty() ? "" : " (",
              detail.empty() ? "" : (detail + ")").c_str());
  ++g_tally[g_variant][part].total;
  if (ok) {
    ++g_tally[g_variant][part].passed;
  }
}

int failures() {
  int count = 0;
  for (const auto& variant : g_tally) {
    for (const Tally& t : variant) {
      count += t.total - t.passed;
    }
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

bool same_bits(const std::vector<float>& a, const std::vector<float>& b) {
  return a.size() == b.size() &&
         (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0);
}

Graph rudy(const char* name) {
  return sbmc::read_rudy(std::string(SBMC_TEST_DATA_DIR) + "/" + name);
}

Graph gset_g1() {
  return sbmc::read_rudy(std::string(SBMC_DATA_DIR) + "/gset/G1");
}

// A random graph with J in {-1, 0, +1}: edge (i, j) when bit 30 of a word of the couplings stream
// of kGraphSeed is 1 (density about 50%), weight from its top bit.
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

Graph two_nodes(std::int32_t w) {
  return Graph{2, {Edge{0, 1, w}}};
}

// weighted_isolated_13 with every |w| = 2^31 - 1 replaced by 2^22 - 1 (same sign): L < 2^24.
Graph weighted_isolated_13_reduced() {
  Graph g = rudy("weighted_isolated_13.rudy");
  for (Edge& e : g.edges) {
    if (e.w == std::numeric_limits<std::int32_t>::max()) {
      e.w = (1 << 22) - 1;
    } else if (e.w == -std::numeric_limits<std::int32_t>::max()) {
      e.w = -((1 << 22) - 1);
    }
  }
  return g;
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

enum class Match { exact, prefix, contains };

// `call` must throw InvalidArgument whose message matches `expected`.
template <class Call>
void expect_invalid(Part part, const std::string& key, const Call& call,
                    const std::string& expected_text, Match match = Match::exact) {
  std::string expected = expected_text;
  if (g_variant == 1 && expected.rfind("run_sb_gpu_fp32:", 0) == 0) {
    expected.replace(0, std::string("run_sb_gpu_fp32").size(), "run_sb_gpu_int8");
  }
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

// --- Part H ------------------------------------------------------------------------------------

void check_dense_rows(const std::string& name, const Instance& inst) {
  const std::int64_t n = spins(inst);
  const std::int64_t n_pad = sbmc::gpu::sb_fp32_padded(n);
  const std::pair<std::int64_t, std::int64_t> ranges[] = {
      {0, n_pad},
      {0, 1},
      {1, std::min<std::int64_t>(6, n)},
      {n - 1, n_pad},
      {n / 2, n / 2 + 3 <= n_pad ? n / 2 + 3 : n_pad},
      {n_pad, n_pad}};
  constexpr std::size_t kTail = 7;
  constexpr float kSentinel = 12345.5f;
  int ranges_ok = 0;
  std::string first;
  for (const auto& [begin, end] : ranges) {
    const auto count = static_cast<std::size_t>((end - begin) * n_pad);
    std::vector<std::int8_t> reference(count);
    sbmc::dense_rows_int8(inst, begin, end, n_pad, reference);
    std::vector<float> out(count + kTail, kSentinel);
    sbmc::gpu::dense_rows_fp32(inst, begin, end, n_pad, out);
    bool ok = true;
    for (std::size_t k = 0; k < count && ok; ++k) {
      const std::int64_t i = begin + static_cast<std::int64_t>(k) / n_pad;
      const std::int64_t j = static_cast<std::int64_t>(k) % n_pad;
      const bool padding = i >= n || j >= n || i == j;
      ok = bits(out[k]) == bits(static_cast<float>(reference[k])) &&
           (!padding || bits(out[k]) == 0u);
      if (!ok && first.empty()) {
        first = "[" + std::to_string(begin) + ", " + std::to_string(end) + ") element (" +
                std::to_string(i) + ", " + std::to_string(j) + ")";
      }
    }
    for (std::size_t k = count; k < out.size() && ok; ++k) {
      ok = bits(out[k]) == bits(kSentinel);
      if (!ok && first.empty()) {
        first = "[" + std::to_string(begin) + ", " + std::to_string(end) + ") tail touched";
      }
    }
    ranges_ok += ok ? 1 : 0;
  }
  const int total = static_cast<int>(std::size(ranges));
  report(kH, "DENSE_ROWS " + name, ranges_ok == total,
         "n " + std::to_string(n) + ", n_pad " + std::to_string(n_pad) + ", " +
             std::to_string(ranges_ok) + "/" + std::to_string(total) + " ranges" +
             (first.empty() ? "" : ", first difference " + first));
}

void part_h_dense_rows() {
  const bool pad_ok =
      sbmc::gpu::sb_fp32_padded(0) == 0 && sbmc::gpu::sb_fp32_padded(1) == 128 &&
      sbmc::gpu::sb_fp32_padded(128) == 128 && sbmc::gpu::sb_fp32_padded(129) == 256 &&
      sbmc::gpu::sb_fp32_padded(1000) == 1024 && sbmc::gpu::sb_fp32_padded(1031) == 1152 &&
      sbmc::gpu::kSbFp32PadMultiple == 128;
  report(kH, "PADDED", pad_ok, "0 1 128 129 1000 1031 -> 0 128 128 256 1024 1152");

  guarded(kH, "DENSE_ROWS four_nodes",
          [] { check_dense_rows("four_nodes", rudy("four_nodes.rudy")); });
  guarded(kH, "DENSE_ROWS sparse_24_unit",
          [] { check_dense_rows("sparse_24_unit", rudy("sparse_24_unit.rudy")); });
  guarded(kH, "DENSE_ROWS G1", [] { check_dense_rows("G1", gset_g1()); });
  guarded(kH, "DENSE_ROWS random_1031",
          [] { check_dense_rows("random_1031", random_pm1_graph(1031)); });
  guarded(kH, "DENSE_ROWS dense_1031_3",
          [] { check_dense_rows("dense_1031_3", DenseSpinGlass{1031, 3}); });

  // |w| > 127: J = (float)(-w), beyond the range of INT8.
  guarded(kH, "DENSE_ROWS large_weights", [] {
    const Graph g{3, {Edge{0, 1, 1000}, Edge{0, 2, -kWeight24}, Edge{1, 2, -129}}};
    std::vector<float> out(3 * 32, 7.0f);
    sbmc::gpu::dense_rows_fp32(g, 0, 3, 32, out);
    std::vector<float> expected(3 * 32, 0.0f);
    expected[0 * 32 + 1] = -1000.0f;
    expected[1 * 32 + 0] = -1000.0f;
    expected[0 * 32 + 2] = 16777216.0f;
    expected[2 * 32 + 0] = 16777216.0f;
    expected[1 * 32 + 2] = 129.0f;
    expected[2 * 32 + 1] = 129.0f;
    report(kH, "DENSE_ROWS large_weights", same_bits(out, expected),
           "w = 1000, -2^24, -129 -> J = -1000, 16777216, 129");
  });
}

void part_h_dense_rows_preconditions() {
  const Graph four = rudy("four_nodes.rudy");
  std::vector<float> out(4 * 32, 7.0f);
  const std::vector<float> untouched = out;
  expect_invalid(
      kH, "DENSE_ROWS_PRE ld < n", [&] { sbmc::gpu::dense_rows_fp32(four, 0, 1, 3, out); },
      "dense_rows_fp32: the leading dimension ld = 3 is outside [n = 4, 2147483647]");
  expect_invalid(
      kH, "DENSE_ROWS_PRE row_end > ld", [&] { sbmc::gpu::dense_rows_fp32(four, 0, 33, 32, out); },
      "dense_rows_fp32: the row range [0, 33) does not satisfy 0 <= row_begin <= "
      "row_end <= ld = 32");
  expect_invalid(
      kH, "DENSE_ROWS_PRE output", [&] { sbmc::gpu::dense_rows_fp32(four, 0, 5, 32, out); },
      "dense_rows_fp32: the output has 128 elements, (row_end - row_begin) * ld = 160 "
      "are needed");
  expect_invalid(
      kH, "DENSE_ROWS_PRE invalid graph",
      [&] { sbmc::gpu::dense_rows_fp32(Graph{3, {Edge{1, 1, 1}}}, 0, 1, 32, out); },
      "dense_rows_fp32: edge 0 (u = 1, v = 1, w = 1): expected 0 <= u < v < n = 3");
  expect_invalid(
      kH, "DENSE_ROWS_PRE |w| = 2^24 + 1",
      [&] { sbmc::gpu::dense_rows_fp32(two_nodes(kWeight24 + 1), 0, 2, 32, out); },
      "dense_rows_fp32: edge 0 (u = 0, v = 1, w = 16777217): |w| must be at most 2^24, "
      "so that J = -w is exact in FP32");
  expect_invalid(
      kH, "DENSE_ROWS_PRE dense n = 0",
      [&] { sbmc::gpu::dense_rows_fp32(DenseSpinGlass{0, 1}, 0, 0, 32, out); },
      "dense_rows_fp32: number of spins n = 0 is outside [1, 2147483647]");
  report(kH, "DENSE_ROWS_PRE output untouched", same_bits(out, untouched));
}

// L from a loop over the edges, with a map from node to sum.
std::int64_t norm_by_loop(const Graph& g) {
  std::map<std::int64_t, std::int64_t> sum;
  for (const Edge& e : g.edges) {
    const std::int64_t a = e.w < 0 ? -std::int64_t{e.w} : std::int64_t{e.w};
    sum[e.u] += a;
    sum[e.v] += a;
  }
  std::int64_t best = 0;
  for (const auto& [node, value] : sum) {
    best = std::max(best, value);
  }
  return best;
}

void part_h_norm() {
  const Graph four = rudy("four_nodes.rudy");
  const Graph weighted = rudy("weighted_isolated_13.rudy");
  Graph sparse;  // 10^6 nodes, 5 edges: the sorted path (n > 2 m + 1024)
  sparse.n = 1000000;
  sparse.edges = {Edge{0, 999999, -7}, Edge{3, 500000, 2147483647}, Edge{3, 999999, 5},
                  Edge{500000, 500001, -2147483647}, Edge{999998, 999999, 1}};
  struct Case {
    const char* name;
    Instance inst;
    std::int64_t expected;
  };
  const Case cases[] = {
      {"four_nodes", four, norm_by_loop(four)},
      {"weighted_isolated_13", weighted, norm_by_loop(weighted)},
      {"sparse_1e6", sparse, norm_by_loop(sparse)},
      {"no_edges", Graph{5, {}}, 0},
      {"dense_100_1", DenseSpinGlass{100, 1}, 99},
      {"dense_1_1", DenseSpinGlass{1, 1}, 0},
  };
  for (const Case& c : cases) {
    guarded(kH, std::string("NORM ") + c.name, [&] {
      const std::int64_t got = sbmc::gpu::coupling_row_norm_max(c.inst);
      report(kH, std::string("NORM ") + c.name, got == c.expected,
             "L = " + std::to_string(got) + ", expected " + std::to_string(c.expected));
    });
  }
}

void part_h_device_bytes() {
  using sbmc::gpu::sb_fp32_device_bytes;
  guarded(kH, "DEVICE_BYTES", [] {
    // 4 * 1152^2 + 21 * 1152 * 33 + 29 * 33 + 4 * 100 + 64 MiB
    // = 5308416 + 798336 + 957 + 400 + 67108864 = 73216973.
    const std::int64_t a = sb_fp32_device_bytes(1152, 33, 100);
    // 4 + 21 + 29 + 4 + 67108864 = 67108922.
    const std::int64_t b = sb_fp32_device_bytes(1, 1, 1);
    const std::int64_t c = sb_fp32_device_bytes(std::int64_t{1} << 31, 2147483647, 1);
    report(kH, "DEVICE_BYTES",
           a == 73216973 && b == 67108922 && c == std::numeric_limits<std::int64_t>::max(),
           std::to_string(a) + ", " + std::to_string(b) + ", saturated " + std::to_string(c));
  });
  expect_invalid(
      kH, "DEVICE_BYTES_PRE n_pad", [] { (void)sb_fp32_device_bytes(0, 1, 1); },
      "sb_fp32_device_bytes: n_pad = 0 must be at least 1");
  expect_invalid(
      kH, "DEVICE_BYTES_PRE replicas", [] { (void)sb_fp32_device_bytes(32, 0, 1); },
      "sb_fp32_device_bytes: replicas = 0 must be at least 1");
  expect_invalid(
      kH, "DEVICE_BYTES_PRE steps", [] { (void)sb_fp32_device_bytes(32, 1, 0); },
      "sb_fp32_device_bytes: steps = 0 must be at least 1");
}

// (a): the text of run_sb_sequential after the prefix of run_sb_gpu_fp32.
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
      kH, "PRE " + key, [&] { (void)run_gpu(inst, p, {}, trace_steps); },
      "run_sb_gpu_fp32: " + c0.substr(prefix.size()));
}

void part_h_preconditions(bool has_gpu) {
  const Graph four = rudy("four_nodes.rudy");
  const SbParams ok = params(3, 50, 0.5f, 0.3f);
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const float inf = std::numeric_limits<float>::infinity();

  // (a), against run_sb_sequential.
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
      {"(a) dt nan", [nan](SbParams& p) { p.dt = nan; }, 0},
      {"(a) a0 inf", [inf](SbParams& p) { p.a0 = inf; }, 0},
      {"(a) a0 -1", [](SbParams& p) { p.a0 = -1.0f; }, 0},
      {"(a) c0 -1", [](SbParams& p) { p.c0 = -1.0f; }, 0},
      {"(a) c0 inf", [inf](SbParams& p) { p.c0 = inf; }, 0},
      {"(a) eval_every -1", [](SbParams& p) { p.eval_every = -1; }, 0},
      {"(a) first_replica -1", [](SbParams& p) { p.first_replica = -1; }, 0},
      {"(a) first_replica + replicas > 2^32",
       [](SbParams& p) { p.first_replica = (std::int64_t{1} << 32) - 2; }, 0},
      {"(a) trace_steps -1", [](SbParams&) {}, -1},
      {"(a) trace_steps 51", [](SbParams&) {}, 51},
      {"(a) replicas 0 before steps 0",
       [](SbParams& p) {
         p.replicas = 0;
         p.steps = 0;
       },
       0},
  };
  for (const ParamCase& c : cases) {
    SbParams p = ok;
    c.change(p);
    expect_like_c0(c.name, four, p, c.trace_steps);
  }

  const auto run = [](const Instance& inst, const SbParams& p, SbGpuOptions options = {}) {
    return [inst, p, options] { (void)run_gpu(inst, p, options); };
  };
  SbParams ballistic = ok;
  ballistic.algorithm = SbAlgorithm::ballistic;
  SbParams ballistic_r0 = ballistic;
  ballistic_r0.replicas = 0;
  // (b)
  expect_invalid(kH, "PRE (b) ballistic", run(four, ballistic),
                 "run_sb_gpu_fp32: only dSB (bSB on the GPU: phase 18)");
  expect_invalid(kH, "PRE order (a) before (b)", run(four, ballistic_r0),
                 "run_sb_gpu_fp32: replicas = 0 must be at least 1");
  // (c)
  expect_invalid(kH, "PRE (c) device -1", run(four, ok, SbGpuOptions{-1, 0, true}),
                 "run_sb_gpu_fp32: device = -1 must be >= 0");
  expect_invalid(kH, "PRE (c) check_threads -2", run(four, ok, SbGpuOptions{0, -2, true}),
                 "run_sb_gpu_fp32: check_threads = -2 must be >= 0 (0: the default number of "
                 "OpenMP threads)");
  expect_invalid(kH, "PRE order (b) before (c)", run(four, ballistic, SbGpuOptions{-1, 0, true}),
                 "run_sb_gpu_fp32: only dSB (bSB on the GPU: phase 18)");
  for (int count : {0, 9}) {
    expect_invalid(
        kH, "PRE (c) lt_candidates " + std::to_string(count),
        run(four, ok, SbGpuOptions{0, 0, true, count}),
        "run_sb_gpu_fp32: lt_candidates = " + std::to_string(count) + " is outside [1, 8]");
  }
  // (d)
  const std::string too_large =
      "run_sb_gpu_fp32: n = 32769: the final check uses the INT8 rows of a DenseSpinGlass on the "
      "host and accepts n <= 32768";
  expect_invalid(kH, "PRE (d) dense 32769", run(DenseSpinGlass{32769, 1}, ok), too_large);
  expect_invalid(kH, "PRE order (c) before (d)",
                 run(DenseSpinGlass{32769, 1}, ok, SbGpuOptions{0, -1, true}),
                 "run_sb_gpu_fp32: check_threads = -1 must be >= 0", Match::prefix);
  // (e)
  expect_invalid(kH, "PRE (e) invalid edge", run(Graph{3, {Edge{1, 1, 1}}}, ok),
                 "run_sb_gpu_fp32: total_weight: edge 0 (u = 1, v = 1, w = 1): expected 0 <= u < "
                 "v < n = 3");
  expect_invalid(kH, "PRE (e) graph n 0", run(Graph{0, {}}, ok),
                 "run_sb_gpu_fp32: total_weight: number of spins n = 0 is outside [1, "
                 "2147483647]");
  expect_invalid(kH, "PRE (e) dense n 0", run(DenseSpinGlass{0, 1}, ok),
                 "run_sb_gpu_fp32: total_weight: number of spins n = 0 is outside [1, "
                 "2147483647]");
  expect_invalid(kH, "PRE order (d) before (e)", run(DenseSpinGlass{40000, 1}, ok),
                 "run_sb_gpu_fp32: n = 40000:", Match::prefix);
  // (f)
  if (g_variant == 0) {
    const std::string l_text = " exceeds 2^24: the FP32 product would not be exact";
    expect_invalid(kH, "PRE (f) w = 2^24 + 1", run(two_nodes(kWeight24 + 1), ok),
                   "run_sb_gpu_fp32: L = max_i sum_j |J_ij| = 16777217" + l_text);
    expect_invalid(kH, "PRE (f) weighted_isolated_13", run(rudy("weighted_isolated_13.rudy"), ok),
                   "run_sb_gpu_fp32: L = max_i sum_j |J_ij| = " +
                       std::to_string(norm_by_loop(rudy("weighted_isolated_13.rudy"))) + l_text);
  } else {
    for (int w : {-128, 128}) {
      expect_invalid(kH, "PRE (f) w=" + std::to_string(w), run(two_nodes(w), ok),
                     "weights must fit in INT8", Match::contains);
    }
    expect_invalid(kH, "PRE (f) weighted_isolated_13", run(rudy("weighted_isolated_13.rudy"), ok),
                   "weights must fit in INT8", Match::contains);
    expect_invalid(kH, "PRE (f) J above limit", run(Graph{46337, {{0, 1, 1}}}, ok),
                   "run_sb_gpu_int8: J of 2158903296 bytes exceeds 2^31 - 1: cuBLASLt faults "
                   "beyond (phase 16); use sbmc_multi --mode m2");
    // Stop at (h) even when a GPU is available. Avoid allocating the 2 GiB matrix.
    const int devices = sbmc::gpu_device_count();
    expect_invalid(kH, "PRE (f) J within limit",
                   run(Graph{46336, {{0, 1, 1}}}, ok, SbGpuOptions{devices}),
                   devices ? "the CUDA devices of the machine" : "no CUDA device", Match::contains);
    // A star just beyond the exact INT32 row-norm limit.
    constexpr int degree = std::numeric_limits<std::int32_t>::max() / 127 + 1;
    Graph star{static_cast<std::int64_t>(degree) + 1, {}};
    star.edges.reserve(degree);
    for (int i = 1; i <= degree; ++i) {
      star.edges.push_back({0, i, 127});
    }
    expect_invalid(
        kH, "PRE (f) L > INT32_MAX", [&] { (void)run_gpu(star, ok); }, "exceeds 2^31 - 1",
        Match::contains);
  }
  expect_invalid(kH, "PRE order (e) before (f)",
                 run(Graph{3, {Edge{0, 1, 2000000000}, Edge{0, 0, 1}}}, ok),
                 "run_sb_gpu_fp32: total_weight: edge 1", Match::prefix);
  // (g)
  const SbParams automatic = params(3, 50, 0.5f);
  expect_invalid(kH, "PRE (g) auto_c0 n 1", run(Graph{1, {}}, automatic),
                 "run_sb_gpu_fp32: auto_c0: n = 1: at least 2 spins are needed");
  expect_invalid(kH, "PRE (g) auto_c0 zero variance", run(two_nodes(1), automatic),
                 "run_sb_gpu_fp32: auto_c0: the variance of the off-diagonal couplings is not "
                 "positive",
                 Match::prefix);
  expect_invalid(kH, "PRE order (f) before (g)",
                 run(Graph{2, {Edge{0, 1, kWeight24 + 1}}}, automatic),
                 g_variant == 0 ? "run_sb_gpu_fp32: L = " : "weights must fit in INT8",
                 g_variant == 0 ? Match::prefix : Match::contains);
  // (h) without a GPU; with an explicit c0, n = 1 passes (g).
  if (!has_gpu) {
    expect_invalid(kH, "PRE (h) no CUDA device", run(four, ok), "no CUDA device", Match::contains);
    expect_invalid(kH, "PRE order (g) passes with c0 > 0", run(Graph{1, {}}, ok),
                   "run_sb_gpu_fp32: no CUDA device", Match::prefix);
  }
}

// --- T3 ----------------------------------------------------------------------------------------

template <class T>
std::vector<T> to_host(const DeviceBuffer<T>& device) {
  std::vector<T> host(device.size());
  if (!host.empty()) {
    SBMC_CUDA_CHECK(cudaMemcpy(host.data(), device.data(), device.bytes(), cudaMemcpyDeviceToHost));
  }
  return host;
}

// Random signs, column-major n_pad x R: +-1 for i < n from the top bit of a word, 0 in the padding.
std::vector<float> random_signs(std::int64_t n, std::int64_t n_pad, int replicas) {
  std::vector<float> s(static_cast<std::size_t>(n_pad * replicas), 0.0f);
  for (int r = 0; r < replicas; ++r) {
    for (std::int64_t i = 0; i < n; ++i) {
      const std::uint32_t word =
          sbmc::stream_word(kSignSeed, sbmc::RngDomain::couplings, static_cast<std::uint32_t>(r),
                            static_cast<std::uint64_t>(i));
      s[static_cast<std::size_t>(i + r * n_pad)] = (word >> 31) != 0 ? -1.0f : 1.0f;
    }
  }
  return s;
}

// field_fp32 against the naive product in int64 with the INT8 J of the host (n_pad x n_pad).
void check_field(const std::string& name, const std::vector<std::int8_t>& j_host,
                 const DeviceBuffer<float>& j, std::int64_t n, std::int64_t n_pad, int replicas) {
  const std::vector<float> signs = random_signs(n, n_pad, replicas);
  const auto count = static_cast<std::size_t>(n_pad * replicas);
  DeviceBuffer<float> s(count);
  DeviceBuffer<float> f(count);
  sbmc::gpu::copy_to_device(s, std::span<const float>(signs));
  SBMC_CUDA_CHECK(cudaMemset(f.data(), 0xFF, f.bytes()));  // NaN: an element not written fails
  const sbmc::gpu::CublasHandle handle;
  SBMC_CUBLAS_CHECK(cublasSetMathMode(handle.get(), CUBLAS_DEFAULT_MATH));
  SBMC_CUBLAS_CHECK(cublasSetPointerMode(handle.get(), CUBLAS_POINTER_MODE_HOST));
  sbmc::gpu::field_fp32(handle.get(), j.data(), s.data(), f.data(), n_pad, replicas);
  SBMC_CUDA_CHECK(cudaDeviceSynchronize());
  const std::vector<float> host = to_host(f);
  std::int64_t wrong = 0;
  std::int64_t padding_wrong = 0;
  std::string first;
  for (int r = 0; r < replicas; ++r) {
    const float* const column = signs.data() + static_cast<std::size_t>(r) * n_pad;
    for (std::int64_t i = 0; i < n_pad; ++i) {
      const std::int8_t* const row = j_host.data() + i * n_pad;
      std::int64_t expected = 0;
      for (std::int64_t c = 0; c < n_pad; ++c) {
        expected += std::int64_t{row[c]} * static_cast<std::int64_t>(column[c]);
      }
      const float value = host[static_cast<std::size_t>(i + r * n_pad)];
      if (static_cast<double>(value) != static_cast<double>(expected)) {
        if (wrong++ == 0) {
          first = "F(" + std::to_string(i) + ", " + std::to_string(r) +
                  ") = " + std::to_string(value) + " instead of " + std::to_string(expected);
        }
      }
      if (i >= n && value != 0.0f) {
        ++padding_wrong;
      }
    }
  }
  report(kT3, name + " R=" + std::to_string(replicas), wrong == 0 && padding_wrong == 0,
         std::to_string(n_pad * replicas) + " elements" +
             (wrong == 0 ? ", exact" : ", " + std::to_string(wrong) + " wrong, first " + first) +
             (padding_wrong == 0 ? ", padding rows 0" : ", padding rows not 0"));
}

void t3_graph(std::int64_t n) {
  const Graph g = random_pm1_graph(n);
  const std::int64_t n_pad = sbmc::gpu::sb_fp32_padded(n);
  std::vector<std::int8_t> j_host(static_cast<std::size_t>(n_pad * n_pad));
  sbmc::dense_rows_int8(g, 0, n_pad, n_pad, j_host);
  const DeviceBuffer<float> j = sbmc::gpu::upload_dense_j_fp32(g, n_pad);
  const std::string name = "random n=" + std::to_string(n) +
                           " edges=" + std::to_string(g.edges.size()) +
                           " N_pad=" + std::to_string(n_pad);
  for (const int replicas : kReplicas) {
    guarded(kT3, name + " R=" + std::to_string(replicas),
            [&] { check_field(name, j_host, j, n, n_pad, replicas); });
  }
}

// DenseSpinGlass{1031, 3}: J from its INT8 rows and J generated in panels, both equal to the INT8
// matrix, then the field with R 33.
void t3_dense() {
  const DenseSpinGlass dense{1031, 3};
  const std::int64_t n = dense.n;
  const std::int64_t n_pad = sbmc::gpu::sb_fp32_padded(n);
  std::vector<std::int8_t> j_host(static_cast<std::size_t>(n_pad * n_pad));
  sbmc::dense_rows_int8(dense, 0, n_pad, n_pad, j_host);
  const std::vector<std::int8_t> rows(j_host.begin(), j_host.begin() + n * n_pad);
  const DeviceBuffer<float> from_rows = sbmc::gpu::upload_dense_j_fp32(dense, n_pad, rows);
  const DeviceBuffer<float> from_panels = sbmc::gpu::upload_dense_j_fp32(dense, n_pad);
  std::vector<float> expected(j_host.size());
  for (std::size_t k = 0; k < j_host.size(); ++k) {
    expected[k] = static_cast<float>(j_host[k]);
  }
  report(kT3, "upload dense_1031_3 from INT8 rows", same_bits(to_host(from_rows), expected),
         "N_pad 1152, bit for bit");
  report(kT3, "upload dense_1031_3 in panels", same_bits(to_host(from_panels), expected),
         "N_pad 1152, bit for bit");
  check_field("dense_1031_3", j_host, from_rows, n, n_pad, 33);
}

// --- T7 and INV ----------------------------------------------------------------------------------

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

std::string outline(const SbResult& r) {
  std::int64_t best = std::numeric_limits<std::int64_t>::min();
  for (const sbmc::SbReplicaResult& x : r.per_replica) {
    best = std::max(best, x.best_cut);
  }
  return "R " + std::to_string(r.replicas) + ", M " + std::to_string(r.steps) + ", c0 " +
         std::to_string(r.c0) + ", max best_cut " + std::to_string(best) + ", threads " +
         std::to_string(r.threads);
}

struct RunCase {
  std::string name;
  Instance inst;
  SbParams p;
  int trace_steps = 0;
  bool keep_final_state = true;
};

void t7_case(const RunCase& c) {
  guarded(kT7, c.name, [&] {
    const SbResult reference = sbmc::run_sb_sequential(c.inst, c.p, c.trace_steps);
    SbGpuOptions options;
    options.keep_final_state = c.keep_final_state;
    const SbResult gpu = sbmc::gpu::run_sb_gpu_fp32(c.inst, c.p, options, c.trace_steps);
    const std::string d = first_difference(reference, gpu, c.keep_final_state);
    report(kT7, c.name, d.empty(),
           d.empty() ? outline(gpu) + ", trace " + std::to_string(c.trace_steps) +
                           (c.keep_final_state ? "" : ", final state not kept")
                     : "first difference: " + d);
  });
}

void part_t7() {
  const Graph four = rudy("four_nodes.rudy");
  const Graph g1 = gset_g1();
  const RunCase cases[] = {
      {"four_nodes R=3 M=50 trace=50", four, params(3, 50, 0.5f, 0.3f), 50},
      {"four_nodes R=1 M=1", four, params(1, 1, 0.5f, 0.3f), 0},
      {"torus_4x6_pm1 R=33 M=200 trace=20", rudy("torus_4x6_pm1.rudy"), params(33, 200, 0.5f), 20},
      {"sparse_24_unit R=32 M=300", rudy("sparse_24_unit.rudy"), params(32, 300, 0.5f), 0},
      {"weighted_isolated_13_reduced R=1 M=100", weighted_isolated_13_reduced(),
       params(1, 100, 0.5f), 0},
      {"G1 R=33 M=300 first_replica=7 trace=5", g1, params(33, 300, 0.5f, 0.0f, 7), 5},
      {"dense_1031_3 R=1 M=100 trace=10", DenseSpinGlass{1031, 3}, params(1, 100, 1.25f), 10},
      {"dense_1031_3 R=32 M=100 trace=10", DenseSpinGlass{1031, 3}, params(32, 100, 1.25f), 10},
      {"dense_1031_3 R=33 M=100 trace=10", DenseSpinGlass{1031, 3}, params(33, 100, 1.25f), 10},
      {"dense_2000_1 R=3 M=50", DenseSpinGlass{2000, 1}, params(3, 50, 1.25f), 0},
      {"two_nodes w=2^24 R=2 M=10 c0=2^-24", two_nodes(kWeight24), params(2, 10, 0.5f, 0x1p-24f),
       0},
      {"G1 R=33 M=300 first_replica=7 trace=5 keep_final_state=false", g1,
       params(33, 300, 0.5f, 0.0f, 7), 5, false},
  };
  for (const RunCase& c : cases) {
    t7_case(c);
  }
  // weighted_isolated_13 itself has L = 4294969294 > 2^24: rejected by (f) (deviation of F09-R1);
  // weighted_isolated_13_reduced above keeps its edges, signs and isolated nodes with L < 2^24.
  expect_invalid(
      kT7, "weighted_isolated_13 R=1 M=100 rejected (L > 2^24)",
      [] {
        (void)sbmc::gpu::run_sb_gpu_fp32(rudy("weighted_isolated_13.rudy"), params(1, 100, 0.5f));
      },
      "run_sb_gpu_fp32: L = max_i sum_j |J_ij| = 4294969294 exceeds 2^24", Match::prefix);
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
    const SbResult whole = run_gpu(inst, all, {}, trace_steps);
    const auto n = static_cast<std::size_t>(whole.n);
    const auto ur = static_cast<std::size_t>(whole.replicas);
    std::string d;
    std::size_t offset = 0;
    for (const auto& [first, count] : parts) {
      SbParams p = base;
      p.first_replica = first;
      p.replicas = count;
      const SbResult piece = run_gpu(inst, p, {}, trace_steps);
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
    std::string layout;
    for (const auto& [first, count] : parts) {
      layout += (layout.empty() ? "" : " + ") + std::string("(") + std::to_string(first) + ", " +
                std::to_string(count) + ")";
    }
    report(kInv, "SPLIT " + name, d.empty(),
           (d.empty() ? "" : "first difference: " + d + "; ") + "R " +
               std::to_string(all.replicas) + " against " + layout);
  });
}

void part_inv() {
  using sbmc::gpu::run_sb_gpu_fp32;
  const Graph g1 = gset_g1();
  split_case("G1 R=33 first_replica=7 M=100 trace=5", g1, params(33, 100, 0.5f), 5,
             {{7, 16}, {23, 17}});
  split_case("dense_1031_3 R=33 M=100 trace=10", DenseSpinGlass{1031, 3}, params(33, 100, 1.25f),
             10, {{0, 1}, {1, 32}});

  expect_invalid(
      kInv, "L two_nodes w=2^24+1",
      [] { (void)run_sb_gpu_fp32(two_nodes(kWeight24 + 1), params(2, 10, 0.5f, 0.1f)); },
      "run_sb_gpu_fp32: L = max_i sum_j |J_ij| = 16777217 exceeds 2^24: the FP32 "
      "product would not be exact");

  guarded(kInv, "MEMORY dense_1024_1 R=2^30", [] {
    int before_device = -1;
    SBMC_CUDA_CHECK(cudaGetDevice(&before_device));
    std::size_t free_before = 0;
    std::size_t total = 0;
    SBMC_CUDA_CHECK(cudaMemGetInfo(&free_before, &total));
    const auto started = std::chrono::steady_clock::now();
    const std::string message = invalid_message(
        [] { (void)run_sb_gpu_fp32(DenseSpinGlass{1024, 1}, params(1 << 30, 10, 1.25f)); });
    const double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    std::size_t free_after = 0;
    SBMC_CUDA_CHECK(cudaMemGetInfo(&free_after, &total));
    int after_device = -1;
    SBMC_CUDA_CHECK(cudaGetDevice(&after_device));
    const bool text = message.rfind("run_sb_gpu_fp32: the run needs ", 0) == 0 &&
                      message.find(" MiB are free") != std::string::npos;
    // 64 MiB of tolerance: other processes may allocate on the device meanwhile (WDDM); the run
    // would need about 21 TiB, and an attempt would end in a GpuError, not an InvalidArgument.
    const bool no_allocation = free_after + (std::size_t{64} << 20) >= free_before;
    report(kInv, "MEMORY dense_1024_1 R=2^30",
           text && no_allocation && seconds < 5.0 && after_device == before_device,
           message.substr(0, 120) + "; free before " + std::to_string(free_before >> 20) +
               " MiB, after " + std::to_string(free_after >> 20) + " MiB; " +
               std::to_string(seconds) + " s");
  });

  const int devices = sbmc::gpu_device_count();
  expect_invalid(
      kInv, "DEVICE device = count",
      [devices] {
        (void)run_sb_gpu_fp32(rudy("four_nodes.rudy"), params(1, 10, 0.5f, 0.3f),
                              SbGpuOptions{devices, 0, true});
      },
      "run_sb_gpu_fp32: device = " + std::to_string(devices) + " is outside [0, " +
          std::to_string(devices) + "), the CUDA devices of the machine");

  guarded(kInv, "CHECK_THREADS G1 R=33 M=100", [&] {
    const SbParams p = params(33, 100, 0.5f);
    const SbResult one =
        run_sb_gpu_fp32(g1, p, SbGpuOptions{0, 1, true, 8, nullptr, SbGpuCheck::host}, 3);
    const SbResult three =
        run_sb_gpu_fp32(g1, p, SbGpuOptions{0, 3, true, 8, nullptr, SbGpuCheck::host}, 3);
    const std::string d = first_difference(one, three);
    const auto device_one = run_sb_gpu_fp32(g1, p, SbGpuOptions{0, 1, true}, 3);
    const auto device_three = run_sb_gpu_fp32(g1, p, SbGpuOptions{0, 3, true}, 3);
    std::vector<std::int64_t> cuts;
    for (const auto& rep : one.per_replica) {
      cuts.push_back(rep.best_cut);
    }
    const auto count = sbmc::gpu::detail::host_check_replicas(cuts).size();
    report(kInv, "CHECK_THREADS device G1 R=33 M=100",
           first_difference(one, device_one).empty() &&
               first_difference(three, device_three).empty() && device_one.threads == 1 &&
               device_three.threads == static_cast<int>(count));
    report(kInv, "CHECK_THREADS G1 R=33 M=100", d.empty() && one.threads == 1 && three.threads == 3,
           "threads " + std::to_string(one.threads) + " and " + std::to_string(three.threads) +
               (d.empty() ? ", same results" : ", first difference: " + d));
  });

  guarded(kInv, "REPORT G1", [&] {
    sbmc::gpu::SbGpuReport r;
    const auto p = params(33, 10, 0.5f);
    const auto a = run_sb_gpu_fp32(g1, p, SbGpuOptions{0, 1, true, 1, &r}, 3);
    const auto b = run_sb_gpu_fp32(g1, p, SbGpuOptions{0, 1, true, 8}, 3);
    report(kInv, "REPORT G1",
           r.product == "sgemm_fp32" && r.algorithm == "NN" && r.candidates == 1 && r.chosen == 0 &&
               r.tuning_ms == 0 && first_difference(a, b).empty());
  });

  guarded(kInv, "KEEP_FINAL_STATE G1 R=33 M=50", [&] {
    const SbParams p = params(33, 50, 0.5f, 0.0f, 7);
    const SbResult kept = run_sb_gpu_fp32(g1, p, {}, 5);
    const SbResult dropped = run_sb_gpu_fp32(g1, p, SbGpuOptions{0, 0, false}, 5);
    const std::string d = first_difference(kept, dropped, false);
    report(kInv, "KEEP_FINAL_STATE G1 R=33 M=50", d.empty() && kept.final_x.size() == 33 * 800,
           d.empty() ? "final_x and final_y empty, the rest equal" : "first difference: " + d);
  });

  guarded(kInv, "TIMES G1 R=33 M=100", [&] {
    int before_device = -1;
    SBMC_CUDA_CHECK(cudaGetDevice(&before_device));
    const auto started = std::chrono::steady_clock::now();
    const SbResult r = run_sb_gpu_fp32(g1, params(33, 100, 0.5f));
    const double outside =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started)
            .count();
    int after_device = -1;
    SBMC_CUDA_CHECK(cudaGetDevice(&after_device));
    const sbmc::SolveTimes& t = r.times;
    const bool finite = std::isfinite(t.prep_ms) && std::isfinite(t.run_ms) &&
                        std::isfinite(t.check_ms) && t.prep_ms >= 0.0 && t.run_ms >= 0.0 &&
                        t.check_ms >= 0.0;
    report(kInv, "TIMES G1 R=33 M=100",
           finite && t.prep_ms + t.run_ms + t.check_ms <= outside && after_device == before_device,
           "prep " + std::to_string(t.prep_ms) + " ms, run " + std::to_string(t.run_ms) +
               " ms, check " + std::to_string(t.check_ms) + " ms, outside " +
               std::to_string(outside) + " ms; device restored");
  });
}

// --- G2 tests -------------------------------------------------------------------------------

void part_h_int8() {
  using sbmc::gpu::sb_int8_device_bytes;
  // 1152^2 + 15 * 1152 * 33 + 29 * 33 + 4 * 100 + 96 MiB = 102561997.
  report(kH, "DEVICE_BYTES",
         sb_int8_device_bytes(1152, 33, 100) == 102561997 &&
             sb_int8_device_bytes(std::numeric_limits<std::int64_t>::max(), 1, 1) ==
                 std::numeric_limits<std::int64_t>::max());
  expect_invalid(
      kH, "DEVICE_BYTES_PRE n_pad", [] { (void)sb_int8_device_bytes(0, 1, 1); },
      "sb_int8_device_bytes: n_pad = 0 must be at least 1");
  expect_invalid(
      kH, "DEVICE_BYTES_PRE replicas", [] { (void)sb_int8_device_bytes(32, 0, 1); },
      "sb_int8_device_bytes: replicas = 0 must be at least 1");
  expect_invalid(
      kH, "DEVICE_BYTES_PRE steps", [] { (void)sb_int8_device_bytes(32, 1, 0); },
      "sb_int8_device_bytes: steps = 0 must be at least 1");
  // An odd INT32 field beyond 2^24 must not be rounded before the energy term.
  guarded(kH, "INT32 energy before float conversion", [] {
    sbmc::gpu::detail::SbInt8Device d;
    std::int8_t sign = 1, other = -1, best = 0;
    std::int32_t field = 16777217;
    unsigned char flag = 0;
    d.n = d.n_pad = d.replicas = 1;
    d.s[0] = &sign;
    d.s[1] = &other;
    d.f = &field;
    d.best = &best;
    d.flag = &flag;
    const auto energy_term =
        sbmc::gpu::detail::sb_fp32_step_thread<false>(d, 0, 0, 0, 0, 0.0f, 0.5f, 0.3f, 0.5f);
    report(kH, "INT32 energy before float conversion", energy_term == 16777217);
  });
  expect_invalid(
      kH, "UPLOAD_PRE weights", [] { (void)sbmc::gpu::upload_dense_j_int8(two_nodes(128), 32); },
      "upload_dense_j_int8: edge 0", Match::prefix);
}

Graph weighted_graph(std::int64_t n, bool complete) {
  Graph g;
  g.n = n;
  for (std::int64_t i = 0; i < n; ++i) {
    for (std::int64_t j = i + 1; j < n; ++j) {
      const auto word =
          sbmc::stream_word(kGraphSeed, sbmc::RngDomain::couplings, static_cast<std::uint32_t>(i),
                            static_cast<std::uint64_t>(j));
      if (complete || ((word >> 30) & 1u) != 0) {
        const int magnitude = complete ? 127 : 1 + static_cast<int>(word % 127);
        g.edges.push_back({static_cast<std::int32_t>(i), static_cast<std::int32_t>(j),
                           (word >> 31) != 0 ? -magnitude : magnitude});
      }
    }
  }
  return g;
}

void t3_int8(const std::string& name, const Instance& inst, const std::vector<int>& replicas) {
  const auto n = spins(inst);
  const auto np = sbmc::gpu::sb_fp32_padded(n);
  std::vector<std::int8_t> rows(static_cast<std::size_t>(np * np));
  sbmc::dense_rows_int8(inst, 0, np, np, rows);
  const auto dense = std::holds_alternative<DenseSpinGlass>(inst);
  const auto j = sbmc::gpu::upload_dense_j_int8(
      inst, np,
      dense ? std::span<const std::int8_t>(rows.data(), static_cast<std::size_t>(n * np))
            : std::span<const std::int8_t>{});
  report(kT3, name + " upload", to_host(j) == rows);
  for (int r : replicas) {
    guarded(kT3, name + " R=" + std::to_string(r), [&] {
      const auto fs = random_signs(n, np, r);
      const std::vector<std::int8_t> signs(fs.begin(), fs.end());
      DeviceBuffer<std::int8_t> s(signs.size());
      DeviceBuffer<std::int32_t> f(signs.size());
      DeviceBuffer<unsigned char> workspace(sbmc::gpu::kSbInt8WorkspaceBytes);
      sbmc::gpu::copy_to_device(s, std::span<const std::int8_t>(signs));
      const sbmc::gpu::CublasLtHandle handle;
      const sbmc::gpu::Stream stream;
      const sbmc::gpu::LtInt8Field field(handle.get(), np, r, 8);
      std::printf("INFO G2 %s R=%d candidates=%d\n", name.c_str(), r, field.candidates());
      std::vector<std::int64_t> expected(signs.size());
      for (int replica = 0; replica < r; ++replica) {
        for (std::int64_t i = 0; i < np; ++i) {
          std::int64_t sum = 0;
          for (std::int64_t k = 0; k < np; ++k) {
            sum += std::int64_t{rows[static_cast<std::size_t>(i * np + k)]} *
                   signs[static_cast<std::size_t>(replica * np + k)];
          }
          expected[static_cast<std::size_t>(replica * np + i)] = sum;
        }
      }
      for (int k = 0; k < field.candidates(); ++k) {
        // Poison every output, on the same stream ordering via device synchronization.
        SBMC_CUDA_CHECK(cudaMemset(f.data(), 0x7f, f.bytes()));
        SBMC_CUDA_CHECK(cudaDeviceSynchronize());
        field.run(k, j.data(), s.data(), f.data(), workspace.data(), stream.get());
        SBMC_CUDA_CHECK(cudaStreamSynchronize(stream.get()));
        const auto actual = to_host(f);
        std::size_t at = 0;
        while (at < actual.size() && actual[at] == expected[at]) {
          ++at;
        }
        report(kT3, name + " R=" + std::to_string(r) + " k=" + std::to_string(k),
               at == actual.size(),
               at == actual.size() ? field.description(k)
                                   : "first difference at " + std::to_string(at));
      }
    });
  }
}

void part_t7_int8() {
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
      {"weighted_300_R33", weighted_graph(300, false), params(33, 200, 0.5f)},
  };
  for (const auto& c : cases) {
    guarded(kStrict ? kT7 : kInv, c.name, [&] {
      SbGpuOptions options;
      options.keep_final_state = c.keep_final_state;
      const auto g2 = sbmc::gpu::run_sb_gpu_int8(c.inst, c.p, options, c.trace_steps);
      const auto fp32 = sbmc::gpu::run_sb_gpu_fp32(c.inst, c.p, options, c.trace_steps);
      const auto diff = first_difference(fp32, g2, c.keep_final_state);
      if (kStrict) {
        const auto reference = sbmc::run_sb_sequential(c.inst, c.p, c.trace_steps);
        const auto d = first_difference(reference, g2, c.keep_final_state);
        report(kT7, c.name + " C0", d.empty(), d);
        report(kT7, c.name + " G1_G2", diff.empty(), diff);
      } else {
        std::printf("INFO G1_G2_%s: %s\n", c.name.c_str(), diff.empty() ? "EQUAL" : "DIFFERENT");
      }
    });
  }
}

void part_inv_int8() {
  const Graph g1 = gset_g1();
  split_case("G1 R33", g1, params(33, 100, 0.5f), 5, {{7, 16}, {23, 17}});
  split_case("dense_1031 R33", DenseSpinGlass{1031, 3}, params(33, 100, 1.25f), 10,
             {{0, 1}, {1, 32}});
  for (const auto& inst : {Instance{g1}, Instance{DenseSpinGlass{1031, 3}}}) {
    guarded(kInv, "CANDIDATES n=" + std::to_string(spins(inst)), [&] {
      const auto p =
          std::holds_alternative<Graph>(inst) ? params(33, 100, 0.5f) : params(16, 100, 1.25f);
      sbmc::gpu::SbGpuReport r1, r8;
      const auto a = run_gpu(inst, p, SbGpuOptions{0, 1, true, 1, &r1}, 3);
      const auto b = run_gpu(inst, p, SbGpuOptions{0, 1, true, 8, &r8, SbGpuCheck::host}, 3);
      const auto c = run_gpu(inst, p, SbGpuOptions{0, 3, true, 8, nullptr, SbGpuCheck::host}, 3);
      const auto valid = [](const sbmc::gpu::SbGpuReport& r, int max) {
        return r.product == "lt_int8" && !r.algorithm.empty() && r.candidates >= 1 &&
               r.candidates <= max && r.chosen >= 0 && r.chosen < r.candidates &&
               std::isfinite(r.tuning_ms) && r.tuning_ms >= 0;
      };
      const auto d = first_difference(a, b);
      report(kInv, "CANDIDATES n=" + std::to_string(spins(inst)),
             d.empty() && a.threads == 1 && b.threads == 1 && valid(r1, 1) && valid(r8, 8), d);
      const auto thread_diff = first_difference(b, c);
      report(kInv, "CHECK_THREADS n=" + std::to_string(spins(inst)),
             thread_diff.empty() && b.threads == 1 && c.threads == 3, thread_diff);
      const auto device_one = run_gpu(inst, p, SbGpuOptions{0, 1, true, 8}, 3);
      const auto device_three = run_gpu(inst, p, SbGpuOptions{0, 3, true, 8}, 3);
      std::vector<std::int64_t> cuts;
      for (const auto& rep : c.per_replica) {
        cuts.push_back(rep.best_cut);
      }
      const auto count = sbmc::gpu::detail::host_check_replicas(cuts).size();
      report(kInv, "CHECK_THREADS device n=" + std::to_string(spins(inst)),
             first_difference(b, device_one).empty() && device_one.threads == 1 &&
                 first_difference(c, device_three).empty() &&
                 device_three.threads == static_cast<int>(count));
    });
  }
  expect_invalid(
      kInv, "weights",
      [] { (void)run_gpu(rudy("weighted_isolated_13.rudy"), params(1, 10, 0.5f)); },
      "weights must fit in INT8", Match::contains);
  guarded(kInv, "MEMORY", [] {
    int before = -1, after = -1;
    SBMC_CUDA_CHECK(cudaGetDevice(&before));
    std::size_t free_before = 0, free_after = 0, total = 0;
    SBMC_CUDA_CHECK(cudaMemGetInfo(&free_before, &total));
    const auto msg =
        invalid_message([] { (void)run_gpu(DenseSpinGlass{1024, 1}, params(1 << 30, 10, 1.25f)); });
    SBMC_CUDA_CHECK(cudaMemGetInfo(&free_after, &total));
    SBMC_CUDA_CHECK(cudaGetDevice(&after));
    report(kInv, "MEMORY",
           msg.rfind("run_sb_gpu_int8: the run needs ", 0) == 0 &&
               msg.find(" MiB are free") != std::string::npos && before == after &&
               free_after + (std::size_t{64} << 20) >= free_before,
           msg);
  });
  const int count = sbmc::gpu_device_count();
  expect_invalid(
      kInv, "DEVICE",
      [count] {
        (void)run_gpu(rudy("four_nodes.rudy"), params(1, 10, 0.5f, 0.3f), SbGpuOptions{count});
      },
      "is outside [0, ", Match::contains);
  guarded(kInv, "DEVICE_RESTORE", [count] {
    int before = -1, after = -1;
    SBMC_CUDA_CHECK(cudaGetDevice(&before));
    const auto r = run_gpu(rudy("four_nodes.rudy"), params(3, 10, 0.5f, 0.3f),
                           SbGpuOptions{count > 1 ? (before + 1) % count : before});
    SBMC_CUDA_CHECK(cudaGetDevice(&after));
    report(kInv, "DEVICE_RESTORE",
           before == after && r.times.prep_ms >= 0 && r.times.run_ms >= 0 && r.times.check_ms >= 0);
  });
}

void print_summary(const char* verdict) {
  std::printf("SB_GPU_SUMMARY:");
  for (int part = 0; part < 4; ++part) {
    std::printf(" %s=%d/%d", kPartNames[part], g_tally[0][part].passed + g_tally[1][part].passed,
                g_tally[0][part].total + g_tally[1][part].total);
  }
  for (int v = 0; v < 2; ++v) {
    for (int part = 0; part < 4; ++part) {
      std::printf(" G%d_%s=%d/%d", v + 1, kPartNames[part], g_tally[v][part].passed,
                  g_tally[v][part].total);
    }
  }
  std::printf("\n");
  std::printf("SB_GPU_VERDICT: %s\n", verdict);
}

// Exercise the actual SBMC_HD work without a GPU, including the second row chunk and padding.
template <class S, class F>
void check_work_host() {
  using namespace sbmc::gpu::detail;
  for (const int n : {1, 31, 33, 1031}) {
    for (const int replicas : {1, 3, 33}) {
      const auto pad = sbmc::gpu::sb_fp32_padded(n);
      const auto count = static_cast<std::size_t>(pad * replicas);
      std::vector<S> s0(count), s1(count);
      std::vector<F> field(count);
      std::vector<std::int8_t> best(count);
      SbDevice<S, F> d{};
      d.n = n;
      d.n_pad = pad;
      d.replicas = replicas;
      d.s[0] = s0.data();
      d.s[1] = s1.data();
      d.f = field.data();
      d.best = best.data();
      // Fixed pseudo-random data with integer fields, including negative values.
      std::uint32_t rng = 7169;
      auto next = [&] {
        rng = 1664525u * rng + 1013904223u;
        return rng;
      };
      for (int r = 0; r < replicas; ++r) {
        for (int i = 0; i < n; ++i) {
          const auto a = r * pad + i;
          best[a] = (next() >> 31) ? 1 : -1;
          field[a] = static_cast<F>(static_cast<int>(next() % 10001) - 5000);
          s0[a] = static_cast<S>(-best[a]);
          s1[a] = static_cast<S>(-best[a]);
        }
      }
      bool ok = true;
      for (int k = 0; k < 2; ++k) {
        for (int r = 0; r < replicas; ++r) {
          long long sum = 0, expected = 0;
          for (std::int64_t first = 0; first < n; first += kSbFp32RowsPerBlock) {
            for (int t = 0; t < kSbFp32Threads; ++t) {
              sb_fp32_check_load_thread(d, r, first, t, k);
              sum += sb_fp32_check_thread(d, r, first, t, k);
            }
          }
          for (std::int64_t i = 0; i < pad; ++i) {
            const auto a = r * pad + i;
            expected += static_cast<long long>(best[a]) * static_cast<long long>(field[a]);
            ok = ok && sb_fp32_signs(d, k)[a] == static_cast<S>(best[a]);
          }
          ok = ok && sum == expected;
        }
      }
      report(kH, "CHECK_WORK n=" + std::to_string(n) + " R=" + std::to_string(replicas), ok);
    }
  }
}

void check_helpers_host() {
  using namespace sbmc::gpu::detail;
  const auto select = [](std::vector<std::int64_t> cuts, std::vector<int> expected) {
    report(kH, "CHECK_SELECT R=" + std::to_string(cuts.size()),
           host_check_replicas(cuts) == expected);
  };
  select({5}, {0});
  select({1, 9, 3}, {0, 1, 2});
  select({7, 7, 3, 7}, {0, 3});
  select({1, 2}, {0, 1});
  std::vector<std::int64_t> cuts(1000, 1);
  cuts[0] = 9;
  select(cuts, {0, 999});
  report(kH, "CHECK_SELECT empty", !invalid_message([] { host_check_replicas({}); }).empty());
  std::vector<long long> a(8, -9), b(a);
  report(kH, "CHECK_ENERGY equal", first_energy_mismatch(a, b) == -1);
  b[3] = 1;
  b[7] = 2;
  report(kH, "CHECK_ENERGY first", first_energy_mismatch(a, b) == 3);
  report(kH, "CHECK_ENERGY R=1",
         first_energy_mismatch(std::span(a).first(1), std::span(b).first(1)) == -1);
  b[0] = 4;
  report(kH, "CHECK_ENERGY R=1 mismatch",
         first_energy_mismatch(std::span(a).first(1), std::span(b).first(1)) == 0);
  report(kH, "CHECK_ENERGY sizes",
         !invalid_message([&] { first_energy_mismatch(a, std::span(b).first(1)); }).empty());
  // Two coupled spins, four replicas. Flip one best sign in replica 2 and recompute J b.
  constexpr int pad = 32;
  std::vector<std::int8_t> best(pad * 4), signs(pad * 4);
  std::vector<std::int32_t> field(pad * 4);
  for (int r = 0; r < 4; ++r) {
    best[r * pad] = 1;
    best[r * pad + 1] = -1;
  }
  best[2 * pad + 1] = 1;
  SbInt8Device d{};
  d.n = 2;
  d.n_pad = pad;
  d.replicas = 4;
  d.best = best.data();
  d.s[0] = signs.data();
  d.f = field.data();
  std::vector<long long> recorded(4, -1), recomputed(4);
  for (int r = 0; r < 4; ++r) {
    for (int t = 0; t < kSbFp32Threads; ++t) {
      sb_fp32_check_load_thread(d, r, 0, t, 0);
    }
    field[r * pad] = -signs[r * pad + 1];
    field[r * pad + 1] = -signs[r * pad];
    long long sum = 0;
    for (int t = 0; t < kSbFp32Threads; ++t) {
      sum += sb_fp32_check_thread(d, r, 0, t, 0);
    }
    recomputed[r] = -sum / 2;
  }
  report(kH, "CHECK_ENERGY corrupt replica 2", first_energy_mismatch(recorded, recomputed) == 2);
}

void check_modes(bool int8) {
  const Instance instances[] = {rudy("four_nodes.rudy"), gset_g1(), DenseSpinGlass{1031, 3}};
  for (const auto& inst : instances) {
    for (const int r : {1, 33, 1024}) {
      const auto key = "CHECK_MODES n=" + std::to_string(spins(inst)) + " R=" + std::to_string(r);
      guarded(kInv, key, [&] {
        const auto p = params(r, 10, 0.5f);
        const auto run = int8 ? sbmc::gpu::run_sb_gpu_int8 : sbmc::gpu::run_sb_gpu_fp32;
        const auto a = run(inst, p, SbGpuOptions{0, 4, true, 8, nullptr, SbGpuCheck::host}, 3);
        const auto b = run(inst, p, SbGpuOptions{0, 4, true}, 3);
        std::vector<std::int64_t> cuts;
        for (const auto& rep : a.per_replica) {
          cuts.push_back(rep.best_cut);
        }
        const auto selected = sbmc::gpu::detail::host_check_replicas(cuts);
        const auto diff = first_difference(a, b);
        report(kInv, key,
               diff.empty() && a.threads == std::min(4, r) &&
                   b.threads == std::min(4, static_cast<int>(selected.size())),
               diff);
      });
    }
  }
}

}  // namespace

int main() {
  // Flush each test line when the laptop script pipes output to tee.
  std::setvbuf(stdout, nullptr, _IOLBF, 0);
  const int devices = sbmc::gpu_device_count();
  std::printf("test_sb_gpu: %s build, %d CUDA device(s)\n", kStrict ? "strict" : "production",
              devices);
  guarded(kH, "PART_H", [devices] {
    check_helpers_host();
    check_work_host<float, float>();
    part_h_dense_rows();
    part_h_dense_rows_preconditions();
    part_h_norm();
    part_h_device_bytes();
    part_h_preconditions(devices > 0);
  });
  g_variant = 1;
  guarded(kH, "PART_H", [devices] {
    check_helpers_host();
    check_work_host<std::int8_t, std::int32_t>();
    part_h_int8();
    part_h_preconditions(devices > 0);
  });
  g_variant = 0;
  if (devices == 0) {
    std::printf("skip_reason: no CUDA device (or no usable driver): only part H ran\n");
    print_summary(failures() == 0 ? "SKIP" : "FAIL");
    return failures() == 0 ? 77 : 1;
  }
  guarded(kInv, "GPU_PARTS", [] {
    SBMC_CUDA_CHECK(cudaSetDevice(0));
    SBMC_CUDA_CHECK(cudaFree(nullptr));  // the context, before the measures of free memory
    t3_graph(1000);
    t3_graph(1031);
    guarded(kT3, "dense_1031_3", t3_dense);
    if (kStrict) {
      part_t7();
    } else {
      std::printf("T7: SKIP (production build: T7 runs in the strict presets)\n");
    }
    part_inv();
    check_modes(false);
  });
  g_variant = 1;
  guarded(kInv, "GPU_PARTS", [] {
    t3_int8("random_1000", random_pm1_graph(1000), {1, 3, 16, 32, 33});
    t3_int8("random_1031", random_pm1_graph(1031), {1, 3, 16, 32, 33});
    t3_int8("complete_127", weighted_graph(1031, true), {33});
    t3_int8("dense_1031_3", DenseSpinGlass{1031, 3}, {33});
    part_t7_int8();
    part_inv_int8();
    check_modes(true);
  });
  const bool ok = failures() == 0;
  print_summary(ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
