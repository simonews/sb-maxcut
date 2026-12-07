// G3 (phase 13): run_sb_gpu_tile of sbmc/sb_gpu.hpp and the CUDA Tile product of
// src/gpu/sb_tile.hpp, the fused step (tile_fused = true) and variant (c), the Tile product with
// the update kernels of the engine (tile_fused = false). Seed 1 and the automatic c0 where a case
// does not say otherwise. "random" is random_pm1_graph(n) of test_sb_gpu (J in {-1, 0, +1},
// density about 50%); "weighted" is weighted_graph(300, false) of test_sb_gpu (|w| in [1, 127]).
//
// H, in every build and also without a GPU: the table of the configurations (11 entries, 0-2 the
// shapes of F13-R1; TM and TK divide 128, powers of two; the hints in their ranges; every name is
// the shape TMxTRxTK followed by w8, o<occupancy>, l<latency> and g<group> where the entry has
// them; unique names); the checks of the launches (sb_tile_check_launch, sb_tile_check_step), the
// grid (sb_tile_grid) and the order of the blocks (sb_tile_block: for every (X, T, G) of a small
// table, a last group shorter than G and T folded on z included, every pair (row tile, replica
// tile) is the image of exactly one linear index b < X T, the blocks b >= X T are invalid, G = 1 is
// the order of F13-R1 and a small grouped case has the documented order); the preconditions
// (a)-(h0) of run_sb_gpu_tile with their messages and order, also with tile_fused = false; without
// a GPU (h); G1, G2 and G4 ignore tile_fused and tile_config. Without the Tile kernels
// (SBMC_WITH_TILE not defined: the t4 presets) (h0) is the error of every valid run, then the test
// exits with 77; with a device of another compute capability (h1), then 77. With a device of
// compute capability 8.9 and the kernels: T3, product: launch_sb_tile_field against the naive int64
// product of the INT8 rows of dense_rows_int8, F poisoned with 0x7f before every run, every element
// equal, padding rows 0, the replica after the last one untouched (a buffer one column wider); with
// the configurations 0-2: random 1031, DenseSpinGlass{1031, 3} and G1 with R 1, 3, 63, 64, 65,
// 1031, and DenseSpinGlass{2000, 1} with R 1024 (a large case for memcheck); with the
// configurations 3-10 (F13-R5): random 1031 (N_pad 1152) with R 1 and 65 (not a multiple of TR).
// T3, fused step: launch_sb_tile_step, cur 0 and 1, on a random state (flags on
// the odd replicas, x partly beyond the walls) with sentinels in the padding rows and in a column
// after the last replica, against the step of the engine on the host (the exact field, then
// sb_fp32_step_thread<true> of sb_fp32.hpp): e_acc, best and the signs equal, x and y bit for bit
// in the strict presets, sentinels untouched in every preset; with the configurations 0-2 random
// 1031 with R 1, 3, 63, 64, 65 and G1 with R 1, 33; with the configurations 3-10 random 1031 with
// R 65 and G1 with R 33.
// T3, solver: G3 against run_sb_gpu_int8, every field but threads and times: a check in the strict
// presets, an "INFO G3 G2_EQUAL" line in the production presets (D5); variant (c) against G2: a
// check in every preset. Cases: those of the T7 of G2 in test_sb_gpu (four_nodes, torus_4x6_pm1,
// sparse_24_unit, G1 also with keep_final_state false, weighted 300, DenseSpinGlass{1031, 3} with
// R 1, 16, 32, 33, 65 and DenseSpinGlass{2000, 1}), and DenseSpinGlass{1031, 3} with R 1031, M 20.
// T7, strict presets only: G3 and (c) against run_sb_sequential on the same cases, bit for bit.
// EQ, every preset: every forced configuration against G2 (run_sb_gpu_int8), every field but
// threads and times, on G1 R 33 and DenseSpinGlass{1031, 3} R 65, with candidates 1 and chosen the
// forced index: (c) a check in every preset, G3 a check in the strict presets (bit for bit) and an
// "INFO G3 EQ_FORCED" line in the production presets.
// INV, every preset: the split of the replicas (G3 with shape 0 forced, so that the whole run and
// its parts use the same kernel also in the production presets); the report (an "INFO G3 CHOSEN"
// line per case); memory with R = 2^30 (InvalidArgument without allocating); an invalid device;
// check_threads 1 and 3; host against device check; device restored; the state after
// prepare_step (G3 with the automatic choice against G3 with the chosen shape forced).
// Lines "<PART> G3 <case>: PASS|FAIL (<detail>)" and "INFO G3 ..."; then
// "SB_TILE_SUMMARY: H=p/t T3=p/t T7=p/t EQ=p/t INV=p/t" and "SB_TILE_VERDICT: PASS|FAIL|SKIP".
// Exit status: 0 passed, 1 failed, 77 skipped after H (no CUDA device, no device of compute
// capability 8.9 or no Tile kernels in this build) with H passed.
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <functional>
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
#include "gpu/sb_tile.hpp"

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
using sbmc::gpu::kSbTileConfigCount;
using sbmc::gpu::kSbTileConfigs;
using sbmc::gpu::SbGpuCheck;
using sbmc::gpu::SbGpuOptions;
using sbmc::gpu::SbGpuReport;

constexpr bool kStrict = SBMC_STRICT_FP_BUILD != 0;
#ifdef SBMC_WITH_TILE
constexpr bool kWithTile = true;
#else
constexpr bool kWithTile = false;
#endif
constexpr const char* kRun = "run_sb_gpu_tile";
constexpr const char* kNoTile =
    "run_sb_gpu_tile: built without CUDA Tile kernels (sm_89 is not in CMAKE_CUDA_ARCHITECTURES)";

enum Part { kH = 0, kT3 = 1, kT7 = 2, kEq = 3, kInv = 4 };
const char* const kPartNames[] = {"H", "T3", "T7", "EQ", "INV"};

struct Tally {
  int passed = 0;
  int total = 0;
};
Tally g_tally[5];

void report(Part part, const std::string& key, bool ok, const std::string& detail = {}) {
  std::printf("%s G3 %s: %s%s%s\n", kPartNames[part], key.c_str(), ok ? "PASS" : "FAIL",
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

#ifdef SBMC_WITH_TILE
// The helpers of the GPU parts (built only with the Tile kernels).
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
#endif  // SBMC_WITH_TILE

SbGpuOptions tile_options(bool fused, int config = -1) {
  SbGpuOptions options;
  options.tile_fused = fused;
  options.tile_config = config;
  return options;
}

SbResult run_tile(const Instance& inst, const SbParams& p, const SbGpuOptions& options = {},
                  int trace_steps = 0) {
  return sbmc::gpu::run_sb_gpu_tile(inst, p, options, trace_steps);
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
  bool ok = true;
  std::string detail;
  for (int k = 0; k < kSbTileConfigCount; ++k) {
    const auto& c = kSbTileConfigs[k];
    const auto pow2 = [](int v) { return v > 0 && (v & (v - 1)) == 0; };
    std::string name =
        std::to_string(c.rows) + "x" + std::to_string(c.replicas) + "x" + std::to_string(c.depth);
    name += c.warps == 8 ? "w8" : "";
    name += c.occupancy > 0 ? "o" + std::to_string(c.occupancy) : "";
    name += c.latency > 0 ? "l" + std::to_string(c.latency) : "";
    name += c.group > 1 ? "g" + std::to_string(c.group) : "";
    const bool row_ok = pow2(c.rows) && pow2(c.replicas) && pow2(c.depth) && 128 % c.rows == 0 &&
                        128 % c.depth == 0 && c.occupancy >= 0 && c.occupancy <= 32 &&
                        (c.warps == 4 || c.warps == 8) && c.latency >= 0 && c.latency <= 10 &&
                        pow2(c.group) && name == c.name;
    for (int other = 0; other < k; ++other) {
      ok = ok && std::string(kSbTileConfigs[other].name) != c.name;
    }
    ok = ok && row_ok;
    detail += (detail.empty() ? "" : ", ") + std::string(c.name);
  }
  const bool f13r1 = std::string(kSbTileConfigs[0].name) == "64x64x32" &&
                     std::string(kSbTileConfigs[1].name) == "64x32x32" &&
                     std::string(kSbTileConfigs[2].name) == "32x32x32";
  report(kH, "SHAPES", ok && kSbTileConfigCount == 11 && f13r1,
         std::to_string(kSbTileConfigCount) + " configurations: " + detail);
}

// The order of the blocks: sb_tile_block on the grids of a small table.
void part_h_block_order() {
  using sbmc::gpu::detail::sb_tile_block;
  bool ok = true;
  std::string detail;
  struct Case {
    long long rows;
    long long tiles;
    int group;
  };
  // X row tiles, T replica tiles (70001 > 65535: folded on z), G (3 and 9 rows: a last group
  // shorter than G).
  const Case cases[] = {{1, 1, 1},     {3, 2, 2},   {7, 5, 1}, {7, 5, 2},
                        {7, 5, 8},     {9, 3, 4},   {9, 3, 8}, {9, 70001, 1},
                        {9, 70001, 8}, {16, 33, 8}, {3, 1, 8}, {1, 70001, 2}};
  for (const Case& c : cases) {
    const long long y = c.tiles < 65535 ? c.tiles : 65535;
    const long long z = (c.tiles + y - 1) / y;
    std::vector<unsigned char> seen(static_cast<std::size_t>(c.rows * c.tiles), 0);
    long long invalid = 0;
    bool case_ok = true;
    for (long long bz = 0; bz < z; ++bz) {
      for (long long by = 0; by < y; ++by) {
        for (long long bx = 0; bx < c.rows; ++bx) {
          const long long b = bx + c.rows * (by + y * bz);
          const auto m = sb_tile_block(b, c.rows, c.tiles, c.group);
          if (!m.valid) {
            ++invalid;
            case_ok = case_ok && b >= c.rows * c.tiles;
            continue;
          }
          case_ok = case_ok && m.row >= 0 && m.row < c.rows && m.tile >= 0 && m.tile < c.tiles;
          if (c.group == 1) {  // the order of F13-R1
            case_ok = case_ok && m.row == bx && m.tile == by + y * bz;
          }
          if (case_ok) {
            ++seen[static_cast<std::size_t>(m.row * c.tiles + m.tile)];
          }
        }
      }
    }
    case_ok = case_ok && invalid == c.rows * y * z - c.rows * c.tiles &&
              std::all_of(seen.begin(), seen.end(), [](unsigned char v) { return v == 1; });
    ok = ok && case_ok;
    if (!case_ok) {
      detail += " X=" + std::to_string(c.rows) + " T=" + std::to_string(c.tiles) +
                " G=" + std::to_string(c.group);
    }
  }
  // X 3, T 2, G 2: the group of rows 0-1, row fastest, then the group of row 2.
  const long long expected[6][2] = {{0, 0}, {1, 0}, {0, 1}, {1, 1}, {2, 0}, {2, 1}};
  for (long long b = 0; b < 6; ++b) {
    const auto m = sb_tile_block(b, 3, 2, 2);
    ok = ok && m.valid && m.row == expected[b][0] && m.tile == expected[b][1];
  }
  report(kH, "BLOCK_ORDER", ok,
         ok ? std::to_string(std::size(cases)) + " grids, every pair once" : "failed:" + detail);
}

void part_h_launch_checks() {
  using sbmc::gpu::detail::sb_tile_check_launch;
  using sbmc::gpu::detail::sb_tile_check_step;
  const std::string field = "launch_sb_tile_field: ";
  expect_invalid(
      kH, "LAUNCH_PRE config -1", [] { sb_tile_check_launch("launch_sb_tile_field", -1, 128, 1); },
      field + "config = -1 is outside [0, " + std::to_string(kSbTileConfigCount) + ")");
  expect_invalid(
      kH, "LAUNCH_PRE config K",
      [] { sb_tile_check_launch("launch_sb_tile_field", kSbTileConfigCount, 128, 1); },
      field + "config = " + std::to_string(kSbTileConfigCount) + " is outside [0, " +
          std::to_string(kSbTileConfigCount) + ")");
  expect_invalid(
      kH, "LAUNCH_PRE n_pad 100", [] { sb_tile_check_launch("launch_sb_tile_field", 0, 100, 1); },
      field + "n_pad = 100 must be a positive multiple of 128 not above 2147483647");
  expect_invalid(
      kH, "LAUNCH_PRE n_pad 0", [] { sb_tile_check_launch("launch_sb_tile_field", 0, 0, 1); },
      field + "n_pad = 0 must be a positive multiple of 128 not above 2147483647");
  expect_invalid(
      kH, "LAUNCH_PRE n_pad 2^31",
      [] { sb_tile_check_launch("launch_sb_tile_field", 0, std::int64_t{1} << 31, 1); },
      field + "n_pad = 2147483648 must be a positive multiple of 128 not above 2147483647");
  expect_invalid(
      kH, "LAUNCH_PRE replicas 0", [] { sb_tile_check_launch("launch_sb_tile_field", 0, 128, 0); },
      field + "replicas = 0 must be at least 1");
  guarded(kH, "LAUNCH_PRE valid", [] {
    sb_tile_check_launch("launch_sb_tile_field", kSbTileConfigCount - 1, 1152, 1031);
    report(kH, "LAUNCH_PRE valid", true, "config K - 1, n_pad 1152, R 1031");
  });
  sbmc::gpu::detail::SbInt8Device d;
  d.n = 0;
  d.n_pad = 128;
  d.replicas = 3;
  expect_invalid(
      kH, "LAUNCH_PRE step n 0", [&] { sb_tile_check_step(0, d); },
      "launch_sb_tile_step: n = 0 is outside [1, n_pad = 128]");
  d.n = 129;
  expect_invalid(
      kH, "LAUNCH_PRE step n 129", [&] { sb_tile_check_step(0, d); },
      "launch_sb_tile_step: n = 129 is outside [1, n_pad = 128]");
  d.n = 100;
  expect_invalid(
      kH, "LAUNCH_PRE step config", [&] { sb_tile_check_step(kSbTileConfigCount + 2, d); },
      "launch_sb_tile_step: config = " + std::to_string(kSbTileConfigCount + 2) +
          " is outside [0, " + std::to_string(kSbTileConfigCount) + ")");

  // The grid: row tiles on x, replica tiles on y and z (y at most 65535), T = ceil(R / TR).
  using sbmc::gpu::detail::sb_tile_grid;
  bool ok = true;
  std::string detail;
  for (int k = 0; k < kSbTileConfigCount; ++k) {
    const auto& c = kSbTileConfigs[k];
    for (const int r : {1, c.replicas, c.replicas + 1, 65535 * c.replicas + 1}) {
      const auto g = sb_tile_grid(k, 1152, r);
      const std::int64_t tiles = (std::int64_t{r} + c.replicas - 1) / c.replicas;
      ok = ok && g.x == static_cast<unsigned>(1152 / c.rows) && g.replica_tiles == tiles &&
           g.y >= 1 && g.y <= 65535 && std::int64_t{g.y} * g.z >= tiles &&
           std::int64_t{g.y} * (g.z - 1) < tiles;
    }
    const auto big = sb_tile_grid(k, 1152, 65535 * c.replicas + 1);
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
      kH, "PRE " + key, [&] { (void)run_tile(inst, p, {}, trace_steps); },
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
    return [inst, p, options] { (void)sbmc::gpu::run_sb_gpu_tile(inst, p, options); };
  };
  const std::string prefix = std::string(kRun) + ": ";
  const int k_max = kSbTileConfigCount - 1;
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
  o = tile_options(true, -2);
  expect_invalid(kH, "PRE (c) tile_config -2", run(four, ok, o),
                 prefix + "tile_config = -2" + range);
  o = tile_options(true, kSbTileConfigCount);
  expect_invalid(kH, "PRE (c) tile_config K", run(four, ok, o),
                 prefix + "tile_config = " + std::to_string(kSbTileConfigCount) + range);
  o = tile_options(false, kSbTileConfigCount);
  expect_invalid(kH, "PRE (c) tile_config K with tile_fused false", run(four, ok, o),
                 prefix + "tile_config = " + std::to_string(kSbTileConfigCount) + range);
  o = tile_options(true, kSbTileConfigCount);
  o.lt_candidates = 9;
  expect_invalid(kH, "PRE order lt_candidates before tile_config", run(four, ok, o),
                 prefix + "lt_candidates = 9 is outside [1, 8]");
  o = tile_options(true, -2);
  expect_invalid(kH, "PRE order (b) before (c)", run(four, ballistic, o),
                 prefix + "only dSB (bSB on the GPU: phase 18)");
  // (d), (e).
  expect_invalid(kH, "PRE (d) dense 32769", run(DenseSpinGlass{32769, 1}, ok),
                 prefix + "n = 32769: the final check", Match::prefix);
  o = tile_options(true, kSbTileConfigCount);
  expect_invalid(kH, "PRE order (c) before (d)", run(DenseSpinGlass{32769, 1}, ok, o),
                 prefix + "tile_config = " + std::to_string(kSbTileConfigCount) + range);
  expect_invalid(
      kH, "PRE (e) invalid edge", run(Graph{3, {Edge{1, 1, 1}}}, ok),
      prefix + "total_weight: edge 0 (u = 1, v = 1, w = 1): expected 0 <= u < v < n = 3");
  // (f): the weights of G2.
  expect_invalid(kH, "PRE (f) weight 128", run(two_nodes(128), ok),
                 prefix + "edge 0 (u = 0, v = 1, w = 128): weights must fit in INT8 (|w| <= 127)");
  expect_invalid(kH, "PRE (f) weight -128 with tile_fused false",
                 run(two_nodes(-128), ok, tile_options(false)),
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
  // (h0), (h).
  if (!kWithTile) {
    expect_invalid(kH, "PRE (h0) no Tile kernels", run(four, ok), kNoTile);
    expect_invalid(kH, "PRE (h0) no Tile kernels with tile_fused false",
                   run(four, ok, tile_options(false, 1)), kNoTile);
    expect_invalid(kH, "PRE order (g) before (h0)", run(Graph{1, {}}, automatic),
                   prefix + "auto_c0: n = 1: at least 2 spins are needed");
    SbGpuOptions far;
    far.device = 1000;
    expect_invalid(kH, "PRE order (h0) before (h)", run(four, ok, far), kNoTile);
  } else if (devices == 0) {
    expect_invalid(kH, "PRE (h) no CUDA device", run(four, ok), "no CUDA device", Match::contains);
    expect_invalid(kH, "PRE (h) no CUDA device with tile_fused false",
                   run(four, ok, tile_options(false)), prefix + "no CUDA device", Match::prefix);
  } else {
    SbGpuOptions far;
    far.device = devices;
    expect_invalid(kH, "PRE (h) device out of range", run(four, ok, far),
                   prefix + "device = " + std::to_string(devices) + " is outside [0, " +
                       std::to_string(devices) + "), the CUDA devices of the machine");
  }
  // G1, G2 and G4 ignore the tile options.
  guarded(kH, "G1_G2_G4 ignore tile options", [&] {
    SbGpuOptions bad = tile_options(false, 17);
    bool ok_all = true;
    std::string detail;
    for (const auto solver :
         {sbmc::gpu::run_sb_gpu_fp32, sbmc::gpu::run_sb_gpu_int8, sbmc::gpu::run_sb_gpu_bits}) {
      const std::string message = invalid_message([&] { (void)solver(four, ok, bad, 0); });
      const bool passed = message.empty() || message.find("no CUDA device") != std::string::npos;
      ok_all = ok_all && passed;
      detail += (detail.empty() ? "" : "; ") + (message.empty() ? std::string("ran") : message);
    }
    report(kH, "G1_G2_G4 ignore tile options", ok_all, detail.substr(0, 150));
  });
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

#ifdef SBMC_WITH_TILE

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

// "" when f (R + 1 columns) equals the reference on the R columns, with padding rows 0, and the
// last column is still poisoned.
std::string field_difference(const std::vector<std::int32_t>& f,
                             const std::vector<std::int64_t>& expected, std::int64_t n,
                             std::int64_t n_pad) {
  if (f.size() != expected.size() + static_cast<std::size_t>(n_pad)) {
    return "sizes";
  }
  for (std::size_t k = 0; k < expected.size(); ++k) {
    const std::int64_t i = static_cast<std::int64_t>(k) % n_pad;
    if (f[k] != expected[k] || (i >= n && f[k] != 0)) {
      return "F(" + std::to_string(i) + ", " +
             std::to_string(static_cast<std::int64_t>(k) / n_pad) + ") = " + std::to_string(f[k]) +
             " instead of " + std::to_string(expected[k]);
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

// The configurations 0-2 (the shapes of F13-R1, all the cases) and 3-10 (F13-R5, the light cases).
std::vector<int> configs_f13r1() {
  return {0, 1, 2};
}

std::vector<int> configs_f13r5() {
  std::vector<int> configs;
  for (int k = 3; k < kSbTileConfigCount; ++k) {
    configs.push_back(k);
  }
  return configs;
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
        sbmc::gpu::detail::launch_sb_tile_field(config, j.data(), s_device.data(), f_device.data(),
                                                n_pad, r, stream.get());
        SBMC_CUDA_CHECK(cudaStreamSynchronize(stream.get()));
        const std::string d = field_difference(to_host(f_device), expected, n, n_pad);
        report(kT3, key + " " + kSbTileConfigs[config].name, d.empty(),
               d.empty() ? std::to_string(n_pad * r) + " elements exact, padding 0, R + 1 untouched"
                         : d);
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

// The expected state after one step of the engine on s[cur]: the exact field of the INT8 rows, then
// the per-thread work of the step kernel of sb_fp32.cu (sb_fp32_step_thread<true>) on the host for
// every chunk and thread; nothing else changes.
HostStep expected_step(const HostStep& before, const std::vector<std::int8_t>& rows, std::int64_t n,
                       std::int64_t n_pad, int replicas, int cur, float pm, float dt, float c0,
                       float dt_a0) {
  HostStep h = before;
  std::vector<std::int32_t> f(static_cast<std::size_t>(n_pad * (replicas + 1)), 0);
  for (int r = 0; r < replicas; ++r) {
    for (std::int64_t i = 0; i < n_pad; ++i) {
      std::int64_t sum = 0;
      for (std::int64_t k = 0; k < n; ++k) {  // the columns >= n of J are 0
        sum += std::int64_t{rows[static_cast<std::size_t>(i * n_pad + k)]} *
               h.s[cur][static_cast<std::size_t>(k + r * n_pad)];
      }
      f[static_cast<std::size_t>(i + r * n_pad)] = static_cast<std::int32_t>(sum);
    }
  }
  sbmc::gpu::detail::SbInt8Device d;
  d.n = n;
  d.n_pad = n_pad;
  d.replicas = replicas;
  d.x = h.x.data();
  d.y = h.y.data();
  d.s[0] = h.s[0].data();
  d.s[1] = h.s[1].data();
  d.f = f.data();
  d.best = h.best.data();
  d.e_acc = h.e_acc.data();
  d.flag = h.flag.data();
  using sbmc::gpu::detail::kSbFp32RowsPerBlock;
  using sbmc::gpu::detail::kSbFp32Threads;
  for (int r = 0; r < replicas; ++r) {
    for (std::int64_t first = 0; first < n; first += kSbFp32RowsPerBlock) {
      long long total = 0;
      for (int thread = 0; thread < kSbFp32Threads; ++thread) {
        total += sbmc::gpu::detail::sb_fp32_step_thread<true>(d, r, first, thread, cur, pm, dt, c0,
                                                              dt_a0);
      }
      h.e_acc[static_cast<std::size_t>(r)] += total;
    }
  }
  return h;
}

// "" when the device state equals the expected one: the integers (e_acc, best, both sign buffers)
// always, x and y bit for bit in the strict presets; in every preset the padding rows and the
// column after the last replica keep their sentinels.
std::string step_difference(const HostStep& expected, const HostStep& actual, std::int64_t n,
                            std::int64_t n_pad, int replicas) {
  for (std::size_t r = 0; r < expected.e_acc.size(); ++r) {
    if (expected.e_acc[r] != actual.e_acc[r]) {
      return "e_acc[" + std::to_string(r) + "] = " + std::to_string(actual.e_acc[r]) +
             " instead of " + std::to_string(expected.e_acc[r]);
    }
  }
  if (actual.flag != expected.flag) {
    return "flag written";
  }
  for (std::size_t at = 0; at < expected.x.size(); ++at) {
    const std::int64_t i = static_cast<std::int64_t>(at) % n_pad;
    const std::int64_t r = static_cast<std::int64_t>(at) / n_pad;
    const bool outside = i >= n || r >= replicas;
    const std::string where = "(" + std::to_string(i) + ", " + std::to_string(r) + ")";
    for (int k = 0; k < 2; ++k) {
      if (expected.s[k][at] != actual.s[k][at]) {
        return "s[" + std::to_string(k) + "]" + where + " = " + std::to_string(actual.s[k][at]);
      }
    }
    if (expected.best[at] != actual.best[at]) {
      return "best" + where + " = " + std::to_string(actual.best[at]);
    }
    if ((outside || kStrict) && (bits(expected.x[at]) != bits(actual.x[at]) ||
                                 bits(expected.y[at]) != bits(actual.y[at]))) {
      return std::string(outside ? "padding or column R of " : "") + "x or y" + where;
    }
  }
  return {};
}

void t3_step(const std::string& name, const Instance& inst, const std::vector<int>& replicas,
             const std::vector<int>& configs) {
  const std::int64_t n = spins(inst);
  const std::int64_t n_pad = sbmc::gpu::sb_fp32_padded(n);
  std::vector<std::int8_t> rows(static_cast<std::size_t>(n_pad * n_pad));
  sbmc::dense_rows_int8(inst, 0, n_pad, n_pad, rows);
  const auto j = sbmc::gpu::upload_dense_j_int8(inst, n_pad);
  const sbmc::gpu::Stream stream;
  const float pm = 0.37f;
  const float dt = 0.5f;
  const float c0 = 0.0625f;
  const float dt_a0 = 0.5f;
  for (const int r : replicas) {
    for (const int cur : {0, 1}) {
      const std::string key =
          "step " + name + " R=" + std::to_string(r) + " cur=" + std::to_string(cur);
      guarded(kT3, key, [&] {
        const HostStep before = make_step_state(n, n_pad, r);
        const HostStep expected = expected_step(before, rows, n, n_pad, r, cur, pm, dt, c0, dt_a0);
        for (const int config : configs) {
          DeviceBuffer<float> x(before.x.size()), y(before.y.size());
          DeviceBuffer<std::int8_t> s0(before.s[0].size()), s1(before.s[1].size());
          DeviceBuffer<std::int8_t> best(before.best.size());
          DeviceBuffer<long long> e_acc(before.e_acc.size());
          DeviceBuffer<unsigned char> flag(before.flag.size());
          using sbmc::gpu::copy_to_device;
          copy_to_device(x, std::span<const float>(before.x));
          copy_to_device(y, std::span<const float>(before.y));
          copy_to_device(s0, std::span<const std::int8_t>(before.s[0]));
          copy_to_device(s1, std::span<const std::int8_t>(before.s[1]));
          copy_to_device(best, std::span<const std::int8_t>(before.best));
          copy_to_device(e_acc, std::span<const long long>(before.e_acc));
          copy_to_device(flag, std::span<const unsigned char>(before.flag));
          sbmc::gpu::detail::SbInt8Device d;
          d.n = n;
          d.n_pad = n_pad;
          d.replicas = r;
          d.x = x.data();
          d.y = y.data();
          d.s[0] = s0.data();
          d.s[1] = s1.data();
          d.best = best.data();
          d.e_acc = e_acc.data();
          d.flag = flag.data();
          sbmc::gpu::detail::launch_sb_tile_step(config, j.data(), d, cur, pm, dt, c0, dt_a0,
                                                 stream.get());
          SBMC_CUDA_CHECK(cudaStreamSynchronize(stream.get()));
          HostStep actual;
          actual.x = to_host(x);
          actual.y = to_host(y);
          actual.s[0] = to_host(s0);
          actual.s[1] = to_host(s1);
          actual.best = to_host(best);
          actual.e_acc = to_host(e_acc);
          actual.flag = to_host(flag);
          const std::string diff = step_difference(expected, actual, n, n_pad, r);
          report(kT3, key + " " + kSbTileConfigs[config].name, diff.empty(),
                 diff.empty() ? std::string(kStrict ? "bit for bit" : "integers exact") +
                                    " with the step of the engine, padding and column R untouched"
                              : diff);
        }
      });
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
      const SbResult g3 = run_tile(c.inst, c.p, fused, c.trace_steps);
      SbGpuReport field_report;
      SbGpuOptions field = options;
      field.tile_fused = false;
      field.report = &field_report;
      const SbResult product = run_tile(c.inst, c.p, field, c.trace_steps);
      const std::string d3 = first_difference(g2, g3, c.keep_final_state);
      if (kStrict) {
        report(kT3, "solver " + c.name + " G3=G2", d3.empty(),
               d3.empty() ? fused_report.algorithm + ", bit for bit" : "first difference: " + d3);
      } else {
        ++g_info_g2_total;
        g_info_g2_equal += d3.empty() ? 1 : 0;
        std::printf("INFO G3 G2_EQUAL %s: %s%s\n", c.name.c_str(),
                    d3.empty() ? "EQUAL" : "DIFFERENT",
                    d3.empty() ? "" : (" (first difference: " + d3 + ")").c_str());
      }
      const std::string dc = first_difference(g2, product, c.keep_final_state);
      report(kT3, "solver " + c.name + " (c)=G2", dc.empty(),
             dc.empty() ? field_report.algorithm + ", bit for bit" : "first difference: " + dc);
      if (kStrict) {
        const SbResult reference = sbmc::run_sb_sequential(c.inst, c.p, c.trace_steps);
        const std::string t3 = first_difference(reference, g3, c.keep_final_state);
        report(kT7, c.name + " G3", t3.empty(),
               t3.empty() ? "bit for bit with C0" : "first difference: " + t3);
        const std::string tc = first_difference(reference, product, c.keep_final_state);
        report(kT7, c.name + " (c)", tc.empty(),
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
      const std::string variant = fused ? "G3" : "(c)";
      guarded(kEq, name + " " + variant, [&] {
        for (int config = 0; config < kSbTileConfigCount; ++config) {
          SbGpuReport r;
          SbGpuOptions o = tile_options(fused, config);
          o.report = &r;
          const SbResult forced = run_tile(c.inst, c.p, o, c.trace_steps);
          const std::string d = first_difference(g2, forced);
          const std::string key = name + " " + variant + " " + kSbTileConfigs[config].name;
          if (fused && !kStrict) {
            std::printf("INFO G3 EQ_FORCED %s against G2: %s\n", key.c_str(),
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
    const SbResult whole = run_tile(inst, all, options, trace_steps);
    const auto n = static_cast<std::size_t>(whole.n);
    const auto ur = static_cast<std::size_t>(whole.replicas);
    std::string d;
    std::size_t offset = 0;
    for (const auto& [first, count] : parts) {
      SbParams p = base;
      p.first_replica = first;
      p.replicas = count;
      const SbResult piece = run_tile(inst, p, options, trace_steps);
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
                           kSbTileConfigs[options.tile_config].name
                     : "first difference: " + d);
  });
}

void part_inv() {
  const Graph g1 = gset_g1();
  const Graph four = rudy("four_nodes.rudy");
  const DenseSpinGlass dense{1031, 3};
  split_case("G1 R=33", g1, params(33, 100, 0.5f), 5, {{7, 16}, {23, 17}}, tile_options(true, 0));
  split_case("dense_1031 R=65", dense, params(65, 100, 1.25f), 10, {{0, 1}, {1, 64}},
             tile_options(true, 0));

  // Reports with the automatic choice; one INFO line per case.
  struct ReportCase {
    std::string name;
    Instance inst;
    int replicas;
    bool fused;
  };
  const ReportCase report_cases[] = {
      {"G1", Instance{g1}, 1, true},
      {"G1", Instance{g1}, 32, true},
      {"G1", Instance{g1}, 33, true},
      {"G1", Instance{g1}, 1024, true},
      {"dense_1031", Instance{dense}, 1, true},
      {"dense_1031", Instance{dense}, 33, true},
      {"dense_1031", Instance{dense}, 1024, true},
      {"G1", Instance{g1}, 33, false},
      {"dense_1031", Instance{dense}, 1024, false},
  };
  for (const ReportCase& c : report_cases) {
    const std::string key = std::string("REPORT ") + (c.fused ? "G3 " : "(c) ") + c.name +
                            " R=" + std::to_string(c.replicas);
    guarded(kInv, key, [&] {
      SbGpuReport r;
      SbGpuOptions o = tile_options(c.fused);
      o.report = &r;
      (void)run_tile(c.inst, params(c.replicas, 20, 0.5f), o);
      const bool chosen_ok = r.chosen >= 0 && r.chosen < kSbTileConfigCount;
      std::printf("INFO G3 CHOSEN %s R=%d product=%s config=%s candidates=%d tuning_ms=%.3f\n",
                  c.name.c_str(), c.replicas, r.product.c_str(), r.algorithm.c_str(), r.candidates,
                  r.tuning_ms);
      report(kInv, key,
             r.product == (c.fused ? "tile_fused" : "tile_int8") && chosen_ok &&
                 r.candidates == kSbTileConfigCount &&
                 r.algorithm == kSbTileConfigs[chosen_ok ? r.chosen : 0].name &&
                 std::isfinite(r.tuning_ms) && r.tuning_ms >= 0.0,
             r.product + " " + r.algorithm);
    });
  }
  guarded(kInv, "REPORT forced", [&] {
    SbGpuReport r;
    SbGpuOptions o = tile_options(true, kSbTileConfigCount - 1);
    o.report = &r;
    (void)run_tile(four, params(3, 10, 0.5f, 0.3f), o);
    report(kInv, "REPORT forced",
           r.product == "tile_fused" && r.chosen == kSbTileConfigCount - 1 && r.candidates == 1 &&
               r.algorithm == kSbTileConfigs[kSbTileConfigCount - 1].name && r.tuning_ms >= 0.0,
           r.product + " " + r.algorithm + " candidates " + std::to_string(r.candidates));
  });

  for (const bool fused : {true, false}) {
    const std::string key = std::string("MEMORY ") + (fused ? "G3" : "(c)");
    guarded(kInv, key, [&] {
      int before = -1, after = -1;
      SBMC_CUDA_CHECK(cudaGetDevice(&before));
      std::size_t free_before = 0, free_after = 0, total = 0;
      SBMC_CUDA_CHECK(cudaMemGetInfo(&free_before, &total));
      const auto message = invalid_message([&] {
        (void)run_tile(DenseSpinGlass{1024, 1}, params(1 << 30, 10, 1.25f), tile_options(fused));
      });
      SBMC_CUDA_CHECK(cudaMemGetInfo(&free_after, &total));
      SBMC_CUDA_CHECK(cudaGetDevice(&after));
      report(kInv, key,
             message.rfind("run_sb_gpu_tile: the run needs ", 0) == 0 &&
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
        (void)run_tile(four, params(1, 10, 0.5f, 0.3f), o);
      },
      "run_sb_gpu_tile: device = " + std::to_string(count) + " is outside [0, " +
          std::to_string(count) + "), the CUDA devices of the machine");

  guarded(kInv, "CHECK_THREADS", [&] {
    const SbParams p = params(33, 100, 0.5f);
    SbGpuOptions one = tile_options(true, 0);
    SbGpuOptions three = tile_options(true, 0);
    one.check_threads = 1;
    one.check = SbGpuCheck::host;
    three.check_threads = 3;
    three.check = SbGpuCheck::host;
    const SbResult a = run_tile(g1, p, one, 3);
    const SbResult b = run_tile(g1, p, three, 3);
    const std::string d = first_difference(a, b);
    report(kInv, "CHECK_THREADS", d.empty() && a.threads == 1 && b.threads == 3,
           "threads " + std::to_string(a.threads) + " and " + std::to_string(b.threads) +
               (d.empty() ? ", same results" : ", first difference: " + d));
  });

  const Instance mode_instances[] = {four, g1, dense};
  for (const auto& inst : mode_instances) {
    for (const int r : {1, 33, 1024}) {
      const auto key = "CHECK_MODES n=" + std::to_string(spins(inst)) + " R=" + std::to_string(r);
      guarded(kInv, key, [&] {
        const auto p = params(r, 10, 0.5f);
        SbGpuOptions host = tile_options(true, 0);
        SbGpuOptions device = tile_options(true, 0);
        host.check_threads = 4;
        host.check = SbGpuCheck::host;
        device.check_threads = 4;
        const SbResult a = run_tile(inst, p, host, 3);
        const SbResult b = run_tile(inst, p, device, 3);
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
    const SbResult r = run_tile(four, params(3, 10, 0.5f, 0.3f), o);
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
      SbGpuOptions automatic = tile_options(true);
      automatic.report = &r;
      const SbResult a = run_tile(c.inst, c.p, automatic, c.trace_steps);
      const SbResult b = run_tile(c.inst, c.p, tile_options(true, r.chosen), c.trace_steps);
      const std::string d = first_difference(b, a);
      report(kInv, "PREPARE_STEP " + name, d.empty() && r.candidates == kSbTileConfigCount,
             d.empty() ? "automatic (" + r.algorithm + ", 12 measured steps) = forced"
                       : "first difference: " + d);
    });
  }
}

#endif  // SBMC_WITH_TILE

void print_summary(const char* verdict) {
  std::printf("SB_TILE_SUMMARY:");
  for (int part = 0; part < 5; ++part) {
    std::printf(" %s=%d/%d", kPartNames[part], g_tally[part].passed, g_tally[part].total);
  }
  std::printf("%s\n", kStrict ? "" : " (T7 only in the strict presets)");
  std::printf("SB_TILE_VERDICT: %s\n", verdict);
}

int skip(const char* reason) {
  std::printf("skip_reason: %s: only H ran\n", reason);
  print_summary(failures() == 0 ? "SKIP" : "FAIL");
  return failures() == 0 ? 77 : 1;
}

}  // namespace

int main() {
  // Flush each test line when the laptop script pipes output to tee.
  std::setvbuf(stdout, nullptr, _IOLBF, 0);
  const int devices = sbmc::gpu_device_count();
  std::printf("test_sb_tile: %s build, %s, %d CUDA device(s)\n", kStrict ? "strict" : "production",
              kWithTile ? "with the Tile kernels" : "without the Tile kernels", devices);
  guarded(kH, "PART_H", [devices] {
    part_h_table();
    part_h_block_order();
    part_h_launch_checks();
    part_h_preconditions(devices);
  });
  if (!kWithTile) {
    return skip("built without CUDA Tile kernels (sm_89 is not in CMAKE_CUDA_ARCHITECTURES)");
  }
  if (devices == 0) {
    return skip("no CUDA device (or no usable driver)");
  }
  const auto [major, minor] = capability();
  std::printf("test_sb_tile: device 0 has compute capability %d.%d\n", major, minor);
  if (major != 8 || minor != 9) {
    expect_invalid(
        kH, "PRE (h1) compute capability",
        [] { (void)run_tile(rudy("four_nodes.rudy"), params(3, 10, 0.5f, 0.3f)); },
        "run_sb_gpu_tile: CUDA Tile kernels are built for sm_89 only; device 0 has compute "
        "capability " +
            std::to_string(major) + "." + std::to_string(minor));
    return skip("device 0 is not of compute capability 8.9");
  }
#ifdef SBMC_WITH_TILE
  guarded(kInv, "GPU_PARTS", [] {
    SBMC_CUDA_CHECK(cudaSetDevice(0));
    SBMC_CUDA_CHECK(cudaFree(nullptr));  // the context, before the measures of free memory
    const std::vector<int> replicas = {1, 3, 63, 64, 65, 1031};
    const Graph random = random_pm1_graph(1031);
    t3_field("random_1031", random, replicas, configs_f13r1());
    t3_field("dense_1031_3", DenseSpinGlass{1031, 3}, replicas, configs_f13r1());
    t3_field("G1", gset_g1(), replicas, configs_f13r1());
    t3_field("dense_2000_1", DenseSpinGlass{2000, 1}, {1024}, configs_f13r1());
    t3_field("random_1031", random, {1, 65}, configs_f13r5());
    t3_step("random_1031", random, {1, 3, 63, 64, 65}, configs_f13r1());
    t3_step("G1", gset_g1(), {1, 33}, configs_f13r1());
    t3_step("random_1031", random, {65}, configs_f13r5());
    t3_step("G1", gset_g1(), {33}, configs_f13r5());
    part_t3_t7();
    if (!kStrict) {
      std::printf("INFO G3 G2_EQUAL_COUNT: %d/%d\n", g_info_g2_equal, g_info_g2_total);
      std::printf("T7: SKIP (production build: T7 runs in the strict presets)\n");
    }
    part_eq();
    part_inv();
  });
#endif
  const bool ok = failures() == 0;
  print_summary(ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
