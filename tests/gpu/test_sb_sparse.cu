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

#include <sbmc/sparse.hpp>
#include "gpu/check.hpp"
#include "gpu/resources.hpp"
#include "gpu/sb_fp32.hpp"
#include "gpu/sb_int8.hpp"
#include "gpu/sb_rows.hpp"
#include "gpu/sb_sparse.hpp"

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
using sbmc::gpu::SparseProduct;

using sbmc::gpu::SbGpuCheck;
using sbmc::gpu::SbGpuOptions;
using sbmc::gpu::SbGpuReport;

constexpr bool kStrict = SBMC_STRICT_FP_BUILD != 0;
constexpr const char* kRun = "run_sb_gpu_sparse";

enum Part { kH = 0, kT3 = 1, kT7 = 2, kEq = 3, kInv = 4, kBig = 5 };
const char* const kPartNames[] = {"H", "T3", "T7", "EQ", "INV", "BIG"};

struct Tally {
  int passed = 0;
  int total = 0;
};
Tally g_tally[6];

void report(Part part, const std::string& key, bool ok, const std::string& detail = {}) {
  std::printf("%s G5 %s: %s%s%s\n", kPartNames[part], key.c_str(), ok ? "PASS" : "FAIL",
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

std::uint32_t bits(float value) {
  std::uint32_t word = 0;
  std::memcpy(&word, &value, sizeof(word));
  return word;
}

Graph gset_g1() {
  return sbmc::read_rudy(std::string(SBMC_DATA_DIR) + "/gset/G1");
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

// The same host emulation is compiled outside the repository to exercise the CUDA-free path.
struct HostState {
  std::vector<float> x, y;
  std::vector<std::int8_t> a, b, best;
  std::vector<int> f, step;
  std::vector<long long> acc, energy, final;
  std::vector<unsigned char> flag;
  sbmc::gpu::detail::SbInt8Device d;

  HostState(int n, int padded, int r)
      : x(padded * r),
        y(x.size()),
        a(x.size()),
        b(x.size()),
        best(x.size()),
        f(x.size()),
        step(r),
        acc(r),
        energy(r),
        final(r),
        flag(r) {
    d = {n,           padded,      r,          x.data(),      y.data(),     {a.data(), b.data()},
         f.data(),    best.data(), acc.data(), energy.data(), final.data(), step.data(),
         flag.data(), nullptr};
  }
};

bool emulate(int n, int r) {
  using namespace sbmc::gpu::detail;
  const int padded = (n + 127) / 128 * 128;
  const auto graph = sbmc::diluted_spin_glass(n, 7, sbmc::density_threshold(.07));
  HostState col(n, padded, r), row(n, padded, r);
  for (int e = 0; e < padded * r; ++e) {
    sb_fp32_init_element(col.d, e, 9, 13);
    sb_rows_init_element(row.d, e, 9, 13);
  }
  for (int z = 0; z < r; ++z) {
    sb_fp32_init_replica(row.d, z);
    sb_fp32_init_replica(col.d, z);
  }
  auto equal = [&](const auto& a, const auto& b) {
    auto transposed = b;
    sb_rows_transpose(transposed, padded, r);
    return std::memcmp(a.data(), transposed.data(), a.size() * sizeof(a[0])) == 0;
  };
  auto state_equal = [&] {
    return equal(col.x, row.x) && equal(col.y, row.y) && equal(col.a, row.a) &&
           equal(col.b, row.b) && equal(col.best, row.best) && col.acc == row.acc;
  };
  if (!state_equal()) {
    return false;
  }
  for (int m = 0; m <= 3; ++m) {
    const int cur = m % 2;
    std::fill(col.f.begin(), col.f.end(), 0);
    for (auto e : graph.edges) {
      for (int z = 0; z < r; ++z) {
        const auto* signs = col.d.s[cur] + z * padded;
        col.f[z * padded + e.u] -= e.w * signs[e.v];
        col.f[z * padded + e.v] -= e.w * signs[e.u];
      }
    }
    for (int z = 0; z < r; ++z) {
      col.flag[z] = row.flag[z] = (m + z) % 2;
      for (int i = 0; i < n; ++i) {
        const auto e = i * r + z;
        row.f[e] = col.f[z * padded + i];
        row.acc[z] += m < 3 ? sb_rows_step_element<true>(row.d, e, z, cur, .3f, 1.f, .2f, 1.f)
                            : sb_rows_step_element<false>(row.d, e, z, cur, .3f, 1.f, .2f, 1.f);
      }
      for (int first = 0; first < n; first += kSbFp32RowsPerBlock) {
        for (int t = 0; t < kSbFp32Threads; ++t) {
          col.acc[z] += m < 3 ? sb_fp32_step_thread<true>(col.d, z, first, t, cur, .3f, 1, .2f, 1)
                              : sb_fp32_step_thread<false>(col.d, z, first, t, cur, .3f, 1, .2f, 1);
        }
      }
    }
    if (!state_equal()) {
      return false;
    }
    for (int z = 0; z < r; ++z) {
      sb_fp32_balance_replica(row.d, z, m, m == 3);
      sb_fp32_balance_replica(col.d, z, m, m == 3);
    }
  }
  for (int z = 0; z < r; ++z) {
    for (int i = 0; i < n; ++i) {
      auto e = i * r + z;
      sb_rows_copy_element(row.d, e, z, 1);
      sb_rows_check_load_element(row.d, e, 0);
      row.acc[z] += sb_rows_energy(row.d, e, 0);
    }
    for (int first = 0; first < n; first += kSbFp32RowsPerBlock) {
      for (int t = 0; t < kSbFp32Threads; ++t) {
        if (col.flag[z]) {
          sb_fp32_copy_thread(col.d, z, first, t, 1);
        }
        sb_fp32_check_load_thread(col.d, z, first, t, 0);
        col.acc[z] += sb_fp32_check_thread(col.d, z, first, t, 0);
      }
    }
  }
  return state_equal() && row.step == col.step && row.energy == col.energy &&
         row.final == col.final;
}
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
    const SbResult whole = sbmc::gpu::run_sb_gpu_sparse(inst, all, options, trace_steps);
    const auto n = static_cast<std::size_t>(whole.n);
    const auto ur = static_cast<std::size_t>(whole.replicas);
    std::string d;
    std::size_t offset = 0;
    for (const auto& [first, count] : parts) {
      SbParams p = base;
      p.first_replica = first;
      p.replicas = count;
      const SbResult piece = sbmc::gpu::run_sb_gpu_sparse(inst, p, options, trace_steps);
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
    report(kInv, "SPLIT " + name, d.empty(), d);
  });
}

void host_checks() {
  using sbmc::gpu::detail::sb_rows_stride;
  for (int r : {1, 3, 32, 33, 2048, 70000}) {
    const auto stride = sb_rows_stride(131, r, 12);
    const auto want = std::min<std::int64_t>(24576, (131LL * r + 3) / 4);
    report(kH, "stride R=" + std::to_string(r), stride == std::max<std::int64_t>(1, want / r) * r);
  }
  using sbmc::gpu::sb_sparse_device_bytes;
  report(kH, "device bytes",
         sb_sparse_device_bytes(128, 10, 3, 2) == (96LL << 20) + 6421 &&
             sb_sparse_device_bytes(INT64_MAX, 0, 1, 1) == INT64_MAX &&
             sb_sparse_device_bytes(1, INT64_MAX, 1, 1) == INT64_MAX);
  for (int r : {1, 3, 33}) {
    report(kH, "HD R=" + std::to_string(r), emulate(131, r));
  }
  auto error = [](const auto& fn) {
    try {
      fn();
    } catch (const sbmc::InvalidArgument& e) {
      return std::string(e.what());
    }
    return std::string{};
  };
  const auto p = params(1, 1, 1, 1);
  SbGpuOptions options;
  options.spmm_alg = 3;
  const Instance dense = DenseSpinGlass{4, 1};
  const std::string prefix = std::string(kRun) + ": ";
  report(kH, "c before f1", error([&] {
                              run_sb_gpu_sparse(dense, p, options);
                            }) == prefix + "spmm_alg = 3 is outside [-1, 2]");
  options.spmm_alg = -1;
  report(
      kH, "f1 before device",
      error([&] { run_sb_gpu_sparse(dense, p, options); }) ==
          prefix + "a DenseSpinGlass is implicit and dense: G5 needs an explicit Graph (use G2)");
  const Instance bad = Graph{2, {{0, 1, -128}}};
  report(kH, "f2 before device",
         error([&] { run_sb_gpu_sparse(bad, p, options); }) ==
             prefix + "edge 0 (u = 0, v = 1, w = -128): weights must fit in INT8 (|w| <= 127)");
  report(kH, "invalid dimensions", !error([] { sb_sparse_device_bytes(0, 0, 1, 1); }).empty());
}

void fields(const Instance& inst, int r) {
  using namespace sbmc::gpu;
  const auto& g = std::get<Graph>(inst);
  const auto padded = sb_fp32_padded(g.n);
  const auto count = static_cast<std::size_t>(padded) * r;
  const Stream stream;
  DeviceBuffer<std::int8_t> signs[2] = {DeviceBuffer<std::int8_t>(count),
                                        DeviceBuffer<std::int8_t>(count)};
  DeviceBuffer<int> field(count);
  std::vector<std::int8_t> inputs[4];
  std::vector<int> expected[4];
  for (int pass = 0; pass < 4; ++pass) {
    auto& s = inputs[pass];
    s.resize(count);
    for (int i = 0; i < g.n; ++i) {
      for (int z = 0; z < r; ++z) {
        s[i * r + z] = sbmc::coupling_from_word(
            sbmc::stream_word(901 + pass, sbmc::RngDomain::couplings, z, i));
      }
    }
    auto& f = expected[pass];
    f.resize(count);
    for (auto e : g.edges) {
      for (int z = 0; z < r; ++z) {
        f[e.u * r + z] -= e.w * s[e.v * r + z];
        f[e.v * r + z] -= e.w * s[e.u * r + z];
      }
    }
  }
  for (int alg : {-1, 0, 1, 2}) {
    SbGpuOptions options;
    options.spmm_alg = alg;
    SparseProduct product(inst, SparseProduct::check_instance(inst, options), padded, r, options,
                          {}, stream.get());
    copy_to_device_async(signs[0], std::span<const std::int8_t>(inputs[0]), stream);
    product.prepare(signs[0].data(), field.data());
    auto choice = product.report();
    bool ok = choice.candidates >= 1 && choice.candidates <= 3 && choice.product == "spmm_int8" &&
              choice.algorithm == "ALG" + std::to_string(choice.chosen + 1) &&
              (alg < 0 || (choice.candidates == 1 && choice.chosen == alg));
    for (int pass = 0; pass < 4; ++pass) {
      auto& s = signs[pass == 1 || pass == 2 ? 1 : 0];
      copy_to_device_async(s, std::span<const std::int8_t>(inputs[pass]), stream);
      product.run(s.data(), field.data());
      SBMC_CUDA_CHECK(cudaStreamSynchronize(stream.get()));
      std::vector<int> got(count);
      copy_to_host(std::span<int>(got), field);
      ok = ok && got == expected[pass];
    }
    report(kT3,
           "N=" + std::to_string(g.n) + " edges=" + std::to_string(g.edges.size()) +
               " R=" + std::to_string(r) + " algorithm=" + std::to_string(alg),
           ok);
  }
}

void trajectories() {
  struct Case {
    std::string name;
    Instance inst;
    int r, m;
  };
  // F15-R1b: INT8 weights only (weighted_isolated_13.rudy has |w| = 2^31 - 1, rejected by (f2)).
  // weighted_131 has |w| in [1, 127]; diluted_1031_p0.002 has isolated nodes (empty CSR rows).
  const std::vector<Case> cases = {
      {"G1", gset_g1(), 33, 200},
      {"diluted_1031_p0.05", sbmc::diluted_spin_glass(1031, 7, sbmc::density_threshold(.05)), 17,
       300},
      {"four_nodes", rudy("four_nodes.rudy"), 3, 20},
      {"weighted_131", weighted_graph(131), 5, 50},
      {"diluted_1031_p0.002", sbmc::diluted_spin_glass(1031, 7, sbmc::density_threshold(.002)), 5,
       50}};
  SbGpuOptions o;
  o.keep_final_state = true;
  int same = 0, total = 0;
  for (const auto& c : cases) {
    for (int r : {c.r, 130}) {
      const std::string key = c.name + " R=" + std::to_string(r);
      guarded(kEq, "G2 " + key, [&] {
        auto p = params(r, c.m, .5f);
        const auto got = run_sb_gpu_sparse(c.inst, p, o, 3);
        const auto g2 = run_sb_gpu_int8(c.inst, p, o, 3);
        const auto diff = first_difference(g2, got);
        same += diff.empty();
        ++total;
        report(kEq, "G2 " + key, !kStrict || diff.empty(), diff);
        if (kStrict && r == c.r) {
          const auto c0 = sbmc::run_sb_sequential(c.inst, p, 3);
          auto delta = first_difference(c0, got);
          report(kT7, "C0 " + key, delta.empty(), delta);
        }
      });
    }
  }
  std::printf("INFO G5_G2: %d/%d EQUAL\n", same, total);
  auto p = params(64, 15, .5f);
  const auto& g = cases.front().inst;
  split_case("G1", g, p, 3, {{5, 32}, {37, 32}}, o);
  o.check_threads = 1;
  const auto ref = run_sb_gpu_sparse(g, p, o, 3);
  o.check_threads = 4;
  o.check = SbGpuCheck::host;
  const auto host = run_sb_gpu_sparse(g, p, o, 3);
  report(kInv, "host/device and threads",
         ref.threads == 1 && host.threads == 4 && first_difference(ref, host).empty());
  o.keep_final_state = false;
  const auto lean = run_sb_gpu_sparse(g, p, o, 3);
  report(kInv, "lean trace", first_difference(ref, lean, false).empty());
}

void big() {
  const Instance g = sbmc::diluted_spin_glass(3001, 1, sbmc::density_threshold(.01));
  const auto p = params(2048, 5, 1.25f);
  SbGpuOptions o;
  o.keep_final_state = false;
  SbGpuReport choice;
  o.report = &choice;
  const auto g2 = run_sb_gpu_int8(g, p, o);
  for (int k : {-1, 0, 1, 2}) {
    o.spmm_alg = k;
    const auto got = run_sb_gpu_sparse(g, p, o);
    report(kBig, "ALG " + std::to_string(k), first_difference(g2, got, false).empty());
    if (k < 0) {
      std::printf("INFO G5 CHOSEN algorithm=%s tuning_ms=%.3f\n", choice.algorithm.c_str(),
                  choice.tuning_ms);
    }
  }
}
}  // namespace

int main() {
  guarded(kH, "host", host_checks);
  const bool device = sbmc::gpu_device_count() > 0;
  if (device) {
    guarded(kT3, "fields", [] {
      for (int r : {1, 3, 32, 33, 130}) {
        fields(gset_g1(), r);
        fields(weighted_graph(1031), r);
        for (int n : {1000, 1031}) {
          for (double p : {.001, .01, .2}) {
            fields(sbmc::diluted_spin_glass(n, 7, sbmc::density_threshold(p)), r);
          }
        }
      }
    });
    guarded(kEq, "trajectories", trajectories);
    guarded(kBig, "large", big);
  }
  std::printf("SB_SPARSE_SUMMARY:");
  for (int k = 0; k < 6; ++k) {
    std::printf(" %s=%d/%d", kPartNames[k], g_tally[k].passed, g_tally[k].total);
  }
  std::printf("\nSB_SPARSE_VERDICT: %s\n", failures() ? "FAIL" : device ? "PASS" : "SKIP");
  return failures() ? 1 : device ? 0 : 77;
}
