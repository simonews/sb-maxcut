// G7: host preconditions, bitwise equality of the complete result, checks and repeatability.
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include <sbmc/error.hpp>
#include <sbmc/gpu_info.hpp>
#include <sbmc/rudy.hpp>
#include <sbmc/sb_gpu.hpp>

namespace {
using namespace sbmc;
using namespace sbmc::gpu;

enum Part { H, EQ, CHK, REP };
constexpr const char* labels[] = {"H", "EQ", "CHK", "REP"};
int passed[4]{}, total[4]{};

void require(bool ok, const std::string& reason) {
  if (!ok) {
    throw std::runtime_error(reason);
  }
}

template <class Fn>
void test(Part part, const std::string& label, Fn fn) {
  ++total[part];
  try {
    fn();
    ++passed[part];
  } catch (const std::exception& e) {
    std::printf("%s %s: FAIL (%s)\n", labels[part], label.c_str(), e.what());
  }
}

void host() {
  test(H, "defaults", [] {
    const SbGpuOptions o;
    const SbGpuReport r;
    require(!o.cuda_graph && !r.graph && r.graph_nodes == 0 && r.graph_ms == 0.0, "defaults");
  });
  const Instance invalid = DenseSpinGlass{32769, 1};
  SbGpuOptions o;
  o.cuda_graph = true;
  const auto reject = [&](auto solver, int trace, const std::string& expected) {
    test(H, expected, [&] {
      try {
        solver(invalid, SbParams{}, o, trace);
      } catch (const InvalidArgument& e) {
        require(e.what() == expected, e.what());
        return;
      }
      throw std::runtime_error("expected InvalidArgument");
    });
  };
  const std::string reason = ": cuda_graph needs trace_steps = 0 (trace copies go to host memory)";
  reject(run_sb_gpu_fp32, 2, "run_sb_gpu_fp32: trace_steps = 2 is outside [0, steps = 1]");
  reject(run_sb_gpu_fp32, 1, "run_sb_gpu_fp32" + reason);
  o.bit_config = 3;
  reject(run_sb_gpu_bits, 1, "run_sb_gpu_bits: bit_config = 3 is outside [-1, 2]");
  o.bit_config = -1;
  reject(run_sb_gpu_bits, 1, "run_sb_gpu_bits" + reason);
}

bool same_bits(const std::vector<float>& a, const std::vector<float>& b) {
  return a.size() == b.size() &&
         (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0);
}

void equal_results(const SbResult& a, const SbResult& b) {
  require(a.n == b.n && a.replicas == b.replicas && a.steps == b.steps &&
              a.first_replica == b.first_replica && a.total_weight == b.total_weight &&
              std::bit_cast<std::uint32_t>(a.c0) == std::bit_cast<std::uint32_t>(b.c0),
          "metadata");
  require(a.trace_steps == b.trace_steps && same_bits(a.trace_x, b.trace_x) &&
              same_bits(a.trace_y, b.trace_y),
          "trace");
  require(a.best_spins == b.best_spins, "best spins");
  require(same_bits(a.final_x, b.final_x), "final_x");
  require(same_bits(a.final_y, b.final_y), "final_y");
  require(a.per_replica.size() == b.per_replica.size(), "replica count");
  for (std::size_t k = 0; k < a.per_replica.size(); ++k) {
    const auto& x = a.per_replica[k];
    const auto& y = b.per_replica[k];
    require(x.best_energy == y.best_energy && x.best_cut == y.best_cut &&
                x.best_step == y.best_step && x.final_cut == y.final_cut,
            "replica " + std::to_string(k));
  }
}

// G5 takes explicit graphs only. Materialize exactly the same couplings, in canonical order.
Graph materialize(const DenseSpinGlass& d) {
  Graph g;
  g.n = d.n;
  std::vector<std::int8_t> j(static_cast<std::size_t>(g.n * g.n));
  dense_rows_int8(d, 0, g.n, g.n, j);
  for (int u = 0; u < g.n; ++u) {
    for (int v = u + 1; v < g.n; ++v) {
      g.edges.push_back({u, v, -j[static_cast<std::size_t>(u * g.n + v)]});
    }
  }
  return g;
}

using Solver = decltype(&run_sb_gpu_fp32);

void grid(const std::string& name, Solver solver, const Instance& inst, SbGpuOptions o,
          int every = 0) {
  SbParams p;
  p.seed = 1;
  p.first_replica = 11;
  p.dt = 0.5f;
  if (solver == run_sb_gpu_ballistic) {
    p.algorithm = SbAlgorithm::ballistic;
    p.eval_every = every;
  }
  o.keep_final_state = true;
  SbGpuReport report;
  o.report = &report;
  const auto run = [&](bool graph, SbGpuCheck check) {
    o.cuda_graph = graph;
    o.check = check;
    auto result = solver(inst, p, o, 0);
    require(report.graph == graph && std::isfinite(report.graph_ms), "graph report");
    if (graph) {
      require(report.graph_nodes >= 2LL * p.steps && report.graph_ms > 0.0, "nodes or time");
    } else {
      require(report.graph_nodes == 0 && report.graph_ms == 0.0, "stale graph data");
    }
    const auto count = static_cast<std::size_t>(num_spins(inst) * p.replicas);
    require(result.final_x.size() == count && result.final_y.size() == count, "state size");
    return result;
  };
  for (int r : {1, 33, 130}) {
    for (int m : {1, 2, 97}) {
      p.replicas = r;
      p.steps = m;
      const auto label = name + " R=" + std::to_string(r) + " M=" + std::to_string(m);
      test(EQ, label, [&] {
        const auto plain = run(false, SbGpuCheck::device);
        equal_results(plain, run(true, SbGpuCheck::device));
      });
      if (r == 33 && m == 97) {
        test(CHK, label, [&] {
          const auto plain = run(false, SbGpuCheck::host);
          equal_results(plain, run(true, SbGpuCheck::host));
          equal_results(plain, run(true, SbGpuCheck::device));
        });
        test(REP, label, [&] {
          const auto first = run(true, SbGpuCheck::device);
          equal_results(first, run(true, SbGpuCheck::device));
        });
      }
    }
  }
}

void exercise(const Instance& inst, const std::string& name, const DeviceInfo& device) {
  grid(name + " G1", run_sb_gpu_fp32, inst, {});
  grid(name + " G2", run_sb_gpu_int8, inst, {});
  SbGpuOptions o;
#ifdef SBMC_WITH_TILE
  if (device.cc_major == 8 && device.cc_minor == 9) {
    grid(name + " G3", run_sb_gpu_tile, inst, o);
    o.tile_fused = false;
    grid(name + " G3c", run_sb_gpu_tile, inst, o);
  }
#endif
  grid(name + " G3b", run_sb_gpu_wmma, inst, {});
  o.wmma_fused = false;
  grid(name + " G3bc", run_sb_gpu_wmma, inst, o);
  o.bit_encoding = SbBitEncoding::two_bit;
  grid(name + " G4 two_bit", run_sb_gpu_bits, inst, o);
  if (const auto* d = std::get_if<DenseSpinGlass>(&inst)) {
    o.bit_encoding = SbBitEncoding::one_bit;
    grid(name + " G4 one_bit", run_sb_gpu_bits, inst, o);
    grid(name + " G5 explicit", run_sb_gpu_sparse, materialize(*d), {});
  } else {
    grid(name + " G5", run_sb_gpu_sparse, inst, {});
  }
  using P = SbPrecision;
  for (auto precision : {P::fp32, P::tf32, P::fp16, P::bf16}) {
    if (sb_precision_supported(precision, device.cc_major, device.cc_minor)) {
      o.precision = precision;
      for (int k : {0, 7}) {
        grid(name + " G6 P=" + std::to_string(static_cast<int>(precision)) +
                 " K=" + std::to_string(k),
             run_sb_gpu_ballistic, inst, o, k);
      }
    }
  }
}
}  // namespace

int main() {
  try {
    host();
    const bool gpu = sbmc::gpu_device_count() > 0;
    if (gpu) {
      const auto device = sbmc::gpu_device_info(0);
      exercise(sbmc::read_rudy(std::string(SBMC_DATA_DIR) + "/gset/G1"), "G1", device);
      exercise(sbmc::DenseSpinGlass{1031, 7}, "dense1031", device);
    }
    bool ok = true;
    std::printf("SB_GRAPH_SUMMARY:");
    for (auto part : {H, EQ, CHK, REP}) {
      std::printf(" %s=%d/%d", labels[part], passed[part], total[part]);
      ok = ok && passed[part] == total[part] && (!gpu || total[part] > 0);
    }
    std::printf("\nSB_GRAPH_VERDICT: %s\n", !ok ? "FAIL" : gpu ? "PASS" : "SKIP");
    return !ok ? 1 : gpu ? 0 : 77;
  } catch (const std::exception& e) {
    std::printf("ERROR %s\nSB_GRAPH_VERDICT: FAIL\n", e.what());
    return 1;
  }
}
