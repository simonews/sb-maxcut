// G8: plan and recurrence without a device, then full C2 equivalence on CUDA.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>

#include <sbmc/gpu_info.hpp>
#include <sbmc/rudy.hpp>
#include <sbmc/sa_openmp.hpp>
#include <sbmc/sa_sequential.hpp>

#include "gpu/sa_gpu_core.hpp"

namespace {
using namespace sbmc;
using namespace sbmc::gpu;

enum Part { H, EQ, REP, CHK };
constexpr const char* labels[] = {"H", "EQ", "REP", "CHK"};
int passed[4]{}, total[4]{};

void require(bool ok, const std::string& reason) {
  if (!ok) {
    throw std::runtime_error(reason);
  }
}

template <class Fn>
void test(Part part, const std::string& name, Fn fn) {
  ++total[part];
  try {
    fn();
    ++passed[part];
  } catch (const std::exception& e) {
    std::printf("SA_GPU_%s %s FAIL: %s\n", labels[part], name.c_str(), e.what());
  }
}

void equal(const SaResult& a, const SaResult& b, bool keep = true) {
  require(a.n == b.n && a.replicas == b.replicas && a.sweeps == b.sweeps &&
              a.first_replica == b.first_replica && a.beta0 == b.beta0 && a.beta1 == b.beta1 &&
              a.total_weight == b.total_weight && a.per_replica.size() == b.per_replica.size(),
          "metadata");
  for (std::size_t r = 0; r < a.per_replica.size(); ++r) {
    const auto& x = a.per_replica[r];
    const auto& y = b.per_replica[r];
    require(x.best_energy == y.best_energy && x.best_cut == y.best_cut &&
                x.best_sweep == y.best_sweep && x.final_cut == y.final_cut &&
                x.accepted == y.accepted,
            "replica " + std::to_string(r));
  }
  require(keep ? a.best_spins == b.best_spins && a.final_spins == b.final_spins
               : b.best_spins.empty() && b.final_spins.empty(),
          "spins");
}

Graph sample(bool complete) {
  Graph g{complete ? 200 : 300, {}};
  std::mt19937 rng(31);
  for (int i = 0; i < g.n; ++i) {
    for (int j = i + 1; j < g.n; ++j) {
      if (complete || rng() % 3 == 0) {
        const int magnitude = complete ? 1 : 1 + static_cast<int>(rng() % 1000);
        g.edges.push_back({i, j, rng() % 2 ? magnitude : -magnitude});
      }
    }
  }
  return g;
}

template <class Acc>
SaResult emulate(const Instance& inst, SaParams p, int warps) {
  const auto matrix = sa_matrix(inst, sa_dense(inst));
  const auto j = matrix.view();
  const auto n = j.n;
  const auto pitch = sa_norm(inst) + 1;
  const auto table = sa_table(p, pitch - 1);
  const int width = j.ld ? warps * 32 : 1;
  const int stride = j.ld ? 1 : p.replicas;
  std::vector<Spin> signs(n * p.replicas), starts[2];
  std::vector<Acc> fields(signs.size());
  for (auto& start : starts) {
    start.resize(n);
  }
  SaResult out;
  out.n = n;
  out.replicas = p.replicas;
  out.sweeps = p.sweeps;
  out.first_replica = p.first_replica;
  out.beta0 = p.beta0;
  out.beta1 = p.beta1;
  out.total_weight = total_weight(inst);
  for (int r = 0; r < p.replicas; ++r) {
    const auto global = static_cast<std::uint32_t>(p.first_replica + r);
    const auto base = j.ld ? r * n : r;
    auto* s = signs.data() + base;
    auto* h = fields.data() + base;
    const auto rebuild = [&] {
      std::int64_t sum = 0;
      for (int i = 0; i < n; ++i) {
        const auto a = std::int64_t{i} * stride;
        h[a] = static_cast<Acc>(sa_field(j, s, stride, i));
        sum += std::int64_t{h[a]} * s[a];
      }
      return -sum / 2;
    };
    SaState z{};
    for (int i = 0; i < n; ++i) {
      s[std::int64_t{i} * stride] = starts[0][i] = sa_initial_spin(p.seed, global, i);
    }
    z.best = z.energy = rebuild();
    const auto sweep = [&](int k, int end, bool replay) {
      for (int i = 0; i < end; ++i) {
        const auto a = std::int64_t{i} * stride;
        if (!replay) {
          starts[1 - z.slot][i] = s[a];
        }
        const auto word = sa_word(z, p.seed, global, k * n + i, replay && i == 0);
        if (word != sa_acceptance_word(p.seed, global, k * n + i)) {
          throw std::runtime_error("Philox block");
        }
        const int d = sa_decide(z, s[a], h[a], word, table.data() + k * pitch, k, i);
        if (d) {
          s[a] = static_cast<Spin>(-s[a]);
          for (int t = 0; t < width; ++t) {
            sa_update(j, h, stride, i, d, t, width);
          }
        }
      }
    };
    for (int k = 0; k < p.sweeps; ++k) {
      sweep(k, static_cast<int>(n), false);
      if (z.sweep == k + 1) {
        z.slot = 1 - z.slot;
      }
    }
    out.per_replica.push_back({z.best, (out.total_weight - z.best) / 2, z.sweep,
                               (out.total_weight - z.energy) / 2, z.accepted});
    for (int i = 0; i < n; ++i) {
      out.final_spins.push_back(s[std::int64_t{i} * stride]);
      s[std::int64_t{i} * stride] = starts[z.slot][i];
    }
    if (z.sweep) {
      const auto best = z;
      z = {};
      z.energy = rebuild();
      sweep(best.sweep - 1, best.last + 1, true);
      require(z.energy == best.best, "replay");
    }
    for (int i = 0; i < n; ++i) {
      out.best_spins.push_back(s[std::int64_t{i} * stride]);
    }
  }
  return out;
}

template <class F>
void invalid(F f, const std::string& text) {
  try {
    f();
  } catch (const InvalidArgument& e) {
    require(e.what() == "run_sa_gpu: " + text, e.what());
    return;
  }
  throw std::runtime_error("accepted: " + text);
}

void plans() {
  const auto a = sa_gpu_plan(10, 4, 33, 3, false, 32767, 8, 0);
  require(a.layout == "thread" && !a.warps && a.acc_bits == 16 && !a.shared_bytes &&
              a.table_bytes == 786432 &&
              a.device_bytes == (64 << 20) + 786432 + 88 + 64 + 48 + 330 * 5 + 33 * 72,
          "CSR size");
  for (auto [n, w] : {std::pair{1000, 1}, {2048, 1}, {2049, 2}, {5000, 4}, {20000, 8}}) {
    const auto b = sa_gpu_plan(n, 0, 1, 1, true, n - 1, -1, 65536);
    require(b.layout == "block" && b.warps == w && b.shared_bytes == 3 * n &&
                b.table_bytes == 8 * n && b.acc_bits == 16,
            "automatic warps");
  }
  const auto c = sa_gpu_plan(100, 0, 1, 1, true, 32768, 8, 500);
  require(c.acc_bits == 32 && c.warps == 8 && c.shared_bytes == 500 &&
              c.device_bytes == (64 << 20) + 8 * 32769 + 12800 + 700 + 72,
          "block size");
  const auto d = sa_gpu_plan(INT32_MAX, 0, INT32_MAX, 1, false, 1LL << 31, -1, 0);
  require(d.acc_bits == 64 && d.device_bytes == INT64_MAX && d.table_bytes > (1LL << 30),
          "saturation");
  invalid([] { sa_gpu_plan(10, 0, 1, 1, true, 9, 1, 29); },
          "the block layout needs 30 bytes of shared memory per block, the device allows 29");
  invalid([] { sa_gpu_plan(1, 1, 1, 1, false, 0, -1, 0); }, "invalid plan arguments");
}

void preconditions() {
  const Instance big = DenseSpinGlass{32769, 0};
  SaParams p{0, 0, 0, 0, 1, -1};
  SaGpuOptions opt{-1, -1, true, 3};
  const auto run = [&] { run_sa_gpu(big, p, opt); };
  invalid(run, "replicas = 0 must be at least 1");
  p.replicas = 1;
  invalid(run, "sweeps = 0 must be at least 1");
  p.sweeps = 1;
  invalid(run, "beta0 = 0 must be finite and > 0");
  p.beta0 = 1;
  invalid(run, "beta1 = 0 must be finite and >= beta0 = 1");
  p.beta1 = 1;
  invalid(run, "first_replica = -1 is negative");
  p.first_replica = 1LL << 32;
  invalid(run, "first_replica + replicas = 4294967296 + 1 exceeds 2^32");
  p.first_replica = 0;
  invalid(run, "device = -1 must be >= 0");
  opt.device = 0;
  invalid(run, "check_threads = -1 must be >= 0 (0: the default number of OpenMP threads)");
  opt.check_threads = 0;
  invalid(run, "warps = 3 must be -1 (automatic), 1, 2, 4 or 8");
  opt.warps = -1;
  invalid(run,
          "n = 32769: G8 stores the J of a DenseSpinGlass as dense INT8 "
          "and accepts n <= 32768");
  invalid([&] { run_sa_gpu(Graph{}, p); },
          "total_weight: number of spins n = 0 is outside [1, 2147483647]");
  invalid([&] { run_sa_gpu(Graph{2, {{0, 1, 134217728}}}, p); },
          "the threshold table needs 1073741832 bytes (8 S (L + 1)), more than 2^30");
  p.sweeps = 1 << 30;
  invalid([&] { run_sa_gpu(Graph{2, {{0, 1, INT32_MAX}}}, p); },
          "the threshold table needs 18446744073709551616 bytes (8 S (L + 1)), more than 2^30");
}

void host(const Instance& g22, const Instance& weighted, const Instance& complete) {
  test(H, "plan", plans);
  test(H, "preconditions", preconditions);
  const auto check = [](const Instance& g, SaParams p, int w, int bits) {
    const auto ref = run_sa_sequential(g, p);
    require(sa_dense(g) == (w > 0) && (sa_norm(g) > INT16_MAX) == (bits == 32), "layout");
    equal(ref, bits == 16 ? emulate<std::int16_t>(g, p, w) : emulate<std::int32_t>(g, p, w));
  };
  test(H, "G22", [&] { check(g22, {33, 3, 0.1, 3, 11, 100}, 0, 16); });
  test(H, "weighted", [&] { check(weighted, {7, 3, 0.0001, 3, 7, 5}, 0, 32); });
  test(H, "complete", [&] { check(complete, {5, 4, 0.3, 10, 9, 0}, 4, 16); });
  for (int w : {1, 2}) {
    for (double beta : {1e-16, 0.1, 1000.0}) {
      test(H, "dense257",
           [&] { check(DenseSpinGlass{257, 3}, {5, 4, beta, beta * 2, 3, 100}, w, 16); });
    }
  }
  test(H, "tie", [&] { check(Graph{3, {}}, {2, 3, 1, 1, 1, 4294967294LL}, 0, 16); });
}

void device(const Instance& g22, const Instance& weighted, const Instance& complete, bool quick) {
  const auto check = [](const Instance& g, int r, int s, int w, double b, double end, int first) {
    test(
        EQ,
        "n=" + std::to_string(num_spins(g)) + " R=" + std::to_string(r) + " w=" + std::to_string(w),
        [&] {
          SaParams p{r, s, b, end, 13, first};
          SaGpuReport report;
          const auto result = run_sa_gpu(g, p, {0, 2, true, w, &report});
          equal(run_sa_openmp(g, p), result);
          require(report.layout == (sa_dense(g) ? "block" : "thread") &&
                      report.table_bytes == 8 * s * (sa_norm(g) + 1) && result.threads >= 1 &&
                      result.threads <= std::min(r, 2),
                  "report or check team");
        });
  };
  check(Graph{5, {{0, 1, 1}, {1, 2, -3}}}, 33, 2, -1, 0.01, 3, 100);
  check(DenseSpinGlass{65, 1}, 1, 1, 1, 1, 10, 0);
  check(complete, 5, 2, 2, 0.3, 3, 100);
  if (quick) {
    return;
  }
  check(g22, 1024, 2, -1, 0.01, 3, 0);
  check(g22, 31, 50, 8, 0.3, 10, 100);
  check(read_rudy(std::string(SBMC_DATA_DIR) + "/gset/G81"), 130, 2, -1, 1, 3, 100);
  check(weighted, 33, 7, 1, 0.01, 3, 0);
  check(weighted, 1, 1, -1, 1, 10, 100);
  check(complete, 1024, 7, 8, 0.3, 10, 0);
  check(complete, 130, 50, 4, 0.01, 3, 100);
  for (int w : {-1, 1, 2, 4, 8}) {
    check(DenseSpinGlass{2000, 1}, 31, 2, w, 0.01, 3, 0);
    check(DenseSpinGlass{3001, 1}, 1, 7, w, 0.3, 10, 100);
  }
  for (const auto* g : {&g22, &complete}) {
    const SaParams p{33, 7, 0.01, 3, 5, 100};
    const auto reference = run_sa_gpu(*g, p);
    test(REP, "repeat", [&] { equal(reference, run_sa_gpu(*g, p)); });
    test(CHK, "compact", [&] { equal(reference, run_sa_gpu(*g, p, {0, 1, false}), false); });
  }
}

int summary(int status) {
  for (int i = H; i <= CHK; ++i) {
    if (total[i]) {
      std::printf("SA_GPU_%s: %d/%d %s\n", labels[i], passed[i], total[i],
                  passed[i] == total[i] ? "PASS" : "FAIL");
      if (passed[i] != total[i]) {
        status = 1;
      }
    }
  }
  std::printf("SA_GPU_VERDICT: %s\n", status == 77 ? "SKIP" : status ? "FAIL" : "PASS");
  return status;
}
}  // namespace

int main() {
  try {
    const sbmc::Instance g22 = sbmc::read_rudy(std::string(SBMC_DATA_DIR) + "/gset/G22");
    const sbmc::Instance weighted = sample(false), complete = sample(true);
    host(g22, weighted, complete);
    if (!sbmc::gpu_device_count()) {
      return summary(77);
    }
    const char* quick = std::getenv("SBMC_SA_GPU_QUICK");
    device(g22, weighted, complete, quick && std::string_view(quick) == "1");
    return summary(0);
  } catch (const std::exception& e) {
    std::printf("ERROR %s\n", e.what());
    return summary(1);
  }
}
