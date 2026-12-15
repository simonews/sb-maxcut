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

Graph chain(bool ring, int weight = 1) {
  Graph g{1000, {}};
  for (int i = 0; i < 999; ++i) {
    g.edges.push_back({i, i + 1, i % 2 ? -weight : weight});
    if (i == 0 && ring) {
      g.edges.push_back({0, 999, -weight});
    }
  }
  return g;
}

void distinct(const Instance& inst) {
  const auto matrix = sa_matrix(inst, false);
  for (int i = 0; i < matrix.n; ++i) {
    int previous = -1;
    for (auto a = matrix.begin[i]; a < matrix.begin[i + 1]; ++a) {
      const auto c = matrix.column[a];
      if (c <= previous || c == i || c >= matrix.n) {
        throw std::runtime_error("invalid CSR columns");
      }
      previous = c;
    }
  }
}

// Force the first flip. The sign of spin 1 stays put, but its prefetched field would
// be stale by +2 because J_01 = -1 and s_0 = +1.
void correction(const Instance& inst) {
  const auto matrix = sa_matrix(inst, false);
  const auto j = matrix.view();
  std::vector<Spin> signs(j.n, 1);
  std::vector<std::int8_t> fields(j.n);
  for (int i = 0; i < j.n; ++i) {
    fields[i] = static_cast<std::int8_t>(sa_field(j, signs.data(), 1, i));
  }
  const int old = fields[1];
  auto next = fields[1];
  sa_neighbors(j, fields.data(), 1, j.begin[0], j.begin[1], 0, -2, next);
  signs[0] = -1;
  require(next == old + 2 && next == fields[1] && next == sa_field(j, signs.data(), 1, 1),
          "incorrect prefetch correction");
}

void packed() {
  for (int d : {-2, 2}) {
    for (int w = -127; w <= 127; ++w) {
      const std::int8_t weights[4] = {static_cast<Spin>(w), static_cast<Spin>(-w), -127, 127};
      for (int start : {-32768, -1, 0, 32767}) {
        alignas(4) std::int16_t h[4];
        int expected[4];
        for (int i = 0; i < 4; ++i) {
          const int delta = weights[i] * d;
          const int value =
              std::clamp(start, INT16_MIN - std::min(delta, 0), INT16_MAX - std::max(delta, 0));
          h[i] = static_cast<std::int16_t>(value);
          expected[i] = value + delta;
        }
        sa_four(h, weights, d);
        require(std::equal(h, h + 4, expected), "packed versus scalar");
      }
    }
  }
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
  std::vector<Acc> fields(j.ld ? sa_n4(n) * p.replicas : n * p.replicas);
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
    auto* h = fields.data() + (j.ld ? r * sa_n4(n) : r);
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
      const auto* row = table.data() + k * pitch;
      if (!j.ld) {
        Spin* snapshot = replay ? nullptr : starts[1 - z.slot].data();
        sa_thread_sweep(j, s, h, stride, snapshot, 1, z, p.seed, global, k, end, row);
        return;
      }
      U32x4 words[32]{};
      for (int i = 0; i < end; ++i) {
        const auto a = std::int64_t{i} * stride;
        if (!replay) {
          starts[1 - z.slot][i] = s[a];
        }
        const auto proposal = static_cast<std::uint64_t>(k * n + i);
        if (!i || (proposal & 127u) == 0) {
          for (int t = 0; t < 32; ++t) {
            words[t] = sa_lane_words(p.seed, global, proposal, t);
          }
        }
        const auto word = sa_component(words[sa_source(proposal)], proposal);
        if (word != sa_acceptance_word(p.seed, global, k * n + i)) {
          throw std::runtime_error("Philox block");
        }
        const int d = sa_decide(z, s[a], h[a], word, row, k, i);
        if (d) {
          s[a] = static_cast<Spin>(-s[a]);
          for (int t = 0; t < width; ++t) {
            sa_dense_update(j, h, i, d, t, width);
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
  for (auto [n, w] : {std::pair{1000, 2}, {2048, 2}, {2049, 2}, {5000, 4}, {20000, 8}}) {
    const auto b = sa_gpu_plan(n, 0, 1, 1, true, n - 1, -1, 65536);
    require(b.layout == "block" && b.warps == w && b.shared_bytes == 3 * ((n + 3) / 4 * 4) &&
                b.table_bytes == 8 * n && b.acc_bits == 16,
            "automatic warps");
  }
  for (int r : {1024, 2048, 2049, 4096}) {
    for (int n : {2000, 2048, 2049}) {
      const auto plan = sa_gpu_plan(n, 0, r, 50, true, n - 1, -1, 65536);
      require(plan.warps == (n <= 2048 && r > 2048 ? 1 : 2), "automatic batch boundary");
    }
  }
  const auto c = sa_gpu_plan(100, 0, 1, 1, true, 32768, 8, 500);
  require(c.acc_bits == 32 && c.warps == 8 && c.shared_bytes == 500 &&
              c.device_bytes == (64 << 20) + 8 * 32769 + 12800 + 700 + 72,
          "block size");
  const auto d = sa_gpu_plan(INT32_MAX, 0, INT32_MAX, 1, false, 1LL << 31, -1, 0);
  require(d.acc_bits == 64 && d.device_bytes == INT64_MAX && d.table_bytes > (1LL << 30),
          "saturation");
  for (auto [norm, bits] : {std::pair<std::int64_t, int>{127, 8},
                            {128, 16},
                            {32767, 16},
                            {32768, 32},
                            {INT32_MAX, 32},
                            {1LL << 31, 64}}) {
    for (bool dense : {false, true}) {
      const auto plan = sa_gpu_plan(257, 0, 1, 1, dense, norm, -1, 4096);
      require(plan.acc_bits == bits && plan.shared_bytes == (dense ? 260 * (1 + bits / 8) : 0),
              "accumulator or padding");
    }
  }
  const auto small = sa_gpu_plan(10, 4, 33, 3, false, 127, -1, 0);
  require(small.device_bytes == (64 << 20) + 3072 + 88 + 64 + 48 + 330 * 4 + 33 * 72,
          "CSR int8 size");
  require(sa_replay_slots(128) == 8 && sa_replay_slots(129) == 7 && sa_replay_slots(1024) == 1 &&
              sa_replay_slots(1025) == 0,
          "replay cache capacity");
  invalid([] { sa_gpu_plan(10, 0, 1, 1, true, 9, 1, 23); },
          "the block layout needs 24 bytes of shared memory per block, the device allows 23");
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
  test(H, "packed", packed);
  const auto check = [](const Instance& g, SaParams p, int w, int bits) {
    if (std::holds_alternative<Graph>(g)) {
      distinct(g);
    }
    const auto ref = run_sa_sequential(g, p);
    const auto plan =
        sa_gpu_plan(ref.n, 0, p.replicas, p.sweeps, sa_dense(g), sa_norm(g), w ? w : -1, INT64_MAX);
    require(sa_dense(g) == (w > 0) && plan.acc_bits == bits, "layout");
    if (bits == 8) {
      equal(ref, emulate<std::int8_t>(g, p, w));
    } else if (bits == 16) {
      equal(ref, emulate<std::int16_t>(g, p, w));
    } else {
      equal(ref, emulate<std::int32_t>(g, p, w));
    }
  };
  test(H, "G22", [&] { check(g22, {33, 3, 0.1, 3, 11, 100}, 0, 8); });
  test(H, "G81", [&] {
    check(read_rudy(std::string(SBMC_DATA_DIR) + "/gset/G81"), {5, 2, 1, 3, 13, 100}, 0, 8);
  });
  for (bool ring : {false, true}) {
    test(H, ring ? "ring" : "path", [&] {
      const Instance g = chain(ring);
      correction(g);
      check(g, {7, 7, 0.01, 3, 1, 100}, 0, 8);
    });
  }
  for (int w : {5, 200, 512}) {
    test(H, "weighted ring",
         [&] { check(chain(true, w), {5, 3, 0.001, 3, 1, 100}, 0, w == 5 ? 8 : 16); });
  }
  test(H, "dense65", [&] { check(DenseSpinGlass{65, 1}, {3, 4, 0.1, 3, 1, 0}, 1, 8); });
  test(H, "tiny",
       [&] { check(Graph{5, {{0, 1, 1}, {1, 2, -3}}}, {33, 2, 0.01, 3, 13, 100}, 0, 8); });
  test(H, "weighted", [&] { check(weighted, {7, 3, 0.0001, 3, 7, 5}, 0, 32); });
  test(H, "complete", [&] { check(complete, {5, 4, 0.3, 10, 9, 0}, 4, 16); });
  for (int w : {1, 2, 4, 8}) {
    for (double beta : {1e-16, 0.1, 1000.0}) {
      test(H, "dense257",
           [&] { check(DenseSpinGlass{257, 3}, {5, 4, beta, beta * 2, 3, 100}, w, 16); });
    }
  }
  test(H, "tie", [&] { check(Graph{3, {}}, {2, 3, 1, 1, 1, 4294967294LL}, 0, 8); });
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
          const auto norm = sa_norm(g);
          const int bits = norm <= 127 ? 8 : norm <= 32767 ? 16 : 32;
          require(report.acc_bits == bits && report.layout == (sa_dense(g) ? "block" : "thread") &&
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
  check(chain(false), 257, 7, -1, 0.01, 3, 0);
  check(chain(true), 33, 7, -1, 0.01, 3, 100);
  check(chain(true, 5), 130, 7, -1, 0.01, 3, 100);
  check(chain(false, 200), 257, 7, -1, 0.001, 3, 100);
  check(chain(false, 512), 31, 7, -1, 0.001, 3, 100);
  check(read_rudy(std::string(SBMC_DATA_DIR) + "/gset/G81"), 33, 2, -1, 0.01, 3, 0);
  check(g22, 1024, 2, -1, 0.01, 3, 0);
  check(g22, 31, 50, 8, 0.3, 10, 100);
  check(read_rudy(std::string(SBMC_DATA_DIR) + "/gset/G81"), 130, 2, -1, 1, 3, 100);
  check(weighted, 33, 7, 1, 0.01, 3, 0);
  check(weighted, 1, 1, -1, 1, 10, 100);
  check(complete, 1024, 7, 8, 0.3, 10, 0);
  check(complete, 130, 50, 4, 0.01, 3, 100);
  for (int w : {-1, 1, 2, 4, 8}) {
    check(DenseSpinGlass{257, 1}, 5, 7, w, 0.01, 3, 100);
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
