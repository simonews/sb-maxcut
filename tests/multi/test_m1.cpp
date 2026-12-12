#include "multi/multi.hpp"

#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstring>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include <sbmc/error.hpp>
#include <sbmc/gpu_info.hpp>
#include <sbmc/rudy.hpp>
#include <sbmc/sparse.hpp>

namespace {

using namespace sbmc;
using namespace sbmc::multi;
using Solver = SbResult (*)(const Instance&, const SbParams&, const gpu::SbGpuOptions&, int);

Solver solver(Product p) {
  switch (p) {
    case Product::g1:
      return gpu::run_sb_gpu_fp32;
    case Product::g2:
      return gpu::run_sb_gpu_int8;
    case Product::g4:
      return gpu::run_sb_gpu_bits;
    case Product::g5:
      return gpu::run_sb_gpu_sparse;
  }
  throw std::logic_error("unexpected product");
}

void require(bool ok, const std::string& detail) {
  if (!ok) {
    throw std::runtime_error(detail);
  }
}

template <class F>
void rejects(F fn, std::string_view expected) {
  try {
    fn();
  } catch (const InvalidArgument& error) {
    require(error.what() == expected, error.what());
    return;
  }
  throw std::runtime_error("expected InvalidArgument: " + std::string(expected));
}

struct Tally {
  int passed = 0;
  int total = 0;
};

template <class F>
void check(const Context& ctx, Tally& t, std::string_view label, F fn) {
  int local = 1, all = 0;
  std::string message;
  try {
    fn();
  } catch (const std::exception& error) {
    local = 0;
    message = error.what();
  }
  MPI_Allreduce(&local, &all, 1, MPI_INT, MPI_MIN, ctx.comm);
  ++t.total;
  t.passed += all;
  if (ctx.rank == 0) {
    std::cout << label << ": " << (all ? "PASS" : "FAIL");
    if (!all) {
      std::cout << " " << (message.empty() ? "failed on another rank" : message);
    }
    std::cout << '\n';
  }
}

void host(const Context& ctx, Tally& t) {
  check(ctx, t, "H partition", [&] {
    for (int r = 1; r <= 40; ++r) {
      for (int size = 1; size <= std::min(r, 5); ++size) {
        int first = 0;
        for (int rank = 0; rank < size; ++rank) {
          const auto range = replica_range(r, size, rank);
          require(range.first == first && range.count == r / size + (rank < r % size),
                  "wrong range");
          first += range.count;
        }
        require(first == r, "ranges do not cover the replicas");
      }
    }
    rejects([] { replica_range(1, 0, 0); }, "replica_range: size must be at least 1");
    rejects([] { replica_range(2, 2, -1); }, "replica_range: rank is outside [0, size)");
    rejects([] { replica_range(2, 2, 2); }, "replica_range: rank is outside [0, size)");
    rejects([] { replica_range(1, 2, 0); }, "replica_range: replicas must be at least size");
    for (Product p : {Product::g1, Product::g2, Product::g4, Product::g5}) {
      require(product_of(product_name(p)) == p, "product did not round-trip");
    }
    rejects([] { product_of("g3"); }, "unknown product g3: allowed g1, g2, g4, g5");
  });
  check(ctx, t, "H context", [&] {
    int rank = -1, size = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    const int devices = gpu_device_count();
    require(ctx.rank == rank && ctx.size == size && ctx.local_size == size &&
                ctx.local_rank == rank && ctx.device == (devices == 0 ? 0 : rank % devices),
            "incorrect context on one node");
  });
  check(ctx, t, "H M1 options", [&] {
    const Instance inst = DenseSpinGlass{4, 1};
    SbParams p;
    M1Options o;
    p.replicas = ctx.size - 1;
    rejects([&] { run_m1(ctx, inst, p, o, 1); },
            "run_m1: replica_range: replicas must be at least size");
    p.replicas = ctx.size;
    rejects([&] { run_m1(ctx, inst, p, o, 1); },
            "run_m1: trace_steps must be 0: M1 does not gather traces");
    gpu::SbGpuReport report;
    o.gpu.report = &report;
    rejects([&] { run_m1(ctx, inst, p, o); },
            "run_m1: options.gpu.report must be null: M1 gathers rank reports");
    o.gpu.report = nullptr;
    o.fail_rank = ctx.size;
    rejects([&] { run_m1(ctx, inst, p, o); }, "run_m1: fail_rank must be in [-1, size)");
    o.fail_rank = -1;
    p.first_replica = -1;
    rejects([&] { run_m1(ctx, inst, p, o); }, "run_m1: first_replica = -1 is negative");
    p.first_replica = std::int64_t{1} << 32;
    rejects([&] { run_m1(ctx, inst, p, o); }, "run_m1: first_replica + replicas = 4294967296 + " +
                                                  std::to_string(ctx.size) + " exceeds 2^32");
  });
}

template <class T>
bool bits_equal(const std::vector<T>& a, const std::vector<T>& b) {
  return a.size() == b.size() &&
         (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0);
}

void compare(const SbResult& a, const SbResult& b) {
  require(a.n == b.n && a.replicas == b.replicas && a.first_replica == b.first_replica &&
              a.steps == b.steps && a.total_weight == b.total_weight &&
              std::bit_cast<std::uint32_t>(a.c0) == std::bit_cast<std::uint32_t>(b.c0),
          "global result metadata");
  require(a.per_replica.size() == b.per_replica.size(), "number of results");
  for (std::size_t k = 0; k < a.per_replica.size(); ++k) {
    const auto& x = a.per_replica[k];
    const auto& y = b.per_replica[k];
    require(x.best_energy == y.best_energy && x.best_cut == y.best_cut &&
                x.best_step == y.best_step && x.final_cut == y.final_cut,
            "per-replica result at r=" + std::to_string(k));
  }
  require(bits_equal(a.best_spins, b.best_spins), "best_spins");
  require(bits_equal(a.final_x, b.final_x) && bits_equal(a.final_y, b.final_y), "final state");
  require(a.trace_steps == 0 && a.trace_x.empty() && a.trace_y.empty(), "unexpected trace");
}

void trajectories(const Context& ctx, Tally& t, const Instance& inst, std::string_view name,
                  const std::vector<Product>& products, gpu::SbGpuCheck mode) {
  for (Product product : products) {
    for (int replicas : {ctx.size, 33, 130}) {
      for (std::int64_t first : {0, 4096}) {
        const auto label = "T9 " + std::string(name) + " " + product_name(product) +
                           " R=" + std::to_string(replicas) + " first=" + std::to_string(first);
        check(ctx, t, label, [&] {
          SbParams p;
          p.replicas = replicas;
          p.first_replica = first;
          p.steps = 50;
          p.dt = name == "dense" ? 1.25f : 0.5f;
          p.seed = 7;
          M1Options o;
          o.product = product;
          o.gather_final_state = true;
          o.gather_spins = true;
          o.gpu.check = mode;
          auto result = run_m1(ctx, inst, p, o);
          if (ctx.rank != 0) {
            require(result.ranks.empty() && result.result.per_replica.empty() &&
                        result.solve_ms == 0 && result.comm_ms == 0,
                    "non-root output");
            return;
          }
          gpu::SbGpuOptions gpu = o.gpu;
          gpu.device = ctx.device;
          const auto ref = solver(product)(inst, p, gpu, 0);
          compare(result.result, ref);
          require(result.ranks.size() == static_cast<std::size_t>(ctx.size), "rank report count");
          SolveTimes maxima;
          int threads = 0;
          for (int r = 0; r < ctx.size; ++r) {
            const auto part = replica_range(replicas, ctx.size, r);
            const auto& report = result.ranks[r];
            require(report.rank == r && report.replicas == part.count &&
                        report.first_replica == first + part.first && !report.gpu_name.empty(),
                    "rank report");
            threads = std::max(threads, report.threads);
            maxima.prep_ms = std::max(maxima.prep_ms, report.times.prep_ms);
            maxima.run_ms = std::max(maxima.run_ms, report.times.run_ms);
            maxima.check_ms = std::max(maxima.check_ms, report.times.check_ms);
          }
          require(result.result.threads == threads &&
                      result.result.times.prep_ms == maxima.prep_ms &&
                      result.result.times.run_ms == maxima.run_ms &&
                      result.result.times.check_ms == maxima.check_ms &&
                      result.solve_ms >= result.comm_ms && result.comm_ms >= 0,
                  "global timings");
        });
      }
    }
  }
}

void error_protocol(const Context& ctx, Tally& t, const Instance& inst) {
  if (ctx.size < 2) {
    return;
  }
  SbParams p;
  p.replicas = ctx.size;
  p.steps = 2;
  p.dt = 0.5f;
  M1Options o;
  o.fail_rank = ctx.size - 1;
  check(ctx, t, "ERR propagation", [&] {
    try {
      run_m1(ctx, inst, p, o);
    } catch (const Error& error) {
      const auto expected = "run_m1: rank " + std::to_string(o.fail_rank) +
                            (ctx.rank == 0 ? ": injected failure" : " failed");
      require(error.what() == expected, error.what());
      return;
    }
    throw std::runtime_error("injected failure was lost");
  });
  o.fail_rank = -1;
  check(ctx, t, "ERR subsequent run", [&] {
    const auto restored = run_m1(ctx, inst, p, o);
    if (ctx.rank == 0) {
      require(restored.result.replicas == p.replicas && restored.result.best_spins.empty() &&
                  restored.result.final_x.empty() && restored.result.final_y.empty(),
              "wrong result after recovery");
    }
  });
}

int tests(const Context& ctx) {
  Tally h, t9, err, inputs;
  host(ctx, h);
  const int local = gpu_device_count() > 0;
  int gpu = 0;
  MPI_Allreduce(&local, &gpu, 1, MPI_INT, MPI_MIN, ctx.comm);
  if (gpu) {
    Instance g1, sparse;
    check(ctx, inputs, "T9 inputs", [&] {
      g1 = read_rudy(std::string(SBMC_DATA_DIR) + "/gset/G1");
      sparse = diluted_spin_glass(1031, 7, density_threshold(0.05));
    });
    if (inputs.passed == inputs.total) {
      const auto device = gpu::SbGpuCheck::device;
      const std::vector<Product> all = {Product::g1, Product::g2, Product::g4, Product::g5};
      trajectories(ctx, t9, g1, "G1", all, device);
      trajectories(ctx, t9, DenseSpinGlass{1031, 7}, "dense",
                   {Product::g1, Product::g2, Product::g4}, device);
      trajectories(ctx, t9, sparse, "sparse", all, device);
      trajectories(ctx, t9, g1, "G1 host", {Product::g2}, gpu::SbGpuCheck::host);
      error_protocol(ctx, err, g1);
    }
  }
  const bool failed = h.passed != h.total || t9.passed != t9.total || err.passed != err.total ||
                      inputs.passed != inputs.total;
  if (ctx.rank == 0) {
    std::cout << "M1_SUMMARY: H=" << h.passed << "/" << h.total << " T9=" << t9.passed << "/"
              << t9.total << " ERR=" << err.passed << "/" << err.total << '\n';
    std::cout << "M1_VERDICT: " << (failed ? "FAIL" : gpu ? "PASS" : "SKIP") << '\n';
  }
  return failed ? 1 : gpu ? 0 : 77;
}

}  // namespace

int main(int argc, char** argv) {
  if (MPI_Init(&argc, &argv) != MPI_SUCCESS) {
    return 1;
  }
  const int status = tests(make_context(MPI_COMM_WORLD));
  MPI_Finalize();
  return status;
}
