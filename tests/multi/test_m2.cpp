// Local layout and validation, exact block products, T9 against G2 and collective recovery.
// Run under mpiexec with --exchange mpi (shared GPU allowed) or nccl (distinct devices).
#include "multi/m2.hpp"

#include "gpu/dense_gen.hpp"
#include "gpu/sb_bits.hpp"
#include "gpu/sb_int8.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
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
  check(ctx, t, "H layout", [&] {
    for (int n = 1; n <= 1000; ++n) {
      for (int p = 1; p <= 4; ++p) {
        int covered = 0;
        for (int h = 0; h < p; ++h) {
          const auto l = m2_layout(n, p, h);
          require(l.padded >= n && l.padded - n < 128 * p && l.rows % 128 == 0 &&
                      l.rows * p == l.padded && l.first == h * l.rows &&
                      l.real == std::min<std::int64_t>(n - covered, l.rows) &&
                      l.offset(h, 33) == l.first * 33,
                  "partition or sign offset");
          covered += static_cast<int>(l.real);
        }
        require(covered == n, "incomplete partition");
      }
    }
    require(m2_layout(200, 3, 2).real == 0, "empty rank");
    rejects([] { m2_layout(INT32_MAX, 1, 0); }, "run_m2: N_pad = 2147483648 exceeds 2^31 - 1");
  });
  const Instance inst = DenseSpinGlass{200, 3};
  const auto plan = [&](const Instance& i, SbParams p, M2Options o, int trace = 0) {
    return sbmc::multi::detail::m2_plan(ctx, i, p, o, trace);
  };
  check(ctx, t, "H M3 validation", [&] {
    SbParams p;
    M2Options o;
    const auto attempt = [&] { plan(inst, p, o); };
    o.replica_blocks = 0;
    o.fail_rank = ctx.size;
    rejects(attempt, "run_m2: fail_rank must be in [-1, size)");
    o.fail_rank = -1;
    const auto rows = m2_layout(200, ctx.size, ctx.rank).rows;
    p.replicas = static_cast<int>(INT32_MAX / (4 * rows)) + 1;
    rejects(attempt, "run_m2: 4 N_loc R = 2147483648 exceeds 2^31 - 1");
    p.replicas = 8;
    rejects(attempt, "run_m2: replica_blocks = 0 must be at least 1");
    o.replica_blocks = -1;
    rejects(attempt, "run_m2: replica_blocks = -1 must be at least 1");
    o.replica_blocks = 3;
    rejects(attempt, "run_m2: replicas = 8 must be a multiple of replica_blocks = 3");
    p.replicas = 12;
    attempt();
  });
  check(ctx, t, "H M3 slices and bits", [&] {
    for (int n : {1, 129, 513, 1000, 2049}) {
      for (int size : {1, 2, 3, 5}) {
        for (int blocks : {1, 2, 3, 4, 8}) {
          const int rc = (blocks == 3 ? 12 : 8) / blocks;
          std::int64_t cursor = 0;
          for (int c = 0; c < blocks; ++c) {
            for (int h = 0; h < size; ++h) {
              const auto l = m2_layout(n, size, h);
              require(l.slice(c, h, rc) == cursor, "block/rank offset");
              const auto words = l.rows / 32;
              require(l.count(rc, true) == words * rc * sizeof(std::uint32_t) &&
                          l.count(rc, false) == l.count(rc, true) * 8,
                      "wire bytes");
              for (int r = 0; r < rc; ++r) {
                for (int w = 0; w < words; ++w) {
                  std::int8_t signs[32]{};
                  std::uint32_t ref = 0;
                  for (int t = 0; t < 32; ++t) {
                    if (32 * w + t < l.real) {
                      signs[t] = (cursor + t + c + h + r) % 5 < 2 ? -1 : 1;
                      if (signs[t] < 0) {
                        ref |= 1u << t;
                      }
                    }
                  }
                  const auto word = gpu::detail::sb_bits_pack_word(signs, 0);
                  require(word == ref, "negative bit or padding");
                  for (int t = 0; t < 32; ++t, ++cursor) {
                    const auto e = cursor - c * l.padded * rc;
                    require(sbmc::multi::detail::m3_sign(word, e, l.rows, rc, n) == signs[t],
                            "unpacked sign");
                  }
                }
              }
            }
          }
        }
      }
    }
  });
  check(ctx, t, "H panels", [&] {
    struct Case {
      std::int64_t rows, padded, bytes, panel, count, rest;
    };
    constexpr auto unit = 128 * 1280;
    for (const Case c :
         {Case{640, 1280, 0, 640, 1, 0}, Case{640, 1280, 1, 128, 5, 0},
          Case{640, 1280, 2 * unit - 1, 128, 5, 0}, Case{640, 1280, 2 * unit, 256, 3, 128},
          Case{640, 1280, 2 * unit + 1, 256, 3, 128}, Case{640, 1280, 6 * unit, 640, 1, 0},
          Case{384, 1152, INT64_MAX, 384, 1, 0},
          Case{48000, 48000, kM2PanelBytes, 22272, 3, 3456}}) {
      const auto a = m2_panels({c.padded, c.rows, 0, c.rows}, c.bytes);
      require(a.rows == c.panel && a.count == c.count && a.rest == c.rest, "panel geometry");
    }
    M2Options o;
    o.panel_bytes = -1;
    rejects([&] { plan(inst, {}, o); }, "run_m2: panel_bytes must be >= 0");
    SbParams p;
    const auto rows = m2_layout(200, ctx.size, ctx.rank).rows;
    p.replicas = static_cast<int>(INT32_MAX / (4 * rows));
    plan(inst, p, {});
    ++p.replicas;
    rejects([&] { plan(inst, p, {}); }, "run_m2: 4 N_loc R = 2147483648 exceeds 2^31 - 1");
  });
  check(ctx, t, "H parameters", [&] {
    SbParams p;
    M2Options o;
    const auto attempt = [&] { plan(inst, p, o); };
    p.algorithm = static_cast<SbAlgorithm>(2);
    p.replicas = p.steps = 0;
    rejects(attempt, "run_m2: algorithm 2 is neither ballistic (0) nor discrete (1)");
    p.algorithm = SbAlgorithm::ballistic;
    rejects(attempt, "run_m2: replicas = 0 must be at least 1");
    p.replicas = 1;
    rejects(attempt, "run_m2: steps = 0 must be at least 1");
    p.steps = 1;
    p.dt = p.a0 = 0;
    rejects(attempt, "run_m2: dt = 0.000000 must be finite and > 0");
    p.dt = 1;
    rejects(attempt, "run_m2: a0 = 0.000000 must be finite and > 0");
    p.a0 = 1;
    p.c0 = -1;
    rejects(attempt, "run_m2: c0 = -1.000000 must be finite and >= 0 (0: automatic)");
    p.c0 = 0;
    p.eval_every = -1;
    rejects(attempt, "run_m2: eval_every = -1 must be >= 0");
    p.eval_every = 0;
    p.first_replica = -1;
    rejects(attempt, "run_m2: first_replica = -1 is negative");
    p.first_replica = 1LL << 32;
    rejects(attempt, "run_m2: first_replica + replicas = 4294967296 + 1 exceeds 2^32");
    p.first_replica = 0;
    rejects([&] { plan(inst, p, o, 2); }, "run_m2: trace_steps = 2 is outside [0, steps = 1]");
    rejects(attempt, "run_m2: only dSB (bSB on the GPU: phase 18)");
    p.algorithm = SbAlgorithm::discrete;
    o.gpu.check_threads = -1;
    o.gpu.lt_candidates = 0;
    rejects(attempt,
            "run_m2: check_threads = -1 must be >= 0 (0: the default number of "
            "OpenMP threads)");
    o.gpu.check_threads = 0;
    rejects(attempt, "run_m2: lt_candidates = 0 is outside [1, 8]");
    o.gpu.lt_candidates = 9;
    rejects(attempt, "run_m2: lt_candidates = 9 is outside [1, 8]");
  });
  check(ctx, t, "H instance and options", [&] {
    M2Options o;
    gpu::SbGpuReport report;
    o.gpu.report = &report;
    o.fail_rank = ctx.size;
    rejects([&] { plan(Graph{0, {}}, {}, o); },
            "run_m2: total_weight: number of spins n = 0 is outside [1, 2147483647]");
    rejects([&] { plan(Graph{3, {{0, 1, 128}, {1, 1, 2}}}, {}, o); },
            "run_m2: total_weight: edge 1 (u = 1, v = 1, w = 2): expected 0 <= u < v < n = 3");
    for (int weight : {-128, 128}) {
      rejects([&] { plan(Graph{2, {{0, 1, weight}}}, {}, o); },
              "run_m2: edge 0 (u = 0, v = 1, w = " + std::to_string(weight) +
                  "): weights must fit in INT8 (|w| <= 127)");
    }
    rejects([&] { plan(DenseSpinGlass{1, 0}, {}, o); },
            "run_m2: auto_c0: n = 1: at least 2 spins are needed");
    rejects([&] { plan(inst, {}, o, 1); },
            "run_m2: trace_steps must be 0: M2 does not gather traces");
    rejects([&] { plan(inst, {}, o); },
            "run_m2: options.gpu.report must be null: M2 gathers rank reports");
    o.gpu.report = nullptr;
    rejects([&] { plan(inst, {}, o); }, "run_m2: fail_rank must be in [-1, size)");
  });
  check(ctx, t, "H INT32 row bound", [&] {
    // The local validator does not communicate. Build the large star only once per job.
    if (ctx.rank == 0) {
      constexpr int degree = INT32_MAX / 127 + 1;
      Instance star = Graph{degree + 1, {}};
      auto& edges = std::get<Graph>(star).edges;
      edges.reserve(degree);
      for (int i = 1; i <= degree; ++i) {
        edges.push_back({0, i, 127});
      }
      rejects([&] { plan(star, {}, {}); },
              "run_m2: L = max_i sum_j |J_ij| = " + std::to_string(127LL * degree) +
                  " exceeds 2^31 - 1: the INT32 product would not be exact");
    }
  });
  check(ctx, t, "H dense beyond G2 host limit", [&] {
    SbParams p;
    p.c0 = 1.0f;
    const Instance dense = DenseSpinGlass{40000, 1};
    rejects([&] { gpu::run_sb_gpu_int8(dense, p); },
            "run_sb_gpu_int8: n = 40000: the final check uses the INT8 rows of a "
            "DenseSpinGlass on the host and accepts n <= 32768");
    const auto large = plan(dense, p, {});
    require(large.layout.padded >= 40000, "dense limit");
  });
}

void product(const Context& ctx, Tally& t) {
  check(ctx, t, "PROD all candidates", [&] {
    constexpr int r = 33;
    const DenseSpinGlass g{1031, 7};
    const auto l = m2_layout(g.n, ctx.size, ctx.rank);
    const auto n = gpu::sb_fp32_padded(g.n);
    SBMC_CUDA_CHECK(cudaSetDevice(ctx.device));
    gpu::Stream stream;
    gpu::CublasLtHandle handle;
    gpu::LtInt8Field reference(handle.get(), n, r, 8);
    sbmc::multi::detail::BlockField blocks(l, r, 8);
    auto j = gpu::upload_dense_j_int8(g, n);
    gpu::DeviceBuffer<std::int8_t> local(l.rows * l.padded), signs(n * r), packed(l.padded * r);
    gpu::DeviceBuffer<std::int32_t> ref(n * r), field(l.rows * r);
    gpu::DeviceBuffer<unsigned char> work(gpu::kSbInt8WorkspaceBytes);
    std::vector<std::int8_t> a(signs.size()), b(packed.size());
    std::vector<std::int32_t> expected(ref.size()), actual(field.size());
    for (int k = 0; k < r; ++k) {
      for (int i = 0; i < g.n; ++i) {
        const auto h = static_cast<int>(i / l.rows);
        const auto at = l.offset(h, r) + k * l.rows + i % l.rows;
        a[k * n + i] = b[at] = ((i * 13 + k * 7) % 17 < 8) ? -1 : 1;
      }
    }
    gpu::copy_to_device_async(signs, std::span<const std::int8_t>(a), stream);
    gpu::copy_to_device_async(packed, std::span<const std::int8_t>(b), stream);
    gpu::generate_dense_j_int8(g, l.first, l.first + l.rows, l.padded, local.data(), stream.get());
    reference.run(0, j.data(), signs.data(), ref.data(), work.data(), stream.get());
    gpu::copy_to_host_async(std::span(expected), ref, stream);
    for (int k = 0; k < blocks.candidates(); ++k) {
      blocks.run(k, local.data(), packed.data(), field.data(), stream.get());
      gpu::copy_to_host_async(std::span(actual), field, stream);
      SBMC_CUDA_CHECK(cudaStreamSynchronize(stream.get()));
      for (int col = 0; col < r; ++col) {
        for (int i = 0; i < l.rows; ++i) {
          const int value = i < l.real ? expected[col * n + l.first + i] : 0;
          if (actual[col * l.rows + i] != value) {
            throw std::runtime_error("field differs for candidate " + std::to_string(k));
          }
        }
      }
    }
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
                  std::string_view backend, gpu::SbGpuCheck mode,
                  std::int64_t bytes = kM2PanelBytes) {
  const auto l = m2_layout(num_spins(inst), ctx.size, ctx.rank);
  for (int replicas : {1, 33, 130}) {
    for (std::int64_t first : {0, 4096}) {
      if (bytes != kM2PanelBytes && (replicas != 33 || first != 0)) {
        continue;
      }
      const auto label = "T9 " + std::string(name) + " R=" + std::to_string(replicas) +
                         " first=" + std::to_string(first) + " limit=" + std::to_string(bytes);
      check(ctx, t, label, [&] {
        SbParams p;
        p.replicas = replicas;
        p.first_replica = first;
        p.steps = 50;
        p.dt = name.starts_with("dense") ? 1.25f : 0.5f;
        p.seed = 7;
        M2Options o;
        o.gather_final_state = o.gather_spins = o.gpu.keep_final_state = true;
        o.gpu.check = mode;
        o.panel_bytes = bytes;
        auto ex = make_exchange(ctx, backend, replicas, l.rows * replicas);
        const auto result = run_m2(ctx, *ex, inst, p, o);
        if (ctx.rank != 0) {
          require(result.ranks.empty() && result.result.per_replica.empty() &&
                      result.solve_ms == 0 && result.comm_ms == 0,
                  "non-root output");
          return;
        }
        o.gpu.device = ctx.device;
        compare(result.result, gpu::run_sb_gpu_int8(inst, p, o.gpu));
        require(result.ranks.size() == static_cast<std::size_t>(ctx.size), "rank report count");
        SolveTimes maxima;
        double comm = 0;
        for (int r = 0; r < ctx.size; ++r) {
          const auto& rank = result.ranks[r];
          require(rank.rank == r && rank.replicas == replicas && rank.first_replica == first &&
                      !rank.gpu_name.empty() && rank.report.product == "lt_int8_blocks" &&
                      rank.report.chosen >= 0 && rank.report.chosen < rank.report.candidates,
                  "rank report");
          const auto panels = m2_panels(l, bytes);
          require(rank.rest_algorithm.empty() == (panels.rest == 0) &&
                      rank.rest_algorithm.find(' ') == std::string::npos,
                  "remainder algorithm");
          require(rank.comm_ms >= 0 && std::isfinite(rank.comm_ms), "COMM_MS");
          maxima.prep_ms = std::max(maxima.prep_ms, rank.times.prep_ms);
          maxima.run_ms = std::max(maxima.run_ms, rank.times.run_ms);
          maxima.check_ms = std::max(maxima.check_ms, rank.times.check_ms);
          comm = std::max(comm, rank.comm_ms);
        }
        require(result.result.times.prep_ms == maxima.prep_ms &&
                    result.result.times.run_ms == maxima.run_ms &&
                    result.result.times.check_ms == maxima.check_ms && result.comm_ms == comm &&
                    result.result.threads >= 1,
                "global timings");
      });
    }
  }
}

void m3_cases(const Context& ctx, Tally& t, const Instance& inst, std::string_view name,
              std::string_view backend, gpu::SbGpuCheck mode) {
  const auto l = m2_layout(num_spins(inst), ctx.size, ctx.rank);
  for (int c : {1, 2, 4, 8, 3}) {
    SbParams p;
    p.replicas = c == 3 ? 12 : 8;
    p.first_replica = 4096;
    p.steps = c == 3 ? 10 : 9;
    p.dt = name.starts_with("dense") ? 1.25f : 0.5f;
    p.seed = 7;
    const int rc = p.replicas / c;
    for (bool bits : {false, true}) {
      const auto label = "M3 " + std::string(name) + " R=" + std::to_string(p.replicas) +
                         " C=" + std::to_string(c) + (bits ? " bits" : " bytes") +
                         (mode == gpu::SbGpuCheck::device ? " device" : " host");
      check(ctx, t, label, [&] {
        M2Options o;
        o.gather_final_state = o.gather_spins = o.gpu.keep_final_state = true;
        o.gpu.check = mode;
        o.gpu.device = ctx.device;
        o.replica_blocks = c;
        o.sign_bits = bits;
        if (c == 3 && name == "dense2049") {
          o.panel_bytes = 1;
        }
        auto ex = make_exchange(ctx, backend, rc, l.count(rc, bits));
        const auto result = run_m2(ctx, *ex, inst, p, o);
        if (!ctx.rank) {
          compare(result.result, gpu::run_sb_gpu_int8(inst, p, o.gpu));
          require(std::isfinite(result.comm_ms) && result.comm_ms >= 0, "M3 comm_ms");
        } else {
          require(result.ranks.empty() && result.result.per_replica.empty(), "M3 non-root");
        }
      });
    }
  }
}

void error_protocol(const Context& ctx, Tally& t, const Instance& inst, std::string_view backend) {
  if (ctx.size < 2) {
    return;
  }
  SbParams p;
  p.replicas = ctx.size;
  p.steps = 2;
  p.dt = 0.5f;
  M2Options o;
  const auto l = m2_layout(num_spins(inst), ctx.size, ctx.rank);
  std::unique_ptr<Exchange> ex;
  check(ctx, t, "ERR setup",
        [&] { ex = make_exchange(ctx, backend, p.replicas, l.rows * p.replicas); });
  if (t.passed != t.total) {
    return;
  }
  o.fail_rank = ctx.size - 1;
  check(ctx, t, "ERR propagation", [&] {
    try {
      run_m2(ctx, *ex, inst, p, o);
    } catch (const Error& error) {
      const auto expected = "run_m2: rank " + std::to_string(o.fail_rank) +
                            (ctx.rank == 0 ? ": injected failure" : " failed");
      require(error.what() == expected, error.what());
      return;
    }
    throw std::runtime_error("injected failure was lost");
  });
  o.fail_rank = -1;
  check(ctx, t, "ERR subsequent run", [&] {
    const auto restored = run_m2(ctx, *ex, inst, p, o);
    if (ctx.rank == 0) {
      require(restored.result.replicas == p.replicas && restored.result.best_spins.empty() &&
                  restored.result.final_x.empty() && restored.result.final_y.empty(),
              "wrong result after recovery");
    }
  });
}

int tests(const Context& ctx, std::string_view backend) {
  Tally h, t9, err, inputs, prod, panel;
  Tally m3_device, m3_host, m3_input;
  host(ctx, h);
  const int local = gpu_device_count() > 0;
  int gpu = 0;
  MPI_Allreduce(&local, &gpu, 1, MPI_INT, MPI_MIN, ctx.comm);
  if (gpu) {
    Instance g22, partial;
    check(ctx, m3_input, "M3 inputs", [&] {
      g22 = read_rudy(std::string(SBMC_DATA_DIR) + "/gset/G22");
      partial = diluted_spin_glass(1031, 7, density_threshold(0.05));
    });
    if (m3_input.passed == m3_input.total) {
      for (auto mode : {gpu::SbGpuCheck::device, gpu::SbGpuCheck::host}) {
        auto& t = mode == gpu::SbGpuCheck::device ? m3_device : m3_host;
        m3_cases(ctx, t, DenseSpinGlass{1000, 7}, "dense1000", backend, mode);
        m3_cases(ctx, t, DenseSpinGlass{2049, 7}, "dense2049", backend, mode);
        m3_cases(ctx, t, g22, "G22", backend, mode);
        m3_cases(ctx, t, partial, "partial", backend, mode);
      }
    }
    product(ctx, prod);
    Instance g1, sparse;
    check(ctx, inputs, "T9 inputs", [&] {
      g1 = read_rudy(std::string(SBMC_DATA_DIR) + "/gset/G1");
      sparse = diluted_spin_glass(1031, 7, density_threshold(0.05));
    });
    if (inputs.passed == inputs.total) {
      const auto device = gpu::SbGpuCheck::device;
      trajectories(ctx, t9, g1, "G1", backend, device);
      trajectories(ctx, t9, DenseSpinGlass{1031, 7}, "dense1031", backend, device);
      trajectories(ctx, t9, DenseSpinGlass{200, 3}, "dense200", backend, device);
      trajectories(ctx, t9, sparse, "sparse", backend, device);
      trajectories(ctx, t9, g1, "G1 host", backend, gpu::SbGpuCheck::host);
      const auto split = [&](const Instance& inst, std::string_view name) {
        const auto l = m2_layout(num_spins(inst), ctx.size, ctx.rank);
        // Leave a 128-row tail for the registered process counts (1, 2, 3).
        const auto limit = (l.rows - 128) * l.padded;
        for (auto bytes : {std::int64_t{1}, limit, std::int64_t{0}}) {
          trajectories(ctx, panel, inst, name, backend, device, bytes);
        }
      };
      split(g1, "G1");
      split(DenseSpinGlass{1031, 7}, "dense1031");
      error_protocol(ctx, err, g1, backend);
    }
  }
  const bool m3_failed = m3_input.passed != m3_input.total || m3_device.passed != m3_device.total ||
                         m3_host.passed != m3_host.total;
  const bool failed = h.passed != h.total || t9.passed != t9.total || err.passed != err.total ||
                      inputs.passed != inputs.total || prod.passed != prod.total ||
                      panel.passed != panel.total;
  if (ctx.rank == 0) {
    std::cout << "M2_SUMMARY: H=" << h.passed << "/" << h.total << " T9=" << t9.passed << "/"
              << t9.total << " PROD=" << prod.passed << "/" << prod.total << " ERR=" << err.passed
              << "/" << err.total << " PANEL=" << panel.passed << "/" << panel.total << '\n';
    std::cout << "M2_VERDICT: " << (failed ? "FAIL" : gpu ? "PASS" : "SKIP") << '\n';
  }
  if (ctx.rank == 0) {
    std::cout << "M3_SUMMARY: DEVICE=" << m3_device.passed << "/" << m3_device.total
              << " HOST=" << m3_host.passed << "/" << m3_host.total << '\n';
    std::cout << "M3_VERDICT: " << (m3_failed ? "FAIL" : gpu ? "PASS" : "SKIP") << '\n';
  }
  return failed || m3_failed ? 1 : gpu ? 0 : 77;
}

}  // namespace

int main(int argc, char** argv) {
  if (MPI_Init(&argc, &argv) != MPI_SUCCESS) {
    return 1;
  }
  const auto ctx = make_context(MPI_COMM_WORLD);
  const std::string_view backend = argc == 3 ? argv[2] : "";
  int status = 2;
  if (argc == 3 && std::string_view(argv[1]) == "--exchange" &&
      (backend == "mpi" || (SBMC_WITH_NCCL && backend == "nccl"))) {
    status = tests(ctx, backend);
  } else if (ctx.rank == 0) {
    std::cerr << "usage: test_m2 --exchange mpi|nccl (nccl requires SBMC_ENABLE_NCCL)\n";
  }
  MPI_Finalize();
  return status;
}
