// G8: C2 layout and host thresholds, ordered CUDA work and independent direct checks.
#include "gpu/sa_gpu.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <span>
#include <unordered_map>

#include <omp.h>

#include <sbmc/gpu_info.hpp>

#include "gpu/resources.hpp"

namespace sbmc::gpu {
namespace {

constexpr std::int64_t kReplicaIndexLimit = 1LL << 32;
constexpr std::int64_t kMiB = 1LL << 20;
using Clock = std::chrono::steady_clock;

double milliseconds(Clock::time_point from, Clock::time_point to) {
  return std::chrono::duration<double, std::milli>(to - from).count();
}

[[noreturn]] void invalid(const std::string& reason) {
  throw InvalidArgument("run_sa_gpu: " + reason);
}

// Shortest form that reads back as the same double ("inf", "nan" included).
std::string number(double v) {
  std::array<char, 32> text{};
  const auto [end, error] = std::to_chars(text.data(), text.data() + text.size(), v);
  return error == std::errc{} ? std::string(text.data(), end) : std::string("?");
}

// The checks of run_sa_sequential on the parameters, same conditions and same order.
void check_params(const SaParams& p) {
  if (p.replicas < 1) {
    invalid("replicas = " + std::to_string(p.replicas) + " must be at least 1");
  }
  if (p.sweeps < 1) {
    invalid("sweeps = " + std::to_string(p.sweeps) + " must be at least 1");
  }
  if (!std::isfinite(p.beta0) || !(p.beta0 > 0.0)) {
    invalid("beta0 = " + number(p.beta0) + " must be finite and > 0");
  }
  if (!std::isfinite(p.beta1) || !(p.beta1 >= p.beta0)) {
    invalid("beta1 = " + number(p.beta1) + " must be finite and >= beta0 = " + number(p.beta0));
  }
  if (p.first_replica < 0) {
    invalid("first_replica = " + std::to_string(p.first_replica) + " is negative");
  }
  if (p.first_replica > kReplicaIndexLimit - p.replicas) {
    invalid("first_replica + replicas = " + std::to_string(p.first_replica) + " + " +
            std::to_string(p.replicas) + " exceeds 2^32");
  }
}

class CurrentDeviceGuard {
 public:
  CurrentDeviceGuard() { SBMC_CUDA_CHECK(cudaGetDevice(&device_)); }
  ~CurrentDeviceGuard() { gpu::detail::forget_release_error(cudaSetDevice(device_)); }
  CurrentDeviceGuard(const CurrentDeviceGuard&) = delete;
  CurrentDeviceGuard& operator=(const CurrentDeviceGuard&) = delete;

 private:
  int device_ = 0;
};

std::string mebibytes_up(std::uint64_t bytes) {
  return std::to_string((bytes + static_cast<std::uint64_t>(kMiB) - 1) /
                        static_cast<std::uint64_t>(kMiB));
}

std::string mebibytes_down(std::uint64_t bytes) {
  return std::to_string(bytes / static_cast<std::uint64_t>(kMiB));
}

// Only the diagnostic can exceed signed 64 bits. Multiply decimal digits by 8*S so even
// a rejected table with a saturated plan reports the actual byte count.
std::string table_size(int sweeps, std::int64_t norm) {
  auto digits = std::to_string(norm + 1);
  std::int64_t carry = 0;
  for (auto it = digits.rbegin(); it != digits.rend(); ++it) {
    const auto product = (*it - '0') * 8LL * sweeps + carry;
    *it = static_cast<char>('0' + product % 10);
    carry = product / 10;
  }
  return carry ? std::to_string(carry) + digits : digits;
}

void compare(int r, SaCuts cuts, const SaReplicaResult& rep) {
  if (cuts.best != rep.best_cut || cuts.final != rep.final_cut) {
    throw Error("run_sa_gpu: internal error: replica " + std::to_string(r) +
                ": the direct cut gives best " + std::to_string(cuts.best) + " and final " +
                std::to_string(cuts.final) + ", the incremental energy gives best " +
                std::to_string(rep.best_cut) + " and final " + std::to_string(rep.final_cut));
  }
}

// Download all spins in one transfer per array if requested. Otherwise gather only the
// selected replicas, using the device pitch of a spin-major column for compressed rows.
std::vector<Spin> download(const SaDevice& d, const Spin* src, const std::vector<int>& chosen,
                           bool keep, cudaStream_t stream) {
  const auto n = static_cast<std::size_t>(d.j.n);
  const auto size = keep ? static_cast<std::size_t>(d.replicas) : chosen.size();
  std::vector<Spin> result(n * size);
  if (keep) {
    SBMC_CUDA_CHECK(
        cudaMemcpyAsync(result.data(), src, result.size(), cudaMemcpyDeviceToHost, stream));
    SBMC_CUDA_CHECK(cudaStreamSynchronize(stream));
    if (!d.j.ld) {
      std::vector<Spin> ordered(result.size());
      for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t r = 0; r < size; ++r) {
          ordered[r * n + i] = result[i * size + r];
        }
      }
      return ordered;
    }
  } else {
    for (std::size_t i = 0; i < size; ++i) {
      auto* dst = result.data() + i * n;
      if (d.j.ld) {
        SBMC_CUDA_CHECK(
            cudaMemcpyAsync(dst, src + chosen[i] * n, n, cudaMemcpyDeviceToHost, stream));
      } else {
        SBMC_CUDA_CHECK(cudaMemcpy2DAsync(dst, 1, src + chosen[i], d.replicas, 1, n,
                                          cudaMemcpyDeviceToHost, stream));
      }
    }
    SBMC_CUDA_CHECK(cudaStreamSynchronize(stream));
  }
  return result;
}

void finish(SaResult& out, const Graph* graph, const SaMatrix& j, const SaGpuOptions& opt,
            const SaDevice& d, const Stream& stream) {
  std::vector<SaState> states(d.replicas);
  std::vector<SaCuts> cuts(d.replicas);
  sa_check(d, stream.get());
  SBMC_CUDA_CHECK(cudaMemcpyAsync(states.data(), d.states, states.size() * sizeof(SaState),
                                  cudaMemcpyDeviceToHost, stream.get()));
  SBMC_CUDA_CHECK(cudaMemcpyAsync(cuts.data(), d.cuts, cuts.size() * sizeof(SaCuts),
                                  cudaMemcpyDeviceToHost, stream.get()));
  SBMC_CUDA_CHECK(cudaStreamSynchronize(stream.get()));
  int winner = 0;
  out.per_replica.resize(d.replicas);
  for (int r = 0; r < d.replicas; ++r) {
    const auto& z = states[r];
    out.per_replica[r] = {z.best, (out.total_weight - z.best) / 2, z.sweep,
                          (out.total_weight - z.energy) / 2, z.accepted};
    compare(r, cuts[r], out.per_replica[r]);
    if (z.best < states[winner].best) {
      winner = r;
    }
  }

  std::vector<int> chosen{0};
  if (winner && winner != d.replicas - 1) {
    chosen.push_back(winner);
  }
  if (d.replicas > 1) {
    chosen.push_back(d.replicas - 1);
  }
  auto best = download(d, d.start[0], chosen, opt.keep_spins, stream.get());
  auto final = download(d, d.signs, chosen, opt.keep_spins, stream.get());
  const int count = static_cast<int>(chosen.size());
  const int requested = opt.check_threads ? opt.check_threads : omp_get_max_threads();
  const auto cut = [&](std::span<const Spin> s) {
    return graph ? sbmc::detail::cut_edges_unchecked(*graph, s)
                 : sbmc::detail::cut_dense_rows_unchecked(j.dense, j.n, j.ld, s);
  };
#pragma omp parallel num_threads(std::min(requested, count))
  {
#pragma omp single
    out.threads = omp_get_num_threads();
#pragma omp for schedule(static)
    for (int i = 0; i < count; ++i) {
      const auto pos = (opt.keep_spins ? chosen[i] : i) * j.n;
      const auto n = static_cast<std::size_t>(j.n);
      cuts[i] = {cut({best.data() + pos, n}), cut({final.data() + pos, n})};
    }
  }
  for (int i = 0; i < count; ++i) {
    compare(chosen[i], cuts[i], out.per_replica[chosen[i]]);
  }
  if (opt.keep_spins) {
    out.best_spins = std::move(best);
    out.final_spins = std::move(final);
  }
}

}  // namespace

bool sa_dense(const Instance& inst) {
  const auto* g = std::get_if<Graph>(&inst);
  return !g ||
         (g->n <= 32768 && 8 * static_cast<std::int64_t>(g->edges.size()) >= g->n * (g->n - 1) &&
          std::all_of(g->edges.begin(), g->edges.end(),
                      [](Edge e) { return e.w >= -127 && e.w <= 127; }));
}

std::int64_t sa_norm(const Instance& inst) {
  const auto* g = std::get_if<Graph>(&inst);
  if (!g) {
    return std::get<DenseSpinGlass>(inst).n - 1;
  }
  // No array of n entries for a huge graph with just a few incident vertices.
  const auto accumulate = [&](auto& norms) {
    std::int64_t maximum = 0;
    for (const auto& e : g->edges) {
      const auto w = std::abs(std::int64_t{e.w});
      maximum = std::max(maximum, norms[e.u] += w);
      maximum = std::max(maximum, norms[e.v] += w);
    }
    return maximum;
  };
  if (g->edges.size() < static_cast<std::size_t>(g->n) / 8) {
    std::unordered_map<int, std::int64_t> norms;
    return accumulate(norms);
  }
  std::vector<std::int64_t> norms(g->n);
  return accumulate(norms);
}

SaMatrix sa_matrix(const Instance& inst, bool dense) {
  SaMatrix c;
  c.n = num_spins(inst);
  if (dense) {
    c.ld = sa_ld(c.n);
    c.dense.resize(c.ld * c.n);
    dense_rows_int8(inst, 0, c.n, c.ld, c.dense);
    return c;
  }
  const auto& g = std::get<Graph>(inst);
  c.begin.resize(c.n + 1);
  for (const auto& e : g.edges) {
    ++c.begin[e.u + 1];
    ++c.begin[e.v + 1];
  }
  for (int i = 0; i < c.n; ++i) {
    c.begin[i + 1] += c.begin[i];
  }
  auto next = c.begin;
  c.column.resize(2 * g.edges.size());
  c.value.resize(c.column.size());
  for (const auto& e : g.edges) {
    c.column[next[e.u]] = e.v;
    c.value[next[e.u]++] = -e.w;
    c.column[next[e.v]] = e.u;
    c.value[next[e.v]++] = -e.w;
  }
  return c;
}

std::vector<std::uint64_t> sa_table(const SaParams& p, std::int64_t norm) {
  std::vector<std::uint64_t> table(p.sweeps * (norm + 1));
  for (int k = 0; k < p.sweeps; ++k) {
    const auto beta = sa_beta(p.beta0, p.beta1, p.sweeps, k);
    auto* row = table.data() + k * (norm + 1);
    row[0] = 1ULL << 32;
    for (std::int64_t m = 1; m <= norm; ++m) {
      row[m] = sa_threshold(beta, 2 * m);
    }
  }
  return table;
}

SaResult run_sa_gpu(const Instance& inst, const SaParams& p, const SaGpuOptions& opt) {
  const auto t0 = Clock::now();
  check_params(p);
  if (opt.device < 0) {
    invalid("device = " + std::to_string(opt.device) + " must be >= 0");
  }
  if (opt.check_threads < 0) {
    invalid("check_threads = " + std::to_string(opt.check_threads) +
            " must be >= 0 (0: the default number of OpenMP threads)");
  }
  if (!sa_valid_warps(opt.warps)) {
    invalid("warps = " + std::to_string(opt.warps) + " must be -1 (automatic), 1, 2, 4 or 8");
  }
  if (const auto* g = std::get_if<DenseSpinGlass>(&inst); g && g->n > 32768) {
    invalid("n = " + std::to_string(g->n) +
            ": G8 stores the J of a DenseSpinGlass as dense INT8 and accepts n <= 32768");
  }
  SaResult out;
  try {
    out.total_weight = total_weight(inst);
  } catch (const InvalidArgument& e) {
    invalid(e.what());
  }
  const auto n = num_spins(inst);
  const auto* graph = std::get_if<Graph>(&inst);
  const std::int64_t m = graph ? static_cast<std::int64_t>(graph->edges.size()) : 0;
  const auto dense = sa_dense(inst);
  const auto norm = sa_norm(inst);
  const auto plan_for = [&](std::int64_t limit) {
    return sa_gpu_plan(n, m, p.replicas, p.sweeps, dense, norm, opt.warps, limit);
  };
  auto plan = plan_for(INT64_MAX);
  if (plan.table_bytes > (1LL << 30)) {
    invalid("the threshold table needs " + table_size(p.sweeps, norm) +
            " bytes (8 S (L + 1)), more than 2^30");
  }
  const int devices = gpu_device_count();
  if (!devices) {
    invalid("no CUDA device (or no usable driver)");
  }
  if (opt.device >= devices) {
    invalid("device = " + std::to_string(opt.device) + " is outside [0, " +
            std::to_string(devices) + "), the CUDA devices of the machine");
  }
  const CurrentDeviceGuard guard;
  SBMC_CUDA_CHECK(cudaSetDevice(opt.device));
  if (dense) {
    cudaDeviceProp prop{};
    SBMC_CUDA_CHECK(cudaGetDeviceProperties(&prop, opt.device));
    plan = plan_for(static_cast<std::int64_t>(prop.sharedMemPerBlockOptin));
  }
  std::size_t free = 0, total = 0;
  SBMC_CUDA_CHECK(cudaMemGetInfo(&free, &total));
  const auto needed = static_cast<std::uint64_t>(plan.device_bytes);
  if (needed > free) {
    invalid("the run needs " + mebibytes_up(needed) + " MiB on device " +
            std::to_string(opt.device) + ", " + mebibytes_down(free) +
            " MiB are free (N_pad = " + std::to_string(dense ? sa_ld(n) : n) +
            ", R = " + std::to_string(p.replicas) + ", M = " + std::to_string(p.sweeps) + ")");
  }

  const auto table = sa_table(p, norm);
  const auto j = sa_matrix(inst, dense);
  const Stream stream;
  DeviceBuffer<std::uint64_t> thresholds(table.size());
  DeviceBuffer<std::int8_t> rows(j.dense.size());
  DeviceBuffer<std::int64_t> begin(j.begin.size());
  DeviceBuffer<std::int32_t> column(j.column.size()), value(j.value.size());
  DeviceBuffer<Edge> edges(m);
  const auto size = n * p.replicas;
  DeviceBuffer<Spin> signs(size), start0(size), start1(size);
  DeviceBuffer<std::byte> fields(size * (plan.acc_bits / 8));
  DeviceBuffer<SaState> states(p.replicas);
  DeviceBuffer<SaCuts> cuts(p.replicas);
  copy_to_device_async(thresholds, std::span(table), stream);
  copy_to_device_async(rows, std::span(j.dense), stream);
  copy_to_device_async(begin, std::span(j.begin), stream);
  copy_to_device_async(column, std::span(j.column), stream);
  copy_to_device_async(value, std::span(j.value), stream);
  if (graph) {
    copy_to_device_async(edges, std::span(graph->edges), stream);
  }
  const SaRows view{n, j.ld, rows.data(), begin.data(), column.data(), value.data()};
  const SaDevice d{view,
                   edges.data(),
                   graph ? m : -1,
                   p.replicas,
                   static_cast<std::uint32_t>(p.first_replica),
                   p.seed,
                   thresholds.data(),
                   norm + 1,
                   dense ? 0 : sa_replay_slots(norm + 1),
                   signs.data(),
                   {start0.data(), start1.data()},
                   fields.data(),
                   states.data(),
                   cuts.data()};
  sa_launch(d, plan, kSaInit, stream.get());
  SBMC_CUDA_CHECK(cudaStreamSynchronize(stream.get()));
  const auto t1 = Clock::now();
  for (int k = 0; k < p.sweeps; ++k) {
    sa_launch(d, plan, k, stream.get());
  }
  sa_launch(d, plan, kSaReplay, stream.get());
  SBMC_CUDA_CHECK(cudaStreamSynchronize(stream.get()));
  const auto t2 = Clock::now();
  out.n = n;
  out.replicas = p.replicas;
  out.sweeps = p.sweeps;
  out.first_replica = p.first_replica;
  out.beta0 = p.beta0;
  out.beta1 = p.beta1;
  finish(out, graph, j, opt, d, stream);
  if (opt.report) {
    *opt.report = plan;
  }
  out.times.prep_ms = milliseconds(t0, t1);
  out.times.run_ms = milliseconds(t1, t2);
  out.times.check_ms = milliseconds(t2, Clock::now());
  return out;
}

}  // namespace sbmc::gpu
