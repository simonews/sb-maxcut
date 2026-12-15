// M2 distributes padded rows of G2. The bound on the absolute row sums makes every partial
// INT32 field exact, including all beta=1 accumulations. Every rank balances the same global
// energy, so the existing deferred best-sign copy works without exchanging flags.
#include "multi/m2.hpp"

#include <omp.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <exception>
#include <limits>
#include <numeric>
#include <optional>
#include <utility>

#include <sbmc/gpu_info.hpp>

#include "gpu/dense_gen.hpp"
#include "gpu/sb_bits.hpp"
#include "gpu/sb_int8.hpp"

namespace sbmc::multi {
namespace {

using Clock = std::chrono::steady_clock;
using detail::mpi_check;
using detail::phase;
using gpu::DeviceBuffer;
using gpu::detail::SbInt8Device;
constexpr std::int64_t kMiB = 1 << 20;
constexpr std::int64_t kReplicaIndexLimit = std::int64_t{1} << 32;

double milliseconds(Clock::time_point from, Clock::time_point to) {
  return std::chrono::duration<double, std::milli>(to - from).count();
}

[[noreturn]] void invalid(const std::string& reason) {
  throw InvalidArgument("run_m2: " + reason);
}

bool finite_positive(float v) {
  return std::isfinite(v) && v > 0.0f;
}

std::string edge_text(std::size_t index, const Edge& e) {
  return "edge " + std::to_string(index) + " (u = " + std::to_string(e.u) +
         ", v = " + std::to_string(e.v) + ", w = " + std::to_string(e.w) + ")";
}

// The checks of check_params of sb_sequential.cpp, same conditions, same order, same text.
void check_params(const SbParams& p, int trace_steps) {
  if (p.algorithm != SbAlgorithm::ballistic && p.algorithm != SbAlgorithm::discrete) {
    invalid("algorithm " + std::to_string(static_cast<int>(p.algorithm)) +
            " is neither ballistic (0) nor discrete (1)");
  }
  if (p.replicas < 1) {
    invalid("replicas = " + std::to_string(p.replicas) + " must be at least 1");
  }
  if (p.steps < 1) {
    invalid("steps = " + std::to_string(p.steps) + " must be at least 1");
  }
  if (!finite_positive(p.dt)) {
    invalid("dt = " + std::to_string(p.dt) + " must be finite and > 0");
  }
  if (!finite_positive(p.a0)) {
    invalid("a0 = " + std::to_string(p.a0) + " must be finite and > 0");
  }
  if (!std::isfinite(p.c0) || p.c0 < 0.0f) {
    invalid("c0 = " + std::to_string(p.c0) + " must be finite and >= 0 (0: automatic)");
  }
  if (p.eval_every < 0) {
    invalid("eval_every = " + std::to_string(p.eval_every) + " must be >= 0");
  }
  if (p.first_replica < 0) {
    invalid("first_replica = " + std::to_string(p.first_replica) + " is negative");
  }
  if (p.first_replica > kReplicaIndexLimit - p.replicas) {
    invalid("first_replica + replicas = " + std::to_string(p.first_replica) + " + " +
            std::to_string(p.replicas) + " exceeds 2^32");
  }
  if (trace_steps < 0 || trace_steps > p.steps) {
    invalid("trace_steps = " + std::to_string(trace_steps) +
            " is outside [0, steps = " + std::to_string(p.steps) + "]");
  }
}

using MatmulDesc = gpu::Descriptor<cublasLtMatmulDesc_t, cublasLtMatmulDescDestroy>;
using Layout = gpu::Descriptor<cublasLtMatrixLayout_t, cublasLtMatrixLayoutDestroy>;
using Preference = gpu::Descriptor<cublasLtMatmulPreference_t, cublasLtMatmulPreferenceDestroy>;

template <class T>
std::string attribute(const cublasLtMatmulAlgo_t& algo, cublasLtMatmulAlgoConfigAttributes_t attr) {
  T value{};
  std::size_t written = 0;
  if (cublasLtMatmulAlgoConfigGetAttribute(&algo, attr, &value, sizeof(value), &written) !=
          CUBLAS_STATUS_SUCCESS ||
      written != sizeof(value)) {
    return "?";
  }
  return std::to_string(value);
}

std::string describe(const cublasLtMatmulAlgo_t& algo) {
  return "id=" + attribute<std::int32_t>(algo, CUBLASLT_ALGO_CONFIG_ID) +
         " tile=" + attribute<std::uint32_t>(algo, CUBLASLT_ALGO_CONFIG_TILE_ID) +
         " splitk=" + attribute<std::int32_t>(algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM) +
         " stages=" + attribute<std::uint32_t>(algo, CUBLASLT_ALGO_CONFIG_STAGES_ID);
}

}  // namespace

M2Layout m2_layout(std::int64_t n, int size, int rank) {
  if (n < 1 || n > INT32_MAX || size < 1 || rank < 0 || rank >= size) {
    invalid("invalid row layout");
  }
  const auto unit = gpu::kSbFp32PadMultiple * size;
  const auto padded = (n + unit - 1) / unit * unit;
  if (padded > INT32_MAX) {
    invalid("N_pad = " + std::to_string(padded) + " exceeds 2^31 - 1");
  }
  const auto rows = padded / size;
  return {padded, rows, rank * rows, std::clamp<std::int64_t>(n - rank * rows, 0, rows)};
}

M2Panels m2_panels(M2Layout layout, std::int64_t panel_bytes) {
  const auto rows =
      panel_bytes == 0
          ? layout.rows
          : std::clamp<std::int64_t>(panel_bytes / (128 * layout.padded) * 128, 128, layout.rows);
  return {rows, (layout.rows + rows - 1) / rows, layout.rows % rows};
}

namespace detail {

M2Plan m2_plan(const Context& ctx, const Instance& inst, const SbParams& params,
               const M2Options& options, int trace_steps) {
  check_params(params, trace_steps);
  if (params.algorithm != SbAlgorithm::discrete) {
    invalid("only dSB (bSB on the GPU: phase 18)");
  }
  const auto& g = options.gpu;
  if (g.check_threads < 0) {
    invalid("check_threads = " + std::to_string(g.check_threads) +
            " must be >= 0 (0: the default number of OpenMP threads)");
  }
  if (g.lt_candidates < 1 || g.lt_candidates > 8) {
    invalid("lt_candidates = " + std::to_string(g.lt_candidates) + " is outside [1, 8]");
  }
  if (options.panel_bytes < 0) {
    invalid("panel_bytes must be >= 0");
  }
  const auto checked = [](auto call) {
    try {
      return call();
    } catch (const InvalidArgument& error) {
      invalid(error.what());
    }
  };
  const auto total = checked([&] { return total_weight(inst); });
  if (const auto* graph = std::get_if<Graph>(&inst)) {
    for (std::size_t k = 0; k < graph->edges.size(); ++k) {
      const auto& e = graph->edges[k];
      if (e.w < -127 || e.w > 127) {
        invalid(edge_text(k, e) + ": weights must fit in INT8 (|w| <= 127)");
      }
    }
    const auto norm = gpu::coupling_row_norm_max(inst);
    if (norm > INT32_MAX) {
      invalid("L = max_i sum_j |J_ij| = " + std::to_string(norm) +
              " exceeds 2^31 - 1: the INT32 product would not be exact");
    }
  }
  const auto c0 = params.c0 > 0 ? params.c0 : checked([&] { return auto_c0(inst); });
  if (trace_steps != 0) {
    invalid("trace_steps must be 0: M2 does not gather traces");
  }
  if (g.report) {
    invalid("options.gpu.report must be null: M2 gathers rank reports");
  }
  if (options.fail_rank < -1 || options.fail_rank >= ctx.size) {
    invalid("fail_rank must be in [-1, size)");
  }
  const auto layout = m2_layout(num_spins(inst), ctx.size, ctx.rank);
  const auto bytes = std::uint64_t{4} * layout.rows * params.replicas;
  if (bytes > INT32_MAX) {
    invalid("4 N_loc R = " + std::to_string(bytes) + " exceeds 2^31 - 1");
  }
  if (options.replica_blocks < 1) {
    invalid("replica_blocks = " + std::to_string(options.replica_blocks) + " must be at least 1");
  }
  if (params.replicas % options.replica_blocks != 0) {
    invalid("replicas = " + std::to_string(params.replicas) +
            " must be a multiple of replica_blocks = " + std::to_string(options.replica_blocks));
  }
  return {layout, total, c0};
}

struct BlockField::Impl {
  gpu::CublasLtHandle handle;
  DeviceBuffer<unsigned char> workspace{gpu::kSbInt8WorkspaceBytes};
  std::int64_t rows, stride, count;
  MatmulDesc desc;
  M2Panels panels;
  Layout a, b, c, tail_a, tail_c;
  std::vector<cublasLtMatmulAlgo_t> tails;
  std::vector<std::string> rest;
  std::vector<cublasLtMatmulHeuristicResult_t> algorithms;
  std::vector<std::string> descriptions;
};

BlockField::BlockField(M2Layout layout, int replicas, int max_candidates, std::int64_t panel_bytes)
    : impl_(std::make_unique<Impl>()) {
  auto& d = *impl_;
  d.panels = m2_panels(layout, panel_bytes);
  d.rows = layout.rows;
  d.stride = layout.padded;
  d.count = layout.rows * replicas;
  const auto handle = d.handle.get();
  const auto n_pad = d.rows;
  SBMC_CUBLAS_CHECK(cublasLtMatmulDescCreate(d.desc.out(), CUBLAS_COMPUTE_32I, CUDA_R_32I));
  const auto op_a = static_cast<std::int32_t>(CUBLAS_OP_T);
  const auto op_b = static_cast<std::int32_t>(CUBLAS_OP_N);
  SBMC_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(d.desc.get(), CUBLASLT_MATMUL_DESC_TRANSA, &op_a,
                                                   sizeof(op_a)));
  SBMC_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(d.desc.get(), CUBLASLT_MATMUL_DESC_TRANSB, &op_b,
                                                   sizeof(op_b)));
  const auto n = static_cast<std::uint64_t>(n_pad);
  const auto r = static_cast<std::uint64_t>(replicas);
  const auto m = static_cast<std::uint64_t>(d.panels.rows);
  SBMC_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(d.a.out(), CUDA_R_8I, n, m, d.stride));
  SBMC_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(d.b.out(), CUDA_R_8I, n, r, n_pad));
  SBMC_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(d.c.out(), CUDA_R_32I, m, r, n_pad));
  Preference preference;
  SBMC_CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(preference.out()));
  const auto max_workspace = static_cast<std::uint64_t>(gpu::kSbInt8WorkspaceBytes);
  SBMC_CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(preference.get(),
                                                         CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                         &max_workspace, sizeof(max_workspace)));
  // Offsets J + h*N_loc and S + h*N_loc*R guarantee 128-byte alignment, not 256.
  const std::uint32_t alignment = 128;
  for (auto attr :
       {CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES}) {
    SBMC_CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(preference.get(), attr, &alignment,
                                                           sizeof(alignment)));
  }
  std::array<cublasLtMatmulHeuristicResult_t, 8> results{};
  int returned = 0;
  SBMC_CUBLAS_CHECK(cublasLtMatmulAlgoGetHeuristic(handle, d.desc.get(), d.a.get(), d.b.get(),
                                                   d.c.get(), d.c.get(), preference.get(),
                                                   max_candidates, results.data(), &returned));
  for (int k = 0; k < returned; ++k) {
    const auto& candidate = results[static_cast<std::size_t>(k)];
    if (candidate.state == CUBLAS_STATUS_SUCCESS &&
        candidate.workspaceSize <= gpu::kSbInt8WorkspaceBytes) {
      d.algorithms.push_back(candidate);
      d.descriptions.push_back(describe(candidate.algo));
    }
  }
  const auto unsupported = [] {
    throw GpuError("cuBLASLt", static_cast<int>(CUBLAS_STATUS_NOT_SUPPORTED),
                   "CUBLAS_STATUS_NOT_SUPPORTED", "no usable algorithm within 32 MiB",
                   "cublasLtMatmulAlgoGetHeuristic", __FILE__, __LINE__);
  };
  if (d.algorithms.empty()) {
    unsupported();
  }
  d.rest.resize(d.algorithms.size());
  if (!d.panels.rest) {
    return;
  }
  const auto tail = static_cast<std::uint64_t>(d.panels.rest);
  SBMC_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(d.tail_a.out(), CUDA_R_8I, n, tail, d.stride));
  SBMC_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(d.tail_c.out(), CUDA_R_32I, tail, r, n_pad));
  const auto a = d.tail_a.get();
  const auto c = d.tail_c.get();
  std::optional<cublasLtMatmulAlgo_t> fallback;
  for (std::size_t k = 0; k < d.algorithms.size(); ++k) {
    const auto& algo = d.algorithms[k].algo;
    cublasLtMatmulHeuristicResult_t check{};
    const auto status =
        cublasLtMatmulAlgoCheck(handle, d.desc.get(), a, d.b.get(), c, c, &algo, &check);
    if (status == CUBLAS_STATUS_SUCCESS && check.state == CUBLAS_STATUS_SUCCESS &&
        check.workspaceSize <= max_workspace) {
      d.tails.push_back(algo);
      d.rest[k] = "same";
      continue;
    }
    if (!fallback) {
      cublasLtMatmulHeuristicResult_t first{};
      SBMC_CUBLAS_CHECK(cublasLtMatmulAlgoGetHeuristic(handle, d.desc.get(), a, d.b.get(), c, c,
                                                       preference.get(), 1, &first, &returned));
      if (!returned || first.state != CUBLAS_STATUS_SUCCESS ||
          first.workspaceSize > max_workspace) {
        unsupported();
      }
      fallback = first.algo;
    }
    d.tails.push_back(*fallback);
    d.rest[k] = describe(*fallback);
    std::replace(d.rest[k].begin(), d.rest[k].end(), ' ', ',');
  }
}

const std::string& BlockField::rest_algorithm(int k) const {
  return impl_->rest.at(k);
}

BlockField::~BlockField() = default;

int BlockField::candidates() const noexcept {
  return static_cast<int>(impl_->algorithms.size());
}

void BlockField::run(int k, const std::int8_t* j, const std::int8_t* s, std::int32_t* f,
                     cudaStream_t stream) const {
  const auto& d = *impl_;
  const auto& algo = d.algorithms.at(k).algo;
  const std::int32_t alpha = 1;
  for (std::int64_t col = 0; col < d.stride; col += d.rows, s += d.count) {
    const std::int32_t beta = col != 0;
    // A advances by whole INT8 rows, C by INT32 elements. Keep ldc = N_loc even at the tail.
    for (std::int64_t m0 = 0; m0 < d.rows; m0 += d.panels.rows) {
      const bool tail = d.rows - m0 < d.panels.rows;
      const auto a = tail ? d.tail_a.get() : d.a.get();
      const auto c = tail ? d.tail_c.get() : d.c.get();
      const auto* selected = tail ? &d.tails[k] : &algo;
      SBMC_CUBLAS_CHECK(cublasLtMatmul(
          d.handle.get(), d.desc.get(), &alpha, j + m0 * d.stride + col, a, s, d.b.get(), &beta,
          f + m0, c, f + m0, c, selected, d.workspace.data(), d.workspace.bytes(), stream));
    }
  }
}

gpu::SbGpuReport BlockField::tune(const std::int8_t* j, const std::int8_t* s, std::int32_t* f,
                                  cudaStream_t stream) const {
  const auto start = Clock::now();
  gpu::EventTimer timer;
  int chosen = 0;
  double best = std::numeric_limits<double>::infinity();
  for (int k = 0; k < candidates(); ++k) {
    run(k, j, s, f, stream);
    for (int rep = 0; rep < 3; ++rep) {
      timer.start(stream);
      run(k, j, s, f, stream);
      timer.stop(stream);
      const auto cost = timer.elapsed_ms();
      if (cost < best) {
        best = cost;
        chosen = k;
      }
    }
  }
  return {"lt_int8_blocks", impl_->descriptions[chosen], candidates(), chosen,
          milliseconds(start, Clock::now())};
}

}  // namespace detail

namespace {

void check_memory(const Context& ctx, M2Layout l, const SbParams& p, const Exchange& ex,
                  bool sign_bits) {
  if (ctx.device < 0 || ctx.device >= gpu_device_count()) {
    throw Error("no CUDA device (or no usable driver)");
  }
  SBMC_CUDA_CHECK(cudaSetDevice(ctx.device));
  std::size_t free = 0, capacity = 0;
  SBMC_CUDA_CHECK(cudaMemGetInfo(&free, &capacity));
  // J, S[2], x/y/F/best, three energies, best step, flag, pressure, staging and margin.
  std::size_t needed = gpu::kSbInt8WorkspaceBytes + 64 * kMiB;
  const auto add = [&](std::size_t count, std::size_t bytes) {
    std::size_t term = 0;
    if (__builtin_mul_overflow(count, bytes, &term) ||
        __builtin_add_overflow(needed, term, &needed)) {
      throw Error("memory requirement overflows size_t");
    }
  };
  add(l.rows, l.padded);
  add(l.padded * p.replicas, 2);
  if (sign_bits) {
    add(l.padded * p.replicas / 8, 1);
  }
  add(l.rows * p.replicas, 13);
  add(p.replicas, 29);
  add(p.steps, 4);
  add(ex.pinned_bytes(), 1);
  if (needed > free) {
    throw Error("the run needs " + std::to_string(needed) + " bytes on device " +
                std::to_string(ctx.device) + ", " + std::to_string(free) + " are free");
  }
}

// The host may block in MPI. Submit the successor first, even across a step boundary.
// With only one block its next product must instead wait for this very exchange.
template <class Compute, class ExchangeBlock>
void schedule_blocks(int steps, int blocks, Compute compute, ExchangeBlock exchange) {
  compute(0, 0);
  for (int m = 0;; ++m) {
    for (int c = 0; c < blocks; ++c) {
      if (c + 1 < blocks) {
        compute(m, c + 1);
      } else if (blocks > 1 && m < steps) {
        compute(m + 1, 0);
      }
      exchange(m, c);
    }
    if (m == steps) {
      return;
    }
    if (blocks == 1) {
      compute(m + 1, 0);
    }
  }
}

struct Block {
  SbInt8Device view;
  std::int8_t* signs[2]{};
  std::uint32_t* packed = nullptr;
  gpu::DependencyEvent ready, updated;

  // Each wait captures the most recent record, before that event is reused.
  void wait(cudaStream_t st) const { SBMC_CUDA_CHECK(cudaStreamWaitEvent(st, ready.get(), 0)); }
  void signal(cudaStream_t st, cudaStream_t comm) const {
    SBMC_CUDA_CHECK(cudaEventRecord(updated.get(), st));
    SBMC_CUDA_CHECK(cudaStreamWaitEvent(comm, updated.get(), 0));
  }
};

struct Pipeline {
  gpu::Stream communication;
  M2Layout layout;
  std::int64_t n;
  int count, rc;
  std::size_t bytes;
  DeviceBuffer<std::uint32_t> bits;
  std::vector<Block> blocks;

  Pipeline(M2Layout l, std::int64_t spins, int r, const M2Options& o)
      : layout(l),
        n(spins),
        count(o.replica_blocks),
        rc(r / count),
        bytes(l.count(rc, o.sign_bits)),
        bits(o.sign_bits ? l.padded * r / 32 : 0),
        blocks(count) {}

  std::int8_t* pack(const Block& b, int k) const {
    if (!b.packed) {
      return b.signs[k];
    }
    gpu::detail::launch_sb_bits_pack(b.view.s[k], b.packed + layout.first * rc / 32, layout.rows,
                                     rc, communication.get());
    return reinterpret_cast<std::int8_t*>(b.packed);
  }

  void unpack(const Block& b, int k) const {
    if (b.packed) {
      detail::launch_m3_unpack(b.packed, b.signs[k], layout, rc, n, communication.get());
    }
  }

  // Initial gather or device check. Agree after local work before any rank enters MPI.
  void gather(const Context& ctx, Exchange& ex, const Block& b, int k) const {
    const auto comm = communication.get();
    std::int8_t* data = nullptr;
    phase(ctx, [&] { data = pack(b, k); });
    phase(ctx, [&] { ex.gather(data, bytes, comm); });
    phase(ctx, [&] {
      unpack(b, k);
      SBMC_CUDA_CHECK(cudaEventRecord(b.ready.get(), comm));
    });
  }
};

struct State {
  gpu::Stream stream;
  DeviceBuffer<std::int8_t> j, signs[2], best;
  DeviceBuffer<float> x, y, pressure;
  DeviceBuffer<std::int32_t> field;
  DeviceBuffer<long long> acc, energy, final;
  DeviceBuffer<int> step;
  DeviceBuffer<unsigned char> flag;
  detail::BlockField product;
  std::vector<gpu::EventTimer> events;
  SbInt8Device d;
  std::optional<Pipeline> pipeline;

  State(M2Layout l, const SbParams& p, const M2Options& options)
      : j(l.rows * l.padded),
        signs{DeviceBuffer<std::int8_t>(l.padded * p.replicas),
              DeviceBuffer<std::int8_t>(l.padded * p.replicas)},
        best(l.rows * p.replicas),
        x(best.size()),
        y(best.size()),
        pressure(p.steps),
        field(best.size()),
        acc(p.replicas),
        energy(p.replicas),
        final(p.replicas),
        step(p.replicas),
        flag(p.replicas),
        product(l, p.replicas / options.replica_blocks, options.gpu.lt_candidates,
                options.panel_bytes),
        events((static_cast<std::size_t>(p.steps) + 1) * options.replica_blocks) {
    const auto at = l.first * p.replicas;
    d = {l.real,        l.rows,         p.replicas,
         x.data(),      y.data(),       {signs[0].data() + at, signs[1].data() + at},
         field.data(),  best.data(),    acc.data(),
         energy.data(), final.data(),   step.data(),
         flag.data(),   pressure.data()};
  }

  void init(const Instance& inst, M2Layout l, const SbParams& p, int device,
            const M2Options& options) {
    const auto st = stream.get();
    if (const auto* dense = std::get_if<DenseSpinGlass>(&inst)) {
      gpu::generate_dense_j_int8(*dense, l.first, l.first + l.rows, l.padded, j.data(), st);
    } else {
      const auto rows = std::min(l.rows, 64 * kMiB / l.padded);
      if (!rows) {
        throw Error("one graph row exceeds the 64 MiB panel limit");
      }
      gpu::PinnedBuffer<std::int8_t> panel(rows * l.padded);
      for (std::int64_t i = 0; i < l.rows; i += rows) {
        const auto n = std::min(rows, l.rows - i);
        dense_rows_int8(inst, l.first + i, l.first + i + n, l.padded, panel.span());
        SBMC_CUDA_CHECK(cudaMemcpyAsync(j.data() + i * l.padded, panel.data(), n * l.padded,
                                        cudaMemcpyHostToDevice, st));
        SBMC_CUDA_CHECK(cudaStreamSynchronize(st));
      }
    }
    const auto schedule = pressure_schedule(p.a0, p.steps);
    gpu::copy_to_device_async(pressure, std::span<const float>(schedule), stream);
    for (auto& s : signs) {
      SBMC_CUDA_CHECK(cudaMemsetAsync(s.data(), 0, s.bytes(), st));
    }
    int sms = 0;
    SBMC_CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
    if (options.replica_blocks == 1 && !options.sign_bits) {
      detail::launch_m2_init(d, p.seed, p.first_replica, l.first, sms, st);
    } else {
      auto& pipe = pipeline.emplace(l, num_spins(inst), p.replicas, options);
      for (int c = 0; c < pipe.count; ++c) {
        auto& b = pipe.blocks[c];
        const int r = c * pipe.rc;
        const auto local = r * l.rows;
        const auto base = l.slice(c, 0, pipe.rc);
        const auto at = l.first * pipe.rc;
        b.signs[0] = signs[0].data() + base;
        b.signs[1] = signs[1].data() + base;
        if (options.sign_bits) {
          b.packed = pipe.bits.data() + base / 32;
        }
        b.view = {l.real,        l.rows,
                  pipe.rc,       d.x + local,
                  d.y + local,   {b.signs[0] + at, b.signs[1] + at},
                  d.f + local,   d.best + local,
                  d.e_acc + r,   d.best_e + r,
                  d.final_e + r, d.best_step + r,
                  d.flag + r,    d.p};
        detail::launch_m2_init(b.view, p.seed, p.first_replica + r, l.first, sms, st);
      }
    }
    SBMC_CUDA_CHECK(cudaStreamSynchronize(st));
  }

  void run_blocks(Exchange& ex, const SbParams& p, float c0, int chosen) {
    auto& pipe = *pipeline;
    const auto st = stream.get();
    const auto comm = pipe.communication.get();
    const float dt_a0 = p.dt * p.a0;
    const auto compute = [&](int m, int c) {
      const auto& b = pipe.blocks[c];
      const auto& v = b.view;
      b.wait(st);
      product.run(chosen, j.data(), b.signs[m % 2], v.f, st);
      if (v.n) {
        gpu::detail::launch_sb_fp32_step(v, m % 2, m, p.dt, c0, dt_a0, m != p.steps, st);
      }
      SBMC_CUDA_CHECK(cudaEventRecord(b.updated.get(), st));
    };
    std::size_t index = 0;
    const auto exchange = [&](int m, int c) {
      const auto& b = pipe.blocks[c];
      const auto& v = b.view;
      const bool last = m == p.steps;
      const int next = 1 - m % 2;
      SBMC_CUDA_CHECK(cudaStreamWaitEvent(comm, b.updated.get(), 0));
      auto* data = last ? nullptr : pipe.pack(b, next);
      // comm_ms sums exchange intervals only. Some of this time can be hidden by compute.
      auto& timer = events[index++];
      timer.start(comm);
      if (last) {
        ex.sum(v.e_acc, pipe.rc, comm, false);
      } else {
        ex.step(v.e_acc, pipe.rc, data, pipe.bytes, comm);
      }
      timer.stop(comm);
      if (!last) {
        pipe.unpack(b, next);
      }
      gpu::detail::launch_sb_fp32_balance(v, m, last, comm);
      if (last && v.n) {
        gpu::detail::launch_sb_fp32_copy_best(v, m % 2, comm);
      }
      SBMC_CUDA_CHECK(cudaEventRecord(b.ready.get(), comm));
    };
    schedule_blocks(p.steps, pipe.count, compute, exchange);
    SBMC_CUDA_CHECK(cudaStreamSynchronize(st));
    SBMC_CUDA_CHECK(cudaStreamSynchronize(comm));
  }

  void check_blocks(const Context& ctx, Exchange& ex, int k, int chosen) {
    auto& pipe = *pipeline;
    const auto st = stream.get();
    const auto comm = pipe.communication.get();
    for (const auto& b : pipe.blocks) {
      const auto& v = b.view;
      phase(ctx, [&] {
        if (v.n) {
          gpu::detail::launch_sb_fp32_check_load(v, k, comm);
        }
      });
      pipe.gather(ctx, ex, b, k);
      phase(ctx, [&] {
        b.wait(st);
        product.run(chosen, j.data(), b.signs[k], v.f, st);
        if (v.n) {
          gpu::detail::launch_sb_fp32_check_energy(v, k, st);
        }
        b.signal(st, comm);
      });
      phase(ctx, [&] { ex.sum(v.e_acc, pipe.rc, comm, true); });
    }
    phase(ctx, [&] { SBMC_CUDA_CHECK(cudaStreamSynchronize(comm)); });
  }

  void run(Exchange& ex, const SbParams& p, float c0, int chosen) {
    if (pipeline) {
      return run_blocks(ex, p, c0, chosen);
    }
    const auto st = stream.get();
    const float dt_a0 = p.dt * p.a0;
    for (int m = 0;; ++m) {
      const bool last = m == p.steps;
      const int cur = m % 2;
      product.run(chosen, j.data(), signs[cur].data(), d.f, st);
      if (d.n) {
        gpu::detail::launch_sb_fp32_step(d, cur, m, p.dt, c0, dt_a0, !last, st);
      }
      events[m].start(st);
      if (last) {
        ex.sum(d.e_acc, p.replicas, st, false);
      } else {
        ex.step(d.e_acc, p.replicas, signs[1 - cur].data(), best.size(), st);
      }
      events[m].stop(st);
      gpu::detail::launch_sb_fp32_balance(d, m, last, st);
      if (last) {
        if (d.n) {
          gpu::detail::launch_sb_fp32_copy_best(d, cur, st);
        }
        break;
      }
    }
    SBMC_CUDA_CHECK(cudaStreamSynchronize(st));
  }

  void check_device(const Context& ctx, Exchange& ex, int k, int chosen) {
    if (pipeline) {
      return check_blocks(ctx, ex, k, chosen);
    }
    const auto st = stream.get();
    phase(ctx, [&] {
      if (d.n) {
        gpu::detail::launch_sb_fp32_check_load(d, k, st);
      }
    });
    phase(ctx, [&] { ex.gather(signs[k].data(), best.size(), st); });
    phase(ctx, [&] {
      product.run(chosen, j.data(), signs[k].data(), d.f, st);
      if (d.n) {
        gpu::detail::launch_sb_fp32_check_energy(d, k, st);
      }
    });
    phase(ctx, [&] { ex.sum(d.e_acc, d.replicas, st, true); });
  }
};

// One replica at a time lands directly in the final row order. Split even that window
// when necessary so that counts and byte offsets fit MPI 3.1 int arguments.
template <class T>
void gather_rows(const Context& ctx, M2Layout l, std::int64_t n, int replicas,
                 const std::vector<T>& local, std::vector<T>& global, MPI_Datatype type,
                 std::vector<int>& counts, std::vector<int>& offsets) {
  constexpr std::int64_t width = INT_MAX / sizeof(T);
  for (std::int64_t begin = 0; begin < n; begin += width) {
    const auto end = std::min(n, begin + width);
    for (int h = 0; h < ctx.size; ++h) {
      const auto lo = std::max(begin, h * l.rows);
      const auto hi = std::min(end, (h + 1) * l.rows);
      counts[h] = hi > lo ? static_cast<int>(hi - lo) : 0;
      offsets[h] = hi > lo ? static_cast<int>(lo - begin) : 0;
    }
    const int count = counts[ctx.rank];
    const auto skip = std::max<std::int64_t>(0, begin - l.first);
    for (int r = 0; r < replicas; ++r) {
      const auto* src = count ? local.data() + r * l.rows + skip : nullptr;
      auto* dst = ctx.rank == 0 ? global.data() + r * n + begin : nullptr;
      mpi_check(
          MPI_Gatherv(src, count, type, dst, counts.data(), offsets.data(), type, 0, ctx.comm),
          "MPI_Gatherv rows");
    }
  }
}

struct Host {
  std::vector<long long> energy, final, check;
  std::vector<int> step, counts, offsets;
  std::vector<Spin> best;
  std::vector<float> x, y;

  void download(State& s, bool device, bool state) {
    const auto copy = [&](auto& target, const auto& source) {
      target.resize(source.size());
      gpu::copy_to_host_async(std::span(target), source, s.stream);
    };
    copy(energy, s.energy);
    copy(final, s.final);
    copy(step, s.step);
    if (device) {
      copy(check, s.acc);
    }
    copy(best, s.best);
    if (state) {
      copy(x, s.x);
      copy(y, s.y);
    }
    SBMC_CUDA_CHECK(cudaStreamSynchronize(s.stream.get()));
    for (auto& e : check) {
      e = -e / 2;
    }
  }

  void collect_best(const Context& ctx, M2Layout l, std::int64_t n, int r, SbResult& out) {
    phase(ctx, [&] {
      counts.resize(ctx.size);
      offsets.resize(ctx.size);
      if (ctx.rank == 0) {
        out.best_spins.resize(n * r);
      }
    });
    gather_rows(ctx, l, n, r, best, out.best_spins, MPI_INT8_T, counts, offsets);
  }

  void collect_state(const Context& ctx, M2Layout l, std::int64_t n, int r, SbResult& out) {
    phase(ctx, [&] {
      if (ctx.rank == 0) {
        out.final_x.resize(n * r);
        out.final_y.resize(n * r);
      }
    });
    gather_rows(ctx, l, n, r, x, out.final_x, MPI_FLOAT, counts, offsets);
    gather_rows(ctx, l, n, r, y, out.final_y, MPI_FLOAT, counts, offsets);
  }
};

// Root checks the direct cuts in parallel. Rethrow outside the parallel region, in replica
// order. A device mismatch takes priority, even if a direct cut would also disagree.
std::string check_root(const Instance& inst, const Host& h, SbResult& out, int threads) {
  const int r = out.replicas;
  std::vector<std::int64_t> cuts(r);
  out.per_replica.resize(r);
  for (int i = 0; i < r; ++i) {
    cuts[i] = (out.total_weight - h.energy[i]) / 2;
    out.per_replica[i] = {h.energy[i], cuts[i], h.step[i], (out.total_weight - h.final[i]) / 2};
  }
  std::vector<int> selected;
  if (!h.check.empty()) {
    selected = gpu::detail::host_check_replicas(cuts);
  } else {
    selected.resize(r);
    std::iota(selected.begin(), selected.end(), 0);
  }
  std::vector<std::int64_t> direct(r);
  std::vector<std::exception_ptr> errors(r);
  const int count = static_cast<int>(selected.size());
  const int team = std::min(count, threads ? threads : omp_get_max_threads());
#pragma omp parallel num_threads(team)
  {
#pragma omp single
    out.threads = omp_get_num_threads();
#pragma omp for schedule(static)
    for (int k = 0; k < count; ++k) {
      const int i = selected[k];
      try {
        direct[i] =
            cut_direct(inst, std::span<const Spin>(out.best_spins.data() + i * out.n, out.n));
      } catch (...) {
        errors[i] = std::current_exception();
      }
    }
  }
  for (int i : selected) {
    if (errors[i]) {
      std::rethrow_exception(errors[i]);
    }
    if (direct[i] != cuts[i]) {
      return "replica " + std::to_string(i) + ": the direct cut gives " +
             std::to_string(direct[i]) + ", (W - best_energy) / 2 gives " + std::to_string(cuts[i]);
    }
  }
  return {};
}

void reports(const Context& ctx, const gpu::SbGpuReport& report, SolveTimes times, double comm,
             const std::string& rest, M1Result& output) {
  constexpr int length = 768;
  std::array<char, length> text{};
  std::vector<char> names;
  std::vector<double> values;
  std::vector<int> integers;
  phase(ctx, [&] {
    const auto name = gpu_device_info(ctx.device).name;
    std::snprintf(text.data(), 256, "%s", name.c_str());
    std::snprintf(text.data() + 256, 256, "%s", report.algorithm.c_str());
    std::snprintf(text.data() + 512, 256, "%s", rest.c_str());
    if (ctx.rank == 0) {
      names.resize(text.size() * ctx.size);
      values.resize(std::size_t{5} * ctx.size);
      integers.resize(std::size_t{3} * ctx.size);
      output.ranks.resize(ctx.size);
    }
  });
  const double local[] = {times.prep_ms, times.run_ms, times.check_ms, comm, report.tuning_ms};
  const int fields[] = {ctx.device, report.candidates, report.chosen};
  mpi_check(MPI_Gather(fields, 3, MPI_INT, integers.data(), 3, MPI_INT, 0, ctx.comm),
            "MPI_Gather device and algorithm");
  mpi_check(MPI_Gather(text.data(), length, MPI_CHAR, names.data(), length, MPI_CHAR, 0, ctx.comm),
            "MPI_Gather names");
  mpi_check(MPI_Gather(local, 5, MPI_DOUBLE, values.data(), 5, MPI_DOUBLE, 0, ctx.comm),
            "MPI_Gather reports");
  phase(ctx, [&] {
    auto& out = output.result;
    for (std::size_t h = 0; h < output.ranks.size(); ++h) {
      auto& rank = output.ranks[h];
      const auto* v = values.data() + h * 5;
      const auto* ids = integers.data() + h * 3;
      const auto* label = names.data() + h * length;
      rank.rest_algorithm = label + 512;
      rank.rank = static_cast<int>(h);
      rank.gpu_name = label;
      rank.device = ids[0];
      rank.replicas = out.replicas;
      rank.first_replica = out.first_replica;
      rank.times = {v[0], v[1], v[2]};
      rank.comm_ms = v[3];
      rank.threads = h == 0 ? out.threads : 0;
      rank.report = {report.product, label + 256, ids[1], ids[2], v[4]};
      out.times.prep_ms = std::max(out.times.prep_ms, v[0]);
      out.times.run_ms = std::max(out.times.run_ms, v[1]);
      out.times.check_ms = std::max(out.times.check_ms, v[2]);
      output.comm_ms = std::max(output.comm_ms, v[3]);
    }
  });
}

}  // namespace

M1Result run_m2(const Context& ctx, Exchange& ex, const Instance& inst, const SbParams& params,
                const M2Options& options, int trace_steps) {
  const auto validation = Clock::now();
  detail::M2Plan plan{};
  std::array<char, 1024> failure{};
  try {
    plan = detail::m2_plan(ctx, inst, params, options, trace_steps);
  } catch (const InvalidArgument&) {
    throw;  // Identical on all ranks, before any collective.
  } catch (const std::exception& error) {
    // A host allocation in the row norm calculation can fail on just one rank.
    std::snprintf(failure.data(), failure.size(), "validation: %s", error.what());
  }
  detail::agree(ctx, failure);
  const auto l = plan.layout;
  const auto n = num_spins(inst);
  const auto r = params.replicas;
  const bool device = options.gpu.check == gpu::SbGpuCheck::device;
  const bool state = options.gather_final_state && options.gpu.keep_final_state;
  mpi_check(MPI_Barrier(ctx.comm), "MPI_Barrier");
  const auto start = Clock::now();
  std::optional<State> storage;
  phase(ctx, [&] {
    check_memory(ctx, l, params, ex, options.sign_bits);
    storage.emplace(l, params, options);
    storage->init(inst, l, params, ctx.device, options);
  });
  auto& s = *storage;
  const auto st = s.stream.get();
  gpu::SbGpuReport report;
  if (s.pipeline) {
    for (const auto& b : s.pipeline->blocks) {
      s.pipeline->gather(ctx, ex, b, 0);
    }
    phase(ctx, [&] { SBMC_CUDA_CHECK(cudaStreamSynchronize(s.pipeline->communication.get())); });
  } else {
    phase(ctx, [&] { ex.gather(s.signs[0].data(), s.best.size(), st); });
  }
  phase(ctx, [&] {
    SBMC_CUDA_CHECK(cudaStreamSynchronize(st));
    report = s.product.tune(s.j.data(), s.signs[0].data(), s.d.f, st);
    SBMC_CUDA_CHECK(cudaStreamSynchronize(st));
  });
  const auto t1 = Clock::now();
  try {
    s.run(ex, params, plan.c0, report.chosen);
  } catch (const std::exception& error) {
    // The only abort in the library. A peer may already be waiting for this rank in a
    // different collective. Adding a status reduction at each step would serialize NCCL.
    std::fprintf(stderr, "run_m2: rank %d: %s\n", ctx.rank, error.what());
    std::fflush(stderr);
    MPI_Abort(ctx.comm, 1);
    throw;
  }
  const auto t2 = Clock::now();
  double comm = 0;
  Host host;
  if (device) {
    s.check_device(ctx, ex, 1 - params.steps % 2, report.chosen);
  }
  phase(ctx, [&] {
    for (const auto& timer : s.events) {
      comm += timer.elapsed_ms();
    }
    host.download(s, device, state);
  });
  // All ranks hold the same reduced energies. Broadcast the first discrepancy before
  // gathering any rows so that every rank reports the same internal error.
  if (device) {
    auto k = gpu::detail::first_energy_mismatch(host.energy, host.check);
    mpi_check(MPI_Bcast(&k, 1, MPI_INT64_T, 0, ctx.comm), "MPI_Bcast device check");
    if (k >= 0) {
      throw Error("run_m2: internal error: replica " + std::to_string(k) +
                  ": the device check gives energy " + std::to_string(host.check[k]) +
                  ", best_energy is " + std::to_string(host.energy[k]));
    }
  }
  M1Result output;
  auto& out = output.result;
  // Best signs are check inputs even when the caller discards them. Defer the optional
  // state and report gathers until the check and the injected failure phase both succeed.
  host.collect_best(ctx, l, n, r, out);
  std::array<char, 1024> mismatch{};
  phase(ctx, [&] {
    if (ctx.rank == 0) {
      out.n = n;
      out.replicas = r;
      out.first_replica = params.first_replica;
      out.steps = params.steps;
      out.c0 = plan.c0;
      out.total_weight = plan.total;
      const auto reason = check_root(inst, host, out, options.gpu.check_threads);
      std::snprintf(mismatch.data(), mismatch.size(), "%s", reason.c_str());
      if (!options.gather_spins) {
        std::vector<Spin>().swap(out.best_spins);
      }
    }
  });
  mpi_check(MPI_Bcast(mismatch.data(), static_cast<int>(mismatch.size()), MPI_CHAR, 0, ctx.comm),
            "MPI_Bcast check");
  if (mismatch[0]) {
    throw Error(std::string("run_m2: internal error: ") + mismatch.data());
  }
  phase(ctx, [&] {
    if (ctx.rank == options.fail_rank) {
      throw Error("injected failure");
    }
  });
  if (state) {
    host.collect_state(ctx, l, n, r, out);
  }
  const SolveTimes times{milliseconds(validation, t1), milliseconds(t1, t2),
                         milliseconds(t2, Clock::now())};
  reports(ctx, report, times, comm, s.product.rest_algorithm(report.chosen), output);
  if (ctx.rank == 0) {
    output.solve_ms = milliseconds(start, Clock::now());
  }
  return output;
}

}  // namespace sbmc::multi
