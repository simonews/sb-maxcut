// O1: row panels of J, a ring of device slots and two non-blocking streams.
// A slot is reusable as soon as its last GEMM finishes, even across step boundaries.
#include "gpu/sb_stream.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <limits>
#include <optional>
#include <string>
#include <vector>

#include "gpu/sb_fp32.hpp"
#include "gpu/sb_int8.hpp"

namespace sbmc::gpu {
namespace {

using Clock = std::chrono::steady_clock;
constexpr std::int64_t kMaxPanel = std::int64_t{1} << 30;

[[noreturn]] void reject(const std::string& reason) {
  throw InvalidArgument(std::string(StreamProduct::kRun) + ": " + reason);
}

std::string mib(std::int64_t bytes) {
  return std::to_string((bytes + 1048575) / 1048576) + " MiB";
}

PinnedBuffer<std::int8_t> allocate_pinned(std::int64_t bytes, std::int64_t total) {
  try {
    return PinnedBuffer<std::int8_t>(bytes);
  } catch (const GpuError& e) {
    throw GpuError(e.library(), e.code(), e.name(), e.message(),
                   "run_sb_gpu_stream: pinned panel " + mib(bytes) + ", total " + mib(total) +
                       ": " + e.expression(),
                   e.file(), e.line());
  }
}

std::int64_t add_bytes(std::int64_t a, std::int64_t b) {
  return a > INT64_MAX - b ? INT64_MAX : a + b;
}

}  // namespace

SbStreamPlan sb_stream_plan(std::int64_t n_pad, int replicas, int steps, std::int64_t panel_bytes,
                            int buffers, std::int64_t resident_bytes, std::int64_t free_bytes) {
  if (n_pad < 128 || n_pad > INT32_MAX || n_pad % 128 != 0) {
    throw InvalidArgument("sb_stream_plan: n_pad must be a multiple of 128 in [128, 2^31 - 1]");
  }
  if (replicas < 1 || steps < 1) {
    throw InvalidArgument("sb_stream_plan: replicas and steps must be positive");
  }
  if (panel_bytes < 1 || panel_bytes > kMaxPanel || (buffers != 2 && buffers != 3) ||
      resident_bytes < -1 || free_bytes < 0) {
    throw InvalidArgument("sb_stream_plan: invalid panel, buffer count or memory budget");
  }
  const auto p = std::clamp<std::int64_t>(panel_bytes / (128 * n_pad) * 128, 128, n_pad);
  const auto q = (n_pad + p - 1) / p;
  const auto matrix = n_pad * n_pad;
  const auto panel = p * n_pad;
  const auto g2 = sb_int8_device_bytes(n_pad, replicas, steps);
  const auto base = g2 - matrix;
  auto k = resident_bytes >= matrix ? q : resident_bytes / panel;
  if (resident_bytes == -1) {
    const auto available = std::max<std::int64_t>(0, free_bytes - kSbStreamSafety);
    const auto budget = std::max<std::int64_t>(0, available - base);
    k = budget >= matrix ? q : std::clamp<std::int64_t>(budget / panel - buffers, 0, q - 1);
  }
  const auto resident = k == q ? matrix : k * panel;
  const int slots = k == q ? 0 : buffers;
  const auto device = add_bytes(add_bytes(base, resident), slots * panel);
  return {p, q, n_pad % p, k, resident, matrix - resident, device, slots};
}

void StreamProduct::check_options(const SbGpuOptions& o, const SbParams&) {
  if (o.stream_panel_bytes < 1 || o.stream_panel_bytes > kMaxPanel) {
    reject("stream_panel_bytes = " + std::to_string(o.stream_panel_bytes) +
           " is outside [1, 2^30]");
  }
  if (o.stream_buffers != 2 && o.stream_buffers != 3) {
    reject("stream_buffers = " + std::to_string(o.stream_buffers) + " must be 2 or 3");
  }
  if (o.stream_resident_bytes < -1) {
    reject("stream_resident_bytes = " + std::to_string(o.stream_resident_bytes) +
           " must be -1 (auto), 0 or positive");
  }
  if (o.cuda_graph) {
    reject("cuda_graph is not supported (copies run on a second stream)");
  }
}

void StreamProduct::check_shape(Plan& plan, std::int64_t n_pad, const SbParams& params) {
  const auto bytes = std::uint64_t{4} * n_pad * params.replicas;
  if (bytes > INT32_MAX) {
    reject("4 N_pad R = " + std::to_string(bytes) +
           " exceeds 2^31 - 1 (cuBLASLt spans of the field, phase 16)");
  }
  plan.steps = params.steps;
}

std::int64_t StreamProduct::device_bytes(const Plan& p, std::int64_t n_pad, int replicas,
                                         int steps) {
  const auto resident = std::max<std::int64_t>(0, p.resident_bytes);
  return sb_stream_plan(n_pad, replicas, steps, p.panel_bytes, p.buffers, resident, 0).device_bytes;
}

namespace {
using MatmulDesc = Descriptor<cublasLtMatmulDesc_t, cublasLtMatmulDescDestroy>;
using Layout = Descriptor<cublasLtMatrixLayout_t, cublasLtMatrixLayoutDestroy>;
using Preference = Descriptor<cublasLtMatmulPreference_t, cublasLtMatmulPreferenceDestroy>;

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

// One block of columns. Unlike a distributed block, each panel spans all of N_pad.
// A, B and C have the same leading dimension, including for a short final panel.
struct PanelField {
  CublasLtHandle handle;
  DeviceBuffer<unsigned char> workspace{kSbInt8WorkspaceBytes};
  MatmulDesc desc;
  Layout a, b, c, tail_a, tail_c;
  std::vector<cublasLtMatmulAlgo_t> tails;
  std::vector<std::string> rest;
  std::vector<cublasLtMatmulHeuristicResult_t> algorithms;
  std::vector<std::string> descriptions;

  PanelField(std::int64_t n_pad, int replicas, int max_candidates, const SbStreamPlan& plan);
  void multiply(int k, bool tail, const std::int8_t* j, const std::int8_t* s, std::int32_t* f,
                cudaStream_t stream) const;
};

PanelField::PanelField(std::int64_t n_pad, int replicas, int max_candidates,
                       const SbStreamPlan& plan) {
  SBMC_CUBLAS_CHECK(cublasLtMatmulDescCreate(desc.out(), CUBLAS_COMPUTE_32I, CUDA_R_32I));
  const auto op_a = static_cast<std::int32_t>(CUBLAS_OP_T);
  const auto op_b = static_cast<std::int32_t>(CUBLAS_OP_N);
  SBMC_CUBLAS_CHECK(
      cublasLtMatmulDescSetAttribute(desc.get(), CUBLASLT_MATMUL_DESC_TRANSA, &op_a, sizeof(op_a)));
  SBMC_CUBLAS_CHECK(
      cublasLtMatmulDescSetAttribute(desc.get(), CUBLASLT_MATMUL_DESC_TRANSB, &op_b, sizeof(op_b)));
  const auto n = static_cast<std::uint64_t>(n_pad);
  const auto r = static_cast<std::uint64_t>(replicas);
  const auto m = static_cast<std::uint64_t>(plan.panel_rows);
  SBMC_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(a.out(), CUDA_R_8I, n, m, n_pad));
  SBMC_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(b.out(), CUDA_R_8I, n, r, n_pad));
  SBMC_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(c.out(), CUDA_R_32I, m, r, n_pad));
  Preference preference;
  SBMC_CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(preference.out()));
  const auto max_workspace = static_cast<std::uint64_t>(kSbInt8WorkspaceBytes);
  SBMC_CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(preference.get(),
                                                         CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                         &max_workspace, sizeof(max_workspace)));
  std::array<cublasLtMatmulHeuristicResult_t, 8> results{};
  int returned = 0;
  SBMC_CUBLAS_CHECK(cublasLtMatmulAlgoGetHeuristic(handle.get(), desc.get(), a.get(), b.get(),
                                                   c.get(), c.get(), preference.get(),
                                                   max_candidates, results.data(), &returned));
  for (int k = 0; k < returned; ++k) {
    const auto& candidate = results[static_cast<std::size_t>(k)];
    if (candidate.state == CUBLAS_STATUS_SUCCESS &&
        candidate.workspaceSize <= kSbInt8WorkspaceBytes) {
      algorithms.push_back(candidate);
      descriptions.push_back(describe(candidate.algo));
    }
  }
  const auto unsupported = [] {
    throw GpuError("cuBLASLt", static_cast<int>(CUBLAS_STATUS_NOT_SUPPORTED),
                   "CUBLAS_STATUS_NOT_SUPPORTED", "no usable algorithm within 32 MiB",
                   "cublasLtMatmulAlgoGetHeuristic", __FILE__, __LINE__);
  };
  if (algorithms.empty()) {
    unsupported();
  }
  rest.resize(algorithms.size());
  if (!plan.rest_rows) {
    return;
  }
  const auto tail = static_cast<std::uint64_t>(plan.rest_rows);
  SBMC_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(tail_a.out(), CUDA_R_8I, n, tail, n_pad));
  SBMC_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(tail_c.out(), CUDA_R_32I, tail, r, n_pad));
  const auto ta = tail_a.get();
  const auto tc = tail_c.get();
  std::optional<cublasLtMatmulAlgo_t> fallback;
  for (std::size_t k = 0; k < algorithms.size(); ++k) {
    const auto& algo = algorithms[k].algo;
    cublasLtMatmulHeuristicResult_t check{};
    const auto status =
        cublasLtMatmulAlgoCheck(handle.get(), desc.get(), ta, b.get(), tc, tc, &algo, &check);
    if (status == CUBLAS_STATUS_SUCCESS && check.state == CUBLAS_STATUS_SUCCESS &&
        check.workspaceSize <= max_workspace) {
      tails.push_back(algo);
      rest[k] = "same";
      continue;
    }
    if (!fallback) {
      cublasLtMatmulHeuristicResult_t first{};
      SBMC_CUBLAS_CHECK(cublasLtMatmulAlgoGetHeuristic(handle.get(), desc.get(), ta, b.get(), tc,
                                                       tc, preference.get(), 1, &first, &returned));
      if (!returned || first.state != CUBLAS_STATUS_SUCCESS ||
          first.workspaceSize > max_workspace) {
        unsupported();
      }
      fallback = first.algo;
    }
    tails.push_back(*fallback);
    rest[k] = describe(*fallback);
    std::replace(rest[k].begin(), rest[k].end(), ' ', ',');
  }
}

void PanelField::multiply(int k, bool tail, const std::int8_t* j, const std::int8_t* s,
                          std::int32_t* f, cudaStream_t stream) const {
  const auto left = tail ? tail_a.get() : a.get();
  const auto out = tail ? tail_c.get() : c.get();
  const auto* algo = tail ? &tails[k] : &algorithms[k].algo;
  const std::int32_t alpha = 1, beta = 0;
  SBMC_CUBLAS_CHECK(cublasLtMatmul(handle.get(), desc.get(), &alpha, j, left, s, b.get(), &beta, f,
                                   out, f, out, algo, workspace.data(), workspace.bytes(), stream));
}

struct Slot {
  explicit Slot(std::size_t bytes) : staging(bytes) {}
  DeviceBuffer<std::int8_t> staging;
  DependencyEvent ready, free;
};

template <class Op>
double best_time(cudaStream_t stream, Op op) {
  EventTimer timer;
  op();
  double best = std::numeric_limits<double>::infinity();
  for (int i = 0; i < 3; ++i) {
    timer.start(stream);
    op();
    timer.stop(stream);
    best = std::min(best, timer.elapsed_ms());
  }
  return best;
}

}  // namespace

struct StreamProduct::Impl {
  const SbStreamPlan plan;
  const std::int64_t n, panel;
  cudaStream_t engine;
  Stream copy;
  PanelField field;
  DeviceBuffer<S> resident;
  std::vector<PinnedBuffer<S>> pinned;
  std::vector<Slot> slots;
  std::uint64_t uses = 0;
  int chosen = 0;
  double tuning_ms = 0.0, copy_ms = 0.0, panel_ms = 0.0;

  Impl(const Instance& inst, SbStreamPlan layout, std::int64_t stride, int replicas, int candidates,
       cudaStream_t stream)
      : plan(layout),
        n(stride),
        panel(plan.panel_rows * n),
        engine(stream),
        field(n, replicas, candidates, plan),
        resident(plan.resident_bytes) {
    if (plan.resident_panels) {
      std::vector<S> temp(panel);
      for (std::int64_t q = 0; q < plan.resident_panels; ++q) {
        const auto first = q * plan.panel_rows;
        const auto end = std::min(first + plan.panel_rows, n);
        const auto bytes = static_cast<std::size_t>((end - first) * n);
        dense_rows_int8(inst, first, end, n, std::span<S>(temp).first(bytes));
        SBMC_CUDA_CHECK(cudaMemcpyAsync(resident.data() + first * n, temp.data(), bytes,
                                        cudaMemcpyHostToDevice, engine));
        SBMC_CUDA_CHECK(cudaStreamSynchronize(engine));
      }
    }
    for (std::int64_t q = plan.resident_panels; q < plan.panels; ++q) {
      const auto first = q * plan.panel_rows;
      const auto end = std::min(first + plan.panel_rows, n);
      pinned.push_back(allocate_pinned((end - first) * n, plan.pinned_bytes));
      dense_rows_int8(inst, first, end, n, pinned.back().span());
    }
    slots.reserve(plan.buffers);
    for (int i = 0; i < plan.buffers; ++i) {
      slots.emplace_back(panel);
    }
  }

  void multiply(std::int64_t q, const S* j, const S* s, F* f) const {
    const bool tail = plan.rest_rows && q == plan.panels - 1;
    field.multiply(chosen, tail, j, s, f + q * plan.panel_rows, engine);
  }
};

StreamProduct::StreamProduct(const Instance& inst, const Plan& p, std::int64_t n_pad, int replicas,
                             const SbGpuOptions& o, std::span<const S>, cudaStream_t engine) {
  std::size_t available = 0, capacity = 0;
  SBMC_CUDA_CHECK(cudaMemGetInfo(&available, &capacity));
  const auto plan = sb_stream_plan(n_pad, replicas, p.steps, p.panel_bytes, p.buffers,
                                   p.resident_bytes, static_cast<std::int64_t>(available));
  impl_ = std::make_unique<Impl>(inst, plan, n_pad, replicas, o.lt_candidates, engine);
}

StreamProduct::~StreamProduct() noexcept {
  detail::forget_release_error(cudaStreamSynchronize(impl_->copy.get()));
}

void StreamProduct::prepare(const S* s, F* f) {
  const auto start = Clock::now();
  auto& d = *impl_;
  const auto copy = d.copy.get();
  auto* first = d.resident.data();
  if (!first) {
    first = d.slots.front().staging.data();
    SBMC_CUDA_CHECK(
        cudaMemcpyAsync(first, d.pinned.front().data(), d.panel, cudaMemcpyHostToDevice, copy));
    SBMC_CUDA_CHECK(cudaStreamSynchronize(copy));
  }
  // Host panel generation may have lowered the GPU clock (hypothesis from F19-R1).
  // Warm up before timing any candidate, including the first one.
  EventTimer warm;
  double elapsed = 0.0;
  for (int i = 0; i < 1000 && (i < 3 || elapsed < 100.0); ++i) {
    warm.start(d.engine);
    d.field.multiply(0, false, first, s, f, d.engine);
    warm.stop(d.engine);
    elapsed += warm.elapsed_ms();
  }
  d.panel_ms = std::numeric_limits<double>::infinity();
  for (int k = 0; k < static_cast<int>(d.field.algorithms.size()); ++k) {
    const auto cost =
        best_time(d.engine, [&] { d.field.multiply(k, false, first, s, f, d.engine); });
    if (cost < d.panel_ms) {
      d.panel_ms = cost;
      d.chosen = k;
    }
  }
  if (!d.pinned.empty()) {
    // When only a short tail streams, use a temporary full panel for the isolated timing.
    PinnedBuffer<S> scratch;
    const auto* source = d.pinned.front().data();
    if (d.pinned.front().size() < static_cast<std::size_t>(d.panel)) {
      scratch = allocate_pinned(d.panel, d.plan.pinned_bytes + d.panel);
      std::fill_n(scratch.data(), d.panel, S{1});
      source = scratch.data();
    }
    d.copy_ms = best_time(copy, [&] {
      SBMC_CUDA_CHECK(cudaMemcpyAsync(d.slots.front().staging.data(), source, d.panel,
                                      cudaMemcpyHostToDevice, copy));
    });
  }
  SBMC_CUDA_CHECK(cudaStreamSynchronize(copy));
  SBMC_CUDA_CHECK(cudaStreamSynchronize(d.engine));
  d.tuning_ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

void StreamProduct::run(const S* s, F* f) {
  auto& d = *impl_;
  const auto k = d.plan.resident_panels;
  const auto streamed = d.plan.panels - k;
  std::int64_t next = 0;
  const auto resident_until = [&](std::int64_t end) {
    for (; next < end; ++next) {
      d.multiply(next, d.resident.data() + next * d.panel, s, f);
    }
  };
  if (!streamed) {
    resident_until(k);
    return;
  }
  const auto copy = d.copy.get();
  for (std::int64_t j = 0; j < streamed; ++j) {
    auto& slot = d.slots[d.uses++ % d.slots.size()];
    const auto& src = d.pinned[j];
    // An unrecorded event is complete. A wait snapshots the last record at enqueue
    // time, so later records cannot redirect a pending wait to a different generation.
    SBMC_CUDA_CHECK(cudaStreamWaitEvent(copy, slot.free.get(), 0));
    SBMC_CUDA_CHECK(cudaMemcpyAsync(slot.staging.data(), src.data(), src.bytes(),
                                    cudaMemcpyHostToDevice, copy));
    SBMC_CUDA_CHECK(cudaEventRecord(slot.ready.get(), copy));
    SBMC_CUDA_CHECK(cudaStreamWaitEvent(d.engine, slot.ready.get(), 0));
    d.multiply(k + j, slot.staging.data(), s, f);
    SBMC_CUDA_CHECK(cudaEventRecord(slot.free.get(), d.engine));
    resident_until((j + 1) * k / streamed);
  }
}

SbGpuReport StreamProduct::report() const {
  const auto& d = *impl_;
  auto algorithm = d.field.descriptions[d.chosen];
  if (d.plan.rest_rows) {
    algorithm += " rest=" + d.field.rest[d.chosen];
  }
  SbGpuReport out{"lt_int8_stream", algorithm, static_cast<int>(d.field.algorithms.size()),
                  d.chosen, d.tuning_ms};
  out.stream_panels = d.plan.panels;
  out.stream_panel_rows = d.plan.panel_rows;
  out.stream_resident_panels = d.plan.resident_panels;
  out.stream_buffers = d.plan.buffers;
  out.stream_pinned_bytes = d.plan.pinned_bytes;
  out.stream_copy_ms = d.copy_ms;
  out.stream_panel_ms = d.panel_ms;
  return out;
}

}  // namespace sbmc::gpu
