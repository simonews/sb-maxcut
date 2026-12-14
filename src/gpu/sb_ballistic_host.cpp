// cuBLASLt TN field and preparation of G6. Only the two input types vary.
#include "gpu/sb_ballistic.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <limits>
#include <map>
#include <mutex>
#include <tuple>

namespace sbmc::gpu {
namespace {

const char* name(SbPrecision p) {
  switch (p) {
    case SbPrecision::fp32:
      return "fp32";
    case SbPrecision::tf32:
      return "tf32";
    case SbPrecision::fp16:
      return "fp16";
    case SbPrecision::bf16:
      return "bf16";
  }
  return nullptr;
}

[[noreturn]] void reject(const std::string& reason) {
  throw InvalidArgument("run_sb_gpu_ballistic: " + reason);
}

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

}  // namespace

struct LtRealField::Impl {
  cublasLtHandle_t handle;
  MatmulDesc desc;
  Layout a, b, c;
  std::vector<cublasLtMatmulHeuristicResult_t> algorithms;
  std::vector<std::string> descriptions;
};

LtRealField::LtRealField(cublasLtHandle_t handle, SbPrecision precision, std::int64_t n_pad,
                         int replicas, int max_candidates) {
  if (n_pad < 1 || n_pad > std::numeric_limits<int>::max() || replicas < 1) {
    throw InvalidArgument("LtRealField: invalid n_pad or replicas");
  }
  if (max_candidates < 1 || max_candidates > 8) {
    throw InvalidArgument("LtRealField: max_candidates is outside [1, 8]");
  }
  impl_ = std::make_unique<Impl>();
  auto& d = *impl_;
  d.handle = handle;
  const auto compute =
      precision == SbPrecision::tf32 ? CUBLAS_COMPUTE_32F_FAST_TF32 : CUBLAS_COMPUTE_32F;
  const auto type = precision == SbPrecision::bf16   ? CUDA_R_16BF
                    : precision == SbPrecision::fp16 ? CUDA_R_16F
                                                     : CUDA_R_32F;
  SBMC_CUBLAS_CHECK(cublasLtMatmulDescCreate(d.desc.out(), compute, CUDA_R_32F));
  const auto op_a = static_cast<std::int32_t>(CUBLAS_OP_T);
  const auto op_b = static_cast<std::int32_t>(CUBLAS_OP_N);
  SBMC_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(d.desc.get(), CUBLASLT_MATMUL_DESC_TRANSA, &op_a,
                                                   sizeof(op_a)));
  SBMC_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(d.desc.get(), CUBLASLT_MATMUL_DESC_TRANSB, &op_b,
                                                   sizeof(op_b)));
  const auto n = static_cast<std::uint64_t>(n_pad);
  const auto r = static_cast<std::uint64_t>(replicas);
  SBMC_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(d.a.out(), type, n, n, n_pad));
  SBMC_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(d.b.out(), type, n, r, n_pad));
  SBMC_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(d.c.out(), CUDA_R_32F, n, r, n_pad));
  Preference preference;
  SBMC_CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(preference.out()));
  const auto max_workspace = static_cast<std::uint64_t>(kSbInt8WorkspaceBytes);
  SBMC_CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(preference.get(),
                                                         CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                         &max_workspace, sizeof(max_workspace)));
  std::array<cublasLtMatmulHeuristicResult_t, 8> results{};
  int returned = 0;
  SBMC_CUBLAS_CHECK(cublasLtMatmulAlgoGetHeuristic(handle, d.desc.get(), d.a.get(), d.b.get(),
                                                   d.c.get(), d.c.get(), preference.get(),
                                                   max_candidates, results.data(), &returned));
  for (int k = 0; k < returned; ++k) {
    const auto& candidate = results[static_cast<std::size_t>(k)];
    if (candidate.state == CUBLAS_STATUS_SUCCESS &&
        candidate.workspaceSize <= kSbInt8WorkspaceBytes) {
      d.algorithms.push_back(candidate);
      d.descriptions.push_back(describe(candidate.algo));
    }
  }
  if (d.algorithms.empty()) {
    throw GpuError("cuBLASLt", static_cast<int>(CUBLAS_STATUS_NOT_SUPPORTED),
                   "CUBLAS_STATUS_NOT_SUPPORTED", "no usable algorithm within 32 MiB",
                   "cublasLtMatmulAlgoGetHeuristic", __FILE__, __LINE__);
  }
}

LtRealField::~LtRealField() = default;
int LtRealField::candidates() const {
  return static_cast<int>(impl_->algorithms.size());
}
const std::string& LtRealField::description(int k) const {
  return impl_->descriptions.at(static_cast<std::size_t>(k));
}
void LtRealField::run(int k, const void* j, const void* s, float* f, void* workspace,
                      cudaStream_t stream) const {
  const auto& d = *impl_;
  const auto& algo = d.algorithms.at(static_cast<std::size_t>(k)).algo;
  const float alpha = 1.0f, beta = 0.0f;
  SBMC_CUBLAS_CHECK(cublasLtMatmul(d.handle, d.desc.get(), &alpha, j, d.a.get(), s, d.b.get(),
                                   &beta, f, d.c.get(), f, d.c.get(), &algo, workspace,
                                   kSbInt8WorkspaceBytes, stream));
}

std::int64_t sb_ballistic_device_bytes(int element_bytes, std::int64_t n_pad, int r, int m) {
  if ((element_bytes != 2 && element_bytes != 4) || n_pad < 1 || r < 1 || m < 1) {
    throw InvalidArgument("sb_ballistic_device_bytes: invalid width or dimensions");
  }
  const std::int64_t terms[][3] = {
      {element_bytes, n_pad, n_pad}, {17, n_pad, r}, {29, r, 1}, {4, m, 1}};
  std::int64_t total = (64LL << 20) + kSbInt8WorkspaceBytes;
  for (const auto& t : terms) {
    std::int64_t v;
    if (__builtin_mul_overflow(t[0], t[1], &v) || __builtin_mul_overflow(v, t[2], &v) ||
        __builtin_add_overflow(total, v, &total)) {
      return INT64_MAX;
    }
  }
  return total;
}

template <SbPrecision P>
void BallisticProduct<P>::check_options(const SbGpuOptions& o, const SbParams&) {
  if (!name(o.precision)) {
    reject("precision = " + std::to_string(static_cast<int>(o.precision)) +
           " is not fp32, tf32, fp16 or bf16");
  }
}

template <SbPrecision P>
auto BallisticProduct<P>::check_instance(const Instance& inst, const SbGpuOptions&) -> Plan {
  constexpr int limit = P == SbPrecision::fp32 ? 1 << 24 : P == SbPrecision::bf16 ? 256 : 2048;
  if (const auto* g = std::get_if<Graph>(&inst)) {
    for (std::size_t k = 0; k < g->edges.size(); ++k) {
      const auto& e = g->edges[k];
      if (e.w < -limit || e.w > limit) {
        reject("edge " + std::to_string(k) + " (u = " + std::to_string(e.u) +
               ", v = " + std::to_string(e.v) + ", w = " + std::to_string(e.w) +
               "): |w| must be at most " + std::to_string(limit) + " to be exact in " + name(P));
      }
    }
  }
  const auto norm = coupling_row_norm_max(inst);
  if (norm > (1 << 24)) {
    reject("L = max_i sum_j |J_ij| = " + std::to_string(norm) +
           " exceeds 2^24: the FP32 product would not be exact");
  }
  const auto n = sb_fp32_padded(num_spins(inst));
  if (n > INT32_MAX / static_cast<std::int64_t>(sizeof(S)) / n) {
    // At N_pad = 2^31 the FP32 byte count is one past UINT64_MAX.
    const auto bytes = sizeof(S) == 4 && n == (1LL << 31) ? "18446744073709551616"
                                                          : std::to_string(sizeof(S) * n * n);
    reject("J of " + bytes + " bytes exceeds 2^31 - 1: cuBLASLt faults beyond (phase 16)");
  }
  return {};
}

template <SbPrecision P>
void BallisticProduct<P>::check_device(int device) {
  int major = 0, minor = 0;
  SBMC_CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device));
  SBMC_CUDA_CHECK(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device));
  if (!sb_precision_supported(P, major, minor)) {
    const auto minimum = P == SbPrecision::tf32 || P == SbPrecision::bf16 ? "8.0" : "7.5";
    reject(std::string(name(P)) + " needs compute capability " + minimum + ", device " +
           std::to_string(device) + " has " + std::to_string(major) + "." + std::to_string(minor));
  }
}

namespace {

// Reuse the engine's exact dense bytes. Graph panels start as FP32 with zero padding.
// The input and output staging arrays together occupy at most 64 MiB.
template <class S>
DeviceBuffer<S> upload(const Instance& inst, std::int64_t n, std::span<const std::int8_t> dense) {
  if constexpr (std::is_same_v<S, float>) {
    return upload_dense_j_fp32(inst, n, dense);
  } else {
    DeviceBuffer<S> j(n * n);
    const auto real = num_spins(inst);
    const auto rows = std::min(n, (std::int64_t{64} << 20) / (6 * n));
    std::vector<float> fp(rows * n);
    std::vector<S> panel(rows * n);
    for (std::int64_t i = 0; i < n; i += rows) {
      const auto end = std::min(i + rows, n);
      const auto count = (end - i) * n;
      if (dense.empty()) {
        dense_rows_fp32(inst, i, end, n, fp);
      }
      for (std::int64_t k = 0; k < count; ++k) {
        const auto at = i * n + k;
        const float v = dense.empty() ? fp[k] : at < real * n ? dense[at] : 0.0f;
        panel[k] = detail::bsb_encode<S>(v);
      }
      SBMC_CUDA_CHECK(
          cudaMemcpy(j.data() + i * n, panel.data(), count * sizeof(S), cudaMemcpyHostToDevice));
    }
    SBMC_CUDA_CHECK(cudaDeviceSynchronize());
    return j;
  }
}

}  // namespace

template <SbPrecision P>
BallisticProduct<P>::BallisticProduct(const Instance& inst, const Plan&, std::int64_t n, int r,
                                      const SbGpuOptions& o, std::span<const std::int8_t> dense,
                                      cudaStream_t stream)
    : j_(upload<S>(inst, n, dense)),
      field_(handle_.get(), P, n, r, o.lt_candidates),
      stream_(stream),
      device_(o.device),
      replicas_(r),
      requested_(o.lt_candidates) {}

template <SbPrecision P>
void BallisticProduct<P>::prepare(const S* op, float* f) {
  // A different summation order may change the trajectory. Tune each shape once per
  // precision and device. Keep the opaque algorithm itself in case the heuristic order
  // changes. The descriptor can be reused with the same cuBLAS version. No device pointers.
  using Clock = std::chrono::steady_clock;
  const auto start = Clock::now();
  const auto key = std::make_tuple(device_, j_.size(), replicas_, requested_, field_.candidates());
  static std::mutex lock;
  struct Choice {
    int index;
    cublasLtMatmulAlgo_t algo;
  };
  static std::map<std::tuple<int, std::size_t, int, int, int>, Choice> choices;
  auto& impl = *field_.impl_;
  std::lock_guard guard(lock);
  const auto found = choices.find(key);
  if (found != choices.end()) {
    chosen_ = found->second.index;
    const auto at = static_cast<std::size_t>(chosen_);
    impl.algorithms[at].algo = found->second.algo;
    impl.descriptions[at] = describe(found->second.algo);
  } else {
    EventTimer timer;
    double best = std::numeric_limits<double>::infinity();
    for (int k = 0; k < field_.candidates(); ++k) {
      field_.run(k, j_.data(), op, f, workspace_.data(), stream_);
      for (int rep = 0; rep < 3; ++rep) {
        timer.start(stream_);
        field_.run(k, j_.data(), op, f, workspace_.data(), stream_);
        timer.stop(stream_);
        const auto time = timer.elapsed_ms();
        if (time < best) {
          best = time;
          chosen_ = k;
        }
      }
    }
    const auto at = static_cast<std::size_t>(chosen_);
    choices.emplace(key, Choice{chosen_, impl.algorithms[at].algo});
  }
  tuning_ms_ = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

template <SbPrecision P>
void BallisticProduct<P>::run(const S* op, float* f) const {
  field_.run(chosen_, j_.data(), op, f, workspace_.data(), stream_);
}

template <SbPrecision P>
SbGpuReport BallisticProduct<P>::report() const {
  return {std::string("lt_") + name(P), field_.description(chosen_), field_.candidates(), chosen_,
          tuning_ms_};
}

template class BallisticProduct<SbPrecision::fp32>;
template class BallisticProduct<SbPrecision::tf32>;
template class BallisticProduct<SbPrecision::fp16>;
template class BallisticProduct<SbPrecision::bf16>;

}  // namespace sbmc::gpu
