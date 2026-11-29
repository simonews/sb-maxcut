// cuBLASLt INT8 TN field product for G2, independent of the phase 08 benchmark.
#include "gpu/sb_int8.hpp"

#include <array>
#include <limits>
#include <vector>

#include "gpu/check.hpp"

namespace sbmc::gpu {
namespace {

template <class Handle, auto Destroy>
class Descriptor {
 public:
  Descriptor() = default;
  ~Descriptor() {
    if (handle_ != Handle{}) {
      (void)Destroy(handle_);
    }
  }
  Descriptor(const Descriptor&) = delete;
  Descriptor& operator=(const Descriptor&) = delete;
  Handle get() const noexcept { return handle_; }
  Handle* out() noexcept { return &handle_; }

 private:
  Handle handle_{};
};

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

struct LtInt8Field::Impl {
  cublasLtHandle_t handle;
  MatmulDesc desc;
  Layout a, b, c;
  std::vector<cublasLtMatmulHeuristicResult_t> algorithms;
  std::vector<std::string> descriptions;
};

LtInt8Field::LtInt8Field(cublasLtHandle_t handle, std::int64_t n_pad, int replicas,
                         int max_candidates) {
  if (n_pad < 1 || n_pad > std::numeric_limits<int>::max() || replicas < 1) {
    throw InvalidArgument("LtInt8Field: invalid n_pad or replicas");
  }
  if (max_candidates < 1 || max_candidates > 8) {
    throw InvalidArgument("LtInt8Field: max_candidates is outside [1, 8]");
  }
  impl_ = std::make_unique<Impl>();
  auto& d = *impl_;
  d.handle = handle;
  SBMC_CUBLAS_CHECK(cublasLtMatmulDescCreate(d.desc.out(), CUBLAS_COMPUTE_32I, CUDA_R_32I));
  const auto op_a = static_cast<std::int32_t>(CUBLAS_OP_T);
  const auto op_b = static_cast<std::int32_t>(CUBLAS_OP_N);
  SBMC_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(d.desc.get(), CUBLASLT_MATMUL_DESC_TRANSA, &op_a,
                                                   sizeof(op_a)));
  SBMC_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(d.desc.get(), CUBLASLT_MATMUL_DESC_TRANSB, &op_b,
                                                   sizeof(op_b)));
  const auto n = static_cast<std::uint64_t>(n_pad);
  const auto r = static_cast<std::uint64_t>(replicas);
  SBMC_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(d.a.out(), CUDA_R_8I, n, n, n_pad));
  SBMC_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(d.b.out(), CUDA_R_8I, n, r, n_pad));
  SBMC_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(d.c.out(), CUDA_R_32I, n, r, n_pad));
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

LtInt8Field::~LtInt8Field() = default;
int LtInt8Field::candidates() const {
  return static_cast<int>(impl_->algorithms.size());
}
const std::string& LtInt8Field::description(int k) const {
  return impl_->descriptions.at(static_cast<std::size_t>(k));
}
void LtInt8Field::run(int k, const std::int8_t* j, const std::int8_t* s, std::int32_t* f,
                      void* workspace, cudaStream_t stream) const {
  const auto& d = *impl_;
  const auto& algo = d.algorithms.at(static_cast<std::size_t>(k)).algo;
  const std::int32_t alpha = 1, beta = 0;
  SBMC_CUBLAS_CHECK(cublasLtMatmul(d.handle, d.desc.get(), &alpha, j, d.a.get(), s, d.b.get(),
                                   &beta, f, d.c.get(), f, d.c.get(), &algo, workspace,
                                   kSbInt8WorkspaceBytes, stream));
}

}  // namespace sbmc::gpu
