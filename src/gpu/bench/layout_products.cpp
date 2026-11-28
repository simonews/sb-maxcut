// Library products of sbmc_bench layout (src/gpu/bench/layout.hpp): cuBLAS, cuBLASLt and
// cuSPARSE, with the rejected combinations kept as a Rejection instead of an error.
#include <cstdint>
#include <limits>
#include <optional>
#include <string>

#include <sbmc/error.hpp>

#include "gpu/bench/layout.hpp"
#include "gpu/check.hpp"

namespace sbmc::gpu::bench {
namespace {

bool is_rejection(cublasStatus_t status) {
  return status == CUBLAS_STATUS_NOT_SUPPORTED || status == CUBLAS_STATUS_INVALID_VALUE ||
         status == CUBLAS_STATUS_ARCH_MISMATCH;
}

bool is_rejection(cusparseStatus_t status) {
  return status == CUSPARSE_STATUS_NOT_SUPPORTED || status == CUSPARSE_STATUS_INVALID_VALUE ||
         status == CUSPARSE_STATUS_ARCH_MISMATCH ||
         status == CUSPARSE_STATUS_MATRIX_TYPE_NOT_SUPPORTED;
}

std::string status_name(cublasStatus_t status) {
  const char* const name = cublasGetStatusName(status);
  return name != nullptr ? name : "CUBLAS_STATUS_" + std::to_string(static_cast<int>(status));
}

std::string status_name(cusparseStatus_t status) {
  const char* const name = cusparseGetErrorName(status);
  return name != nullptr ? name : "CUSPARSE_STATUS_" + std::to_string(static_cast<int>(status));
}

// A library call that may reject the combination: success gives nothing, a rejection gives it,
// any other status throws GpuError through the check macro of the library.
#define SBMC_LAYOUT_CUBLAS(expr)                                                               \
  do {                                                                                         \
    const cublasStatus_t sbmc_layout_status_ = (expr);                                         \
    if (sbmc_layout_status_ != CUBLAS_STATUS_SUCCESS) {                                        \
      if (is_rejection(sbmc_layout_status_)) {                                                 \
        return Rejection{call_name(#expr), status_name(sbmc_layout_status_)};                  \
      }                                                                                        \
      ::sbmc::gpu::detail::throw_cublas_error(sbmc_layout_status_, #expr, __FILE__, __LINE__); \
    }                                                                                          \
  } while (false)

#define SBMC_LAYOUT_CUSPARSE(expr)                                                               \
  do {                                                                                           \
    const cusparseStatus_t sbmc_layout_status_ = (expr);                                         \
    if (sbmc_layout_status_ != CUSPARSE_STATUS_SUCCESS) {                                        \
      if (is_rejection(sbmc_layout_status_)) {                                                   \
        return Rejection{call_name(#expr), status_name(sbmc_layout_status_)};                    \
      }                                                                                          \
      ::sbmc::gpu::detail::throw_cusparse_error(sbmc_layout_status_, #expr, __FILE__, __LINE__); \
    }                                                                                            \
  } while (false)

// The function name of a call expression: "cublasSgemm(h, ...)" -> "cublasSgemm".
std::string call_name(const char* expression) {
  const std::string text(expression);
  return text.substr(0, text.find('('));
}

int as_int(std::int64_t value, const char* what) {
  if (value < 0 || value > std::numeric_limits<int>::max()) {
    throw InvalidArgument(std::string(what) + " " + std::to_string(value) +
                          " does not fit an int of cuBLAS");
  }
  return static_cast<int>(value);
}

template <class T>
std::optional<Rejection> set_layout_attribute(cublasLtMatrixLayout_t layout,
                                              cublasLtMatrixLayoutAttribute_t attribute,
                                              const T& value) {
  SBMC_LAYOUT_CUBLAS(cublasLtMatrixLayoutSetAttribute(layout, attribute, &value, sizeof(value)));
  return std::nullopt;
}

}  // namespace

bool LayoutProduct::run(cudaStream_t stream) {
  if (rejection_) {
    throw InvalidArgument("LayoutProduct::run: the combination was rejected by the library");
  }
  rejection_ = execute(stream);
  return !rejection_;
}

// --- cuBLAS FP32 ------------------------------------------------------------------------------

SgemmProduct::SgemmProduct(cublasHandle_t handle, Layout layout, std::int64_t n_pad, int replicas,
                           const float* j, const float* s, float* f)
    : handle_(handle),
      layout_(layout),
      n_pad_(as_int(n_pad, "N_pad")),
      replicas_(replicas),
      j_(j),
      s_(s),
      f_(f) {
  algorithm_ = "NN";
  SBMC_CUBLAS_CHECK(cublasSetMathMode(handle_, CUBLAS_DEFAULT_MATH));
}

std::optional<Rejection> SgemmProduct::execute(cudaStream_t stream) {
  SBMC_CUBLAS_CHECK(cublasSetStream(handle_, stream));
  const float alpha = 1.0f;
  const float beta = 0.0f;
  const int n = n_pad_;
  const int r = replicas_;
  if (layout_ == Layout::col) {
    SBMC_LAYOUT_CUBLAS(cublasSgemm(handle_, CUBLAS_OP_N, CUBLAS_OP_N, n, r, n, &alpha, j_, n, s_, n,
                                   &beta, f_, n));
  } else {
    SBMC_LAYOUT_CUBLAS(cublasSgemm(handle_, CUBLAS_OP_N, CUBLAS_OP_N, r, n, n, &alpha, s_, r, j_, n,
                                   &beta, f_, r));
  }
  return std::nullopt;
}

// --- cuBLASLt INT8 ----------------------------------------------------------------------------

LtInt8Product::LtInt8Product(cublasLtHandle_t handle, Layout layout, std::int64_t n_pad,
                             int replicas, const std::int8_t* j, const std::int8_t* s,
                             std::int32_t* f, void* workspace, std::size_t workspace_bytes)
    : handle_(handle),
      layout_(layout),
      n_pad_(n_pad),
      replicas_(replicas),
      j_(j),
      s_(s),
      f_(f),
      workspace_(workspace),
      workspace_bytes_(workspace_bytes) {
  if (layout_ == Layout::col) {
    algorithm_ = "TN";
    rejection_ = setup(CUBLAS_OP_T);
    return;
  }
  algorithm_ = "ROW_T";
  rejection_ = setup(CUBLAS_OP_T);
  if (rejection_) {
    const std::optional<Rejection> with_t = rejection_;
    algorithm_ = "ROW_N";
    rejection_ = setup(CUBLAS_OP_N);
    if (rejection_) {
      algorithm_ = "ROW";
      rejection_->call =
          "op T: " + with_t->call + " " + with_t->status + "; op N: " + rejection_->call;
    }
  }
}

std::optional<Rejection> LtInt8Product::setup(cublasOperation_t op_j) {
  const auto n = static_cast<std::uint64_t>(n_pad_);
  const auto r = static_cast<std::uint64_t>(replicas_);
  SBMC_LAYOUT_CUBLAS(cublasLtMatmulDescCreate(desc_.out(), CUBLAS_COMPUTE_32I, CUDA_R_32I));
  const auto op_a = static_cast<std::int32_t>(op_j);
  const auto op_b = static_cast<std::int32_t>(CUBLAS_OP_N);
  SBMC_LAYOUT_CUBLAS(cublasLtMatmulDescSetAttribute(desc_.get(), CUBLASLT_MATMUL_DESC_TRANSA, &op_a,
                                                    sizeof(op_a)));
  SBMC_LAYOUT_CUBLAS(cublasLtMatmulDescSetAttribute(desc_.get(), CUBLASLT_MATMUL_DESC_TRANSB, &op_b,
                                                    sizeof(op_b)));
  // A = J, N_pad x N_pad column-major (symmetric: the same for op T and op N).
  SBMC_LAYOUT_CUBLAS(cublasLtMatrixLayoutCreate(a_.out(), CUDA_R_8I, n, n, n_pad_));
  if (layout_ == Layout::col) {
    SBMC_LAYOUT_CUBLAS(cublasLtMatrixLayoutCreate(b_.out(), CUDA_R_8I, n, r, n_pad_));
    SBMC_LAYOUT_CUBLAS(cublasLtMatrixLayoutCreate(c_.out(), CUDA_R_32I, n, r, n_pad_));
  } else {
    const auto order = static_cast<std::int32_t>(CUBLASLT_ORDER_ROW);
    SBMC_LAYOUT_CUBLAS(cublasLtMatrixLayoutCreate(b_.out(), CUDA_R_8I, n, r, replicas_));
    SBMC_LAYOUT_CUBLAS(cublasLtMatrixLayoutCreate(c_.out(), CUDA_R_32I, n, r, replicas_));
    if (auto rejected = set_layout_attribute(b_.get(), CUBLASLT_MATRIX_LAYOUT_ORDER, order)) {
      return rejected;
    }
    if (auto rejected = set_layout_attribute(c_.get(), CUBLASLT_MATRIX_LAYOUT_ORDER, order)) {
      return rejected;
    }
  }
  detail::LtPreference preference;
  SBMC_LAYOUT_CUBLAS(cublasLtMatmulPreferenceCreate(preference.out()));
  const auto max_workspace = static_cast<std::uint64_t>(workspace_bytes_);
  SBMC_LAYOUT_CUBLAS(cublasLtMatmulPreferenceSetAttribute(preference.get(),
                                                          CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                          &max_workspace, sizeof(max_workspace)));
  int returned = 0;
  heuristic_ = cublasLtMatmulHeuristicResult_t{};
  SBMC_LAYOUT_CUBLAS(cublasLtMatmulAlgoGetHeuristic(handle_, desc_.get(), a_.get(), b_.get(),
                                                    c_.get(), c_.get(), preference.get(), 1,
                                                    &heuristic_, &returned));
  if (returned == 0) {
    return Rejection{"cublasLtMatmulAlgoGetHeuristic", "no algorithm"};
  }
  if (heuristic_.state != CUBLAS_STATUS_SUCCESS) {
    return Rejection{"cublasLtMatmulAlgoGetHeuristic", status_name(heuristic_.state)};
  }
  if (heuristic_.workspaceSize > workspace_bytes_) {
    return Rejection{"cublasLtMatmulAlgoGetHeuristic", "workspace above the limit"};
  }
  return std::nullopt;
}

std::optional<Rejection> LtInt8Product::execute(cudaStream_t stream) {
  const std::int32_t alpha = 1;
  const std::int32_t beta = 0;
  SBMC_LAYOUT_CUBLAS(cublasLtMatmul(handle_, desc_.get(), &alpha, j_, a_.get(), s_, b_.get(), &beta,
                                    f_, c_.get(), f_, c_.get(), &heuristic_.algo, workspace_,
                                    workspace_bytes_, stream));
  return std::nullopt;
}

// --- cuBLAS GemmEx INT8 -------------------------------------------------------------------------

GemmExInt8Product::GemmExInt8Product(cublasHandle_t handle, std::int64_t n_pad, int replicas,
                                     const std::int8_t* j, const std::int8_t* s, std::int32_t* f)
    : handle_(handle), n_pad_(as_int(n_pad, "N_pad")), replicas_(replicas), j_(j), s_(s), f_(f) {
  algorithm_ = "NN";
  SBMC_CUBLAS_CHECK(cublasSetMathMode(handle_, CUBLAS_DEFAULT_MATH));
}

std::optional<Rejection> GemmExInt8Product::execute(cudaStream_t stream) {
  SBMC_CUBLAS_CHECK(cublasSetStream(handle_, stream));
  const std::int32_t alpha = 1;
  const std::int32_t beta = 0;
  const int n = n_pad_;
  const int r = replicas_;
  SBMC_LAYOUT_CUBLAS(cublasGemmEx(handle_, CUBLAS_OP_N, CUBLAS_OP_N, r, n, n, &alpha, s_, CUDA_R_8I,
                                  r, j_, CUDA_R_8I, n, &beta, f_, CUDA_R_32I, r, CUBLAS_COMPUTE_32I,
                                  CUBLAS_GEMM_DEFAULT));
  return std::nullopt;
}

// --- cuSPARSE SpMM -----------------------------------------------------------------------------

SpmmProduct::SpmmProduct(cusparseHandle_t handle, Layout layout, SpmmValue value,
                         cusparseSpMMAlg_t alg, const DeviceCsr& csr, std::int64_t n_pad,
                         int replicas, const void* s, void* f)
    : handle_(handle), value_(value), alg_(alg) {
  algorithm_ = algorithm_name(alg);
  rejection_ = setup(layout, csr, n_pad, replicas, s, f);
}

const char* SpmmProduct::algorithm_name(cusparseSpMMAlg_t alg) noexcept {
  switch (alg) {
    case CUSPARSE_SPMM_CSR_ALG1:
      return "ALG1";
    case CUSPARSE_SPMM_CSR_ALG2:
      return "ALG2";
    case CUSPARSE_SPMM_CSR_ALG3:
      return "ALG3";
    default:
      return "ALG?";
  }
}

std::optional<Rejection> SpmmProduct::setup(Layout layout, const DeviceCsr& csr, std::int64_t n_pad,
                                            int replicas, const void* s, void* f) {
  const bool f32 = value_ == SpmmValue::f32;
  const cudaDataType ab = f32 ? CUDA_R_32F : CUDA_R_8I;
  const cudaDataType c = f32 ? CUDA_R_32F : CUDA_R_32I;
  const cusparseOrder_t order = layout == Layout::col ? CUSPARSE_ORDER_COL : CUSPARSE_ORDER_ROW;
  const std::int64_t ld = layout == Layout::col ? n_pad : replicas;
  SBMC_LAYOUT_CUSPARSE(cusparseCreateConstCsr(a_.out(), csr.n, csr.n, csr.nnz, csr.offsets,
                                              csr.columns, csr.values, CUSPARSE_INDEX_32I,
                                              CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, ab));
  SBMC_LAYOUT_CUSPARSE(cusparseCreateConstDnMat(b_.out(), csr.n, replicas, ld, s, ab, order));
  SBMC_LAYOUT_CUSPARSE(cusparseCreateDnMat(c_.out(), csr.n, replicas, ld, f, c, order));
  const float alpha_f = 1.0f;
  const float beta_f = 0.0f;
  const std::int32_t alpha_i = 1;
  const std::int32_t beta_i = 0;
  const void* const alpha = f32 ? static_cast<const void*>(&alpha_f) : &alpha_i;
  const void* const beta = f32 ? static_cast<const void*>(&beta_f) : &beta_i;
  const cudaDataType compute = f32 ? CUDA_R_32F : CUDA_R_32I;
  std::size_t bytes = 0;
  SBMC_LAYOUT_CUSPARSE(cusparseSpMM_bufferSize(handle_, CUSPARSE_OPERATION_NON_TRANSPOSE,
                                               CUSPARSE_OPERATION_NON_TRANSPOSE, alpha, a_.get(),
                                               b_.get(), beta, c_.get(), compute, alg_, &bytes));
  buffer_ = DeviceBuffer<std::byte>(bytes);
  SBMC_LAYOUT_CUSPARSE(cusparseSpMM_preprocess(
      handle_, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE, alpha, a_.get(),
      b_.get(), beta, c_.get(), compute, alg_, buffer_.data()));
  // The preprocess runs on the stream of the handle at this point, not necessarily the one of the
  // later runs: wait for it here, outside the measurement.
  SBMC_CUDA_CHECK(cudaDeviceSynchronize());
  return std::nullopt;
}

std::optional<Rejection> SpmmProduct::execute(cudaStream_t stream) {
  SBMC_CUSPARSE_CHECK(cusparseSetStream(handle_, stream));
  const float alpha_f = 1.0f;
  const float beta_f = 0.0f;
  const std::int32_t alpha_i = 1;
  const std::int32_t beta_i = 0;
  const bool f32 = value_ == SpmmValue::f32;
  const void* const alpha = f32 ? static_cast<const void*>(&alpha_f) : &alpha_i;
  const void* const beta = f32 ? static_cast<const void*>(&beta_f) : &beta_i;
  SBMC_LAYOUT_CUSPARSE(cusparseSpMM(
      handle_, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE, alpha, a_.get(),
      b_.get(), beta, c_.get(), f32 ? CUDA_R_32F : CUDA_R_32I, alg_, buffer_.data()));
  return std::nullopt;
}

}  // namespace sbmc::gpu::bench
