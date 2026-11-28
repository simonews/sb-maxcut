// The throwing part of the error checks of src/gpu/check.hpp.
#include "gpu/check.hpp"

#include <string>

namespace sbmc::gpu::detail {
namespace {

std::string or_unknown(const char* text) {
  return text != nullptr ? std::string(text) : std::string("unknown");
}

}  // namespace

void throw_cuda_error(cudaError_t status, const char* expression, const char* file, int line) {
  throw GpuError("CUDA", static_cast<int>(status), or_unknown(cudaGetErrorName(status)),
                 or_unknown(cudaGetErrorString(status)), expression, file, line);
}

void throw_cublas_error(cublasStatus_t status, const char* expression, const char* file, int line) {
  throw GpuError("cuBLAS", static_cast<int>(status), or_unknown(cublasGetStatusName(status)),
                 or_unknown(cublasGetStatusString(status)), expression, file, line);
}

void throw_cusparse_error(cusparseStatus_t status, const char* expression, const char* file,
                          int line) {
  throw GpuError("cuSPARSE", static_cast<int>(status), or_unknown(cusparseGetErrorName(status)),
                 or_unknown(cusparseGetErrorString(status)), expression, file, line);
}

}  // namespace sbmc::gpu::detail
