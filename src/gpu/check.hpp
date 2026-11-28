// Error checks of the GPU code (phase 08): every call of the CUDA runtime, cuBLAS (and cuBLASLt)
// and cuSPARSE goes through one of these macros, which throw sbmc::GpuError (sbmc/error.hpp) on a
// failure. They are active in every build (no assert, no NDEBUG).
//
//   SBMC_CUDA_CHECK(expr)      expr is a cudaError_t; library "CUDA", name and message from
//                              cudaGetErrorName and cudaGetErrorString;
//   SBMC_CUBLAS_CHECK(expr)    expr is a cublasStatus_t (also the cuBLASLt calls); library
//                              "cuBLAS", cublasGetStatusName and cublasGetStatusString;
//   SBMC_CUSPARSE_CHECK(expr)  expr is a cusparseStatus_t; library "cuSPARSE",
//                              cusparseGetErrorName and cusparseGetErrorString;
//   SBMC_CUDA_CHECK_LAUNCH()   right after a kernel launch: cudaGetLastError(), whose expression
//                              is recorded as "cudaGetLastError()".
//
// Internal header of sbmc_gpu: it includes the CUDA headers, so it never enters include/sbmc/.
#pragma once

#include <cublas_v2.h>
#include <cuda_runtime_api.h>
#include <cusparse.h>

#include <sbmc/error.hpp>

namespace sbmc::gpu::detail {

[[noreturn]] void throw_cuda_error(cudaError_t status, const char* expression, const char* file,
                                   int line);
[[noreturn]] void throw_cublas_error(cublasStatus_t status, const char* expression,
                                     const char* file, int line);
[[noreturn]] void throw_cusparse_error(cusparseStatus_t status, const char* expression,
                                       const char* file, int line);

}  // namespace sbmc::gpu::detail

#define SBMC_CUDA_CHECK(expr)                                                               \
  do {                                                                                      \
    const cudaError_t sbmc_check_status_ = (expr);                                          \
    if (sbmc_check_status_ != cudaSuccess) {                                                \
      ::sbmc::gpu::detail::throw_cuda_error(sbmc_check_status_, #expr, __FILE__, __LINE__); \
    }                                                                                       \
  } while (false)

#define SBMC_CUBLAS_CHECK(expr)                                                               \
  do {                                                                                        \
    const cublasStatus_t sbmc_check_status_ = (expr);                                         \
    if (sbmc_check_status_ != CUBLAS_STATUS_SUCCESS) {                                        \
      ::sbmc::gpu::detail::throw_cublas_error(sbmc_check_status_, #expr, __FILE__, __LINE__); \
    }                                                                                         \
  } while (false)

#define SBMC_CUSPARSE_CHECK(expr)                                                               \
  do {                                                                                          \
    const cusparseStatus_t sbmc_check_status_ = (expr);                                         \
    if (sbmc_check_status_ != CUSPARSE_STATUS_SUCCESS) {                                        \
      ::sbmc::gpu::detail::throw_cusparse_error(sbmc_check_status_, #expr, __FILE__, __LINE__); \
    }                                                                                           \
  } while (false)

#define SBMC_CUDA_CHECK_LAUNCH() SBMC_CUDA_CHECK(cudaGetLastError())
