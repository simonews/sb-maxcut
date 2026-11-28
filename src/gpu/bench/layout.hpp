// The N x R layout microbenchmark of sbmc_bench layout (phase 08, E4, first part; reference
// document, sections 10.3 and 14.1): the products F = J S of the library variants, one dSB update
// step with the reduction per replica, the transposes of the row path and the packing of the signs,
// in column-major and row-major order, with their host references. Internal header of
// sbmc_gpu_bench (CUDA types), used by apps/sbmc_bench.cpp and tests/gpu/test_gpu_layout.cu.
//
// Layouts of an N_pad x R matrix (N_pad = N rounded up to a multiple of 32, kPadMultiple):
//   col: element (i, r) at i + r * N_pad (every replica contiguous);
//   row: element (i, r) at i * R + r (the R replicas of a spin contiguous).
// Padding rows (i >= N) of S, x, y and of the fields are zero, and so are the padding rows and
// columns of a dense J; a sparse J has N rows and N columns (no padding).
//
// Data, the same on the host and on the device (layout_word): word = philox4x32_10({i, 0, r,
// stream}, kLayoutSeed).x, one Philox block per element, with the streams of DataStream (values
// 0x5b01.., disjoint from the domains of sbmc/philox.hpp, which are never used here):
//   S(i, r)  = coupling_from_word(word(sign))        +1 or -1;
//   x(i, r)  = position_from_word(word(position))    in [-0.1, 0.1);
//   y(i, r)  = position_from_word(word(momentum));
//   F0(i, r) = (word(field) mod (2k + 1)) - k        the input field of the update and of
//                                                    transpose_i32, k = field_bound(n);
// and the elements checked by sbmc_bench (sample_element). The update uses p = 0.5, dt = 1.25,
// a0 = 1 and c0 = 0.5 / sqrt(N) (update_params).
//
// Products (one object per kernel, layout and algorithm; setup outside the measurement):
//   SgemmProduct      cuBLAS FP32, CUBLAS_DEFAULT_MATH (no TF32). col: F = J S, m N_pad, n R,
//                     k N_pad; row: F^T = S^T J (J symmetric), column-major m R, n N_pad, k N_pad.
//                     Algorithm "NN".
//   LtInt8Product     cuBLASLt INT8 -> INT32, CUBLAS_COMPUTE_32I, the first algorithm of the
//                     heuristic, workspace kLtWorkspaceBytes. col: "TN", A = J (transposed,
//                     symmetric), B = S, D = F, all column-major. row: B = S and D = F in
//                     CUBLASLT_ORDER_ROW (ld R), J with CUBLAS_OP_T if the library accepts it
//                     ("ROW_T"), otherwise CUBLAS_OP_N ("ROW_N").
//   GemmExInt8Product cublasGemmEx, CUDA_R_8I x CUDA_R_8I -> CUDA_R_32I, CUBLAS_COMPUTE_32I, row
//                     only: F^T = S^T J, NN, m R, n N_pad, k N_pad. Algorithm "NN".
//   SpmmProduct       cuSPARSE SpMM, CSR (int32 offsets and columns) x dense: FP32 (values, S, F
//                     and computation CUDA_R_32F) or INT8 (values and S CUDA_R_8I, F and
//                     computation CUDA_R_32I), CUSPARSE_SPMM_CSR_ALG1, ALG2 or ALG3, S and F in
//                     CUSPARSE_ORDER_COL (ld N_pad) or CUSPARSE_ORDER_ROW (ld R), N x R.
//                     bufferSize and preprocess in the setup.
// A combination that the library rejects is not an error: the object keeps the rejection (the call
// and its status) and supported() is false. A rejection is one of the statuses NOT_SUPPORTED,
// INVALID_VALUE and ARCH_MISMATCH (cuSPARSE also MATRIX_TYPE_NOT_SUPPORTED), returned by the
// setup, by the heuristic (or an empty heuristic), or by the first run; any other failure throws
// sbmc::GpuError.
//
// Kernels (grid-stride loops; launch errors checked):
//   update_f32 / update_i32: one dSB step on all N_pad x R elements with sb_update (sbmc/sb.hpp),
//     field FP32 (update_f32, signs FP32) or INT32 (update_i32, signs INT8), new signs into s_out
//     (sb_sign(x) for i < N, 0 in the padding rows), and in the same kernel
//     e_r = sum_i s_i F_i in int64 with the input signs (the tracking of C0), added to
//     e_accumulate[r] with 64-bit atomics; e_clear[r] (the other slot of a double buffer, may be
//     null) is set to 0. col: one block per (chunk of kUpdateChunk rows, replica), a block
//     reduction and one atomic per block. row: a flat grid whose stride is a multiple of R, so
//     that every thread keeps one replica, a reduction among the lanes of a warp with the same
//     replica (__match_any_sync and shuffles) and one atomic per replica and warp.
//   transpose_s8 (signs, row -> col) and transpose_i32 (fields, col -> row): 32 x 32 tiles in
//     shared memory (32 x 33, no bank conflicts for 32-bit words), blocks of 32 x 8 threads.
//   pack: the INT8 signs into R x N_pad/32 words of 32 bits, one replica after the other (section
//     10.3): word w of replica r at r * (N_pad / 32) + w, bit k = [s(32 w + k, r) == -1] (the
//     sign bit of section 9.4; padding spins give 0). col: one warp per word with __ballot_sync;
//     row: one thread per word with 32 reads (threads of consecutive replicas read consecutive
//     bytes).
#pragma once

#include <cublasLt.h>
#include <cublas_v2.h>
#include <cuda_runtime_api.h>
#include <cusparse.h>

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include <sbmc/instance.hpp>
#include <sbmc/philox.hpp>

#include "gpu/bench/bench_kernels.hpp"
#include "gpu/resources.hpp"

namespace sbmc::gpu::bench {

inline constexpr std::int64_t kPadMultiple = 32;
inline constexpr std::size_t kLtWorkspaceBytes = std::size_t{32} << 20;  // 32 MiB
inline constexpr std::uint64_t kLayoutSeed = 0x5b4d0f0800030001ULL;      // phase 08, part 3
inline constexpr int kUpdateChunk = 1024;  // rows per block of the col update (256 x 4)

enum class Layout : int { col = 0, row = 1 };

constexpr const char* layout_name(Layout layout) noexcept {
  return layout == Layout::col ? "col" : "row";
}

constexpr std::int64_t padded(std::int64_t n) noexcept {
  return (n + kPadMultiple - 1) / kPadMultiple * kPadMultiple;
}

// Position of element (i, r) of an n_pad x replicas matrix.
SBMC_BENCH_HD constexpr std::int64_t layout_index(Layout layout, std::int64_t i, std::int64_t r,
                                                  std::int64_t n_pad,
                                                  std::int64_t replicas) noexcept {
  return layout == Layout::col ? i + r * n_pad : i * replicas + r;
}

enum class DataStream : std::uint32_t {
  sign = 0x5b01,
  position = 0x5b02,
  momentum = 0x5b03,
  field = 0x5b04,
  sample = 0x5b05,
};

SBMC_BENCH_HD constexpr std::uint32_t layout_word(DataStream stream, std::uint32_t r,
                                                  std::uint32_t i) noexcept {
  return philox4x32_10(U32x4{i, 0u, r, static_cast<std::uint32_t>(stream)},
                       U32x2{static_cast<std::uint32_t>(kLayoutSeed),
                             static_cast<std::uint32_t>(kLayoutSeed >> 32)})
      .x;
}

SBMC_BENCH_HD constexpr std::int8_t sign_value(std::int64_t r, std::int64_t i) noexcept {
  return coupling_from_word(
      layout_word(DataStream::sign, static_cast<std::uint32_t>(r), static_cast<std::uint32_t>(i)));
}

SBMC_BENCH_HD constexpr float position_value(std::int64_t r, std::int64_t i) noexcept {
  return position_from_word(layout_word(DataStream::position, static_cast<std::uint32_t>(r),
                                        static_cast<std::uint32_t>(i)));
}

SBMC_BENCH_HD constexpr float momentum_value(std::int64_t r, std::int64_t i) noexcept {
  return position_from_word(layout_word(DataStream::momentum, static_cast<std::uint32_t>(r),
                                        static_cast<std::uint32_t>(i)));
}

SBMC_BENCH_HD constexpr std::int32_t field_value(std::int64_t r, std::int64_t i,
                                                 std::int32_t bound) noexcept {
  const std::uint32_t word =
      layout_word(DataStream::field, static_cast<std::uint32_t>(r), static_cast<std::uint32_t>(i));
  return static_cast<std::int32_t>(word % (2u * static_cast<std::uint32_t>(bound) + 1u)) - bound;
}

// k of the input fields: about twice the standard deviation of a dense +-1 field, 2 ceil(sqrt(n)).
std::int32_t field_bound(std::int64_t n);

// Element k (0, 1, ...) checked by sbmc_bench: row in [0, n_pad), replica in [0, replicas).
std::pair<std::int64_t, std::int64_t> sample_element(int k, std::int64_t n_pad, int replicas);

struct UpdateParams {
  float p = 0.5f;
  float dt = 1.25f;
  float c0 = 0.0f;
  float dt_a0 = 1.25f;  // dt * a0, a0 = 1
};

// p = 0.5, dt = 1.25, a0 = 1, dt_a0 = dt * a0, c0 = (float)(0.5 / sqrt(n)).
UpdateParams update_params(std::int64_t n);

// --- Kernels (layout_kernels.cu) ----------------------------------------------------------------

// S in the layout, either output may be null; padding rows 0.
void launch_fill_signs(Layout layout, std::int64_t n, std::int64_t n_pad, int replicas,
                       std::int8_t* s_i8, float* s_f32, int sm_count, cudaStream_t stream);
// x and y in the layout; padding rows 0.
void launch_fill_state(Layout layout, std::int64_t n, std::int64_t n_pad, int replicas, float* x,
                       float* y, int sm_count, cudaStream_t stream);
// F0 in the layout with bound k, either output may be null; padding rows 0.
void launch_fill_field(Layout layout, std::int64_t n, std::int64_t n_pad, int replicas,
                       std::int32_t bound, std::int32_t* f_i32, float* f_f32, int sm_count,
                       cudaStream_t stream);
// out[j] = (float)in[j], j < count.
void launch_int8_to_float(const std::int8_t* in, float* out, std::size_t count, int sm_count,
                          cudaStream_t stream);

void launch_update_f32(Layout layout, std::int64_t n, std::int64_t n_pad, int replicas,
                       const UpdateParams& params, float* x, float* y, const float* field,
                       const float* s, float* s_out, long long* e_accumulate, long long* e_clear,
                       int sm_count, cudaStream_t stream);
void launch_update_i32(Layout layout, std::int64_t n, std::int64_t n_pad, int replicas,
                       const UpdateParams& params, float* x, float* y, const std::int32_t* field,
                       const std::int8_t* s, std::int8_t* s_out, long long* e_accumulate,
                       long long* e_clear, int sm_count, cudaStream_t stream);

// in: rows x cols row-major; out: cols x rows row-major. transpose_s8: rows N_pad, cols R (signs
// row -> col); transpose_i32: rows R, cols N_pad (fields col -> row).
void launch_transpose_s8(const std::int8_t* in, std::int8_t* out, std::int64_t rows,
                         std::int64_t cols, cudaStream_t stream);
void launch_transpose_i32(const std::int32_t* in, std::int32_t* out, std::int64_t rows,
                          std::int64_t cols, cudaStream_t stream);

// Signs in the layout -> replicas x (n_pad / 32) words.
void launch_pack(Layout layout, const std::int8_t* s, std::uint32_t* words, std::int64_t n_pad,
                 int replicas, int sm_count, cudaStream_t stream);

// --- Library products (layout_products.cpp)
// -------------------------------------------------------

// Why the library rejected a combination: the call and the name of its status.
struct Rejection {
  std::string call;
  std::string status;
};

namespace detail {

// Owner of a library descriptor released by Destroy.
template <class Handle, auto Destroy>
class Descriptor {
 public:
  Descriptor() noexcept = default;
  ~Descriptor() { reset(); }
  Descriptor(const Descriptor&) = delete;
  Descriptor& operator=(const Descriptor&) = delete;
  Descriptor(Descriptor&& other) noexcept : handle_(std::exchange(other.handle_, Handle{})) {}
  Descriptor& operator=(Descriptor&& other) noexcept {
    if (this != &other) {
      reset();
      handle_ = std::exchange(other.handle_, Handle{});
    }
    return *this;
  }
  void reset() noexcept {
    if (handle_ != Handle{}) {
      (void)Destroy(handle_);
    }
    handle_ = Handle{};
  }
  Handle get() const noexcept { return handle_; }
  Handle* out() noexcept {
    reset();
    return &handle_;
  }

 private:
  Handle handle_{};
};

using LtMatmulDesc = Descriptor<cublasLtMatmulDesc_t, cublasLtMatmulDescDestroy>;
using LtLayout = Descriptor<cublasLtMatrixLayout_t, cublasLtMatrixLayoutDestroy>;
using LtPreference = Descriptor<cublasLtMatmulPreference_t, cublasLtMatmulPreferenceDestroy>;
using SpMat = Descriptor<cusparseConstSpMatDescr_t, cusparseDestroySpMat>;
using ConstDnMat = Descriptor<cusparseConstDnMatDescr_t, cusparseDestroyDnMat>;
using DnMat = Descriptor<cusparseDnMatDescr_t, cusparseDestroyDnMat>;

}  // namespace detail

// Common part of the products: algorithm name, rejection, run().
class LayoutProduct {
 public:
  virtual ~LayoutProduct() = default;
  LayoutProduct(const LayoutProduct&) = delete;
  LayoutProduct& operator=(const LayoutProduct&) = delete;

  bool supported() const noexcept { return !rejection_; }
  const std::optional<Rejection>& rejection() const noexcept { return rejection_; }
  const std::string& algorithm() const noexcept { return algorithm_; }

  // One product on `stream`. Returns false, keeping the rejection, when the library rejects the
  // call; throws sbmc::GpuError for any other failure. Must not be called when !supported().
  bool run(cudaStream_t stream);

 protected:
  LayoutProduct() = default;
  // The library call; returns its rejection, or nothing on success (throws otherwise).
  virtual std::optional<Rejection> execute(cudaStream_t stream) = 0;

  std::string algorithm_;
  std::optional<Rejection> rejection_;
};

class SgemmProduct final : public LayoutProduct {
 public:
  SgemmProduct(cublasHandle_t handle, Layout layout, std::int64_t n_pad, int replicas,
               const float* j, const float* s, float* f);

 private:
  std::optional<Rejection> execute(cudaStream_t stream) override;

  cublasHandle_t handle_;
  Layout layout_;
  int n_pad_;
  int replicas_;
  const float* j_;
  const float* s_;
  float* f_;
};

class LtInt8Product final : public LayoutProduct {
 public:
  LtInt8Product(cublasLtHandle_t handle, Layout layout, std::int64_t n_pad, int replicas,
                const std::int8_t* j, const std::int8_t* s, std::int32_t* f, void* workspace,
                std::size_t workspace_bytes);

 private:
  std::optional<Rejection> setup(cublasOperation_t op_j);
  std::optional<Rejection> execute(cudaStream_t stream) override;

  cublasLtHandle_t handle_;
  Layout layout_;
  std::int64_t n_pad_;
  int replicas_;
  const std::int8_t* j_;
  const std::int8_t* s_;
  std::int32_t* f_;
  void* workspace_;
  std::size_t workspace_bytes_;
  detail::LtMatmulDesc desc_;
  detail::LtLayout a_;
  detail::LtLayout b_;
  detail::LtLayout c_;
  cublasLtMatmulHeuristicResult_t heuristic_{};
};

class GemmExInt8Product final : public LayoutProduct {
 public:
  // Row layout only.
  GemmExInt8Product(cublasHandle_t handle, std::int64_t n_pad, int replicas, const std::int8_t* j,
                    const std::int8_t* s, std::int32_t* f);

 private:
  std::optional<Rejection> execute(cudaStream_t stream) override;

  cublasHandle_t handle_;
  int n_pad_;
  int replicas_;
  const std::int8_t* j_;
  const std::int8_t* s_;
  std::int32_t* f_;
};

enum class SpmmValue { f32, i8 };

// CSR of a sparse J on the device: n + 1 offsets, nnz columns, nnz values (float or int8).
struct DeviceCsr {
  std::int64_t n = 0;
  std::int64_t nnz = 0;
  const std::int32_t* offsets = nullptr;
  const std::int32_t* columns = nullptr;
  const void* values = nullptr;
};

class SpmmProduct final : public LayoutProduct {
 public:
  // s and f: N x R in the layout (ld N_pad or R), FP32 or INT8 / INT32 after `value`.
  SpmmProduct(cusparseHandle_t handle, Layout layout, SpmmValue value, cusparseSpMMAlg_t alg,
              const DeviceCsr& csr, std::int64_t n_pad, int replicas, const void* s, void* f);

  static const char* algorithm_name(cusparseSpMMAlg_t alg) noexcept;

 private:
  std::optional<Rejection> setup(Layout layout, const DeviceCsr& csr, std::int64_t n_pad,
                                 int replicas, const void* s, void* f);
  std::optional<Rejection> execute(cudaStream_t stream) override;

  cusparseHandle_t handle_;
  SpmmValue value_;
  cusparseSpMMAlg_t alg_;
  detail::SpMat a_;
  detail::ConstDnMat b_;
  detail::DnMat c_;
  DeviceBuffer<std::byte> buffer_;
};

// --- Host references (layout_host.cpp)
// ------------------------------------------------------------

// CSR of J = -w of a canonical graph (both directions of every edge, columns increasing in every
// row): n + 1 offsets, nnz = 2 M columns and values.
struct HostCsr {
  std::int64_t n = 0;
  std::vector<std::int32_t> offsets;
  std::vector<std::int32_t> columns;
  std::vector<std::int32_t> values;
};
HostCsr csr_of(const Graph& g);

// Column r of S (n_pad elements, padding 0), from the generator.
std::vector<std::int8_t> sign_column(std::int64_t n, std::int64_t n_pad, std::int64_t r);

// F_i = sum_j J_ij s_j in int64 for every i < n_pad (0 for i >= n): dense J as rows of length
// n_pad (dense_rows_int8 with ld = n_pad), or a CSR.
std::vector<std::int64_t> dense_times(std::span<const std::int8_t> j_rows, std::int64_t n_pad,
                                      std::span<const std::int8_t> s);
std::vector<std::int64_t> sparse_times(const HostCsr& csr, std::int64_t n_pad,
                                       std::span<const std::int8_t> s);
// F_i for one row i.
std::int64_t dense_row_times(std::span<const std::int8_t> j_rows, std::int64_t n_pad,
                             std::int64_t i, std::span<const std::int8_t> s);
std::int64_t sparse_row_times(const HostCsr& csr, std::int64_t i, std::span<const std::int8_t> s);

// True when (x, y), the device result of one step from (x0, y0) with `field`, agrees with sb_update
// on the host within `tolerance` (|a - b| <= tolerance * max(1, |b|) for x and for y). When the
// position before the walls is within `tolerance` of +-1, both outcomes of the walls are accepted
// (x = +-1 and y = 0, or the position and momentum before the walls): FMA contraction, allowed in
// the production builds on both sides, may move it across the wall by a rounding.
bool update_agrees(float x0, float y0, float field, const UpdateParams& params, float x, float y,
                   double tolerance);

// Bits of the pack of the signs of a matrix in the layout (copied to the host).
std::vector<std::uint32_t> pack_reference(Layout layout, std::span<const std::int8_t> s,
                                          std::int64_t n_pad, int replicas);

}  // namespace sbmc::gpu::bench
