#include "gpu/sb_sparse.hpp"

#include <algorithm>
#include <chrono>
#include <limits>

#include <sbmc/error.hpp>
#include <sbmc/sparse.hpp>

#include "gpu/sb_fp32.hpp"

namespace sbmc::gpu {
namespace {
constexpr auto op = CUSPARSE_OPERATION_NON_TRANSPOSE;
constexpr cusparseSpMMAlg_t algorithms[] = {CUSPARSE_SPMM_CSR_ALG1, CUSPARSE_SPMM_CSR_ALG2,
                                            CUSPARSE_SPMM_CSR_ALG3};
constexpr std::int32_t one = 1, zero = 0;

bool rejected(cusparseStatus_t status) {
  return status == CUSPARSE_STATUS_NOT_SUPPORTED || status == CUSPARSE_STATUS_ARCH_MISMATCH ||
         status == CUSPARSE_STATUS_INVALID_VALUE ||
         status == CUSPARSE_STATUS_MATRIX_TYPE_NOT_SUPPORTED;
}

[[noreturn]] void invalid(const std::string& reason) {
  throw InvalidArgument(std::string(SparseProduct::kRun) + ": " + reason);
}
}  // namespace

std::int64_t sb_sparse_device_bytes(std::int64_t n, std::int64_t nnz, int r, int m) {
  if (n < 1 || nnz < 0 || r < 1 || m < 1) {
    throw InvalidArgument("sb_sparse_device_bytes: invalid n_pad, nnz, replicas or steps");
  }
  std::int64_t total = (96LL << 20) + 4 + 29LL * r + 4LL * m;
  for (auto [count, size] :
       {std::pair<std::int64_t, std::int64_t>{n, 4}, {nnz, 5}, {n, 15LL * r}}) {
    if (count > (std::numeric_limits<std::int64_t>::max() - total) / size) {
      return std::numeric_limits<std::int64_t>::max();
    }
    total += count * size;
  }
  return total;
}

void SparseProduct::check_options(const SbGpuOptions& o, const SbParams&) {
  if (o.spmm_alg < -1 || o.spmm_alg > 2) {
    invalid("spmm_alg = " + std::to_string(o.spmm_alg) + " is outside [-1, 2]");
  }
}

SparseProduct::Plan SparseProduct::check_instance(const Instance& inst, const SbGpuOptions&) {
  const auto* g = std::get_if<Graph>(&inst);
  if (!g) {
    invalid("a DenseSpinGlass is implicit and dense: G5 needs an explicit Graph (use G2)");
  }
  for (std::size_t k = 0; k < g->edges.size(); ++k) {
    auto e = g->edges[k];
    if (e.w < -127 || e.w > 127) {
      invalid("edge " + std::to_string(k) + " (u = " + std::to_string(e.u) +
              ", v = " + std::to_string(e.v) + ", w = " + std::to_string(e.w) +
              "): weights must fit in INT8 (|w| <= 127)");
    }
  }
  const auto norm = coupling_row_norm_max(inst);
  if (norm > INT32_MAX) {
    invalid("L = max_i sum_j |J_ij| = " + std::to_string(norm) +
            " exceeds 2^31 - 1: the INT32 product would not be exact");
  }
  const auto nnz = 2 * static_cast<std::int64_t>(g->edges.size());
  if (nnz > INT32_MAX) {
    invalid("nnz = 2 * edges = " + std::to_string(nnz) +
            " exceeds 2^31 - 1: the CSR uses int32 indices");
  }
  return {nnz};
}

SparseProduct::SparseProduct(const Instance& inst, const Plan& plan, std::int64_t n, int r,
                             const SbGpuOptions& options, std::span<const S>, cudaStream_t stream)
    : rows_(n),
      nnz_(plan.nnz),
      replicas_(r),
      forced_(options.spmm_alg),
      stream_(stream),
      offsets_(n + 1),
      columns_(std::max<std::int64_t>(1, plan.nnz)),
      values_(std::max<std::int64_t>(1, plan.nnz)) {
  auto csr = csr_int8(std::get<Graph>(inst), n);
  const auto upload = [&](const auto& dest, const auto& src) {
    if (!src.empty()) {
      SBMC_CUDA_CHECK(cudaMemcpyAsync(dest.data(), src.data(), src.size() * sizeof(src[0]),
                                      cudaMemcpyHostToDevice, stream_));
    }
  };
  upload(offsets_, csr.offsets);
  upload(columns_, csr.columns);
  upload(values_, csr.values);
  SBMC_CUDA_CHECK(cudaStreamSynchronize(stream_));
  SBMC_CUSPARSE_CHECK(cusparseSetStream(handle_.get(), stream_));
  SBMC_CUSPARSE_CHECK(cusparseSetPointerMode(handle_.get(), CUSPARSE_POINTER_MODE_HOST));
}

cusparseStatus_t SparseProduct::setup(int k) {
  // Start with no active buffer. In particular, ALG2 preprocessing may be a no-op.
  SBMC_CUSPARSE_CHECK(cusparseCreateConstCsr(
      a_.out(), rows_, rows_, nnz_, offsets_.data(), columns_.data(), values_.data(),
      CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, CUDA_R_8I));
  std::size_t bytes = 0;
  auto status = cusparseSpMM_bufferSize(handle_.get(), op, op, &one, a_.get(), b_.get(), &zero,
                                        c_.get(), CUDA_R_32I, algorithms[k], &bytes);
  if (status != CUSPARSE_STATUS_SUCCESS) {
    return status;
  }
  if (bytes > workspace_.size()) {
    workspace_ = DeviceBuffer<std::byte>(bytes);
  }
  return cusparseSpMM_preprocess(handle_.get(), op, op, &one, a_.get(), b_.get(), &zero, c_.get(),
                                 CUDA_R_32I, algorithms[k], workspace_.data());
}

cusparseStatus_t SparseProduct::multiply(int k) {
  return cusparseSpMM(handle_.get(), op, op, &one, a_.get(), b_.get(), &zero, c_.get(), CUDA_R_32I,
                      algorithms[k], workspace_.data());
}

void SparseProduct::prepare(const S* s, F* f) {
  using Clock = std::chrono::steady_clock;
  const auto start = Clock::now();
  SBMC_CUSPARSE_CHECK(cusparseCreateDnMat(b_.out(), rows_, replicas_, replicas_, const_cast<S*>(s),
                                          CUDA_R_8I, CUSPARSE_ORDER_ROW));
  SBMC_CUSPARSE_CHECK(cusparseCreateDnMat(c_.out(), rows_, replicas_, replicas_, f, CUDA_R_32I,
                                          CUSPARSE_ORDER_ROW));
  if (forced_ >= 0) {
    SBMC_CUSPARSE_CHECK(setup(forced_));
    chosen_ = forced_;
    candidates_ = 1;
  } else {
    double best = std::numeric_limits<double>::infinity();
    EventTimer timer;
    auto last = CUSPARSE_STATUS_NOT_SUPPORTED;
    for (int k = 0; k < 3; ++k) {
      auto status = setup(k);
      if (status == CUSPARSE_STATUS_SUCCESS) {
        status = multiply(k);
      }
      double cost = std::numeric_limits<double>::infinity();
      for (int rep = 0; status == CUSPARSE_STATUS_SUCCESS && rep < 3; ++rep) {
        timer.start(stream_);
        status = multiply(k);
        timer.stop(stream_);
        cost = std::min(cost, timer.elapsed_ms());
      }
      if (rejected(status)) {
        SBMC_CUDA_CHECK(cudaStreamSynchronize(stream_));
        last = status;
        continue;
      }
      SBMC_CUSPARSE_CHECK(status);
      ++candidates_;
      if (cost < best) {
        best = cost;
        chosen_ = k;
      }
    }
    if (chosen_ < 0) {
      SBMC_CUSPARSE_CHECK(last);
    }
    // Rebuild the winner's preprocessing with the reusable workspace.
    SBMC_CUSPARSE_CHECK(setup(chosen_));
  }
  SBMC_CUDA_CHECK(cudaStreamSynchronize(stream_));
  tuning_ms_ = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

void SparseProduct::run(const S* s, F* f) {
  // CUDA 13 SpMM permits the dense operands to change after preprocessing the sparse operand.
  SBMC_CUSPARSE_CHECK(cusparseDnMatSetValues(b_.get(), const_cast<S*>(s)));
  SBMC_CUSPARSE_CHECK(cusparseDnMatSetValues(c_.get(), f));
  SBMC_CUSPARSE_CHECK(multiply(chosen_));
}

SbGpuReport SparseProduct::report() const {
  return {"spmm_int8", "ALG" + std::to_string(chosen_ + 1), candidates_, chosen_, tuning_ms_};
}
}  // namespace sbmc::gpu
