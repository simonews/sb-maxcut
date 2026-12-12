#pragma once

#include <sbmc/sb_gpu.hpp>

#include "gpu/resources.hpp"

namespace sbmc::gpu {

std::int64_t sb_sparse_device_bytes(std::int64_t n_pad, std::int64_t nnz, int replicas, int steps);

class SparseProduct {
 public:
  using S = std::int8_t;
  using F = std::int32_t;
  static constexpr const char* kRun = "run_sb_gpu_sparse";
  static constexpr bool kRowMajor = true;
  struct Plan {
    std::int64_t nnz;
  };
  static void check_options(const SbGpuOptions&, const SbParams&);
  static Plan check_instance(const Instance&, const SbGpuOptions&);
  static std::int64_t device_bytes(const Plan& plan, std::int64_t n, int r, int m) {
    return sb_sparse_device_bytes(n, plan.nnz, r, m);
  }
  SparseProduct(const Instance&, const Plan&, std::int64_t, int, const SbGpuOptions&,
                std::span<const S>, cudaStream_t);
  void prepare(const S* s, F* f);
  void run(const S* s, F* f);
  SbGpuReport report() const;

 private:
  cusparseStatus_t setup(int algorithm);
  cusparseStatus_t multiply(int algorithm);
  const std::int64_t rows_;
  const std::int64_t nnz_;
  const int replicas_;
  const int forced_;
  cudaStream_t stream_;
  DeviceBuffer<int> offsets_, columns_;
  DeviceBuffer<S> values_;
  CusparseHandle handle_;
  using SpMat = Descriptor<cusparseConstSpMatDescr_t, cusparseDestroySpMat>;
  using DnMat = Descriptor<cusparseDnMatDescr_t, cusparseDestroyDnMat>;
  SpMat a_;
  DnMat b_, c_;
  DeviceBuffer<std::byte> workspace_;
  int chosen_ = -1;
  int candidates_ = 0;
  double tuning_ms_ = 0;
};

}  // namespace sbmc::gpu
