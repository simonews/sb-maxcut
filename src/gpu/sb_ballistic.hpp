// G6. Internal CUDA header, usable by both the C++ engine and nvcc.
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <memory>
#include <type_traits>

#include <sbmc/sb_gpu.hpp>

#include "gpu/sb_fp32.hpp"
#include "gpu/sb_int8.hpp"

namespace sbmc::gpu {

// Saturated at INT64_MAX. Require element width 2 or 4 and positive dimensions.
std::int64_t sb_ballistic_device_bytes(int element_bytes, std::int64_t n_pad, int r, int m);

// TN, column-major. J is symmetric. The caller owns the handle, buffers and 32 MiB workspace.
// Valid precision, positive dimensions and 1..8 candidates. GpuError on cuBLASLt failure.
class LtRealField {
 public:
  LtRealField(cublasLtHandle_t handle, SbPrecision precision, std::int64_t n_pad, int replicas,
              int max_candidates);
  ~LtRealField();
  int candidates() const;
  const std::string& description(int k) const;
  void run(int k, const void* j, const void* s, float* f, void* workspace,
           cudaStream_t stream) const;

 private:
  template <SbPrecision>
  friend class BallisticProduct;
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

template <SbPrecision P>
class BallisticProduct {
 public:
  using S = std::conditional_t<P == SbPrecision::fp16, __half,
                               std::conditional_t<P == SbPrecision::bf16, __nv_bfloat16, float>>;
  using F = float;
  static constexpr const char* kRun = "run_sb_gpu_ballistic";
  static constexpr bool kBallistic = true;
  struct Plan {};
  static void check_options(const SbGpuOptions&, const SbParams&);
  static Plan check_instance(const Instance&, const SbGpuOptions&);
  static void check_device(int device);
  static std::int64_t device_bytes(const Plan&, std::int64_t n, int r, int m) {
    return sb_ballistic_device_bytes(sizeof(S), n, r, m);
  }

  BallisticProduct(const Instance&, const Plan&, std::int64_t, int, const SbGpuOptions&,
                   std::span<const std::int8_t>, cudaStream_t);
  void prepare(const S* op, float* f);
  void run(const S* op, float* f) const;
  SbGpuReport report() const;

 private:
  DeviceBuffer<S> j_;
  CublasLtHandle handle_;
  LtRealField field_;
  DeviceBuffer<unsigned char> workspace_{kSbInt8WorkspaceBytes};
  cudaStream_t stream_;
  int device_, replicas_, requested_;
  int chosen_ = 0;
  double tuning_ms_ = 0;
};

namespace detail {

template <class S>
SBMC_HD inline S bsb_encode(float value) {
  if constexpr (std::is_same_v<S, __half>) {
    return __float2half_rn(value);
  } else if constexpr (std::is_same_v<S, __nv_bfloat16>) {
    return __float2bfloat16_rn(value);
  } else {
    return value;
  }
}

template <class S>
SBMC_HD inline float bsb_decode(S value) {
  if constexpr (std::is_same_v<S, __half>) {
    return __half2float(value);
  } else if constexpr (std::is_same_v<S, __nv_bfloat16>) {
    return __bfloat162float(value);
  } else {
    return value;
  }
}

// Matrix offsets include the column stride. For float, s[0] aliases x.
template <class S>
SBMC_HD inline void bsb_init_element(const SbDevice<S, float>& d, std::int64_t e,
                                     std::uint64_t seed, std::int64_t first) {
  const auto r = e / d.n_pad;
  const auto i = e - r * d.n_pad;
  const float x = i < d.n ? initial_position(seed, static_cast<std::uint32_t>(first + r),
                                             static_cast<std::uint32_t>(i))
                          : 0.0f;
  d.x[e] = x;
  d.y[e] = 0.0f;
  if constexpr (!std::is_same_v<S, float>) {
    d.s[0][e] = bsb_encode<S>(x);
  }
  d.s[1][e] = bsb_encode<S>(0.0f);
  d.best[e] = 0;
}

// Only real rows after initialization. The signs remain live through balance and immediate copy.
template <class S>
SBMC_HD inline void bsb_sign_element(const SbDevice<S, float>& d, std::int64_t e) {
  d.s[1][e] = bsb_encode<S>(sb_sign(d.x[e]));
}

template <class S>
SBMC_HD inline long long bsb_energy_element(const SbDevice<S, float>& d, std::int64_t e) {
  return static_cast<long long>(bsb_decode(d.s[1][e])) * static_cast<long long>(d.f[e]);
}

template <class S>
SBMC_HD inline void bsb_copy_element(const SbDevice<S, float>& d, std::int64_t e, std::int64_t r) {
  if (d.flag[r]) {
    d.best[e] = static_cast<std::int8_t>(bsb_decode(d.s[1][e]));
  }
}

template <class S>
SBMC_HD inline void bsb_step_element(const SbDevice<S, float>& d, std::int64_t e, int m, float dt,
                                     float c0, float dt_a0) {
  sb_update(d.x[e], d.y[e], d.f[e], d.p[m], dt, c0, dt_a0);
  if constexpr (!std::is_same_v<S, float>) {
    d.s[0][e] = bsb_encode<S>(d.x[e]);
  }
}

template <class S>
SBMC_HD inline void bsb_load_element(const SbDevice<S, float>& d, std::int64_t e) {
  d.s[1][e] = bsb_encode<S>(d.best[e]);
}

template <class S>
struct BallisticLaunch {
  using State = SbDevice<S, float>;
  static void init(State, std::uint64_t, std::int64_t, int, cudaStream_t);
  static void signs(State, cudaStream_t);
  static void energy(State, cudaStream_t);
  static void balance(State, int, bool, cudaStream_t);
  static void copy_best(State, cudaStream_t);
  static void step(State, int, float, float, float, cudaStream_t);
  static void check_load(State, cudaStream_t);
};

}  // namespace detail
}  // namespace sbmc::gpu
