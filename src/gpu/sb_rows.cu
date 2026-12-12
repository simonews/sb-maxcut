#include "gpu/check.hpp"
#include "gpu/sb_rows.hpp"

namespace sbmc::gpu::detail {
namespace {
constexpr int threads = 256;
unsigned blocks(std::int64_t stride) {
  return static_cast<unsigned>((stride + threads - 1) / threads);
}
__device__ std::int64_t first_element() {
  return static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
}

__global__ void sb_rows_init_kernel(SbInt8Device d, std::uint64_t seed, std::int64_t first,
                                    std::int64_t stride) {
  const auto t = first_element();
  if (t < stride) {
    for (auto e = t; e < d.n_pad * d.replicas; e += stride) {
      sb_rows_init_element(d, e, seed, first);
    }
    if (t < d.replicas) {
      sb_fp32_init_replica(d, t);
    }
  }
}

enum class Work { update, evaluate, copy, load, check };

template <Work W>
__global__ void sb_rows_kernel(SbInt8Device d, std::int64_t stride, int cur, int m, float dt,
                               float c0, float dt_a0) {
  const auto t = first_element();
  const bool active = t < stride;
  const int r = active ? static_cast<int>(t % d.replicas) : -1;
  long long sum = 0;
  if (active) {
    const float pm = W == Work::update ? d.p[m] : 0.0f;
    for (auto e = t; e < d.n * d.replicas; e += stride) {
      if constexpr (W == Work::load) {
        sb_rows_check_load_element(d, e, cur);
      } else if constexpr (W == Work::copy) {
        sb_rows_copy_element(d, e, r, cur);
      } else if constexpr (W == Work::check) {
        sum += sb_rows_energy(d, e, cur);
      } else {
        sum += sb_rows_step_element<W == Work::update>(d, e, r, cur, pm, dt, c0, dt_a0);
      }
    }
  }
  if constexpr (W != Work::load && W != Work::copy) {
    const unsigned peers = __match_any_sync(0xffffffffu, r);
    // Every member executes the same shuffles with its group's mask, including partial groups.
    long long group_sum = 0;
    for (unsigned left = peers; left; left &= left - 1) {
      group_sum += __shfl_sync(peers, sum, __ffs(left) - 1);
    }
    if (active && static_cast<int>(threadIdx.x % 32) == __ffs(peers) - 1) {
      atomicAdd(reinterpret_cast<unsigned long long*>(d.e_acc + r),
                static_cast<unsigned long long>(group_sum));
    }
  }
}

template <Work W>
void launch(const SbInt8Device& d, int cur, int m, float dt, float c0, float dt_a0, int sms,
            cudaStream_t stream) {
  const auto stride = sb_rows_stride(d.n, d.replicas, sms);
  sb_rows_kernel<W><<<blocks(stride), threads, 0, stream>>>(d, stride, cur, m, dt, c0, dt_a0);
  SBMC_CUDA_CHECK_LAUNCH();
}
}  // namespace

void launch_sb_rows_init(const SbInt8Device& d, std::uint64_t seed, std::int64_t first, int sms,
                         cudaStream_t stream) {
  const auto stride = sb_rows_stride(d.n_pad, d.replicas, sms);
  sb_rows_init_kernel<<<blocks(stride), threads, 0, stream>>>(d, seed, first, stride);
  SBMC_CUDA_CHECK_LAUNCH();
}
void launch_sb_rows_step(const SbInt8Device& d, int cur, int m, float dt, float c0, float dt_a0,
                         bool update, int sms, cudaStream_t stream) {
  if (update) {
    launch<Work::update>(d, cur, m, dt, c0, dt_a0, sms, stream);
  } else {
    launch<Work::evaluate>(d, cur, m, dt, c0, dt_a0, sms, stream);
  }
}
void launch_sb_rows_copy_best(const SbInt8Device& d, int cur, int sms, cudaStream_t stream) {
  launch<Work::copy>(d, cur, 0, 0, 0, 0, sms, stream);
}
void launch_sb_rows_check_load(const SbInt8Device& d, int cur, int sms, cudaStream_t stream) {
  launch<Work::load>(d, cur, 0, 0, 0, 0, sms, stream);
}
void launch_sb_rows_check_energy(const SbInt8Device& d, int cur, int sms, cudaStream_t stream) {
  launch<Work::check>(d, cur, 0, 0, 0, 0, sms, stream);
}
}  // namespace sbmc::gpu::detail
