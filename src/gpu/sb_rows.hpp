// Row-major INT8 state of G5. Consecutive replicas of a spin occupy consecutive elements.
#pragma once

#include <algorithm>
#include <vector>

#include "gpu/sb_fp32.hpp"

namespace sbmc::gpu::detail {

inline std::int64_t sb_rows_stride(std::int64_t n, int replicas, int sms) {
  const auto wanted = std::min<std::int64_t>(2048LL * sms, (n * replicas + 3) / 4);
  return replicas * std::max<std::int64_t>(1, wanted / replicas);
}

SBMC_HD inline void sb_rows_init_element(const SbInt8Device& d, std::int64_t e, std::uint64_t seed,
                                         std::int64_t first) {
  const auto i = e / d.replicas;
  const auto r = e % d.replicas;
  const float x = i < d.n ? initial_position(seed, static_cast<std::uint32_t>(first + r),
                                             static_cast<std::uint32_t>(i))
                          : 0.0f;
  d.x[e] = x;
  d.y[e] = 0.0f;
  d.s[0][e] = i < d.n ? static_cast<std::int8_t>(sb_sign(x)) : 0;
  d.s[1][e] = 0;
  d.best[e] = 0;
}

SBMC_HD inline long long sb_rows_energy(const SbInt8Device& d, std::int64_t e, int cur) {
  return static_cast<long long>(sb_fp32_signs(d, cur)[e]) * d.f[e];
}

template <bool Update>
SBMC_HD inline long long sb_rows_step_element(const SbInt8Device& d, std::int64_t e, int r, int cur,
                                              float pm, float dt, float c0, float dt_a0) {
  const auto term = sb_rows_energy(d, e, cur);
  auto* next = sb_fp32_signs(d, 1 - cur);
  if (d.flag[r]) {
    d.best[e] = next[e];
  }
  if constexpr (Update) {
    float x = d.x[e], y = d.y[e];
    sb_update(x, y, static_cast<float>(d.f[e]), pm, dt, c0, dt_a0);
    d.x[e] = x;
    d.y[e] = y;
    next[e] = static_cast<std::int8_t>(sb_sign(x));
  }
  return term;
}

SBMC_HD inline void sb_rows_copy_element(const SbInt8Device& d, std::int64_t e, int r, int cur) {
  if (d.flag[r]) {
    d.best[e] = sb_fp32_signs(d, cur)[e];
  }
}

SBMC_HD inline void sb_rows_check_load_element(const SbInt8Device& d, std::int64_t e, int cur) {
  sb_fp32_signs(d, cur)[e] = d.best[e];
}

// Each trace frame and each final matrix has n real rows and R columns on arrival from the GPU.
template <class T>
void sb_rows_transpose(std::vector<T>& data, std::size_t n, std::size_t replicas) {
  if (data.empty() || replicas == 1) {
    return;
  }
  std::vector<T> frame(n * replicas);
  for (std::size_t at = 0; at < data.size(); at += frame.size()) {
    std::copy_n(data.data() + at, frame.size(), frame.data());
    for (std::size_t r = 0; r < replicas; ++r) {
      for (std::size_t i = 0; i < n; ++i) {
        data[at + r * n + i] = frame[i * replicas + r];
      }
    }
  }
}

void launch_sb_rows_init(const SbInt8Device&, std::uint64_t, std::int64_t, int, cudaStream_t);
void launch_sb_rows_step(const SbInt8Device&, int, int, float, float, float, bool, int,
                         cudaStream_t);
void launch_sb_rows_copy_best(const SbInt8Device&, int, int, cudaStream_t);
void launch_sb_rows_check_load(const SbInt8Device&, int, int, cudaStream_t);
void launch_sb_rows_check_energy(const SbInt8Device&, int, int, cudaStream_t);

}  // namespace sbmc::gpu::detail
