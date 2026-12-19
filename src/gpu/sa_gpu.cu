// G8: one launch for initialization, each sweep and replay. No floating-point device math.
#include "gpu/sa_gpu.hpp"

#include <cuda_runtime.h>

#include "gpu/check.hpp"

namespace sbmc::gpu {
namespace {
constexpr int kThreads = kSaThreads;

// Replicas can replay different sweeps. Give each concurrent warp a private row and
// let lanes needing the same row replay together. Even tail lanes and replicas with
// no improvement participate in every collective and in the barriers between waves.
template <class Acc>
__device__ void replay_cached(SaDevice d, unsigned r, Spin* s, Acc* h, SaState z,
                              std::uint64_t* cache) {
  const int warp = threadIdx.x / 32;
  const int lane = threadIdx.x % 32;
  const int k = z.sweep - 1;
  bool pending = k >= 0;
  for (int first = 0; first < kThreads / 32; first += d.replay_slots) {
    if (warp >= first && warp < first + d.replay_slots) {
      auto* row = cache + (warp - first) * d.pitch;
      while (const unsigned mask = __ballot_sync(0xffffffffu, pending)) {
        const int chosen = __shfl_sync(0xffffffffu, k, __ffs(mask) - 1);
        for (std::int64_t a = lane; a < d.pitch; a += 32) {
          row[a] = d.table[chosen * d.pitch + a];
        }
        __syncwarp();
        if (pending && k == chosen) {
          SaState scratch{};
          sa_thread_sweep(d.j, s, h, d.replicas, nullptr, 1, scratch, d.seed, d.first + r, k,
                          z.last + 1, row);
          pending = false;
        }
        __syncwarp();
      }
    }
    __syncthreads();
  }
}

template <class Acc>
__global__ void evolve_thread(SaDevice d, int k) {
  extern __shared__ std::uint64_t cache[];
  const auto r = blockIdx.x * blockDim.x + threadIdx.x;
  const bool active = r < static_cast<unsigned>(d.replicas);
  const bool replay = k == kSaReplay;
  const bool cached = d.pitch <= kSaCache;
  if (k >= 0 && cached) {
    for (std::int64_t a = threadIdx.x; a < d.pitch; a += kThreads) {
      cache[a] = d.table[k * d.pitch + a];
    }
    __syncthreads();
  }
  const std::int64_t stride = d.replicas;
  const auto global = d.first + r;
  const auto n = d.j.n;
  SaState z{};
  Spin* s = nullptr;
  Acc* h = nullptr;
  if (active) {
    s = (replay ? d.start[0] : d.signs) + r;
    h = static_cast<Acc*>(d.fields) + r;
    if (k != kSaInit) {
      z = d.states[r];
    }
    if (k == kSaInit || (replay && z.sweep)) {
      for (std::int64_t i = 0; i < n; ++i) {
        const auto a = i * stride;
        if (replay) {
          s[a] = d.start[z.slot][r + a];
        } else {
          s[a] = sa_initial_spin(d.seed, global, static_cast<std::uint32_t>(i));
          d.start[0][r + a] = s[a];
        }
      }
      std::int64_t sum = 0;
      for (int i = 0; i < n; ++i) {
        const auto a = i * stride;
        h[a] = static_cast<Acc>(sa_field(d.j, s, stride, i));
        if (!replay) {
          sum += s[a] * std::int64_t{h[a]};
        }
      }
      if (!replay) {
        z.energy = z.best = -sum / 2;
      }
    }
  }
  if (replay) {
    if (cached) {
      replay_cached(d, r, s, h, z, cache);
    } else if (z.sweep) {
      SaState scratch{};
      const int sweep = z.sweep - 1;
      sa_thread_sweep(d.j, s, h, stride, nullptr, 1, scratch, d.seed, global, sweep, z.last + 1,
                      d.table + sweep * d.pitch);
    }
    return;
  }
  if (active) {
    if (k >= 0) {
      const auto* row = cached ? cache : d.table + k * d.pitch;
      sa_thread_sweep(d.j, s, h, stride, d.start[1 - z.slot] + r, stride, z, d.seed, global, k,
                      static_cast<int>(n), row);
      if (z.sweep == k + 1) {
        z.slot = 1 - z.slot;
      }
    }
    d.states[r] = z;
  }
}

__device__ inline void barrier() {
  if (blockDim.x == 32) {
    __syncwarp();
  } else {
    __syncthreads();
  }
}

template <class Acc>
__global__ void evolve_block(SaDevice d, int k) {
  const auto r = blockIdx.x;
  const int lane = static_cast<int>(threadIdx.x);
  const int width = static_cast<int>(blockDim.x);
  const auto n = d.j.n;
  const auto n4 = sa_n4(n);
  const auto base = r * n;
  const auto global = d.first + r;
  const bool init = k == kSaInit;
  const bool replay = k == kSaReplay;
  SaState z{};
  if (!init) {
    z = d.states[r];
  }
  if (replay && !z.sweep) {
    return;
  }
  extern __shared__ long long storage[];
  auto* live = d.signs + base;
  auto* fields = static_cast<Acc*>(d.fields) + base;
  auto* h = reinterpret_cast<Acc*>(storage);
  auto* s = reinterpret_cast<Spin*>(h + n4);
  for (std::int64_t i = lane; i < n4; i += width) {
    if (i >= n) {
      h[i] = 0;
      s[i] = 0;
    } else if (init) {
      s[i] = sa_initial_spin(d.seed, global, static_cast<std::uint32_t>(i));
      d.start[0][base + i] = s[i];
    } else if (replay) {
      s[i] = d.start[z.slot][base + i];
    } else {
      s[i] = live[i];
      h[i] = fields[i];
      d.start[1 - z.slot][base + i] = s[i];
    }
  }
  barrier();
  if (init || replay) {
    for (std::int64_t i = lane; i < n; i += width) {
      h[i] = static_cast<Acc>(sa_field(d.j, s, 1, static_cast<int>(i)));
    }
    barrier();
  }
  if (init) {
    std::int64_t sum = 0;
    for (std::int64_t i = 0; i < n; ++i) {
      sum += s[i] * std::int64_t{h[i]};
    }
    z.energy = z.best = -sum / 2;
  } else {
    const int sweep = replay ? z.sweep - 1 : k;
    const auto end = replay ? z.last + 1 : n;
    const auto* row = d.table + sweep * d.pitch;
    if (replay) {
      z = {};
    }
    U32x4 words{};
    for (int i = 0; i < end; ++i) {
      const auto p = static_cast<std::uint64_t>(sweep * n + i);
      if (i == 0 || (p & 127u) == 0) {
        words = sa_lane_words(d.seed, global, p, lane & 31);
      }
      const auto word = __shfl_sync(0xffffffffu, sa_component(words, p), sa_source(p));
      const auto spin = s[i];
      const int delta = sa_decide(z, spin, h[i], word, row, sweep, i);
      if (delta) {
        // All reads finish before the unique sign write and disjoint field updates.
        barrier();
        if (lane == 0) {
          s[i] = static_cast<Spin>(-spin);
        }
        sa_dense_update(d.j, h, i, delta, lane, width);
        barrier();
      }
    }
    if (!replay && z.sweep == k + 1) {
      z.slot = 1 - z.slot;
    }
  }
  barrier();
  for (std::int64_t i = lane; i < n; i += width) {
    if (replay) {
      d.start[0][base + i] = s[i];
    } else {
      live[i] = s[i];
      fields[i] = h[i];
    }
  }
  if (!replay && lane == 0) {
    d.states[r] = z;
  }
}

template <class Acc>
void launch(SaDevice d, const SaGpuPlan& plan, int k, cudaStream_t stream) {
  if (plan.warps) {
    const auto bytes = static_cast<std::size_t>(plan.shared_bytes);
    if (k == kSaInit && bytes > 48 * 1024) {
      SBMC_CUDA_CHECK(cudaFuncSetAttribute(
          evolve_block<Acc>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(bytes)));
    }
    evolve_block<Acc><<<d.replicas, 32 * plan.warps, bytes, stream>>>(d, k);
  } else {
    const auto blocks = 1 + (d.replicas - 1) / kThreads;
    const int rows = k == kSaReplay ? d.replay_slots : (k >= 0 && d.pitch <= kSaCache);
    const auto bytes = static_cast<std::size_t>(rows * d.pitch) * sizeof(std::uint64_t);
    evolve_thread<Acc><<<blocks, kThreads, bytes, stream>>>(d, k);
  }
  SBMC_CUDA_CHECK_LAUNCH();
}

// Always traverse the original graph edges, including when G8 used dense rows for the solve.
__global__ void direct(SaDevice d) {
  __shared__ SaCuts partial[kThreads];
  const int t = static_cast<int>(threadIdx.x);
  const auto r = blockIdx.x;
  const auto base = d.j.ld ? r * d.j.n : r;
  const std::int64_t stride = d.j.ld ? 1 : d.replicas;
  const auto* b = d.start[0] + base;
  const auto* f = d.signs + base;
  SaCuts sum{};
  if (d.count >= 0) {
    for (std::int64_t a = t; a < d.count; a += kThreads) {
      const auto e = d.edges[a];
      sum.best += b[e.u * stride] != b[e.v * stride] ? e.w : 0;
      sum.final += f[e.u * stride] != f[e.v * stride] ? e.w : 0;
    }
  } else {
    for (std::int64_t i = 0; i < d.j.n; ++i) {
      for (auto c = i + 1 + t; c < d.j.n; c += kThreads) {
        const auto w = -d.j.dense[i * d.j.ld + c];
        sum.best += b[i] != b[c] ? w : 0;
        sum.final += f[i] != f[c] ? w : 0;
      }
    }
  }
  partial[t] = sum;
  for (int offset = kThreads / 2; offset; offset /= 2) {
    __syncthreads();
    if (t < offset) {
      partial[t].best += partial[t + offset].best;
      partial[t].final += partial[t + offset].final;
    }
  }
  if (!t) {
    d.cuts[r] = partial[0];
  }
}

}  // namespace

void sa_launch(SaDevice d, const SaGpuPlan& plan, int k, cudaStream_t stream) {
  if (plan.acc_bits == 8) {
    launch<std::int8_t>(d, plan, k, stream);
  } else if (plan.acc_bits == 16) {
    launch<std::int16_t>(d, plan, k, stream);
  } else if (plan.acc_bits == 32) {
    launch<std::int32_t>(d, plan, k, stream);
  } else {
    launch<std::int64_t>(d, plan, k, stream);
  }
}

void sa_check(SaDevice d, cudaStream_t stream) {
  direct<<<d.replicas, kThreads, 0, stream>>>(d);
  SBMC_CUDA_CHECK_LAUNCH();
}

}  // namespace sbmc::gpu
