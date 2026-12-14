// G8: one launch for initialization, each sweep and replay. No floating-point device math.
#include "gpu/sa_gpu.hpp"

#include <cuda_runtime.h>

#include "gpu/check.hpp"

namespace sbmc::gpu {
namespace {

template <bool Block>
__device__ inline void barrier() {
  if constexpr (Block) {
    if (blockDim.x == 32) {
      __syncwarp();
    } else {
      __syncthreads();
    }
  }
}

template <class Acc, bool Block>
__global__ void evolve(SaDevice d, int k) {
  const auto r = Block ? blockIdx.x : blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= static_cast<unsigned>(d.replicas)) {
    return;
  }
  const int lane = Block ? static_cast<int>(threadIdx.x) : 0;
  const int width = Block ? static_cast<int>(blockDim.x) : 1;
  const auto n = d.j.n;
  const std::int64_t base = Block ? r * n : r;
  const std::int64_t stride = Block ? 1 : d.replicas;
  const auto global = d.first + r;
  const bool init = k == kSaInit;
  const bool replay = k == kSaReplay;
  SaState z{};
  if (!init) {
    z = d.states[r];
  }
  if (replay && !z.sweep) {
    return;  // slot zero still contains the initial signs
  }
  extern __shared__ long long storage[];
  auto* live = d.signs + base;
  auto* fields = static_cast<Acc*>(d.fields) + base;
  auto* h = Block ? reinterpret_cast<Acc*>(storage) : fields;
  auto* s = Block ? reinterpret_cast<Spin*>(h + n) : (replay ? d.start[0] + base : live);
  for (std::int64_t i = lane; i < n; i += width) {
    const auto a = i * stride;
    if (init) {
      s[a] = sa_initial_spin(d.seed, global, static_cast<std::uint32_t>(i));
      d.start[0][base + a] = s[a];
    } else if (replay) {
      s[a] = d.start[z.slot][base + a];
    } else if constexpr (Block) {
      s[a] = live[a];
      h[a] = fields[a];
    }
  }
  barrier<Block>();
  if (init || replay) {
    for (std::int64_t i = lane; i < n; i += width) {
      h[i * stride] = static_cast<Acc>(sa_field(d.j, s, stride, static_cast<int>(i)));
    }
    barrier<Block>();
  }
  if (init) {
    std::int64_t sum = 0;
    for (std::int64_t i = 0; i < n; ++i) {
      sum += s[i * stride] * std::int64_t{h[i * stride]};
    }
    z.energy = z.best = -sum / 2;
  } else {
    const int sweep = replay ? z.sweep - 1 : k;
    const auto end = replay ? z.last + 1 : n;
    const auto* row = d.table + sweep * d.pitch;
    if (replay) {
      z = {};  // only decisions matter now; never commit replay counters
    }
    for (int i = 0; i < end; ++i) {
      const auto a = i * stride;
      const auto spin = s[a];
      if (!replay && lane == i % width) {
        d.start[1 - z.slot][base + a] = spin;
      }
      const auto word = sa_word(z, d.seed, global, sweep * n + i, replay && i == 0);
      const int delta = sa_decide(z, spin, h[a], word, row, sweep, i);
      if (delta) {
        // Uniform decision. Finish all reads (including earlier rejections) before any
        // write, then publish the unique sign and disjoint field writes together.
        barrier<Block>();
        if (lane == 0) {
          s[a] = static_cast<Spin>(-spin);
        }
        sa_update(d.j, h, stride, i, delta, lane, width);
        barrier<Block>();
      }
    }
    if (!replay && z.sweep == k + 1) {
      z.slot = 1 - z.slot;
    }
  }
  if constexpr (Block) {
    barrier<Block>();
    for (std::int64_t i = lane; i < n; i += width) {
      if (replay) {
        d.start[0][base + i] = s[i];
      } else {
        live[i] = s[i];
        fields[i] = h[i];
      }
    }
  }
  if (!replay && lane == 0) {
    d.states[r] = z;
  }
}

constexpr int kThreads = 256;

template <class Acc>
void launch(SaDevice d, const SaGpuPlan& plan, int k, cudaStream_t stream) {
  if (plan.warps) {
    const auto bytes = static_cast<std::size_t>(plan.shared_bytes);
    if (k == kSaInit && bytes > 48 * 1024) {
      SBMC_CUDA_CHECK(cudaFuncSetAttribute(
          evolve<Acc, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(bytes)));
    }
    evolve<Acc, true><<<d.replicas, 32 * plan.warps, bytes, stream>>>(d, k);
  } else {
    const auto blocks = 1 + (d.replicas - 1) / kThreads;
    evolve<Acc, false><<<blocks, kThreads, 0, stream>>>(d, k);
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
  if (plan.acc_bits == 16) {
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
