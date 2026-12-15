// G8 planning and the integer recurrence shared by CUDA and the host emulator.
#pragma once

#include <cstdint>
#include <string>
#include <type_traits>
#include <vector>

#include <sbmc/error.hpp>
#include <sbmc/sa_gpu.hpp>

namespace sbmc::gpu {

using SaGpuPlan = SaGpuReport;

struct SaState {
  std::int64_t energy, best, accepted;
  int sweep, last, slot;
  U32x4 words;  // keep an unfinished group of four even across kernel boundaries
};

struct SaCuts {
  std::int64_t best, final;
};

inline bool sa_valid_warps(int w) {
  return w == -1 || w == 1 || w == 2 || w == 4 || w == 8;
}

inline std::int64_t sa_ld(std::int64_t n) {
  return (n + 63) / 64 * 64;
}

SBMC_HD constexpr std::int64_t sa_n4(std::int64_t n) {
  return (n + 3) / 4 * 4;
}

constexpr int kSaThreads = 256;
constexpr int kSaGroup = 8;
constexpr int kSaCache = 1024;

// Replay assigns one threshold row to each concurrent warp, within the same 8 KiB budget.
inline int sa_replay_slots(std::int64_t pitch) {
  return pitch <= 128 ? kSaThreads / 32 : static_cast<int>(kSaCache / pitch);
}

// edges counts explicit edges only. Table capacity is checked separately, before device
// discovery. The planner also describes otherwise unreachable accumulator sizes for tests.
inline SaGpuPlan sa_gpu_plan(std::int64_t n, std::int64_t edges, int replicas, int sweeps,
                             bool dense_rows, std::int64_t norm, int warps,
                             std::int64_t shared_limit) {
  if (n < 1 || n > INT32_MAX || edges < 0 || edges > n * (n - 1) / 2 || replicas < 1 ||
      sweeps < 1 || norm < 0 || !sa_valid_warps(warps) || shared_limit < 0) {
    throw InvalidArgument("run_sa_gpu: invalid plan arguments");
  }
  const auto mul = [](std::int64_t a, std::int64_t b) {
    return a && b > INT64_MAX / a ? INT64_MAX : a * b;
  };
  const auto add = [](std::int64_t a, std::int64_t b) {
    return b > INT64_MAX - a ? INT64_MAX : a + b;
  };
  SaGpuPlan plan;
  plan.layout = dense_rows ? "block" : "thread";
  plan.acc_bits = norm <= INT8_MAX ? 8 : norm <= INT16_MAX ? 16 : norm <= INT32_MAX ? 32 : 64;
  const int bytes = plan.acc_bits / 8;
  plan.table_bytes = mul(mul(8, sweeps), add(norm, 1));
  if (dense_rows) {
    // K2000: two warps win for small batches, one for larger batches (F20-R2).
    const int initial = n <= 2048 && replicas <= 2048 ? 2 : 1;
    plan.warps = warps < 0 ? initial : warps;
    while (warps < 0 && plan.warps < 8 && 2048 * plan.warps < n) {
      plan.warps *= 2;
    }
    plan.shared_bytes = sa_n4(n) * (bytes + 1);  // fields before signs
    if (plan.shared_bytes > shared_limit) {
      throw InvalidArgument(
          "run_sa_gpu: the block layout needs " + std::to_string(plan.shared_bytes) +
          " bytes of shared memory per block, the device allows " + std::to_string(shared_limit));
    }
  }
  const auto matrix = dense_rows ? mul(n, sa_ld(n)) : add(8 * (n + 1), mul(16, edges));
  auto total = add(64LL << 20, plan.table_bytes);
  total = add(total, add(matrix, mul(edges, sizeof(Edge))));
  total = add(total, mul(n * replicas, bytes + 3));  // fields, live signs and two starts
  plan.device_bytes = add(total, mul(replicas, sizeof(SaState) + sizeof(SaCuts)));
  return plan;
}

struct SaRows {
  std::int64_t n, ld;  // ld == 0 for CSR
  const std::int8_t* dense;
  const std::int64_t* begin;
  const std::int32_t* column;
  const std::int32_t* value;
};

struct SaMatrix {
  std::int64_t n = 0, ld = 0;
  std::vector<std::int8_t> dense;
  std::vector<std::int64_t> begin;
  std::vector<std::int32_t> column, value;

  SaRows view() const { return {n, ld, dense.data(), begin.data(), column.data(), value.data()}; }
};

bool sa_dense(const Instance& inst);
std::int64_t sa_norm(const Instance& inst);
SaMatrix sa_matrix(const Instance& inst, bool dense);
std::vector<std::uint64_t> sa_table(const SaParams& p, std::int64_t norm);

SBMC_HD inline std::uint32_t sa_component(U32x4 b, std::uint64_t p) {
  return (p & 2u) ? ((p & 1u) ? b.w : b.z) : ((p & 1u) ? b.y : b.x);
}

SBMC_HD inline U32x4 sa_lane_words(std::uint64_t seed, std::uint32_t global, std::uint64_t p,
                                   int lane) {
  const auto group = (p >> 7) << 5;
  return stream_block(seed, RngDomain::sa_acceptance, global, group + lane);
}

SBMC_HD inline int sa_source(std::uint64_t p) {
  return static_cast<int>((p >> 2) & 31u);
}

SBMC_HD inline std::uint32_t sa_word(SaState& z, std::uint64_t seed, std::uint32_t global,
                                     std::uint64_t p, bool restart) {
  if (restart || (p & 3u) == 0) {
    z.words = stream_block(seed, RngDomain::sa_acceptance, global, p >> 2);
  }
  return sa_component(z.words, p);
}

// Return the change of the sign, zero on rejection. Strict comparison preserves the first tie.
SBMC_HD inline int sa_decide(SaState& z, Spin spin, std::int64_t field, std::uint32_t word,
                             const std::uint64_t* row, int k, int i) {
  const auto m = spin * field;
  if (word >= row[m > 0 ? m : 0]) {
    return 0;
  }
  z.energy += 2 * m;
  ++z.accepted;
  if (z.energy < z.best) {
    z.best = z.energy;
    z.sweep = k + 1;
    z.last = i;
  }
  return -2 * spin;
}

SBMC_HD inline std::int64_t sa_field(SaRows j, const Spin* s, std::int64_t stride, int i) {
  std::int64_t sum = 0;
  if (j.ld) {
    for (std::int64_t c = 0; c < j.n; ++c) {
      sum += j.dense[i * j.ld + c] * s[c * stride];
    }
  } else {
    for (auto a = j.begin[i]; a < j.begin[i + 1]; ++a) {
      sum += std::int64_t{j.value[a]} * s[j.column[a] * stride];
    }
  }
  return sum;
}

// Canonical edges imply distinct columns. Fetch the entire group before modifying any
// field, including the short tail. No two writes in the group can have the same target.
template <class Acc>
SBMC_HD inline void sa_neighbors(SaRows j, Acc* h, std::int64_t stride, std::int64_t begin,
                                 std::int64_t end, int i, int d, Acc& next) {
  for (auto a = begin; a < end; a += kSaGroup) {
    // Value-initialized: GCC cannot see that only the first count entries are read.
    int col[kSaGroup]{}, value[kSaGroup]{};
    Acc old[kSaGroup]{};
    const int count = end - a < kSaGroup ? static_cast<int>(end - a) : kSaGroup;
#ifdef __CUDA_ARCH__
#pragma unroll
#endif
    for (int t = 0; t < kSaGroup; ++t) {
      if (t < count) {
        col[t] = j.column[a + t];
        value[t] = j.value[a + t];
        old[t] = h[col[t] * stride];
      }
    }
#ifdef __CUDA_ARCH__
#pragma unroll
#endif
    for (int t = 0; t < kSaGroup; ++t) {
      if (t < count) {
        const auto change = std::int64_t{value[t]} * d;
        h[col[t] * stride] = static_cast<Acc>(old[t] + change);
        if (col[t] == i + 1) {
          next = static_cast<Acc>(next + change);
        }
      }
    }
  }
}

// Only proposal i can write between prefetch and use. It never flips s[i+1], and the
// sole possible change to h[i+1] is the same J*d applied by sa_neighbors to memory and
// the register. A rejection or a missing edge leaves both copies unchanged.
template <class Acc>
SBMC_HD inline void sa_thread_sweep(SaRows j, Spin* s, Acc* h, std::int64_t stride, Spin* snapshot,
                                    std::int64_t snapshot_stride, SaState& z, std::uint64_t seed,
                                    std::uint32_t global, int k, int end,
                                    const std::uint64_t* row) {
  Spin spin = s[0];
  Acc field = h[0];
  auto begin = j.begin[0];
  auto stop = j.begin[1];
  for (int i = 0; i < end; ++i) {
    const auto a = i * stride;
    const bool more = i + 1 < end;
    const Spin next_spin = more ? s[a + stride] : 0;
    Acc next = more ? h[a + stride] : 0;
    const auto next_begin = stop;
    const auto next_stop = more ? j.begin[std::int64_t{i} + 2] : stop;
    if (snapshot) {
      snapshot[i * snapshot_stride] = spin;
    }
    const auto word = sa_word(z, seed, global, k * j.n + i, !snapshot && i == 0);
    const int delta = sa_decide(z, spin, field, word, row, k, i);
    if (delta) {
      s[a] = static_cast<Spin>(-spin);
      sa_neighbors(j, h, stride, begin, stop, i, delta, next);
    }
    spin = next_spin;
    field = next;
    begin = next_begin;
    stop = next_stop;
  }
}

// Two independent signed 16-bit lanes. The portable path explicitly masks the low sum,
// so there is no carry from the low half into the high half.
SBMC_HD inline std::uint32_t sa_add_pair(std::uint32_t fields, std::uint32_t weights, int d) {
#ifdef __CUDA_ARCH__
  const auto twice = __vadd2(weights, weights);
  return __vadd2(fields, d < 0 ? __vsub2(0u, twice) : twice);
#else
  const auto low = (fields & 65535u) + (weights & 65535u) * static_cast<unsigned>(d);
  const auto high = (fields >> 16) + (weights >> 16) * static_cast<unsigned>(d);
  return (low & 65535u) | (high << 16);
#endif
}

SBMC_HD inline void sa_four(std::int16_t* h, const std::int8_t* j, int d) {
#ifdef __CUDA_ARCH__
  // ld is a multiple of 64, h starts at aligned shared storage and each group starts
  // at column 4q. Generate explicit 00/ff sign bytes before permuting the two pairs.
  const unsigned bytes = *reinterpret_cast<const unsigned*>(j);
  const unsigned signs = ((bytes >> 7) & 0x01010101u) * 255u;
  const unsigned lo = __byte_perm(bytes, signs, 0x5140);
  const unsigned hi = __byte_perm(bytes, signs, 0x7362);
  auto* pairs = reinterpret_cast<unsigned*>(h);
  pairs[0] = sa_add_pair(pairs[0], lo, d);
  pairs[1] = sa_add_pair(pairs[1], hi, d);
#else
  for (int i = 0; i < 4; i += 2) {
    const auto fields =
        static_cast<std::uint16_t>(h[i]) | (static_cast<std::uint32_t>(h[i + 1]) << 16);
    const auto weights =
        static_cast<std::uint16_t>(j[i]) | (static_cast<std::uint32_t>(j[i + 1]) << 16);
    const auto result = sa_add_pair(fields, weights, d);
    h[i] = static_cast<std::int16_t>(result);
    h[i + 1] = static_cast<std::int16_t>(result >> 16);
  }
#endif
}

template <class Acc>
SBMC_HD inline void sa_dense_update(SaRows j, Acc* h, int i, int d, int lane, int width) {
  const auto* row = j.dense + i * j.ld;
  if constexpr (std::is_same_v<Acc, std::int16_t>) {
    for (std::int64_t c = 4 * lane; c < j.n; c += 4 * width) {
      sa_four(h + c, row + c, d);
    }
  } else {
    for (std::int64_t c = lane; c < j.n; c += width) {
      h[c] = static_cast<Acc>(h[c] + row[c] * d);
    }
  }
}

}  // namespace sbmc::gpu
