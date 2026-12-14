// G8 planning and the integer recurrence shared by CUDA and the host emulator.
#pragma once

#include <cstdint>
#include <limits>
#include <string>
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
  plan.acc_bits = norm <= INT16_MAX ? 16 : norm <= INT32_MAX ? 32 : 64;
  const int bytes = plan.acc_bits / 8;
  plan.table_bytes = mul(mul(8, sweeps), add(norm, 1));
  if (dense_rows) {
    plan.warps = warps < 0 ? 1 : warps;
    while (warps < 0 && plan.warps < 8 && 2048 * plan.warps < n) {
      plan.warps *= 2;
    }
    plan.shared_bytes = n * (bytes + 1);  // aligned fields first, then signs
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

SBMC_HD inline std::uint32_t sa_word(SaState& z, std::uint64_t seed, std::uint32_t global,
                                     std::uint64_t p, bool restart) {
  if (restart || (p & 3u) == 0) {
    z.words = stream_block(seed, RngDomain::sa_acceptance, global, p >> 2);
  }
  const auto b = z.words;
  return (p & 2u) ? ((p & 1u) ? b.w : b.z) : ((p & 1u) ? b.y : b.x);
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

// Each dense column has exactly one owner. CSR has a single owner for the whole replica.
template <class Acc>
SBMC_HD inline void sa_update(SaRows j, Acc* h, std::int64_t stride, int i, int d, int lane,
                              int width) {
  if (j.ld) {
    for (std::int64_t c = lane; c < j.n; c += width) {
      h[c] = static_cast<Acc>(h[c] + j.dense[i * j.ld + c] * d);
    }
  } else {
    for (auto a = j.begin[i]; a < j.begin[i + 1]; ++a) {
      auto& field = h[j.column[a] * stride];
      field = static_cast<Acc>(field + std::int64_t{j.value[a]} * d);
    }
  }
}

}  // namespace sbmc::gpu
