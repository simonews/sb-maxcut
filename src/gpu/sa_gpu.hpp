// Private launch interface for G8. All work is ordered on the caller's stream.
#pragma once

#include <cuda_runtime_api.h>

#include "gpu/sa_gpu_core.hpp"

namespace sbmc::gpu {

struct SaDevice {
  SaRows j;
  const Edge* edges;
  std::int64_t count;  // -1 for a generated instance
  int replicas;
  std::uint32_t first;
  std::uint64_t seed;
  const std::uint64_t* table;
  std::int64_t pitch;
  int replay_slots;  // simultaneous warp-private rows, or zero for global thresholds
  Spin* signs;
  Spin* start[2];
  void* fields;
  SaState* states;
  SaCuts* cuts;
};

constexpr int kSaInit = -1;
constexpr int kSaReplay = -2;
void sa_launch(SaDevice d, const SaGpuPlan& plan, int k, cudaStream_t stream);
void sa_check(SaDevice d, cudaStream_t stream);

}  // namespace sbmc::gpu
