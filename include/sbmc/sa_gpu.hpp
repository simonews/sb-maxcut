// G8: one thread per replica on compressed rows, one block per replica on dense rows.
// Host Metropolis thresholds and device Philox words reproduce C2 bit for bit except team
// size and timings. Preparation builds J, thresholds and initial states. Run includes all
// sweeps and best-state replay. Check includes direct GPU and host cuts and output copies.
#pragma once

#include <cstdint>
#include <string>

#include <sbmc/sa.hpp>

namespace sbmc::gpu {

struct SaGpuReport {
  std::string layout;  // thread or block
  int warps = 0;
  int acc_bits = 0;
  std::int64_t table_bytes = 0, shared_bytes = 0, device_bytes = 0;
};

struct SaGpuOptions {
  int device = 0;
  int check_threads = 0;  // 0 uses the default OpenMP team limit
  bool keep_spins = true;
  int warps = -1;  // automatic or 1, 2, 4, 8 (ignored on compressed rows)
  SaGpuReport* report = nullptr;
};

// CUDA builds only. Empty spin vectors if !keep_spins. threads is the host check team.
// InvalidArgument in order: sequential parameters, device and thread count nonnegative,
// valid warps, dense generator n <= 32768, total weight, C2 layout and threshold table
// <= 1 GiB, device availability and index, block shared memory, free device memory.
// GpuError on CUDA failures, Error on inconsistent cuts. Restore the calling device.
SaResult run_sa_gpu(const Instance&, const SaParams&, const SaGpuOptions& = {});

}  // namespace sbmc::gpu
