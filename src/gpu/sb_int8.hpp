// G2 field product and matrix upload (internal CUDA header).
#pragma once

#include <cstdint>
#include <memory>
#include <span>
#include <string>

#include <sbmc/instance.hpp>

#include "gpu/resources.hpp"

namespace sbmc::gpu {

inline constexpr std::size_t kSbInt8WorkspaceBytes = 32 * (std::size_t{1} << 20);
std::int64_t sb_int8_device_bytes(std::int64_t n_pad, int replicas, int steps);
DeviceBuffer<std::int8_t> upload_dense_j_int8(const Instance& inst, std::int64_t n_pad,
                                              std::span<const std::int8_t> dense_rows = {});

// Candidate indices refer to the usable candidates, in heuristic order.
class LtInt8Field {
 public:
  LtInt8Field(cublasLtHandle_t handle, std::int64_t n_pad, int replicas, int max_candidates);
  ~LtInt8Field();
  LtInt8Field(const LtInt8Field&) = delete;
  LtInt8Field& operator=(const LtInt8Field&) = delete;
  int candidates() const;
  const std::string& description(int k) const;
  void run(int k, const std::int8_t* j, const std::int8_t* s, std::int32_t* f, void* workspace,
           cudaStream_t stream) const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace sbmc::gpu
