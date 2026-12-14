// O1, internal host API. The device layout of signs and fields is exactly that of G2.
#pragma once

#include <cstdint>
#include <memory>
#include <span>

#include <sbmc/sb_gpu.hpp>

#include "gpu/resources.hpp"

namespace sbmc::gpu {

inline constexpr std::int64_t kSbStreamSafety = std::int64_t{256} << 20;

struct SbStreamPlan {
  std::int64_t panel_rows, panels, rest_rows, resident_panels;
  std::int64_t resident_bytes, pinned_bytes, device_bytes;
  int buffers;
};

// No device query. The automatic policy reserves kSbStreamSafety in addition to G2's
// margins. A fully resident matrix needs no staging buffers.
SbStreamPlan sb_stream_plan(std::int64_t n_pad, int replicas, int steps, std::int64_t panel_bytes,
                            int buffers, std::int64_t resident_bytes, std::int64_t free_bytes);

class StreamProduct {
 public:
  using S = std::int8_t;
  using F = std::int32_t;
  static constexpr const char* kRun = "run_sb_gpu_stream";
  static constexpr bool kOwnRows = true;
  struct Plan {
    std::int64_t panel_bytes;
    int buffers;
    std::int64_t resident_bytes;
    int steps = 1;
  };

  static void check_options(const SbGpuOptions&, const SbParams&);
  static Plan check_instance(const Instance&, const SbGpuOptions&);
  static void check_shape(Plan&, std::int64_t n_pad, const SbParams&);
  static std::int64_t device_bytes(const Plan&, std::int64_t n_pad, int replicas, int steps);

  StreamProduct(const Instance&, const Plan&, std::int64_t n_pad, int replicas, const SbGpuOptions&,
                std::span<const S>, cudaStream_t engine);
  ~StreamProduct() noexcept;
  StreamProduct(const StreamProduct&) = delete;
  StreamProduct& operator=(const StreamProduct&) = delete;
  void prepare(const S* s, F* f);
  void run(const S* s, F* f);
  SbGpuReport report() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace sbmc::gpu
