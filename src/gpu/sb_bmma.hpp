// G9: binary Tensor Core field on the one-bit matrices and packed signs of G4.
#pragma once

#include "gpu/sb_bits.hpp"

namespace sbmc::gpu {

enum class BmmaForm { k128, k256 };

struct SbBmmaConfig {
  const char* name;
  BmmaForm form;
  int rows;
  int replicas;
  int threads;
};

inline constexpr int kSbBmmaConfigCount = 4;
inline constexpr SbBmmaConfig kSbBmmaConfigs[kSbBmmaConfigCount] = {
    {"k128_64x32", BmmaForm::k128, 64, 32, 128},
    {"k128_128x64", BmmaForm::k128, 128, 64, 256},
    {"k256_64x32", BmmaForm::k256, 64, 32, 128},
    {"k256_128x64", BmmaForm::k256, 128, 64, 256},
};

// Every positive R can use either tile. Tail replicas are zero-filled in shared memory.
std::vector<int> sb_bmma_candidates(int replicas, int sass_version);

namespace detail {

struct BmmaResources {
  int sass;  // binaryVersion: the SASS the driver loaded (JIT code counts as the device's)
  int registers;
  std::size_t shared_bytes;
  std::size_t local_bytes;
  int ptx;  // ptxVersion: the virtual architecture the code was compiled for
};

// The binary selected by the driver, including sm_75 code on a newer GPU.
BmmaResources sb_bmma_resources(int config);

// The code level of the loaded k256 kernel: min(binaryVersion, ptxVersion). PTX of compute_75
// JIT-compiled on an sm_89 device has binaryVersion 89 but no m16n8k256 (__CUDA_ARCH__ 750).
int sb_bmma_loaded_version();

// Internal entry for the validated product and its tests. The caller passes the loaded
// version from the k256 kernel (queried outside the capture and the timed loop).
void launch_sb_bmma_field(int config, int sass, const BitsMatrix& j, const std::uint32_t* bits,
                          std::int32_t* f, int replicas, cudaStream_t stream);

#ifdef __CUDACC__
// Both benchmarks and solver use these exact instructions. C and D share registers.
__device__ __forceinline__ void xor128(int& x, int& y, unsigned a, unsigned b) {
  asm volatile(
      "mma.sync.aligned.m8n8k128.row.col.s32.b1.b1.s32.xor.popc "
      "{%0,%1}, {%2}, {%3}, {%0,%1};"
      : "+r"(x), "+r"(y)
      : "r"(a), "r"(b));
}

#if __CUDA_ARCH__ >= 800
__device__ __forceinline__ void xor256(int& x, int& y, int& z, int& w, unsigned a0, unsigned a1,
                                       unsigned a2, unsigned a3, unsigned b0, unsigned b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k256.row.col.s32.b1.b1.s32.xor.popc "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+r"(x), "+r"(y), "+r"(z), "+r"(w)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#endif
#endif

}  // namespace detail

class BmmaProduct {
 public:
  using S = std::int8_t;
  using F = std::int32_t;
  static constexpr bool kOwnRows = true;
  static constexpr const char* kRun = "run_sb_gpu_bmma";
  struct Plan {
    int device;
    int config;
  };

  static void check_options(const SbGpuOptions& options, const SbParams&);
  static Plan check_instance(const Instance& inst, const SbGpuOptions& options);
  static void check_device(int device);
  static std::int64_t device_bytes(const Plan& plan, std::int64_t n_pad, int replicas, int steps);

  BmmaProduct(const Instance& inst, const Plan& plan, std::int64_t n_pad, int replicas,
              const SbGpuOptions&, std::span<const std::int8_t> dense_rows, cudaStream_t stream);
  void prepare(const S* s, F* f);
  void run(const S* s, F* f) const;
  SbGpuReport report() const;

 private:
  BitsMatrix j_;
  DeviceBuffer<std::uint32_t> bits_;
  cudaStream_t stream_;
  int replicas_;
  int forced_;
  int sass_;
  int chosen_ = 0;
  int candidates_ = 1;
  double tuning_ms_ = 0;
};

}  // namespace sbmc::gpu
