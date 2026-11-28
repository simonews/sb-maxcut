// sbmc/gpu_info.hpp: the devices of the machine, with the attributes of smoke_simt.
#include <sbmc/gpu_info.hpp>

#include <cublas_v2.h>
#include <cuda_runtime_api.h>

#include <array>

#include "gpu/check.hpp"

namespace sbmc {
namespace {

int attribute(cudaDeviceAttr which, int device) {
  int value = 0;
  SBMC_CUDA_CHECK(cudaDeviceGetAttribute(&value, which, device));
  return value;
}

}  // namespace

int gpu_device_count() noexcept {
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess) {
    (void)cudaGetLastError();
    return 0;
  }
  return count;
}

DeviceInfo gpu_device_info(int device) {
  cudaDeviceProp prop{};
  SBMC_CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
  DeviceInfo info;
  info.index = device;
  info.name = prop.name;
  info.cc_major = prop.major;
  info.cc_minor = prop.minor;
  info.sm_count = attribute(cudaDevAttrMultiProcessorCount, device);
  info.l2_bytes = attribute(cudaDevAttrL2CacheSize, device);
  info.global_memory_bytes = prop.totalGlobalMem;
  info.memory_bus_bits = attribute(cudaDevAttrGlobalMemoryBusWidth, device);
  info.memory_clock_khz = attribute(cudaDevAttrMemoryClockRate, device);
  info.sm_clock_khz = attribute(cudaDevAttrClockRate, device);
  std::array<char, 64> bus_id{};
  SBMC_CUDA_CHECK(cudaDeviceGetPCIBusId(bus_id.data(), static_cast<int>(bus_id.size()), device));
  info.pci_bus_id = bus_id.data();
  SBMC_CUDA_CHECK(cudaDriverGetVersion(&info.driver_version));
  SBMC_CUDA_CHECK(cudaRuntimeGetVersion(&info.runtime_version));
  int major = 0;
  int minor = 0;
  int patch = 0;
  SBMC_CUBLAS_CHECK(cublasGetProperty(MAJOR_VERSION, &major));
  SBMC_CUBLAS_CHECK(cublasGetProperty(MINOR_VERSION, &minor));
  SBMC_CUBLAS_CHECK(cublasGetProperty(PATCH_LEVEL, &patch));
  info.cublas_version = 10000 * major + 100 * minor + patch;
  return info;
}

}  // namespace sbmc
