// The GPUs of the machine (phase 08): count and properties of a device, as reported by the CUDA
// runtime and cuBLAS. No CUDA type: the header is usable by C++ code that does not include CUDA
// headers. Implemented in sbmc_gpu (src/gpu/gpu_info.cpp), built only with SBMC_ENABLE_CUDA.
#pragma once

#include <cstdint>
#include <string>

namespace sbmc {

// Properties of one device, with the attributes printed by the smoke test smoke_simt.
struct DeviceInfo {
  int index = 0;
  std::string name;  // cudaDeviceProp::name
  int cc_major = 0;  // compute capability
  int cc_minor = 0;
  int sm_count = 0;                       // cudaDevAttrMultiProcessorCount
  std::int64_t l2_bytes = 0;              // cudaDevAttrL2CacheSize
  std::uint64_t global_memory_bytes = 0;  // cudaDeviceProp::totalGlobalMem
  int memory_bus_bits = 0;                // cudaDevAttrGlobalMemoryBusWidth
  int memory_clock_khz = 0;               // cudaDevAttrMemoryClockRate
  int sm_clock_khz = 0;                   // cudaDevAttrClockRate (not the clock while running)
  std::string pci_bus_id;                 // cudaDeviceGetPCIBusId
  int driver_version = 0;                 // cudaDriverGetVersion: 1000 * major + 10 * minor
  int runtime_version = 0;                // cudaRuntimeGetVersion: 1000 * major + 10 * minor
  int cublas_version = 0;  // 10000 * major + 100 * minor + patch of the loaded cuBLAS
};

// Number of CUDA devices; 0 without a device or without a usable driver (never throws).
int gpu_device_count() noexcept;

// Properties of device `device`; GpuError for an invalid index or a failed query.
DeviceInfo gpu_device_info(int device);

}  // namespace sbmc
