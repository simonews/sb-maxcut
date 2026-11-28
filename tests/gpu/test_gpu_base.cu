// The base of the GPU code (phase 08): sbmc::GpuError from the four error-check macros of
// src/gpu/check.hpp, the RAII owners of src/gpu/resources.hpp, and sbmc/gpu_info.hpp.
//
// Checks, one line each, "<KEY>: PASS|FAIL (<detail>)":
// - ERROR_CUDA: SBMC_CUDA_CHECK(cudaSetDevice(gpu_device_count() + 10)) throws GpuError with
//   library "CUDA", code cudaErrorInvalidDevice, its name and message, the expression, file and
//   line of the check, and what() in the format "<file>:<line>: <library> error <code> (<name>:
//   <message>) in '<expression>'";
// - ERROR_LAUNCH: a launch with blockDim 2048; the error it leaves, read right after it with
//   cudaPeekAtLastError() (FAIL if cudaSuccess), is the expected one: SBMC_CUDA_CHECK_LAUNCH()
//   must throw with that code, cudaGetErrorName and cudaGetErrorString of it and expression
//   "cudaGetLastError()" (the code depends on the driver: cudaErrorInvalidConfiguration on some,
//   cudaErrorInvalidValue on the laptop of F08-R2); the detail reports the observed code;
// - ERROR_CUBLAS: the first of two calls that fails without the macro, cublasSetVector with
//   elemSize 0, then cublasSgemv with a null handle, is repeated inside SBMC_CUBLAS_CHECK: library
//   "cuBLAS", the status of the first call, its name and message (FAIL if neither fails);
// - ERROR_CUSPARSE: cusparseCreateDnVec with size -1: library "cuSPARSE",
//   CUSPARSE_STATUS_INVALID_VALUE;
// - RAII_TRAITS (compile time): the owners are move-only, nothrow to move and to destroy;
// - RAII_MOVE: construction and assignment by move of DeviceBuffer, PinnedBuffer, Stream, Event
//   and the handles; the moved-from owner is empty;
// - RAII_ZERO: DeviceBuffer and PinnedBuffer of size 0 hold a null pointer;
// - ROUND_TRIP_SYNC, ROUND_TRIP_ASYNC: 1 MiB to the device and back, synchronous, and
//   asynchronous on a Stream with page-locked buffers;
// - TIMER: EventTimer and elapsed_ms around a memset of 1 MiB give a time >= 0;
// - DEVICE_INFO: gpu_device_info(d) of every device against cudaGetDeviceProperties,
//   cudaDeviceGetAttribute, cudaDeviceGetPCIBusId, the driver, runtime and cuBLAS versions;
// - DEVICE_INFO_INVALID: gpu_device_info(gpu_device_count()) throws GpuError
//   (cudaErrorInvalidDevice).
// The last line is "GPU_BASE_VERDICT: PASS|FAIL|SKIP". Exit status: 0 passed, 1 failed, 77
// skipped (no CUDA device).
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cusparse.h>

#include <cstdint>
#include <cstdio>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include <sbmc/error.hpp>
#include <sbmc/gpu_info.hpp>

#include "gpu/check.hpp"
#include "gpu/resources.hpp"

namespace {

using sbmc::GpuError;
using sbmc::gpu::CublasHandle;
using sbmc::gpu::CublasLtHandle;
using sbmc::gpu::CusparseHandle;
using sbmc::gpu::DeviceBuffer;
using sbmc::gpu::Event;
using sbmc::gpu::EventTimer;
using sbmc::gpu::PinnedBuffer;
using sbmc::gpu::Stream;

int g_failures = 0;

void report(const char* key, bool ok, const std::string& detail = {}) {
  std::printf("%s: %s%s%s\n", key, ok ? "PASS" : "FAIL", detail.empty() ? "" : " (",
              detail.empty() ? "" : (detail + ")").c_str());
  if (!ok) {
    ++g_failures;
  }
}

template <class T>
constexpr bool kMoveOnly =
    !std::is_copy_constructible_v<T> && !std::is_copy_assignable_v<T> &&
    std::is_nothrow_move_constructible_v<T> && std::is_nothrow_move_assignable_v<T> &&
    std::is_nothrow_destructible_v<T>;

static_assert(kMoveOnly<DeviceBuffer<float>>);
static_assert(kMoveOnly<PinnedBuffer<float>>);
static_assert(kMoveOnly<Stream>);
static_assert(kMoveOnly<Event>);
static_assert(kMoveOnly<CublasHandle>);
static_assert(kMoveOnly<CublasLtHandle>);
static_assert(kMoveOnly<CusparseHandle>);

__global__ void nothing_kernel() {}

// As in src/gpu/check.cpp: the text of a name or message, "unknown" for a null pointer.
std::string or_unknown(const char* text) {
  return text != nullptr ? std::string(text) : std::string("unknown");
}

// Expected fields of a GpuError and the comparison with the caught one.
struct Expected {
  std::string library;
  int code;
  std::string name;
  std::string message;
  std::string expression;
  int line;
};

std::string compare(const GpuError& error, const Expected& expected) {
  std::string problems;
  const auto field = [&](const char* what, const std::string& got, const std::string& want) {
    if (got != want) {
      problems += std::string(problems.empty() ? "" : "; ") + what + " '" + got + "' instead of '" +
                  want + "'";
    }
  };
  field("library", error.library(), expected.library);
  field("code", std::to_string(error.code()), std::to_string(expected.code));
  field("name", error.name(), expected.name);
  field("message", error.message(), expected.message);
  field("expression", error.expression(), expected.expression);
  field("file", error.file(), __FILE__);
  field("line", std::to_string(error.line()), std::to_string(expected.line));
  const std::string what = std::string(__FILE__) + ":" + std::to_string(expected.line) + ": " +
                           expected.library + " error " + std::to_string(expected.code) + " (" +
                           expected.name + ": " + expected.message + ") in '" +
                           expected.expression + "'";
  field("what", error.what(), what);
  return problems;
}

void check_cuda_error() {
  const int line = __LINE__ + 2;
  try {
    SBMC_CUDA_CHECK(cudaSetDevice(sbmc::gpu_device_count() + 10));
    report("ERROR_CUDA", false, "no exception");
  } catch (const GpuError& error) {
    const std::string problems =
        compare(error, {"CUDA", static_cast<int>(cudaErrorInvalidDevice), "cudaErrorInvalidDevice",
                        cudaGetErrorString(cudaErrorInvalidDevice),
                        "cudaSetDevice(sbmc::gpu_device_count() + 10)", line});
    report("ERROR_CUDA", problems.empty(), problems.empty() ? error.what() : problems);
  }
  (void)cudaGetLastError();
  SBMC_CUDA_CHECK(cudaSetDevice(0));
}

void check_launch_error() {
  nothing_kernel<<<1, 2048>>>();
  const cudaError_t expected = cudaPeekAtLastError();
  if (expected == cudaSuccess) {
    report("ERROR_LAUNCH", false, "the launch with blockDim 2048 left no error");
    SBMC_CUDA_CHECK(cudaDeviceSynchronize());
    return;
  }
  const std::string observed = "observed " + or_unknown(cudaGetErrorName(expected)) + " (" +
                               std::to_string(static_cast<int>(expected)) + ")";
  const int line = __LINE__ + 2;
  try {
    SBMC_CUDA_CHECK_LAUNCH();
    report("ERROR_LAUNCH", false, observed + "; no exception");
  } catch (const GpuError& error) {
    const std::string problems =
        compare(error, {"CUDA", static_cast<int>(expected), or_unknown(cudaGetErrorName(expected)),
                        or_unknown(cudaGetErrorString(expected)), "cudaGetLastError()", line});
    report("ERROR_LAUNCH", problems.empty(),
           observed + "; " + (problems.empty() ? error.what() : problems));
  }
  SBMC_CUDA_CHECK(cudaDeviceSynchronize());
}

// The fields expected from SBMC_CUBLAS_CHECK for a status observed without the macro.
Expected cublas_expected(cublasStatus_t status, const char* expression, int line) {
  return {"cuBLAS",
          static_cast<int>(status),
          or_unknown(cublasGetStatusName(status)),
          or_unknown(cublasGetStatusString(status)),
          expression,
          line};
}

std::string cublas_observed(const char* expression, cublasStatus_t status) {
  return "observed " + or_unknown(cublasGetStatusName(status)) + " (" +
         std::to_string(static_cast<int>(status)) + ") from " + expression;
}

void check_cublas_error() {
  const float value = 1.0f;
  const float* const host = &value;
  const DeviceBuffer<float> buffer(1);
  float* const device = buffer.data();
  const cublasStatus_t set_status = cublasSetVector(1, 0, host, 1, device, 1);
  if (set_status != CUBLAS_STATUS_SUCCESS) {
    const char* const expression = "cublasSetVector(1, 0, host, 1, device, 1)";
    const std::string observed = cublas_observed(expression, set_status);
    const int line = __LINE__ + 2;
    try {
      SBMC_CUBLAS_CHECK(cublasSetVector(1, 0, host, 1, device, 1));
      report("ERROR_CUBLAS", false, observed + "; no exception from the macro");
    } catch (const GpuError& error) {
      const std::string problems = compare(error, cublas_expected(set_status, expression, line));
      report("ERROR_CUBLAS", problems.empty(),
             observed + "; " + (problems.empty() ? error.what() : problems));
    }
    return;
  }
  const cublasHandle_t h = nullptr;  // no handle
  const float alpha = 1.0f;
  const float beta = 0.0f;
  float* const x = device;
  const cublasStatus_t gemv_status =
      cublasSgemv(h, CUBLAS_OP_N, 1, 1, &alpha, x, 1, x, 1, &beta, x, 1);
  if (gemv_status != CUBLAS_STATUS_SUCCESS) {
    const char* const expression =
        "cublasSgemv(h, CUBLAS_OP_N, 1, 1, &alpha, x, 1, x, 1, &beta, x, 1)";
    const std::string observed = cublas_observed(expression, gemv_status);
    const int line = __LINE__ + 2;
    try {
      SBMC_CUBLAS_CHECK(cublasSgemv(h, CUBLAS_OP_N, 1, 1, &alpha, x, 1, x, 1, &beta, x, 1));
      report("ERROR_CUBLAS", false, observed + "; no exception from the macro");
    } catch (const GpuError& error) {
      const std::string problems = compare(error, cublas_expected(gemv_status, expression, line));
      report("ERROR_CUBLAS", problems.empty(),
             observed + "; " + (problems.empty() ? error.what() : problems));
    }
    return;
  }
  report("ERROR_CUBLAS", false,
         "neither cublasSetVector with elemSize 0 nor cublasSgemv with a null handle failed");
}

void check_cusparse_error() {
  cusparseDnVecDescr_t vector = nullptr;
  const int line = __LINE__ + 2;
  try {
    SBMC_CUSPARSE_CHECK(cusparseCreateDnVec(&vector, -1, nullptr, CUDA_R_32F));
    report("ERROR_CUSPARSE", false, "no exception");
    (void)cusparseDestroyDnVec(vector);
  } catch (const GpuError& error) {
    const std::string problems =
        compare(error, {"cuSPARSE", static_cast<int>(CUSPARSE_STATUS_INVALID_VALUE),
                        "CUSPARSE_STATUS_INVALID_VALUE",
                        cusparseGetErrorString(CUSPARSE_STATUS_INVALID_VALUE),
                        "cusparseCreateDnVec(&vector, -1, nullptr, CUDA_R_32F)", line});
    report("ERROR_CUSPARSE", problems.empty(), problems.empty() ? error.what() : problems);
  }
}

void check_moves() {
  std::string problems;
  const auto expect = [&](bool ok, const char* what) {
    if (!ok) {
      problems += std::string(problems.empty() ? "" : "; ") + what;
    }
  };
  DeviceBuffer<float> device(16);
  float* const device_pointer = device.data();
  DeviceBuffer<float> moved_device(std::move(device));
  expect(device.data() == nullptr && device.size() == 0, "DeviceBuffer moved-from not empty");
  expect(moved_device.data() == device_pointer && moved_device.size() == 16,
         "DeviceBuffer move construction");
  DeviceBuffer<float> assigned_device(4);
  assigned_device = std::move(moved_device);
  expect(assigned_device.data() == device_pointer && assigned_device.size() == 16 &&
             moved_device.data() == nullptr,
         "DeviceBuffer move assignment");

  PinnedBuffer<int> pinned(8);
  int* const pinned_pointer = pinned.data();
  PinnedBuffer<int> moved_pinned(std::move(pinned));
  expect(
      pinned.data() == nullptr && moved_pinned.data() == pinned_pointer && moved_pinned.size() == 8,
      "PinnedBuffer move construction");
  PinnedBuffer<int> assigned_pinned;
  assigned_pinned = std::move(moved_pinned);
  expect(assigned_pinned.data() == pinned_pointer && moved_pinned.data() == nullptr,
         "PinnedBuffer move assignment");

  Stream stream;
  const cudaStream_t raw_stream = stream.get();
  Stream moved_stream(std::move(stream));
  expect(!stream && moved_stream.get() == raw_stream && raw_stream != nullptr, "Stream move");
  Event event;
  const cudaEvent_t raw_event = event.get();
  Event assigned_event;
  assigned_event = std::move(event);
  expect(!event && assigned_event.get() == raw_event, "Event move assignment");
  CublasHandle cublas;
  CublasHandle moved_cublas(std::move(cublas));
  expect(!cublas && static_cast<bool>(moved_cublas), "CublasHandle move");
  CublasLtHandle cublas_lt;
  CublasLtHandle moved_cublas_lt(std::move(cublas_lt));
  expect(!cublas_lt && static_cast<bool>(moved_cublas_lt), "CublasLtHandle move");
  CusparseHandle cusparse;
  CusparseHandle moved_cusparse(std::move(cusparse));
  expect(!cusparse && static_cast<bool>(moved_cusparse), "CusparseHandle move");
  report("RAII_MOVE", problems.empty(), problems);
}

void check_zero_sizes() {
  const DeviceBuffer<double> device(0);
  const PinnedBuffer<double> pinned(0);
  const DeviceBuffer<double> empty_device;
  report("RAII_ZERO", device.data() == nullptr && device.size() == 0 && device.empty() &&
                          pinned.data() == nullptr && pinned.size() == 0 &&
                          empty_device.data() == nullptr);
}

void check_round_trips() {
  constexpr std::size_t kWords = (std::size_t{1} << 20) / sizeof(std::uint32_t);
  std::vector<std::uint32_t> source(kWords);
  for (std::size_t j = 0; j < kWords; ++j) {
    source[j] = static_cast<std::uint32_t>(j * 2654435761u);
  }
  std::vector<std::uint32_t> back(kWords, 0);
  const DeviceBuffer<std::uint32_t> device(kWords);
  sbmc::gpu::copy_to_device(device, std::span<const std::uint32_t>(source));
  sbmc::gpu::copy_to_host(std::span<std::uint32_t>(back), device);
  report("ROUND_TRIP_SYNC", back == source, "1 MiB");

  const Stream stream;
  PinnedBuffer<std::uint32_t> pinned_source(kWords);
  PinnedBuffer<std::uint32_t> pinned_back(kWords);
  for (std::size_t j = 0; j < kWords; ++j) {
    pinned_source.data()[j] = source[j] ^ 0xa5a5a5a5u;
    pinned_back.data()[j] = 0;
  }
  const DeviceBuffer<std::uint32_t> device_async(kWords);
  sbmc::gpu::copy_to_device_async(device_async,
                                  std::span<const std::uint32_t>(pinned_source.span()), stream);
  sbmc::gpu::copy_to_host_async(pinned_back.span(), device_async, stream);
  SBMC_CUDA_CHECK(cudaStreamSynchronize(stream.get()));
  bool equal = true;
  for (std::size_t j = 0; j < kWords; ++j) {
    equal = equal && pinned_back.data()[j] == pinned_source.data()[j];
  }
  report("ROUND_TRIP_ASYNC", equal, "1 MiB, page-locked, on a stream");

  EventTimer timer;
  timer.start(stream.get());
  SBMC_CUDA_CHECK(cudaMemsetAsync(device_async.data(), 0, device_async.bytes(), stream.get()));
  timer.stop(stream.get());
  const double timer_ms = timer.elapsed_ms();
  const Event start;
  const Event stop;
  SBMC_CUDA_CHECK(cudaEventRecord(start.get(), stream.get()));
  SBMC_CUDA_CHECK(cudaMemsetAsync(device_async.data(), 1, device_async.bytes(), stream.get()));
  SBMC_CUDA_CHECK(cudaEventRecord(stop.get(), stream.get()));
  const double events_ms = sbmc::gpu::elapsed_ms(start, stop);
  report("TIMER", timer_ms >= 0.0 && events_ms >= 0.0,
         "EventTimer " + std::to_string(timer_ms) + " ms, elapsed_ms " + std::to_string(events_ms) +
             " ms");
}

void check_device_info() {
  const int count = sbmc::gpu_device_count();
  std::string problems;
  for (int d = 0; d < count; ++d) {
    const sbmc::DeviceInfo info = sbmc::gpu_device_info(d);
    cudaDeviceProp prop{};
    SBMC_CUDA_CHECK(cudaGetDeviceProperties(&prop, d));
    const auto attribute = [d](cudaDeviceAttr which) {
      int value = 0;
      SBMC_CUDA_CHECK(cudaDeviceGetAttribute(&value, which, d));
      return value;
    };
    char bus_id[64] = {};
    SBMC_CUDA_CHECK(cudaDeviceGetPCIBusId(bus_id, static_cast<int>(sizeof(bus_id)), d));
    int driver = 0;
    int runtime = 0;
    SBMC_CUDA_CHECK(cudaDriverGetVersion(&driver));
    SBMC_CUDA_CHECK(cudaRuntimeGetVersion(&runtime));
    int major = 0;
    int minor = 0;
    int patch = 0;
    SBMC_CUBLAS_CHECK(cublasGetProperty(MAJOR_VERSION, &major));
    SBMC_CUBLAS_CHECK(cublasGetProperty(MINOR_VERSION, &minor));
    SBMC_CUBLAS_CHECK(cublasGetProperty(PATCH_LEVEL, &patch));
    const bool equal =
        info.index == d && info.name == prop.name && info.cc_major == prop.major &&
        info.cc_minor == prop.minor && info.sm_count == attribute(cudaDevAttrMultiProcessorCount) &&
        info.l2_bytes == attribute(cudaDevAttrL2CacheSize) &&
        info.global_memory_bytes == prop.totalGlobalMem &&
        info.memory_bus_bits == attribute(cudaDevAttrGlobalMemoryBusWidth) &&
        info.memory_clock_khz == attribute(cudaDevAttrMemoryClockRate) &&
        info.sm_clock_khz == attribute(cudaDevAttrClockRate) && info.pci_bus_id == bus_id &&
        info.driver_version == driver && info.runtime_version == runtime &&
        info.cublas_version == 10000 * major + 100 * minor + patch;
    if (!equal) {
      problems += "device " + std::to_string(d) + " differs; ";
    }
    std::printf(
        "device%d: %s, cc %d.%d, %d SMs, L2 %lld bytes, %llu bytes, bus %d bits, memory "
        "%d kHz, SM %d kHz, %s, driver %d, runtime %d, cuBLAS %d\n",
        d, info.name.c_str(), info.cc_major, info.cc_minor, info.sm_count,
        static_cast<long long>(info.l2_bytes),
        static_cast<unsigned long long>(info.global_memory_bytes), info.memory_bus_bits,
        info.memory_clock_khz, info.sm_clock_khz, info.pci_bus_id.c_str(), info.driver_version,
        info.runtime_version, info.cublas_version);
  }
  report("DEVICE_INFO", problems.empty() && count > 0,
         problems.empty() ? std::to_string(count) + " device(s)" : problems);

  try {
    (void)sbmc::gpu_device_info(count);
    report("DEVICE_INFO_INVALID", false, "no exception");
  } catch (const GpuError& error) {
    report("DEVICE_INFO_INVALID",
           error.library() == "CUDA" && error.code() == static_cast<int>(cudaErrorInvalidDevice),
           error.what());
  }
  (void)cudaGetLastError();
}

}  // namespace

int main() {
  if (sbmc::gpu_device_count() == 0) {
    std::printf("skip_reason: no CUDA device (or no usable driver)\n");
    std::printf("GPU_BASE_VERDICT: SKIP\n");
    return 77;
  }
  report("RAII_TRAITS", true, "checked at compile time");
  try {
    SBMC_CUDA_CHECK(cudaSetDevice(0));
    check_cuda_error();
    check_launch_error();
    check_cublas_error();
    check_cusparse_error();
    check_moves();
    check_zero_sizes();
    check_round_trips();
    check_device_info();
  } catch (const std::exception& error) {
    report("UNEXPECTED_EXCEPTION", false, error.what());
  }
  std::printf("GPU_BASE_VERDICT: %s\n", g_failures == 0 ? "PASS" : "FAIL");
  return g_failures == 0 ? 0 : 1;
}
