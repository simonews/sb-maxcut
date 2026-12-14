// RAII owners of the GPU resources (phase 08), move-only: DeviceBuffer<T> (cudaMalloc),
// PinnedBuffer<T> (cudaMallocHost), Stream (non-blocking), Event, CublasHandle, CublasLtHandle,
// CusparseHandle; the copies between host and device, synchronous and asynchronous on a stream;
// EventTimer, the milliseconds between two events.
//
// Acquisition errors throw sbmc::GpuError (src/gpu/check.hpp); a size whose bytes overflow
// std::size_t throws sbmc::InvalidArgument. Destructors and reset() are noexcept: an error of the
// release is ignored, without output, and the error state of the runtime it may leave
// (cudaGetLastError) is cleared, so that it is not reported by a later check.
//
// Internal header of sbmc_gpu (CUDA types), usable from .cpp and .cu files.
#pragma once

#include <cublasLt.h>
#include <cublas_v2.h>
#include <cuda_runtime_api.h>
#include <cusparse.h>

#include <cstddef>
#include <exception>
#include <limits>
#include <span>
#include <string>
#include <utility>

#include <sbmc/error.hpp>

#include "gpu/check.hpp"

namespace sbmc::gpu {

// Owner of a library descriptor released by Destroy.
template <class Handle, auto Destroy>
class Descriptor {
 public:
  Descriptor() noexcept = default;
  ~Descriptor() { reset(); }
  Descriptor(const Descriptor&) = delete;
  Descriptor& operator=(const Descriptor&) = delete;
  Descriptor(Descriptor&& other) noexcept : handle_(std::exchange(other.handle_, Handle{})) {}
  Descriptor& operator=(Descriptor&& other) noexcept {
    if (this != &other) {
      reset();
      handle_ = std::exchange(other.handle_, Handle{});
    }
    return *this;
  }
  void reset() noexcept {
    if (handle_ != Handle{}) {
      (void)Destroy(handle_);
    }
    handle_ = Handle{};
  }
  Handle get() const noexcept { return handle_; }
  Handle* out() noexcept {
    reset();
    return &handle_;
  }

 private:
  Handle handle_{};
};

namespace detail {

// Bytes of `count` elements of `element_size` bytes; InvalidArgument on overflow.
inline std::size_t checked_bytes(std::size_t count, std::size_t element_size, const char* what) {
  if (element_size != 0 && count > std::numeric_limits<std::size_t>::max() / element_size) {
    throw InvalidArgument(std::string(what) + ": " + std::to_string(count) +
                          " elements overflow std::size_t bytes");
  }
  return count * element_size;
}

// Clears the error state left by a failed release.
inline void forget_release_error(cudaError_t status) noexcept {
  if (status != cudaSuccess) {
    (void)cudaGetLastError();
  }
}

}  // namespace detail

// A single capture per engine call. End even an invalidated capture on its original
// thread. Keep any returned graph owned until unwinding, including on an enqueue error.
class RunGraph {
 public:
  RunGraph() = default;
  RunGraph(const RunGraph&) = delete;
  RunGraph& operator=(const RunGraph&) = delete;
  ~RunGraph() {
    if (exec_ != nullptr) {
      detail::forget_release_error(cudaGraphExecDestroy(exec_));
    }
    if (graph_ != nullptr) {
      detail::forget_release_error(cudaGraphDestroy(graph_));
    }
  }

  template <class Enqueue>
  std::size_t capture(cudaStream_t stream, const char* product, const Enqueue& enqueue) {
    try {
      SBMC_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
      try {
        enqueue();
      } catch (...) {
        detail::forget_release_error(cudaStreamEndCapture(stream, &graph_));
        throw;
      }
      SBMC_CUDA_CHECK(cudaStreamEndCapture(stream, &graph_));
      std::size_t count = 0;
      SBMC_CUDA_CHECK(cudaGraphGetNodes(graph_, nullptr, &count));
      SBMC_CUDA_CHECK(cudaGraphInstantiate(&exec_, graph_, 0));
      return count;
    } catch (const GpuError& e) {
      throw GpuError(e.library(), e.code(), e.name(), e.message(),
                     std::string(product) + ": " + e.expression(), e.file(), e.line());
    } catch (const std::exception& e) {
      throw GpuError("CUDA", cudaErrorUnknown, "cudaErrorUnknown", e.what(),
                     std::string(product) + ": graph capture", __FILE__, __LINE__);
    } catch (...) {
      throw GpuError("CUDA", cudaErrorUnknown, "cudaErrorUnknown", "unknown capture error",
                     std::string(product) + ": graph capture", __FILE__, __LINE__);
    }
  }

  void launch(cudaStream_t stream) const { SBMC_CUDA_CHECK(cudaGraphLaunch(exec_, stream)); }

 private:
  cudaGraph_t graph_ = nullptr;
  cudaGraphExec_t exec_ = nullptr;
};

// count elements of T in device memory; count 0: no allocation, data() == nullptr.
template <class T>
class DeviceBuffer {
 public:
  DeviceBuffer() noexcept = default;
  explicit DeviceBuffer(std::size_t count) {
    const std::size_t bytes = detail::checked_bytes(count, sizeof(T), "DeviceBuffer");
    if (bytes != 0) {
      void* raw = nullptr;
      SBMC_CUDA_CHECK(cudaMalloc(&raw, bytes));
      data_ = static_cast<T*>(raw);
      size_ = count;
    }
  }
  ~DeviceBuffer() { reset(); }

  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;
  DeviceBuffer(DeviceBuffer&& other) noexcept
      : data_(std::exchange(other.data_, nullptr)), size_(std::exchange(other.size_, 0)) {}
  DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
    if (this != &other) {
      reset();
      data_ = std::exchange(other.data_, nullptr);
      size_ = std::exchange(other.size_, 0);
    }
    return *this;
  }

  void reset() noexcept {
    if (data_ != nullptr) {
      detail::forget_release_error(cudaFree(data_));
    }
    data_ = nullptr;
    size_ = 0;
  }

  T* data() const noexcept { return data_; }
  std::size_t size() const noexcept { return size_; }
  std::size_t bytes() const noexcept { return size_ * sizeof(T); }
  bool empty() const noexcept { return size_ == 0; }

 private:
  T* data_ = nullptr;
  std::size_t size_ = 0;
};

// count elements of T in page-locked host memory; count 0: data() == nullptr.
template <class T>
class PinnedBuffer {
 public:
  PinnedBuffer() noexcept = default;
  explicit PinnedBuffer(std::size_t count) {
    const std::size_t bytes = detail::checked_bytes(count, sizeof(T), "PinnedBuffer");
    if (bytes != 0) {
      void* raw = nullptr;
      SBMC_CUDA_CHECK(cudaMallocHost(&raw, bytes));
      data_ = static_cast<T*>(raw);
      size_ = count;
    }
  }
  ~PinnedBuffer() { reset(); }

  PinnedBuffer(const PinnedBuffer&) = delete;
  PinnedBuffer& operator=(const PinnedBuffer&) = delete;
  PinnedBuffer(PinnedBuffer&& other) noexcept
      : data_(std::exchange(other.data_, nullptr)), size_(std::exchange(other.size_, 0)) {}
  PinnedBuffer& operator=(PinnedBuffer&& other) noexcept {
    if (this != &other) {
      reset();
      data_ = std::exchange(other.data_, nullptr);
      size_ = std::exchange(other.size_, 0);
    }
    return *this;
  }

  void reset() noexcept {
    if (data_ != nullptr) {
      detail::forget_release_error(cudaFreeHost(data_));
    }
    data_ = nullptr;
    size_ = 0;
  }

  T* data() const noexcept { return data_; }
  std::size_t size() const noexcept { return size_; }
  std::size_t bytes() const noexcept { return size_ * sizeof(T); }
  std::span<T> span() const noexcept { return {data_, size_}; }

 private:
  T* data_ = nullptr;
  std::size_t size_ = 0;
};

// Owner of a CUDA handle: Traits gives the handle type, create() and destroy().
template <class Traits>
class UniqueHandle {
 public:
  using Handle = typename Traits::Handle;

  UniqueHandle() : handle_(Traits::create()) {}
  ~UniqueHandle() { reset(); }

  UniqueHandle(const UniqueHandle&) = delete;
  UniqueHandle& operator=(const UniqueHandle&) = delete;
  UniqueHandle(UniqueHandle&& other) noexcept : handle_(std::exchange(other.handle_, Handle{})) {}
  UniqueHandle& operator=(UniqueHandle&& other) noexcept {
    if (this != &other) {
      reset();
      handle_ = std::exchange(other.handle_, Handle{});
    }
    return *this;
  }

  void reset() noexcept {
    if (handle_ != Handle{}) {
      Traits::destroy(handle_);
    }
    handle_ = Handle{};
  }

  Handle get() const noexcept { return handle_; }
  explicit operator bool() const noexcept { return handle_ != Handle{}; }

 private:
  Handle handle_{};
};

namespace detail {

struct StreamTraits {
  using Handle = cudaStream_t;
  static Handle create() {
    cudaStream_t stream = nullptr;
    SBMC_CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    return stream;
  }
  static void destroy(Handle stream) noexcept { forget_release_error(cudaStreamDestroy(stream)); }
};

struct EventTraits {
  using Handle = cudaEvent_t;
  static Handle create() {
    cudaEvent_t event = nullptr;
    SBMC_CUDA_CHECK(cudaEventCreate(&event));
    return event;
  }
  static void destroy(Handle event) noexcept { forget_release_error(cudaEventDestroy(event)); }
};

struct DependencyTraits : EventTraits {
  static Handle create() {
    cudaEvent_t event = nullptr;
    SBMC_CUDA_CHECK(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
    return event;
  }
};

struct CublasTraits {
  using Handle = cublasHandle_t;
  static Handle create() {
    cublasHandle_t handle = nullptr;
    SBMC_CUBLAS_CHECK(cublasCreate(&handle));
    return handle;
  }
  static void destroy(Handle handle) noexcept { (void)cublasDestroy(handle); }
};

struct CublasLtTraits {
  using Handle = cublasLtHandle_t;
  static Handle create() {
    cublasLtHandle_t handle = nullptr;
    SBMC_CUBLAS_CHECK(cublasLtCreate(&handle));
    return handle;
  }
  static void destroy(Handle handle) noexcept { (void)cublasLtDestroy(handle); }
};

struct CusparseTraits {
  using Handle = cusparseHandle_t;
  static Handle create() {
    cusparseHandle_t handle = nullptr;
    SBMC_CUSPARSE_CHECK(cusparseCreate(&handle));
    return handle;
  }
  static void destroy(Handle handle) noexcept { (void)cusparseDestroy(handle); }
};

}  // namespace detail

using Stream = UniqueHandle<detail::StreamTraits>;  // created with cudaStreamNonBlocking
using Event = UniqueHandle<detail::EventTraits>;    // with timing
using DependencyEvent = UniqueHandle<detail::DependencyTraits>;  // no timing
using CublasHandle = UniqueHandle<detail::CublasTraits>;
using CublasLtHandle = UniqueHandle<detail::CublasLtTraits>;
using CusparseHandle = UniqueHandle<detail::CusparseTraits>;

namespace detail {

template <class T>
void check_same_size(std::size_t a, std::size_t b, const char* what) {
  if (a != b) {
    throw InvalidArgument(std::string(what) + ": " + std::to_string(a) + " and " +
                          std::to_string(b) + " elements");
  }
}

}  // namespace detail

// Synchronous copies: the sizes must be equal (InvalidArgument otherwise).
template <class T>
void copy_to_device(const DeviceBuffer<T>& destination, std::span<const T> source) {
  detail::check_same_size<T>(destination.size(), source.size(), "copy_to_device");
  if (!source.empty()) {
    SBMC_CUDA_CHECK(
        cudaMemcpy(destination.data(), source.data(), source.size_bytes(), cudaMemcpyHostToDevice));
  }
}

template <class T>
void copy_to_host(std::span<T> destination, const DeviceBuffer<T>& source) {
  detail::check_same_size<T>(destination.size(), source.size(), "copy_to_host");
  if (!destination.empty()) {
    SBMC_CUDA_CHECK(cudaMemcpy(destination.data(), source.data(), destination.size_bytes(),
                               cudaMemcpyDeviceToHost));
  }
}

// Asynchronous copies on `stream`: the host memory must stay valid until the stream reaches them
// (page-locked memory for a truly asynchronous copy).
template <class T>
void copy_to_device_async(const DeviceBuffer<T>& destination, std::span<const T> source,
                          const Stream& stream) {
  detail::check_same_size<T>(destination.size(), source.size(), "copy_to_device_async");
  if (!source.empty()) {
    SBMC_CUDA_CHECK(cudaMemcpyAsync(destination.data(), source.data(), source.size_bytes(),
                                    cudaMemcpyHostToDevice, stream.get()));
  }
}

template <class T>
void copy_to_host_async(std::span<T> destination, const DeviceBuffer<T>& source,
                        const Stream& stream) {
  detail::check_same_size<T>(destination.size(), source.size(), "copy_to_host_async");
  if (!destination.empty()) {
    SBMC_CUDA_CHECK(cudaMemcpyAsync(destination.data(), source.data(), destination.size_bytes(),
                                    cudaMemcpyDeviceToHost, stream.get()));
  }
}

// Milliseconds between two recorded events; waits for `stop`.
inline double elapsed_ms(const Event& start, const Event& stop) {
  SBMC_CUDA_CHECK(cudaEventSynchronize(stop.get()));
  float milliseconds = 0.0f;
  SBMC_CUDA_CHECK(cudaEventElapsedTime(&milliseconds, start.get(), stop.get()));
  return static_cast<double>(milliseconds);
}

// Two events around work on a stream: start(stream), the work, stop(stream), elapsed_ms().
class EventTimer {
 public:
  void start(cudaStream_t stream) { SBMC_CUDA_CHECK(cudaEventRecord(start_.get(), stream)); }
  void stop(cudaStream_t stream) { SBMC_CUDA_CHECK(cudaEventRecord(stop_.get(), stream)); }
  double elapsed_ms() const { return gpu::elapsed_ms(start_, stop_); }

 private:
  Event start_;
  Event stop_;
};

}  // namespace sbmc::gpu
