# GPU code (phase 08), built only with SBMC_ENABLE_CUDA.
#
# sbmc_gpu (alias sbmc::gpu): the base of the GPU variants. check.hpp and check.cpp, the error
# checks SBMC_CUDA_CHECK, SBMC_CUBLAS_CHECK, SBMC_CUSPARSE_CHECK and SBMC_CUDA_CHECK_LAUNCH, which
# throw sbmc::GpuError; resources.hpp, the RAII owners (DeviceBuffer, PinnedBuffer, Stream, Event,
# the handles of cuBLAS, cuBLASLt and cuSPARSE), the copies and EventTimer; gpu_info.cpp, the
# functions of sbmc/gpu_info.hpp; gpu_sampler.hpp and gpu_sampler.cpp, the telemetry of
# nvidia-smi (host code, Linux). Its internal headers are included as "gpu/<name>" (include
# folder src/). It propagates sbmc::cuda_rpath and the CUDA libraries, so every executable that
# links it finds them through RPATH.
#
# sbmc_gpu_bench: the kernels of the microbenchmarks of sbmc_bench (bench/), compiled for the
# architectures of the preset.

find_package(Threads REQUIRED)

add_library(sbmc_gpu STATIC check.cpp gpu_info.cpp gpu_sampler.cpp)
add_library(sbmc::gpu ALIAS sbmc_gpu)
target_include_directories(sbmc_gpu PUBLIC "${PROJECT_SOURCE_DIR}/src")
target_link_libraries(sbmc_gpu
  PUBLIC sbmc::headers sbmc::cuda_rpath CUDA::cudart CUDA::cublas CUDA::cublasLt CUDA::cusparse
         Threads::Threads
  PRIVATE sbmc::flags)

add_library(sbmc_gpu_bench STATIC bench/bandwidth.cu bench/compute.cu bench/launch.cu)
target_link_libraries(sbmc_gpu_bench PUBLIC sbmc::gpu PRIVATE sbmc::flags)
