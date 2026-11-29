# GPU code (phase 08), built only with SBMC_ENABLE_CUDA.
#
# sbmc_gpu (alias sbmc::gpu): the base of the GPU variants and, from phase 09, the variants
# themselves. check.hpp and check.cpp, the error checks SBMC_CUDA_CHECK, SBMC_CUBLAS_CHECK,
# SBMC_CUSPARSE_CHECK and SBMC_CUDA_CHECK_LAUNCH, which throw sbmc::GpuError; resources.hpp, the
# RAII owners (DeviceBuffer, PinnedBuffer, Stream, Event, the handles of cuBLAS, cuBLASLt and
# cuSPARSE), the copies and EventTimer; gpu_info.cpp, the functions of sbmc/gpu_info.hpp;
# gpu_sampler.hpp and gpu_sampler.cpp, the telemetry of nvidia-smi (host code, Linux). Phase 09:
# G1, dSB in FP32 with the SGEMM of cuBLAS (run_sb_gpu_fp32 of sbmc/sb_gpu.hpp): sb_fp32.hpp, the
# parts of the engine used by the tests and the declarations of its kernels; sb_fp32.cu, the
# kernels (initial state, update with the energy per replica, balance, copy of the best signs);
# sb_fp32_host.cpp, the host side (preconditions, J in panels, field_fp32, the loop of the steps,
# the final check with OpenMP, which is why sbmc_gpu links sbmc::core and OpenMP::OpenMP_CXX). Its
# internal headers are included as "gpu/<name>" (include folder src/). It propagates
# sbmc::cuda_rpath and the CUDA libraries, so every executable that links it finds them through
# RPATH.
#
# sbmc_gpu_bench: the kernels of the microbenchmarks of sbmc_bench (bench/), compiled for the
# architectures of the preset; from phase 08, part 3, also the layout benchmark (bench/layout.hpp):
# its kernels (layout_kernels.cu), its cuBLAS, cuBLASLt and cuSPARSE products
# (layout_products.cpp) and its host references (layout_host.cpp), shared by sbmc_bench layout and
# test_gpu_layout. Unchanged in phase 09: the variants live in sbmc_gpu, the benchmarks here.

find_package(Threads REQUIRED)

add_library(sbmc_gpu STATIC check.cpp gpu_info.cpp gpu_sampler.cpp sb_fp32.cu sb_fp32_host.cpp)
add_library(sbmc::gpu ALIAS sbmc_gpu)
target_include_directories(sbmc_gpu PUBLIC "${PROJECT_SOURCE_DIR}/src")
target_link_libraries(sbmc_gpu
  PUBLIC sbmc::headers sbmc::core sbmc::cuda_rpath CUDA::cudart CUDA::cublas CUDA::cublasLt
         CUDA::cusparse Threads::Threads
  PRIVATE sbmc::flags OpenMP::OpenMP_CXX)

add_library(sbmc_gpu_bench STATIC bench/bandwidth.cu bench/compute.cu bench/launch.cu
                                  bench/layout_kernels.cu bench/layout_products.cpp
                                  bench/layout_host.cpp)
target_link_libraries(sbmc_gpu_bench PUBLIC sbmc::gpu PRIVATE sbmc::flags)
