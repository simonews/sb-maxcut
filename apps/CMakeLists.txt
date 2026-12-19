# Applications, executables in <build>/apps/. Phase 04: sbmc_run, which runs a solver of the
# project on one instance and writes one CSV row per repetition (since phase 07 results schema 2,
# sbmc/results.hpp). Phase 05: sbmc_bruteforce, which runs the exact enumeration C3
# (sbmc/bruteforce.hpp) on one instance and writes one line on stdout, without CSV and without the
# build information. Phase 07: sbmc_spectrum, which estimates the extremes of the spectrum of J of
# one instance (sbmc/spectrum.hpp) and writes them, with the automatic dt and c0, as one line on
# stdout, like sbmc_bruteforce. Phase 07, part 4: on Windows sbmc_run adds win_platform.cpp, the
# only file with Windows API (--affinity, --print-topology and the columns of the process
# environment); cpu_topology.hpp holds the rules of the masks, the same on every platform. Part
# 4b: on Windows the three applications get the runtime DLLs of the toolchain next to them
# (cmake/SbmcWindowsRuntime.cmake), since they are linked dynamically. Phase 08: sbmc_bench, the
# microbenchmarks of the GPU, with CUDA only (apps/sbmc_bench.cpp). Phase 21 (V1): sbmc_trajectory,
# the trajectories of C0 or C1 (positions of a few spins, cut of every step, histogram of the
# positions) as CSV files for the plots of the demonstration, on the CPU in every preset.

# CLI11 (third_party/CLI11, single header): command line parsing, for the applications only. The
# public headers of the project never include it.
add_library(sbmc_cli11 INTERFACE)
add_library(sbmc::cli11 ALIAS sbmc_cli11)
target_include_directories(sbmc_cli11 SYSTEM INTERFACE "${PROJECT_SOURCE_DIR}/third_party")

# Build information of the results rows (git hash, uncommitted changes, compiler, build type):
# cmake/sbmc_build_info.cmake writes <build>/generated/sbmc/build_info.hpp at every build, from
# this target, which is always out of date. The header is rewritten only when its content
# changes, and it is declared as a byproduct, so that Ninja recompiles its includers only then.
find_package(Git QUIET)
set(_sbmc_build_info_header "${PROJECT_BINARY_DIR}/generated/sbmc/build_info.hpp")
add_custom_target(sbmc_build_info
  COMMAND "${CMAKE_COMMAND}"
          "-DSBMC_SOURCE_DIR=${PROJECT_SOURCE_DIR}"
          "-DSBMC_OUTPUT=${_sbmc_build_info_header}"
          "-DSBMC_GIT=${GIT_EXECUTABLE}"
          "-DSBMC_COMPILER=${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}"
          "-DSBMC_BUILD_TYPE=$<CONFIG>"
          -P "${PROJECT_SOURCE_DIR}/cmake/sbmc_build_info.cmake"
  BYPRODUCTS "${_sbmc_build_info_header}"
  COMMENT "Checking the build information (git hash, uncommitted changes)"
  VERBATIM)

add_executable(sbmc_run sbmc_run.cpp)
if(WIN32)
  # win_platform.cpp calls OpenMP (omp_get_num_procs and the others of --print-topology).
  target_sources(sbmc_run PRIVATE win_platform.cpp)
  target_link_libraries(sbmc_run PRIVATE OpenMP::OpenMP_CXX)
endif()
set_target_properties(sbmc_run PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")
add_dependencies(sbmc_run sbmc_build_info)
target_include_directories(sbmc_run PRIVATE "${PROJECT_BINARY_DIR}/generated")
target_link_libraries(sbmc_run PRIVATE sbmc::flags sbmc::cpu sbmc::cli11)
target_compile_definitions(sbmc_run PRIVATE "SBMC_WITH_GPU=$<BOOL:${SBMC_ENABLE_CUDA}>")
if(SBMC_ENABLE_CUDA)
  target_link_libraries(sbmc_run PRIVATE sbmc::gpu sbmc::cuda_rpath)
endif()

add_executable(sbmc_bruteforce sbmc_bruteforce.cpp)
set_target_properties(sbmc_bruteforce PROPERTIES RUNTIME_OUTPUT_DIRECTORY
                                                 "${CMAKE_CURRENT_BINARY_DIR}")
target_link_libraries(sbmc_bruteforce PRIVATE sbmc::flags sbmc::cpu sbmc::cli11)

add_executable(sbmc_spectrum sbmc_spectrum.cpp)
set_target_properties(sbmc_spectrum PROPERTIES RUNTIME_OUTPUT_DIRECTORY
                                               "${CMAKE_CURRENT_BINARY_DIR}")
target_link_libraries(sbmc_spectrum PRIVATE sbmc::flags sbmc::core sbmc::cli11)

add_executable(sbmc_trajectory sbmc_trajectory.cpp)
set_target_properties(sbmc_trajectory PROPERTIES RUNTIME_OUTPUT_DIRECTORY
                                                 "${CMAKE_CURRENT_BINARY_DIR}")
target_link_libraries(sbmc_trajectory PRIVATE sbmc::flags sbmc::cpu sbmc::cli11)

# Phase 08: sbmc_bench, the microbenchmarks of the GPU (CUDA builds only): the kernels come from
# sbmc_gpu_bench (src/gpu/bench/), the base and the telemetry from sbmc::gpu, which also brings
# sbmc::cuda_rpath. The C++ compiler of the build information is completed with the version of
# nvcc.
if(SBMC_ENABLE_CUDA)
  add_executable(sbmc_bench sbmc_bench.cpp)
  set_target_properties(sbmc_bench PROPERTIES RUNTIME_OUTPUT_DIRECTORY
                                              "${CMAKE_CURRENT_BINARY_DIR}")
  add_dependencies(sbmc_bench sbmc_build_info)
  target_include_directories(sbmc_bench PRIVATE "${PROJECT_BINARY_DIR}/generated")
  target_compile_definitions(sbmc_bench
    PRIVATE "SBMC_CUDA_COMPILER_VERSION=\"${CMAKE_CUDA_COMPILER_VERSION}\"")
  target_link_libraries(sbmc_bench PRIVATE sbmc::flags sbmc_gpu_bench sbmc::gpu sbmc::core
                                           sbmc::cli11)
endif()

if(WIN32)
  foreach(_sbmc_app IN ITEMS sbmc_run sbmc_bruteforce sbmc_spectrum sbmc_trajectory)
    sbmc_copy_runtime_dlls(${_sbmc_app})
  endforeach()
endif()

if(SBMC_ENABLE_MPI)
  add_executable(sbmc_multi sbmc_multi.cpp)
  set_target_properties(sbmc_multi PROPERTIES RUNTIME_OUTPUT_DIRECTORY
                                              "${CMAKE_CURRENT_BINARY_DIR}")
  add_dependencies(sbmc_multi sbmc_build_info)
  target_include_directories(sbmc_multi PRIVATE "${PROJECT_BINARY_DIR}/generated")
  target_link_libraries(sbmc_multi PRIVATE sbmc::flags sbmc::multi sbmc::cli11 sbmc::cuda_rpath)
endif()
