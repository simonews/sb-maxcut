cmake_minimum_required(VERSION 3.28)

project(sbmc VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(SBMC_ENABLE_CUDA "Build the CUDA components (requires a CUDA toolkit)" OFF)
option(SBMC_ENABLE_TILE
       "Build the CUDA Tile C++ components (CUDA >= 13.3, sm_89 only; needs SBMC_ENABLE_CUDA)" ON)
option(SBMC_ENABLE_MPI "MPI multi-GPU driver sbmc_multi (Open MPI; needs SBMC_ENABLE_CUDA)" OFF)
set(SBMC_MPIEXEC_PREFLAGS "--oversubscribe" CACHE STRING "Flags passed before MPI test programs")
option(SBMC_ENABLE_NCCL
       "NCCL exchange of M2 (nvidia-nccl-cu13 from PyPI; needs SBMC_ENABLE_MPI)" OFF)
set(SBMC_NCCL_ROOT "" CACHE PATH "NCCL prefix (empty: sibling nccl of CUDAToolkit_ROOT)")
option(SBMC_STRICT_FP "No FMA contraction on host and device (bit-for-bit equality builds)" OFF)

if(SBMC_ENABLE_MPI AND NOT SBMC_ENABLE_CUDA)
  message(FATAL_ERROR "SBMC_ENABLE_MPI=ON requires SBMC_ENABLE_CUDA=ON")
endif()
if(SBMC_ENABLE_NCCL AND NOT SBMC_ENABLE_MPI)
  message(FATAL_ERROR "SBMC_ENABLE_NCCL=ON requires SBMC_ENABLE_MPI=ON")
endif()

if(SBMC_ENABLE_CUDA)
  if(DEFINED CMAKE_CUDA_COMPILER AND IS_ABSOLUTE "${CMAKE_CUDA_COMPILER}"
     AND NOT EXISTS "${CMAKE_CUDA_COMPILER}")
    message(FATAL_ERROR
      "SBMC_ENABLE_CUDA=ON but CMAKE_CUDA_COMPILER does not exist: ${CMAKE_CUDA_COMPILER}\n"
      "Run scripts/setup_cuda_pypi.sh to install the pinned toolkit and regenerate "
      "CMakeUserPresets.json, then configure with the 'cuda' or 'cuda-strict' preset.")
  endif()
  include(CheckLanguage)
  check_language(CUDA)
  if(NOT CMAKE_CUDA_COMPILER)
    message(FATAL_ERROR
      "SBMC_ENABLE_CUDA=ON but no CUDA compiler was found.\n"
      "Run scripts/setup_cuda_pypi.sh to install the pinned toolkit from PyPI, then configure "
      "with the generated 'cuda' or 'cuda-strict' preset (or pass -DCMAKE_CUDA_COMPILER=...).")
  endif()

  set(CMAKE_CUDA_STANDARD 20)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
  set(CMAKE_CUDA_EXTENSIONS OFF)
  enable_language(CUDA)
  find_package(CUDAToolkit REQUIRED)

  # Every CUDA target links the shared runtime explicitly (CUDA::cudart): no implicit runtime,
  # so the static and the shared cudart are never mixed in one executable.
  set(CMAKE_CUDA_RUNTIME_LIBRARY None)

  if(SBMC_ENABLE_TILE AND CMAKE_CUDA_COMPILER_VERSION VERSION_LESS 13.3)
    message(FATAL_ERROR
      "SBMC_ENABLE_TILE=ON requires CUDA 13.3 or newer, found ${CMAKE_CUDA_COMPILER_VERSION}.\n"
      "Use the pinned toolkit (scripts/setup_cuda_pypi.sh) or configure with "
      "-DSBMC_ENABLE_TILE=OFF.")
  endif()
endif()

# Phase 13: the CUDA Tile kernels of G3 (target sbmc_gpu_tile of src/gpu/) are built, and
# SBMC_WITH_TILE is defined where needed, when Tile is enabled and sm_89 is among the CUDA
# architectures (89, 89-real or 89-virtual): the cuda and cuda-strict presets, not t4 and t4-strict.
set(SBMC_WITH_TILE OFF)
if(SBMC_ENABLE_CUDA AND SBMC_ENABLE_TILE)
  foreach(_sbmc_arch IN LISTS CMAKE_CUDA_ARCHITECTURES)
    if(_sbmc_arch MATCHES "^89(-real|-virtual)?$")
      set(SBMC_WITH_TILE ON)
    endif()
  endforeach()
endif()

find_package(OpenMP REQUIRED COMPONENTS CXX)

include(cmake/SbmcFlags.cmake)
if(WIN32)
  # Phase 07, part 4b: the runtime DLLs of the toolchain next to the executables started outside
  # ctest (sbmc_copy_runtime_dlls()).
  include(cmake/SbmcWindowsRuntime.cmake)
endif()

add_subdirectory(src/core)
add_subdirectory(src/cpu)
if(SBMC_ENABLE_CUDA)
  # Phase 08: the base of the GPU code (sbmc::gpu) and the kernels of sbmc_bench.
  add_subdirectory(src/gpu)
endif()
if(SBMC_ENABLE_MPI)
  set(MPI_CXX_SKIP_MPICXX TRUE)
  find_package(MPI 3.1 REQUIRED COMPONENTS CXX)
  if(SBMC_ENABLE_NCCL)
    set(_nccl_root "${SBMC_NCCL_ROOT}")
    if(NOT _nccl_root)
      if(NOT CUDAToolkit_ROOT)
        message(FATAL_ERROR "Set CUDAToolkit_ROOT or SBMC_NCCL_ROOT for NCCL")
      endif()
      set(_nccl_root "${CUDAToolkit_ROOT}/../nccl")
    endif()
    cmake_path(ABSOLUTE_PATH _nccl_root NORMALIZE)
    find_path(_nccl_include nccl.h PATHS "${_nccl_root}/include" NO_DEFAULT_PATH NO_CACHE)
    find_library(_nccl_lib NAMES nccl libnccl.so.2 PATHS "${_nccl_root}/lib"
                 NO_DEFAULT_PATH NO_CACHE)
    if(NOT _nccl_include OR NOT _nccl_lib)
      message(FATAL_ERROR "NCCL missing in ${_nccl_root}. Run scripts/setup_nccl_pypi.sh")
    endif()
    file(READ "${_nccl_include}/nccl.h" _nccl_header)
    set(_nccl_parts "")
    foreach(_part IN ITEMS MAJOR MINOR PATCH)
      if(NOT _nccl_header MATCHES "#[ \t]*define[ \t]+NCCL_${_part}[ \t]+([0-9]+)")
        message(FATAL_ERROR "Invalid NCCL header. Run scripts/setup_nccl_pypi.sh")
      endif()
      list(APPEND _nccl_parts "${CMAKE_MATCH_1}")
    endforeach()
    list(JOIN _nccl_parts "." _nccl_version)
    add_library(sbmc::nccl SHARED IMPORTED)
    set_target_properties(sbmc::nccl PROPERTIES IMPORTED_LOCATION "${_nccl_lib}")
    target_include_directories(sbmc::nccl SYSTEM INTERFACE "${_nccl_include}")
  endif()
  add_subdirectory(src/multi)
endif()
add_subdirectory(apps)

# Python interpreter of the Python tests (tests/python), chosen again at every configure:
# SBMC_PYTHON when set; otherwise the virtual environment of the project, .venv/bin/python
# (scripts/setup_python.sh); otherwise python3 from the PATH; otherwise none, and the Python
# tests exit with 77. Only SBMC_PYTHON is cached: a .venv created after the first configure is
# used by the next one.
set(SBMC_PYTHON "" CACHE FILEPATH
    "Python interpreter of the Python tests (empty: .venv/bin/python, then python3 from the PATH)")
set(_sbmc_python "")
set(_sbmc_python_origin "")
if(SBMC_PYTHON)
  set(_sbmc_python "${SBMC_PYTHON}")
  set(_sbmc_python_origin "SBMC_PYTHON")
elseif(EXISTS "${PROJECT_SOURCE_DIR}/.venv/bin/python")
  set(_sbmc_python "${PROJECT_SOURCE_DIR}/.venv/bin/python")
  set(_sbmc_python_origin ".venv")
else()
  find_program(_sbmc_python_in_path NAMES python3 NO_CACHE)
  if(_sbmc_python_in_path)
    set(_sbmc_python "${_sbmc_python_in_path}")
    set(_sbmc_python_origin "PATH")
  endif()
endif()

enable_testing()
add_subdirectory(tests)

# Configuration summary.
if(SBMC_ENABLE_CUDA)
  set(_sbmc_cuda_compiler
      "${CMAKE_CUDA_COMPILER_ID} ${CMAKE_CUDA_COMPILER_VERSION} (${CMAKE_CUDA_COMPILER})")
  set(_sbmc_cuda_archs "${CMAKE_CUDA_ARCHITECTURES}")
  if(SBMC_ENABLE_TILE)
    string(APPEND _sbmc_cuda_archs " (Tile targets: 89)")
  endif()
  set(_sbmc_tile_state "${SBMC_ENABLE_TILE} (G3 kernels: ${SBMC_WITH_TILE})")
else()
  set(_sbmc_cuda_compiler "disabled")
  set(_sbmc_cuda_archs "n/a")
  set(_sbmc_tile_state "${SBMC_ENABLE_TILE} (no effect without SBMC_ENABLE_CUDA)")
endif()
if(_sbmc_python)
  set(_sbmc_python_summary "${_sbmc_python} (${_sbmc_python_origin})")
else()
  set(_sbmc_python_summary "not found (Python tests exit with 77)")
endif()
message(STATUS "")
message(STATUS "sbmc configuration summary")
message(STATUS "  project version    : ${PROJECT_VERSION}")
message(STATUS "  C++ compiler       : ${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION} (${CMAKE_CXX_COMPILER})")
message(STATUS "  CUDA compiler      : ${_sbmc_cuda_compiler}")
message(STATUS "  CUDA architectures : ${_sbmc_cuda_archs}")
message(STATUS "  SBMC_ENABLE_CUDA   : ${SBMC_ENABLE_CUDA}")
message(STATUS "  SBMC_ENABLE_TILE   : ${_sbmc_tile_state}")
message(STATUS "  SBMC_ENABLE_MPI    : ${SBMC_ENABLE_MPI}")
if(SBMC_ENABLE_MPI)
  message(STATUS "  MPI C++ version    : ${MPI_CXX_VERSION} (mpiexec: ${MPIEXEC_EXECUTABLE})")
endif()
message(STATUS "  SBMC_ENABLE_NCCL   : ${SBMC_ENABLE_NCCL}")
if(SBMC_ENABLE_NCCL)
  message(STATUS "  NCCL               : ${_nccl_version} (${_nccl_root})")
endif()
message(STATUS "  SBMC_STRICT_FP     : ${SBMC_STRICT_FP}")
message(STATUS "  Python (tests)     : ${_sbmc_python_summary}")
message(STATUS "")
