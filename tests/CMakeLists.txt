# Tests: doctest unit tests (cpu), Python tests (python), tests of applications (apps), tool tests
# (tools), CUDA tests and smoke tests (gpu, tile, probe). Folders: core/ (unit tests of sbmc::core,
# executables in <build>/tests/core/, among them T6 on data/gset/, K2000 on data/raw/k2000/ and the
# estimate of the spectrum of J); cpu/ (unit tests of sbmc::cpu, executables in <build>/tests/cpu/:
# C0, C1 with T7, the reference of simulated annealing, C2, the exact enumeration C3, T2, solver
# times and sbmc_run --affinity masks); data/ (input files of tests). python/ contains tests run
# with the interpreter chosen by the root CMakeLists.txt: the reference P0, T8 with traces in
# <build>/tests/python/, the data of data/, the time-to-solution tool with files in
# <build>/tests/tts/, the campaign analyses of phase 07 (E2, E3, the external check with
# dwave-samplers, E9) with files in <build>/tests/e2/, e3/, dwave/ and e9/, microbenchmark analysis
# of phase 08 with files in <build>/tests/micro/, and python/sbmc_g1.py, sbmc_g2.py, sbmc_g4.py and
# sbmc_g3.py with files in <build>/tests/g1/, g2/, g4/ and g3/. Label apps: sbmc_run with files in
# <build>/tests/apps/, sbmc_bruteforce in <build>/tests/bruteforce/, sbmc_spectrum in
# <build>/tests/spectrum/ and the campaign runner in <build>/tests/campaign/ and, with series,
# <build>/tests/series/. Folder tools/ contains tests of sbmc_trace and sbmc_sa_thresholds
# (executables in <build>/tests/tools/). Folder gpu/ contains CUDA tests (executables in
# <build>/tests/gpu/): from phase 08 the GPU base, telemetry (fake nvidia-smi scripts in
# <build>/tests/telemetry/) and layout benchmark; from phase 09 G1 (dSB FP32), phase 10 G2 (INT8),
# phase 11 the device and host final checks, phase 12 G4 (the bit product) and phase 13 G3 (CUDA
# Tile, the fused step and the Tile product alone). Phase 14 covers G3b/G3bc with both shared
# layouts and the comparison with the Tile baseline in <build>/tests/g3b/. sbmc_bench is tested
# from python/ with files in <build>/tests/bench/. Folder smoke/ contains CUDA smoke tests
# (executables in <build>/tests/smoke/); scripts/ contains tool tests and checks (sync_from_zip.sh,
# build information, RPATH and SASS of sbmc_bench). Tests unavailable on the current machine exit
# with 77 (SKIP_RETURN_CODE). On Windows (win-cpu and win-cpu-strict, phase 07 part 4) only C++
# tests of label cpu are registered, and the tool sbmc_sa_thresholds is built.

add_library(doctest INTERFACE)
target_include_directories(doctest SYSTEM INTERFACE "${PROJECT_SOURCE_DIR}/third_party")

# --- CPU ------------------------------------------------------------------------------------
add_executable(test_sanity test_sanity.cpp)
target_link_libraries(test_sanity PRIVATE sbmc::flags doctest OpenMP::OpenMP_CXX)
target_compile_definitions(test_sanity PRIVATE "SBMC_STRICT_FP_BUILD=$<BOOL:${SBMC_STRICT_FP}>")
add_test(NAME test_sanity COMMAND test_sanity)
set_tests_properties(test_sanity PROPERTIES LABELS "cpu")

# Unit tests of the core library: one doctest executable per file of core/.
foreach(_sbmc_test IN ITEMS test_philox test_instance test_sparse test_rudy test_initial_state
                            test_sb
                            test_gset test_k2000 test_results test_spectrum)
  add_executable(${_sbmc_test} core/${_sbmc_test}.cpp)
  set_target_properties(${_sbmc_test} PROPERTIES RUNTIME_OUTPUT_DIRECTORY
                                                 "${CMAKE_CURRENT_BINARY_DIR}/core")
  target_link_libraries(${_sbmc_test} PRIVATE sbmc::flags sbmc::core doctest OpenMP::OpenMP_CXX)
  add_test(NAME ${_sbmc_test} COMMAND ${_sbmc_test})
  set_tests_properties(${_sbmc_test} PROPERTIES LABELS "cpu")
endforeach()
target_compile_definitions(test_rudy PRIVATE
                           "SBMC_TEST_DATA_DIR=\"${CMAKE_CURRENT_SOURCE_DIR}/data\"")
target_compile_definitions(test_sb PRIVATE
                           "SBMC_TEST_DATA_DIR=\"${CMAKE_CURRENT_SOURCE_DIR}/data\""
                           "SBMC_STRICT_FP_BUILD=$<BOOL:${SBMC_STRICT_FP}>")
# T6 (data/gset/) and K2000 (data/raw/k2000/, skipped with 77 until scripts/fetch_data.sh --k2000
# has downloaded it); test_results reads data/best_known.csv; test_instance (since phase 07) reads
# files of tests/data/ and data/gset/ for the cut of the final check of the solvers; test_spectrum
# (phase 07) reads files of tests/data/ and data/gset/ for the estimate of the spectrum of J.
foreach(_sbmc_test IN ITEMS test_gset test_k2000)
  target_compile_definitions(${_sbmc_test} PRIVATE
                             "SBMC_DATA_DIR=\"${PROJECT_SOURCE_DIR}/data\""
                             "SBMC_STRICT_FP_BUILD=$<BOOL:${SBMC_STRICT_FP}>")
endforeach()
set_tests_properties(test_k2000 PROPERTIES SKIP_RETURN_CODE 77)
target_compile_definitions(test_results PRIVATE "SBMC_DATA_DIR=\"${PROJECT_SOURCE_DIR}/data\"")
foreach(_sbmc_test IN ITEMS test_instance test_sparse test_spectrum)
  target_compile_definitions(${_sbmc_test} PRIVATE
                             "SBMC_TEST_DATA_DIR=\"${CMAKE_CURRENT_SOURCE_DIR}/data\""
                             "SBMC_DATA_DIR=\"${PROJECT_SOURCE_DIR}/data\"")
endforeach()

# Unit tests of the CPU solvers (sbmc::cpu): the sequential reference C0.
add_executable(test_sb_sequential cpu/test_sb_sequential.cpp)
set_target_properties(test_sb_sequential PROPERTIES RUNTIME_OUTPUT_DIRECTORY
                                                    "${CMAKE_CURRENT_BINARY_DIR}/cpu")
target_link_libraries(test_sb_sequential PRIVATE sbmc::flags sbmc::cpu doctest OpenMP::OpenMP_CXX)
target_compile_definitions(test_sb_sequential PRIVATE
                           "SBMC_TEST_DATA_DIR=\"${CMAKE_CURRENT_SOURCE_DIR}/data\""
                           "SBMC_DATA_DIR=\"${PROJECT_SOURCE_DIR}/data\""
                           "SBMC_STRICT_FP_BUILD=$<BOOL:${SBMC_STRICT_FP}>")
add_test(NAME test_sb_sequential COMMAND test_sb_sequential)
set_tests_properties(test_sb_sequential PROPERTIES LABELS "cpu")

# Sequential reference of simulated annealing: the reference values (the same in every preset).
add_executable(test_sa_sequential cpu/test_sa_sequential.cpp)
set_target_properties(test_sa_sequential PROPERTIES RUNTIME_OUTPUT_DIRECTORY
                                                    "${CMAKE_CURRENT_BINARY_DIR}/cpu")
target_link_libraries(test_sa_sequential PRIVATE sbmc::flags sbmc::cpu doctest)
target_compile_definitions(test_sa_sequential PRIVATE
                           "SBMC_TEST_DATA_DIR=\"${CMAKE_CURRENT_SOURCE_DIR}/data\""
                           "SBMC_DATA_DIR=\"${PROJECT_SOURCE_DIR}/data\""
                           "SBMC_STRICT_FP_BUILD=$<BOOL:${SBMC_STRICT_FP}>")
add_test(NAME test_sa_sequential COMMAND test_sa_sequential)
set_tests_properties(test_sa_sequential PROPERTIES LABELS "cpu")

# C1, simulated bifurcation with OpenMP over blocks of replicas: T7 against C0.
add_executable(test_sb_openmp cpu/test_sb_openmp.cpp)
set_target_properties(test_sb_openmp PROPERTIES RUNTIME_OUTPUT_DIRECTORY
                                                "${CMAKE_CURRENT_BINARY_DIR}/cpu")
target_link_libraries(test_sb_openmp PRIVATE sbmc::flags sbmc::cpu doctest OpenMP::OpenMP_CXX)
target_compile_definitions(test_sb_openmp PRIVATE
                           "SBMC_TEST_DATA_DIR=\"${CMAKE_CURRENT_SOURCE_DIR}/data\""
                           "SBMC_DATA_DIR=\"${PROJECT_SOURCE_DIR}/data\""
                           "SBMC_STRICT_FP_BUILD=$<BOOL:${SBMC_STRICT_FP}>")
add_test(NAME test_sb_openmp COMMAND test_sb_openmp)
set_tests_properties(test_sb_openmp PROPERTIES LABELS "cpu")

# C4 checks its preconditions even on hosts without AVX-VNNI.
add_executable(test_sb_vnni cpu/test_sb_vnni.cpp)
set_target_properties(test_sb_vnni PROPERTIES RUNTIME_OUTPUT_DIRECTORY
                                              "${CMAKE_CURRENT_BINARY_DIR}/cpu")
target_link_libraries(test_sb_vnni PRIVATE sbmc::flags sbmc::cpu doctest OpenMP::OpenMP_CXX)
add_test(NAME test_sb_vnni COMMAND test_sb_vnni)
set_tests_properties(test_sb_vnni PROPERTIES LABELS "cpu" SKIP_RETURN_CODE 77)

# C2, simulated annealing with OpenMP over blocks of replicas: the constants SA-1 to SA-9 and C2
# against the reference field by field (the same in every preset).
add_executable(test_sa_openmp cpu/test_sa_openmp.cpp)
set_target_properties(test_sa_openmp PROPERTIES RUNTIME_OUTPUT_DIRECTORY
                                                "${CMAKE_CURRENT_BINARY_DIR}/cpu")
target_link_libraries(test_sa_openmp PRIVATE sbmc::flags sbmc::cpu doctest OpenMP::OpenMP_CXX)
target_compile_definitions(test_sa_openmp PRIVATE
                           "SBMC_TEST_DATA_DIR=\"${CMAKE_CURRENT_SOURCE_DIR}/data\""
                           "SBMC_DATA_DIR=\"${PROJECT_SOURCE_DIR}/data\""
                           "SBMC_STRICT_FP_BUILD=$<BOOL:${SBMC_STRICT_FP}>")
add_test(NAME test_sa_openmp COMMAND test_sa_openmp)
set_tests_properties(test_sa_openmp PROPERTIES LABELS "cpu")

# The exact enumeration C3 (test_bruteforce) and T2, the heuristic solvers against the exact optimum
# (test_t2; phase 05: C0 and C1; phase 06: the reference of simulated annealing and C2).
foreach(_sbmc_test IN ITEMS test_bruteforce test_t2)
  add_executable(${_sbmc_test} cpu/${_sbmc_test}.cpp)
  set_target_properties(${_sbmc_test} PROPERTIES RUNTIME_OUTPUT_DIRECTORY
                                                 "${CMAKE_CURRENT_BINARY_DIR}/cpu")
  target_link_libraries(${_sbmc_test} PRIVATE sbmc::flags sbmc::cpu doctest OpenMP::OpenMP_CXX)
  target_compile_definitions(${_sbmc_test} PRIVATE
                             "SBMC_TEST_DATA_DIR=\"${CMAKE_CURRENT_SOURCE_DIR}/data\"")
  add_test(NAME ${_sbmc_test} COMMAND ${_sbmc_test})
  set_tests_properties(${_sbmc_test} PROPERTIES LABELS "cpu")
endforeach()
target_compile_definitions(test_t2 PRIVATE "SBMC_STRICT_FP_BUILD=$<BOOL:${SBMC_STRICT_FP}>")

# The times of the four solvers (phase 07): three finite, non-negative phases whose sum is at most
# the duration of the call measured outside it.
add_executable(test_solve_times cpu/test_solve_times.cpp)
set_target_properties(test_solve_times PROPERTIES RUNTIME_OUTPUT_DIRECTORY
                                                  "${CMAKE_CURRENT_BINARY_DIR}/cpu")
target_link_libraries(test_solve_times PRIVATE sbmc::flags sbmc::cpu doctest OpenMP::OpenMP_CXX)
target_compile_definitions(test_solve_times PRIVATE
                           "SBMC_TEST_DATA_DIR=\"${CMAKE_CURRENT_SOURCE_DIR}/data\""
                           "SBMC_DATA_DIR=\"${PROJECT_SOURCE_DIR}/data\"")
add_test(NAME test_solve_times COMMAND test_solve_times)
set_tests_properties(test_solve_times PROPERTIES LABELS "cpu")

# The masks of sbmc_run --affinity (apps/cpu_topology.hpp, phase 07, part 4): the same rules on
# every platform.
add_executable(test_cpu_topology cpu/test_cpu_topology.cpp)
set_target_properties(test_cpu_topology PROPERTIES RUNTIME_OUTPUT_DIRECTORY
                                                   "${CMAKE_CURRENT_BINARY_DIR}/cpu")
target_include_directories(test_cpu_topology PRIVATE "${PROJECT_SOURCE_DIR}/apps")
target_link_libraries(test_cpu_topology PRIVATE sbmc::flags doctest)
add_test(NAME test_cpu_topology COMMAND test_cpu_topology)
set_tests_properties(test_cpu_topology PROPERTIES LABELS "cpu")

# --- Test tools -----------------------------------------------------------------------------
# sbmc_sa_thresholds (phase 07, part 4): the schedule and the acceptance thresholds of simulated
# annealing, compared between Windows and WSL by python/sbmc_e9.py bitwise. Not a test; built on
# every platform. On Windows it is started from WSL, so it gets the runtime DLLs of the
# toolchain next to it (part 4b, cmake/SbmcWindowsRuntime.cmake).
add_executable(sbmc_sa_thresholds tools/sbmc_sa_thresholds.cpp)
set_target_properties(sbmc_sa_thresholds PROPERTIES RUNTIME_OUTPUT_DIRECTORY
                                                    "${CMAKE_CURRENT_BINARY_DIR}/tools")
target_link_libraries(sbmc_sa_thresholds PRIVATE sbmc::flags sbmc::core)
if(WIN32)
  sbmc_copy_runtime_dlls(sbmc_sa_thresholds)
endif()

# Windows: nothing else (the Python tests, the applications and the tools need Linux and bash).
if(WIN32)
  return()
endif()

# sbmc_trace: runs C0 and writes the trace file read by T8 (python/test_t8.py). Not a test.
add_executable(sbmc_trace tools/sbmc_trace.cpp)
set_target_properties(sbmc_trace PROPERTIES RUNTIME_OUTPUT_DIRECTORY
                                            "${CMAKE_CURRENT_BINARY_DIR}/tools")
target_link_libraries(sbmc_trace PRIVATE sbmc::flags sbmc::cpu)

# --- Python ---------------------------------------------------------------------------------
# Scripts of python/, run with the interpreter of the root CMakeLists.txt in isolated mode and
# without bytecode, so that nothing is written into the source tree. Without an interpreter the
# tests are registered anyway and exit with 77.
#   sbmc_add_python_test(<name> <label> [WORKING_DIRECTORY <dir>] ARGS <arguments>...)
function(sbmc_add_python_test name label)
  cmake_parse_arguments(PARSE_ARGV 2 _sbmc "" "WORKING_DIRECTORY" "ARGS")
  if(_sbmc_python)
    set(_sbmc_command "${_sbmc_python}" -I -B "${CMAKE_CURRENT_SOURCE_DIR}/python/${name}.py"
                      ${_sbmc_ARGS})
  else()
    set(_sbmc_command bash -c "echo '${name}: no Python interpreter: run \
scripts/setup_python.sh, then configure again' && exit 77")
  endif()
  if(_sbmc_WORKING_DIRECTORY)
    add_test(NAME ${name} COMMAND ${_sbmc_command} WORKING_DIRECTORY "${_sbmc_WORKING_DIRECTORY}")
  else()
    add_test(NAME ${name} COMMAND ${_sbmc_command})
  endif()
  set_tests_properties(${name} PROPERTIES LABELS "${label}" SKIP_RETURN_CODE 77)
endfunction()

# P0 alone (test_p0) and T8, C0 against P0 through the traces of sbmc_trace, written to
# <build>/tests/python/ (test_t8).
set(_sbmc_python_common
    "--pyroot" "${PROJECT_SOURCE_DIR}/python" "--data" "${CMAKE_CURRENT_SOURCE_DIR}/data")
sbmc_add_python_test(test_p0 python ARGS ${_sbmc_python_common})
sbmc_add_python_test(test_t8 python ARGS ${_sbmc_python_common}
                     "--tool" "$<TARGET_FILE:sbmc_trace>"
                     "--workdir" "${CMAKE_CURRENT_BINARY_DIR}/python")
# The data of data/: SHA256SUMS and the 13 G-set files, read by P0, and best_known.csv.
sbmc_add_python_test(test_data python
                     ARGS "--pyroot" "${PROJECT_SOURCE_DIR}/python"
                          "--data-root" "${PROJECT_SOURCE_DIR}/data")
# python/sbmc_tts.py, the time to solution, on a fixture written to <build>/tests/tts/.
sbmc_add_python_test(test_sbmc_tts python
                     ARGS "--pyroot" "${PROJECT_SOURCE_DIR}/python"
                          "--workdir" "${CMAKE_CURRENT_BINARY_DIR}/tts")
# The analysis tools of the campaigns of phase 07, on fake campaigns written to their folders:
# python/sbmc_e2.py (<build>/tests/e2/), python/sbmc_e3.py (<build>/tests/e3/) and
# python/sbmc_dwave.py (<build>/tests/dwave/; the check itself only with dwave-samplers installed,
# scripts/setup_python.sh --dwave, with sbmc_run on one thread).
sbmc_add_python_test(test_sbmc_e2 python
                     ARGS "--pyroot" "${PROJECT_SOURCE_DIR}/python"
                          "--root" "${PROJECT_SOURCE_DIR}"
                          "--workdir" "${CMAKE_CURRENT_BINARY_DIR}/e2")
sbmc_add_python_test(test_sbmc_e3 python
                     ARGS "--pyroot" "${PROJECT_SOURCE_DIR}/python"
                          "--root" "${PROJECT_SOURCE_DIR}"
                          "--workdir" "${CMAKE_CURRENT_BINARY_DIR}/e3")
sbmc_add_python_test(test_sbmc_dwave python
                     ARGS "--pyroot" "${PROJECT_SOURCE_DIR}/python"
                          "--root" "${PROJECT_SOURCE_DIR}"
                          "--sbmc-run" "$<TARGET_FILE:sbmc_run>"
                          "--data" "${CMAKE_CURRENT_SOURCE_DIR}/data"
                          "--workdir" "${CMAKE_CURRENT_BINARY_DIR}/dwave")
# python/sbmc_e9.py (phase 07, part 4): the analysis of E9 on a fake campaign and the bitwise
# comparison with sbmc_run and sbmc_sa_thresholds of this build on both sides (the Windows side
# through a wrapper and a fake wslpath), in <build>/tests/e9/.
sbmc_add_python_test(test_sbmc_e9 python
                     ARGS "--pyroot" "${PROJECT_SOURCE_DIR}/python"
                          "--root" "${PROJECT_SOURCE_DIR}"
                          "--sbmc-run" "$<TARGET_FILE:sbmc_run>"
                          "--thresholds" "$<TARGET_FILE:sbmc_sa_thresholds>"
                          "--workdir" "${CMAKE_CURRENT_BINARY_DIR}/e9")
# python/sbmc_micro.py (phase 08, part 3): the roofs of micro schema 1 and the verdict of rule U5
# on the layout CSV, on fake files written to <build>/tests/micro/.
sbmc_add_python_test(test_sbmc_micro python
                     ARGS "--pyroot" "${PROJECT_SOURCE_DIR}/python"
                          "--workdir" "${CMAKE_CURRENT_BINARY_DIR}/micro")
# python/sbmc_e4.py and python/sbmc_v1.py (phase 21): the analysis of E4 on a synthetic tree of
# results/f21/e4 (<build>/tests/e4/) and the parameters and plots of V1 on synthetic files and a
# synthetic E3 (<build>/tests/v1/).
sbmc_add_python_test(test_sbmc_e4 python
                     ARGS "--pyroot" "${PROJECT_SOURCE_DIR}/python"
                          "--root" "${PROJECT_SOURCE_DIR}"
                          "--workdir" "${CMAKE_CURRENT_BINARY_DIR}/e4")
sbmc_add_python_test(test_sbmc_v1 python
                     ARGS "--pyroot" "${PROJECT_SOURCE_DIR}/python"
                          "--root" "${PROJECT_SOURCE_DIR}"
                          "--workdir" "${CMAKE_CURRENT_BINARY_DIR}/v1")

# --- Applications ---------------------------------------------------------------------------
# sbmc_run (apps/), run from the repository root (its defaults are relative to it); its CSV files
# go to <build>/tests/apps/; --strict-fp tells the strict presets, where C1 and C0 must give the
# same rows.
sbmc_add_python_test(test_sbmc_run apps WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}"
                     ARGS "--sbmc-run" "$<TARGET_FILE:sbmc_run>"
                          "--trace-tool" "$<TARGET_FILE:sbmc_trace>"
                          "--workdir" "${CMAKE_CURRENT_BINARY_DIR}/apps"
                          "--strict-fp" "$<BOOL:${SBMC_STRICT_FP}>"
                          "--cuda" "$<BOOL:${SBMC_ENABLE_CUDA}>")
sbmc_add_python_test(test_sbmc_g1 python
                     ARGS "--workdir" "${CMAKE_CURRENT_BINARY_DIR}/g1")
sbmc_add_python_test(test_sbmc_g2 python
                     ARGS "--workdir" "${CMAKE_CURRENT_BINARY_DIR}/g2")
# Phase 12 (F12-R2): the analysis of E6, G4 against G2 as a function of R, on synthetic files.
sbmc_add_python_test(test_sbmc_g4 python
                     ARGS "--workdir" "${CMAKE_CURRENT_BINARY_DIR}/g4")
# Phase 13 (F13-R2): the analysis of G3 and G3c against G2 as a function of R, with the profiles of
# Nsight Compute, on synthetic files.
sbmc_add_python_test(test_sbmc_g3 python
                     ARGS "--workdir" "${CMAKE_CURRENT_BINARY_DIR}/g3")
sbmc_add_python_test(test_sbmc_g3b python
                     ARGS "--workdir" "${CMAKE_CURRENT_BINARY_DIR}/g3b")
sbmc_add_python_test(test_sbmc_g9 python
                     ARGS "--workdir" "${CMAKE_CURRENT_BINARY_DIR}/g9")
sbmc_add_python_test(test_sbmc_c4 python
                     ARGS "--workdir" "${CMAKE_CURRENT_BINARY_DIR}/c4")
sbmc_add_python_test(test_sbmc_g8 python
                     ARGS "--workdir" "${CMAKE_CURRENT_BINARY_DIR}/g8")
sbmc_add_python_test(test_sbmc_g5 python
                     ARGS "--workdir" "${CMAKE_CURRENT_BINARY_DIR}/g5")
sbmc_add_python_test(test_sbmc_e11 cpu
                     ARGS "--workdir" "${CMAKE_CURRENT_BINARY_DIR}/e11")
sbmc_add_python_test(test_sbmc_e8 cpu
                     ARGS "--workdir" "${CMAKE_CURRENT_BINARY_DIR}/e8")
sbmc_add_python_test(test_sbmc_e12 cpu
                     ARGS "--workdir" "${CMAKE_CURRENT_BINARY_DIR}/e12")
sbmc_add_python_test(test_sbmc_e10 cpu
                     ARGS "--workdir" "${CMAKE_CURRENT_BINARY_DIR}/e10")
sbmc_add_python_test(test_sbmc_sbref python
                     ARGS "--workdir" "${CMAKE_CURRENT_BINARY_DIR}/sbref")
if(SBMC_ENABLE_CUDA)
  sbmc_add_python_test(test_sbmc_run_gpu "gpu;apps" WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}"
                       ARGS "--sbmc-run" "$<TARGET_FILE:sbmc_run>"
                            "--workdir" "${CMAKE_CURRENT_BINARY_DIR}/apps_gpu"
                            "--strict-fp" "$<BOOL:${SBMC_STRICT_FP}>")
endif()
# sbmc_bruteforce (apps/), with absolute paths; its files go to <build>/tests/bruteforce/.
sbmc_add_python_test(test_sbmc_bruteforce apps
                     ARGS "--tool" "$<TARGET_FILE:sbmc_bruteforce>"
                          "--data" "${CMAKE_CURRENT_SOURCE_DIR}/data"
                          "--workdir" "${CMAKE_CURRENT_BINARY_DIR}/bruteforce")
# sbmc_trajectory (apps/, phase 21) against sbmc_trace, with absolute paths; its files go to
# <build>/tests/trajectory/.
sbmc_add_python_test(test_sbmc_trajectory apps
                     ARGS "--tool" "$<TARGET_FILE:sbmc_trajectory>"
                          "--trace-tool" "$<TARGET_FILE:sbmc_trace>"
                          "--data" "${CMAKE_CURRENT_SOURCE_DIR}/data"
                          "--gset" "${PROJECT_SOURCE_DIR}/data/gset"
                          "--workdir" "${CMAKE_CURRENT_BINARY_DIR}/trajectory")
# sbmc_spectrum (apps/, phase 07), with absolute paths; its files go to <build>/tests/spectrum/.
sbmc_add_python_test(test_sbmc_spectrum apps
                     ARGS "--tool" "$<TARGET_FILE:sbmc_spectrum>"
                          "--data" "${CMAKE_CURRENT_SOURCE_DIR}/data"
                          "--gset" "${PROJECT_SOURCE_DIR}/data/gset"
                          "--workdir" "${CMAKE_CURRENT_BINARY_DIR}/spectrum")
# python/sbmc_campaign.py (phase 07), the runner of the campaigns, with sbmc_run and sbmc_spectrum
# of this build, from the repository root (data/best_known.csv); its campaigns go to
# <build>/tests/campaign/.
sbmc_add_python_test(test_sbmc_campaign apps
                     ARGS "--pyroot" "${PROJECT_SOURCE_DIR}/python"
                          "--root" "${PROJECT_SOURCE_DIR}"
                          "--sbmc-run" "$<TARGET_FILE:sbmc_run>"
                          "--sbmc-spectrum" "$<TARGET_FILE:sbmc_spectrum>"
                          "--workdir" "${CMAKE_CURRENT_BINARY_DIR}/campaign")
# The runner with [[series]] (phase 07, part 4): validation, ids, order, --affinity and the paths
# of a Windows series through a fake wslpath, a run with a wrapper of sbmc_run as the Windows
# executable, resuming; and --affinity, --print-topology and --version of sbmc_run on Linux. Files
# in <build>/tests/series/.
sbmc_add_python_test(test_sbmc_campaign_series apps
                     ARGS "--pyroot" "${PROJECT_SOURCE_DIR}/python"
                          "--root" "${PROJECT_SOURCE_DIR}"
                          "--sbmc-run" "$<TARGET_FILE:sbmc_run>"
                          "--sbmc-spectrum" "$<TARGET_FILE:sbmc_spectrum>"
                          "--workdir" "${CMAKE_CURRENT_BINARY_DIR}/series")

# --- Tools ----------------------------------------------------------------------------------
add_test(NAME test_sync_from_zip
         COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/scripts/test_sync_from_zip.sh"
                 "${PROJECT_SOURCE_DIR}/scripts/sync_from_zip.sh")
set_tests_properties(test_sync_from_zip PROPERTIES LABELS "tools" SKIP_RETURN_CODE 77)
# cmake/sbmc_build_info.cmake in temporary git repositories: dirty ignores results/ of the root.
add_test(NAME test_build_info
         COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/scripts/test_build_info.sh" "${CMAKE_COMMAND}"
                 "${PROJECT_SOURCE_DIR}/cmake/sbmc_build_info.cmake")
set_tests_properties(test_build_info PROPERTIES LABELS "tools" SKIP_RETURN_CODE 77)

# --- GPU smoke tests ------------------------------------------------------------------------
# Executables in <build>/tests/smoke/, next to their sources' layout (scripts/env_report.sh runs
# <build>/tests/smoke/smoke_simt). Every one of them loads CUDA libraries, so it links
# sbmc::cuda_rpath (cmake/SbmcFlags.cmake) and is listed in _sbmc_cuda_executables, the files
# checked by test_cuda_rpath.
if(SBMC_ENABLE_CUDA)
  add_executable(smoke_simt smoke/smoke_simt.cu)
  set_target_properties(smoke_simt PROPERTIES RUNTIME_OUTPUT_DIRECTORY
                                              "${CMAKE_CURRENT_BINARY_DIR}/smoke")
  target_link_libraries(smoke_simt PRIVATE sbmc::flags sbmc::cuda_rpath CUDA::cudart CUDA::cublas
                                           CUDA::cublasLt)
  add_test(NAME smoke_simt COMMAND smoke_simt)
  set_tests_properties(smoke_simt PROPERTIES LABELS "gpu" SKIP_RETURN_CODE 77)
  set(_sbmc_cuda_executables "$<TARGET_FILE:smoke_simt>")

  if(SBMC_ENABLE_TILE)
    # Tile targets: sm_89 only, whatever CMAKE_CUDA_ARCHITECTURES says.
    set(_sbmc_tile_options "$<$<COMPILE_LANGUAGE:CUDA>:-enable-tile;-std=c++20>")

    add_executable(smoke_tile smoke/smoke_tile.cu)
    set_target_properties(smoke_tile PROPERTIES CUDA_ARCHITECTURES 89 RUNTIME_OUTPUT_DIRECTORY
                                                "${CMAKE_CURRENT_BINARY_DIR}/smoke")
    target_compile_options(smoke_tile PRIVATE "${_sbmc_tile_options}")
    target_link_libraries(smoke_tile PRIVATE sbmc::flags sbmc::cuda_rpath CUDA::cudart)
    add_test(NAME smoke_tile COMMAND smoke_tile)
    set_tests_properties(smoke_tile PROPERTIES LABELS "gpu;tile" SKIP_RETURN_CODE 77)
    list(APPEND _sbmc_cuda_executables "$<TARGET_FILE:smoke_tile>")

    # FMA probes: one source, two builds. They do not link sbmc::flags: --fmad is set here, and
    # the host reference is never contracted (-ffp-contract=off in both builds). They link
    # sbmc::cuda_rpath, a linker option that leaves the compilation unchanged.
    foreach(_sbmc_variant IN ITEMS on off)
      if(_sbmc_variant STREQUAL "on")
        set(_sbmc_fmad "--fmad=true")
        set(_sbmc_fmad_on 1)
      else()
        set(_sbmc_fmad "--fmad=false")
        set(_sbmc_fmad_on 0)
      endif()
      set(_sbmc_probe "fma_probe_tile_fmad_${_sbmc_variant}")
      add_executable(${_sbmc_probe} smoke/fma_probe_tile.cu)
      set_target_properties(${_sbmc_probe} PROPERTIES CUDA_ARCHITECTURES 89 RUNTIME_OUTPUT_DIRECTORY
                                                      "${CMAKE_CURRENT_BINARY_DIR}/smoke")
      target_compile_options(${_sbmc_probe} PRIVATE
        "${_sbmc_tile_options}"
        "$<$<COMPILE_LANGUAGE:CUDA>:${_sbmc_fmad};-Xcompiler=-ffp-contract=off>")
      target_compile_definitions(${_sbmc_probe} PRIVATE "SBMC_PROBE_FMAD_ON=${_sbmc_fmad_on}")
      target_link_libraries(${_sbmc_probe} PRIVATE sbmc::cuda_rpath CUDA::cudart)
      add_test(NAME ${_sbmc_probe} COMMAND ${_sbmc_probe})
      set_tests_properties(${_sbmc_probe} PROPERTIES LABELS "gpu;tile;probe" SKIP_RETURN_CODE 77)
      list(APPEND _sbmc_cuda_executables "$<TARGET_FILE:${_sbmc_probe}>")
    endforeach()
  endif()

  # T11 on the GPU: cuRAND, the project's Philox and x0 on the device against the host. Built
  # for every architecture of the preset. The device API of cuRAND is header-only
  # (curand_kernel.h): no cuRAND library is linked.
  add_executable(test_curand_philox gpu/test_curand_philox.cu)
  set_target_properties(test_curand_philox PROPERTIES RUNTIME_OUTPUT_DIRECTORY
                                                      "${CMAKE_CURRENT_BINARY_DIR}/gpu")
  target_link_libraries(test_curand_philox PRIVATE sbmc::flags sbmc::cuda_rpath sbmc::headers
                                                   CUDA::cudart)
  add_test(NAME test_curand_philox COMMAND test_curand_philox)
  set_tests_properties(test_curand_philox PROPERTIES LABELS "gpu" SKIP_RETURN_CODE 77)
  list(APPEND _sbmc_cuda_executables "$<TARGET_FILE:test_curand_philox>")

  # Phase 08, the base of the GPU code (sbmc::gpu) and sbmc_bench. test_gpu_base (gpu): GpuError
  # from the four error-check macros, the RAII owners, the copies, the event timer and DeviceInfo.
  add_executable(test_gpu_base gpu/test_gpu_base.cu)
  set_target_properties(test_gpu_base PROPERTIES RUNTIME_OUTPUT_DIRECTORY
                                                 "${CMAKE_CURRENT_BINARY_DIR}/gpu")
  target_link_libraries(test_gpu_base PRIVATE sbmc::flags sbmc::gpu)
  add_test(NAME test_gpu_base COMMAND test_gpu_base)
  set_tests_properties(test_gpu_base PROPERTIES LABELS "gpu" SKIP_RETURN_CODE 77)
  list(APPEND _sbmc_cuda_executables "$<TARGET_FILE:test_gpu_base>")

  # test_gpu_layout (gpu, phase 08, part 3): the layout benchmark of sbmc_bench
  # (src/gpu/bench/layout.hpp), its products, update, transposes and pack against exact host
  # references on dense N 1000 and 1031, G43 (data/gset/) and a random +-1 graph, R 1, 3, 32, 33;
  # the update bit for bit in the strict presets.
  add_executable(test_gpu_layout gpu/test_gpu_layout.cu)
  set_target_properties(test_gpu_layout PROPERTIES RUNTIME_OUTPUT_DIRECTORY
                                                   "${CMAKE_CURRENT_BINARY_DIR}/gpu")
  target_compile_definitions(test_gpu_layout PRIVATE
                             "SBMC_STRICT_FP_BUILD=$<BOOL:${SBMC_STRICT_FP}>"
                             "SBMC_TEST_GSET_DIR=\"${PROJECT_SOURCE_DIR}/data/gset\"")
  target_link_libraries(test_gpu_layout PRIVATE sbmc::flags sbmc_gpu_bench sbmc::gpu sbmc::core)
  add_test(NAME test_gpu_layout COMMAND test_gpu_layout)
  set_tests_properties(test_gpu_layout PROPERTIES LABELS "gpu" SKIP_RETURN_CODE 77)
  list(APPEND _sbmc_cuda_executables "$<TARGET_FILE:test_gpu_layout>")

  # test_sb_gpu (gpu, phases 09 and 10): G1 and G2 from sbmc/sb_gpu.hpp. H checks host rows,
  # norms, memory and preconditions for both products. T3 checks FP32 and every usable INT8
  # candidate against the exact field (including poisoned output and padding for G2).
  # T7 compares both variants with C0 and G1 with G2 in strict presets; production reports
  # INFO G1_G2_<case>. INV checks replica splitting, check threads, candidate tuning, reports
  # and device restoration. Phase 11: H emulates the check kernels and INV compares the two
  # final check modes. INFO G2 reports candidates; SB_GPU_SUMMARY has per-variant counts.
  # Exit 77 without a CUDA device, after H.
  add_executable(test_sb_gpu gpu/test_sb_gpu.cu)
  set_target_properties(test_sb_gpu PROPERTIES RUNTIME_OUTPUT_DIRECTORY
                                               "${CMAKE_CURRENT_BINARY_DIR}/gpu")
  target_compile_definitions(test_sb_gpu PRIVATE
                             "SBMC_TEST_DATA_DIR=\"${CMAKE_CURRENT_SOURCE_DIR}/data\""
                             "SBMC_DATA_DIR=\"${PROJECT_SOURCE_DIR}/data\""
                             "SBMC_STRICT_FP_BUILD=$<BOOL:${SBMC_STRICT_FP}>")
  target_link_libraries(test_sb_gpu PRIVATE sbmc::flags sbmc::cuda_rpath sbmc::gpu sbmc::cpu)
  add_test(NAME test_sb_gpu COMMAND test_sb_gpu)
  set_tests_properties(test_sb_gpu PROPERTIES LABELS "gpu" SKIP_RETURN_CODE 77)
  list(APPEND _sbmc_cuda_executables "$<TARGET_FILE:test_sb_gpu>")

  # test_sb_bits (gpu, phase 12): G4 from sbmc/sb_gpu.hpp and src/gpu/sb_bits.hpp. H checks memory,
  # candidates, the rows in bits against dense_rows_int8 (T5), packing and the preconditions;
  # T4 checks the field against the int64 product, emulated on the host with the per-word functions
  # and, with a GPU, with every configuration. T7 compares G4 with C0 in strict presets, EQ with G2
  # in every preset, INV the replica split, the configurations, the encodings, the report, memory,
  # device, threads and check modes. Exit 77 without a CUDA device, after H and the host T4.
  add_executable(test_sb_bits gpu/test_sb_bits.cu)
  set_target_properties(test_sb_bits PROPERTIES RUNTIME_OUTPUT_DIRECTORY
                                                "${CMAKE_CURRENT_BINARY_DIR}/gpu")
  target_compile_definitions(test_sb_bits PRIVATE
                             "SBMC_TEST_DATA_DIR=\"${CMAKE_CURRENT_SOURCE_DIR}/data\""
                             "SBMC_DATA_DIR=\"${PROJECT_SOURCE_DIR}/data\""
                             "SBMC_STRICT_FP_BUILD=$<BOOL:${SBMC_STRICT_FP}>")
  target_link_libraries(test_sb_bits PRIVATE sbmc::flags sbmc::cuda_rpath sbmc::gpu sbmc::cpu)
  add_test(NAME test_sb_bits COMMAND test_sb_bits)
  set_tests_properties(test_sb_bits PROPERTIES LABELS "gpu" SKIP_RETURN_CODE 77)
  list(APPEND _sbmc_cuda_executables "$<TARGET_FILE:test_sb_bits>")

  add_executable(test_sb_bmma gpu/test_sb_bmma.cu)
  set_target_properties(test_sb_bmma PROPERTIES RUNTIME_OUTPUT_DIRECTORY
                                                "${CMAKE_CURRENT_BINARY_DIR}/gpu")
  target_compile_definitions(test_sb_bmma PRIVATE
                             "SBMC_TEST_DATA_DIR=\"${CMAKE_CURRENT_SOURCE_DIR}/data\""
                             "SBMC_DATA_DIR=\"${PROJECT_SOURCE_DIR}/data\""
                             "SBMC_STRICT_FP_BUILD=$<BOOL:${SBMC_STRICT_FP}>")
  target_link_libraries(test_sb_bmma PRIVATE sbmc::flags sbmc::cuda_rpath sbmc::gpu sbmc::cpu)
  add_test(NAME test_sb_bmma COMMAND test_sb_bmma)
  set_tests_properties(test_sb_bmma PROPERTIES LABELS "gpu" SKIP_RETURN_CODE 77)
  list(APPEND _sbmc_cuda_executables "$<TARGET_FILE:test_sb_bmma>")

  # test_sb_tile (gpu, phase 13): G3 from sbmc/sb_gpu.hpp and src/gpu/sb_tile.hpp. H, in every
  # build: the table of the tile shapes, the checks of the launches and the preconditions (a)-(h0)
  # of run_sb_gpu_tile with their messages and order (without the Tile kernels, (h0), then 77).
  # With a device of compute capability 8.9: T3, the field of every shape against the int64
  # product and G3 and variant (c) against G2 (G3 a check in the strict presets, INFO lines in the
  # production presets; (c) a check in every preset); T7, strict only, both against C0; EQ, every
  # forced shape against the automatic choice; INV, split of the replicas, report, memory, device,
  # check_threads, check modes, device restored, the state after prepare_step. Built in every
  # CUDA preset; SBMC_WITH_TILE tells the test whether the kernels exist.
  add_executable(test_sb_tile gpu/test_sb_tile.cu)
  set_target_properties(test_sb_tile PROPERTIES RUNTIME_OUTPUT_DIRECTORY
                                                "${CMAKE_CURRENT_BINARY_DIR}/gpu")
  target_compile_definitions(test_sb_tile PRIVATE
                             "SBMC_TEST_DATA_DIR=\"${CMAKE_CURRENT_SOURCE_DIR}/data\""
                             "SBMC_DATA_DIR=\"${PROJECT_SOURCE_DIR}/data\""
                             "SBMC_STRICT_FP_BUILD=$<BOOL:${SBMC_STRICT_FP}>")
  if(SBMC_WITH_TILE)
    target_compile_definitions(test_sb_tile PRIVATE SBMC_WITH_TILE)
  endif()
  target_link_libraries(test_sb_tile PRIVATE sbmc::flags sbmc::cuda_rpath sbmc::gpu sbmc::cpu)
  add_test(NAME test_sb_tile COMMAND test_sb_tile)
  set_tests_properties(test_sb_tile PROPERTIES LABELS "gpu" SKIP_RETURN_CODE 77)
  list(APPEND _sbmc_cuda_executables "$<TARGET_FILE:test_sb_tile>")

  # Classic INT8 WMMA on sm_75 and newer: configuration and precondition checks, exact field,
  # fused step, strict C0 trajectories, forced layouts, tuning and replica invariants.
  # --race-config K samples both specializations for compute-sanitizer on the laptop.
  add_executable(test_sb_wmma gpu/test_sb_wmma.cu)
  set_target_properties(test_sb_wmma PROPERTIES RUNTIME_OUTPUT_DIRECTORY
                                                "${CMAKE_CURRENT_BINARY_DIR}/gpu")
  target_compile_definitions(test_sb_wmma PRIVATE
                             "SBMC_TEST_DATA_DIR=\"${CMAKE_CURRENT_SOURCE_DIR}/data\""
                             "SBMC_DATA_DIR=\"${PROJECT_SOURCE_DIR}/data\""
                             "SBMC_STRICT_FP_BUILD=$<BOOL:${SBMC_STRICT_FP}>")
  target_link_libraries(test_sb_wmma PRIVATE sbmc::flags sbmc::cuda_rpath sbmc::gpu sbmc::cpu)
  add_test(NAME test_sb_wmma COMMAND test_sb_wmma)
  set_tests_properties(test_sb_wmma PROPERTIES LABELS "gpu" SKIP_RETURN_CODE 77)
  list(APPEND _sbmc_cuda_executables "$<TARGET_FILE:test_sb_wmma>")

  add_executable(test_sb_sparse gpu/test_sb_sparse.cu)
  set_target_properties(test_sb_sparse PROPERTIES RUNTIME_OUTPUT_DIRECTORY
                                                "${CMAKE_CURRENT_BINARY_DIR}/gpu")
  target_compile_definitions(test_sb_sparse PRIVATE
                             "SBMC_TEST_DATA_DIR=\"${CMAKE_CURRENT_SOURCE_DIR}/data\""
                             "SBMC_DATA_DIR=\"${PROJECT_SOURCE_DIR}/data\""
                             "SBMC_STRICT_FP_BUILD=$<BOOL:${SBMC_STRICT_FP}>")
  target_link_libraries(test_sb_sparse PRIVATE sbmc::flags sbmc::cuda_rpath sbmc::gpu sbmc::cpu)
  add_test(NAME test_sb_sparse COMMAND test_sb_sparse)
  set_tests_properties(test_sb_sparse PROPERTIES LABELS "gpu" SKIP_RETURN_CODE 77)
  list(APPEND _sbmc_cuda_executables "$<TARGET_FILE:test_sb_sparse>")

  add_executable(test_sb_ballistic gpu/test_sb_ballistic.cu)
  set_target_properties(test_sb_ballistic PROPERTIES RUNTIME_OUTPUT_DIRECTORY
                                                "${CMAKE_CURRENT_BINARY_DIR}/gpu")
  target_compile_definitions(test_sb_ballistic PRIVATE
                             "SBMC_TEST_DATA_DIR=\"${CMAKE_CURRENT_SOURCE_DIR}/data\""
                             "SBMC_DATA_DIR=\"${PROJECT_SOURCE_DIR}/data\""
                             "SBMC_STRICT_FP_BUILD=$<BOOL:${SBMC_STRICT_FP}>")
  target_link_libraries(test_sb_ballistic PRIVATE sbmc::flags sbmc::cuda_rpath sbmc::gpu sbmc::cpu)
  add_test(NAME test_sb_ballistic COMMAND test_sb_ballistic)
  set_tests_properties(test_sb_ballistic PROPERTIES LABELS "gpu" SKIP_RETURN_CODE 77)
  list(APPEND _sbmc_cuda_executables "$<TARGET_FILE:test_sb_ballistic>")

  add_executable(test_sa_gpu gpu/test_sa_gpu.cu)
  set_target_properties(test_sa_gpu PROPERTIES RUNTIME_OUTPUT_DIRECTORY
                                                "${CMAKE_CURRENT_BINARY_DIR}/gpu")
  target_compile_definitions(test_sa_gpu PRIVATE
                             "SBMC_TEST_DATA_DIR=\"${CMAKE_CURRENT_SOURCE_DIR}/data\""
                             "SBMC_DATA_DIR=\"${PROJECT_SOURCE_DIR}/data\""
                             "SBMC_STRICT_FP_BUILD=$<BOOL:${SBMC_STRICT_FP}>")
  target_link_libraries(test_sa_gpu PRIVATE sbmc::flags sbmc::cuda_rpath sbmc::gpu sbmc::cpu)
  add_test(NAME test_sa_gpu COMMAND test_sa_gpu)
  set_tests_properties(test_sa_gpu PROPERTIES LABELS "gpu" SKIP_RETURN_CODE 77)
  list(APPEND _sbmc_cuda_executables "$<TARGET_FILE:test_sa_gpu>")

  add_executable(test_sb_stream gpu/test_sb_stream.cu)
  set_target_properties(test_sb_stream PROPERTIES RUNTIME_OUTPUT_DIRECTORY
                                                "${CMAKE_CURRENT_BINARY_DIR}/gpu")
  target_compile_definitions(test_sb_stream PRIVATE
                             "SBMC_TEST_DATA_DIR=\"${CMAKE_CURRENT_SOURCE_DIR}/data\""
                             "SBMC_DATA_DIR=\"${PROJECT_SOURCE_DIR}/data\""
                             "SBMC_STRICT_FP_BUILD=$<BOOL:${SBMC_STRICT_FP}>")
  target_link_libraries(test_sb_stream PRIVATE sbmc::flags sbmc::cuda_rpath sbmc::gpu sbmc::cpu)
  add_test(NAME test_sb_stream COMMAND test_sb_stream)
  set_tests_properties(test_sb_stream PROPERTIES LABELS "gpu" SKIP_RETURN_CODE 77)
  list(APPEND _sbmc_cuda_executables "$<TARGET_FILE:test_sb_stream>")

  add_executable(test_sb_graph gpu/test_sb_graph.cu)
  set_target_properties(test_sb_graph PROPERTIES RUNTIME_OUTPUT_DIRECTORY
                                                "${CMAKE_CURRENT_BINARY_DIR}/gpu")
  target_compile_definitions(test_sb_graph PRIVATE
                             "SBMC_TEST_DATA_DIR=\"${CMAKE_CURRENT_SOURCE_DIR}/data\""
                             "SBMC_DATA_DIR=\"${PROJECT_SOURCE_DIR}/data\""
                             "SBMC_STRICT_FP_BUILD=$<BOOL:${SBMC_STRICT_FP}>")
  if(SBMC_WITH_TILE)
    target_compile_definitions(test_sb_graph PRIVATE SBMC_WITH_TILE)
  endif()
  target_link_libraries(test_sb_graph PRIVATE sbmc::flags sbmc::cuda_rpath sbmc::gpu sbmc::cpu)
  add_test(NAME test_sb_graph COMMAND test_sb_graph)
  set_tests_properties(test_sb_graph PROPERTIES LABELS "gpu" SKIP_RETURN_CODE 77)
  list(APPEND _sbmc_cuda_executables "$<TARGET_FILE:test_sb_graph>")

  add_executable(test_dense_gen gpu/test_dense_gen.cu)
  set_target_properties(test_dense_gen PROPERTIES RUNTIME_OUTPUT_DIRECTORY
                                                 "${CMAKE_CURRENT_BINARY_DIR}/gpu")
  target_link_libraries(test_dense_gen PRIVATE sbmc::flags sbmc::cuda_rpath sbmc::gpu)
  add_test(NAME test_dense_gen COMMAND test_dense_gen)
  set_tests_properties(test_dense_gen PROPERTIES LABELS gpu SKIP_RETURN_CODE 77)
  list(APPEND _sbmc_cuda_executables "$<TARGET_FILE:test_dense_gen>")

  if(SBMC_ENABLE_MPI)
    add_executable(test_m1 multi/test_m1.cpp)
    set_target_properties(test_m1 PROPERTIES RUNTIME_OUTPUT_DIRECTORY
                                             "${CMAKE_CURRENT_BINARY_DIR}/multi")
    target_compile_definitions(test_m1 PRIVATE "SBMC_DATA_DIR=\"${PROJECT_SOURCE_DIR}/data\"")
    target_link_libraries(test_m1 PRIVATE sbmc::flags sbmc::multi sbmc::cuda_rpath)
    foreach(_sbmc_np IN ITEMS 1 2 3)
      add_test(NAME test_m1_np${_sbmc_np}
        COMMAND "${MPIEXEC_EXECUTABLE}" "${MPIEXEC_NUMPROC_FLAG}" "${_sbmc_np}"
                ${SBMC_MPIEXEC_PREFLAGS} "$<TARGET_FILE:test_m1>" ${MPIEXEC_POSTFLAGS})
      set_tests_properties(test_m1_np${_sbmc_np} PROPERTIES
                           LABELS "gpu;mpi" SKIP_RETURN_CODE 77 PROCESSORS "${_sbmc_np}")
    endforeach()
    add_executable(test_m2 multi/test_m2.cpp)
    set_target_properties(test_m2 PROPERTIES RUNTIME_OUTPUT_DIRECTORY
                                             "${CMAKE_CURRENT_BINARY_DIR}/multi")
    target_compile_definitions(test_m2 PRIVATE "SBMC_DATA_DIR=\"${PROJECT_SOURCE_DIR}/data\"")
    target_link_libraries(test_m2 PRIVATE sbmc::flags sbmc::multi sbmc::cuda_rpath)
    function(sbmc_m2_test name np exchange)
      add_test(NAME "${name}"
        COMMAND "${MPIEXEC_EXECUTABLE}" "${MPIEXEC_NUMPROC_FLAG}" "${np}"
                ${SBMC_MPIEXEC_PREFLAGS} "$<TARGET_FILE:test_m2>" ${MPIEXEC_POSTFLAGS}
                --exchange "${exchange}")
      set_tests_properties("${name}" PROPERTIES LABELS "gpu;mpi" SKIP_RETURN_CODE 77
                            PROCESSORS "${np}")
    endfunction()
    foreach(_sbmc_np IN ITEMS 1 2 3)
      sbmc_m2_test(test_m2_np${_sbmc_np} "${_sbmc_np}" mpi)
    endforeach()
    if(SBMC_ENABLE_NCCL)
      sbmc_m2_test(test_m2_nccl_np1 1 nccl)
    endif()
    list(APPEND _sbmc_cuda_executables "$<TARGET_FILE:test_m2>")
    string(JOIN " " _sbmc_mpi_preflags ${SBMC_MPIEXEC_PREFLAGS})
    string(JOIN " " _sbmc_mpi_postflags ${MPIEXEC_POSTFLAGS})
    sbmc_add_python_test(test_sbmc_multi "gpu;mpi;apps"
      WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}"
      ARGS "--multi" "$<TARGET_FILE:sbmc_multi>" "--run" "$<TARGET_FILE:sbmc_run>"
           "--mpiexec" "${MPIEXEC_EXECUTABLE}" "--np-flag=${MPIEXEC_NUMPROC_FLAG}"
           "--preflags=${_sbmc_mpi_preflags}" "--postflags=${_sbmc_mpi_postflags}"
           "--gset" "${PROJECT_SOURCE_DIR}/data/gset/G1"
           "--workdir" "${CMAKE_CURRENT_BINARY_DIR}/multi")
    set_tests_properties(test_sbmc_multi PROPERTIES PROCESSORS 2)
    list(APPEND _sbmc_cuda_executables "$<TARGET_FILE:test_m1>" "$<TARGET_FILE:sbmc_multi>")
  endif()

  # test_gpu_telemetry (tools, no GPU): GpuSampler with fake nvidia-smi scripts, written to
  # <build>/tests/telemetry/.
  add_executable(test_gpu_telemetry gpu/test_gpu_telemetry.cpp)
  set_target_properties(test_gpu_telemetry PROPERTIES RUNTIME_OUTPUT_DIRECTORY
                                                      "${CMAKE_CURRENT_BINARY_DIR}/gpu")
  target_compile_definitions(test_gpu_telemetry
    PRIVATE "SBMC_TEST_WORKDIR=\"${CMAKE_CURRENT_BINARY_DIR}/telemetry\"")
  target_link_libraries(test_gpu_telemetry PRIVATE sbmc::flags sbmc::gpu doctest)
  add_test(NAME test_gpu_telemetry COMMAND test_gpu_telemetry)
  set_tests_properties(test_gpu_telemetry PROPERTIES LABELS "tools")
  list(APPEND _sbmc_cuda_executables "$<TARGET_FILE:test_gpu_telemetry>")

  # sbmc_bench (apps/): its command line, its output files and the rows of all --quick and of
  # layout --quick with the G-set of data/gset/ (test_sbmc_bench, gpu, files in
  # <build>/tests/bench/); the instructions of its compute kernels in the SASS of every
  # architecture of the preset (check_bench_sass, probe, no GPU).
  sbmc_add_python_test(test_sbmc_bench gpu
                       ARGS "--tool" "$<TARGET_FILE:sbmc_bench>"
                            "--gset" "${PROJECT_SOURCE_DIR}/data/gset"
                            "--workdir" "${CMAKE_CURRENT_BINARY_DIR}/bench")
  add_test(NAME check_bench_sass
           COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/scripts/check_bench_sass.sh"
                   "${CUDAToolkit_BIN_DIR}/cuobjdump" "$<TARGET_FILE:sbmc_bench>"
                   ${CMAKE_CUDA_ARCHITECTURES})
  set_tests_properties(check_bench_sass PROPERTIES LABELS "probe" SKIP_RETURN_CODE 77)
  list(APPEND _sbmc_cuda_executables "$<TARGET_FILE:sbmc_bench>" "$<TARGET_FILE:sbmc_run>")

  # Every CUDA executable of the build must find the CUDA libraries through RPATH (a folder with
  # libcudart.so.13) and have no RUNPATH. Skipped (77) when readelf is missing.
  add_test(NAME test_cuda_rpath
           COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/scripts/check_rpath.sh"
                   ${_sbmc_cuda_executables})
  set_tests_properties(test_cuda_rpath PROPERTIES LABELS "tools" SKIP_RETURN_CODE 77)
endif()
