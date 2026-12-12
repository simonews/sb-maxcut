# Phase 16: the multi-GPU driver library (built only with SBMC_ENABLE_MPI). multi.hpp and
# multi.cpp hold M1, the replica decomposition: one MPI rank per GPU, the whole J on every GPU, a
# contiguous range of global replicas per rank, the existing GPU variants unchanged, and the
# results gathered on rank 0. The target is sbmc_multi_lib (alias sbmc::multi), so that the name
# sbmc_multi stays free for the executable of apps/. Its header is internal ("multi/multi.hpp",
# include folder src/) and includes <mpi.h>: no MPI type enters the public headers.
# M2 partitions rows and uses the existing G2 step kernels. NCCL is optional even with MPI.
add_library(sbmc_multi_lib STATIC multi.cpp m2.cpp m2.cu exchange.cpp)
add_library(sbmc::multi ALIAS sbmc_multi_lib)
target_include_directories(sbmc_multi_lib PUBLIC "${PROJECT_SOURCE_DIR}/src")
target_link_libraries(sbmc_multi_lib PUBLIC sbmc::gpu MPI::MPI_CXX PRIVATE sbmc::flags
                                       OpenMP::OpenMP_CXX)
target_compile_definitions(sbmc_multi_lib PUBLIC SBMC_WITH_NCCL=$<BOOL:${SBMC_ENABLE_NCCL}>)
if(SBMC_ENABLE_NCCL)
  target_link_libraries(sbmc_multi_lib PUBLIC sbmc::nccl)
  target_compile_definitions(sbmc_multi_lib PUBLIC "SBMC_NCCL_VERSION=\"${_nccl_version}\"")
endif()
