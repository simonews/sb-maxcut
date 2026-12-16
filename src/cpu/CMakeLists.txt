# CPU solvers: sbmc_cpu (alias sbmc::cpu). Phase 04: the sequential reference C0 of simulated
# bifurcation (sb_sequential.cpp). Phase 05: C1, simulated bifurcation with OpenMP over blocks of
# replicas and SIMD over the replicas of a block (sb_openmp.cpp), and the exact solution by
# Gray-code enumeration C3 (bruteforce.cpp), parallel with OpenMP. Phase 06: the sequential
# reference of simulated annealing (sa_sequential.cpp) and C2, simulated annealing with OpenMP over
# blocks of replicas and SIMD over the replicas of a block (sa_openmp.cpp). OpenMP directives only
# in sb_openmp.cpp, sa_openmp.cpp and bruteforce.cpp: sb_sequential.cpp and sa_sequential.cpp stay
# without directives of their own.

add_library(sbmc_cpu STATIC sb_sequential.cpp sb_openmp.cpp sa_sequential.cpp sa_openmp.cpp
  bruteforce.cpp sb_vnni.cpp)
add_library(sbmc::cpu ALIAS sbmc_cpu)
target_link_libraries(sbmc_cpu PUBLIC sbmc::core PRIVATE sbmc::flags OpenMP::OpenMP_CXX)

# Compile-only probe: no AVX-VNNI instruction runs at configure time. Keep all other
# sources at the preset ISA, including on MinGW and on hosts without AVX-VNNI.
include(CheckCXXSourceCompiles)
check_cxx_source_compiles([=[
  #if !defined(__x86_64__) || !(defined(__GNUC__) || defined(__clang__))
  #error Unsupported AVX-VNNI target
  #endif
  #include <immintrin.h>
  __attribute__((target("avx2,avxvnni"))) __m256i dot(__m256i a) {
    return _mm256_dpbusd_avx_epi32(a, a, a);
  }
  int main() { return __builtin_cpu_supports("avxvnni") ? 0 : 1; }
]=] SBMC_HAS_AVXVNNI)
set_source_files_properties(sb_vnni.cpp PROPERTIES
  COMPILE_DEFINITIONS "SBMC_HAS_AVXVNNI=$<BOOL:${SBMC_HAS_AVXVNNI}>")
if(SBMC_HAS_AVXVNNI)
  set_source_files_properties(sb_vnni.cpp PROPERTIES COMPILE_OPTIONS "-mno-avx512f")
endif()
