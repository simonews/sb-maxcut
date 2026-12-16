// C4: only these functions require AVX-VNNI. The feature check runs at the normal ISA.
#include <sbmc/sb_openmp.hpp>

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#if SBMC_HAS_AVXVNNI
#include <immintrin.h>
#endif

namespace sbmc {

bool sb_vnni_available() noexcept {
#if SBMC_HAS_AVXVNNI
  return __builtin_cpu_supports("avxvnni") && __builtin_cpu_supports("avx2");
#else
  return false;
#endif
}

namespace detail {

// Dense rows, ceil(n/4) groups, zero-padded J, aligned u, 32 outputs per row. Each lane
// accumulates at most 2 * 32768 * 127 in magnitude, including every partial sum.
#if SBMC_HAS_AVXVNNI
namespace {

// The four bytes J[4g..4g+3] of a row in every 32-bit element. memcpy keeps the load
// alias-safe; x86 is little-endian.
__attribute__((target("avx2,avxvnni"))) inline __m256i weights(const std::int8_t* row,
                                                               std::size_t g) noexcept {
  std::int32_t w;
  std::memcpy(&w, row + 4 * g, sizeof(w));
  return _mm256_set1_epi32(w);
}

__attribute__((target("avx2,avxvnni"))) inline void store(std::int32_t* out, __m256i a, __m256i b,
                                                          __m256i c, __m256i d,
                                                          std::int32_t sum) noexcept {
  const __m256i correction = _mm256_set1_epi32(sum);
  auto* dst = reinterpret_cast<__m256i*>(out);
  _mm256_storeu_si256(dst, _mm256_sub_epi32(a, correction));
  _mm256_storeu_si256(dst + 1, _mm256_sub_epi32(b, correction));
  _mm256_storeu_si256(dst + 2, _mm256_sub_epi32(c, correction));
  _mm256_storeu_si256(dst + 3, _mm256_sub_epi32(d, correction));
}

}  // namespace

__attribute__((target("avx2,avxvnni"))) void vnni_row(const std::int8_t* row, std::size_t groups,
                                                      const std::uint8_t* u, std::int32_t sum,
                                                      std::int32_t* out) noexcept {
  static_assert(kSbOpenmpReplicasPerBlock == 32);
  __m256i a = _mm256_setzero_si256();
  __m256i b = a, c = a, d = a;
  for (std::size_t g = 0; g < groups; ++g) {
    const __m256i j = weights(row, g);
    const auto* v = reinterpret_cast<const __m256i*>(u + 128 * g);
    a = _mm256_dpbusd_avx_epi32(a, _mm256_load_si256(v), j);
    b = _mm256_dpbusd_avx_epi32(b, _mm256_load_si256(v + 1), j);
    c = _mm256_dpbusd_avx_epi32(c, _mm256_load_si256(v + 2), j);
    d = _mm256_dpbusd_avx_epi32(d, _mm256_load_si256(v + 3), j);
  }
  store(out, a, b, c, d, sum);
}

// Two rows share every load of u: half the traffic of u per row, eight accumulators, 14 of the
// 16 YMM registers (1.7 times the throughput of vnni_row for n >= 1000, measured in the review
// of F20-R4; three or four rows gave no more).
__attribute__((target("avx2,avxvnni"))) void vnni_rows2(const std::int8_t* row0,
                                                        const std::int8_t* row1, std::size_t groups,
                                                        const std::uint8_t* u, std::int32_t sum0,
                                                        std::int32_t sum1,
                                                        std::int32_t* out) noexcept {
  __m256i a0 = _mm256_setzero_si256();
  __m256i b0 = a0, c0 = a0, d0 = a0, a1 = a0, b1 = a0, c1 = a0, d1 = a0;
  for (std::size_t g = 0; g < groups; ++g) {
    const __m256i j0 = weights(row0, g);
    const __m256i j1 = weights(row1, g);
    const auto* v = reinterpret_cast<const __m256i*>(u + 128 * g);
    __m256i x = _mm256_load_si256(v);
    a0 = _mm256_dpbusd_avx_epi32(a0, x, j0);
    a1 = _mm256_dpbusd_avx_epi32(a1, x, j1);
    x = _mm256_load_si256(v + 1);
    b0 = _mm256_dpbusd_avx_epi32(b0, x, j0);
    b1 = _mm256_dpbusd_avx_epi32(b1, x, j1);
    x = _mm256_load_si256(v + 2);
    c0 = _mm256_dpbusd_avx_epi32(c0, x, j0);
    c1 = _mm256_dpbusd_avx_epi32(c1, x, j1);
    x = _mm256_load_si256(v + 3);
    d0 = _mm256_dpbusd_avx_epi32(d0, x, j0);
    d1 = _mm256_dpbusd_avx_epi32(d1, x, j1);
  }
  store(out, a0, b0, c0, d0, sum0);
  store(out + kSbOpenmpReplicasPerBlock, a1, b1, c1, d1, sum1);
}
#else
void vnni_row(const std::int8_t*, std::size_t, const std::uint8_t*, std::int32_t,
              std::int32_t*) noexcept {
  std::abort();  // Unreachable: the public entry rejects this build before allocation.
}

void vnni_rows2(const std::int8_t*, const std::int8_t*, std::size_t, const std::uint8_t*,
                std::int32_t, std::int32_t, std::int32_t*) noexcept {
  std::abort();  // Unreachable, as vnni_row.
}
#endif

}  // namespace detail
}  // namespace sbmc
