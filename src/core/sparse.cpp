#include <sbmc/error.hpp>
#include <sbmc/philox.hpp>
#include <sbmc/sparse.hpp>

#include <cmath>
#include <limits>
#include <numeric>

namespace sbmc {
namespace {
constexpr auto full = std::uint64_t{1} << 32;
constexpr auto max_index = std::numeric_limits<std::int32_t>::max();

template <bool Fill>
std::size_t sample_row(std::uint32_t i, std::int64_t n, std::uint64_t seed, std::uint64_t limit,
                       std::vector<Edge>& edges, std::size_t pos) {
  for (std::int64_t base = (i + 1) & ~3u; base < n; base += 4) {
    const auto block = static_cast<std::uint64_t>(base) / 4;
    const auto p = stream_block(seed, RngDomain::edge_presence, i, block);
    const std::uint32_t presence[] = {p.x, p.y, p.z, p.w};
    U32x4 w{};
    if constexpr (Fill) {
      w = stream_block(seed, RngDomain::couplings, i, block);
    }
    const std::uint32_t signs[] = {w.x, w.y, w.z, w.w};
    for (int k = 0; k < 4; ++k) {
      const auto j = base + k;
      if (j > i && j < n && presence[k] < limit) {
        if constexpr (Fill) {
          edges[pos] = {static_cast<int>(i), static_cast<int>(j), -coupling_from_word(signs[k])};
        }
        ++pos;
      }
    }
  }
  return pos;
}
}  // namespace

std::uint64_t density_threshold(double p) {
  if (!(p > 0 && p <= 1)) {
    throw InvalidArgument("density_threshold: p must be finite and in (0, 1]");
  }
  const auto t = static_cast<std::uint64_t>(std::ldexp(p, 32));
  if (t == 0) {
    throw InvalidArgument("density_threshold: p gives a zero threshold");
  }
  return t;
}

Graph diluted_spin_glass(std::int64_t n, std::uint64_t seed, std::uint64_t threshold) {
  if (n < 1 || n > max_index) {
    throw InvalidArgument("diluted_spin_glass: n must be in [1, 2^31 - 1]");
  }
  if (threshold == 0 || threshold > full) {
    throw InvalidArgument("diluted_spin_glass: threshold must be in [1, 2^32]");
  }
  Graph g{n, {}};
  std::vector<std::size_t> offsets(n + 1);
#pragma omp parallel for schedule(dynamic, 8)
  for (std::int64_t i = 0; i < n; ++i) {
    offsets[i + 1] = sample_row<false>(i, n, seed, threshold, g.edges, 0);
  }
  std::partial_sum(offsets.begin(), offsets.end(), offsets.begin());
  g.edges.resize(offsets.back());
#pragma omp parallel for schedule(dynamic, 8)
  for (std::int64_t i = 0; i < n; ++i) {
    sample_row<true>(i, n, seed, threshold, g.edges, offsets[i]);
  }
  return g;
}

CsrInt8 csr_int8(const Graph& g, std::int64_t rows) {
  if (g.n < 1 || g.n > max_index || rows < g.n || rows > max_index) {
    throw InvalidArgument("csr_int8: expected 1 <= n <= rows <= 2^31 - 1");
  }
  if (g.edges.size() > static_cast<std::size_t>(max_index / 2)) {
    throw InvalidArgument("csr_int8: nnz exceeds 2^31 - 1");
  }
  Edge prev{-1, -1, 0};
  for (auto e : g.edges) {
    if (e.u < 0 || e.v >= g.n || e.u >= e.v || e.u < prev.u || (e.u == prev.u && e.v <= prev.v)) {
      throw InvalidArgument("csr_int8: invalid or unordered edge");
    }
    if (e.w == 0 || e.w < -127 || e.w > 127) {
      throw InvalidArgument("csr_int8: weights must satisfy 1 <= |w| <= 127");
    }
    prev = e;
  }
  CsrInt8 a;
  a.rows = rows;
  a.offsets.resize(rows + 1);
  for (auto e : g.edges) {
    ++a.offsets[e.u + 1];
    ++a.offsets[e.v + 1];
  }
  std::partial_sum(a.offsets.begin(), a.offsets.end(), a.offsets.begin());
  auto next = a.offsets;
  a.columns.resize(a.offsets.back());
  a.values.resize(a.columns.size());
  for (auto e : g.edges) {
    const auto forward = next[e.u]++;
    const auto reverse = next[e.v]++;
    a.columns[forward] = e.v;
    a.columns[reverse] = e.u;
    a.values[forward] = a.values[reverse] = static_cast<std::int8_t>(-e.w);
  }
  return a;
}
}  // namespace sbmc
