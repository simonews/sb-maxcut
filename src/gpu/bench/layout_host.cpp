// Host side of sbmc_bench layout (src/gpu/bench/layout.hpp): parameters, checked elements, the
// CSR of a graph and the exact references of the products and of the packing.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <span>
#include <utility>
#include <vector>

#include <sbmc/error.hpp>
#include <sbmc/instance.hpp>
#include <sbmc/sb.hpp>

#include "gpu/bench/layout.hpp"

namespace sbmc::gpu::bench {

std::int32_t field_bound(std::int64_t n) {
  const auto root = static_cast<std::int32_t>(std::ceil(std::sqrt(static_cast<double>(n))));
  return 2 * std::max<std::int32_t>(1, root);
}

std::pair<std::int64_t, std::int64_t> sample_element(int k, std::int64_t n_pad, int replicas) {
  const auto index = static_cast<std::uint32_t>(k);
  const std::uint32_t row_word = layout_word(DataStream::sample, index, 0);
  const std::uint32_t replica_word = layout_word(DataStream::sample, index, 1);
  return {static_cast<std::int64_t>(row_word % static_cast<std::uint64_t>(n_pad)),
          static_cast<std::int64_t>(replica_word % static_cast<std::uint32_t>(replicas))};
}

UpdateParams update_params(std::int64_t n) {
  UpdateParams params;
  params.p = 0.5f;
  params.dt = 1.25f;
  params.dt_a0 = params.dt * 1.0f;
  params.c0 = static_cast<float>(0.5 / std::sqrt(static_cast<double>(n)));
  return params;
}

HostCsr csr_of(const Graph& g) {
  HostCsr csr;
  csr.n = g.n;
  const auto n = static_cast<std::size_t>(g.n);
  csr.offsets.assign(n + 1, 0);
  for (const Edge& e : g.edges) {
    ++csr.offsets[static_cast<std::size_t>(e.u) + 1];
    ++csr.offsets[static_cast<std::size_t>(e.v) + 1];
  }
  for (std::size_t i = 0; i < n; ++i) {
    csr.offsets[i + 1] += csr.offsets[i];
  }
  const auto nnz = static_cast<std::size_t>(csr.offsets[n]);
  csr.columns.resize(nnz);
  csr.values.resize(nnz);
  // Row i: first the entries of the edges (u, i), u < i, then those of the edges (i, v), v > i;
  // edges in increasing (u, v) give both groups in increasing column order.
  std::vector<std::int32_t> lower(n, 0);
  for (const Edge& e : g.edges) {
    ++lower[static_cast<std::size_t>(e.v)];
  }
  std::vector<std::int32_t> low_cursor(csr.offsets.begin(), csr.offsets.end() - 1);
  std::vector<std::int32_t> high_cursor(n);
  for (std::size_t i = 0; i < n; ++i) {
    high_cursor[i] = csr.offsets[i] + lower[i];
  }
  for (const Edge& e : g.edges) {
    const auto u = static_cast<std::size_t>(e.u);
    const auto v = static_cast<std::size_t>(e.v);
    const auto at_u = static_cast<std::size_t>(high_cursor[u]++);
    csr.columns[at_u] = e.v;
    csr.values[at_u] = -e.w;
    const auto at_v = static_cast<std::size_t>(low_cursor[v]++);
    csr.columns[at_v] = e.u;
    csr.values[at_v] = -e.w;
  }
  return csr;
}

std::vector<std::int8_t> sign_column(std::int64_t n, std::int64_t n_pad, std::int64_t r) {
  std::vector<std::int8_t> s(static_cast<std::size_t>(n_pad), 0);
  for (std::int64_t i = 0; i < n; ++i) {
    s[static_cast<std::size_t>(i)] = sign_value(r, i);
  }
  return s;
}

std::int64_t dense_row_times(std::span<const std::int8_t> j_rows, std::int64_t n_pad,
                             std::int64_t i, std::span<const std::int8_t> s) {
  const std::int8_t* const row = j_rows.data() + i * n_pad;
  std::int64_t sum = 0;
  for (std::int64_t j = 0; j < n_pad; ++j) {
    sum += std::int64_t{row[j]} * s[static_cast<std::size_t>(j)];
  }
  return sum;
}

std::vector<std::int64_t> dense_times(std::span<const std::int8_t> j_rows, std::int64_t n_pad,
                                      std::span<const std::int8_t> s) {
  if (static_cast<std::int64_t>(j_rows.size()) < n_pad * n_pad ||
      static_cast<std::int64_t>(s.size()) != n_pad) {
    throw InvalidArgument("dense_times: J or s has the wrong size");
  }
  std::vector<std::int64_t> f(static_cast<std::size_t>(n_pad));
  for (std::int64_t i = 0; i < n_pad; ++i) {
    f[static_cast<std::size_t>(i)] = dense_row_times(j_rows, n_pad, i, s);
  }
  return f;
}

std::int64_t sparse_row_times(const HostCsr& csr, std::int64_t i, std::span<const std::int8_t> s) {
  if (i >= csr.n) {
    return 0;
  }
  std::int64_t sum = 0;
  const auto first = static_cast<std::size_t>(csr.offsets[static_cast<std::size_t>(i)]);
  const auto last = static_cast<std::size_t>(csr.offsets[static_cast<std::size_t>(i) + 1]);
  for (std::size_t k = first; k < last; ++k) {
    sum += std::int64_t{csr.values[k]} * s[static_cast<std::size_t>(csr.columns[k])];
  }
  return sum;
}

std::vector<std::int64_t> sparse_times(const HostCsr& csr, std::int64_t n_pad,
                                       std::span<const std::int8_t> s) {
  if (static_cast<std::int64_t>(s.size()) != n_pad || csr.n > n_pad) {
    throw InvalidArgument("sparse_times: s has the wrong size");
  }
  std::vector<std::int64_t> f(static_cast<std::size_t>(n_pad), 0);
  for (std::int64_t i = 0; i < csr.n; ++i) {
    f[static_cast<std::size_t>(i)] = sparse_row_times(csr, i, s);
  }
  return f;
}

bool update_agrees(float x0, float y0, float field, const UpdateParams& params, float x, float y,
                   double tolerance) {
  const auto near = [tolerance](float value, float reference) {
    return std::fabs(static_cast<double>(value) - static_cast<double>(reference)) <=
           tolerance * std::max(1.0, std::fabs(static_cast<double>(reference)));
  };
  float xr = x0;
  float yr = y0;
  sb_update(xr, yr, field, params.p, params.dt, params.c0, params.dt_a0);
  if (near(x, xr) && near(y, yr)) {
    return true;
  }
  // Steps 1 and 2 of sb_update, without the walls.
  const float y_free = y0 + params.dt * (params.c0 * field - params.p * x0);
  const float x_free = x0 + params.dt_a0 * y_free;
  if (std::fabs(std::fabs(static_cast<double>(x_free)) - 1.0) > tolerance) {
    return false;
  }
  const float wall = x_free < 0.0f ? -1.0f : 1.0f;
  return (x == wall && y == 0.0f) || (near(x, x_free) && near(y, y_free));
}

std::vector<std::uint32_t> pack_reference(Layout layout, std::span<const std::int8_t> s,
                                          std::int64_t n_pad, int replicas) {
  const std::int64_t per_replica = n_pad / 32;
  std::vector<std::uint32_t> words(static_cast<std::size_t>(per_replica * replicas), 0);
  for (std::int64_t r = 0; r < replicas; ++r) {
    for (std::int64_t w = 0; w < per_replica; ++w) {
      std::uint32_t bits = 0;
      for (std::int64_t k = 0; k < 32; ++k) {
        const std::int64_t at = layout_index(layout, 32 * w + k, r, n_pad, replicas);
        if (s[static_cast<std::size_t>(at)] < 0) {
          bits |= std::uint32_t{1} << k;
        }
      }
      words[static_cast<std::size_t>(r * per_replica + w)] = bits;
    }
  }
  return words;
}

}  // namespace sbmc::gpu::bench
