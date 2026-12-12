#pragma once

#include <sbmc/instance.hpp>

namespace sbmc {

// Convert a probability to the exclusive upper bound on a 32-bit Philox word.
std::uint64_t density_threshold(double p);
Graph diluted_spin_glass(std::int64_t n, std::uint64_t seed, std::uint64_t threshold);

struct CsrInt8 {
  std::int64_t rows = 0;
  std::vector<std::int32_t> offsets;
  std::vector<std::int32_t> columns;
  std::vector<std::int8_t> values;
};

// Symmetric J = -w. Padding rows and columns are empty.
CsrInt8 csr_int8(const Graph& g, std::int64_t rows);

}  // namespace sbmc
