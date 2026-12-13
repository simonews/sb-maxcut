// The generator of the dense INT8 J on the GPU (phase 16).
#pragma once

#include <cuda_runtime_api.h>

#include <sbmc/instance.hpp>
#include <sbmc/philox.hpp>

namespace sbmc::gpu {

// Phase 16 (D4): rows [row_begin, row_end) of J of a DenseSpinGlass in INT8 on the device, with
// exactly the bytes of dense_rows_int8 on the host: out[(i - row_begin) * ld + j] = J_ij for
// i, j < n and i != j, 0 on the diagonal and in the padding (columns j >= n, rows i >= n).
// Asynchronous on stream; the caller owns out. Preconditions, checked before any launch
// (InvalidArgument, prefix "generate_dense_j_int8: "): 1 <= n <= 2^31 - 1, n <= ld <= 2^31 - 1,
// 0 <= row_begin <= row_end <= ld, out not null for a non-empty panel; an empty panel launches
// nothing. Used by M2 (F16-C2) for the rows of each rank.
void generate_dense_j_int8(const DenseSpinGlass& g, std::int64_t row_begin, std::int64_t row_end,
                           std::int64_t ld, std::int8_t* out, cudaStream_t stream);

namespace detail {

// One thread owns a quartet of consecutive columns. In a diagonal quartet, only the upper
// entries share the row stream. Lower entries take word i of their respective column streams.
SBMC_HD inline void dense_gen_quad(const DenseSpinGlass& g, std::int64_t begin, std::int64_t ld,
                                   std::int64_t quad, std::int8_t* out) {
  const auto stride = (ld + 3) / 4;
  const auto tile_row = quad / stride;
  const auto i = begin + tile_row;
  const auto col = 4 * (quad % stride);
  U32x4 words{};
  if (i < g.n && col < g.n && col + 3 > i && i + 1 < g.n) {
    words = stream_block(g.seed, RngDomain::couplings, static_cast<std::uint32_t>(i), col / 4);
  }
  for (int k = 0; k < 4; ++k) {
    const auto j = col + k;
    if (j >= ld) {
      break;
    }
    std::int8_t value = 0;
    if (i < g.n && j < g.n && i != j) {
      if (j < i) {
        value = coupling_from_word(
            stream_word(g.seed, RngDomain::couplings, static_cast<std::uint32_t>(j), i));
      } else {
        const auto word = k < 2 ? (k == 0 ? words.x : words.y) : (k == 2 ? words.z : words.w);
        value = coupling_from_word(word);
      }
    }
    out[tile_row * ld + j] = value;
  }
}

}  // namespace detail
}  // namespace sbmc::gpu
