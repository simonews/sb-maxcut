#include "gpu/dense_gen.hpp"

#include <algorithm>
#include <limits>

#include <sbmc/error.hpp>

#include "gpu/check.hpp"

namespace sbmc::gpu {
namespace {

__global__ void dense_gen_kernel(DenseSpinGlass g, std::int64_t begin, std::int64_t ld,
                                 std::int64_t quads, std::int8_t* out) {
  const auto first = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const auto stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
  for (auto k = first; k < quads; k += stride) {
    detail::dense_gen_quad(g, begin, ld, k, out);
  }
}

}  // namespace

void generate_dense_j_int8(const DenseSpinGlass& g, std::int64_t row_begin, std::int64_t row_end,
                           std::int64_t ld, std::int8_t* out, cudaStream_t stream) {
  constexpr auto limit = std::numeric_limits<std::int32_t>::max();
  if (g.n < 1 || g.n > limit) {
    throw InvalidArgument("generate_dense_j_int8: n must be in [1, 2^31 - 1]");
  }
  if (ld < g.n || ld > limit) {
    throw InvalidArgument("generate_dense_j_int8: ld must be in [n, 2^31 - 1]");
  }
  if (row_begin < 0 || row_end < row_begin || row_end > ld) {
    throw InvalidArgument("generate_dense_j_int8: expected 0 <= row_begin <= row_end <= ld");
  }
  if (row_end == row_begin) {
    return;
  }
  if (out == nullptr) {
    throw InvalidArgument("generate_dense_j_int8: out must be nonnull for a nonempty panel");
  }
  const auto quads = (row_end - row_begin) * ((ld + 3) / 4);
  constexpr int threads = 256;
  const auto blocks =
      static_cast<unsigned>(std::min<std::int64_t>(65535, (quads + threads - 1) / threads));
  dense_gen_kernel<<<blocks, threads, 0, stream>>>(g, row_begin, ld, quads, out);
  SBMC_CUDA_CHECK_LAUNCH();
}

}  // namespace sbmc::gpu
