// Kernels of the microbenchmarks of sbmc_bench (phase 08, E4: the roofs of the roofline), with
// their host launchers. Internal header of sbmc_gpu_bench; host code sees only the launchers.
//
// Every kernel but the empty one of the launch benchmark measures its own SM clock (decision U3):
// thread 0 of every block reads clock64() and %globaltimer at its start and, after a
// __syncthreads(), at its end, and writes them to clocks[blockIdx.x] (BlockClock). The MHz of a
// block is (clock_end - clock_begin) / (ns_end - ns_begin) * 1000 (sbmc_bench uses the blocks
// that last at least 20 us, since %globaltimer may advance in steps of 1 us).
//
// Grids are persistent: the blocks that fit at once on every SM (occupancy of the kernel) times
// the number of SMs, with grid-stride loops; kernel_shape() gives the shape of a kernel.
//
// Bandwidth: arrays of 32-bit words accessed as 128-bit vectors (the number of words is a multiple
// of 4). fill_iota writes data[j] = j; read sums all the words into *sum (64-bit atomics, one per
// warp); write stores data[j] = j ^ salt; copy stores dst[j] = src[j].
//
// Compute: kChains independent chains per thread (per warp for the tensor-core kernels), in
// registers, whose results are exact and are written out, so that the work cannot be removed:
// - ffma: a_q = __fmaf_rn(a_q, b, c), a_q starting at (t mod 1024) + q (t: global thread index);
//   with b = 1 and c = 1 every value is an integer below 2^24, so the result is exact; out[t] =
//   sum of the chains as a double. 2 operations per FMA.
// - dp4a: acc_q = __dp4a(x, y, acc_q), acc_q starting at 1000 q + (t mod 256), x the bytes
//   (x_bytes[0], x_bytes[1], x_bytes[2], (t mod 4) - 1), y the argument; out[t] = sum of the
//   chains (int64). 8 operations per DP4A.
// - popc: acc_q += __popc((base_q + i) ^ k) for i = 0 .. 2^m - 1, with base_q = bench_hash(8 t +
//   q + 1) << m and k = bench_hash(t ^ key): since base_q has its m low bits zero, the sum is
//   2^m popc((base_q ^ k) >> m) + m 2^(m - 1), exactly; out[t] = sum of the chains (uint32). One
//   word per POPC; 64 equivalent operations per word (32 products of +-1 and their sum).
// - imma: WMMA m16n16k16, s8 x s8 -> s32, A row-major and B column-major (16 x 16 each), 4
//   accumulators per warp filled with q = 0 .. 3, acc_q = A B + acc_q `iterations` times;
//   out[(w * 4 + q) * 256 + 16 i + j] (w: global warp index, row-major) = q + iterations (A B)_ij.
//   8192 operations per mma_sync.
// - hmma: the same with FP16 inputs and FP32 accumulators; with entries of A and B in {-1, 0, 1}
//   every value is an integer below 2^24, so the result is exact.
#pragma once

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>

#if defined(__CUDACC__)
#define SBMC_BENCH_HD __host__ __device__
#else
#define SBMC_BENCH_HD
#endif

namespace sbmc::gpu::bench {

inline constexpr int kChains = 8;              // chains per thread (ffma, dp4a, popc)
inline constexpr int kTensorAccumulators = 4;  // accumulators per warp (imma, hmma)
inline constexpr int kTileElements = 256;      // 16 x 16

struct BlockClock {
  long long clock_begin;
  long long clock_end;
  unsigned long long ns_begin;
  unsigned long long ns_end;
};

enum class Kernel { read, write, copy, ffma, dp4a, popc, imma, hmma, bmma, bmma256 };

struct Shape {
  int blocks = 0;
  int threads = 0;  // per block
  long long total_threads() const { return static_cast<long long>(blocks) * threads; }
  long long total_warps() const { return total_threads() / 32; }
};

// 32-bit mixing function shared by the popc kernel and its host check.
SBMC_BENCH_HD constexpr std::uint32_t bench_hash(std::uint32_t x) {
  x ^= x >> 16;
  x *= 0x7feb352du;
  x ^= x >> 15;
  x *= 0x846ca68bu;
  x ^= x >> 16;
  return x;
}

// Shape of a kernel on a device with sm_count SMs (cudaOccupancyMaxActiveBlocksPerMultiprocessor
// on the current device).
Shape bandwidth_kernel_shape(Kernel kernel, int sm_count);
Shape compute_kernel_shape(Kernel kernel, int sm_count);
inline Shape kernel_shape(Kernel kernel, int sm_count) {
  switch (kernel) {
    case Kernel::read:
    case Kernel::write:
    case Kernel::copy:
      return bandwidth_kernel_shape(kernel, sm_count);
    default:
      return compute_kernel_shape(kernel, sm_count);
  }
}

// Bandwidth. words: a multiple of 4.
void fill_iota(Shape shape, std::uint32_t* data, std::size_t words, cudaStream_t stream);
void launch_read(Shape shape, const std::uint32_t* data, std::size_t words, unsigned long long* sum,
                 BlockClock* clocks, cudaStream_t stream);
void launch_write(Shape shape, std::uint32_t* data, std::size_t words, std::uint32_t salt,
                  BlockClock* clocks, cudaStream_t stream);
void launch_copy(Shape shape, std::uint32_t* destination, const std::uint32_t* source,
                 std::size_t words, BlockClock* clocks, cudaStream_t stream);

// Compute. out: one value per thread (ffma, dp4a, popc) or 4 tiles per warp (imma, hmma).
void launch_ffma(Shape shape, float b, float c, int iterations, double* out, BlockClock* clocks,
                 cudaStream_t stream);
void launch_dp4a(Shape shape, int x_bytes, int y, int iterations, long long* out,
                 BlockClock* clocks, cudaStream_t stream);
void launch_popc(Shape shape, std::uint32_t key, int log2_iterations, std::uint32_t* out,
                 BlockClock* clocks, cudaStream_t stream);
// Binary MMA: eight independent fragments per warp. Output is [thread][q][entry],
// two entries for K=128, four for K=256. Every word of A is a and of B is b.
// Expected entry e: q + e + iterations * (K / 32) * popcount(a ^ b).
int bmma256_version();
void launch_bmma(Shape shape, bool wide, unsigned a, unsigned b, int iterations, int* out,
                 BlockClock* clocks, cudaStream_t stream);
void launch_imma(Shape shape, const std::int8_t* a, const std::int8_t* b, int iterations,
                 std::int32_t* out, BlockClock* clocks, cudaStream_t stream);
// a and b: the bits of FP16 values.
void launch_hmma(Shape shape, const std::uint16_t* a, const std::uint16_t* b, int iterations,
                 float* out, BlockClock* clocks, cudaStream_t stream);

// Launch: an empty kernel, <<<1, 32>>>.
void launch_empty(cudaStream_t stream);

}  // namespace sbmc::gpu::bench
