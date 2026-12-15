// M2 and M3: row decomposition of G2. Internal to the MPI build. J_loc is row-major
// N_loc x N_pad. Local x, y, best and F are column-major N_loc x R. Each S[k] holds
// C replica blocks of p rank slices, each column-major N_loc x R_c, R_c = R / C.
// Padding is zero throughout.
#pragma once

#include "gpu/sb_fp32.hpp"
#include "multi/exchange.hpp"

namespace sbmc::multi {

struct M2Layout {
  std::int64_t padded, rows, first, real;

  // Element offset of rank h in either sign buffer. Valid h and R, O(1), local.
  std::int64_t offset(int h, int replicas) const noexcept { return h * rows * replicas; }

  // M3 sign offset in elements and exchange count in bytes per rank. Valid block, rank
  // and block width rc = R / C. Every column contains whole words, even on empty ranks.
  std::int64_t slice(int c, int h, int rc) const noexcept {
    return c * padded * rc + offset(h, rc);
  }
  std::size_t count(int rc, bool bits) const noexcept { return rows * rc / (bits ? 8 : 1); }
};

// Local, O(1). For n positive spins and rank in [0,size), N_pad is the least multiple of
// 128 * size covering n. rows = N_loc = N_pad / size. real may be zero. InvalidArgument
// for invalid inputs or N_pad > INT32_MAX.
M2Layout m2_layout(std::int64_t n, int size, int rank);

// T4 cuBLASLt failed on local J spans from 3.21e9 bytes (suspected 2^31 boundary).
// Keep each A descriptor below the largest verified span of 1.61e9 bytes on those GPUs.
inline constexpr std::int64_t kM2PanelBytes = std::int64_t{1} << 30;

struct M2Panels {
  std::int64_t rows, count, rest;
};

// Valid layout and nonnegative limit. Local, O(1). Round down to a multiple of 128 rows,
// with at least one such tile. Zero disables splitting for diagnostics only.
M2Panels m2_panels(M2Layout layout, std::int64_t panel_bytes);

// replica_blocks = C divides R. sign_bits packs only the wire representation, with the
// same [block][rank] order as S. Defaults keep M2's single stream and original run loop.
struct M2Options {
  gpu::SbGpuOptions gpu;
  bool gather_spins = false;
  bool gather_final_state = false;
  int fail_rank = -1;
  std::int64_t panel_bytes = kM2PanelBytes;
  int replica_blocks = 1;
  bool sign_bits = false;
};

// Collective on ctx.comm with identical inputs and an exchange built for R_c replicas
// and layout.count(R_c, sign_bits) bytes. Require C >= 1 and R a multiple of C.
// M3 preserves G2 bit for bit: replicas are independent and each reduction is integral.
// Compute waits for ready[c], then records updated[c]. A single communication stream waits
// for updated[c], exchanges and balances, then records ready[c]. For C > 1 enqueue the next
// product before entering the current exchange, including across step boundaries.
// comm_ms sums exchange intervals per rank, some of which can overlap computation.
// Global replicas and first_replica on every rank. Before communication: G2 checks (a)-(g)
// with ctx.device and no dense size cap, trace_steps == 0, null gpu.report, fail_rank in
// [-1,size), replica indices in uint32, N_pad in int32 (InvalidArgument, "run_m2: ").
// Require panel_bytes >= 0 and 4 N_loc R <= INT32_MAX for the field and sign block spans.
// To avoid large cuBLASLt A spans on T4, use ceil(N_loc / P) calls per block instead of one,
// P = m2_panels(...).rows. Panels write disjoint rows with the original leading dimensions.
// Device, free memory, setup and injected failures follow run_m1's collective error protocol.
// Only a failure inside the step loop (including final evaluation) calls MPI_Abort: another
// rank can already be in the next collective. A check discrepancy throws Error everywhere.
// Rank zero receives G2's bitwise results, best_spins only if requested, final_x and final_y
// only if both gather_final_state and keep_final_state. Others return empty. Phase times
// and run-only exchange time are maxima. solve_ms runs from the barrier through the gathers.
// Per step O(N_pad^2 R / size) work and O(N_pad R) exchange. For dense instances each rank
// also computes total_weight and, if automatic, auto_c0 on the host in O(n^2) during prep
// (potentially tens of seconds at n = 150000). Direct checks regenerate couplings on demand.
M1Result run_m2(const Context& ctx, Exchange& ex, const Instance& inst, const SbParams& params,
                const M2Options& options, int trace_steps = 0);

namespace detail {

// Decode element e of a gathered block (0 <= e < N_pad * rc). A zero bit can be
// either +1 or padding. Recover the owning rank and its global row to distinguish them.
SBMC_HD inline std::int8_t m3_sign(std::uint32_t word, std::int64_t e, std::int64_t rows, int rc,
                                   std::int64_t n) {
  const auto owner = e / (rows * rc);
  return owner * rows + e % rows >= n ? 0 : 1 - 2 * static_cast<int>((word >> (e % 32)) & 1);
}

// Enqueue the inverse of G4 packing for p gathered slices. Valid block buffers,
// O(N_pad * rc) work, GpuError on launch failure.
void launch_m3_unpack(const std::uint32_t* bits, std::int8_t* signs, M2Layout layout, int rc,
                      std::int64_t n, cudaStream_t stream);

struct M2Plan {
  M2Layout layout;
  std::int64_t total;
  float c0;
};

// Host portion of run_m2's preconditions, same order, cost and errors. Local even without CUDA.
M2Plan m2_plan(const Context& ctx, const Instance& inst, const SbParams& params,
               const M2Options& options, int trace_steps);

// Local asynchronous initialization on stream, O(N_loc R). Valid local state and global
// indices required. Initializes only this rank's sign blocks. GpuError on launch failure.
void launch_m2_init(const gpu::detail::SbInt8Device& d, std::uint64_t seed,
                    std::int64_t first_replica, std::int64_t first_row, int sms,
                    cudaStream_t stream);

// Local product, also used by PROD. Owns its handle and 32 MiB workspace. No collectives.
class BlockField {
 public:
  // Valid layout, R >= 1, 1..8 requested heuristics. GpuError on setup failure.
  BlockField(M2Layout layout, int replicas, int max_candidates,
             std::int64_t panel_bytes = kM2PanelBytes);
  // Remainder description for a valid candidate index. Local, O(1).
  const std::string& rest_algorithm(int k) const;
  ~BlockField();
  BlockField(const BlockField&) = delete;
  BlockField& operator=(const BlockField&) = delete;

  // Number of usable algorithms in heuristic order. Local, O(1).
  int candidates() const noexcept;

  // Enqueue the complete product on stream, candidate k in [0,candidates()). Valid buffers
  // as above, no concurrent use. O(N_loc N_pad R), GpuError on cuBLASLt failure.
  void run(int k, const std::int8_t* j, const std::int8_t* s, std::int32_t* f,
           cudaStream_t stream) const;

  // Same buffers and errors. Times three products after one warm-up per candidate on stream.
  // Waits for events. Returns the smallest index attaining the minimum time in the report.
  gpu::SbGpuReport tune(const std::int8_t* j, const std::int8_t* s, std::int32_t* f,
                        cudaStream_t stream) const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace detail
}  // namespace sbmc::multi
