// G1 (phase 09): dSB on the GPU in FP32, with the SGEMM of cuBLAS for the field and a kernel for
// the update (reference document, sections 6, 10.2, 10.3 and 11). G2 (phase 10) shares the engine
// and uses the INT8/INT32 field product of cuBLASLt. Implemented in sbmc_gpu
// (src/gpu/sb_fp32.hpp, sb_fp32.cu, sb_fp32_host.cpp for the common engine; sb_int8.hpp and
// sb_int8_host.cpp for G2): defined only in the builds with
// SBMC_ENABLE_CUDA, in namespace sbmc::gpu. No CUDA type: the header is usable by C++ code that
// does not include CUDA headers.
//
// The engine keeps the N_pad x R matrices in column-major order (every replica contiguous) with
// N_pad = n rounded up to a multiple of 128 and zero padding rows. Step m: F = J s(m) with one
// cublasSgemm in FP32 (G1) or INT8 cuBLASLt (G2; J dense, N_pad x N_pad), then the update kernel
// (the energy term s_i F_i of every replica, the copy of the best signs, sb_update, the new
// signs), then one thread per replica for the energy balance. In dSB every partial sum of J s
// is an integer with |.| <= L = max_i sum_j |J_ij|. With L <= 2^24 the FP32 product is exact
// in any order of the sums, so F_i = (float)(sum_j J_ij s_j), as in C0.
//
// G4 (phase 12) is the third product of the same engine (D1): INT8 signs and INT32 field as G2,
// with F = J s computed on J and on the signs packed in bits, with XOR, AND and popcount in classic
// CUDA (src/gpu/sb_bits.hpp, sb_bits.cu, sb_bits_host.cpp). Encodings (D2), W = N_pad / 32 words
// per row, bit t of word w for column j = 32 w + t, b = the packed signs (bit = [s = -1]):
//   two_bit, any J in {-1, 0, +1}: v = [J = -1], m = [J != 0], degree_i = popc of row i of m,
//     F_i = degree_i - 2 sum_w popc(m_iw & (v_iw ^ b_w));
//   one_bit, every off-diagonal J = +-1 (DenseSpinGlass, complete Graph): v only,
//     F_i = (n - 1) - 2 (sum_w popc(v_iw ^ b_w) - b_i) for i < n, 0 for the padding rows.
// Both are exact integer counts (|F_i| <= n - 1), so G4 gives the field of G2 bit for bit and the
// engine gives the same results in every preset. The product is a GEMM with popcount in three
// configurations (D3), chosen in prep by a measurement, as the cuBLASLt algorithm of G2.
//
// G3 (phase 13) is the fourth product of the same engine, written in CUDA Tile C++ (D1: toolkit
// 13.4.3, -enable-tile, sm_89 only; src/gpu/sb_tile.hpp, sb_tile.cu, sb_tile_host.cpp). Signs and
// J in INT8 and field in INT32 as G2 (the same J, upload_dense_j_int8), F = J s with ct::mma
// (int8 x int8 -> int32 on the Tensor Cores). D3: one Tile kernel per step computes, for its tile
// of TM rows x TR replicas, the product (a loop over N_pad / TK that carries only the
// accumulator) and, on the accumulator, the epilogue of the step kernel of the engine (energy
// term with an int64 sum and a masked int64 atomic per replica, copy of the best signs, sb_update
// with the walls, new signs into the other buffer); F is never stored. The balance, the final
// evaluation (with the Tile product alone), the copy of the best signs and the final check are
// those of the engine. D4: two or three tile shapes TM x TR x TK fixed at compile time
// (kSbTileConfigs), chosen in prep by a measurement as the configurations of G4. Views: J
// row-major by row tiles; the column-major state by replica tiles, with extents (n, count of
// replicas of the tile) and column stride N_pad, so that the masked loads read 0 and the masked
// stores skip the padding rows and the replicas >= R. Exactness: every partial sum of a row of F
// has |.| <= L <= 2^31 - 1 (precondition (f)), so the saturating IMMA never saturates and the
// accumulator is the exact field of G2. D5: the update repeats the operations of sb_update in the
// same order; in the strict presets (--fmad=false also reaches the Tile code, and no FMA is
// formed) G3 gives the bits of C0 and of G2. With --fmad=true the front end of Tile may contract
// c0 F - p x differently from the SIMT kernel of the engine (FMA probes of phase 01), so in the
// production presets G3 and G2 may differ in the last bit of x and y and their trajectories may
// diverge: there the comparison is informative. Variant (c) of section 12.7 (tile_fused = false)
// uses the Tile product with the step kernel of the engine: the same exact F and the same
// kernels as G2, hence the bits of G2 in every preset.
//
// G3b and G3bc (phase 14) use classic INT8 WMMA on sm_75 and newer. Each CTA stages J rows
// and replica signs in shared memory. Five row-padded configurations and five 16-byte panel
// configurations feed the same INT32 accumulator. G3b fuses the update, G3bc emits the field.
//
// G9 (phase 20) reuses the one-bit layout of G4 and computes its counts with BMMA
// XOR + popcount, m8n8k128 or, with sm_80 and newer code, m16n8k256.
//
// G6 (phase 18): ballistic dynamics with J x in FP32, TF32, FP16 or BF16 via cuBLASLt.
// Accumulation, field and x/y are FP32. J sign(x) is a separate, exact energy product.
//
// G7 (phase 18), optional for G1-G6: capture all steps and the final evaluation on the
// engine stream. Preparation includes capture and instantiation (graph_ms). Run launches
// this graph once and waits for it. Initialization and checks stay outside the graph.
// G1 adds 32 MiB to (i) for a private cuBLAS workspace only when capture is enabled.
//
// O1 (phase 19): exact INT8 dSB with a resident prefix of J and pinned host panels.
// Two or three device slots overlap copies on a second stream with the panel products.
// Preparation includes placement, tuning and isolated timings. Run includes all step and
// final evaluation transfers. The device energy check, with its transfers, stays in check.
#pragma once

#include <cstdint>

#include <string>

#include <sbmc/instance.hpp>
#include <sbmc/sb.hpp>

namespace sbmc::gpu {

// Optional report, written only on successful return. G1: product "sgemm_fp32", algorithm "NN",
// candidates 1, chosen 0, tuning_ms 0. G2: product "lt_int8", algorithm "id=... tile=...
// splitk=... stages=...", candidates is the usable count, chosen its index in heuristic order,
// tuning_ms the selection duration (in prep). G4: product "popc_b1" or "popc_b2" (the effective
// encoding), algorithm the name of the chosen configuration, candidates the configurations
// measured (1 when bit_config forces one), chosen its index in the table of configurations (0..2),
// tuning_ms as G2. G3: product "tile_fused", variant (c) "tile_int8"; algorithm the name of the
// chosen tile shape (for example "64x64x32"), candidates the shapes measured (1 when tile_config
// forces one), chosen its index in kSbTileConfigs of src/gpu/sb_tile.hpp, tuning_ms as G2.
// G3b/G3bc: wmma_fused/wmma_int8, with the index and name in kSbWmmaConfigs.
// G5: spmm_int8, ALG1/ALG2/ALG3, usable candidate count, table index and tuning time.
// G6: lt_fp32, lt_tf32, lt_fp16 or lt_bf16, algorithm and candidate fields as for G2.
// G9: product "bmma_b1", algorithm the entry name in kSbBmmaConfigs, chosen its table
// index, candidates the number measured (1 if forced), tuning_ms included in prep.
struct SbGpuReport {
  std::string product;
  std::string algorithm;
  int candidates = 0;
  // G1: 0; G2: index among the usable candidates, in heuristic order; G4: index of the chosen
  // configuration in the table of configurations (kSbBitsConfigs of src/gpu/sb_bits.hpp); G3:
  // index of the chosen tile shape (kSbTileConfigs of src/gpu/sb_tile.hpp).
  int chosen = 0;
  double tuning_ms = 0.0;
  bool graph = false;
  std::int64_t graph_nodes = 0;
  double graph_ms = 0.0;  // capture and instantiation, included in prep_ms
  std::int64_t stream_panels = 0;
  std::int64_t stream_panel_rows = 0;
  std::int64_t stream_resident_panels = 0;
  int stream_buffers = 0;
  std::int64_t stream_pinned_bytes = 0;
  double stream_copy_ms = 0.0;   // one full panel, isolated H2D (zero if fully resident)
  double stream_panel_ms = 0.0;  // chosen full panel product, isolated
};

enum class SbGpuCheck { device, host };

// G4: automatic gives one_bit when every off-diagonal coupling is +-1, otherwise two_bit.
enum class SbBitEncoding { automatic, one_bit, two_bit };

enum class SbPrecision : std::uint8_t { fp32 = 0, tf32 = 1, fp16 = 2, bf16 = 3 };

// Local, O(1). No CUDA query. Unknown precisions are unsupported.
inline bool sb_precision_supported(SbPrecision p, int major, int minor) noexcept {
  switch (p) {
    case SbPrecision::fp32:
    case SbPrecision::fp16:
      return major >= 8 || (major == 7 && minor >= 5);
    case SbPrecision::tf32:
    case SbPrecision::bf16:
      return major >= 8;
    default:
      return false;
  }
}

struct SbGpuOptions {
  int device = 0;                // CUDA device of the run, >= 0
  int check_threads = 0;         // OpenMP threads of the final check; 0: omp_get_max_threads()
  bool keep_final_state = true;  // false: final_x and final_y stay empty (no copy)
  int lt_candidates = 8;         // 1..8; ignored by G1 after validation
  SbGpuReport* report = nullptr;
  SbGpuCheck check = SbGpuCheck::device;
  // G4 only (G1 and G2 ignore them without checking them).
  SbBitEncoding bit_encoding = SbBitEncoding::automatic;
  int bit_config = -1;  // -1: chosen by measurement; 0..2: forced
  // G3 only (G1, G2 and G4 ignore them without checking them).
  bool tile_fused = true;  // G3; false: variant (c), Tile product + engine update
  int tile_config = -1;    // -1: chosen by measurement; 0..K-1: forced
  // G3b/G3bc only. All other products ignore these options.
  bool wmma_fused = true;
  int wmma_config = -1;                       // -1: measured in prep; 0..K-1: forced
  int spmm_alg = -1;                          // G5: -1 measures candidates, 0..2 force CSR_ALG1..3.
  SbPrecision precision = SbPrecision::fp32;  // G6 only, ignored by all other products.
  bool cuda_graph = false;                    // G7, all products. Requires trace_steps == 0.
  // O1 only. Other products ignore these options.
  std::int64_t stream_panel_bytes = std::int64_t{1} << 28;  // [1, 2^30], at least 128 rows
  int stream_buffers = 2;                                   // 2 or 3
  std::int64_t stream_resident_bytes = -1;  // -1 automatic, 0 none, positive: upper bound
  int bmma_config = -1;  // G9 only: -1 measures in prep, 0..3 force a configuration.
};

// G1: dSB on the GPU in FP32 with cuBLAS. Built only with SBMC_ENABLE_CUDA.
//
// Result: every field of SbResult has the meaning it has in C0 (sbmc/sb_sequential.hpp). In the
// strict builds (no FMA contraction) every field except threads and times is equal bit for bit to
// run_sb_sequential(inst, params, trace_steps) (test T7). In every build the results of local
// replica r depend only on the instance, on the parameters other than replicas and first_replica,
// and on the global index first_replica + r. keep_final_state = false: final_x and final_y are
// empty, the rest is unchanged. Device check (default): recompute the energy of all best signs
// on the GPU with the same product, then check direct cuts on the host for the best replica
// (smallest index on ties), replica 0 and replica R - 1, without duplicates. Host check: direct
// cuts for all replicas, as before. threads is the host check team, requested as the minimum
// of the selected replica count and T_req (check_threads or omp_get_max_threads() at entry).
//
// For all products below, the last check of (c), after product-specific options, is
// trace_steps == 0 when cuda_graph is true (trace copies go to host memory).
// Preconditions, checked in this order and before any large allocation on the host or on the GPU
// (InvalidArgument, with a message that starts with "run_sb_gpu_fp32: "; the errors of the public
// functions called in (e) and (g) keep their own text after this prefix):
//   (a) those of run_sb_sequential on the parameters and trace_steps, with the same conditions in
//       the same order; (b) algorithm discrete (bSB on the GPU: phase 18); (c) device >= 0 and
//       check_threads >= 0 and 1 <= lt_candidates <= 8; (d) n <= 32768 for a DenseSpinGlass (the
//       final check uses its INT8 rows on the host, as C0); (e) total_weight, the full check of the
//       instance, once; (f) L <= 2^24; (g) c0 = params.c0 when > 0, otherwise auto_c0; (h) at least
//       one CUDA device ("no CUDA device") and device < their number; (i) the device bytes of the
//       run (sb_fp32_device_bytes of src/gpu/sb_fp32.hpp) at most the free bytes of cudaMemGetInfo.
// After the preconditions: GpuError for a failed call of CUDA or cuBLAS; sbmc::Error with
// "internal" for the smallest energy mismatch on the device, or then the smallest selected
// replica whose direct cut differs from best_cut, as in C0. The current device of the calling
// thread is restored before the return, also with an exception.
//
// Times (result.times, std::chrono::steady_clock): prep from the entry to the start of step 0 with
// the device ready (preconditions, J, allocations, cuBLAS handle, x0, p); run, the steps and the
// final evaluation up to the cudaStreamSynchronize that closes them (with trace_steps > 0 it
// includes trace copies); check, the optional device energy recomputation, copies of results
// to the host and the direct cut check. Unlike the CPU solvers, output copies are in check:
// T_batch includes only the solution (reference document, section 8.5).
SbResult run_sb_gpu_fp32(const Instance& inst, const SbParams& params,
                         const SbGpuOptions& options = {}, int trace_steps = 0);

// G2: same contract and timings as G1, with INT8 signs and J, INT32 field, and
// cuBLASLt TN (J is symmetric). Every partial sum is exact for L <= INT32_MAX;
// the field is converted to float only for sb_update. Graph weights must fit in
// [-127, 127] (nonzero). Algorithm tuning (D2) is part of prep; output copies remain in check.
// Result, errors, device restoration, replica independence, keep_final_state and threads: as G1.
// Preconditions, in order (InvalidArgument, with the prefix "run_sb_gpu_int8: "; errors of public
// functions in (e) and (g) retain their text after the prefix):
//   (a) those of run_sb_sequential on parameters and trace_steps, in the same order;
//   (b) algorithm discrete; (c) device >= 0, check_threads >= 0, 1 <= lt_candidates <= 8;
//   (d) n <= 32768 for DenseSpinGlass; (e) total_weight(inst), once;
//   (f) for Graph, 1 <= |w| <= 127 on each edge ("weights must fit in INT8"), then L <= 2^31 - 1;
//       G2 alone also requires N_pad^2 <= 2^31 - 1 bytes for J (phase 16).
//   (g) c0 = params.c0 when > 0, otherwise auto_c0; (h) at least one CUDA device ("no CUDA device")
//       and device < their number; (i) device bytes (sb_int8_device_bytes of src/gpu/sb_int8.hpp)
//       at most the free bytes of cudaMemGetInfo.
// After the preconditions: GpuError for CUDA, cuBLAS or cuBLASLt failures; sbmc::Error with
// "internal" for a discrepancy in the final check. The optional report is written only on success.
SbResult run_sb_gpu_int8(const Instance& inst, const SbParams& params,
                         const SbGpuOptions& options = {}, int trace_steps = 0);

// G4: the contract of G2 (result, T7 against C0 in the strict presets, independence of the
// replicas, keep_final_state, threads, device restored, times, device or host check, Error
// "internal"), with the bit product above; its field equals the field of G2, so its results equal
// those of run_sb_gpu_int8 bit for bit in every preset. The configuration is chosen in prep
// (bit_config -1: one unmeasured and three measured runs of pack and field per candidate of
// sb_bits_candidates(R), the minimum wins, the smallest index on ties) or forced by bit_config.
// Preconditions, in order (InvalidArgument, with the prefix "run_sb_gpu_bits: "; errors of public
// functions in (e) and (g) retain their text after the prefix):
//   (a) those of run_sb_sequential on parameters and trace_steps, in the same order;
//   (b) algorithm discrete; (c) device >= 0, check_threads >= 0, 1 <= lt_candidates <= 8 (the
//       texts of G2; then ignored), bit_encoding one of the three values, -1 <= bit_config <= 2,
//       bit_config 0 only with replicas <= 32;
//   (d) no dense size cap (phase 19): J is built by panels, the host check uses cut_direct;
//   (e) total_weight(inst), once; (f) for a Graph |w| = 1 on every edge ("weights must be +1 or -1
//       for the bit product"), then, with one_bit, a complete matrix (a DenseSpinGlass, or a Graph
//       with n (n - 1) / 2 edges); (g) c0 as G2; (h) at least one CUDA device ("no CUDA device")
//       and device < their number; (i) device bytes (sb_bits_device_bytes of src/gpu/sb_bits.hpp,
//       with the effective encoding) at most the free bytes of cudaMemGetInfo.
// After the preconditions: GpuError for CUDA failures; sbmc::Error with "internal" for a
// discrepancy in the final check. The optional report is written only on success.
SbResult run_sb_gpu_bits(const Instance& inst, const SbParams& params,
                         const SbGpuOptions& options = {}, int trace_steps = 0);

// G9: G4 one_bit with a binary Tensor Core XOR + popcount field. The exact same counts
// give bitwise equality with G4 one_bit and G2 in every preset (T7 against C0 in strict).
// The G4 contract applies to replica independence, keep_final_state, threads, device
// restoration, times, device or host check, internal errors, report and CUDA Graphs.
// In prep take the minimum of three pack + field times after one warm-up per candidate,
// breaking ties by table index. A forced configuration bypasses measurement.
// InvalidArgument ("run_sb_gpu_bmma: "), in order:
// (a) sequential parameters and trace_steps, (b) dSB, (c) device and check_threads >= 0,
// lt_candidates in [1,8] (then ignored), bmma_config in [-1,3], graph requires no trace,
// (d) no dense limit, (e) total_weight, (f) unit absolute weights then a complete matrix,
// (g) c0 as in G2, (h) CUDA device present and in range, (h1) compute capability >= 7.5
// and loaded code >= sm_80 for forced k256, (i) G4 one_bit device bytes fit in free memory.
// G4 bit_encoding and bit_config are ignored. Other products ignore bmma_config.
SbResult run_sb_gpu_bmma(const Instance& inst, const SbParams& params,
                         const SbGpuOptions& options = {}, int trace_steps = 0);

// G3: the contract of G2 (result, independence of the replicas, keep_final_state, threads, device
// restored, times, device or host check, Error "internal"), with the Tile product above. In the
// strict presets its results equal those of run_sb_sequential (T7) and of run_sb_gpu_int8 bit for
// bit; in the production presets only up to the contraction of the update (D5, see above). With
// tile_fused = false (variant (c)) they equal those of run_sb_gpu_int8 bit for bit in every
// preset. The tile shape is chosen in prep (tile_config -1: one unmeasured and three measured runs
// per shape, of the fused step on the state after the init, which is then initialized again, or
// of the product with variant (c); the minimum wins, the smallest index on ties) or forced by
// tile_config. Preconditions, in order (InvalidArgument, with the prefix "run_sb_gpu_tile: ";
// errors of public functions in (e) and (g) retain their text after the prefix):
//   (a)-(g) those of run_sb_gpu_int8 with the same texts, with (c) completed by
//       -1 <= tile_config <= K - 1, K the number of tile shapes (3);
//   (h0) a build with the Tile kernels: "built without CUDA Tile kernels (sm_89 is not in
//       CMAKE_CUDA_ARCHITECTURES)";
//   (h) at least one CUDA device ("no CUDA device") and device < their number;
//   (h1) compute capability 8.9: "CUDA Tile kernels are built for sm_89 only; device <d> has
//       compute capability <M>.<m>";
//   (i) device bytes (sb_int8_device_bytes of src/gpu/sb_int8.hpp: no buffer beyond those of G2)
//       at most the free bytes of cudaMemGetInfo, with the message of G2.
// After the preconditions: GpuError for CUDA failures; sbmc::Error with "internal" for a
// discrepancy in the final check. The optional report is written only on success.
SbResult run_sb_gpu_tile(const Instance& inst, const SbParams& params,
                         const SbGpuOptions& options = {}, int trace_steps = 0);  // G3

// G3b/G3bc: the G2 contract for timings, replica independence, optional final state, host
// threads, final checks and device restoration. The INT8 product accumulates the exact field in
// INT32. The G3b epilogue reduces the energy, preserves the best signs, updates x/y and writes
// the next signs. G3bc stores the field for the engine update and equals G2 in every preset.
// Both match C0 in strict builds. Production G3b comparisons with G2 are informative.
// The row-padded layout stages TK + 16 bytes per line. The panel layout groups all lines of
// each 16-byte K slice together. With wmma_config = -1, prep times three launches after one
// warm-up for each configuration. The lowest time wins, with ties going to the lowest index.
// G3bc times the field and G3b times the fused step on initial state, then restores that state.
// A nonnegative index forces the named configuration. The report is written only on success.
// Preconditions in order (InvalidArgument, prefix "run_sb_gpu_wmma: "):
//   (a) sequential parameter and trace checks; (b) discrete algorithm;
//   (c) nonnegative device and check_threads, lt_candidates in [1, 8], wmma_config in [-1, K);
//   (d) n <= 32768 for DenseSpinGlass; (e) total_weight(inst), once;
//   (f) graph weights fit in [-127, 127], then the maximum absolute row sum fits in INT32;
//   (g) explicit positive c0 or auto_c0; (h) at least one CUDA device and a valid device index;
//   (h1) device compute capability >= 7.5; (i) the bytes required by sb_int8_device_bytes fit
//   in free device memory. CUDA failures throw GpuError and final discrepancies raise Error.
SbResult run_sb_gpu_wmma(const Instance& inst, const SbParams& params,
                         const SbGpuOptions& options = {}, int trace_steps = 0);

// G5 uses explicit Graph couplings in symmetric INT8 CSR and row-major signs and state.
// SpMM produces the exact INT32 field. Strict builds reproduce C0 and G2 bit for bit;
// production comparisons with G2 are informative. Timings and result layout follow G2.
// Preconditions in engine order, prefix "run_sb_gpu_sparse: ": (a)-(e) as G2, with
// spmm_alg in [-1, 2] at (c); (f1) explicit Graph, (f2) INT8 weights and INT32 row norm,
// (f3) twice the edge count fits INT32; (g)-(h) as G2; (i) CSR, state, steps and workspace
// fit in free device memory. Auto measures CSR algorithms in prep; forced skips timing.
SbResult run_sb_gpu_sparse(const Instance& inst, const SbParams& params,
                           const SbGpuOptions& options = {}, int trace_steps = 0);

// G6: as C0, evaluate s(m) before updates at multiples of K = eval_every if K > 0,
// and always s(M). Energies are exact. Earliest minimum wins, best_spins = s(best_step).
// final_cut, optional final_x/y and post-update traces have C0 semantics, not C0 bits.
// Identical calls in the same process, build and device reuse the tuned algorithm for
// bitwise repeatability. Changing R may change the algorithm and individual trajectories.
// Preconditions (InvalidArgument, "run_sb_gpu_ballistic: "): (a) as C0, (b) ballistic,
// (c) as G2 then a valid precision, (d)-(e) as G2, (f) exact weights (absolute limit
// 2^24 for FP32, 2048 for FP16/TF32, 256 for BF16), L <= 2^24, J <= INT32_MAX bytes,
// (g)-(h) as G2, (h1) supported precision, (i) enough free memory for J, 17 N_pad R
// state bytes, 29 R + 4 M bytes, 32 MiB workspace and 64 MiB margin. Errors and check
// modes as G2. Dense product cost O(N_pad^2 R) per step and per sign evaluation.
SbResult run_sb_gpu_ballistic(const Instance& inst, const SbParams& params,
                              const SbGpuOptions& options = {}, int trace_steps = 0);

// O1: G2's contract and bitwise result (except times and threads), with the prefix
// "run_sb_gpu_stream: ". In (c) after lt_candidates check stream_panel_bytes, stream_buffers,
// stream_resident_bytes, then reject CUDA Graphs. No dense size cap in (d): generate J by
// panels and use cut_direct for the host check. In (f) check G2 weights and row norm, then
// 4 N_pad R <= 2^31 - 1 instead of the J size. In (i) check the device plan (zero resident
// panels for automatic placement). Pinned allocation errors report panel and total MiB.
SbResult run_sb_gpu_stream(const Instance& inst, const SbParams& params,
                           const SbGpuOptions& options, int trace_steps = 0);

}  // namespace sbmc::gpu
