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
#pragma once

#include <string>

#include <sbmc/instance.hpp>
#include <sbmc/sb.hpp>

namespace sbmc::gpu {

// Optional report, written only on successful return. G1: product "sgemm_fp32", algorithm "NN",
// candidates 1, chosen 0, tuning_ms 0. G2: product "lt_int8", algorithm "id=... tile=...
// splitk=... stages=...", candidates is the usable count, chosen its index in heuristic order,
// tuning_ms the selection duration (in prep).
struct SbGpuReport {
  std::string product;
  std::string algorithm;
  int candidates = 0;
  int chosen = 0;  // index among the usable candidates, in heuristic order
  double tuning_ms = 0.0;
};

enum class SbGpuCheck { device, host };

struct SbGpuOptions {
  int device = 0;                // CUDA device of the run, >= 0
  int check_threads = 0;         // OpenMP threads of the final check; 0: omp_get_max_threads()
  bool keep_final_state = true;  // false: final_x and final_y stay empty (no copy)
  int lt_candidates = 8;         // 1..8; ignored by G1 after validation
  SbGpuReport* report = nullptr;
  SbGpuCheck check = SbGpuCheck::device;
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
//   (g) c0 = params.c0 when > 0, otherwise auto_c0; (h) at least one CUDA device ("no CUDA device")
//       and device < their number; (i) device bytes (sb_int8_device_bytes of src/gpu/sb_int8.hpp)
//       at most the free bytes of cudaMemGetInfo.
// After the preconditions: GpuError for CUDA, cuBLAS or cuBLASLt failures; sbmc::Error with
// "internal" for a discrepancy in the final check. The optional report is written only on success.
SbResult run_sb_gpu_int8(const Instance& inst, const SbParams& params,
                         const SbGpuOptions& options = {}, int trace_steps = 0);

}  // namespace sbmc::gpu
