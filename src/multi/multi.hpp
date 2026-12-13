// M1 (phase 16): the replica decomposition of section 13.2 of the reference document, internal
// to the multi-GPU driver (src/multi/, built only with SBMC_ENABLE_MPI; it includes <mpi.h>, so it
// stays out of include/sbmc/). One MPI rank per GPU; every rank holds the whole instance and runs
// one of the existing GPU variants on a contiguous range of the global replicas, with the global
// index first_replica + first of its first replica; nothing is exchanged during the steps.
#pragma once

#include <mpi.h>

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include <sbmc/sb_gpu.hpp>

namespace sbmc::multi {

struct Context {
  MPI_Comm comm;
  int rank, size, local_rank, local_size, device;
};

// Collective over comm. The caller retains ownership of comm. local_rank and local_size come from
// MPI_Comm_split_type(MPI_COMM_TYPE_SHARED) (the ranks of the node); device = local_rank mod the
// CUDA devices of the node, 0 when there is none (the solver then rejects the run).
Context make_context(MPI_Comm comm);

struct ReplicaRange {
  int first;
  int count;
};
// Range of the local replicas of rank: count = R / size, plus one for the first R mod size ranks;
// the ranges are contiguous and cover [0, R) in rank order. InvalidArgument ("replica_range: ...")
// for size < 1, rank outside [0, size) or R < size (every rank has at least one replica).
ReplicaRange replica_range(int replicas, int size, int rank);

enum class Product { g1, g2, g4, g5 };
Product product_of(std::string_view name);
const char* product_name(Product product);

// gpu.device is replaced by Context::device and gpu.report must be null. gather_spins and
// gather_final_state (the latter only with gpu.keep_final_state) also gather best_spins and
// final_x, final_y. fail_rank >= 0 is a test hook: that rank throws Error("injected failure")
// after its solver.
struct M1Options {
  Product product = Product::g2;
  gpu::SbGpuOptions gpu;
  bool gather_spins = false;
  bool gather_final_state = false;
  int fail_rank = -1;
};

struct RankReport {
  int rank;
  int device;
  std::string gpu_name;
  int replicas;
  std::int64_t first_replica;
  SolveTimes times;
  gpu::SbGpuReport report;
  std::string rest_algorithm;  // M2 only: empty for an exact division, "same" or a fallback.
  int threads;
  double comm_ms = 0;  // M2 exchanges during run; zero for M1.
};

struct M1Result {
  SbResult result;
  std::vector<RankReport> ranks;
  double solve_ms = 0;
  double comm_ms = 0;
};

// Collective over ctx.comm with the same inputs on every rank; params.replicas and
// params.first_replica are global. Preconditions, the same on every rank and checked before any
// collective (InvalidArgument, prefix "run_m1: "): replica_range; trace_steps == 0; gpu.report
// null; -1 <= fail_rank < size; first_replica >= 0 and first_replica + replicas <= 2^32. Then a
// barrier, the solver of the product on the local range (device = ctx.device), and an allreduce
// of the outcome: if any rank failed, every rank throws Error, on rank 0 "run_m1: rank <k>: <text>"
// for the failed rank of smallest index, elsewhere "run_m1: rank <k> failed" (no MPI_Abort; the
// communicator stays usable). Otherwise rank 0 gathers, in rank order and hence in global replica
// order, the per-replica results (and the optional spins and states) and one RankReport per rank.
// On rank 0, result has the global replicas and first_replica, the n, steps, c0 and total_weight
// of rank 0, threads the maximum, times the maximum of every phase; solve_ms runs from the
// barrier to the end of the gathers, comm_ms covers the gathers. Its fields equal bit for bit
// those of the same variant run on one GPU with the global parameters (test T9). On the other
// ranks the returned value is empty.
M1Result run_m1(const Context& ctx, const Instance& inst, const SbParams& params,
                const M1Options& options, int trace_steps = 0);

}  // namespace sbmc::multi
