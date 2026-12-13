// M2 collectives. The caller owns the MPI communicator and CUDA stream. The exchange owns
// a device communicator or a private MPI communicator and reusable page-locked host buffers.
#pragma once

#include <cuda_runtime_api.h>

#include <array>
#include <cstddef>
#include <cstdio>
#include <memory>
#include <string_view>

#include <sbmc/error.hpp>

#include "multi/multi.hpp"

namespace sbmc::multi {

class Exchange {
 public:
  // Release after the last stream synchronization, before MPI_Finalize, on all ranks.
  virtual ~Exchange() = default;

  // Local, constant-time backend identifier ("mpi" or "nccl") and pinned bytes reserved.
  virtual std::string_view name() const noexcept = 0;
  virtual std::size_t pinned_bytes() const noexcept = 0;

  // Collective on the creation context, same sizes on every rank. On the given stream sum
  // R signed 64-bit energies in place and gather count INT8 signs per rank in place, from
  // s + rank * count into s[0 .. size * count). O(R + size * count) data per rank. MPI
  // synchronizes once for staging. NCCL only enqueues. Errors during a step are fatal to M2.
  virtual void step(long long* e, int replicas, std::int8_t* s, std::size_t count,
                    cudaStream_t stream) = 0;

  // Collective sign exchange alone, same buffers, ordering and errors as step. Used outside
  // run, where MPI staging errors are agreed before entering the data collective.
  virtual void gather(std::int8_t* s, std::size_t count, cudaStream_t stream) = 0;

  // Collective in-place sum alone for the final evaluation and device check, O(R) data.
  // Same stream and error rules as step. The check uses coordinated MPI staging.
  virtual void sum(long long* e, int replicas, cudaStream_t stream, bool checking) = 0;
};

// Collective factory. All ranks supply the same backend ("mpi" or "nccl"), R and count =
// N_loc * R, both positive. Reuse for the same shape. MPI reserves size * count + 8 R
// host bytes, NCCL requires one GPU per local rank. A failed stage throws Error everywhere,
// with the lowest failed rank's message on rank zero. No ownership of ctx.comm is transferred.
std::unique_ptr<Exchange> make_exchange(const Context& ctx, std::string_view backend, int replicas,
                                        std::size_t count);

namespace detail {

// Local check for MPI calls that return errors. No collective or allocation on success.
void mpi_check(int status, const char* call);

// Collective after local work. No dynamic storage needed to select the first failed rank.
// All ranks throw Error on failure. Never wrap work that may strand peers inside a collective.
void agree(const Context& ctx, std::array<char, 1024> message);

// Run local setup or teardown work, then agree on its outcome (one allreduce on success).
template <class F>
void phase(const Context& ctx, F&& work) {
  std::array<char, 1024> message{};
  try {
    work();
  } catch (const std::exception& error) {
    const char* why = error.what();
    std::snprintf(message.data(), message.size(), "%s", *why ? why : "exception");
  } catch (...) {
    std::snprintf(message.data(), message.size(), "unknown exception");
  }
  agree(ctx, message);
}

}  // namespace detail
}  // namespace sbmc::multi
