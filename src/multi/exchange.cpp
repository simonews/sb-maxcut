// M2 exchanges on one stream. MPI sees host pointers only. NCCL works directly on the
// rank-major sign buffers, with the local contribution already in its destination slot.
#include "multi/exchange.hpp"

#if SBMC_WITH_NCCL
#include <nccl.h>
#endif

#include <algorithm>
#include <climits>
#include <limits>
#include <string>

#include <sbmc/gpu_info.hpp>

#include "gpu/resources.hpp"

namespace sbmc::multi {
namespace detail {

void mpi_check(int status, const char* call) {
  if (status != MPI_SUCCESS) {
    std::array<char, MPI_MAX_ERROR_STRING> text{};
    int length = 0;
    MPI_Error_string(status, text.data(), &length);
    throw Error(std::string(call) + ": " + std::string(text.data(), length));
  }
}

void agree(const Context& ctx, std::array<char, 1024> message) {
  const int candidate = message[0] ? ctx.rank : ctx.size;
  int failed = ctx.size;
  mpi_check(MPI_Allreduce(&candidate, &failed, 1, MPI_INT, MPI_MIN, ctx.comm), "MPI_Allreduce");
  if (failed < ctx.size) {
    mpi_check(
        MPI_Bcast(message.data(), static_cast<int>(message.size()), MPI_CHAR, failed, ctx.comm),
        "MPI_Bcast");
    const auto prefix = "run_m2: rank " + std::to_string(failed);
    throw Error(ctx.rank == 0 ? prefix + ": " + message.data() : prefix + " failed");
  }
}

}  // namespace detail

namespace {

using detail::mpi_check;
using detail::phase;

class MpiExchange final : public Exchange {
 public:
  MpiExchange(const Context& ctx, int replicas, std::size_t count)
      : ctx_(ctx), energy_(replicas), signs_(ctx.size * count), width_(INT_MAX / ctx.size) {}

  // Keep the caller's error handler intact. MPI must return step failures to the solver
  // so it can identify the failing rank before aborting the original communicator.
  void init() {
    mpi_check(MPI_Comm_dup(ctx_.comm, &data_), "MPI_Comm_dup");
    mpi_check(MPI_Comm_set_errhandler(data_, MPI_ERRORS_RETURN), "MPI_Comm_set_errhandler");
  }

  ~MpiExchange() override {
    if (data_ != MPI_COMM_NULL) {
      MPI_Comm_free(&data_);
    }
  }

  std::string_view name() const noexcept override { return "mpi"; }
  std::size_t pinned_bytes() const noexcept override { return signs_.bytes() + energy_.bytes(); }

  void step(long long* e, int r, std::int8_t* s, std::size_t count, cudaStream_t stream) override {
    to_host(s, count, stream);
    load_energy(e, r, stream);
    reduce(r);
    allgather(count);
    store_energy(e, r, stream);
    to_device(s, count, stream);
  }

  void gather(std::int8_t* s, std::size_t count, cudaStream_t stream) override {
    phase(ctx_, [&] {
      to_host(s, count, stream);
      SBMC_CUDA_CHECK(cudaStreamSynchronize(stream));
    });
    allgather(count);
    to_device(s, count, stream);
  }

  void sum(long long* e, int r, cudaStream_t stream, bool checking) override {
    if (checking) {
      phase(ctx_, [&] { load_energy(e, r, stream); });
    } else {
      load_energy(e, r, stream);
    }
    reduce(r);
    store_energy(e, r, stream);
  }

 private:
  void load_energy(long long* e, int r, cudaStream_t stream) {
    SBMC_CUDA_CHECK(
        cudaMemcpyAsync(energy_.data(), e, r * sizeof(*e), cudaMemcpyDeviceToHost, stream));
    SBMC_CUDA_CHECK(cudaStreamSynchronize(stream));
  }

  void reduce(int r) {
    mpi_check(MPI_Allreduce(MPI_IN_PLACE, energy_.data(), r, MPI_INT64_T, MPI_SUM, data_),
              "MPI_Allreduce energy");
  }

  void store_energy(long long* e, int r, cudaStream_t stream) {
    SBMC_CUDA_CHECK(
        cudaMemcpyAsync(e, energy_.data(), r * sizeof(*e), cudaMemcpyHostToDevice, stream));
  }

  // Pack windows in disjoint host regions, each containing size equal rank slices. Thus
  // every MPI count and displacement fits int, and pending async copies never alias.
  template <class F>
  void windows(std::size_t count, F visit) {
    for (std::size_t at = 0; at < count; at += width_) {
      visit(at, std::min(count - at, width_), signs_.data() + at * ctx_.size);
    }
  }

  void to_host(std::int8_t* s, std::size_t count, cudaStream_t stream) {
    windows(count, [&](auto at, auto n, auto* base) {
      SBMC_CUDA_CHECK(cudaMemcpyAsync(base + ctx_.rank * n, s + ctx_.rank * count + at, n,
                                      cudaMemcpyDeviceToHost, stream));
    });
  }

  void allgather(std::size_t count) {
    windows(count, [&](auto, auto n, auto* base) {
      mpi_check(
          MPI_Allgather(MPI_IN_PLACE, 0, MPI_INT8_T, base, static_cast<int>(n), MPI_INT8_T, data_),
          "MPI_Allgather");
    });
  }

  void to_device(std::int8_t* s, std::size_t count, cudaStream_t stream) {
    if (count <= width_) {
      SBMC_CUDA_CHECK(
          cudaMemcpyAsync(s, signs_.data(), count * ctx_.size, cudaMemcpyHostToDevice, stream));
      return;
    }
    windows(count, [&](auto at, auto n, auto* base) {
      for (int h = 0; h < ctx_.size; ++h) {
        SBMC_CUDA_CHECK(
            cudaMemcpyAsync(s + h * count + at, base + h * n, n, cudaMemcpyHostToDevice, stream));
      }
    });
  }

  Context ctx_;
  MPI_Comm data_ = MPI_COMM_NULL;
  gpu::PinnedBuffer<std::int64_t> energy_;
  gpu::PinnedBuffer<std::int8_t> signs_;
  std::size_t width_;
};

#if SBMC_WITH_NCCL
void nccl_check(ncclResult_t status, const char* call) {
  if (status != ncclSuccess) {
    throw Error(std::string(call) + ": " + ncclGetErrorString(status));
  }
}

class NcclExchange final : public Exchange {
 public:
  explicit NcclExchange(int rank) : rank_(rank) {}
  ~NcclExchange() override {
    if (comm_) {
      (void)ncclCommDestroy(comm_);
    }
  }

  void init(const Context& ctx, ncclUniqueId id) {
    nccl_check(ncclCommInitRank(&comm_, ctx.size, id, rank_), "ncclCommInitRank");
  }

  std::string_view name() const noexcept override { return "nccl"; }
  std::size_t pinned_bytes() const noexcept override { return 0; }

  void step(long long* e, int r, std::int8_t* s, std::size_t count, cudaStream_t stream) override {
    nccl_check(ncclGroupStart(), "ncclGroupStart");
    const auto a = ncclAllReduce(e, e, r, ncclInt64, ncclSum, comm_, stream);
    const auto b = ncclAllGather(s + rank_ * count, s, count, ncclInt8, comm_, stream);
    const auto end = ncclGroupEnd();
    nccl_check(a, "ncclAllReduce");
    nccl_check(b, "ncclAllGather");
    nccl_check(end, "ncclGroupEnd");
  }

  void gather(std::int8_t* s, std::size_t count, cudaStream_t stream) override {
    nccl_check(ncclAllGather(s + rank_ * count, s, count, ncclInt8, comm_, stream),
               "ncclAllGather");
  }

  void sum(long long* e, int r, cudaStream_t stream, bool) override {
    nccl_check(ncclAllReduce(e, e, r, ncclInt64, ncclSum, comm_, stream), "ncclAllReduce");
  }

 private:
  int rank_;
  ncclComm_t comm_ = nullptr;
};
#endif

}  // namespace

std::unique_ptr<Exchange> make_exchange(const Context& ctx, std::string_view backend, int replicas,
                                        std::size_t count) {
  std::unique_ptr<MpiExchange> result;
  phase(ctx, [&] {
    if (replicas < 1 || !count || count > std::numeric_limits<std::size_t>::max() / ctx.size) {
      throw InvalidArgument("invalid exchange size");
    }
    if (ctx.device < 0 || ctx.device >= gpu_device_count()) {
      throw Error("no CUDA device (or no usable driver)");
    }
    if (backend == "mpi") {
      SBMC_CUDA_CHECK(cudaSetDevice(ctx.device));
      result = std::make_unique<MpiExchange>(ctx, replicas, count);
    } else if (backend != "nccl") {
      throw InvalidArgument("expected mpi or nccl");
    }
  });
  if (backend == "mpi") {
    phase(ctx, [&] { result->init(); });
    return result;
  }
#if SBMC_WITH_NCCL
  ncclUniqueId id{};
  std::unique_ptr<NcclExchange> nccl;
  phase(ctx, [&] {
    if (ctx.local_size > gpu_device_count()) {
      throw Error("NCCL requires a distinct GPU for each local rank");
    }
    nccl = std::make_unique<NcclExchange>(ctx.rank);
    if (ctx.rank == 0) {
      nccl_check(ncclGetUniqueId(&id), "ncclGetUniqueId");
    }
  });
  mpi_check(MPI_Bcast(&id, sizeof(id), MPI_BYTE, 0, ctx.comm), "MPI_Bcast NCCL ID");
  phase(ctx, [&] { SBMC_CUDA_CHECK(cudaSetDevice(ctx.device)); });
  phase(ctx, [&] { nccl->init(ctx, id); });
  return nccl;
#else
  throw Error("run_m2: built without NCCL");
#endif
}

}  // namespace sbmc::multi
