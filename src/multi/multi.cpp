#include "multi/multi.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <limits>
#include <new>
#include <type_traits>
#include <utility>

#include <sbmc/error.hpp>
#include <sbmc/gpu_info.hpp>

namespace sbmc::multi {
namespace {

using Clock = std::chrono::steady_clock;
constexpr std::int64_t kReplicaIndexLimit = std::int64_t{1} << 32;
constexpr int kErrorBytes = 1024;
constexpr int kTextBytes = 256;
using ErrorText = std::array<char, kErrorBytes>;
using Text = std::array<char, kTextBytes>;

void check_mpi(int code, const char* operation) {
  if (code != MPI_SUCCESS) {
    std::array<char, MPI_MAX_ERROR_STRING> text{};
    int length = 0;
    MPI_Error_string(code, text.data(), &length);
    throw Error(std::string(operation) + ": " + std::string(text.data(), length));
  }
}

[[noreturn]] void invalid(const std::string& message) {
  throw InvalidArgument("run_m1: " + message);
}

ReplicaRange validate(const Context& ctx, const SbParams& p, const M1Options& options,
                      int trace_steps) {
  ReplicaRange range;
  try {
    range = replica_range(p.replicas, ctx.size, ctx.rank);
  } catch (const InvalidArgument& error) {
    invalid(error.what());
  }
  if (trace_steps != 0) {
    invalid("trace_steps must be 0: M1 does not gather traces");
  }
  if (options.gpu.report != nullptr) {
    invalid("options.gpu.report must be null: M1 gathers rank reports");
  }
  if (options.fail_rank < -1 || options.fail_rank >= ctx.size) {
    invalid("fail_rank must be in [-1, size)");
  }
  if (p.first_replica < 0) {
    invalid("first_replica = " + std::to_string(p.first_replica) + " is negative");
  }
  if (p.first_replica > kReplicaIndexLimit - p.replicas) {
    invalid("first_replica + replicas = " + std::to_string(p.first_replica) + " + " +
            std::to_string(p.replicas) + " exceeds 2^32");
  }
  return range;
}

SbResult solve(Product product, const Instance& inst, const SbParams& params,
               const gpu::SbGpuOptions& options) {
  switch (product) {
    case Product::g1:
      return gpu::run_sb_gpu_fp32(inst, params, options);
    case Product::g2:
      return gpu::run_sb_gpu_int8(inst, params, options);
    case Product::g4:
      return gpu::run_sb_gpu_bits(inst, params, options);
    case Product::g5:
      return gpu::run_sb_gpu_sparse(inst, params, options);
  }
  throw InvalidArgument("run_m1: invalid product");
}

class ReplicaType {
 public:
  ReplicaType() = default;
  ReplicaType(const ReplicaType&) = delete;
  ReplicaType& operator=(const ReplicaType&) = delete;
  ~ReplicaType() {
    if (type_ != MPI_DATATYPE_NULL) {
      MPI_Type_free(&type_);
    }
  }

  void create() {
    static_assert(std::is_standard_layout_v<SbReplicaResult>);
    const int blocks[] = {1, 1, 1, 1};
    const MPI_Aint offsets[] = {
        offsetof(SbReplicaResult, best_energy), offsetof(SbReplicaResult, best_cut),
        offsetof(SbReplicaResult, best_step), offsetof(SbReplicaResult, final_cut)};
    const MPI_Datatype fields[] = {MPI_INT64_T, MPI_INT64_T, MPI_INT, MPI_INT64_T};
    MPI_Datatype fields_type = MPI_DATATYPE_NULL;
    check_mpi(MPI_Type_create_struct(4, blocks, offsets, fields, &fields_type),
              "MPI_Type_create_struct");
    const int status = MPI_Type_create_resized(fields_type, 0, sizeof(SbReplicaResult), &type_);
    MPI_Type_free(&fields_type);
    check_mpi(status, "MPI_Type_create_resized");
    check_mpi(MPI_Type_commit(&type_), "MPI_Type_commit");
  }

  MPI_Datatype get() const { return type_; }

 private:
  MPI_Datatype type_ = MPI_DATATYPE_NULL;
};

struct GatherLayout {
  std::vector<int> counts, offsets;

  explicit GatherLayout(int size) : counts(size), offsets(size) {}
};

struct Slice {
  int count;
  std::int64_t begin;
};

Slice intersection(ReplicaRange range, std::int64_t width, std::int64_t start, std::int64_t end) {
  const auto lo = std::max(start, range.first * width);
  const auto hi = std::min(end, (static_cast<std::int64_t>(range.first) + range.count) * width);
  return {static_cast<int>(std::max<std::int64_t>(0, hi - lo)), lo};
}

// Split the destination into consecutive windows. All offsets are relative to one window,
// and even its byte size fits int, including for a derived datatype with padding.
template <class T>
void gather(const Context& ctx, const std::vector<T>& local, std::vector<T>& global, int replicas,
            ReplicaRange range, std::int64_t width, MPI_Datatype type, GatherLayout& layout) {
  constexpr auto window = static_cast<std::int64_t>(std::numeric_limits<int>::max() / sizeof(T));
  const auto total = replicas * width;
  for (std::int64_t start = 0; start < total; start += window) {
    const auto end = std::min(total, start + window);
    const auto send = intersection(range, width, start, end);
    if (ctx.rank == 0) {
      for (int r = 0; r < ctx.size; ++r) {
        const auto recv = intersection(replica_range(replicas, ctx.size, r), width, start, end);
        layout.counts[r] = recv.count;
        layout.offsets[r] = recv.count == 0 ? 0 : static_cast<int>(recv.begin - start);
      }
    }
    const T* src = send.count == 0 ? nullptr : local.data() + (send.begin - range.first * width);
    T* dst = ctx.rank == 0 ? global.data() + start : nullptr;
    check_mpi(MPI_Gatherv(src, send.count, type, dst, layout.counts.data(), layout.offsets.data(),
                          type, 0, ctx.comm),
              "MPI_Gatherv");
  }
}

[[noreturn]] void collective_error(const Context& ctx, const ErrorText& message) {
  int rank = ctx.size;
  int have_buffer = 1;
  std::vector<ErrorText> errors;
  if (ctx.rank == 0) {
    try {
      errors.resize(ctx.size);
    } catch (const std::bad_alloc&) {
      have_buffer = 0;
    }
  }
  check_mpi(MPI_Bcast(&have_buffer, 1, MPI_INT, 0, ctx.comm), "MPI_Bcast error buffer");
  if (have_buffer) {
    check_mpi(MPI_Gather(message.data(), kErrorBytes, MPI_CHAR, errors.data(), kErrorBytes,
                         MPI_CHAR, 0, ctx.comm),
              "MPI_Gather errors");
    if (ctx.rank == 0) {
      rank = static_cast<int>(std::find_if(errors.begin(), errors.end(),
                                           [](const ErrorText& e) { return e[0] != '\0'; }) -
                              errors.begin());
    }
    check_mpi(MPI_Bcast(&rank, 1, MPI_INT, 0, ctx.comm), "MPI_Bcast failed rank");
  } else {
    // In case rank zero cannot allocate the error table, preserve the first failing message.
    int candidate = message[0] == '\0' ? ctx.size : ctx.rank;
    check_mpi(MPI_Allreduce(&candidate, &rank, 1, MPI_INT, MPI_MIN, ctx.comm),
              "MPI_Allreduce failed rank");
    ErrorText first = message;
    check_mpi(MPI_Bcast(first.data(), kErrorBytes, MPI_CHAR, rank, ctx.comm), "MPI_Bcast error");
    if (ctx.rank == 0) {
      throw Error("run_m1: rank " + std::to_string(rank) + ": " + first.data());
    }
  }
  const auto prefix = "run_m1: rank " + std::to_string(rank);
  if (ctx.rank == 0) {
    throw Error(prefix + ": " + errors[rank].data());
  }
  throw Error(prefix + " failed");
}

struct ReportBuffers {
  std::array<int, 5> integers{};
  std::array<double, 4> times{};
  std::array<char, 3 * kTextBytes> texts{};
};

void pack_text(char* destination, const std::string& value) {
  std::copy_n(value.data(), std::min<std::size_t>(kTextBytes - 1, value.size()), destination);
}

void collect_reports(const Context& ctx, const ReportBuffers& local, std::int64_t first_replica,
                     std::vector<int>& integers, std::vector<double>& times,
                     std::vector<char>& text, std::vector<std::int64_t>& firsts) {
  check_mpi(MPI_Gather(local.integers.data(), 5, MPI_INT, integers.data(), 5, MPI_INT, 0, ctx.comm),
            "MPI_Gather rank integers");
  check_mpi(MPI_Gather(local.times.data(), 4, MPI_DOUBLE, times.data(), 4, MPI_DOUBLE, 0, ctx.comm),
            "MPI_Gather rank times");
  check_mpi(MPI_Gather(local.texts.data(), 3 * kTextBytes, MPI_CHAR, text.data(), 3 * kTextBytes,
                       MPI_CHAR, 0, ctx.comm),
            "MPI_Gather rank text");
  check_mpi(MPI_Gather(&first_replica, 1, MPI_INT64_T, firsts.data(), 1, MPI_INT64_T, 0, ctx.comm),
            "MPI_Gather rank replica indices");
}

}  // namespace

Context make_context(MPI_Comm comm) {
  Context ctx{comm, 0, 0, 0, 0, 0};
  check_mpi(MPI_Comm_rank(comm, &ctx.rank), "MPI_Comm_rank");
  check_mpi(MPI_Comm_size(comm, &ctx.size), "MPI_Comm_size");
  MPI_Comm local = MPI_COMM_NULL;
  check_mpi(MPI_Comm_split_type(comm, MPI_COMM_TYPE_SHARED, ctx.rank, MPI_INFO_NULL, &local),
            "MPI_Comm_split_type");
  const int rank_status = MPI_Comm_rank(local, &ctx.local_rank);
  const int size_status = MPI_Comm_size(local, &ctx.local_size);
  const int free_status = MPI_Comm_free(&local);
  check_mpi(rank_status, "MPI_Comm_rank shared");
  check_mpi(size_status, "MPI_Comm_size shared");
  check_mpi(free_status, "MPI_Comm_free shared");
  const int devices = gpu_device_count();
  ctx.device = devices == 0 ? 0 : ctx.local_rank % devices;
  return ctx;
}

ReplicaRange replica_range(int replicas, int size, int rank) {
  if (size < 1) {
    throw InvalidArgument("replica_range: size must be at least 1");
  }
  if (rank < 0 || rank >= size) {
    throw InvalidArgument("replica_range: rank is outside [0, size)");
  }
  if (replicas < size) {
    throw InvalidArgument("replica_range: replicas must be at least size");
  }
  const int q = replicas / size;
  const int r = replicas % size;
  return {rank * q + std::min(rank, r), q + (rank < r ? 1 : 0)};
}

Product product_of(std::string_view name) {
  for (Product p : {Product::g1, Product::g2, Product::g4, Product::g5}) {
    if (name == product_name(p)) {
      return p;
    }
  }
  throw InvalidArgument("unknown product " + std::string(name) + ": allowed g1, g2, g4, g5");
}

const char* product_name(Product product) {
  switch (product) {
    case Product::g1:
      return "g1";
    case Product::g2:
      return "g2";
    case Product::g4:
      return "g4";
    case Product::g5:
      return "g5";
  }
  return "unknown";
}

M1Result run_m1(const Context& ctx, const Instance& inst, const SbParams& params,
                const M1Options& options, int trace_steps) {
  const auto range = validate(ctx, params, options, trace_steps);
  auto local_params = params;
  local_params.replicas = range.count;
  local_params.first_replica += range.first;
  auto gpu = options.gpu;
  gpu::SbGpuReport report;
  gpu.device = ctx.device;
  gpu.report = &report;
  const bool spin = options.gather_spins;
  const bool state = options.gather_final_state && gpu.keep_final_state;

  check_mpi(MPI_Barrier(ctx.comm), "MPI_Barrier");
  const auto t0 = Clock::now();
  ErrorText message{};
  ReplicaType replica_type;
  GatherLayout layout(0);
  SbResult local;
  M1Result output;
  ReportBuffers packed;
  std::vector<int> integers;
  std::vector<double> times;
  std::vector<char> texts;
  std::vector<std::int64_t> firsts;
  try {
    local = solve(options.product, inst, local_params, gpu);
    if (ctx.rank == options.fail_rank) {
      throw Error("injected failure");
    }
    packed.integers = {ctx.device, range.count, local.threads, report.candidates, report.chosen};
    packed.times = {local.times.prep_ms, local.times.run_ms, local.times.check_ms,
                    report.tuning_ms};
    pack_text(packed.texts.data(), gpu_device_info(ctx.device).name);
    pack_text(packed.texts.data() + kTextBytes, report.product);
    pack_text(packed.texts.data() + 2 * kTextBytes, report.algorithm);
    replica_type.create();
    if (ctx.rank == 0) {
      const auto size = static_cast<std::size_t>(ctx.size);
      layout = GatherLayout(ctx.size);
      integers.resize(5 * size);
      times.resize(4 * size);
      texts.resize(3 * kTextBytes * size);
      firsts.resize(size);
      output.ranks.resize(size);
      for (auto& rank : output.ranks) {
        rank.gpu_name.reserve(kTextBytes - 1);
        rank.report.product.reserve(kTextBytes - 1);
        rank.report.algorithm.reserve(kTextBytes - 1);
      }
      output.result.per_replica.resize(params.replicas);
      const auto elements = static_cast<std::uint64_t>(local.n) * params.replicas;
      if ((spin && elements > output.result.best_spins.max_size()) ||
          (state && elements > output.result.final_x.max_size())) {
        throw Error("gathered state exceeds the host vector size limit");
      }
      if (spin) {
        output.result.best_spins.resize(static_cast<std::size_t>(elements));
      }
      if (state) {
        output.result.final_x.resize(static_cast<std::size_t>(elements));
        output.result.final_y.resize(static_cast<std::size_t>(elements));
      }
    }
  } catch (const std::exception& error) {
    const char* why = error.what();
    std::snprintf(message.data(), message.size(), "%s", *why == '\0' ? "exception" : why);
  } catch (...) {
    std::snprintf(message.data(), message.size(), "%s", "unknown exception");
  }
  const int failed = message[0] != '\0';
  int any_failed = 0;
  check_mpi(MPI_Allreduce(&failed, &any_failed, 1, MPI_INT, MPI_MAX, ctx.comm), "MPI_Allreduce");
  if (any_failed) {
    collective_error(ctx, message);
  }

  const auto t1 = Clock::now();
  auto& result = output.result;
  gather(ctx, local.per_replica, result.per_replica, params.replicas, range, 1, replica_type.get(),
         layout);
  if (spin) {
    gather(ctx, local.best_spins, result.best_spins, params.replicas, range, local.n, MPI_INT8_T,
           layout);
  }
  if (state) {
    gather(ctx, local.final_x, result.final_x, params.replicas, range, local.n, MPI_FLOAT, layout);
    gather(ctx, local.final_y, result.final_y, params.replicas, range, local.n, MPI_FLOAT, layout);
  }
  collect_reports(ctx, packed, local_params.first_replica, integers, times, texts, firsts);
  const auto t2 = Clock::now();
  if (ctx.rank != 0) {
    return {};
  }

  result.n = local.n;
  result.steps = local.steps;
  result.c0 = local.c0;
  result.total_weight = local.total_weight;
  result.replicas = params.replicas;
  result.first_replica = params.first_replica;
  for (std::size_t k = 0; k < output.ranks.size(); ++k) {
    auto& rank = output.ranks[k];
    const auto* ints = integers.data() + 5 * k;
    const auto* ms = times.data() + 4 * k;
    const auto* text = texts.data() + 3 * kTextBytes * k;
    rank.rank = static_cast<int>(k);
    rank.device = ints[0];
    rank.replicas = ints[1];
    rank.threads = ints[2];
    rank.report.candidates = ints[3];
    rank.report.chosen = ints[4];
    rank.report.tuning_ms = ms[3];
    rank.comm_ms = 0;  // M1 exchanges nothing during the steps.
    rank.first_replica = firsts[k];
    rank.times = {ms[0], ms[1], ms[2]};
    rank.gpu_name.assign(text);
    rank.report.product.assign(text + kTextBytes);
    rank.report.algorithm.assign(text + 2 * kTextBytes);
    result.threads = std::max(result.threads, rank.threads);
    result.times.prep_ms = std::max(result.times.prep_ms, rank.times.prep_ms);
    result.times.run_ms = std::max(result.times.run_ms, rank.times.run_ms);
    result.times.check_ms = std::max(result.times.check_ms, rank.times.check_ms);
  }
  output.solve_ms = std::chrono::duration<double, std::milli>(t2 - t0).count();
  output.comm_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
  return output;
}

}  // namespace sbmc::multi
