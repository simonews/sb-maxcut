// sbmc_bench: microbenchmarks of the GPU (phase 08, E4, first part): memory bandwidth, PCIe,
// compute throughput and launch cost, the roofs of the roofline, with the SM clock measured
// inside the kernels; and (part 3) the N x R layout benchmark.
//
//   sbmc_bench bandwidth|pcie|compute|launch|all [--device D] [--quick] [--warmup-ms 500]
//              [--min-time-ms 1000] [--min-reps 5] [--round K] [--out FILE] [--notes TEXT]
//              [--no-telemetry]
//   sbmc_bench layout [--gset DIR] [--components product,update,transpose,pack] and the same
//              common options
//
//   sbmc_bench pinned [--max-gib 14] [--quick] [--device D] [--out FILE] [--notes TEXT]
// Standalone pinned probe (excluded from all): allocation limits, isolated and concurrent
// H2D and INT8 GEMM. One warm-up and five samples. Quick limits allocations to 1 GiB and
// uses a smaller GEMM. Micro schema 1 keeps GOP/s, divide by 1000 for TOP/s.
//
// Other points: warm-up with the same work until --warmup-ms have passed (at least one
// repetition; the GPU starts from an idle state), then repetitions until there are at least
// --min-reps of them and at least --min-time-ms have passed (wall clock); the time of every
// repetition comes from two CUDA events around the work (from the host clock for the launch
// benchmark); the row has their median, first and third quartile (linear interpolation), and the
// telemetry of nvidia-smi on the window of the repetitions (src/gpu/gpu_sampler.hpp; not with
// --no-telemetry). The result of every repetition is checked on the host (check PASS|FAIL), so
// that the compiler cannot remove the measured work. Every kernel but the empty one measures its
// SM clock (clock64 against %globaltimer, src/gpu/bench/bench_kernels.hpp): sm_clock_kernel_mhz
// is the median over the blocks and the repetitions, using the blocks that last at least 20 us
// (kMinProbeNs); empty for cudaMemcpy, the copies and the launches, and when no block is that
// long (the smallest bandwidth points). A block is also discarded when one of its %globaltimer
// readings is 0 or ns_end <= ns_begin, or when its clock is outside [100, 5000] MHz
// (block_clock), because on the laptop the timer sometimes read 0 in a block and the median of a
// short point became about 1e-11 MHz; a point with blocks discarded for a zero timer or a clock
// out of range gets one line on stderr (micro schema 1 unchanged).
//
// Benchmarks (kernel names in the CSV):
// - bandwidth: read (sum of the words, checked), write (fill, checked), copy (checked) with
//   128-bit accesses and persistent grids, and memcpy_d2d (cudaMemcpyAsync device to device);
//   arrays of 1, 2, 4, ..., 1024 MiB; bytes counted: read N, write N, copy and memcpy_d2d 2N;
//   gbps = bytes / median / 10^9;
// - pcie: h2d_pinned, h2d_pageable, d2h_pinned, d2h_pageable (cudaMemcpyAsync), 1 to 256 MiB;
// - bmma and bmma256 count two operations per bit product. On pre-sm_80 binaries
//   bmma256 writes check=SKIP, reps=0, empty measurements and a skip reason in notes.
// - compute: ffma (2 operations per FMA), dp4a (8), popc (64 equivalent operations per 32-bit
//   word: 32 products of +-1 and their sum; words per second = gops / 64), imma (WMMA
//   m16n16k16 s8 -> s32, 8192 per mma_sync), hmma (WMMA m16n16k16 FP16 -> FP32, 8192); gops =
//   ops / median / 10^9; ops_per_clk_sm = ops per second / (SMs x sm_clock_kernel_mhz x 10^6);
// - launch: launch_latency (an empty kernel <<<1, 32>>> and the synchronization of the stream)
//   and launch_batch_10000 (10000 launches, then one synchronization); per launch: t_median_ms /
//   10000.
// --quick: arrays of at most 64 MiB, fewer iterations of the compute kernels, --min-time-ms 50
// and --warmup-ms 20 unless given; for the tests.
//
// CSV, micro schema 1 (one row per point; header and rules of the columns below, kColumns):
// --out FILE gets the header when missing or empty; a file with another first line or with a
// partial last line is an error (exit status 1) and is not modified. Without --out no file is
// written. Rows are appended point by point, so a failure keeps the rows already measured. Every
// point also prints one line "BENCH ..." on stdout; the last line is "BENCH_DONE rows=<n>
// fail=<k> seconds=<s>".
//
// layout (src/gpu/bench/layout.hpp; all does not include it): the step of the solvers split into
// its parts, in column-major (col: element (i, r) at i + r N_pad) and row-major (row: at
// i R + r) order, N_pad = N rounded up to a multiple of 32 with zero padding rows, columns and
// signs. Dimensions: dense N 8000 and 20000 (J from DenseSpinGlass{N, 8003}, dense_rows_int8,
// INT8 and FP32 on the device) and sparse G22 and G81 (J = -w in CSR from --gset, default
// data/gset; a missing or unreadable file is an error, before the GPU is used); R = 1, 2, 4,
// ..., 2048. --quick: N 1031, G22, R 1, 4, 33, and --min-time-ms 20 and --warmup-ms 20 unless
// given. --components selects the components (default all four):
// - product: sgemm (col, row), lt_int8 (col TN, row with S and F in CUBLASLT_ORDER_ROW),
//   gemmex_int8 (row), dense; spmm_fp32 and spmm_int8 with ALG1, ALG2, ALG3 (col, row), sparse;
// - update: update_f32 and update_i32, one dSB step with e_r = sum_i s_i F_i, for every distinct
//   N_pad of the run (8000, 20000 and 2016 of G22; G81 shares 20000);
// - transpose: transpose_s8 (signs row -> col) and transpose_i32 (fields col -> row), the row
//   path of lt_int8 through its TN form (layout "row"), dense;
// - pack: the signs into R x N_pad/32 words (col, row), dense.
// Order: for every dimension (dense, then sparse), R and kernel (with its algorithm), col before
// row; the device buffers are allocated and freed per group (dimension; R and component), so
// that the largest dimension uses about 3 GiB of device memory. Every point is checked on its
// first run on fresh data, before the measured repetitions: products on the columns 0 and R - 1
// and on 256 elements from Philox against int64 on the host; update with e_r exact, x and y
// within 1e-5 of sb_update on the host and the new signs equal to sb_sign of the device x;
// transposes and pack exact. A combination that the library rejects gives a row with check
// UNSUPPORTED, reps 0 and empty times (with the call and the status on the LAYOUT line of
// stdout); it is not a failure. Bytes and operations: dense products 2 N_pad^2 R operations,
// |J| + |S| + |F| bytes; sparse products 2 nnz R, nnz (4 + value) + 4 (n + 1) + |S| + |F| (|S|
// and |F| of the N_pad x R matrices); update |x| + |y| + |F| + |s| + |s_out| + 8 R; transpose twice
// the matrix; pack N_pad R + N_pad R / 8. One line "LAYOUT ..." per row on stdout, the last line
// "BENCH_DONE rows=<n> fail=<k> unsupported=<u> seconds=<s>". CSV: layout schema 1 (kLayoutColumns
// below), with the rules of the file of micro schema 1.
//
// Exit status: 0 every check PASS (or UNSUPPORTED); 1 a check FAIL, a CUDA error, an error of the
// file or of the G-set; 2 an error of the command line (before the GPU is used; also --device
// beyond the devices, --gset or --components without layout); 77 no CUDA device. Messages on
// stderr start with "sbmc_bench: ".
#include <cuda_runtime_api.h>
#include <cusparse.h>

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <map>
#include <numeric>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <type_traits>
#include <vector>

#include <CLI11/CLI11.hpp>
#include <sbmc/build_info.hpp>
#include <sbmc/error.hpp>
#include <sbmc/gpu_info.hpp>
#include <sbmc/instance.hpp>
#include <sbmc/results.hpp>
#include <sbmc/rudy.hpp>
#include <sbmc/sb.hpp>

#include "gpu/bench/bench_kernels.hpp"
#include "gpu/bench/layout.hpp"
#include "gpu/check.hpp"
#include "gpu/gpu_sampler.hpp"
#include "gpu/resources.hpp"
#include "gpu/sb_int8.hpp"

#ifndef SBMC_CUDA_COMPILER_VERSION
#define SBMC_CUDA_COMPILER_VERSION "unknown"
#endif

namespace {

namespace bench = sbmc::gpu::bench;
using bench::BlockClock;
using bench::Kernel;
using bench::Shape;
using sbmc::gpu::DeviceBuffer;
using sbmc::gpu::GpuSampler;
using sbmc::gpu::PinnedBuffer;
using Clock = std::chrono::steady_clock;

constexpr int kExitPass = 0;
constexpr int kExitFail = 1;
constexpr int kExitUsage = 2;
constexpr int kExitSkip = 77;

constexpr int kMicroSchemaVersion = 1;
constexpr std::string_view kMicroSchema = "micro schema 1";
constexpr std::size_t kMiB = std::size_t{1} << 20;
constexpr int kLaunchBatch = 10000;
// Shortest block whose clock is used: %globaltimer may advance in steps of 1 us, so a block of
// 20 us has an error of at most 5%. The shortest bandwidth points (a few us per block) may have no
// block that long, and then sm_clock_kernel_mhz is empty.
constexpr unsigned long long kMinProbeNs = 20000;
// Range of a plausible SM clock: above the largest maximum clock of the GPUs of the project
// (clocks.max.sm 3105 MHz on the laptop, 1590 MHz on the T4) and far above 0.
constexpr double kMinBlockMhz = 100.0;
constexpr double kMaxBlockMhz = 5000.0;

// Verdict on the clock probe of one block (pure, host only): used (with its MHz); short (below
// kMinProbeNs, or ns_end <= ns_begin with both readings nonzero: the timer did not advance);
// discarded (a %globaltimer reading is 0, or the clock is outside [kMinBlockMhz, kMaxBlockMhz],
// cycles <= 0 included). Only the discarded blocks are reported on stderr.
enum class BlockVerdict { used, short_block, discarded };

struct BlockClockMhz {
  BlockVerdict verdict = BlockVerdict::short_block;
  double mhz = 0.0;
};

constexpr BlockClockMhz block_clock(long long clock_begin, long long clock_end,
                                    unsigned long long ns_begin,
                                    unsigned long long ns_end) noexcept {
  if (ns_begin == 0 || ns_end == 0) {
    return {BlockVerdict::discarded, 0.0};
  }
  if (ns_end <= ns_begin || ns_end - ns_begin < kMinProbeNs) {
    return {BlockVerdict::short_block, 0.0};
  }
  const double mhz = static_cast<double>(clock_end - clock_begin) /
                     static_cast<double>(ns_end - ns_begin) * 1000.0;
  if (!(mhz >= kMinBlockMhz && mhz <= kMaxBlockMhz)) {
    return {BlockVerdict::discarded, mhz};
  }
  return {BlockVerdict::used, mhz};
}

// Micro schema 1. Empty field: not defined for the row (for example gbps of a compute kernel,
// or the telemetry with --no-telemetry or without nvidia-smi).
// schema_version (1); timestamp (UTC, end of the point); git_hash, dirty, compiler (C++ compiler
// and nvcc) of the build; host, os; gpu (name), cc ("8.9"), sm_count; driver (the CUDA version of
// the driver, "13.5"), cuda_runtime ("13.4"), cublas ("13.8.0"); round (--round); bench, kernel;
// size_bytes (the array, bandwidth and pcie); bytes and ops per repetition; reps; t_median_ms,
// t_q1_ms, t_q3_ms; gbps; gops; sm_clock_kernel_mhz; ops_per_clk_sm; the telemetry of the window:
// sm_clock_avg_mhz, sm_clock_min_mhz, temp_max_c, power_avg_w, pstates ("P0;P2"),
// clock_event_reasons (OR of the masks, "0x..."), samples; check (PASS or FAIL); notes.
constexpr std::array<std::string_view, 36> kColumns = {"schema_version",
                                                       "timestamp",
                                                       "git_hash",
                                                       "dirty",
                                                       "host",
                                                       "os",
                                                       "gpu",
                                                       "cc",
                                                       "sm_count",
                                                       "driver",
                                                       "cuda_runtime",
                                                       "cublas",
                                                       "compiler",
                                                       "round",
                                                       "bench",
                                                       "kernel",
                                                       "size_bytes",
                                                       "bytes",
                                                       "ops",
                                                       "reps",
                                                       "t_median_ms",
                                                       "t_q1_ms",
                                                       "t_q3_ms",
                                                       "gbps",
                                                       "gops",
                                                       "sm_clock_kernel_mhz",
                                                       "ops_per_clk_sm",
                                                       "sm_clock_avg_mhz",
                                                       "sm_clock_min_mhz",
                                                       "temp_max_c",
                                                       "power_avg_w",
                                                       "pstates",
                                                       "clock_event_reasons",
                                                       "samples",
                                                       "check",
                                                       "notes"};

struct Options {
  std::string bench;
  int device = 0;
  bool quick = false;
  int max_gib = 14;
  int warmup_ms = 500;
  int min_time_ms = 1000;
  int min_reps = 5;
  int round = 1;
  std::string out;
  std::string notes;
  bool no_telemetry = false;
  std::string gset = "data/gset";       // layout only
  std::vector<std::string> components;  // layout only; empty: all
};

// Copied from sbmc_spectrum.cpp: decimal integers only (CLI11 would accept octal and hexadecimal).
CLI::Validator decimal_integer() {
  return {[](std::string& value) -> std::string {
            const std::size_t sign = !value.empty() && (value[0] == '-' || value[0] == '+') ? 1 : 0;
            if (value.size() == sign ||
                value.find_first_not_of("0123456789", sign) != std::string::npos) {
              return "'" + value + "' is not a decimal integer";
            }
            const std::size_t first = value.find_first_not_of('0', sign);
            value =
                value.substr(0, sign) + (first == std::string::npos ? "0" : value.substr(first));
            return {};
          },
          "", "DECIMAL"};
}

int usage_error(std::string_view message) {
  std::cerr << "sbmc_bench: " << message << "\nRun with --help for more information.\n";
  return kExitUsage;
}

// Seven significant digits, shortest notation.
std::string number(double value) {
  std::array<char, 64> text{};
  const auto [end, error] =
      std::to_chars(text.data(), text.data() + text.size(), value, std::chars_format::general, 7);
  return error == std::errc{} ? std::string(text.data(), end) : std::string("nan");
}

std::string optional_number(const std::optional<double>& value) {
  return value ? number(*value) : std::string();
}

// CUDA versions are 1000 * major + 10 * minor.
std::string cuda_version(int encoded) {
  return std::to_string(encoded / 1000) + "." + std::to_string((encoded % 1000) / 10);
}

std::string utc_timestamp() {
  const std::time_t seconds =
      std::chrono::system_clock::to_time_t(std::chrono::system_clock::now());
  const std::tm* const utc = std::gmtime(&seconds);
  std::array<char, 32> text{};
  if (utc == nullptr || std::strftime(text.data(), text.size(), "%Y-%m-%dT%H:%M:%SZ", utc) == 0) {
    return "unknown";
  }
  return text.data();
}

std::string trim(std::string text) {
  const auto first = text.find_first_not_of(" \t\r\n");
  if (first == std::string::npos) {
    return {};
  }
  const auto last = text.find_last_not_of(" \t\r\n");
  return text.substr(first, last - first + 1);
}

// As in sbmc_run.cpp: the first line of a file, "unknown" when missing or empty.
std::string first_line_of(const std::filesystem::path& file) {
  std::ifstream in(file);
  std::string line;
  if (!in || !std::getline(in, line)) {
    return "unknown";
  }
  line = trim(std::move(line));
  return line.empty() ? "unknown" : line;
}

// As in sbmc_run.cpp: PRETTY_NAME of /etc/os-release, without quotes.
std::string os_pretty_name() {
  std::ifstream in("/etc/os-release");
  std::string line;
  constexpr std::string_view kKey = "PRETTY_NAME=";
  while (in && std::getline(in, line)) {
    if (line.compare(0, kKey.size(), kKey) != 0) {
      continue;
    }
    std::string value = trim(line.substr(kKey.size()));
    if (value.size() >= 2 && (value.front() == '"' || value.front() == '\'') &&
        value.back() == value.front()) {
      value = value.substr(1, value.size() - 2);
    }
    std::string unescaped;
    for (std::size_t k = 0; k < value.size(); ++k) {
      if (value[k] == '\\' && k + 1 < value.size()) {
        ++k;
      }
      unescaped.push_back(value[k]);
    }
    unescaped = trim(std::move(unescaped));
    return unescaped.empty() ? "unknown" : unescaped;
  }
  return "unknown";
}

double ms_since(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

// Quantile with linear interpolation between the order statistics (h = (n - 1) p).
double quantile(const std::vector<double>& sorted, double p) {
  if (sorted.empty()) {
    return 0.0;
  }
  const double h = (static_cast<double>(sorted.size()) - 1.0) * p;
  const auto low = static_cast<std::size_t>(h);
  const std::size_t high = std::min(low + 1, sorted.size() - 1);
  return sorted[low] + (h - static_cast<double>(low)) * (sorted[high] - sorted[low]);
}

std::vector<double> sorted_copy(std::vector<double> values) {
  std::sort(values.begin(), values.end());
  return values;
}

// --- The output file --------------------------------------------------------------------------

template <std::size_t Count>
std::string header_of(const std::array<std::string_view, Count>& columns) {
  const std::vector<std::string> names(columns.begin(), columns.end());
  return sbmc::csv_line(names);
}

std::string header_line() {
  return header_of(kColumns);
}

// IoError when FILE exists, is not empty, and its first line is not `header` (of `schema`, for the
// message) or its last byte is not '\n'; the file is not modified. Returns true when it is missing
// or empty.
bool check_output_file(const std::filesystem::path& file, const std::string& header,
                       std::string_view schema) {
  std::error_code error;
  if (!std::filesystem::exists(file, error)) {
    if (error) {
      throw sbmc::IoError("cannot access " + file.string() + ": " + error.message());
    }
    return true;
  }
  if (std::filesystem::is_directory(file, error)) {
    throw sbmc::IoError(file.string() + " is a directory");
  }
  const std::uintmax_t size = std::filesystem::file_size(file, error);
  if (error) {
    throw sbmc::IoError("cannot access " + file.string() + ": " + error.message());
  }
  if (size == 0) {
    return true;
  }
  std::ifstream in(file, std::ios::binary);
  std::string first;
  if (!in || !std::getline(in, first)) {
    throw sbmc::IoError("cannot read " + file.string());
  }
  if (first != header) {
    throw sbmc::IoError(file.string() + ": the first line is not the header of " +
                        std::string(schema) + "; the file was not modified");
  }
  in.clear();
  in.seekg(-1, std::ios::end);
  char last = '\0';
  if (!in.get(last) || last != '\n') {
    throw sbmc::IoError(file.string() +
                        ": the last line is partial (no final line break); the file was not "
                        "modified");
  }
  return false;
}

void append_row(const std::filesystem::path& file, const std::string& header,
                std::string_view schema, const std::vector<std::string>& row) {
  const std::string line = sbmc::csv_line(row) + '\n';
  const bool empty = check_output_file(file, header, schema);
  std::ofstream out(file, std::ios::binary | std::ios::app);
  if (empty) {
    out << header << '\n';
  }
  out << line;
  out.flush();
  if (!out) {
    throw sbmc::IoError("cannot write " + file.string());
  }
}

// --- The benchmarks ---------------------------------------------------------------------------

struct Rep {
  double ms = 0.0;
  bool ok = true;
};

struct Measured {
  std::vector<double> ms;
  std::vector<double> block_mhz;
  int discarded_blocks = 0;  // BlockVerdict::discarded
  bool ok = true;
  Clock::time_point first;
  Clock::time_point last;
};

// The 16 x 16 matrices of the tensor-core kernels, entries in {-1, 0, 1}: A row-major, B
// column-major (b[16 j + k] = B[k][j]), and C = A B.
struct TileCase {
  std::array<int, bench::kTileElements> a{};
  std::array<int, bench::kTileElements> b{};
  std::array<int, bench::kTileElements> c{};

  TileCase() {
    for (int i = 0; i < 16; ++i) {
      for (int k = 0; k < 16; ++k) {
        a[16 * i + k] = (i + 2 * k) % 3 - 1;
        b[16 * i + k] = (2 * i + k + 1) % 3 - 1;  // column i of B
      }
    }
    for (int i = 0; i < 16; ++i) {
      for (int j = 0; j < 16; ++j) {
        int sum = 0;
        for (int k = 0; k < 16; ++k) {
          sum += a[16 * i + k] * b[16 * j + k];
        }
        c[16 * i + j] = sum;
      }
    }
  }
};

// The bits of -1, 0 and 1 in FP16.
std::uint16_t half_bits(int value) {
  return value == 0 ? std::uint16_t{0}
                    : (value > 0 ? std::uint16_t{0x3c00} : std::uint16_t{0xbc00});
}

class Runner {
 public:
  Runner(const Options& options, const sbmc::DeviceInfo& info, GpuSampler* sampler)
      : options_(options), info_(info), sampler_(sampler), header_(header_line()) {
    int max_blocks = 1;
    for (const Kernel kernel :
         {Kernel::read, Kernel::write, Kernel::copy, Kernel::ffma, Kernel::dp4a, Kernel::popc,
          Kernel::imma, Kernel::hmma, Kernel::bmma, Kernel::bmma256}) {
      if (kernel == Kernel::bmma256 && bench::bmma256_version() < 80) {
        continue;
      }
      max_blocks = std::max(max_blocks, bench::kernel_shape(kernel, info_.sm_count).blocks);
    }
    clocks_ = DeviceBuffer<BlockClock>(static_cast<std::size_t>(max_blocks));
    host_clocks_.resize(static_cast<std::size_t>(max_blocks));
    const int cublas_major = info_.cublas_version / 10000;
    const int cublas_minor = (info_.cublas_version / 100) % 100;
    const int cublas_patch = info_.cublas_version % 100;
    fixed_ = {std::to_string(kMicroSchemaVersion),
              "",  // timestamp, per row
              std::string(sbmc::build_info::git_hash),
              sbmc::build_info::dirty < 0 ? std::string() : std::to_string(sbmc::build_info::dirty),
              first_line_of("/proc/sys/kernel/hostname"),
              os_pretty_name() + " / " + first_line_of("/proc/sys/kernel/osrelease"),
              info_.name,
              std::to_string(info_.cc_major) + "." + std::to_string(info_.cc_minor),
              std::to_string(info_.sm_count),
              cuda_version(info_.driver_version),
              cuda_version(info_.runtime_version),
              std::to_string(cublas_major) + "." + std::to_string(cublas_minor) + "." +
                  std::to_string(cublas_patch),
              std::string(sbmc::build_info::compiler) + " / nvcc " + SBMC_CUDA_COMPILER_VERSION,
              std::to_string(options_.round)};
  }

  void run(std::string_view which) {
    if (which == "bandwidth") {
      bandwidth();
    } else if (which == "pcie") {
      pcie();
    } else if (which == "pinned") {
      pinned();
    } else if (which == "compute") {
      compute();
    } else if (which == "launch") {
      launch();
    }
  }

  int rows() const { return rows_; }
  int failures() const { return failures_; }

 private:
  cudaStream_t stream() const { return stream_.get(); }

  void synchronize() const { SBMC_CUDA_CHECK(cudaStreamSynchronize(stream())); }

  void to_host(void* destination, const void* source, std::size_t bytes) const {
    SBMC_CUDA_CHECK(cudaMemcpyAsync(destination, source, bytes, cudaMemcpyDeviceToHost, stream()));
    synchronize();
  }

  template <class Work>
  double timed(Work&& work) {
    timer_.start(stream());
    work();
    timer_.stop(stream());
    return timer_.elapsed_ms();
  }

  // The MHz of every block of the last kernel that block_clock uses, appended to
  // measured.block_mhz; the discarded blocks counted in measured.discarded_blocks.
  void collect_clocks(int blocks, Measured& measured) {
    const auto count = static_cast<std::size_t>(blocks);
    to_host(host_clocks_.data(), clocks_.data(), count * sizeof(BlockClock));
    for (std::size_t k = 0; k < count; ++k) {
      const BlockClock& c = host_clocks_[k];
      const BlockClockMhz probe = block_clock(c.clock_begin, c.clock_end, c.ns_begin, c.ns_end);
      if (probe.verdict == BlockVerdict::used) {
        measured.block_mhz.push_back(probe.mhz);
      } else if (probe.verdict == BlockVerdict::discarded) {
        ++measured.discarded_blocks;
      }
    }
  }

  // Warm-up, then the repetitions of the protocol. clock_blocks: the blocks whose clocks the
  // repetition writes (0: none).
  template <class RepFunction>
  Measured measure(RepFunction&& rep, int clock_blocks) {
    Measured measured;
    const Clock::time_point warm_start = Clock::now();
    do {
      measured.ok = rep().ok && measured.ok;
    } while (ms_since(warm_start) < options_.warmup_ms);
    measured.first = Clock::now();
    while (static_cast<int>(measured.ms.size()) < options_.min_reps ||
           ms_since(measured.first) < options_.min_time_ms) {
      const Rep result = rep();
      measured.ms.push_back(result.ms);
      measured.ok = result.ok && measured.ok;
      if (clock_blocks > 0) {
        collect_clocks(clock_blocks, measured);
      }
    }
    measured.last = Clock::now();
    return measured;
  }

  // Device words [0, count) equal to expected(j)?
  template <class Expected>
  bool device_words_are(const std::uint32_t* device, std::size_t count, Expected expected) {
    check_.resize(std::max(check_.size(), count));
    to_host(check_.data(), device, count * sizeof(std::uint32_t));
    for (std::size_t j = 0; j < count; ++j) {
      if (check_[j] != expected(j)) {
        return false;
      }
    }
    return true;
  }

  static bool host_words_are_iota(const std::uint32_t* host, std::size_t count) {
    for (std::size_t j = 0; j < count; ++j) {
      if (host[j] != static_cast<std::uint32_t>(j)) {
        return false;
      }
    }
    return true;
  }

  void record(std::string_view bench_name, std::string_view kernel,
              std::optional<std::size_t> size_bytes, std::optional<double> bytes,
              std::optional<double> ops, const Measured& measured, bool check,
              const std::string& detail = {}) {
    sbmc::gpu::TelemetryWindow window;
    bool telemetry = false;
    if (sampler_ != nullptr) {
      std::this_thread::sleep_until(measured.last + GpuSampler::kWindowTail);
      telemetry = sampler_->active() || sampler_->sample_count() > 0;
      if (telemetry) {
        window = sampler_->window(measured.first, measured.last);
      }
    }
    const std::vector<double> times = sorted_copy(measured.ms);
    const double median = quantile(times, 0.5);
    const double seconds = median / 1000.0;
    std::optional<double> clock_mhz;
    if (!measured.block_mhz.empty()) {
      clock_mhz = quantile(sorted_copy(measured.block_mhz), 0.5);
    }
    if (measured.discarded_blocks > 0) {
      std::cerr << "sbmc_bench: " << kernel
                << (size_bytes ? "@" + std::to_string(*size_bytes) : std::string()) << ": "
                << measured.discarded_blocks
                << " block clock(s) discarded (timer 0 or MHz outside [100, 5000])\n";
    }
    std::optional<double> gbps;
    std::optional<double> gops;
    std::optional<double> ops_per_clk_sm;
    if (bytes && seconds > 0.0) {
      gbps = *bytes / seconds / 1e9;
    }
    if (ops && seconds > 0.0) {
      gops = *ops / seconds / 1e9;
      if (clock_mhz && *clock_mhz > 0.0) {
        ops_per_clk_sm = *ops / seconds / (info_.sm_count * *clock_mhz * 1e6);
      }
    }
    std::vector<std::string> row = fixed_;
    row[1] = utc_timestamp();
    row.push_back(std::string(bench_name));
    row.push_back(std::string(kernel));
    row.push_back(size_bytes ? std::to_string(*size_bytes) : std::string());
    row.push_back(optional_number(bytes));
    row.push_back(optional_number(ops));
    row.push_back(std::to_string(measured.ms.size()));
    row.push_back(number(median));
    row.push_back(number(quantile(times, 0.25)));
    row.push_back(number(quantile(times, 0.75)));
    row.push_back(optional_number(gbps));
    row.push_back(optional_number(gops));
    row.push_back(optional_number(clock_mhz));
    row.push_back(optional_number(ops_per_clk_sm));
    row.push_back(telemetry ? optional_number(window.sm_clock_avg_mhz) : std::string());
    row.push_back(telemetry ? optional_number(window.sm_clock_min_mhz) : std::string());
    row.push_back(telemetry ? optional_number(window.temp_max_c) : std::string());
    row.push_back(telemetry ? optional_number(window.power_avg_w) : std::string());
    row.push_back(telemetry ? window.pstates : std::string());
    row.push_back(telemetry && window.clock_event_reasons
                      ? sbmc::gpu::format_event_reasons(*window.clock_event_reasons)
                      : std::string());
    row.push_back(telemetry ? std::to_string(window.samples) : std::string());
    row.push_back(check ? "PASS" : "FAIL");
    row.push_back(detail.empty() ? options_.notes : options_.notes + " stop=" + detail);
    if (!options_.out.empty()) {
      append_row(options_.out, header_, kMicroSchema, row);
    }
    std::printf(
        "BENCH %s %s size_bytes=%s reps=%zu t_median_ms=%s gbps=%s gops=%s "
        "sm_clock_kernel_mhz=%s samples=%s check=%s\n",
        row[14].c_str(), row[15].c_str(), row[16].empty() ? "-" : row[16].c_str(),
        measured.ms.size(), row[20].c_str(), row[23].empty() ? "-" : row[23].c_str(),
        row[24].empty() ? "-" : row[24].c_str(), row[25].empty() ? "-" : row[25].c_str(),
        row[33].empty() ? "-" : row[33].c_str(), row[34].c_str());
    std::fflush(stdout);
    ++rows_;
    if (!check) {
      ++failures_;
    }
  }

  std::size_t max_bytes(std::size_t full_mib) const {
    return (options_.quick ? std::min<std::size_t>(64, full_mib) : full_mib) * kMiB;
  }

  void bandwidth() {
    const std::size_t largest = max_bytes(1024);
    DeviceBuffer<std::uint32_t> source(largest / 4);
    DeviceBuffer<std::uint32_t> destination(largest / 4);
    DeviceBuffer<unsigned long long> sum(1);
    const Shape read_shape = bench::kernel_shape(Kernel::read, info_.sm_count);
    const Shape write_shape = bench::kernel_shape(Kernel::write, info_.sm_count);
    const Shape copy_shape = bench::kernel_shape(Kernel::copy, info_.sm_count);
    const auto iota = [](std::size_t j) { return static_cast<std::uint32_t>(j); };
    for (std::size_t bytes = kMiB; bytes <= largest; bytes *= 2) {
      const std::size_t words = bytes / 4;
      bench::fill_iota(read_shape, source.data(), words, stream());
      synchronize();

      const unsigned long long expected_sum =
          static_cast<unsigned long long>(words) * (words - 1) / 2;
      unsigned long long host_sum = 0;
      Measured measured = measure(
          [&] {
            SBMC_CUDA_CHECK(cudaMemsetAsync(sum.data(), 0, sizeof(unsigned long long), stream()));
            Rep rep;
            rep.ms = timed([&] {
              bench::launch_read(read_shape, source.data(), words, sum.data(), clocks_.data(),
                                 stream());
            });
            to_host(&host_sum, sum.data(), sizeof(host_sum));
            rep.ok = host_sum == expected_sum;
            return rep;
          },
          read_shape.blocks);
      record("bandwidth", "read", bytes, static_cast<double>(bytes), std::nullopt, measured,
             measured.ok);

      std::uint32_t salt = 0;
      measured = measure(
          [&] {
            ++salt;
            Rep rep;
            rep.ms = timed([&] {
              bench::launch_write(write_shape, destination.data(), words, salt, clocks_.data(),
                                  stream());
            });
            return rep;
          },
          write_shape.blocks);
      bool ok = device_words_are(destination.data(), words, [salt](std::size_t j) {
        return static_cast<std::uint32_t>(j) ^ salt;
      });
      record("bandwidth", "write", bytes, static_cast<double>(bytes), std::nullopt, measured,
             measured.ok && ok);

      SBMC_CUDA_CHECK(cudaMemsetAsync(destination.data(), 0, bytes, stream()));
      measured = measure(
          [&] {
            Rep rep;
            rep.ms = timed([&] {
              bench::launch_copy(copy_shape, destination.data(), source.data(), words,
                                 clocks_.data(), stream());
            });
            return rep;
          },
          copy_shape.blocks);
      ok = device_words_are(destination.data(), words, iota);
      record("bandwidth", "copy", bytes, 2.0 * static_cast<double>(bytes), std::nullopt, measured,
             measured.ok && ok);

      SBMC_CUDA_CHECK(cudaMemsetAsync(destination.data(), 0, bytes, stream()));
      measured = measure(
          [&] {
            Rep rep;
            rep.ms = timed([&] {
              SBMC_CUDA_CHECK(cudaMemcpyAsync(destination.data(), source.data(), bytes,
                                              cudaMemcpyDeviceToDevice, stream()));
            });
            return rep;
          },
          0);
      ok = device_words_are(destination.data(), words, iota);
      record("bandwidth", "memcpy_d2d", bytes, 2.0 * static_cast<double>(bytes), std::nullopt,
             measured, measured.ok && ok);
    }
  }

  // One copy direction of the PCIe benchmark: `bytes` from `source` to `destination`.
  Measured measure_copy(void* destination, const void* source, std::size_t bytes,
                        cudaMemcpyKind kind) {
    return measure(
        [&] {
          Rep rep;
          rep.ms = timed([&] {
            SBMC_CUDA_CHECK(cudaMemcpyAsync(destination, source, bytes, kind, stream()));
          });
          return rep;
        },
        0);
  }

  // Probe allocations separately. The cap leaves at least one GiB of available host RAM.
  void pinned_allocations() {
    constexpr std::size_t gib = 1024 * kMiB, chunk = gib / 4;
    std::ifstream mem("/proc/meminfo");
    std::size_t available = 0;
    for (std::string key; mem >> key;) {
      if (key == "MemAvailable:") {
        mem >> available;
        break;
      }
      std::string rest;
      std::getline(mem, rest);
    }
    if (!available) {
      throw sbmc::IoError("cannot read MemAvailable from /proc/meminfo");
    }
    const auto limit = (options_.quick ? 1 : options_.max_gib) * gib;
    const auto cap = std::min(limit, available * 1024 - std::min(gib, available * 1024));
    std::size_t total = 0;
    Measured chunks;
    chunks.first = Clock::now();
    std::string reason = "cap";
    {
      std::vector<PinnedBuffer<unsigned char>> blocks;
      while (total + chunk <= cap) {
        try {
          blocks.emplace_back(chunk);
          total += chunk;
        } catch (const sbmc::GpuError& e) {
          reason = e.what();
          sbmc::gpu::detail::forget_release_error(static_cast<cudaError_t>(e.code()));
          break;
        }
      }
      chunks.last = Clock::now();
      chunks.ms.push_back(ms_since(chunks.first));
    }
    record("pinned", "alloc_chunks", total, {}, {}, chunks, total >= gib, reason);

    Measured single;
    single.first = Clock::now();
    auto size = total;
    while (size) {
      try {
        PinnedBuffer<unsigned char> block(size);
        break;
      } catch (const sbmc::GpuError& e) {
        sbmc::gpu::detail::forget_release_error(static_cast<cudaError_t>(e.code()));
        size -= std::min(size, gib);
      }
    }
    single.last = Clock::now();
    single.ms.push_back(ms_since(single.first));
    record("pinned", "alloc_single", size, {}, {}, single, size != 0);
  }

  void pinned() {
    pinned_allocations();
    constexpr std::size_t bytes = 256 * kMiB;
    constexpr auto words = bytes / sizeof(std::uint32_t);
    PinnedBuffer<std::uint32_t> host(words);
    DeviceBuffer<std::uint32_t> dst(words);
    std::iota(host.data(), host.data() + words, std::uint32_t{0});
    const auto iota = [](std::size_t j) { return static_cast<std::uint32_t>(j); };
    const std::int64_t n = options_.quick ? 4096 : 20096;
    const int r = options_.quick ? 256 : 1024;
    const double ops = 2.0 * n * n * r;
    DeviceBuffer<std::int8_t> j(n * n), signs(n * r);
    DeviceBuffer<std::int32_t> f(n * r);
    sbmc::gpu::CublasLtHandle handle;
    sbmc::gpu::LtInt8Field field(handle.get(), n, r, 8);
    DeviceBuffer<unsigned char> workspace(sbmc::gpu::kSbInt8WorkspaceBytes);
    sbmc::gpu::Stream copy;
    SBMC_CUDA_CHECK(cudaMemsetAsync(j.data(), 1, j.bytes(), stream()));
    SBMC_CUDA_CHECK(cudaMemsetAsync(signs.data(), 1, signs.bytes(), stream()));
    synchronize();
    const auto transfer = [&] {
      SBMC_CUDA_CHECK(
          cudaMemcpyAsync(dst.data(), host.data(), bytes, cudaMemcpyHostToDevice, copy.get()));
    };
    const auto gemm = [&] {
      field.run(0, j.data(), signs.data(), f.data(), workspace.data(), stream());
    };
    const auto correct = [&] {
      std::vector<std::int32_t> out(f.size());
      to_host(out.data(), f.data(), f.bytes());
      return std::all_of(out.begin(), out.end(), [n](auto x) { return x == n; });
    };
    const auto isolated = [](cudaStream_t queue, const auto& op) {
      sbmc::gpu::EventTimer timer;
      Measured result;
      op();
      SBMC_CUDA_CHECK(cudaStreamSynchronize(queue));
      result.first = Clock::now();
      for (int i = 0; i < 5; ++i) {
        timer.start(queue);
        op();
        timer.stop(queue);
        result.ms.push_back(timer.elapsed_ms());
        result.ok = result.ok && result.ms.back() > 0;
      }
      result.last = Clock::now();
      return result;
    };
    const auto h2d = isolated(copy.get(), transfer);
    record("pinned", "h2d_alone", bytes, bytes, {}, h2d,
           h2d.ok && device_words_are(dst.data(), words, iota));
    const auto solo = isolated(stream(), gemm);
    record("pinned", "gemm_alone", j.bytes(), {}, ops, solo, solo.ok && correct());
    if (!solo.ok || !h2d.ok) {
      throw sbmc::Error("invalid isolated timings for pinned probe");
    }

    // Match the durations of the two batches using the isolated medians. Enqueue both
    // before waiting for either stop event. Store time per copy and per GEMM, respectively.
    const auto copy_ms = quantile(sorted_copy(h2d.ms), 0.5);
    const auto gemm_ms = quantile(sorted_copy(solo.ms), 0.5);
    constexpr int copies = 4;
    const int products =
        static_cast<int>(std::clamp(copies * copy_ms / gemm_ms + 0.5, 1.0, 100000.0));
    sbmc::gpu::EventTimer copy_timer, gemm_timer;
    Measured transfers, products_time;
    SBMC_CUDA_CHECK(cudaMemsetAsync(dst.data(), 0, bytes, copy.get()));
    SBMC_CUDA_CHECK(cudaMemsetAsync(f.data(), 0, f.bytes(), stream()));
    for (int rep = 0; rep < 6; ++rep) {
      if (rep == 1) {
        transfers.first = products_time.first = Clock::now();
      }
      copy_timer.start(copy.get());
      for (int i = 0; i < copies; ++i) {
        transfer();
      }
      copy_timer.stop(copy.get());
      gemm_timer.start(stream());
      for (int i = 0; i < products; ++i) {
        gemm();
      }
      gemm_timer.stop(stream());
      const double a = copy_timer.elapsed_ms() / copies;
      const double b = gemm_timer.elapsed_ms() / products;
      if (rep > 0) {
        transfers.ms.push_back(a);
        products_time.ms.push_back(b);
        transfers.ok = transfers.ok && a > 0;
        products_time.ok = products_time.ok && b > 0;
      }
    }
    transfers.last = products_time.last = Clock::now();
    record("pinned", "h2d_during_gemm", bytes, bytes, {}, transfers,
           transfers.ok && device_words_are(dst.data(), words, iota));
    record("pinned", "gemm_during_h2d", j.bytes(), {}, ops, products_time,
           products_time.ok && correct());
    std::printf("PINNED n=%lld R=%d gemm_alone_tops=%.6f gemm_during_h2d_tops=%.6f\n",
                static_cast<long long>(n), r, ops / gemm_ms / 1e9,
                ops / quantile(sorted_copy(products_time.ms), 0.5) / 1e9);
  }

  void pcie() {
    const std::size_t largest = max_bytes(256);
    const std::size_t largest_words = largest / 4;
    PinnedBuffer<std::uint32_t> pinned(largest_words);
    std::vector<std::uint32_t> pageable(largest_words);
    DeviceBuffer<std::uint32_t> device(largest_words);
    std::iota(pinned.data(), pinned.data() + largest_words, std::uint32_t{0});
    std::iota(pageable.begin(), pageable.end(), std::uint32_t{0});
    const auto iota = [](std::size_t j) { return static_cast<std::uint32_t>(j); };
    const Shape fill_shape = bench::kernel_shape(Kernel::read, info_.sm_count);
    for (std::size_t bytes = kMiB; bytes <= largest; bytes *= 2) {
      const std::size_t words = bytes / 4;
      const double moved = static_cast<double>(bytes);

      SBMC_CUDA_CHECK(cudaMemsetAsync(device.data(), 0, bytes, stream()));
      Measured measured = measure_copy(device.data(), pinned.data(), bytes, cudaMemcpyHostToDevice);
      bool ok = device_words_are(device.data(), words, iota);
      record("pcie", "h2d_pinned", bytes, moved, std::nullopt, measured, measured.ok && ok);

      SBMC_CUDA_CHECK(cudaMemsetAsync(device.data(), 0, bytes, stream()));
      measured = measure_copy(device.data(), pageable.data(), bytes, cudaMemcpyHostToDevice);
      ok = device_words_are(device.data(), words, iota);
      record("pcie", "h2d_pageable", bytes, moved, std::nullopt, measured, measured.ok && ok);

      bench::fill_iota(fill_shape, device.data(), words, stream());
      synchronize();
      std::fill(pinned.data(), pinned.data() + words, std::uint32_t{0});
      measured = measure_copy(pinned.data(), device.data(), bytes, cudaMemcpyDeviceToHost);
      ok = host_words_are_iota(pinned.data(), words);
      record("pcie", "d2h_pinned", bytes, moved, std::nullopt, measured, measured.ok && ok);

      std::fill(pageable.begin(), pageable.begin() + static_cast<std::ptrdiff_t>(words),
                std::uint32_t{0});
      measured = measure_copy(pageable.data(), device.data(), bytes, cudaMemcpyDeviceToHost);
      ok = host_words_are_iota(pageable.data(), words);
      record("pcie", "d2h_pageable", bytes, moved, std::nullopt, measured, measured.ok && ok);
    }
  }

  // A compute kernel: launch() runs it once on the stream, check() reads and checks its output.
  template <class Launch, class Check>
  void compute_point(std::string_view kernel, Shape shape, double ops, Launch launch_kernel,
                     Check check_output) {
    const Measured measured = measure(
        [&] {
          Rep rep;
          rep.ms = timed(launch_kernel);
          rep.ok = check_output();
          return rep;
        },
        shape.blocks);
    record("compute", kernel, std::nullopt, std::nullopt, ops, measured, measured.ok);
  }

  void binary_point(bool wide) {
    const int sass = bench::bmma256_version();
    if (wide && sass < 80) {
      const auto reason = "bmma256 needs sm_80 or newer code, loaded sm_" + std::to_string(sass);
      std::vector<std::string> row = fixed_;
      row.resize(kColumns.size());
      row[1] = utc_timestamp();
      row[14] = "compute";
      row[15] = "bmma256";
      row[19] = "0";
      row[34] = "SKIP";
      row[35] = options_.notes + " skip=" + reason;
      if (!options_.out.empty()) {
        append_row(options_.out, header_, kMicroSchema, row);
      }
      ++rows_;
      std::printf("BENCH compute bmma256 reps=0 check=SKIP reason=%s\n", reason.c_str());
      return;
    }
    const Shape shape = bench::kernel_shape(wide ? Kernel::bmma256 : Kernel::bmma, info_.sm_count);
    const int iterations = options_.quick ? (1 << 13) : (1 << 16);
    const int entries = wide ? 4 : 2;
    const auto outputs = static_cast<std::size_t>(shape.total_threads()) * bench::kChains *
                         static_cast<std::size_t>(entries);
    DeviceBuffer<int> out(outputs);
    std::vector<int> host(outputs);
    constexpr unsigned a = 0x16bd351au, b = 0x42a134b7u;
    const int delta = iterations * (wide ? 8 : 4) * std::popcount(a ^ b);
    const double ops = (wide ? 65536.0 : 16384.0) * static_cast<double>(shape.total_warps()) *
                       bench::kChains * iterations;
    compute_point(
        wide ? "bmma256" : "bmma", shape, ops,
        [&] {
          bench::launch_bmma(shape, wide, a, b, iterations, out.data(), clocks_.data(), stream());
        },
        [&] {
          to_host(host.data(), out.data(), outputs * sizeof(int));
          for (std::size_t i = 0; i < outputs; ++i) {
            const int pos = static_cast<int>(i % (bench::kChains * entries));
            if (host[i] != delta + pos / entries + pos % entries) {
              return false;
            }
          }
          return true;
        });
  }

  void compute() {
    const int sm = info_.sm_count;
    const bool quick = options_.quick;

    {  // FFMA: a = fma(a, 1, 1), exact integers.
      const Shape shape = bench::kernel_shape(Kernel::ffma, sm);
      const auto threads = static_cast<std::size_t>(shape.total_threads());
      const int iterations = quick ? (1 << 14) : (1 << 20);
      DeviceBuffer<double> out(threads);
      std::vector<double> host(threads);
      const double ops = 2.0 * static_cast<double>(threads) * bench::kChains * iterations;
      compute_point(
          "ffma", shape, ops,
          [&] {
            bench::launch_ffma(shape, 1.0f, 1.0f, iterations, out.data(), clocks_.data(), stream());
          },
          [&] {
            to_host(host.data(), out.data(), threads * sizeof(double));
            for (std::size_t t = 0; t < threads; ++t) {
              const double expected = 8.0 * static_cast<double>(t % 1024) + 28.0 +
                                      8.0 * static_cast<double>(iterations);
              if (host[t] != expected) {
                return false;
              }
            }
            return true;
          });
    }

    {  // DP4A: acc = dp4a(x, y, acc).
      const Shape shape = bench::kernel_shape(Kernel::dp4a, sm);
      const auto threads = static_cast<std::size_t>(shape.total_threads());
      const int iterations = quick ? (1 << 14) : (1 << 20);
      constexpr int kXBytes = 0x0002ff01;  // bytes 1, -1, 2; byte 3 is (t mod 4) - 1
      constexpr int kY = 0x01010101;
      DeviceBuffer<long long> out(threads);
      std::vector<long long> host(threads);
      const double ops = 8.0 * static_cast<double>(threads) * bench::kChains * iterations;
      const auto signed_byte = [](int word, int index) {
        return static_cast<int>(static_cast<std::int8_t>((word >> (8 * index)) & 0xff));
      };
      compute_point(
          "dp4a", shape, ops,
          [&] {
            bench::launch_dp4a(shape, kXBytes, kY, iterations, out.data(), clocks_.data(),
                               stream());
          },
          [&] {
            to_host(host.data(), out.data(), threads * sizeof(long long));
            for (std::size_t t = 0; t < threads; ++t) {
              const int x = (kXBytes & 0x00ffffff) |
                            static_cast<int>(
                                static_cast<unsigned>((static_cast<int>(t & 3) - 1) & 0xff) << 24);
              long long dot = 0;
              for (int index = 0; index < 4; ++index) {
                dot += signed_byte(x, index) * signed_byte(kY, index);
              }
              const long long expected =
                  28000 + 8 * static_cast<long long>(t % 256) + 8LL * iterations * dot;
              if (host[t] != expected) {
                return false;
              }
            }
            return true;
          });
    }

    {  // XOR + POPC + sum on 32-bit words.
      const Shape shape = bench::kernel_shape(Kernel::popc, sm);
      const auto threads = static_cast<std::size_t>(shape.total_threads());
      const int log2_iterations = quick ? 12 : 18;
      constexpr std::uint32_t kKey = 0x2545f491u;
      DeviceBuffer<std::uint32_t> out(threads);
      std::vector<std::uint32_t> host(threads);
      const double words = static_cast<double>(threads) * bench::kChains *
                           static_cast<double>(std::uint32_t{1} << log2_iterations);
      compute_point(
          "popc", shape, 64.0 * words,
          [&] {
            bench::launch_popc(shape, kKey, log2_iterations, out.data(), clocks_.data(), stream());
          },
          [&] {
            to_host(host.data(), out.data(), threads * sizeof(std::uint32_t));
            const auto m = static_cast<std::uint32_t>(log2_iterations);
            for (std::size_t t = 0; t < threads; ++t) {
              const auto t32 = static_cast<std::uint32_t>(t);
              const std::uint32_t k = bench::bench_hash(t32 ^ kKey);
              std::uint32_t expected = 0;
              for (std::uint32_t q = 0; q < bench::kChains; ++q) {
                const std::uint32_t base = bench::bench_hash(8u * t32 + q + 1u) << m;
                expected += (std::uint32_t{1} << m) *
                                static_cast<std::uint32_t>(std::popcount((base ^ k) >> m)) +
                            m * (std::uint32_t{1} << (m - 1));
              }
              if (host[t] != expected) {
                return false;
              }
            }
            return true;
          });
    }

    const TileCase tile;
    {  // IMMA through WMMA, s8 -> s32.
      const Shape shape = bench::kernel_shape(Kernel::imma, sm);
      const auto warps = static_cast<std::size_t>(shape.total_warps());
      const int iterations = quick ? (1 << 10) : (1 << 17);
      std::vector<std::int8_t> a(bench::kTileElements);
      std::vector<std::int8_t> b(bench::kTileElements);
      for (int e = 0; e < bench::kTileElements; ++e) {
        a[static_cast<std::size_t>(e)] = static_cast<std::int8_t>(tile.a[e]);
        b[static_cast<std::size_t>(e)] = static_cast<std::int8_t>(tile.b[e]);
      }
      DeviceBuffer<std::int8_t> a_device(a.size());
      DeviceBuffer<std::int8_t> b_device(b.size());
      sbmc::gpu::copy_to_device(a_device, std::span<const std::int8_t>(a));
      sbmc::gpu::copy_to_device(b_device, std::span<const std::int8_t>(b));
      const std::size_t outputs = warps * bench::kTensorAccumulators * bench::kTileElements;
      DeviceBuffer<std::int32_t> out(outputs);
      std::vector<std::int32_t> host(outputs);
      const double ops =
          8192.0 * static_cast<double>(warps) * bench::kTensorAccumulators * iterations;
      compute_point(
          "imma", shape, ops,
          [&] {
            bench::launch_imma(shape, a_device.data(), b_device.data(), iterations, out.data(),
                               clocks_.data(), stream());
          },
          [&] {
            to_host(host.data(), out.data(), outputs * sizeof(std::int32_t));
            for (std::size_t e = 0; e < outputs; ++e) {
              const auto q =
                  static_cast<int>((e / bench::kTileElements) % bench::kTensorAccumulators);
              const int expected = q + iterations * tile.c[e % bench::kTileElements];
              if (host[e] != expected) {
                return false;
              }
            }
            return true;
          });
    }

    {  // HMMA through WMMA, FP16 -> FP32, exact integers.
      const Shape shape = bench::kernel_shape(Kernel::hmma, sm);
      const auto warps = static_cast<std::size_t>(shape.total_warps());
      const int iterations = quick ? (1 << 10) : (1 << 16);
      std::vector<std::uint16_t> a(bench::kTileElements);
      std::vector<std::uint16_t> b(bench::kTileElements);
      for (int e = 0; e < bench::kTileElements; ++e) {
        a[static_cast<std::size_t>(e)] = half_bits(tile.a[e]);
        b[static_cast<std::size_t>(e)] = half_bits(tile.b[e]);
      }
      DeviceBuffer<std::uint16_t> a_device(a.size());
      DeviceBuffer<std::uint16_t> b_device(b.size());
      sbmc::gpu::copy_to_device(a_device, std::span<const std::uint16_t>(a));
      sbmc::gpu::copy_to_device(b_device, std::span<const std::uint16_t>(b));
      const std::size_t outputs = warps * bench::kTensorAccumulators * bench::kTileElements;
      DeviceBuffer<float> out(outputs);
      std::vector<float> host(outputs);
      const double ops =
          8192.0 * static_cast<double>(warps) * bench::kTensorAccumulators * iterations;
      compute_point(
          "hmma", shape, ops,
          [&] {
            bench::launch_hmma(shape, a_device.data(), b_device.data(), iterations, out.data(),
                               clocks_.data(), stream());
          },
          [&] {
            to_host(host.data(), out.data(), outputs * sizeof(float));
            for (std::size_t e = 0; e < outputs; ++e) {
              const auto q =
                  static_cast<int>((e / bench::kTileElements) % bench::kTensorAccumulators);
              const auto expected =
                  static_cast<float>(q + iterations * tile.c[e % bench::kTileElements]);
              if (host[e] != expected) {
                return false;
              }
            }
            return true;
          });
    }
    binary_point(false);
    binary_point(true);
  }

  void launch() {
    Measured measured = measure(
        [&] {
          Rep rep;
          const Clock::time_point start = Clock::now();
          bench::launch_empty(stream());
          synchronize();
          rep.ms = ms_since(start);
          return rep;
        },
        0);
    record("launch", "launch_latency", std::nullopt, std::nullopt, std::nullopt, measured,
           measured.ok);
    measured = measure(
        [&] {
          Rep rep;
          const Clock::time_point start = Clock::now();
          for (int k = 0; k < kLaunchBatch; ++k) {
            bench::launch_empty(stream());
          }
          synchronize();
          rep.ms = ms_since(start);
          return rep;
        },
        0);
    record("launch", "launch_batch_10000", std::nullopt, std::nullopt, std::nullopt, measured,
           measured.ok);
  }

  const Options& options_;
  const sbmc::DeviceInfo& info_;
  GpuSampler* sampler_;
  std::string header_;
  std::vector<std::string> fixed_;
  sbmc::gpu::Stream stream_;
  sbmc::gpu::EventTimer timer_;
  DeviceBuffer<BlockClock> clocks_;
  std::vector<BlockClock> host_clocks_;
  std::vector<std::uint32_t> check_;
  int rows_ = 0;
  int failures_ = 0;
};

// --- sbmc_bench layout --------------------------------------------------------------------------

constexpr int kLayoutSchemaVersion = 1;
constexpr std::string_view kLayoutSchema = "layout schema 1";
constexpr std::uint64_t kDenseSeed = 8003;  // seed of the DenseSpinGlass of the dense dimensions
constexpr int kCheckedElements = 256;       // elements checked besides the columns 0 and R - 1
constexpr double kUpdateTolerance = 1e-5;   // x and y against sb_update on the host
constexpr std::size_t kCheckChunk = std::size_t{1} << 22;  // elements per chunk of the checks

// Layout schema 1. Empty field: not defined for the row (instance and nnz of a dense or of a
// non-product row, algorithm of a non-product row, ops of a non-product row, times, gbps, gops and
// telemetry of an UNSUPPORTED row, telemetry with --no-telemetry).
// schema_version (1); timestamp, git_hash, dirty, host, os, gpu, cc, sm_count, driver,
// cuda_runtime, cublas as in micro schema 1; cusparse ("12.8.6"); compiler; round; component
// (product, update, transpose, pack); kernel (sgemm, lt_int8, gemmex_int8, spmm_fp32, spmm_int8,
// update_f32, update_i32, transpose_s8, transpose_i32, pack); layout (col, row); n, n_pad,
// replicas; instance (G-set name of a sparse product); nnz (of a sparse J, both directions);
// algorithm (NN, TN, ROW_T, ROW_N, ROW for a rejected lt_int8 row, ALG1, ALG2, ALG3); bytes, ops
// per repetition; reps (0 for UNSUPPORTED); t_median_ms, t_q1_ms, t_q3_ms; gbps; gops; the
// telemetry of the window as in micro schema 1; check (PASS, FAIL, UNSUPPORTED); notes.
constexpr std::array<std::string_view, 41> kLayoutColumns = {"schema_version",
                                                             "timestamp",
                                                             "git_hash",
                                                             "dirty",
                                                             "host",
                                                             "os",
                                                             "gpu",
                                                             "cc",
                                                             "sm_count",
                                                             "driver",
                                                             "cuda_runtime",
                                                             "cublas",
                                                             "cusparse",
                                                             "compiler",
                                                             "round",
                                                             "component",
                                                             "kernel",
                                                             "layout",
                                                             "n",
                                                             "n_pad",
                                                             "replicas",
                                                             "instance",
                                                             "nnz",
                                                             "algorithm",
                                                             "bytes",
                                                             "ops",
                                                             "reps",
                                                             "t_median_ms",
                                                             "t_q1_ms",
                                                             "t_q3_ms",
                                                             "gbps",
                                                             "gops",
                                                             "sm_clock_avg_mhz",
                                                             "sm_clock_min_mhz",
                                                             "temp_max_c",
                                                             "power_avg_w",
                                                             "pstates",
                                                             "clock_event_reasons",
                                                             "samples",
                                                             "check",
                                                             "notes"};

std::string layout_header() {
  return header_of(kLayoutColumns);
}

constexpr std::array<std::string_view, 4> kLayoutComponents = {"product", "update", "transpose",
                                                               "pack"};

// A sparse instance of the G-set.
struct SparseInput {
  std::string name;
  sbmc::Graph graph;
};

// The G-set files of the run (G22, and G81 without --quick), read before the GPU is used.
std::vector<SparseInput> read_sparse_inputs(const Options& options) {
  std::vector<SparseInput> inputs;
  const std::vector<std::string> names =
      options.quick ? std::vector<std::string>{"G22"} : std::vector<std::string>{"G22", "G81"};
  for (const std::string& name : names) {
    const std::filesystem::path file = std::filesystem::path(options.gset) / name;
    std::error_code error;
    if (!std::filesystem::is_regular_file(file, error)) {
      throw sbmc::IoError("G-set file " + file.string() + " is missing or is not a file");
    }
    inputs.push_back({name, sbmc::read_rudy(file)});
  }
  return inputs;
}

// One row of the layout benchmark, before the measurement.
struct LayoutPoint {
  std::string component;
  std::string kernel;
  bench::Layout layout = bench::Layout::col;
  std::int64_t n = 0;
  std::int64_t n_pad = 0;
  int replicas = 0;
  std::string instance;
  std::optional<std::int64_t> nnz;
  std::string algorithm;
  std::optional<double> bytes;
  std::optional<double> ops;
};

// F(:, 0), F(:, R - 1) and kCheckedElements elements of F = J S, exact.
struct ProductReference {
  std::vector<std::int64_t> first;
  std::vector<std::int64_t> last;
  std::vector<std::array<std::int64_t, 3>> elements;  // i, r, F(i, r)
};

template <class RowTimes>
ProductReference product_reference(std::int64_t n, std::int64_t n_pad, int replicas,
                                   RowTimes row_times) {
  std::map<std::int64_t, std::vector<std::int8_t>> columns;
  const auto column = [&](std::int64_t r) -> const std::vector<std::int8_t>& {
    auto found = columns.find(r);
    if (found == columns.end()) {
      found = columns.emplace(r, bench::sign_column(n, n_pad, r)).first;
    }
    return found->second;
  };
  const auto full_column = [&](std::int64_t r) {
    std::vector<std::int64_t> f(static_cast<std::size_t>(n_pad));
    const std::vector<std::int8_t>& s = column(r);
    for (std::int64_t i = 0; i < n_pad; ++i) {
      f[static_cast<std::size_t>(i)] = row_times(i, std::span<const std::int8_t>(s));
    }
    return f;
  };
  ProductReference reference;
  reference.first = full_column(0);
  reference.last = replicas > 1 ? full_column(replicas - 1) : reference.first;  // R = 1: the same
  for (int k = 0; k < kCheckedElements; ++k) {
    const auto [i, r] = bench::sample_element(k, n_pad, replicas);
    reference.elements.push_back({i, r, row_times(i, std::span<const std::int8_t>(column(r)))});
  }
  return reference;
}

class LayoutRunner {
 public:
  LayoutRunner(const Options& options, const sbmc::DeviceInfo& info, GpuSampler* sampler,
               std::vector<SparseInput> sparse)
      : options_(options),
        info_(info),
        sampler_(sampler),
        sparse_(std::move(sparse)),
        header_(layout_header()),
        workspace_(bench::kLtWorkspaceBytes) {
    const int cublas_major = info_.cublas_version / 10000;
    const int cublas_minor = (info_.cublas_version / 100) % 100;
    const int cublas_patch = info_.cublas_version % 100;
    int cusparse_major = 0;
    int cusparse_minor = 0;
    int cusparse_patch = 0;
    SBMC_CUSPARSE_CHECK(cusparseGetProperty(MAJOR_VERSION, &cusparse_major));
    SBMC_CUSPARSE_CHECK(cusparseGetProperty(MINOR_VERSION, &cusparse_minor));
    SBMC_CUSPARSE_CHECK(cusparseGetProperty(PATCH_LEVEL, &cusparse_patch));
    fixed_ = {std::to_string(kLayoutSchemaVersion),
              "",  // timestamp, per row
              std::string(sbmc::build_info::git_hash),
              sbmc::build_info::dirty < 0 ? std::string() : std::to_string(sbmc::build_info::dirty),
              first_line_of("/proc/sys/kernel/hostname"),
              os_pretty_name() + " / " + first_line_of("/proc/sys/kernel/osrelease"),
              info_.name,
              std::to_string(info_.cc_major) + "." + std::to_string(info_.cc_minor),
              std::to_string(info_.sm_count),
              cuda_version(info_.driver_version),
              cuda_version(info_.runtime_version),
              std::to_string(cublas_major) + "." + std::to_string(cublas_minor) + "." +
                  std::to_string(cublas_patch),
              std::to_string(cusparse_major) + "." + std::to_string(cusparse_minor) + "." +
                  std::to_string(cusparse_patch),
              std::string(sbmc::build_info::compiler) + " / nvcc " + SBMC_CUDA_COMPILER_VERSION,
              std::to_string(options_.round)};
    replicas_ = options_.quick
                    ? std::vector<int>{1, 4, 33}
                    : std::vector<int>{1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048};
    dense_ =
        options_.quick ? std::vector<std::int64_t>{1031} : std::vector<std::int64_t>{8000, 20000};
  }

  void run() {
    for (const std::int64_t n : dense_) {
      dense_dimension(n);
    }
    for (const SparseInput& input : sparse_) {
      sparse_dimension(input);
    }
  }

  int rows() const { return rows_; }
  int failures() const { return failures_; }
  int unsupported() const { return unsupported_; }

 private:
  bool wants(std::string_view component) const {
    return std::find(options_.components.begin(), options_.components.end(), component) !=
           options_.components.end();
  }

  cudaStream_t stream() const { return stream_.get(); }
  int sm() const { return info_.sm_count; }

  void synchronize() const { SBMC_CUDA_CHECK(cudaStreamSynchronize(stream())); }

  template <class Work>
  double timed(Work&& work) {
    timer_.start(stream());
    work();
    timer_.stop(stream());
    return timer_.elapsed_ms();
  }

  // The protocol of micro schema 1 (warm-up, then repetitions), without the in-kernel clocks.
  template <class RepFunction>
  Measured measure(RepFunction&& rep) {
    Measured measured;
    const Clock::time_point warm_start = Clock::now();
    do {
      measured.ok = rep().ok && measured.ok;
    } while (ms_since(warm_start) < options_.warmup_ms);
    measured.first = Clock::now();
    while (static_cast<int>(measured.ms.size()) < options_.min_reps ||
           ms_since(measured.first) < options_.min_time_ms) {
      const Rep result = rep();
      measured.ms.push_back(result.ms);
      measured.ok = result.ok && measured.ok;
    }
    measured.last = Clock::now();
    return measured;
  }

  // One row: `measured` null for an UNSUPPORTED combination.
  void record(const LayoutPoint& point, const Measured* measured, std::string_view check,
              const std::string& reason = {}) {
    sbmc::gpu::TelemetryWindow window;
    bool telemetry = false;
    if (sampler_ != nullptr && measured != nullptr) {
      std::this_thread::sleep_until(measured->last + GpuSampler::kWindowTail);
      telemetry = sampler_->active() || sampler_->sample_count() > 0;
      if (telemetry) {
        window = sampler_->window(measured->first, measured->last);
      }
    }
    std::vector<std::string> row = fixed_;
    row[1] = utc_timestamp();
    row.push_back(point.component);
    row.push_back(point.kernel);
    row.push_back(bench::layout_name(point.layout));
    row.push_back(std::to_string(point.n));
    row.push_back(std::to_string(point.n_pad));
    row.push_back(std::to_string(point.replicas));
    row.push_back(point.instance);
    row.push_back(point.nnz ? std::to_string(*point.nnz) : std::string());
    row.push_back(point.algorithm);
    row.push_back(optional_number(point.bytes));
    row.push_back(optional_number(point.ops));
    if (measured != nullptr) {
      const std::vector<double> times = sorted_copy(measured->ms);
      const double median = quantile(times, 0.5);
      const double seconds = median / 1000.0;
      row.push_back(std::to_string(measured->ms.size()));
      row.push_back(number(median));
      row.push_back(number(quantile(times, 0.25)));
      row.push_back(number(quantile(times, 0.75)));
      row.push_back(point.bytes && seconds > 0.0 ? number(*point.bytes / seconds / 1e9)
                                                 : std::string());
      row.push_back(point.ops && seconds > 0.0 ? number(*point.ops / seconds / 1e9)
                                               : std::string());
    } else {
      row.insert(row.end(), {"0", "", "", "", "", ""});
    }
    row.push_back(telemetry ? optional_number(window.sm_clock_avg_mhz) : std::string());
    row.push_back(telemetry ? optional_number(window.sm_clock_min_mhz) : std::string());
    row.push_back(telemetry ? optional_number(window.temp_max_c) : std::string());
    row.push_back(telemetry ? optional_number(window.power_avg_w) : std::string());
    row.push_back(telemetry ? window.pstates : std::string());
    row.push_back(telemetry && window.clock_event_reasons
                      ? sbmc::gpu::format_event_reasons(*window.clock_event_reasons)
                      : std::string());
    row.push_back(telemetry ? std::to_string(window.samples) : std::string());
    row.push_back(std::string(check));
    row.push_back(options_.notes);
    if (!options_.out.empty()) {
      append_row(options_.out, header_, kLayoutSchema, row);
    }
    const auto field = [&row](std::size_t k) { return row[k].empty() ? "-" : row[k].c_str(); };
    std::printf(
        "LAYOUT %s %s %s n=%s n_pad=%s R=%s instance=%s algorithm=%s reps=%s t_median_ms=%s "
        "gbps=%s gops=%s samples=%s check=%s%s%s\n",
        field(15), field(16), field(17), field(18), field(19), field(20), field(21), field(23),
        field(26), field(27), field(30), field(31), field(38), field(39),
        reason.empty() ? "" : " reason=", reason.c_str());
    std::fflush(stdout);
    ++rows_;
    if (check == "FAIL") {
      ++failures_;
    } else if (check == "UNSUPPORTED") {
      ++unsupported_;
    }
  }

  static std::string reason_of(const bench::LayoutProduct& product) {
    return product.rejection() ? product.rejection()->call + ":" + product.rejection()->status
                               : std::string();
  }

  // A product: the check on its first run on fresh data (prepare()), then the measurement.
  template <class Prepare, class Check>
  void product_point(LayoutPoint point, bench::LayoutProduct& product, Prepare prepare,
                     Check check) {
    point.algorithm = product.algorithm();
    if (!product.supported()) {
      record(point, nullptr, "UNSUPPORTED", reason_of(product));
      return;
    }
    prepare();
    if (!product.run(stream())) {
      record(point, nullptr, "UNSUPPORTED", reason_of(product));
      return;
    }
    synchronize();
    const bool ok = check();
    const Measured measured = measure([&] {
      Rep rep;
      rep.ms = timed([&] { rep.ok = product.run(stream()); });
      return rep;
    });
    record(point, &measured, ok && measured.ok ? "PASS" : "FAIL");
  }

  // Column r of an n_pad x R matrix in the layout, to the host.
  template <class T>
  std::vector<T> fetch_column(const T* matrix, bench::Layout layout, std::int64_t n_pad,
                              int replicas, std::int64_t r) {
    std::vector<T> column(static_cast<std::size_t>(n_pad));
    if (layout == bench::Layout::col) {
      SBMC_CUDA_CHECK(cudaMemcpyAsync(column.data(), matrix + r * n_pad, column.size() * sizeof(T),
                                      cudaMemcpyDeviceToHost, stream()));
    } else {
      SBMC_CUDA_CHECK(cudaMemcpy2DAsync(column.data(), sizeof(T), matrix + r, replicas * sizeof(T),
                                        sizeof(T), static_cast<std::size_t>(n_pad),
                                        cudaMemcpyDeviceToHost, stream()));
    }
    synchronize();
    return column;
  }

  template <class T>
  bool check_product(const T* f, bench::Layout layout, std::int64_t n_pad, int replicas,
                     const ProductReference& reference) {
    const auto equal = [](T value, std::int64_t expected) {
      return static_cast<double>(value) == static_cast<double>(expected);
    };
    const auto column_ok = [&](std::int64_t r, const std::vector<std::int64_t>& expected) {
      const std::vector<T> column = fetch_column(f, layout, n_pad, replicas, r);
      if (expected.size() != column.size()) {
        return false;
      }
      for (std::size_t i = 0; i < column.size(); ++i) {
        if (!equal(column[i], expected[i])) {
          return false;
        }
      }
      return true;
    };
    if (!column_ok(0, reference.first) || !column_ok(replicas - 1, reference.last)) {
      return false;
    }
    std::vector<T> values(reference.elements.size());
    for (std::size_t k = 0; k < values.size(); ++k) {
      const auto& [i, r, expected] = reference.elements[k];
      SBMC_CUDA_CHECK(cudaMemcpyAsync(&values[k],
                                      f + bench::layout_index(layout, i, r, n_pad, replicas),
                                      sizeof(T), cudaMemcpyDeviceToHost, stream()));
    }
    synchronize();
    for (std::size_t k = 0; k < values.size(); ++k) {
      if (!equal(values[k], reference.elements[k][2])) {
        return false;
      }
    }
    return true;
  }

  template <class T>
  std::vector<T> to_host(const DeviceBuffer<T>& device) {
    std::vector<T> host(device.size());
    if (!host.empty()) {
      SBMC_CUDA_CHECK(cudaMemcpyAsync(host.data(), device.data(), device.bytes(),
                                      cudaMemcpyDeviceToHost, stream()));
      synchronize();
    }
    return host;
  }

  template <class T>
  void zero(const DeviceBuffer<T>& device) {
    SBMC_CUDA_CHECK(cudaMemsetAsync(device.data(), 0, device.bytes(), stream()));
  }

  // --- Dimensions --------------------------------------------------------------------------------

  void dense_dimension(std::int64_t n) {
    const std::int64_t n_pad = bench::padded(n);
    const bool run_updates = wants("update") && updated_.insert(n_pad).second;
    std::vector<std::int8_t> j_host;
    DeviceBuffer<std::int8_t> j_i8;
    DeviceBuffer<float> j_f32;
    if (wants("product")) {
      const auto elements = static_cast<std::size_t>(n_pad * n_pad);
      j_host.resize(elements);
      sbmc::dense_rows_int8(sbmc::DenseSpinGlass{n, kDenseSeed}, 0, n_pad, n_pad,
                            std::span<std::int8_t>(j_host));
      j_i8 = DeviceBuffer<std::int8_t>(elements);
      j_f32 = DeviceBuffer<float>(elements);
      SBMC_CUDA_CHECK(
          cudaMemcpyAsync(j_i8.data(), j_host.data(), elements, cudaMemcpyHostToDevice, stream()));
      bench::launch_int8_to_float(j_i8.data(), j_f32.data(), elements, sm(), stream());
      synchronize();
    }
    for (const int replicas : replicas_) {
      if (wants("product")) {
        dense_products(n, n_pad, replicas, j_host, j_i8, j_f32);
      }
      if (wants("transpose")) {
        transposes(n, n_pad, replicas);
      }
      if (wants("pack")) {
        packs(n, n_pad, replicas);
      }
      if (run_updates) {
        updates(n, n_pad, replicas);
      }
    }
  }

  void sparse_dimension(const SparseInput& input) {
    const std::int64_t n = input.graph.n;
    const std::int64_t n_pad = bench::padded(n);
    const bool run_updates = wants("update") && updated_.insert(n_pad).second;
    const bench::HostCsr csr = bench::csr_of(input.graph);
    const auto nnz = static_cast<std::int64_t>(csr.columns.size());
    std::vector<float> values_f32(csr.values.size());
    std::vector<std::int8_t> values_i8(csr.values.size());
    for (std::size_t k = 0; k < csr.values.size(); ++k) {
      if (csr.values[k] < -127 || csr.values[k] > 127) {
        throw sbmc::InvalidArgument(input.name + ": a weight does not fit INT8");
      }
      values_f32[k] = static_cast<float>(csr.values[k]);
      values_i8[k] = static_cast<std::int8_t>(csr.values[k]);
    }
    DeviceBuffer<std::int32_t> offsets(csr.offsets.size());
    DeviceBuffer<std::int32_t> columns(csr.columns.size());
    DeviceBuffer<float> device_f32(values_f32.size());
    DeviceBuffer<std::int8_t> device_i8(values_i8.size());
    sbmc::gpu::copy_to_device(offsets, std::span<const std::int32_t>(csr.offsets));
    sbmc::gpu::copy_to_device(columns, std::span<const std::int32_t>(csr.columns));
    sbmc::gpu::copy_to_device(device_f32, std::span<const float>(values_f32));
    sbmc::gpu::copy_to_device(device_i8, std::span<const std::int8_t>(values_i8));
    // The synchronous copies use the legacy default stream, which a non-blocking stream does not
    // wait for.
    SBMC_CUDA_CHECK(cudaDeviceSynchronize());
    bench::DeviceCsr device{n, nnz, offsets.data(), columns.data(), nullptr};
    for (const int replicas : replicas_) {
      if (wants("product")) {
        sparse_products(input, csr, device, device_f32.data(), device_i8.data(), n_pad, replicas);
      }
      if (run_updates) {
        updates(n, n_pad, replicas);
      }
    }
  }

  // --- Products ----------------------------------------------------------------------------------

  void dense_products(std::int64_t n, std::int64_t n_pad, int replicas,
                      const std::vector<std::int8_t>& j_host, const DeviceBuffer<std::int8_t>& j_i8,
                      const DeviceBuffer<float>& j_f32) {
    const auto count = static_cast<std::size_t>(n_pad * replicas);
    DeviceBuffer<float> s_f32(count);
    DeviceBuffer<std::int8_t> s_i8(count);
    DeviceBuffer<float> f_f32(count);
    DeviceBuffer<std::int32_t> f_i32(count);
    const ProductReference reference =
        product_reference(n, n_pad, replicas, [&](std::int64_t i, std::span<const std::int8_t> s) {
          return bench::dense_row_times(std::span<const std::int8_t>(j_host), n_pad, i, s);
        });
    const double square = static_cast<double>(n_pad) * static_cast<double>(n_pad);
    const double matrix = static_cast<double>(count);
    const double ops = 2.0 * square * replicas;
    LayoutPoint point{"product",    "", bench::Layout::col, n,  n_pad, replicas, "",
                      std::nullopt, "", std::nullopt,       ops};

    for (const bench::Layout layout : {bench::Layout::col, bench::Layout::row}) {
      point.kernel = "sgemm";
      point.layout = layout;
      point.bytes = 4.0 * square + 4.0 * matrix + 4.0 * matrix;
      bench::SgemmProduct product(cublas_.get(), layout, n_pad, replicas, j_f32.data(),
                                  s_f32.data(), f_f32.data());
      product_point(
          point, product,
          [&] {
            bench::launch_fill_signs(layout, n, n_pad, replicas, nullptr, s_f32.data(), sm(),
                                     stream());
            zero(f_f32);
          },
          [&] { return check_product(f_f32.data(), layout, n_pad, replicas, reference); });
    }
    const auto int8_point = [&](bench::LayoutProduct& product, bench::Layout layout) {
      point.layout = layout;
      point.bytes = square + matrix + 4.0 * matrix;
      product_point(
          point, product,
          [&] {
            bench::launch_fill_signs(layout, n, n_pad, replicas, s_i8.data(), nullptr, sm(),
                                     stream());
            zero(f_i32);
          },
          [&] { return check_product(f_i32.data(), layout, n_pad, replicas, reference); });
    };
    for (const bench::Layout layout : {bench::Layout::col, bench::Layout::row}) {
      point.kernel = "lt_int8";
      bench::LtInt8Product product(lt_.get(), layout, n_pad, replicas, j_i8.data(), s_i8.data(),
                                   f_i32.data(), workspace_.data(), workspace_.bytes());
      int8_point(product, layout);
    }
    point.kernel = "gemmex_int8";
    bench::GemmExInt8Product gemmex(cublas_.get(), n_pad, replicas, j_i8.data(), s_i8.data(),
                                    f_i32.data());
    int8_point(gemmex, bench::Layout::row);
  }

  void sparse_products(const SparseInput& input, const bench::HostCsr& csr, bench::DeviceCsr device,
                       const float* values_f32, const std::int8_t* values_i8, std::int64_t n_pad,
                       int replicas) {
    const std::int64_t n = csr.n;
    const auto count = static_cast<std::size_t>(n_pad * replicas);
    DeviceBuffer<float> s_f32(count);
    DeviceBuffer<std::int8_t> s_i8(count);
    DeviceBuffer<float> f_f32(count);
    DeviceBuffer<std::int32_t> f_i32(count);
    const ProductReference reference =
        product_reference(n, n_pad, replicas, [&](std::int64_t i, std::span<const std::int8_t> s) {
          return bench::sparse_row_times(csr, i, s);
        });
    const double matrix = static_cast<double>(count);
    const double nnz = static_cast<double>(device.nnz);
    LayoutPoint point{"product", "",           bench::Layout::col,  n,
                      n_pad,     replicas,     input.name,          device.nnz,
                      "",        std::nullopt, 2.0 * nnz * replicas};
    for (const bench::SpmmValue value : {bench::SpmmValue::f32, bench::SpmmValue::i8}) {
      const bool f32 = value == bench::SpmmValue::f32;
      point.kernel = f32 ? "spmm_fp32" : "spmm_int8";
      point.bytes = nnz * (4.0 + (f32 ? 4.0 : 1.0)) + 4.0 * static_cast<double>(n + 1) +
                    (f32 ? 4.0 : 1.0) * matrix + 4.0 * matrix;
      device.values = f32 ? static_cast<const void*>(values_f32) : values_i8;
      for (const cusparseSpMMAlg_t alg :
           {CUSPARSE_SPMM_CSR_ALG1, CUSPARSE_SPMM_CSR_ALG2, CUSPARSE_SPMM_CSR_ALG3}) {
        for (const bench::Layout layout : {bench::Layout::col, bench::Layout::row}) {
          point.layout = layout;
          const void* const s = f32 ? static_cast<const void*>(s_f32.data()) : s_i8.data();
          void* const f = f32 ? static_cast<void*>(f_f32.data()) : f_i32.data();
          bench::SpmmProduct product(cusparse_.get(), layout, value, alg, device, n_pad, replicas,
                                     s, f);
          product_point(
              point, product,
              [&] {
                bench::launch_fill_signs(layout, n, n_pad, replicas, f32 ? nullptr : s_i8.data(),
                                         f32 ? s_f32.data() : nullptr, sm(), stream());
                zero(f_f32);
                zero(f_i32);
              },
              [&] {
                return f32 ? check_product(f_f32.data(), layout, n_pad, replicas, reference)
                           : check_product(f_i32.data(), layout, n_pad, replicas, reference);
              });
        }
      }
    }
  }

  // --- Transposes and pack -----------------------------------------------------------------------

  // A kernel with its exact check: run() once on fresh data, check(), then the measurement.
  template <class Run, class Check>
  void kernel_point(const LayoutPoint& point, Run run_once, Check check) {
    run_once();
    synchronize();
    const bool ok = check();
    const Measured measured = measure([&] {
      Rep rep;
      rep.ms = timed(run_once);
      return rep;
    });
    record(point, &measured, ok && measured.ok ? "PASS" : "FAIL");
  }

  void transposes(std::int64_t n, std::int64_t n_pad, int replicas) {
    const auto count = static_cast<std::size_t>(n_pad * replicas);
    LayoutPoint point{"transpose",
                      "transpose_s8",
                      bench::Layout::row,
                      n,
                      n_pad,
                      replicas,
                      "",
                      std::nullopt,
                      "",
                      2.0 * static_cast<double>(count),
                      std::nullopt};
    {
      DeviceBuffer<std::int8_t> in(count);
      DeviceBuffer<std::int8_t> out(count);
      bench::launch_fill_signs(bench::Layout::row, n, n_pad, replicas, in.data(), nullptr, sm(),
                               stream());
      zero(out);
      kernel_point(
          point,
          [&] { bench::launch_transpose_s8(in.data(), out.data(), n_pad, replicas, stream()); },
          [&] {
            const std::vector<std::int8_t> source = to_host(in);
            const std::vector<std::int8_t> result = to_host(out);
            for (std::int64_t i = 0; i < n_pad; ++i) {
              for (std::int64_t r = 0; r < replicas; ++r) {
                if (result[static_cast<std::size_t>(i + r * n_pad)] !=
                    source[static_cast<std::size_t>(i * replicas + r)]) {
                  return false;
                }
              }
            }
            return true;
          });
    }
    {
      point.kernel = "transpose_i32";
      point.bytes = 8.0 * static_cast<double>(count);
      DeviceBuffer<std::int32_t> in(count);
      DeviceBuffer<std::int32_t> out(count);
      bench::launch_fill_field(bench::Layout::col, n, n_pad, replicas, bench::field_bound(n),
                               in.data(), nullptr, sm(), stream());
      zero(out);
      kernel_point(
          point,
          [&] { bench::launch_transpose_i32(in.data(), out.data(), replicas, n_pad, stream()); },
          [&] {
            const std::vector<std::int32_t> source = to_host(in);
            const std::vector<std::int32_t> result = to_host(out);
            for (std::int64_t i = 0; i < n_pad; ++i) {
              for (std::int64_t r = 0; r < replicas; ++r) {
                if (result[static_cast<std::size_t>(i * replicas + r)] !=
                    source[static_cast<std::size_t>(i + r * n_pad)]) {
                  return false;
                }
              }
            }
            return true;
          });
    }
  }

  void packs(std::int64_t n, std::int64_t n_pad, int replicas) {
    const auto count = static_cast<std::size_t>(n_pad * replicas);
    DeviceBuffer<std::int8_t> s(count);
    DeviceBuffer<std::uint32_t> words(count / 32);
    const double bytes = static_cast<double>(count) + static_cast<double>(count) / 8.0;
    for (const bench::Layout layout : {bench::Layout::col, bench::Layout::row}) {
      const LayoutPoint point{"pack", "pack",       layout, n,     n_pad,       replicas,
                              "",     std::nullopt, "",     bytes, std::nullopt};
      bench::launch_fill_signs(layout, n, n_pad, replicas, s.data(), nullptr, sm(), stream());
      zero(words);
      kernel_point(
          point,
          [&] {
            bench::launch_pack(layout, s.data(), words.data(), n_pad, replicas, sm(), stream());
          },
          [&] {
            return to_host(words) == bench::pack_reference(layout, to_host(s), n_pad, replicas);
          });
    }
  }

  // --- The update --------------------------------------------------------------------------------

  // Every element of the first step against sb_update on the host (x and y within
  // kUpdateTolerance, bench::update_agrees, s_out = sb_sign(x of the device) or 0 in the padding)
  // and e_r exact, in chunks of kCheckChunk elements.
  template <class Field, class Sign>
  bool check_update(bench::Layout layout, std::int64_t n, std::int64_t n_pad, int replicas,
                    const bench::UpdateParams& params, const DeviceBuffer<float>& x0,
                    const DeviceBuffer<float>& y0, const DeviceBuffer<float>& x,
                    const DeviceBuffer<float>& y, const DeviceBuffer<Field>& field,
                    const DeviceBuffer<Sign>& s, const DeviceBuffer<Sign>& s_out,
                    const DeviceBuffer<long long>& e) {
    const std::size_t count = x.size();
    std::vector<long long> expected(static_cast<std::size_t>(replicas), 0);
    std::vector<float> hx0;
    std::vector<float> hy0;
    std::vector<float> hx;
    std::vector<float> hy;
    std::vector<Field> hf;
    std::vector<Sign> hs;
    std::vector<Sign> hs_out;
    const auto fetch = [&](auto& host, const auto& device, std::size_t first, std::size_t size) {
      host.resize(size);
      SBMC_CUDA_CHECK(cudaMemcpyAsync(host.data(), device.data() + first, size * sizeof(host[0]),
                                      cudaMemcpyDeviceToHost, stream()));
    };
    bool ok = true;
    for (std::size_t first = 0; first < count && ok; first += kCheckChunk) {
      const std::size_t size = std::min(kCheckChunk, count - first);
      fetch(hx0, x0, first, size);
      fetch(hy0, y0, first, size);
      fetch(hx, x, first, size);
      fetch(hy, y, first, size);
      fetch(hf, field, first, size);
      fetch(hs, s, first, size);
      fetch(hs_out, s_out, first, size);
      synchronize();
      for (std::size_t k = 0; k < size && ok; ++k) {
        const auto element = static_cast<std::int64_t>(first + k);
        const std::int64_t i = layout == bench::Layout::col ? element % n_pad : element / replicas;
        const std::int64_t r = layout == bench::Layout::col ? element / n_pad : element % replicas;
        const Sign sign = i < n ? static_cast<Sign>(sbmc::sb_sign(hx[k])) : Sign{0};
        ok = bench::update_agrees(hx0[k], hy0[k], static_cast<float>(hf[k]), params, hx[k], hy[k],
                                  kUpdateTolerance) &&
             hs_out[k] == sign;
        expected[static_cast<std::size_t>(r)] +=
            static_cast<long long>(hs[k]) * static_cast<long long>(hf[k]);
      }
    }
    std::vector<long long> got(static_cast<std::size_t>(replicas));
    SBMC_CUDA_CHECK(cudaMemcpyAsync(got.data(), e.data(), got.size() * sizeof(long long),
                                    cudaMemcpyDeviceToHost, stream()));
    synchronize();
    return ok && got == expected;
  }

  template <class Field, class Sign, class Launch>
  void update_kernel(std::string_view kernel, std::int64_t n, std::int64_t n_pad, int replicas,
                     Launch launch) {
    const auto count = static_cast<std::size_t>(n_pad * replicas);
    const bench::UpdateParams params = bench::update_params(n);
    const std::int32_t bound = bench::field_bound(n);
    DeviceBuffer<float> x(count);
    DeviceBuffer<float> y(count);
    DeviceBuffer<float> x0(count);
    DeviceBuffer<float> y0(count);
    DeviceBuffer<Field> field(count);
    DeviceBuffer<Sign> s(count);
    DeviceBuffer<Sign> s_out(count);
    DeviceBuffer<long long> e(2 * static_cast<std::size_t>(replicas));
    const double bytes =
        static_cast<double>(count) * (8.0 + sizeof(Field) + 2.0 * sizeof(Sign)) + 8.0 * replicas;
    for (const bench::Layout layout : {bench::Layout::col, bench::Layout::row}) {
      const LayoutPoint point{"update", std::string(kernel), layout, n,     n_pad,       replicas,
                              "",       std::nullopt,        "",     bytes, std::nullopt};
      bench::launch_fill_state(layout, n, n_pad, replicas, x.data(), y.data(), sm(), stream());
      if constexpr (std::is_same_v<Field, float>) {
        bench::launch_fill_field(layout, n, n_pad, replicas, bound, nullptr, field.data(), sm(),
                                 stream());
        bench::launch_fill_signs(layout, n, n_pad, replicas, nullptr, s.data(), sm(), stream());
      } else {
        bench::launch_fill_field(layout, n, n_pad, replicas, bound, field.data(), nullptr, sm(),
                                 stream());
        bench::launch_fill_signs(layout, n, n_pad, replicas, s.data(), nullptr, sm(), stream());
      }
      zero(s_out);
      zero(e);
      SBMC_CUDA_CHECK(
          cudaMemcpyAsync(x0.data(), x.data(), x.bytes(), cudaMemcpyDeviceToDevice, stream()));
      SBMC_CUDA_CHECK(
          cudaMemcpyAsync(y0.data(), y.data(), y.bytes(), cudaMemcpyDeviceToDevice, stream()));
      launch(layout, params, x, y, field, s, s_out, e.data(), e.data() + replicas);
      synchronize();
      const bool ok =
          check_update(layout, n, n_pad, replicas, params, x0, y0, x, y, field, s, s_out, e);
      // Double buffer of e: repetition k adds to slot k mod 2 and clears the other one.
      zero(e);
      long long step = 0;
      const Measured measured = measure([&] {
        Rep rep;
        long long* const slot = e.data() + (step % 2) * replicas;
        long long* const other = e.data() + ((step + 1) % 2) * replicas;
        ++step;
        rep.ms = timed([&] { launch(layout, params, x, y, field, s, s_out, slot, other); });
        return rep;
      });
      record(point, &measured, ok && measured.ok ? "PASS" : "FAIL");
    }
  }

  void updates(std::int64_t n, std::int64_t n_pad, int replicas) {
    update_kernel<float, float>(
        "update_f32", n, n_pad, replicas,
        [&](bench::Layout layout, const bench::UpdateParams& params, DeviceBuffer<float>& x,
            DeviceBuffer<float>& y, DeviceBuffer<float>& field, DeviceBuffer<float>& s,
            DeviceBuffer<float>& s_out, long long* accumulate, long long* clear) {
          bench::launch_update_f32(layout, n, n_pad, replicas, params, x.data(), y.data(),
                                   field.data(), s.data(), s_out.data(), accumulate, clear, sm(),
                                   stream());
        });
    update_kernel<std::int32_t, std::int8_t>(
        "update_i32", n, n_pad, replicas,
        [&](bench::Layout layout, const bench::UpdateParams& params, DeviceBuffer<float>& x,
            DeviceBuffer<float>& y, DeviceBuffer<std::int32_t>& field, DeviceBuffer<std::int8_t>& s,
            DeviceBuffer<std::int8_t>& s_out, long long* accumulate, long long* clear) {
          bench::launch_update_i32(layout, n, n_pad, replicas, params, x.data(), y.data(),
                                   field.data(), s.data(), s_out.data(), accumulate, clear, sm(),
                                   stream());
        });
  }

  const Options& options_;
  const sbmc::DeviceInfo& info_;
  GpuSampler* sampler_;
  std::vector<SparseInput> sparse_;
  std::string header_;
  std::vector<std::string> fixed_;
  std::vector<int> replicas_;
  std::vector<std::int64_t> dense_;
  std::set<std::int64_t> updated_;  // n_pad whose updates were measured
  sbmc::gpu::Stream stream_;
  sbmc::gpu::EventTimer timer_;
  sbmc::gpu::CublasHandle cublas_;
  sbmc::gpu::CublasLtHandle lt_;
  sbmc::gpu::CusparseHandle cusparse_;
  DeviceBuffer<std::byte> workspace_;
  int rows_ = 0;
  int failures_ = 0;
  int unsupported_ = 0;
};

int run(const Options& options) {
  const bool layout = options.bench == "layout";
  const std::string header = layout ? layout_header() : header_line();
  if (!options.out.empty()) {
    check_output_file(options.out, header, layout ? kLayoutSchema : kMicroSchema);
  }
  std::vector<SparseInput> sparse;
  if (layout && std::any_of(options.components.begin(), options.components.end(),
                            [](const std::string& c) { return c == "product" || c == "update"; })) {
    sparse = read_sparse_inputs(options);
  }
  const int count = sbmc::gpu_device_count();
  if (count == 0) {
    std::cerr << "sbmc_bench: no CUDA device (or no usable driver): skipped\n";
    std::printf("BENCH_SKIP: no CUDA device\n");
    return kExitSkip;
  }
  if (options.device >= count) {
    return usage_error("--device " + std::to_string(options.device) + ": the machine has " +
                       std::to_string(count) + " CUDA device(s)");
  }
  SBMC_CUDA_CHECK(cudaSetDevice(options.device));
  const sbmc::DeviceInfo info = sbmc::gpu_device_info(options.device);
  std::printf("BENCH_DEVICE %d %s cc=%d.%d sm=%d sm_clock_attribute_mhz=%d\n", info.index,
              info.name.c_str(), info.cc_major, info.cc_minor, info.sm_count,
              info.sm_clock_khz / 1000);
  std::fflush(stdout);

  const Clock::time_point start = Clock::now();
  std::optional<GpuSampler> sampler;
  if (!options.no_telemetry) {
    sampler.emplace(GpuSampler::Options{options.device, 100, "sbmc_bench: "});
  }
  if (layout) {
    LayoutRunner runner(options, info, sampler ? &*sampler : nullptr, std::move(sparse));
    runner.run();
    if (sampler) {
      sampler->stop();
    }
    std::printf("BENCH_DONE rows=%d fail=%d unsupported=%d seconds=%.1f\n", runner.rows(),
                runner.failures(), runner.unsupported(), ms_since(start) / 1000.0);
    return runner.failures() == 0 ? kExitPass : kExitFail;
  }
  Runner runner(options, info, sampler ? &*sampler : nullptr);
  const std::vector<std::string_view> benches =
      options.bench == "all"
          ? std::vector<std::string_view>{"bandwidth", "pcie", "compute", "launch"}
          : std::vector<std::string_view>{options.bench};
  for (const std::string_view which : benches) {
    runner.run(which);
  }
  if (sampler) {
    sampler->stop();
  }
  std::printf("BENCH_DONE rows=%d fail=%d seconds=%.1f\n", runner.rows(), runner.failures(),
              ms_since(start) / 1000.0);
  return runner.failures() == 0 ? kExitPass : kExitFail;
}

}  // namespace

int main(int argc, char** argv) {
  Options options;
  CLI::App app{
      "Microbenchmarks of the GPU: memory bandwidth, PCIe, compute throughput and launch cost, "
      "with the SM clock measured inside the kernels; one CSV row per point (micro schema 1). "
      "compute includes bmma (m8n8k128) and bmma256 (m16n8k256, SKIP below sm_80 code). "
      "layout: the N x R products, update, transposes and pack in column-major and row-major "
      "order (layout schema 1).",
      "sbmc_bench"};
  app.failure_message([](const CLI::App* parser, const CLI::Error& e) {
    const std::string message = CLI::FailureMessage::simple(parser, e);
    return message.starts_with("sbmc_bench: ") ? message : "sbmc_bench: " + message;
  });
  app.footer(
      "Exit status: 0 every check PASS; 1 a check FAIL, a CUDA error or an error of the file; 2 "
      "an error of the command line; 77 no CUDA device. The protocol, the benchmarks and the "
      "columns of the CSV are described at the top of apps/sbmc_bench.cpp.");
  const CLI::Validator decimal = decimal_integer();
  app.add_option("bench", options.bench,
                 "bandwidth, pcie, compute, launch, all (the four), layout or pinned")
      ->required()
      ->check(CLI::IsMember({"bandwidth", "pcie", "compute", "launch", "all", "layout", "pinned"}));
  auto* max_gib =
      app.add_option("--max-gib", options.max_gib, "Pinned allocation cap in GiB (1 with --quick)")
          ->capture_default_str()
          ->transform(decimal)
          ->check(CLI::PositiveNumber);
  app.add_option("--device", options.device, "CUDA device")
      ->capture_default_str()
      ->type_name("D")
      ->transform(decimal)
      ->check(CLI::Range(0, 1023));
  app.add_flag("--quick", options.quick,
               "Small arrays (at most 64 MiB) and short times, for the tests; layout: N 1031, G22, "
               "R 1, 4, 33; pinned: 1 GiB cap, 256 MiB copies");
  CLI::Option* warmup = app.add_option("--warmup-ms", options.warmup_ms,
                                       "Warm-up of every point, in ms (20 with --quick)")
                            ->capture_default_str()
                            ->type_name("MS")
                            ->transform(decimal)
                            ->check(CLI::Range(0, 3600000));
  CLI::Option* min_time =
      app.add_option("--min-time-ms", options.min_time_ms,
                     "Minimum duration of the repetitions of every point, in ms (50 with --quick, "
                     "20 with layout --quick)")
          ->capture_default_str()
          ->type_name("MS")
          ->transform(decimal)
          ->check(CLI::Range(0, 3600000));
  app.add_option("--min-reps", options.min_reps, "Minimum repetitions of every point")
      ->capture_default_str()
      ->type_name("N")
      ->transform(decimal)
      ->check(CLI::Range(1, 100000000));
  app.add_option("--round", options.round, "Round of the measurement, written in the rows")
      ->capture_default_str()
      ->type_name("K")
      ->transform(decimal)
      ->check(CLI::Range(1, 1000000));
  app.add_option("--out", options.out,
                 "CSV file (micro schema 1; layout schema 1 for layout), appended")
      ->type_name("FILE");
  app.add_option("--notes", options.notes, "Free text of the column notes")
      ->type_name("TEXT")
      ->check([](const std::string& value) {
        return value.find_first_of("\r\n") == std::string::npos
                   ? std::string()
                   : std::string("the notes cannot contain a line break");
      });
  app.add_flag("--no-telemetry", options.no_telemetry, "Do not start nvidia-smi");
  CLI::Option* gset =
      app.add_option("--gset", options.gset, "layout only: folder of the G-set files (G22, G81)")
          ->capture_default_str()
          ->type_name("DIR");
  CLI::Option* components =
      app.add_option("--components", options.components,
                     "layout only: comma-separated subset of product,update,transpose,pack "
                     "(default: all)")
          ->type_name("LIST")
          ->delimiter(',')
          ->check(CLI::IsMember({"product", "update", "transpose", "pack"}));

  try {
    app.parse(argc, argv);
  } catch (const CLI::ParseError& e) {
    return app.exit(e) == kExitPass ? kExitPass : kExitUsage;
  }
  const bool layout = options.bench == "layout";
  if (max_gib->count() && options.bench != "pinned") {
    return usage_error("--max-gib requires pinned");
  }
  if (!layout && (gset->count() > 0 || components->count() > 0)) {
    return usage_error("--gset and --components apply only to layout");
  }
  if (layout && options.components.empty()) {
    options.components.assign(kLayoutComponents.begin(), kLayoutComponents.end());
  }
  if (options.quick) {
    if (warmup->count() == 0) {
      options.warmup_ms = 20;
    }
    if (min_time->count() == 0) {
      options.min_time_ms = layout ? 20 : 50;
    }
  }
  try {
    return run(options);
  } catch (const std::exception& e) {
    std::fflush(stdout);
    std::cerr << "sbmc_bench: " << e.what() << '\n';
    return kExitFail;
  }
}
