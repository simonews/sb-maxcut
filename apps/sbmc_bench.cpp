// sbmc_bench: microbenchmarks of the GPU (phase 08, E4, first part): memory bandwidth, PCIe,
// compute throughput and launch cost, the roofs of the roofline, with the SM clock measured
// inside the kernels.
//
//   sbmc_bench bandwidth|pcie|compute|launch|all [--device D] [--quick] [--warmup-ms 500]
//              [--min-time-ms 1000] [--min-reps 5] [--round K] [--out FILE] [--notes TEXT]
//              [--no-telemetry]
//
// Protocol of every point: warm-up with the same work until --warmup-ms have passed (at least one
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
// long (the smallest bandwidth points).
//
// Benchmarks (kernel names in the CSV):
// - bandwidth: read (sum of the words, checked), write (fill, checked), copy (checked) with
//   128-bit accesses and persistent grids, and memcpy_d2d (cudaMemcpyAsync device to device);
//   arrays of 1, 2, 4, ..., 1024 MiB; bytes counted: read N, write N, copy and memcpy_d2d 2N;
//   gbps = bytes / median / 10^9;
// - pcie: h2d_pinned, h2d_pageable, d2h_pinned, d2h_pageable (cudaMemcpyAsync), 1 to 256 MiB;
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
// Exit status: 0 every check PASS; 1 a check FAIL, a CUDA error or an error of the file; 2 an
// error of the command line (before the GPU is used; also --device beyond the devices); 77 no
// CUDA device. Messages on stderr start with "sbmc_bench: ".
#include <cuda_runtime_api.h>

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
#include <numeric>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include <CLI11/CLI11.hpp>
#include <sbmc/build_info.hpp>
#include <sbmc/error.hpp>
#include <sbmc/gpu_info.hpp>
#include <sbmc/results.hpp>

#include "gpu/bench/bench_kernels.hpp"
#include "gpu/check.hpp"
#include "gpu/gpu_sampler.hpp"
#include "gpu/resources.hpp"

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
constexpr std::size_t kMiB = std::size_t{1} << 20;
constexpr int kLaunchBatch = 10000;
// Shortest block whose clock is used: %globaltimer may advance in steps of 1 us, so a block of
// 20 us has an error of at most 5%. The shortest bandwidth points (a few us per block) may have no
// block that long, and then sm_clock_kernel_mhz is empty.
constexpr unsigned long long kMinProbeNs = 20000;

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
  int warmup_ms = 500;
  int min_time_ms = 1000;
  int min_reps = 5;
  int round = 1;
  std::string out;
  std::string notes;
  bool no_telemetry = false;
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

std::string header_line() {
  const std::vector<std::string> names(kColumns.begin(), kColumns.end());
  return sbmc::csv_line(names);
}

// IoError when FILE exists, is not empty, and its first line is not `header` or its last byte is
// not '\n'; the file is not modified. Returns true when it is missing or empty.
bool check_output_file(const std::filesystem::path& file, const std::string& header) {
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
    throw sbmc::IoError(file.string() +
                        ": the first line is not the header of micro schema 1; the file was not "
                        "modified");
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
                const std::vector<std::string>& row) {
  const std::string line = sbmc::csv_line(row) + '\n';
  const bool empty = check_output_file(file, header);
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
    for (const Kernel kernel : {Kernel::read, Kernel::write, Kernel::copy, Kernel::ffma,
                                Kernel::dp4a, Kernel::popc, Kernel::imma, Kernel::hmma}) {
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

  // The MHz of every block of the last kernel that lasted at least kMinProbeNs, appended to
  // `mhz`.
  void collect_clocks(int blocks, std::vector<double>& mhz) {
    const auto count = static_cast<std::size_t>(blocks);
    to_host(host_clocks_.data(), clocks_.data(), count * sizeof(BlockClock));
    for (std::size_t k = 0; k < count; ++k) {
      const BlockClock& c = host_clocks_[k];
      const long long cycles = c.clock_end - c.clock_begin;
      if (c.ns_end >= c.ns_begin + kMinProbeNs && cycles > 0) {
        mhz.push_back(static_cast<double>(cycles) / static_cast<double>(c.ns_end - c.ns_begin) *
                      1000.0);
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
        collect_clocks(clock_blocks, measured.block_mhz);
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
              std::optional<double> ops, const Measured& measured, bool check) {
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
    row.push_back(options_.notes);
    if (!options_.out.empty()) {
      append_row(options_.out, header_, row);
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

int run(const Options& options) {
  const std::string header = header_line();
  if (!options.out.empty()) {
    check_output_file(options.out, header);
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
      "with the SM clock measured inside the kernels; one CSV row per point (micro schema 1).",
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
  app.add_option("bench", options.bench, "bandwidth, pcie, compute, launch or all")
      ->required()
      ->check(CLI::IsMember({"bandwidth", "pcie", "compute", "launch", "all"}));
  app.add_option("--device", options.device, "CUDA device")
      ->capture_default_str()
      ->type_name("D")
      ->transform(decimal)
      ->check(CLI::Range(0, 1023));
  app.add_flag("--quick", options.quick,
               "Small arrays (at most 64 MiB) and short times, for the tests");
  CLI::Option* warmup = app.add_option("--warmup-ms", options.warmup_ms,
                                       "Warm-up of every point, in ms (20 with --quick)")
                            ->capture_default_str()
                            ->type_name("MS")
                            ->transform(decimal)
                            ->check(CLI::Range(0, 3600000));
  CLI::Option* min_time =
      app.add_option("--min-time-ms", options.min_time_ms,
                     "Minimum duration of the repetitions of every point, in ms (50 with --quick)")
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
  app.add_option("--out", options.out, "CSV file (micro schema 1), appended")->type_name("FILE");
  app.add_option("--notes", options.notes, "Free text of the column notes")
      ->type_name("TEXT")
      ->check([](const std::string& value) {
        return value.find_first_of("\r\n") == std::string::npos
                   ? std::string()
                   : std::string("the notes cannot contain a line break");
      });
  app.add_flag("--no-telemetry", options.no_telemetry, "Do not start nvidia-smi");

  try {
    app.parse(argc, argv);
  } catch (const CLI::ParseError& e) {
    return app.exit(e) == kExitPass ? kExitPass : kExitUsage;
  }
  if (options.quick) {
    if (warmup->count() == 0) {
      options.warmup_ms = 20;
    }
    if (min_time->count() == 0) {
      options.min_time_ms = 50;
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
