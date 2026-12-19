// sbmc_multi (phase 16, built only with SBMC_ENABLE_MPI): dSB on several GPUs, one MPI rank per
// GPU, launched with mpiexec. Mode m1 (F16-C1) is the replica decomposition of section 13.2 of the
// reference document: every rank runs one of the GPU variants g1, g2 (default), g4 or g5 on the
// whole instance with a contiguous range of the global replicas (sbmc::multi::run_m1), and rank 0
// gathers the results. Mode m2 (section 13.3) partitions the rows of G2, keeps every replica
// and exchanges signs and energy sums via MPI or NCCL. The exchange is reused across calls.
// NCCL is the default when built and requires distinct GPUs. Otherwise MPI is the default.
// For m2, variant is m2-<exchange>, t_comm_ms is the largest run-only exchange time, and
// rank lines include exchange, rows (real), comm_ms, panels per block, panel_rows and,
// only for a short last panel, rest=same or its fallback algorithm without spaces.
// Mode m3 adds replica blocks and optional bit packing (m3-<exchange>-c<C>[-bits]).
// Its rank reports include replica_blocks and sign_bits. With C > 1, comm_ms can be
// partly hidden by the next product. C = 1 without bits uses M2 unchanged.
// A failure inside the M2 or M3 step loop aborts the communicator (see run_m2).
//
//   mpiexec -n P sbmc_multi --mode m1|m2|m3 [--exchange mpi|nccl] [--panel-bytes B]
//            [--replica-blocks C] [--sign-bits]
//            (--instance FILE | --dense N --instance-seed S |
//            --sparse N --density P --instance-seed S) --algo dsb --replicas R --steps M
//            --dt auto|X [--dt-factor F] [--c0 auto|lambda|X] [--a0 X] [--variant g1|g2|g4|g5]
//            [--lt-candidates K] [--bit-encoding auto|1|2] [--bit-config auto|NAME]
//            [--spmm-alg auto|alg1|alg2|alg3] [--gpu-check device|host] [--threads T] [--seed S]
//            [--reps K] [--warmup K] [--target best-known|none|INTEGER] [--best-known FILE]
//            [--name NAME] [--out FILE] [--replica-out FILE] [--notes TEXT] [--tag TEXT]
//   sbmc_multi --version
//
// The options mean what they mean in sbmc_run, with R the global number of replicas. Every rank
// reads the command line and the instance; with --dt auto or --c0 lambda the spectrum is
// estimated on rank 0 and broadcast. Rank r runs on device local_rank mod (devices of the node).
// Repetition k uses the global replicas [kR, (k + 1)R) with the same seed (decision B7), so its
// per-replica results equal those of sbmc_run with the same variant and options (test T9).
// Rank 0 alone resolves the target, checks and writes --out (results schema 2) and --replica-out,
// prints "rep <k>: ..." on stdout and, after every call (warm-ups included), one line per rank on
// stderr: "sbmc_multi: m1 call=<c> rank=<k> size=<P> local_rank=<l> device=<d> gpu=<name>
// replicas=<R_k> first_replica=<f> product=<p> algorithm=<text> tuning_ms=<t> t_prep_ms=<x>
// t_run_ms=<x> t_check_ms=<x>". Rows: variant m1-<variant>; ranks P; t_comm_ms the gathers on
// rank 0; t_solve_ms from the barrier before the solvers to the end of the gathers; t_prep_ms,
// t_run_ms and t_check_ms the maxima over the ranks; gpu the device names in rank order joined
// by '+' (one name when they are equal); driver, cuda and cublas of rank 0; telemetry empty;
// tts99_ms empty, as in sbmc_run (the analyses compute the time to solution).
//
// Errors are decided collectively, so that every rank reaches the same calls and exits with the
// same status: 0 on success, 1 for errors of the library, of the files or of a rank (message from
// rank 0), 2 for errors of the command line.
#include <CLI11/CLI11.hpp>

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <optional>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

#include <sbmc/build_info.hpp>
#include <sbmc/error.hpp>
#include <sbmc/gpu_info.hpp>
#include <sbmc/results.hpp>
#include <sbmc/rudy.hpp>
#include <sbmc/sparse.hpp>
#include <sbmc/spectrum.hpp>

#include "multi/m2.hpp"

namespace {

namespace multi = sbmc::multi;
using Clock = std::chrono::steady_clock;
constexpr std::array<std::string_view, 3> kBitConfigs = {"warp_rows", "tile_small", "tile_large"};

struct Options {
  std::string mode, instance_file, name;
  std::string exchange = SBMC_WITH_NCCL ? "nccl" : "mpi";
  std::int64_t panel_bytes = multi::kM2PanelBytes;
  int replica_blocks = 1;
  bool sign_bits = false;
  std::int64_t dense_n = 0, sparse_n = 0;
  std::uint64_t instance_seed = 0, threshold = 0;
  std::string density, algo;
  std::string dt, dt_factor = "1", c0 = "auto", a0 = "1";
  std::string variant = "g2", bit_encoding = "auto", bit_config = "auto";
  std::string spmm_alg = "auto", gpu_check = "device";
  int replicas = 0, steps = 0, threads = 0, lt_candidates = 8;
  std::uint64_t seed = 0;
  int reps = 1, warmup = 0;
  std::string target = "none", best_known = "data/best_known.csv";
  std::string out, replica_out, notes, tag;
};

// Float over the whole text, as std::from_chars reads it (shortest round trip, no locale).
std::optional<float> to_float(std::string_view text) {
  float value = 0.0f;
  const char* const last = text.data() + text.size();
  const auto [end, error] = std::from_chars(text.data(), last, value);
  if (text.empty() || error != std::errc{} || end != last) {
    return std::nullopt;
  }
  return value;
}

// Double over the whole text, as std::from_chars reads it (no locale).
std::optional<double> to_double(std::string_view text) {
  double value = 0.0;
  const char* const last = text.data() + text.size();
  const auto [end, error] = std::from_chars(text.data(), last, value);
  if (text.empty() || error != std::errc{} || end != last) {
    return std::nullopt;
  }
  return value;
}

// Decimal int64 over the whole text, with an optional '-'.
std::optional<std::int64_t> to_int64(std::string_view text) {
  std::int64_t value = 0;
  const char* const last = text.data() + text.size();
  const auto [end, error] = std::from_chars(text.data(), last, value);
  if (text.empty() || error != std::errc{} || end != last) {
    return std::nullopt;
  }
  return value;
}

bool has_line_break(std::string_view text) {
  return text.find_first_of("\n\r") != std::string_view::npos;
}

// CLI11 converts integers with strtoll and strtoull in base 0 ("010" is octal, "0x10"
// hexadecimal) and also accepts digit separators and "true": the integer options of sbmc_multi take
// decimal integers only. This transform rejects anything else and removes leading zeros, so that
// CLI11 reads the value in base 10; CLI11 still checks the range of the destination type.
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

CLI::Validator float_value() {
  return {[](std::string& value) -> std::string {
            return to_float(value) ? std::string{} : "'" + value + "' is not a number";
          },
          "", "FLOAT"};
}

// A double, finite and > 0 (the inverse temperatures of SA).
CLI::Validator finite_positive_double() {
  return {[](std::string& value) -> std::string {
            const std::optional<double> number = to_double(value);
            return number && std::isfinite(*number) && *number > 0.0
                       ? std::string{}
                       : "expected a finite number > 0, got '" + value + "'";
          },
          "", "X"};
}

// Formats a float in the shortest form that reads back as the same float.
std::string shortest(float value) {
  std::array<char, 64> text{};
  const auto [end, error] = std::to_chars(text.data(), text.data() + text.size(), value);
  return error == std::errc{} ? std::string(text.data(), end) : std::string("nan");
}

std::string shortest(double value) {
  std::array<char, 64> text{};
  const auto [end, error] = std::to_chars(text.data(), text.data() + text.size(), value);
  return error == std::errc{} ? std::string(text.data(), end) : std::string("nan");
}

// Fixed notation with three decimals.
std::string fixed3(double value) {
  std::array<char, 512> text{};
  const auto [end, error] =
      std::to_chars(text.data(), text.data() + text.size(), value, std::chars_format::fixed, 3);
  return error == std::errc{} ? std::string(text.data(), end) : std::string("nan");
}

// UTC time in the form YYYY-MM-DDThh:mm:ssZ.
std::string utc_timestamp(std::chrono::system_clock::time_point when) {
  const std::time_t seconds = std::chrono::system_clock::to_time_t(when);
  const std::tm* const utc = std::gmtime(&seconds);
  std::array<char, 32> text{};
  if (utc == nullptr || std::strftime(text.data(), text.size(), "%Y-%m-%dT%H:%M:%SZ", utc) == 0) {
    return "unknown";
  }
  return text.data();
}

std::string trim(std::string text) {
  const std::size_t first = text.find_first_not_of(" \t\r\n");
  if (first == std::string::npos) {
    return {};
  }
  const std::size_t last = text.find_last_not_of(" \t\r\n");
  return text.substr(first, last - first + 1);
}

// First line of a small system file, trimmed; "unknown" when it is missing or empty.
std::string first_line_of(const std::filesystem::path& file) {
  std::ifstream in(file);
  std::string line;
  if (!in || !std::getline(in, line)) {
    return "unknown";
  }
  line = trim(std::move(line));
  return line.empty() ? "unknown" : line;
}

// PRETTY_NAME of /etc/os-release, without quotes; "unknown" when missing.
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
// One row of results schema 2, filled by column name.
class ResultsRow {
 public:
  ResultsRow() : values_(sbmc::results_columns().size()) {}

  void set(std::string_view column, std::string value) {
    const std::span<const std::string_view> columns = sbmc::results_columns();
    for (std::size_t k = 0; k < columns.size(); ++k) {
      if (columns[k] == column) {
        values_[k] = std::move(value);
        return;
      }
    }
    throw sbmc::Error("sbmc_multi: internal error: no column '" + std::string(column) +
                      "' in results schema 2");
  }

  [[nodiscard]] const std::vector<std::string>& values() const noexcept { return values_; }

 private:
  std::vector<std::string> values_;
};

// The checks of sbmc::append_results_row and sbmc::append_replica_rows done before any run, so
// that a wrong --out or --replica-out does not waste a run: an existing non-empty file must start
// with the header of its schema (`columns`, named `what` in the messages) and end with '\n'; a
// new file needs an existing folder.
void check_output_file(const std::filesystem::path& file, std::string_view option,
                       std::span<const std::string_view> columns, std::string_view what) {
  const std::string name = std::string(option) + " " + file.string();
  std::error_code error;
  if (!std::filesystem::exists(file, error)) {
    const std::filesystem::path folder = file.parent_path();
    if (!folder.empty() && !std::filesystem::is_directory(folder, error)) {
      throw sbmc::IoError(name + ": the folder " + folder.string() + " does not exist");
    }
    return;
  }
  if (std::filesystem::is_directory(file, error)) {
    throw sbmc::IoError(name + " is a directory");
  }
  std::ifstream in(file, std::ios::binary);
  std::string first;
  if (!in) {
    throw sbmc::IoError(name + ": cannot read the file");
  }
  if (!std::getline(in, first)) {
    return;  // empty file: the header is written first
  }
  const std::vector<std::string> names(columns.begin(), columns.end());
  if (first != sbmc::csv_line(names)) {
    throw sbmc::IoError(name + ": the first line is not the header of " + std::string(what) +
                        "; the file was not modified");
  }
  in.clear();
  in.seekg(-1, std::ios::end);
  char last = '\0';
  if (!in.get(last) || last != '\n') {
    throw sbmc::IoError(name + " does not end with a line break; the file was not modified");
  }
}

// The text after "Cpus_allowed_list:" in its line of /proc/self/status, without leading and
// trailing spaces and tabs: the logical processors allowed to the process, in the cpulist format
// (for example 0-15 or 0-3,8). Empty when the file or the line is missing.
std::string cpu_affinity() {
  std::ifstream in("/proc/self/status");
  std::string line;
  constexpr std::string_view kKey = "Cpus_allowed_list:";
  while (in && std::getline(in, line)) {
    if (line.compare(0, kKey.size(), kKey) != 0) {
      continue;
    }
    const std::string value = line.substr(kKey.size());
    const std::size_t first = value.find_first_not_of(" \t");
    if (first == std::string::npos) {
      return {};
    }
    const std::size_t last = value.find_last_not_of(" \t");
    return value.substr(first, last - first + 1);
  }
  return {};
}

// The columns of the process environment on Linux: cpu_affinity, cpu_classes (empty), host and
// os.
struct ProcessEnvironment {
  std::string cpu_affinity;
  std::string cpu_classes;
  std::string host;
  std::string os;
};

ProcessEnvironment process_environment() {
  return {cpu_affinity(), std::string(), first_line_of("/proc/sys/kernel/hostname"),
          os_pretty_name() + " / " + first_line_of("/proc/sys/kernel/osrelease")};
}
// The value of an environment variable, empty when it does not exist; a line break in the value
// is an error (one CSV row per line).
std::string environment_variable(const char* variable) {
  const char* const value = std::getenv(variable);
  if (value == nullptr) {
    return {};
  }
  std::string text(value);
  if (has_line_break(text)) {
    throw sbmc::Error("the environment variable " + std::string(variable) +
                      " contains a line break, which a CSV row cannot hold");
  }
  return text;
}

struct Target {
  std::optional<std::int64_t> value;
  std::string source = "none";  // best_known | user | none
};

std::string cuda_version(int encoded) {
  return std::to_string(encoded / 1000) + "." + std::to_string((encoded % 1000) / 10);
}

bool same_output_file(const std::string& first, const std::string& second) {
  namespace fs = std::filesystem;
  const auto canonical = [](const std::string& file, std::error_code& error) {
    fs::path path = fs::absolute(file, error);
    return error ? path : fs::weakly_canonical(path, error);
  };
  const auto normal = [](const std::string& file) {
    std::error_code error;
    const fs::path path = fs::absolute(file, error);
    return (error ? fs::path(file) : path).lexically_normal();
  };
  const auto key = [](const fs::path& path) {
#ifdef _WIN32
    std::wstring text = path.wstring();
    std::transform(text.begin(), text.end(), text.begin(),
                   [](wchar_t c) { return static_cast<wchar_t>(std::towlower(c)); });
    return text;
#else
    return path.native();
#endif
  };
  std::error_code first_error;
  std::error_code second_error;
  const fs::path a = canonical(first, first_error);
  const fs::path b = canonical(second, second_error);
  if (!first_error && !second_error) {
    return key(a) == key(b);
  }
  return key(normal(first)) == key(normal(second));
}

std::string version_text() {
#if SBMC_WITH_NCCL
  constexpr auto nccl = SBMC_NCCL_VERSION;
#else
  constexpr auto nccl = "none";
#endif
  return "sbmc_multi git_hash=" + std::string(sbmc::build_info::git_hash) +
         " dirty=" + std::to_string(sbmc::build_info::dirty) +
         " compiler=" + std::string(sbmc::build_info::compiler) +
         " build_type=" + std::string(sbmc::build_info::build_type) + " nccl=" + nccl;
}

class OptionError : public sbmc::Error {
 public:
  using sbmc::Error::Error;
};

void require(bool condition, const char* message) {
  if (!condition) {
    throw OptionError(message);
  }
}

void parse(CLI::App& app, Options& o, int argc, char** argv) {
  const auto decimal = decimal_integer();
  const auto no_line_break = [](const std::string& value) -> std::string {
    return has_line_break(value) ? "line breaks are not allowed (one CSV row per line)" : "";
  };
  app.set_version_flag("--version", version_text());
  app.add_option("--mode", o.mode, "m1: split replicas, m2/m3: split rows (g2 only)")
      ->required()
      ->check(CLI::IsMember({"m1", "m2", "m3"}))
      ->callback_priority(CLI::CallbackPriority::First);
  auto* exchange = app.add_option("--exchange", o.exchange, "Exchange for m2/m3")
                       ->check(CLI::IsMember({"mpi", "nccl"}));
  auto* panel = app.add_option("--panel-bytes", o.panel_bytes,
                               "M2/M3: INT8 panel budget in bytes (default 1073741824). "
                               "0 disables splitting for diagnostics and may fault on large J")
                    ->transform(decimal);
  auto* blocks = app.add_option("--replica-blocks", o.replica_blocks,
                                "M3: replica blocks dividing R (default 1)")
                     ->transform(decimal);
  auto* bits = app.add_flag("--sign-bits", o.sign_bits, "M3: exchange packed signs")
                   ->disable_flag_override();
  auto* file = app.add_option("--instance", o.instance_file, "Instance in rudy format");
  auto* dense = app.add_option("--dense", o.dense_n, "DenseSpinGlass with N spins")
                    ->transform(decimal)
                    ->check(CLI::Range(std::int64_t{1}, std::int64_t{INT32_MAX}));
  auto* sparse = app.add_option("--sparse", o.sparse_n, "Diluted spin glass with N spins")
                     ->transform(decimal)
                     ->check(CLI::Range(std::int64_t{1}, std::int64_t{INT32_MAX}));
  auto* instance_seed = app.add_option("--instance-seed", o.instance_seed, "Seed of the couplings")
                            ->transform(decimal);
  auto* density = app.add_option("--density", o.density, "Edge probability for --sparse");
  file->excludes(dense);
  dense->needs(instance_seed);
  sparse->needs(instance_seed)->needs(density)->excludes(dense)->excludes(file);
  density->needs(sparse);
  app.add_option("--name", o.name, "Instance name in the CSV and the best-known table")
      ->check(no_line_break)
      ->check([](const std::string& name) -> std::string {
        return name.empty() ? "the name cannot be empty" : "";
      });
  app.add_option("--algo", o.algo, "Algorithm: dsb")->required()->check(CLI::IsMember({"dsb"}));
  app.add_option("--replicas", o.replicas, "Global replicas R per repetition")
      ->required()
      ->transform(decimal);
  app.add_option("--steps", o.steps, "Number of steps M")->required()->transform(decimal);
  app.add_option("--dt", o.dt, "Time step: auto, or a finite number > 0")
      ->required()
      ->check([](const std::string& value) -> std::string {
        const auto x = to_float(value);
        return (value == "auto" || (x && std::isfinite(*x) && *x > 0))
                   ? ""
                   : "expected auto or a finite number > 0, got '" + value + "'";
      });
  auto* dt_factor = app.add_option("--dt-factor", o.dt_factor, "Factor of automatic dt")
                        ->check(finite_positive_double());
  app.add_option("--c0", o.c0, "Coupling coefficient: auto, lambda or finite number > 0")
      ->check([](const std::string& value) -> std::string {
        const auto x = to_float(value);
        return (value == "auto" || value == "lambda" || (x && std::isfinite(*x) && *x > 0))
                   ? ""
                   : "expected auto, lambda or a finite number > 0, got '" + value +
                         "' (0 is not accepted: in the library c0 = 0 means automatic)";
      });
  app.add_option("--a0", o.a0, "Pressure coefficient")->check(float_value());
  app.add_option("--variant", o.variant, "GPU variant (default: g2)");
  auto* lt = app.add_option("--lt-candidates", o.lt_candidates, "cuBLASLt candidates (g2 only)")
                 ->transform(decimal);
  auto* encoding = app.add_option("--bit-encoding", o.bit_encoding, "G4 coupling encoding")
                       ->check(CLI::IsMember({"auto", "1", "2"}));
  auto* config = app.add_option("--bit-config", o.bit_config, "G4 product configuration")
                     ->check(CLI::IsMember({"auto", "warp_rows", "tile_small", "tile_large"}));
  auto* spmm = app.add_option("--spmm-alg", o.spmm_alg, "g5 only: CSR SpMM algorithm")
                   ->check(CLI::IsMember({"auto", "alg1", "alg2", "alg3"}));
  app.add_option("--gpu-check", o.gpu_check, "Final check mode")
      ->check(CLI::IsMember({"device", "host"}));
  app.add_option("--threads", o.threads, "OpenMP threads of the final check (0: default)")
      ->transform(decimal)
      ->check(CLI::Range(0, 1024));
  app.add_option("--seed", o.seed, "Seed of the initial positions")->transform(decimal);
  app.add_option("--reps", o.reps, "Recorded repetitions")
      ->transform(decimal)
      ->check(CLI::Range(1, INT32_MAX));
  app.add_option("--warmup", o.warmup, "Warm-up runs, not recorded")
      ->transform(decimal)
      ->check(CLI::Range(0, INT32_MAX));
  app.add_option("--target", o.target, "Target cut: best-known, none or a decimal integer")
      ->check([](const std::string& value) -> std::string {
        return value == "best-known" || value == "none" || to_int64(value)
                   ? ""
                   : "expected best-known, none or a decimal integer, got '" + value + "'";
      });
  app.add_option("--best-known", o.best_known, "Best-known targets CSV");
  app.add_option("--out", o.out, "Results schema 2 CSV");
  app.add_option("--replica-out", o.replica_out, "Replica schema 1 CSV (requires --out)");
  app.add_option("--notes", o.notes, "Notes in each result row")->check(no_line_break);
  app.add_option("--tag", o.tag, "Run tag in each result row")->check(no_line_break);
  app.parse(argc, argv);

  require(!blocks->count() || o.mode == "m3", "--replica-blocks requires --mode m3");
  require(!bits->count() || o.mode == "m3", "--sign-bits requires --mode m3");
  require(o.replica_blocks >= 1, "--replica-blocks must be >= 1");
  if (o.mode == "m3" && o.replicas % o.replica_blocks != 0) {
    throw OptionError(
        "run_m2: replicas = " + std::to_string(o.replicas) +
        " must be a multiple of replica_blocks = " + std::to_string(o.replica_blocks));
  }
  require(o.mode != "m3" || o.variant == "g2", "--mode m3 supports --variant g2 only");
  require(o.mode != "m2" || o.variant == "g2", "--mode m2 supports --variant g2 only");
  require(o.variant == "g1" || o.variant == "g2" || o.variant == "g4" || o.variant == "g5",
          "--variant must be g1, g2, g4 or g5");
  require(!panel->count() || o.mode != "m1", "--panel-bytes requires --mode m2");
  require(o.panel_bytes >= 0, "--panel-bytes must be >= 0");
  require(!exchange->count() || o.mode != "m1", "--exchange requires --mode m2");
  require(o.mode == "m1" || o.exchange != "nccl" || SBMC_WITH_NCCL,
          "--exchange nccl requires a build with NCCL");
  require(file->count() || dense->count() || sparse->count(),
          "an instance is required: use --instance, --dense or --sparse");
  require(!instance_seed->count() || dense->count() || sparse->count(),
          "--instance-seed requires --dense or --sparse");
  if (sparse->count()) {
    const auto p = to_double(o.density);
    require(p.has_value(), "--density requires a decimal probability");
    try {
      o.threshold = sbmc::density_threshold(*p);
    } catch (const sbmc::InvalidArgument& error) {
      throw OptionError(error.what());
    }
  }
  require(!dt_factor->count() || o.dt == "auto", "--dt-factor requires --dt auto");
  require(!lt->count() || o.variant == "g2", "--lt-candidates requires --variant g2");
  require(o.lt_candidates >= 1 && o.lt_candidates <= 8, "--lt-candidates must be in [1, 8]");
  require(!encoding->count() || o.variant == "g4", "--bit-encoding requires --variant g4");
  require(!config->count() || o.variant == "g4", "--bit-config requires --variant g4");
  require(!spmm->count() || o.variant == "g5", "--spmm-alg requires --variant g5");
  require(o.replica_out.empty() || !o.out.empty(), "--replica-out requires --out");
  require(o.replica_out.empty() || !same_output_file(o.out, o.replica_out),
          "--replica-out must differ from --out");
}

using PhaseError = std::array<char, 1024>;

template <typename F>
PhaseError attempt(F&& f) {
  PhaseError message{};
  try {
    f();
  } catch (const std::exception& error) {
    const char* why = error.what();
    std::snprintf(message.data(), message.size(), "%s", *why == '\0' ? "exception" : why);
  } catch (...) {
    std::snprintf(message.data(), message.size(), "%s", "unknown exception");
  }
  return message;
}

// Both phases propagate failure before any rank enters the next collective.
template <typename F>
void root_phase(const multi::Context& ctx, F&& f) {
  auto message = ctx.rank == 0 ? attempt(f) : PhaseError{};
  MPI_Bcast(message.data(), static_cast<int>(message.size()), MPI_CHAR, 0, ctx.comm);
  if (message[0] != '\0') {
    throw sbmc::Error(message.data());
  }
}

template <typename F>
void all_ranks_phase(const multi::Context& ctx, F&& f) {
  auto message = attempt(f);
  const int candidate = message[0] == '\0' ? ctx.size : ctx.rank;
  int failed = ctx.size;
  MPI_Allreduce(&candidate, &failed, 1, MPI_INT, MPI_MIN, ctx.comm);
  if (failed < ctx.size) {
    MPI_Bcast(message.data(), static_cast<int>(message.size()), MPI_CHAR, failed, ctx.comm);
    throw sbmc::Error("rank " + std::to_string(failed) + ": " + message.data());
  }
}

sbmc::Instance read_instance(const Options& o) {
  if (o.dense_n > 0) {
    return sbmc::DenseSpinGlass{o.dense_n, o.instance_seed};
  }
  if (o.sparse_n > 0) {
    return sbmc::diluted_spin_glass(o.sparse_n, o.instance_seed, o.threshold);
  }
  return sbmc::read_rudy(o.instance_file);
}

std::string instance_name(const Options& o) {
  if (!o.name.empty()) {
    return o.name;
  }
  if (o.dense_n > 0) {
    return "dense_n" + std::to_string(o.dense_n) + "_s" + std::to_string(o.instance_seed);
  }
  if (o.sparse_n > 0) {
    return "sparse_n" + std::to_string(o.sparse_n) + "_p" + o.density + "_s" +
           std::to_string(o.instance_seed);
  }
  return std::filesystem::path(o.instance_file).stem().string();
}

Target resolve_target(const Options& o, const std::string& name, std::int64_t n, std::int64_t nnz) {
  if (o.target != "best-known") {
    return o.target == "none" ? Target{} : Target{to_int64(o.target), "user"};
  }
  const auto table = sbmc::read_best_known(o.best_known);
  const auto* entry = sbmc::find_best_known(table, name);
  if (entry == nullptr) {
    throw sbmc::Error("--target best-known: instance '" + name + "' is not in " + o.best_known +
                      " (choose the row with --name)");
  }
  if (entry->n != n || entry->m != nnz) {
    throw sbmc::Error("--target best-known: " + name + " in " + o.best_known + " has n " +
                      std::to_string(entry->n) + " and m " + std::to_string(entry->m) +
                      ", the instance has n " + std::to_string(n) + " and " + std::to_string(nnz) +
                      " edges");
  }
  return {entry->best_known, "best_known"};
}

struct RunInfo {
  std::string name, variant, omp_places, omp_proc_bind;
  ProcessEnvironment environment;
  std::int64_t nnz = 0;
  double setup_ms = 0;
  Target target;
  sbmc::DeviceInfo gpu;
  std::optional<sbmc::SpectrumEstimate> spectrum;
};

void print_reports(const multi::Context& ctx, std::int64_t call, const multi::M1Result& outcome,
                   const std::vector<int>& local_ranks, const Options& o) {
  for (const auto& r : outcome.ranks) {
    std::cerr << "sbmc_multi: " << o.mode << " call=" << call << " rank=" << r.rank
              << " size=" << ctx.size << " local_rank=" << local_ranks[r.rank]
              << " device=" << r.device << " gpu=" << r.gpu_name << " replicas=" << r.replicas
              << " first_replica=" << r.first_replica << " product=" << r.report.product
              << " algorithm=" << r.report.algorithm << " tuning_ms=" << fixed3(r.report.tuning_ms)
              << " t_prep_ms=" << fixed3(r.times.prep_ms) << " t_run_ms=" << fixed3(r.times.run_ms)
              << " t_check_ms=" << fixed3(r.times.check_ms);
    if (o.mode != "m1") {
      const auto layout = multi::m2_layout(outcome.result.n, ctx.size, r.rank);
      const auto panels = multi::m2_panels(layout, o.panel_bytes);
      if (o.replica_blocks > 1) {
        std::cerr << " comm_overlap=possible";
      }
      std::cerr << " exchange=" << o.exchange << " rows=" << layout.real
                << " comm_ms=" << fixed3(r.comm_ms) << " panels=" << panels.count
                << " panel_rows=" << panels.rows;
      if (panels.rest) {
        std::cerr << " rest=" << r.rest_algorithm;
      }
      if (o.mode == "m3") {
        std::cerr << " replica_blocks=" << o.replica_blocks << " sign_bits=" << int(o.sign_bits);
      }
    }
    std::cerr << '\n';
  }
}

std::string gpu_names(const std::vector<multi::RankReport>& ranks) {
  if (std::all_of(ranks.begin(), ranks.end(), [&](const multi::RankReport& rank) {
        return rank.gpu_name == ranks.front().gpu_name;
      })) {
    return ranks.front().gpu_name;
  }
  std::string result;
  for (const auto& rank : ranks) {
    if (!result.empty()) {
      result += '+';
    }
    result += rank.gpu_name;
  }
  return result;
}

void emit_result(const Options& o, const RunInfo& info, const sbmc::SbParams& p, int k,
                 const std::string& timestamp, const multi::M1Result& outcome) {
  const auto& result = outcome.result;
  auto best = std::numeric_limits<std::int64_t>::min();
  std::int64_t sum = 0, successes = 0;
  for (const auto& r : result.per_replica) {
    best = std::max(best, r.best_cut);
    if ((r.best_cut > 0 && sum > std::numeric_limits<std::int64_t>::max() - r.best_cut) ||
        (r.best_cut < 0 && sum < std::numeric_limits<std::int64_t>::min() - r.best_cut)) {
      throw sbmc::Error("the sum of the cuts overflows int64");
    }
    sum += r.best_cut;
    successes += info.target.value && r.best_cut >= *info.target.value;
  }
  const auto mean = fixed3(static_cast<double>(sum) / result.replicas);
  ResultsRow row;
  row.set("schema_version", std::to_string(sbmc::kResultsSchemaVersion));
  row.set("timestamp", timestamp);
  row.set("git_hash", std::string(sbmc::build_info::git_hash));
  row.set("dirty", std::to_string(sbmc::build_info::dirty));
  row.set("host", info.environment.host);
  row.set("os", info.environment.os);
  row.set("gpu", gpu_names(outcome.ranks));
  row.set("driver", cuda_version(info.gpu.driver_version));
  row.set("cuda", cuda_version(info.gpu.runtime_version));
  const int version = info.gpu.cublas_version;
  row.set("cublas", std::to_string(version / 10000) + "." + std::to_string((version / 100) % 100) +
                        "." + std::to_string(version % 100));
  row.set("compiler", std::string(sbmc::build_info::compiler));
  row.set("algo", "dsb");
  row.set("variant", info.variant);
  row.set("instance", info.name);
  row.set("n", std::to_string(result.n));
  row.set("nnz", std::to_string(info.nnz));
  row.set("replicas", std::to_string(result.replicas));
  row.set("steps", std::to_string(result.steps));
  row.set("dt", shortest(p.dt));
  row.set("c0", shortest(result.c0));
  row.set("seed", std::to_string(p.seed));
  row.set("rep", std::to_string(k));
  row.set("t_setup_ms", fixed3(info.setup_ms));
  row.set("t_solve_ms", fixed3(outcome.solve_ms));
  row.set("t_step_us", fixed3(result.times.run_ms * 1000 / result.steps));
  row.set("best_cut", std::to_string(best));
  row.set("mean_cut", mean);
  if (info.target.value) {
    const double ratio = static_cast<double>(successes) / result.replicas;
    row.set("n_success", std::to_string(successes));
    row.set("p_s", shortest(ratio));
    row.set("target", std::to_string(*info.target.value));
  }
  row.set("ranks", std::to_string(outcome.ranks.size()));
  row.set("t_comm_ms", fixed3(outcome.comm_ms));
  row.set("a0", shortest(p.a0));
  row.set("eval_every", "0");
  row.set("first_replica", std::to_string(result.first_replica));
  row.set("threads", std::to_string(result.threads));
  row.set("target_source", info.target.source);
  row.set("t_prep_ms", fixed3(result.times.prep_ms));
  row.set("t_run_ms", fixed3(result.times.run_ms));
  row.set("t_check_ms", fixed3(result.times.check_ms));
  row.set("dt_rule", o.dt == "auto" ? "auto" : "value");
  row.set("c0_rule", o.c0 == "auto" ? "sigma" : o.c0 == "lambda" ? "lambda" : "value");
  if (info.spectrum) {
    row.set("lambda_min", shortest(info.spectrum->lambda_min));
    row.set("lambda_max", shortest(info.spectrum->lambda_max));
  }
  row.set("cpu_affinity", info.environment.cpu_affinity);
  row.set("cpu_classes", info.environment.cpu_classes);
  row.set("omp_places", info.omp_places);
  row.set("omp_proc_bind", info.omp_proc_bind);
  row.set("run_tag", o.tag);
  row.set("notes", o.notes);
  if (!o.out.empty()) {
    sbmc::append_results_row(o.out, row.values());
  }
  if (!o.replica_out.empty()) {
    std::vector<std::vector<std::string>> replicas;
    replicas.reserve(result.per_replica.size());
    for (int r = 0; r < result.replicas; ++r) {
      const auto& value = result.per_replica[r];
      replicas.push_back({std::to_string(sbmc::kReplicaSchemaVersion), timestamp, info.name, "dsb",
                          info.variant, std::to_string(result.replicas),
                          std::to_string(result.steps), std::to_string(p.seed), std::to_string(k),
                          std::to_string(result.first_replica + r), std::to_string(value.best_cut),
                          std::to_string(value.best_step), std::to_string(value.final_cut)});
    }
    sbmc::append_replica_rows(o.replica_out, replicas);
  }
  std::cout << "rep " << k << ": best_cut " << best << " mean_cut " << mean;
  if (info.target.value) {
    std::cout << " n_success " << successes << "/" << result.replicas;
  }
  std::cout << " t_solve_ms " << fixed3(outcome.solve_ms) << " t_run_ms "
            << fixed3(result.times.run_ms) << " t_check_ms " << fixed3(result.times.check_ms)
            << " ranks " << outcome.ranks.size() << " t_comm_ms " << fixed3(outcome.comm_ms) << '\n'
            << std::flush;
}

void run(const multi::Context& ctx, const Options& o) {
  if (static_cast<std::int64_t>(o.reps) * o.replicas > (std::int64_t{1} << 32)) {
    throw sbmc::InvalidArgument("--reps " + std::to_string(o.reps) + " with --replicas " +
                                std::to_string(o.replicas) + " needs global replicas beyond 2^32");
  }
  const auto start = Clock::now();
  sbmc::Instance inst;
  std::int64_t n = 0;
  all_ranks_phase(ctx, [&] {
    inst = read_instance(o);
    n = sbmc::num_spins(inst);
  });
  std::unique_ptr<multi::Exchange> exchange;
  if (o.mode != "m1") {
    const auto layout = multi::m2_layout(n, ctx.size, ctx.rank);
    if (o.replicas < 1) {
      throw sbmc::InvalidArgument("run_m2: replicas = " + std::to_string(o.replicas) +
                                  " must be at least 1");
    }
    const int rc = o.replicas / o.replica_blocks;
    exchange = multi::make_exchange(ctx, o.exchange, rc, layout.count(rc, o.sign_bits));
  }
  RunInfo info;
  if (o.dt == "auto" || o.c0 == "lambda") {
    std::array<double, 2> bounds{};
    root_phase(ctx, [&] {
      const auto estimate = sbmc::estimate_spectrum(inst, sbmc::kSpectrumIterations);
      bounds = {estimate.lambda_min, estimate.lambda_max};
    });
    MPI_Bcast(bounds.data(), 2, MPI_DOUBLE, 0, ctx.comm);
    info.spectrum = sbmc::SpectrumEstimate{bounds[0], bounds[1]};
  }
  sbmc::SbParams params;
  params.replicas = o.replicas;
  params.steps = o.steps;
  params.seed = o.seed;
  params.a0 = *to_float(o.a0);
  params.dt =
      o.dt == "auto" ? sbmc::spectral_dt(*info.spectrum, *to_double(o.dt_factor)) : *to_float(o.dt);
  params.c0 = o.c0 == "auto"     ? 0
              : o.c0 == "lambda" ? sbmc::spectral_c0(*info.spectrum)
                                 : *to_float(o.c0);
  info.setup_ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();

  multi::M1Options options;
  options.product = multi::product_of(o.variant);
  options.gpu.check =
      o.gpu_check == "host" ? sbmc::gpu::SbGpuCheck::host : sbmc::gpu::SbGpuCheck::device;
  options.gpu.keep_final_state = false;
  options.gpu.check_threads = o.threads;
  options.gpu.lt_candidates = o.lt_candidates;
  if (o.bit_encoding == "1") {
    options.gpu.bit_encoding = sbmc::gpu::SbBitEncoding::one_bit;
  } else if (o.bit_encoding == "2") {
    options.gpu.bit_encoding = sbmc::gpu::SbBitEncoding::two_bit;
  }
  if (o.bit_config != "auto") {
    options.gpu.bit_config = static_cast<int>(
        std::find(kBitConfigs.begin(), kBitConfigs.end(), o.bit_config) - kBitConfigs.begin());
  }
  if (o.spmm_alg != "auto") {
    options.gpu.spmm_alg = o.spmm_alg.back() - '1';
  }

  multi::M2Options rows;
  rows.gpu = options.gpu;
  rows.panel_bytes = o.panel_bytes;
  rows.replica_blocks = o.replica_blocks;
  rows.sign_bits = o.sign_bits;
  std::vector<int> local_ranks;
  root_phase(ctx, [&] {
    info.name = instance_name(o);
    info.variant = exchange ? o.mode + "-" + std::string(exchange->name()) : "m1-" + o.variant;
    if (o.mode == "m3") {
      info.variant += "-c" + std::to_string(o.replica_blocks);
      if (o.sign_bits) {
        info.variant += "-bits";
      }
    }
    info.environment = process_environment();
    info.omp_places = environment_variable("OMP_PLACES");
    info.omp_proc_bind = environment_variable("OMP_PROC_BIND");
    const auto* graph = std::get_if<sbmc::Graph>(&inst);
    info.nnz = graph ? static_cast<std::int64_t>(graph->edges.size()) : n * (n - 1) / 2;
    info.target = resolve_target(o, info.name, n, info.nnz);
    local_ranks.resize(ctx.size);
  });
  MPI_Gather(&ctx.local_rank, 1, MPI_INT, local_ranks.data(), 1, MPI_INT, 0, ctx.comm);

  std::int64_t call = 0;
  auto solve = [&](int rep) {
    const auto time = std::chrono::system_clock::now();
    root_phase(ctx, [&] {
      if (!o.out.empty()) {
        check_output_file(o.out, "--out", sbmc::results_columns(), "results schema 2");
      }
      if (!o.replica_out.empty()) {
        check_output_file(o.replica_out, "--replica-out", sbmc::replica_columns(),
                          "the replica file (schema 1)");
      }
    });
    params.first_replica = rep < 0 ? 0 : static_cast<std::int64_t>(rep) * o.replicas;
    const auto outcome = exchange ? multi::run_m2(ctx, *exchange, inst, params, rows)
                                  : multi::run_m1(ctx, inst, params, options);
    ++call;
    root_phase(ctx, [&] {
      if (call == 1) {
        info.gpu = sbmc::gpu_device_info(ctx.device);
      }
      print_reports(ctx, call, outcome, local_ranks, o);
      if (rep >= 0) {
        emit_result(o, info, params, rep, utc_timestamp(time), outcome);
      }
    });
  };
  for (int warm = 0; warm < o.warmup; ++warm) {
    solve(-1);
  }
  for (int rep = 0; rep < o.reps; ++rep) {
    solve(rep);
  }
}

int execute(int argc, char** argv, int rank) {
  CLI::App app("Run dSB with one GPU solver per MPI rank", "sbmc_multi");
  Options options;
  try {
    parse(app, options, argc, argv);
  } catch (const CLI::ParseError& error) {
    if (rank == 0) {
      app.exit(error);
    }
    return error.get_exit_code() == 0 ? 0 : 2;
  } catch (const OptionError& error) {
    if (rank == 0) {
      std::cerr << "sbmc_multi: " << error.what() << '\n';
    }
    return 2;
  }
  run(multi::make_context(MPI_COMM_WORLD), options);
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  if (MPI_Init(&argc, &argv) != MPI_SUCCESS) {
    return 1;
  }
  int rank = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  int code = 1;
  try {
    code = execute(argc, argv, rank);
  } catch (const std::exception& error) {
    if (rank == 0) {
      std::cerr << "sbmc_multi: " << error.what() << '\n';
    }
  }
  MPI_Finalize();
  return code;
}
