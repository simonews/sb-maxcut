// sbmc_run: runs a solver of the project on one instance and writes one CSV row per repetition,
// with the results schema 2 (sbmc/results.hpp). Simulated bifurcation, dSB or bSB: phase 04, the
// sequential reference C0 (variant c0); phase 05, C1 with OpenMP over blocks of replicas
// (variant c1, --threads). C4 uses AVX-VNNI on dense INT8 J for dSB with --threads.
// Simulated annealing (--algo sa), phase 06: the sequential reference
// (variant c0) and C2 with OpenMP over blocks of replicas (variant c2, --threads). Phase 07: the
// automatic dt and c0 from the estimate of the spectrum of J (sbmc/spectrum.hpp); part 4, the
// build for Windows (E9): --affinity and --print-topology, Windows only (apps/win_platform.cpp,
// the only file with Windows API), and --version on every platform. Phases 09 to 14: dSB on
// the GPU, G1 (variant g1), G2 (g2), G4 (g4), G3 (g3: the fused CUDA Tile step) and its variant
// (c) (g3c: the CUDA Tile product with the update kernels of the engine), G3b (g3b: the fused
// classic CUDA WMMA step) and G3bc (g3bc: the WMMA product with the update kernels of the
// engine), in the CUDA builds only.
//
//   sbmc_run (--instance FILE | --dense N --instance-seed S | --sparse N --density P
//              --instance-seed S) --algo dsb|bsb|sa --replicas R [--spmm-alg auto|alg1|alg2|alg3]
//            [--steps M --dt auto|X [--dt-factor F] | --sweeps S --beta0 X --beta1 X]
//            [--name NAME] [--variant c0|c1|c2|c4|g1|g2|g3|g3c|g3b|g3bc|g4|g5|g6-P|o1|g8|g9]
//            [--threads T] [--a0 X] [--sa-warps auto|1|2|4|8]
//            [--c0 auto|lambda|X] [--eval-every K] [--device D] [--no-telemetry] [--cuda-graph]
//            [--lt-candidates K] [--gpu-check device|host] [--bit-encoding auto|1|2]
//            [--bmma-config auto|NAME]
//            [--bit-config auto|warp_rows|tile_small|tile_large]
//            [--wmma-config auto|NAME] [--tile-config auto|NAME]
//            [--seed S] [--reps K] [--warmup K] [--target best-known|none|INTEGER]
//            [--best-known FILE] [--out FILE] [--replica-out FILE] [--notes TEXT] [--tag TEXT]
//            [--affinity p1|p|e|all]
//   sbmc_run --print-topology [--affinity p1|p|e|all]
//   sbmc_run --version
//
// G9 uses one-bit BMMA and reports bmma_b1 and the selected tile on stderr.
// G8 runs SA on CUDA with --sa-warps auto|1|2|4|8 and reports its layout per call.
// O1 streams INT8 panels for dSB. Only o1 accepts --panel-bytes, --stream-buffers and
// --resident-bytes. Each call prints the product report followed by a stream report.
// --steps and --dt are required with dsb and bsb. CPU variants c0 and c1 support both.
// GPU variants g1, g2, g3, g3c, g3b, g3bc, g4, g5 and g9 require dsb.
// G6 variants g6-fp32, g6-tf32, g6-fp16 and g6-bf16 require bsb. They support --eval-every,
// --lt-candidates and all common GPU options and print the generic product report.
// --sweeps, --beta0 and --beta1 with sa, which takes the variants c0, c2 and g8 where --steps,
// --dt, --c0, --a0 and --eval-every are not used. --threads applies to c1, c2, c4 and GPUs.
// --replica-out needs --out and another file (compared with std::filesystem::weakly_canonical).
// For SB, --dt auto sets dt = F * 1.25 * sqrt(2 / (1 - lambda_min / lambda_max)), with
// F = --dt-factor (default 1, allowed only with --dt auto); otherwise dt is a finite number > 0.
// For SB, --c0 auto sets c0 = 1 / (2 sigma sqrt(n)) (auto_c0); --c0 lambda, 1 / lambda_max; or
// a finite number > 0.
// lambda_min and lambda_max come from estimate_spectrum with kSpectrumIterations steps, run once
// per invocation and only for --dt auto or --c0 lambda.
//
// Windows (phase 07, part 4): --affinity applies the process mask of the class rules of
// apps/cpu_topology.hpp (p1: one logical processor per P core; p: the P cores; e: the E cores;
// all) with SetProcessAffinityMask, right after the command line is read and before any call of
// OpenMP, so that the threads of the solver run free inside the mask; e on a processor with one
// efficiency class is an error of the command line. --print-topology writes the logical
// processors (index, core, class), the classes, the masks of the four rules, the effective mask
// and omp_get_num_procs, omp_get_max_threads and omp_get_proc_bind, after --affinity when given,
// and exits with 0. On the other platforms both options are errors of the command line (exit
// status 2). --version writes "sbmc_run git_hash=<hash> dirty=<0|1|-1> compiler=<compiler>
// build_type=<type>" and exits with 0.
//
// Run: at startup, before any run, the environment of the process is read once: the logical
// processors allowed to it (the Cpus_allowed_list line of /proc/self/status, column cpu_affinity;
// on Windows the cpulist of the process mask, and the column cpu_classes, the efficiency classes
// of its processors) and the variables OMP_PLACES and OMP_PROC_BIND (columns omp_places and
// omp_proc_bind; empty when missing); host and os (on Windows the computer name and "Windows
// <major>.<minor>.<build>"). Then the instance is read and, with --dt auto or --c0 lambda, the
// spectrum of J is estimated (t_setup_ms: both). The target is resolved (with --target
// best-known the row of the table must have the n and m of the instance); --warmup runs with first
// replica 0 are not recorded; then repetition k = 0 .. reps - 1 runs the solver with first_replica
// = k*R and the same seed, so different global replicas and different initial conditions
// (decision B7), appends one row to --out and, with --replica-out, R rows to the replica file, and
// prints one line "rep <k>: ..." on stdout. The solver is run_sb_sequential (dsb or bsb, c0),
// run_sb_openmp with T threads (dsb or bsb, c1; T = 0, the default, is the default number of
// OpenMP threads), run_sa_sequential (sa, c0) or run_sa_openmp with T threads (sa, c2).
// G1 (dSB only, CUDA build) uses cuBLAS FP32; G2 uses cuBLASLt INT8; G4 the bit product (XOR, AND
// and popcount, run_sb_gpu_bits); G3 and its variant (c) run_sb_gpu_tile with tile_fused true
// (g3) or false (g3c). G3b and G3bc use run_sb_gpu_wmma with the fused or separate update.
// --threads sets the host check team. --gpu-check device (default)
// checks all energies on the GPU and up to three cuts on the host; host checks all cuts on the
// host. All GPU variants accept --device, --no-telemetry, --threads and --gpu-check.
// --wmma-config selects auto or an entry of kSbWmmaConfigs for G3b and G3bc.
// --lt-candidates is for G2 and G6.
// --tile-config is G3 and G3c only: the tile shape, auto (chosen by a
// measurement in the preparation) or one of the names of kSbTileConfigs (src/gpu/sb_tile.hpp),
// forced; in a CUDA build without the Tile kernels (the t4 presets) run_sb_gpu_tile rejects every
// run with its precondition (h0), an error of the solver (exit status 1). --bit-encoding and
// --bit-config are G4 only: the encoding of J,
// auto (one bit when every off-diagonal coupling is +-1, otherwise two bits), 1 or 2; the
// configuration of the field, auto (chosen by a measurement in the preparation) or one of
// warp_rows (R <= 32 only), tile_small and tile_large, forced. An encoding the instance does not
// allow (1 on a graph that is not complete) is an error of the solver (exit status 1).
// G3b and G3bc report wmma_fused and wmma_int8 with the WMMA shape index and name.
// G7: --cuda-graph captures the entire run once per call, including warm-ups. It adds
// "sbmc_run: graph call=<k> nodes=<n> graph_ms=<t>" to stderr after any product line.
// All GPU variants populate the GPU columns. After every call of the solver, warm-ups
// included, G2 writes on stderr "sbmc_run: g2 call=<k> replicas=<R> candidates=<c> chosen=<i>
// tuning_ms=<t> algorithm=<text>", G4 "sbmc_run: g4 call=<k> replicas=<R> product=<popc_b1|popc_b2>
// candidates=<c> chosen=<i> tuning_ms=<t> algorithm=<name>" and G3 and G3c "sbmc_run: <g3|g3c>
// call=<k> replicas=<R> product=<tile_fused|tile_int8> candidates=<c> chosen=<i> tuning_ms=<t>
// algorithm=<name>" (k from 1 in the order of the calls; for G4 chosen is the index of the
// configuration in the table warp_rows, tile_small, tile_large, for G3 and G3c the index of the
// tile shape in kSbTileConfigs, and candidates the configurations or shapes measured, 1 when
// forced). GPU telemetry covers the solver run phase, with the sampler tail outside measured
// times.
// t_solve_ms is the duration of the call of the solver measured by sbmc_run; t_prep_ms, t_run_ms
// and t_check_ms are the three phases measured inside it (sbmc/solve_times.hpp: preparation, run,
// final check), whose sum is at most t_solve_ms; t_step_us is t_run_ms per step or sweep. The
// column threads is the team of the solver (1 for c0); dt_rule (auto or value) and c0_rule (sigma,
// lambda or value) say how dt and c0 of SB were chosen; lambda_min and lambda_max are the extremes
// of the estimate, empty without it; run_tag is the text of --tag.
//
// Exit status: 0 on success; 1 for errors of the library (preconditions such as --replicas 0),
// of reading or writing (an --out with another header than that of results schema 2 included),
// for an instance that is not in the best-known table or that has another n or m than its row,
// when the paths of --out and --replica-out cannot be compared, when OMP_PLACES or OMP_PROC_BIND
// contains a line break, and when dt or c0 cannot be derived from the spectrum (J = 0: before any
// run, no row written), and on Windows when the processors or the mask cannot be read or set; 2
// for errors of the command line, with a message on stderr.
#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <ctime>
#include <cwctype>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <variant>
#include <vector>

#include <CLI11/CLI11.hpp>

#include <sbmc/build_info.hpp>
#include <sbmc/error.hpp>
#include <sbmc/instance.hpp>
#include <sbmc/results.hpp>
#include <sbmc/rudy.hpp>
#include <sbmc/sa.hpp>
#include <sbmc/sa_openmp.hpp>
#include <sbmc/sa_sequential.hpp>
#include <sbmc/sb.hpp>
#include <sbmc/sb_openmp.hpp>
#include <sbmc/sb_sequential.hpp>
#include <sbmc/solve_times.hpp>
#include <sbmc/sparse.hpp>
#include <sbmc/spectrum.hpp>

#if SBMC_WITH_GPU
#include <thread>

#include <sbmc/gpu_info.hpp>
#include <sbmc/sa_gpu.hpp>
#include <sbmc/sb_gpu.hpp>

#include "gpu/gpu_sampler.hpp"
#include "gpu/sb_bits.hpp"
#include "gpu/sb_bmma.hpp"
#include "gpu/sb_tile.hpp"
#include "gpu/sb_wmma.hpp"
#endif

#ifdef _WIN32
#include "win_platform.hpp"
#endif

namespace {

constexpr int kExitOk = 0;
constexpr int kExitError = 1;
constexpr int kExitUsage = 2;

// Values of the command line, as given.
struct Options {
  std::string instance_file;
  std::int64_t sparse_n = 0;
  std::string density;
  std::uint64_t threshold = 0;
  std::string spmm_alg = "auto";
  std::int64_t dense_n = 0;
  std::uint64_t instance_seed = 0;
  std::string name;
  std::string algo;
  int replicas = 0;
  int steps = 0;   // dsb and bsb
  std::string dt;  // auto or a number
  std::string dt_factor = "1";
  int sweeps = 0;     // sa
  std::string beta0;  // sa
  std::string beta1;  // sa
  std::string variant = "c0";
  int threads = 0;  // c1, c2, c4 and GPU variants
  int device = 0;
  int lt_candidates = 8;
  std::string sa_warps = "auto";
  std::string gpu_check = "device";
  std::string bit_encoding = "auto";  // g4: auto, 1 or 2
  std::string bmma_config = "auto";
  std::string bit_config = "auto";   // g4: auto or a name of kBitConfigs
  std::string wmma_config = "auto";  // g3b and g3bc: auto or a name of kSbWmmaConfigs
  std::string tile_config = "auto";  // g3 and g3c: auto or a name of kSbTileConfigs
  bool no_telemetry = false;
  bool cuda_graph = false;
  std::int64_t panel_bytes = 268435456;
  int stream_buffers = 2;
  std::string resident = "auto";
  std::int64_t resident_bytes = -1;
  std::string a0 = "1";
  std::string c0 = "auto";
  int eval_every = 0;
  std::uint64_t seed = 0;
  int reps = 1;
  int warmup = 1;
  std::string target = "none";
  std::string best_known = "data/best_known.csv";
  std::string out;
  std::string replica_out;
  std::string notes;
  std::string tag;
  std::string affinity;         // Windows only
  bool print_topology = false;  // Windows only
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

// The field configurations of G4, in the order of kSbBitsConfigs (src/gpu/sb_bits.hpp, checked
// below in the CUDA builds): --bit-config NAME forces the configuration with the index of NAME.
// warp_rows takes at most kWarpRowsMaxReplicas replicas.
constexpr std::array<std::string_view, 3> kBitConfigs = {"warp_rows", "tile_small", "tile_large"};
constexpr int kWarpRowsMaxReplicas = 32;

#if SBMC_WITH_GPU
static_assert(std::string_view(sbmc::gpu::kSbBitsConfigs[0].name) == kBitConfigs[0] &&
                  std::string_view(sbmc::gpu::kSbBitsConfigs[1].name) == kBitConfigs[1] &&
                  std::string_view(sbmc::gpu::kSbBitsConfigs[2].name) == kBitConfigs[2] &&
                  sbmc::gpu::kSbBitsConfigs[0].max_replicas == kWarpRowsMaxReplicas,
              "kBitConfigs must follow kSbBitsConfigs of src/gpu/sb_bits.hpp");

// --bit-config: -1 for auto, otherwise the index of the name in kSbBitsConfigs.
int bit_config_index(std::string_view name) {
  for (std::size_t k = 0; k < kBitConfigs.size(); ++k) {
    if (kBitConfigs[k] == name) {
      return static_cast<int>(k);
    }
  }
  return -1;
}

sbmc::gpu::SbBitEncoding bit_encoding_of(std::string_view text) {
  return text == "1"   ? sbmc::gpu::SbBitEncoding::one_bit
         : text == "2" ? sbmc::gpu::SbBitEncoding::two_bit
                       : sbmc::gpu::SbBitEncoding::automatic;
}

// --tile-config: -1 for auto, otherwise the index of the name in kSbTileConfigs.
int tile_config_index(std::string_view name) {
  for (int k = 0; k < sbmc::gpu::kSbTileConfigCount; ++k) {
    if (name == sbmc::gpu::kSbTileConfigs[k].name) {
      return k;
    }
  }
  return -1;
}
#endif

#if SBMC_WITH_GPU
// The values of --tile-config in the CUDA builds: auto and the names of the tile shapes, read
// from kSbTileConfigs. Without CUDA the value is not checked: g3 and g3c are then errors of the
// command line, as --tile-config with any other variant.
std::vector<std::string> tile_config_values() {
  std::vector<std::string> values{"auto"};
  for (const sbmc::gpu::SbTileConfig& config : sbmc::gpu::kSbTileConfigs) {
    values.emplace_back(config.name);
  }
  return values;
}
#endif

#if SBMC_WITH_GPU
// --wmma-config: -1 for auto, otherwise the index of the name in kSbWmmaConfigs.
int wmma_config_index(std::string_view name) {
  for (int k = 0; k < sbmc::gpu::kSbWmmaConfigCount; ++k) {
    if (name == sbmc::gpu::kSbWmmaConfigs[k].name) {
      return k;
    }
  }
  return -1;
}
#endif

#if SBMC_WITH_GPU
// The values of --wmma-config in the CUDA builds: auto and the names of the tile shapes, read
// from kSbWmmaConfigs. Without CUDA the value is not checked: g3b and g3bc are then errors of the
// command line, as --wmma-config with any other variant.
std::vector<std::string> wmma_config_values() {
  std::vector<std::string> values{"auto"};
  for (const sbmc::gpu::SbWmmaConfig& config : sbmc::gpu::kSbWmmaConfigs) {
    values.emplace_back(config.name);
  }
  return values;
}
#endif

// The variants on the GPU (CUDA builds only).
bool gpu_variant_of(std::string_view variant) {
  return variant == "g1" || variant == "g2" || variant == "g3" || variant == "g3c" ||
         variant == "g3b" || variant == "g3bc" || variant == "g4" || variant == "g5" ||
         variant == "g9" || variant == "o1" || variant == "g8" || variant.starts_with("g6-");
}

bool has_line_break(std::string_view text) {
  return text.find_first_of("\n\r") != std::string_view::npos;
}

// CLI11 converts integers with strtoll and strtoull in base 0 ("010" is octal, "0x10"
// hexadecimal) and also accepts digit separators and "true": the integer options of sbmc_run take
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

#ifndef _WIN32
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
#endif  // !_WIN32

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
    throw sbmc::Error("sbmc_run: internal error: no column '" + std::string(column) +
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

#ifndef _WIN32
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
#else
using sbmc_win::process_environment;
#endif  // !_WIN32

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

// What a call of the solver gives to the rows: per replica best_cut, best_step (best_sweep of SA)
// and final_cut; the team of the solver; the c0 actually used (SB only); t_solve_ms; the times
// measured inside the solver.
struct ReplicaOutcome {
  std::int64_t best_cut = 0;
  std::int64_t best_step = 0;
  std::int64_t final_cut = 0;
};

struct SolveOutcome {
  std::vector<ReplicaOutcome> replicas;
  int threads = 1;
  std::string c0;
  double t_solve_ms = 0.0;
  sbmc::SolveTimes times;
#if SBMC_WITH_GPU
  sbmc::gpu::SteadyTime start{};
#endif
};

#if SBMC_WITH_GPU
// Same encoding and precision as sbmc_bench.
std::string cuda_version(int encoded) {
  return std::to_string(encoded / 1000) + "." + std::to_string((encoded % 1000) / 10);
}

std::string telemetry_number(const std::optional<double>& value) {
  if (!value || !std::isfinite(*value) || *value <= 0.0) {
    return {};
  }
  std::array<char, 64> text{};
  const auto [end, error] =
      std::to_chars(text.data(), text.data() + text.size(), *value, std::chars_format::general, 7);
  return error == std::errc{} ? std::string(text.data(), end) : std::string();
}
#endif

int run(const Options& options, bool dense) {
  const bool sa = options.algo == "sa";

#if SBMC_WITH_GPU
  std::optional<sbmc::DeviceInfo> gpu_info;
  if (gpu_variant_of(options.variant)) {
    const int count = sbmc::gpu_device_count();
    if (count == 0) {
      throw sbmc::InvalidArgument("no CUDA device (or no usable driver)");
    }
    if (options.device >= count) {
      throw sbmc::InvalidArgument("--device " + std::to_string(options.device) +
                                  " is outside the CUDA device count " + std::to_string(count));
    }
    gpu_info = sbmc::gpu_device_info(options.device);
  }
  std::optional<sbmc::gpu::GpuSampler> sampler;
#endif

  // 0. The environment of the process, read once at startup, before any run.
  const auto environment = process_environment();
  const std::string omp_places = environment_variable("OMP_PLACES");
  const std::string omp_proc_bind = environment_variable("OMP_PROC_BIND");

  // 1. Instance; t_setup_ms is the time of this phase.
  const auto setup_start = std::chrono::steady_clock::now();
  sbmc::Instance instance;
  std::int64_t nnz = 0;
  if (dense) {
    instance = sbmc::DenseSpinGlass{options.dense_n, options.instance_seed};
  } else {
    sbmc::Graph graph =
        options.sparse_n > 0
            ? sbmc::diluted_spin_glass(options.sparse_n, options.instance_seed, options.threshold)
            : sbmc::read_rudy(options.instance_file);
    nnz = static_cast<std::int64_t>(graph.edges.size());
    instance = std::move(graph);
  }
  const std::int64_t n = sbmc::num_spins(instance);  // checks n of a DenseSpinGlass
  if (dense) {
    nnz = n * (n - 1) / 2;
  }
  // The spectrum of J, once, only when dt or c0 is derived from it; with J = 0 spectral_dt and
  // spectral_c0 throw InvalidArgument here, before any run.
  std::optional<sbmc::SpectrumEstimate> spectrum;
  std::optional<float> spectral_dt;
  std::optional<float> spectral_c0;
  if (!sa && (options.dt == "auto" || options.c0 == "lambda")) {
    spectrum = sbmc::estimate_spectrum(instance, sbmc::kSpectrumIterations);
    if (options.dt == "auto") {
      spectral_dt = sbmc::spectral_dt(*spectrum, *to_double(options.dt_factor));
    }
    if (options.c0 == "lambda") {
      spectral_c0 = sbmc::spectral_c0(*spectrum);
    }
  }
  const double t_setup_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - setup_start)
          .count();

  std::string name = options.name;
  if (name.empty() && options.sparse_n > 0) {
    name = "sparse_n" + std::to_string(n) + "_p" + options.density + "_s" +
           std::to_string(options.instance_seed);
  }
  if (name.empty()) {
    name = dense ? "dense_n" + std::to_string(options.dense_n) + "_s" +
                       std::to_string(options.instance_seed)
                 : std::filesystem::path(options.instance_file).stem().string();
  }

  // 2. Target.
  Target target;
  if (options.target == "best-known") {
    const std::vector<sbmc::BestKnownEntry> table = sbmc::read_best_known(options.best_known);
    const sbmc::BestKnownEntry* const entry = sbmc::find_best_known(table, name);
    if (entry == nullptr) {
      throw sbmc::Error("--target best-known: instance '" + name + "' is not in " +
                        options.best_known + " (choose the row with --name)");
    }
    if (entry->n != n || entry->m != nnz) {
      throw sbmc::Error("--target best-known: " + name + " in " + options.best_known + " has n " +
                        std::to_string(entry->n) + " and m " + std::to_string(entry->m) +
                        ", the instance has n " + std::to_string(n) + " and " +
                        std::to_string(nnz) + " edges");
    }
    target = {entry->best_known, "best_known"};
  } else if (options.target != "none") {
    target = {to_int64(options.target), "user"};
  }

  // The checks that need no run.
  if (!options.out.empty()) {
    check_output_file(options.out, "--out", sbmc::results_columns(), "results schema 2");
  }
  if (!options.replica_out.empty()) {
    check_output_file(options.replica_out, "--replica-out", sbmc::replica_columns(),
                      "the replica file (schema 1)");
  }
  if (static_cast<std::int64_t>(options.reps) * options.replicas > (std::int64_t{1} << 32)) {
    throw sbmc::InvalidArgument("--reps " + std::to_string(options.reps) + " with --replicas " +
                                std::to_string(options.replicas) +
                                " needs global replicas beyond 2^32");
  }

  // Parameters of the solver: SB (dsb, bsb) or SA.
  sbmc::SbParams sb_params;
  sbmc::SaParams sa_params;
  if (sa) {
    sa_params.replicas = options.replicas;
    sa_params.sweeps = options.sweeps;
    sa_params.beta0 = *to_double(options.beta0);
    sa_params.beta1 = *to_double(options.beta1);
    sa_params.seed = options.seed;
  } else {
    sb_params.algorithm =
        options.algo == "dsb" ? sbmc::SbAlgorithm::discrete : sbmc::SbAlgorithm::ballistic;
    sb_params.replicas = options.replicas;
    sb_params.steps = options.steps;
    sb_params.dt = spectral_dt ? *spectral_dt : *to_float(options.dt);
    sb_params.a0 = *to_float(options.a0);
    if (options.c0 == "auto") {
      sb_params.c0 = 0.0f;  // automatic in the library: auto_c0, the rule sigma
    } else {
      sb_params.c0 = spectral_c0 ? *spectral_c0 : *to_float(options.c0);
    }
    sb_params.eval_every = options.eval_every;
    sb_params.seed = options.seed;
  }
  const int steps = sa ? options.sweeps : options.steps;  // the column steps: M or S

  // The solver of the algorithm and of the variant; t_solve_ms is the duration of its call.
#if SBMC_WITH_GPU
  std::int64_t gpu_calls = 0;  // calls reported on stderr, including warm-ups
#endif
  const auto solve = [&](std::int64_t first_replica) {
    SolveOutcome outcome;
    if (sa) {
      sa_params.first_replica = first_replica;
      const auto start = std::chrono::steady_clock::now();
#if SBMC_WITH_GPU
      sbmc::gpu::SaGpuReport report;
      outcome.start = start;
#endif
      const sbmc::SaResult result = [&] {
#if SBMC_WITH_GPU
        if (options.variant == "g8") {
          const int warps = options.sa_warps == "auto" ? -1 : options.sa_warps.front() - '0';
          return sbmc::gpu::run_sa_gpu(instance, sa_params,
                                       {options.device, options.threads, false, warps, &report});
        }
#endif
        return options.variant == "c2" ? sbmc::run_sa_openmp(instance, sa_params, options.threads)
                                       : sbmc::run_sa_sequential(instance, sa_params);
      }();
      outcome.t_solve_ms =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
              .count();
#if SBMC_WITH_GPU
      if (options.variant == "g8") {
        std::cerr << "sbmc_run: g8 call=" << ++gpu_calls << " replicas=" << options.replicas
                  << " layout=" << report.layout << " warps=" << report.warps
                  << " acc_bits=" << report.acc_bits << " table_bytes=" << report.table_bytes
                  << " shared_bytes=" << report.shared_bytes
                  << " device_bytes=" << report.device_bytes << '\n';
      }
#endif
      outcome.threads = result.threads;  // 1 for C0
      outcome.times = result.times;
      for (const sbmc::SaReplicaResult& r : result.per_replica) {
        outcome.replicas.push_back({r.best_cut, r.best_sweep, r.final_cut});
      }
    } else {
      sb_params.first_replica = first_replica;
#if SBMC_WITH_GPU
      sbmc::gpu::SbGpuReport report;
      const auto check =
          options.gpu_check == "host" ? sbmc::gpu::SbGpuCheck::host : sbmc::gpu::SbGpuCheck::device;
#endif
      const auto start = std::chrono::steady_clock::now();
#if SBMC_WITH_GPU
      outcome.start = start;
#endif
      const sbmc::SbResult result = [&] {
#if SBMC_WITH_GPU
        sbmc::gpu::SbGpuOptions opt{options.device, options.threads, false, 8, &report, check};
        opt.cuda_graph = options.cuda_graph;
        if (options.variant == "g3" || options.variant == "g3c") {
          opt.tile_fused = options.variant == "g3";
          opt.tile_config = tile_config_index(options.tile_config);
          return sbmc::gpu::run_sb_gpu_tile(instance, sb_params, opt);
        }
        if (options.variant == "g3b" || options.variant == "g3bc") {
          opt.wmma_fused = options.variant == "g3b";
          opt.wmma_config = wmma_config_index(options.wmma_config);
          return sbmc::gpu::run_sb_gpu_wmma(instance, sb_params, opt);
        }
        if (options.variant.starts_with("g6-")) {
          using sbmc::gpu::SbPrecision;
          opt.lt_candidates = options.lt_candidates;
          opt.precision = options.variant == "g6-tf32"   ? SbPrecision::tf32
                          : options.variant == "g6-fp16" ? SbPrecision::fp16
                          : options.variant == "g6-bf16" ? SbPrecision::bf16
                                                         : SbPrecision::fp32;
          return sbmc::gpu::run_sb_gpu_ballistic(instance, sb_params, opt);
        }
        if (options.variant == "g5") {
          opt.spmm_alg = options.spmm_alg == "auto" ? -1 : options.spmm_alg.back() - '1';
          return sbmc::gpu::run_sb_gpu_sparse(instance, sb_params, opt);
        }
        if (options.variant == "g9") {
          for (int k = 0; k < sbmc::gpu::kSbBmmaConfigCount; ++k) {
            if (options.bmma_config == sbmc::gpu::kSbBmmaConfigs[k].name) {
              opt.bmma_config = k;
            }
          }
          return sbmc::gpu::run_sb_gpu_bmma(instance, sb_params, opt);
        }
        if (options.variant == "g4") {
          opt.bit_encoding = bit_encoding_of(options.bit_encoding);
          opt.bit_config = bit_config_index(options.bit_config);
          return sbmc::gpu::run_sb_gpu_bits(instance, sb_params, opt);
        }
        if (options.variant == "o1") {
          opt.lt_candidates = options.lt_candidates;
          opt.stream_panel_bytes = options.panel_bytes;
          opt.stream_buffers = options.stream_buffers;
          opt.stream_resident_bytes = options.resident_bytes;
          return sbmc::gpu::run_sb_gpu_stream(instance, sb_params, opt);
        }
        if (options.variant == "g2") {
          opt.lt_candidates = options.lt_candidates;
          return sbmc::gpu::run_sb_gpu_int8(instance, sb_params, opt);
        }
        if (options.variant == "g1") {
          opt.report = options.cuda_graph ? &report : nullptr;
          return sbmc::gpu::run_sb_gpu_fp32(instance, sb_params, opt);
        }
#endif
        if (options.variant == "c4") {
          return sbmc::run_sb_vnni(instance, sb_params, options.threads);
        }
        return options.variant == "c1" ? sbmc::run_sb_openmp(instance, sb_params, options.threads)
                                       : sbmc::run_sb_sequential(instance, sb_params);
      }();
      outcome.t_solve_ms =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
              .count();
      outcome.threads = result.threads;  // 1 for C0
      outcome.times = result.times;
#if SBMC_WITH_GPU
      if (options.variant == "g2") {
        std::cerr << "sbmc_run: g2 call=" << ++gpu_calls << " replicas=" << options.replicas
                  << " candidates=" << report.candidates << " chosen=" << report.chosen
                  << " tuning_ms=" << fixed3(report.tuning_ms) << " algorithm=" << report.algorithm
                  << '\n';
      }
      if (gpu_variant_of(options.variant) && options.variant != "g1" && options.variant != "g2") {
        std::cerr << "sbmc_run: " << options.variant << " call=" << ++gpu_calls
                  << " replicas=" << options.replicas << " product=" << report.product
                  << " candidates=" << report.candidates << " chosen=" << report.chosen
                  << " tuning_ms=" << fixed3(report.tuning_ms) << " algorithm=" << report.algorithm
                  << '\n';
      }
      if (options.variant == "o1") {
        std::cerr << "sbmc_run: stream call=" << gpu_calls << " panels=" << report.stream_panels
                  << " panel_rows=" << report.stream_panel_rows
                  << " resident_panels=" << report.stream_resident_panels
                  << " buffers=" << report.stream_buffers
                  << " pinned_bytes=" << report.stream_pinned_bytes
                  << " copy_ms=" << fixed3(report.stream_copy_ms)
                  << " panel_ms=" << fixed3(report.stream_panel_ms) << '\n';
      }
      if (options.cuda_graph) {
        if (options.variant == "g1") {
          ++gpu_calls;
        }
        std::cerr << "sbmc_run: graph call=" << gpu_calls << " nodes=" << report.graph_nodes
                  << " graph_ms=" << fixed3(report.graph_ms) << '\n';
      }
#endif
      outcome.c0 = shortest(result.c0);
      for (const sbmc::SbReplicaResult& r : result.per_replica) {
        outcome.replicas.push_back({r.best_cut, r.best_step, r.final_cut});
      }
    }
    return outcome;
  };

#if SBMC_WITH_GPU
  if (gpu_info && !options.no_telemetry) {
    sampler.emplace(sbmc::gpu::GpuSampler::Options{options.device, 100, "sbmc_run: "});
  }
#endif

  // 3. Warm-up runs, not recorded.
  for (int w = 0; w < options.warmup; ++w) {
    static_cast<void>(solve(0));
  }

  // Columns that do not change between repetitions.
  const std::string dirty =
      sbmc::build_info::dirty < 0 ? std::string() : std::to_string(sbmc::build_info::dirty);

  // 4. Recorded repetitions.
  for (int k = 0; k < options.reps; ++k) {
    const std::int64_t first_replica = static_cast<std::int64_t>(k) * options.replicas;
    const std::string timestamp = utc_timestamp(std::chrono::system_clock::now());
    const SolveOutcome outcome = solve(first_replica);
    const double t_solve_ms = outcome.t_solve_ms;
    const std::string t_run_ms = fixed3(outcome.times.run_ms);
    const std::string t_check_ms = fixed3(outcome.times.check_ms);

    std::int64_t best_cut = std::numeric_limits<std::int64_t>::min();
    std::int64_t sum = 0;
    std::int64_t successes = 0;
    for (const ReplicaOutcome& replica : outcome.replicas) {
      best_cut = std::max(best_cut, replica.best_cut);
      if ((replica.best_cut > 0 &&
           sum > std::numeric_limits<std::int64_t>::max() - replica.best_cut) ||
          (replica.best_cut < 0 &&
           sum < std::numeric_limits<std::int64_t>::min() - replica.best_cut)) {
        throw sbmc::Error("sbmc_run: the sum of the cuts overflows int64");
      }
      sum += replica.best_cut;
      if (target.value && replica.best_cut >= *target.value) {
        ++successes;
      }
    }
    const std::string mean_cut =
        fixed3(static_cast<double>(sum) / static_cast<double>(options.replicas));

    ResultsRow row;
    row.set("schema_version", std::to_string(sbmc::kResultsSchemaVersion));
    row.set("timestamp", timestamp);
    row.set("git_hash", std::string(sbmc::build_info::git_hash));
    row.set("dirty", dirty);
    row.set("host", environment.host);
    row.set("os", environment.os);
#if SBMC_WITH_GPU
    if (gpu_info) {
      row.set("gpu", gpu_info->name);
      row.set("driver", cuda_version(gpu_info->driver_version));
      row.set("cuda", cuda_version(gpu_info->runtime_version));
      const int version = gpu_info->cublas_version;
      row.set("cublas", std::to_string(version / 10000) + "." +
                            std::to_string((version / 100) % 100) + "." +
                            std::to_string(version % 100));
      if (sampler) {
        using Duration = std::chrono::steady_clock::duration;
        using Milliseconds = std::chrono::duration<double, std::milli>;
        const auto first = outcome.start + std::chrono::duration_cast<Duration>(
                                               Milliseconds(outcome.times.prep_ms));
        const auto last =
            first + std::chrono::duration_cast<Duration>(Milliseconds(outcome.times.run_ms));
        std::this_thread::sleep_until(last + sbmc::gpu::GpuSampler::kWindowTail);
        const auto window = sampler->window(first, last);
        row.set("sm_clock_avg_mhz", telemetry_number(window.sm_clock_avg_mhz));
        row.set("temp_max_c", telemetry_number(window.temp_max_c));
        row.set("power_avg_w", telemetry_number(window.power_avg_w));
      }
    }
#endif
    row.set("compiler", std::string(sbmc::build_info::compiler));
    row.set("algo", options.algo);
    row.set("variant", options.variant);
    row.set("instance", name);
    row.set("n", std::to_string(n));
    row.set("nnz", std::to_string(nnz));
    row.set("replicas", std::to_string(options.replicas));
    row.set("steps", std::to_string(steps));
    if (sa) {
      row.set("beta0", shortest(sa_params.beta0));
      row.set("beta1", shortest(sa_params.beta1));
    } else {
      row.set("dt", shortest(sb_params.dt));
      row.set("c0", outcome.c0);
    }
    row.set("seed", std::to_string(options.seed));
    row.set("rep", std::to_string(k));
    row.set("t_setup_ms", fixed3(t_setup_ms));
    row.set("t_solve_ms", fixed3(t_solve_ms));
    row.set("t_step_us", fixed3(outcome.times.run_ms * 1000.0 / static_cast<double>(steps)));
    row.set("best_cut", std::to_string(best_cut));
    row.set("mean_cut", mean_cut);
    if (target.value) {
      row.set("n_success", std::to_string(successes));
      row.set("p_s",
              shortest(static_cast<double>(successes) / static_cast<double>(options.replicas)));
      row.set("target", std::to_string(*target.value));
    }
    row.set("ranks", "1");
    if (!sa) {
      row.set("a0", shortest(sb_params.a0));
      row.set("eval_every", std::to_string(options.eval_every));
    }
    row.set("first_replica", std::to_string(first_replica));
    row.set("threads", std::to_string(outcome.threads));  // 1 for c0
    row.set("target_source", target.source);
    row.set("t_prep_ms", fixed3(outcome.times.prep_ms));
    row.set("t_run_ms", t_run_ms);
    row.set("t_check_ms", t_check_ms);
    if (!sa) {
      row.set("dt_rule", options.dt == "auto" ? "auto" : "value");
      row.set("c0_rule", options.c0 == "auto"     ? "sigma"
                         : options.c0 == "lambda" ? "lambda"
                                                  : "value");
    }
    if (spectrum) {
      row.set("lambda_min", shortest(spectrum->lambda_min));
      row.set("lambda_max", shortest(spectrum->lambda_max));
    }
    row.set("cpu_affinity", environment.cpu_affinity);
    row.set("cpu_classes", environment.cpu_classes);
    row.set("omp_places", omp_places);
    row.set("omp_proc_bind", omp_proc_bind);
    row.set("run_tag", options.tag);
    row.set("notes", options.notes);
    if (!options.out.empty()) {
      sbmc::append_results_row(options.out, row.values());
    }
    if (!options.replica_out.empty()) {
      std::vector<std::vector<std::string>> replica_rows;
      replica_rows.reserve(outcome.replicas.size());
      for (std::size_t r = 0; r < outcome.replicas.size(); ++r) {
        const ReplicaOutcome& replica = outcome.replicas[r];
        replica_rows.push_back({std::to_string(sbmc::kReplicaSchemaVersion), timestamp, name,
                                options.algo, options.variant, std::to_string(options.replicas),
                                std::to_string(steps), std::to_string(options.seed),
                                std::to_string(k),
                                std::to_string(first_replica + static_cast<std::int64_t>(r)),
                                std::to_string(replica.best_cut), std::to_string(replica.best_step),
                                std::to_string(replica.final_cut)});
      }
      sbmc::append_replica_rows(options.replica_out, replica_rows);
    }

    std::cout << "rep " << k << ": best_cut " << best_cut << " mean_cut " << mean_cut;
    if (target.value) {
      std::cout << " n_success " << successes << "/" << options.replicas;
    }
    std::cout << " t_solve_ms " << fixed3(t_solve_ms) << " t_run_ms " << t_run_ms << " t_check_ms "
              << t_check_ms << '\n'
              << std::flush;
  }
#if SBMC_WITH_GPU
  if (sampler) {
    sampler->stop();
  }
#endif
  return kExitOk;
}

// Whether --out and --replica-out name the same file ("x.csv", "./x.csv", an absolute path):
// the paths made absolute, then weakly_canonical (which leaves a relative path whose first element
// does not exist relative, hence absolute first). When either step fails (F07-R4e: with the
// libstdc++ of MinGW a UNC path such as \\wsl.localhost\<distro>\... does not resolve), the
// lexically normal forms of the absolute paths, or of the given ones when absolute fails too. On
// Windows the comparison ignores case. A failure to resolve is never an error by itself.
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

int usage_error(std::string_view message) {
  std::cerr << "sbmc_run: " << message << "\nRun with --help for more information.\n";
  return kExitUsage;
}

std::string version_text() {
  return "sbmc_run git_hash=" + std::string(sbmc::build_info::git_hash) +
         " dirty=" + std::to_string(sbmc::build_info::dirty) +
         " compiler=" + std::string(sbmc::build_info::compiler) +
         " build_type=" + std::string(sbmc::build_info::build_type);
}

// --affinity: the process mask, before any call of OpenMP (Windows only).
int apply_affinity(const std::string& affinity) {
#ifdef _WIN32
  try {
    sbmc_win::apply_affinity(affinity);
    return kExitOk;
  } catch (const std::invalid_argument& e) {
    return usage_error(e.what());
  } catch (const std::exception& e) {
    std::cerr << "sbmc_run: --affinity " << affinity << ": " << e.what() << '\n';
    return kExitError;
  }
#else
  static_cast<void>(affinity);
  return usage_error("--affinity is available only on Windows");
#endif
}

// --print-topology, after --affinity when given (Windows only).
int print_topology(const std::string& affinity) {
#ifdef _WIN32
  if (!affinity.empty()) {
    if (const int status = apply_affinity(affinity); status != kExitOk) {
      return status;
    }
  }
  try {
    sbmc_win::print_topology(std::cout);
    return kExitOk;
  } catch (const std::exception& e) {
    std::cerr << "sbmc_run: --print-topology: " << e.what() << '\n';
    return kExitError;
  }
#else
  static_cast<void>(affinity);
  return usage_error("--print-topology is available only on Windows");
#endif
}

}  // namespace

int main(int argc, char** argv) {
#ifdef _WIN32
  sbmc_win::init_stdout();
#endif
  Options options;
  CLI::App app{
      "Runs simulated bifurcation (dsb or bsb: the sequential reference C0, or C1 with OpenMP over "
      "blocks of replicas, or C4 with AVX-VNNI for dense dSB, or G1 with cuBLAS FP32, "
      "G2 with cuBLASLt INT8, G9 with one-bit BMMA or G4 with the bit "
      "product for dSB only, or G6 with cuBLASLt for bSB only) "
      "or simulated annealing (sa: the sequential reference C0, or C2 with OpenMP over blocks of "
      "replicas) on one instance, and "
      "writes one CSV row per repetition "
      "(results schema 2) and, with --replica-out, one row per replica (replica file, schema 1).",
      "sbmc_run"};
  app.failure_message([](const CLI::App* parser, const CLI::Error& e) {
    const std::string message = CLI::FailureMessage::simple(parser, e);
    return message.starts_with("sbmc_run: ") ? message : "sbmc_run: " + message;
  });
  app.footer(
      "dsb and bsb need --steps and --dt and take the variants c0 and c1; "
      "c4 requires dSB, dense INT8 J and AVX-VNNI; "
      "g1, g2, g3, g3c, g3b, g3bc, g4, g5 and g9 are CUDA dSB only; "
      "sa needs --sweeps, --beta0 and --beta1, takes the variants c0, c2 or g8, and takes neither "
      "--steps, --dt, --c0, "
      "--a0 nor --eval-every. Repetition k runs the solver with first_replica = k * R and the same "
      "--seed: different global replicas, hence different initial conditions. --threads only with "
      "--variant c1, c2, c4, g1, g2, g3, g3c, g3b, g3bc, g4, g5, g8, g9, o1 or g6-*; "
      "threads is the "
      "solver team "
      "(host check for the GPU variants, 1 for c0). "
      "--device and --no-telemetry apply to all GPU variants. G8 reports the layout on stderr "
      "and accepts --sa-warps for dense rows only (ignored for CSR). G8 excludes --gpu-check "
      "and --cuda-graph. "
      "g6-* is CUDA bsb only and reports the selected product and algorithm on stderr; "
      "--wmma-config is g3b and g3bc only; --lt-candidates is for g2, o1 and g6-*; "
      "--tile-config is g3 and g3c only (in a CUDA build without the Tile kernels both "
      "fail in the solver, exit status 1); --bmma-config is g9 only; "
      "--bit-encoding and --bit-config are g4 only "
      "(--bit-config warp_rows needs --replicas "
      "<= 32; --bit-encoding 1 needs every off-diagonal coupling +-1, otherwise the solver fails "
      "with exit status 1). "
      "--gpu-check device (default) checks all energies on GPU and up to three cuts on host; "
      "host checks all cuts on host. GPU columns are for "
      "the GPU variants; g2, g3, g3c, g3b, g3bc, g4, g5 and g9 report the chosen algorithm, "
      "tile shape or "
      "configuration on stderr after each call (\"sbmc_run: g2 call=...\", \"sbmc_run: g3 "
      "call=... product=...\", the same for g3c, g3b, g3bc, g4, g5 and g9). Telemetry covers "
      "t_run_ms with its sampling tail outside measured times. --replica-out "
      "(with --out, on another file) appends one row per replica of every repetition. --target "
      "best-known needs a row of the table with the n and m of the instance. Times: t_solve_ms is "
      "the duration of the call of the solver; t_prep_ms, t_run_ms and t_check_ms are its "
      "preparation, run and final check, measured inside it; t_step_us is t_run_ms per step or "
      "sweep. --tag fills the column run_tag; cpu_affinity, omp_places and omp_proc_bind record "
      "the allowed processors and OMP_PLACES and OMP_PROC_BIND at startup. --dt auto (dt = F * "
      "1.25 sqrt(2 / (1 - lambda_min / lambda_max)), F = --dt-factor) and --c0 lambda (c0 = 1 / "
      "lambda_max) estimate the spectrum of J once, with 100 Lanczos steps, after reading the "
      "instance (inside t_setup_ms), and fill lambda_min and lambda_max. Exit status: 0 success; "
      "1 error of the library, of reading or writing (an --out with another header than that of "
      "results schema 2 included), instance not in the best-known table or with another n or m, "
      "paths of --out and --replica-out that cannot be compared, OMP_PLACES or OMP_PROC_BIND with "
      "a line break, dt or c0 not defined by the spectrum (J = 0); 2 error of the command "
      "line.");

  const CLI::Validator decimal = decimal_integer();
  const CLI::Validator number = float_value();
  const CLI::Validator positive = finite_positive_double();
  const auto no_line_break = [](const std::string& value) -> std::string {
    return has_line_break(value) ? "line breaks are not allowed (one CSV row per line)"
                                 : std::string{};
  };

  CLI::Option* instance =
      app.add_option("--instance", options.instance_file, "Instance: rudy file (G-set format)")
          ->type_name("FILE");
  CLI::Option* dense =
      app.add_option("--dense", options.dense_n,
                     "Instance: DenseSpinGlass with N spins, J_ij = +-1 from --instance-seed")
          ->type_name("N")
          ->transform(decimal);
  CLI::Option* instance_seed =
      app.add_option("--instance-seed", options.instance_seed, "Seed of the couplings of --dense")
          ->type_name("S")
          ->transform(decimal);
  instance->excludes(dense);
  dense->needs(instance_seed);
  auto* sparse = app.add_option("--sparse", options.sparse_n, "Diluted spin glass with N spins")
                     ->transform(decimal)
                     ->check(CLI::Range(std::int64_t{1}, std::int64_t{INT32_MAX}));
  auto* density = app.add_option("--density", options.density, "Edge probability for --sparse");
  sparse->needs(instance_seed)->needs(density)->excludes(dense)->excludes(instance);
  density->needs(sparse);
  app.add_option("--name", options.name,
                 "Instance name in the CSV and in the best-known table (default: the file name "
                 "without folder and extension, or dense_n<N>_s<S>)")
      ->check([](const std::string& value) -> std::string {
        if (value.empty()) {
          return "the name cannot be empty";
        }
        return has_line_break(value) ? "line breaks are not allowed" : std::string{};
      });
  app.add_option("--algo", options.algo,
                 "Algorithm: dsb or bsb (simulated bifurcation), sa (simulated annealing)")
      ->required()
      ->check(CLI::IsMember({"dsb", "bsb", "sa"}));
  app.add_option("--replicas", options.replicas, "Replicas R per repetition")
      ->required()
      ->transform(decimal);
  CLI::Option* steps =
      app.add_option("--steps", options.steps, "dsb and bsb: steps M")->transform(decimal);
  CLI::Option* dt =
      app.add_option("--dt", options.dt,
                     "dsb and bsb: time step, auto (--dt-factor * 1.25 sqrt(2 / (1 - lambda_min / "
                     "lambda_max)), from the estimate of the spectrum of J) or a finite number > 0 "
                     "(no default: 1.25 suits random +-1 matrices and fails on graphs with "
                     "positive weights)")
          ->type_name("auto|X")
          ->check([](const std::string& value) -> std::string {
            if (value == "auto") {
              return {};
            }
            const std::optional<float> number = to_float(value);
            return number && std::isfinite(*number) && *number > 0.0f
                       ? std::string{}
                       : "expected auto or a finite number > 0, got '" + value + "'";
          });
  CLI::Option* dt_factor =
      app.add_option(
             "--dt-factor", options.dt_factor,
             "dsb and bsb with --dt auto: factor F of the automatic dt, a finite number > 0")
          ->capture_default_str()
          ->type_name("F")
          ->check(positive);
  CLI::Option* sweeps = app.add_option("--sweeps", options.sweeps, "sa: sweeps S")
                            ->type_name("S")
                            ->transform(decimal)
                            ->check(CLI::Range(1, std::numeric_limits<int>::max()));
  CLI::Option* beta0 =
      app.add_option("--beta0", options.beta0,
                     "sa: inverse temperature of the first sweep, a finite number > 0")
          ->check(positive);
  CLI::Option* beta1 =
      app.add_option("--beta1", options.beta1,
                     "sa: inverse temperature of the last sweep, finite and >= --beta0 "
                     "(geometric schedule in between)")
          ->check(positive);
  app.add_option("--variant", options.variant,
                 "Variant: c0: the sequential reference; c1: OpenMP over blocks of replicas (dsb "
                 "and bsb); c2: OpenMP over blocks of replicas (sa); g1: CUDA FP32 (dsb); "
                 "c4: OpenMP and AVX-VNNI (dense INT8 dsb); "
                 "g2: CUDA INT8 (dsb); g3: CUDA Tile, fused product and update (dsb); g3c: CUDA "
                 "Tile product with the update kernels of the engine (dsb); g4: CUDA bit product, "
                 "XOR and popcount (dsb); g9: CUDA one-bit BMMA (dsb); "
                 "g6-fp32, g6-tf32, g6-fp16, g6-bf16: "
                 "CUDA cuBLASLt (bsb); g8: CUDA SA; o1: streamed INT8 panels (dsb, no CUDA Graphs)")
      ->capture_default_str()
      ->check(CLI::IsMember({"c0", "c1", "c2", "c4", "g1", "g2", "g3", "g3c", "g3b", "g3bc", "g4",
                             "g5", "g6-fp32", "g6-tf32", "g6-fp16", "g6-bf16", "o1", "g8", "g9"}));
  auto* sa_warps = app.add_option("--sa-warps", options.sa_warps, "G8 dense block warps")
                       ->capture_default_str()
                       ->check(CLI::IsMember({"auto", "1", "2", "4", "8"}));
  CLI::Option* threads =
      app.add_option("--threads", options.threads,
                     "OpenMP threads of c1, c2, c4 or the GPU host check including G8 (0: the "
                     "default number of OpenMP threads; at most 1024)")
          ->capture_default_str()
          ->type_name("T")
          ->transform(decimal)
          ->check(CLI::Range(0, 1024));
  CLI::Option* device = app.add_option("--device", options.device, "CUDA device (GPU variants)")
                            ->capture_default_str()
                            ->type_name("D")
                            ->transform(decimal)
                            ->check(CLI::NonNegativeNumber);
  app.add_flag("--cuda-graph", options.cuda_graph,
               "Capture all steps and the final evaluation once per call (GPU only)");
  CLI::Option* no_telemetry =
      app.add_flag("--no-telemetry", options.no_telemetry, "Do not start nvidia-smi (GPU only)");
  CLI::Option* lt_candidates =
      app.add_option("--lt-candidates", options.lt_candidates,
                     "Candidates of the cuBLASLt heuristic timed in the preparation, "
                     "1 to 8 (g2, o1 and g6-*)")
          ->capture_default_str()
          ->type_name("K")
          ->transform(decimal);
  auto* panel = app.add_option("--panel-bytes", options.panel_bytes,
                               "O1 panel budget in bytes, 1 to 2^30 (minimum 128 rows)")
                    ->capture_default_str()
                    ->transform(decimal);
  auto* buffers =
      app.add_option("--stream-buffers", options.stream_buffers, "O1 staging buffers (2 or 3)")
          ->capture_default_str()
          ->transform(decimal);
  auto* resident = app.add_option("--resident-bytes", options.resident,
                                  "O1 device budget for J: auto, 0 or a positive byte count")
                       ->capture_default_str();
  CLI::Option* gpu_check =
      app.add_option("--gpu-check", options.gpu_check, "Final check mode (GPU only)")
          ->capture_default_str()
          ->check(CLI::IsMember({"device", "host"}));
  CLI::Option* bit_encoding =
      app.add_option("--bit-encoding", options.bit_encoding,
                     "g4 only: encoding of J, auto (1 when every off-diagonal coupling is +-1, "
                     "otherwise 2), 1 (one bit per coupling) or 2 (value and mask bits)")
          ->capture_default_str()
          ->check(CLI::IsMember({"auto", "1", "2"}));
  auto* bmma_config = app.add_option("--bmma-config", options.bmma_config,
                                     "g9 only: auto measures in prep, or force a named BMMA tile")
                          ->capture_default_str()
                          ->check(CLI::IsMember(
                              {"auto", "k128_64x32", "k128_128x64", "k256_64x32", "k256_128x64"}));
  CLI::Option* bit_config =
      app.add_option("--bit-config", options.bit_config,
                     "g4 only: configuration of the field, auto (chosen by a measurement in the "
                     "preparation) or forced: warp_rows (R <= 32), tile_small or tile_large")
          ->capture_default_str()
          ->check(CLI::IsMember(std::vector<std::string>{"auto", std::string(kBitConfigs[0]),
                                                         std::string(kBitConfigs[1]),
                                                         std::string(kBitConfigs[2])}));
  CLI::Option* tile_config =
      app.add_option("--tile-config", options.tile_config,
                     "g3 and g3c only: configuration of the CUDA Tile kernels (tile shape and "
                     "hints), auto (chosen by a measurement in the preparation) or forced: a "
                     "name of the CUDA build (kSbTileConfigs)")
          ->capture_default_str();
#if SBMC_WITH_GPU
  tile_config->check(CLI::IsMember(tile_config_values()));
#endif
  auto* spmm = app.add_option("--spmm-alg", options.spmm_alg, "g5 only: CSR SpMM algorithm")
                   ->check(CLI::IsMember({"auto", "alg1", "alg2", "alg3"}));
  CLI::Option* wmma_config =
      app.add_option("--wmma-config", options.wmma_config,
                     "g3b and g3bc only: auto or the name of a WMMA configuration")
          ->capture_default_str();
#if SBMC_WITH_GPU
  wmma_config->check(CLI::IsMember(wmma_config_values()));
#endif
  CLI::Option* a0 = app.add_option("--a0", options.a0, "dsb and bsb: a0")
                        ->capture_default_str()
                        ->type_name("X")
                        ->check(number);
  CLI::Option* c0 =
      app.add_option("--c0", options.c0,
                     "dsb and bsb: c0, auto (1/(2 sigma sqrt(n))), lambda (1/lambda_max, from the "
                     "estimate of the spectrum of J) or a finite number > 0")
          ->capture_default_str()
          ->type_name("auto|lambda|X")
          ->check([](const std::string& value) -> std::string {
            if (value == "auto" || value == "lambda") {
              return {};
            }
            const std::optional<float> c0 = to_float(value);
            if (!c0 || !std::isfinite(*c0) || !(*c0 > 0.0f)) {
              return "expected auto, lambda or a finite number > 0, got '" + value +
                     "' (0 is not accepted: in the library c0 = 0 means automatic)";
            }
            return {};
          });
  CLI::Option* eval_every =
      app.add_option("--eval-every", options.eval_every,
                     "bsb: evaluate the signs every K steps (0: only the final configuration)")
          ->capture_default_str()
          ->type_name("K")
          ->transform(decimal);
  app.add_option("--seed", options.seed,
                 "Seed of the initial positions (dsb, bsb) or of the initial spins and of the "
                 "acceptance words (sa)")
      ->capture_default_str()
      ->type_name("S")
      ->transform(decimal);
  app.add_option("--reps", options.reps, "Recorded repetitions")
      ->capture_default_str()
      ->type_name("K")
      ->transform(decimal)
      ->check(CLI::Range(1, std::numeric_limits<int>::max()));
  app.add_option("--warmup", options.warmup, "Warm-up runs, not recorded")
      ->capture_default_str()
      ->type_name("K")
      ->transform(decimal)
      ->check(CLI::Range(0, std::numeric_limits<int>::max()));
  app.add_option("--target", options.target,
                 "Target cut: best-known (row --name of --best-known), none, or an integer")
      ->capture_default_str()
      ->type_name("best-known|none|INTEGER")
      ->check([](const std::string& value) -> std::string {
        return value == "best-known" || value == "none" || to_int64(value)
                   ? std::string{}
                   : "expected best-known, none or a decimal integer, got '" + value + "'";
      });
  app.add_option("--best-known", options.best_known,
                 "Table of the best-known values, relative to the current folder")
      ->capture_default_str()
      ->type_name("FILE");
  app.add_option("--out", options.out,
                 "CSV file of the results: one row appended per repetition (default: no CSV)")
      ->type_name("FILE");
  CLI::Option* replica_out =
      app.add_option("--replica-out", options.replica_out,
                     "CSV file of the replicas: R rows appended per repetition (replica file, "
                     "schema 1); requires --out")
          ->type_name("FILE");
  app.add_option("--notes", options.notes, "Free text of the notes column")
      ->type_name("TEXT")
      ->check(no_line_break);
  app.add_option("--tag", options.tag,
                 "Free text of the run_tag column: the identifier of the campaign or of the "
                 "configuration")
      ->type_name("TEXT")
      ->check(no_line_break);
  // Phase 07, part 4. --print-topology stops the parsing (CLI::Success) in its callback, run
  // with the priority First of CLI11, before the required options are checked; --affinity has
  // the same priority and is defined first, so its value is stored by then.
  CLI::Option* affinity =
      app.add_option("--affinity", options.affinity,
                     "Windows only: process mask set before any OpenMP call: p1 (one logical "
                     "processor per P core), p (P cores), e (E cores) or all")
          ->type_name("p1|p|e|all")
          ->check(CLI::IsMember({"p1", "p", "e", "all"}))
          ->callback_priority(CLI::CallbackPriority::First);
  app.add_flag_callback(
         "--print-topology",
         [&options]() {
           options.print_topology = true;
           throw CLI::Success();
         },
         "Windows only: write the logical processors, their classes and masks, the effective mask "
         "and the OpenMP view, after --affinity when given, and exit")
      ->callback_priority(CLI::CallbackPriority::First);
  app.set_version_flag("--version", version_text(), "Write the build information and exit");

  try {
    app.parse(argc, argv);
  } catch (const CLI::ParseError& e) {
    if (options.print_topology) {
      return print_topology(options.affinity);
    }
    return app.exit(e) == kExitOk ? kExitOk : kExitUsage;
  }
  // The process mask first, before any other work and any call of OpenMP.
  if (affinity->count() > 0) {
    if (const int status = apply_affinity(options.affinity); status != kExitOk) {
      return status;
    }
  }
  if (options.variant == "o1") {
    if (options.algo != "dsb") {
      return usage_error("--variant o1 requires --algo dsb");
    }
    if (options.cuda_graph) {
      return usage_error("--cuda-graph is not available with o1");
    }
    if (options.panel_bytes < 1 || options.panel_bytes > (1LL << 30)) {
      return usage_error("--panel-bytes must be in [1, 2^30]");
    }
    if (options.stream_buffers != 2 && options.stream_buffers != 3) {
      return usage_error("--stream-buffers must be 2 or 3");
    }
    if (options.resident != "auto") {
      const auto bytes = to_int64(options.resident);
      if (!bytes || *bytes < 0 || options.resident.starts_with('-')) {
        return usage_error("--resident-bytes must be auto or a nonnegative integer");
      }
      options.resident_bytes = *bytes;
    }
#if !SBMC_WITH_GPU
    return usage_error("--variant o1 requires a CUDA build (SBMC_ENABLE_CUDA)");
#endif
  } else {
    if (panel->count()) {
      return usage_error("--panel-bytes requires --variant o1");
    }
    if (buffers->count()) {
      return usage_error("--stream-buffers requires --variant o1");
    }
    if (resident->count()) {
      return usage_error("--resident-bytes requires --variant o1");
    }
  }
  if (options.variant == "g9" && options.algo != "dsb") {
    return usage_error("--variant g9 requires --algo dsb");
  }
  if (bmma_config->count() && options.variant != "g9") {
    return usage_error("--bmma-config requires --variant g9");
  }
  if (sa_warps->count() && options.variant != "g8") {
    return usage_error("--sa-warps requires --variant g8");
  }
  if (options.variant == "g8") {
    if (options.algo != "sa") {
      return usage_error("--variant g8 requires --algo sa");
    }
    if (options.cuda_graph) {
      return usage_error("--cuda-graph is not available with g8");
    }
    if (gpu_check->count()) {
      return usage_error("--gpu-check requires --variant g1, g2, g3, g3c, g3b, g3bc, g4, g5 or g9");
    }
#if !SBMC_WITH_GPU
    return usage_error("--variant g8 requires a CUDA build (SBMC_ENABLE_CUDA)");
#endif
  }
  if (options.variant == "c4" && options.algo != "dsb") {
    return usage_error("--variant c4 requires --algo dsb");
  }
  if (options.cuda_graph && !gpu_variant_of(options.variant)) {
    return usage_error("--cuda-graph requires a GPU variant");
  }
  if (options.variant.starts_with("g6-") && options.algo != "bsb") {
    return usage_error("--variant " + options.variant + " requires --algo bsb");
  }
  // The rules of the algorithms, after the parsing and before the other checks of the command line
  // (until phase 05 --steps and --dt were required options of CLI11, checked at this point of the
  // order, with the same messages).
  if (options.algo == "sa") {
    for (const auto& [option, name] : {std::pair{sweeps, "--sweeps"}, std::pair{beta0, "--beta0"},
                                       std::pair{beta1, "--beta1"}}) {
      if (option->count() == 0) {
        return usage_error(std::string(name) + " is required with --algo sa");
      }
    }
    for (const auto& [option, name] :
         {std::pair{steps, "--steps"}, std::pair{dt, "--dt"}, std::pair{dt_factor, "--dt-factor"},
          std::pair{c0, "--c0"}, std::pair{a0, "--a0"}, std::pair{eval_every, "--eval-every"}}) {
      if (option->count() > 0) {
        return usage_error(std::string(name) + " is not used with --algo sa");
      }
    }
    if (options.variant == "c1") {
      return usage_error("--variant c1 is not available with --algo sa");
    }
    if (*to_double(options.beta1) < *to_double(options.beta0)) {
      return usage_error("--beta1 must be >= --beta0");
    }
  } else {
    for (const auto& [option, name] : {std::pair{steps, "--steps"}, std::pair{dt, "--dt"}}) {
      if (option->count() == 0) {
        return usage_error(std::string(name) + " is required");
      }
    }
    for (const auto& [option, name] : {std::pair{sweeps, "--sweeps"}, std::pair{beta0, "--beta0"},
                                       std::pair{beta1, "--beta1"}}) {
      if (option->count() > 0) {
        return usage_error(std::string(name) + " requires --algo sa");
      }
    }
    if (options.variant == "c2") {
      return usage_error("--variant c2 requires --algo sa");
    }
    if (dt_factor->count() > 0 && options.dt != "auto") {
      return usage_error("--dt-factor requires --dt auto");
    }
  }
  if (instance_seed->count() && !dense->count() && !sparse->count()) {
    return usage_error("--instance-seed requires --dense or --sparse");
  }
  if (sparse->count()) {
    const auto p = to_double(options.density);
    if (!p) {
      return usage_error("--density requires a decimal probability");
    }
    try {
      options.threshold = sbmc::density_threshold(*p);
    } catch (const sbmc::InvalidArgument& error) {
      return usage_error(error.what());
    }
  }
  if (spmm->count() && options.variant != "g5") {
    return usage_error("--spmm-alg requires --variant g5");
  }
  if (options.variant == "g5" && options.algo != "dsb") {
    return usage_error("--variant g5 requires --algo dsb");
  }
#if !SBMC_WITH_GPU
  if (options.variant.starts_with("g6-")) {
    return usage_error("--variant " + options.variant +
                       " requires a CUDA build (SBMC_ENABLE_CUDA)");
  }
  if (options.variant == "g5") {
    return usage_error("--variant g5 requires a CUDA build (SBMC_ENABLE_CUDA)");
  }
#endif
  if (options.variant == "g1" && options.algo != "dsb") {
    return usage_error("--variant g1 requires --algo dsb");
  }
  if (options.variant == "g2" && options.algo != "dsb") {
    return usage_error("--variant g2 requires --algo dsb");
  }
  if (options.variant == "g4" && options.algo != "dsb") {
    return usage_error("--variant g4 requires --algo dsb");
  }
  if (options.variant == "g3" && options.algo != "dsb") {
    return usage_error("--variant g3 requires --algo dsb");
  }
  if (options.variant == "g3c" && options.algo != "dsb") {
    return usage_error("--variant g3c requires --algo dsb");
  }
  if ((options.variant == "g3bc" || options.variant == "g3b") && options.algo != "dsb") {
    return usage_error("--variant " + options.variant + " requires --algo dsb");
  }
#if !SBMC_WITH_GPU
  if (options.variant == "g1") {
    return usage_error("--variant g1 requires a CUDA build (SBMC_ENABLE_CUDA)");
  }
  if (options.variant == "g2") {
    return usage_error("--variant g2 requires a CUDA build (SBMC_ENABLE_CUDA)");
  }
  if (options.variant == "g9") {
    return usage_error("--variant g9 requires a CUDA build (SBMC_ENABLE_CUDA)");
  }
  if (options.variant == "g4") {
    return usage_error("--variant g4 requires a CUDA build (SBMC_ENABLE_CUDA)");
  }
  if (options.variant == "g3") {
    return usage_error("--variant g3 requires a CUDA build (SBMC_ENABLE_CUDA)");
  }
  if (options.variant == "g3c") {
    return usage_error("--variant g3c requires a CUDA build (SBMC_ENABLE_CUDA)");
  }
  if (options.variant == "g3bc" || options.variant == "g3b") {
    return usage_error("--variant " + options.variant +
                       " requires a CUDA build (SBMC_ENABLE_CUDA)");
  }
#endif
  const bool gpu_variant = gpu_variant_of(options.variant);
  if (device->count() > 0 && !gpu_variant) {
    return usage_error(
        "--device requires --variant g1, g2, g3, g3c, g3b, g3bc, g4, g5, g9, o1 or g8");
  }
  if (no_telemetry->count() > 0 && !gpu_variant) {
    return usage_error(
        "--no-telemetry requires "
        "--variant g1, g2, g3, g3c, g3b, g3bc, g4, g5, g9, o1 or g8");
  }
  if (lt_candidates->count() > 0 && options.variant != "g2" && options.variant != "o1" &&
      !options.variant.starts_with("g6-")) {
    return usage_error("--lt-candidates requires --variant g2");
  }
  if (options.lt_candidates < 1 || options.lt_candidates > 8) {
    return usage_error("--lt-candidates must be in [1, 8]");
  }
  if (bit_encoding->count() > 0 && options.variant != "g4") {
    return usage_error("--bit-encoding requires --variant g4");
  }
  if (bit_config->count() > 0 && options.variant != "g4") {
    return usage_error("--bit-config requires --variant g4");
  }
  if (options.bit_config == kBitConfigs[0] && options.replicas > kWarpRowsMaxReplicas) {
    return usage_error("--bit-config warp_rows requires --replicas <= 32");
  }
  if (tile_config->count() > 0 && options.variant != "g3" && options.variant != "g3c") {
    return usage_error("--tile-config requires --variant g3 or g3c");
  }
  if (wmma_config->count() > 0 && options.variant != "g3b" && options.variant != "g3bc") {
    return usage_error("--wmma-config requires --variant g3b or g3bc");
  }
  if (gpu_check->count() > 0 && !gpu_variant) {
    return usage_error("--gpu-check requires --variant g1, g2, g3, g3c, g3b, g3bc, g4, g5 or g9");
  }
  const bool use_dense = dense->count() > 0;
  if (instance->count() == 0 && !use_dense && !sparse->count()) {
    return usage_error("an instance is required: use --instance, --dense or --sparse");
  }
  if (threads->count() > 0 && options.variant == "c0") {
    return usage_error(
        "--threads requires --variant c1, c2, c4, g1, g2, g3, g3c, g3b, g3bc, "
        "g4, g5, g8, g9, o1 or g6-*");
  }
  if (replica_out->count() > 0 && options.out.empty()) {
    return usage_error("--replica-out requires --out");
  }
  if (replica_out->count() > 0 && same_output_file(options.out, options.replica_out)) {
    return usage_error("--replica-out must differ from --out");
  }

  try {
    return run(options, use_dense);
  } catch (const std::exception& e) {
    std::cerr << "sbmc_run: " << e.what() << '\n';
    return kExitError;
  }
}
