// sbmc_trajectory: the trajectories of simulated bifurcation of one instance, for the plots of the
// demonstration (V1, phase 21; reference document, sections 11 and 17.1): the positions of a few
// spins step by step, the cut of every replica at every step and the histogram of the positions,
// from the trace of the sequential reference C0 or of C1 (CPU only, every preset).
//
//   sbmc_trajectory (--instance FILE | --dense N --instance-seed S) [--name NAME] --algo dsb|bsb
//                   [--variant c0|c1] [--threads T] --replicas R --steps M --dt auto|X
//                   [--dt-factor F] [--a0 X] [--c0 auto|lambda|X] [--eval-every K] --seed S
//                   [--first-replica F] [--spins K] [--traj-replicas Q] [--every E]
//                   [--hist-bins B] --out PREFIX
//
// dt and c0 follow the rules and use the functions of sbmc_run: --dt auto sets dt = F * 1.25 *
// sqrt(2 / (1 - lambda_min / lambda_max)) (spectral_dt, F = --dt-factor, default 1, allowed only
// with --dt auto); --c0 auto lets the library use auto_c0 (the rule sigma, 1 / (2 sigma sqrt(n)));
// --c0 lambda sets c0 = 1 / lambda_max (spectral_c0); otherwise dt and c0 are finite numbers > 0.
// The spectrum (estimate_spectrum, kSpectrumIterations steps) is estimated once, only for --dt
// auto or --c0 lambda. Defaults: --variant c0, --threads 0 (the default team of OpenMP; c1 only),
// --dt-factor 1, --a0 1, --c0 auto, --eval-every 0, --first-replica 0, --spins 16 (n when n < 16),
// --traj-replicas min(R, 4), --every 1, --hist-bins 0. --name is accepted for the command lines of
// sbmc_run and is not used in the outputs.
//
// Run: run_sb_sequential (c0) or run_sb_openmp with T threads (c1) with trace_steps = M; the state
// of step 0 is x0 of make_initial_state (y = 0), the state of step m >= 1 is the state after step
// m of the trace (sbmc/sb_sequential.hpp), and s(m) = sb_sign of the positions of step m.
//
// Outputs (CSV, '\n', a header line; floats in the shortest form that reads back equal,
// std::to_chars):
//   PREFIX_traj.csv  step,replica,spin,x,y: the steps 0, E, 2E, ... and M; the local replicas
//                    0 .. Q - 1 (global index first_replica + replica); the spins
//                    i_k = floor(k n / K), k = 0 .. K - 1 (K <= n);
//   PREFIX_cut.csv   step,replica,cut: m = 0 .. M, every replica, the cut of s(m) in int64 with
//                    the functions of the library, the instance checked once by total_weight:
//                    detail::cut_dense_rows_unchecked on the rows of dense_rows_int8 for a
//                    DenseSpinGlass and for a Graph with n <= 32768, |w| <= 127 and 8m >= n(n - 1),
//                    detail::cut_edges_unchecked otherwise (both equal to cut_direct);
//   PREFIX_hist.csv  (B > 0) step,bin,lo,hi,count: the positions of replica 0 on all n spins at the
//                    steps of traj, in B equal intervals of [-1, 1] (x = 1 in the last one); every
//                    bin is written, also when empty.
// One line on stdout: "sbmc_trajectory: n=<n> replicas=<R> steps=<M> algo=<a> variant=<v> dt=<x>
// c0=<x> a0=<x> W=<W> best_cut=<the maximum over the replicas> check=PASS", dt, c0 and a0 the
// values used, in the shortest form of sbmc_run.
//
// Check, for every replica, before any file is written: the cut of s(M) equals final_cut; dSB:
// the maximum of the cut of s(m) over m = 0 .. M equals best_cut and its first m equals best_step;
// bSB: the same over the evaluated configurations only, the m < M multiple of eval_every when
// eval_every > 0, and M (the rule of sbmc/sb_sequential.hpp: the smallest energy, ties to the
// smallest m, is the largest cut). A mismatch writes "check failed: ..." on stderr (exit status 1).
//
// Limits: the trace takes 8 M R n bytes (x and y); above 2^31 the run stops before the solver
// ("trace too large", exit status 1); the other limits are those of the library. Exit status: 0
// success; 1 error of the library, of the instance, of a file or of the check; 2 error of the
// command line (CLI11, or --spins above n, --traj-replicas above R). Every message on stderr starts
// with "sbmc_trajectory: ".
#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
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

#include <sbmc/error.hpp>
#include <sbmc/initial_state.hpp>
#include <sbmc/instance.hpp>
#include <sbmc/rudy.hpp>
#include <sbmc/sb.hpp>
#include <sbmc/sb_openmp.hpp>
#include <sbmc/sb_sequential.hpp>
#include <sbmc/spectrum.hpp>

namespace {

constexpr int kExitOk = 0;
constexpr int kExitError = 1;
constexpr int kExitUsage = 2;
constexpr std::int64_t kMaxTraceBytes = std::int64_t{1} << 31;

// Values of the command line, as given.
struct Options {
  std::string instance_file;
  std::int64_t dense_n = 0;
  std::uint64_t instance_seed = 0;
  std::string name;
  std::string algo;
  std::string variant = "c0";
  int threads = 0;
  int replicas = 0;
  int steps = 0;
  std::string dt;
  std::string dt_factor = "1";
  std::string a0 = "1";
  std::string c0 = "auto";
  int eval_every = 0;
  std::uint64_t seed = 0;
  std::int64_t first_replica = 0;
  std::int64_t spins = 0;  // 0: min(16, n)
  int traj_replicas = 0;   // 0: min(R, 4)
  int every = 1;
  int hist_bins = 0;
  std::string out;
};

class CheckError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

// Copied from sbmc_run.cpp: integers of the command line in decimal only (CLI11 reads base 0).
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

// Copied from sbmc_run.cpp: a float over the whole text, as std::from_chars reads it.
std::optional<float> to_float(std::string_view text) {
  float value = 0.0f;
  const char* const last = text.data() + text.size();
  const auto [end, error] = std::from_chars(text.data(), last, value);
  if (text.empty() || error != std::errc{} || end != last) {
    return std::nullopt;
  }
  return value;
}

std::optional<double> to_double(std::string_view text) {
  double value = 0.0;
  const char* const last = text.data() + text.size();
  const auto [end, error] = std::from_chars(text.data(), last, value);
  if (text.empty() || error != std::errc{} || end != last) {
    return std::nullopt;
  }
  return value;
}

// The shortest form that reads back as the same value (the form of sbmc_run).
template <typename T>
std::string shortest(T value) {
  std::array<char, 64> text{};
  const auto [end, error] = std::to_chars(text.data(), text.data() + text.size(), value);
  return error == std::errc{} ? std::string(text.data(), end) : std::string("nan");
}

int usage_error(std::string_view message) {
  std::cerr << "sbmc_trajectory: " << message << "\nRun with --help for more information.\n";
  return kExitUsage;
}

// The cut of a spin vector with the functions of the library: the instance is checked once. The
// dense INT8 rows of dense_rows_int8 serve a DenseSpinGlass and a Graph that C1 would also store
// dense (n <= 32768, |w| <= 127, 8m >= n(n - 1): K2000), the edges every other Graph.
class Cutter {
 public:
  explicit Cutter(const sbmc::Instance& inst) : inst_(inst), n_(sbmc::num_spins(inst)) {
    sbmc::total_weight(inst);  // the full check of the instance, once
    bool dense = std::holds_alternative<sbmc::DenseSpinGlass>(inst);
    if (const auto* g = std::get_if<sbmc::Graph>(&inst)) {
      const auto m = static_cast<std::int64_t>(g->edges.size());
      dense = n_ <= 32768 && 8 * m >= n_ * (n_ - 1) &&
              std::all_of(g->edges.begin(), g->edges.end(),
                          [](const sbmc::Edge& e) { return e.w >= -127 && e.w <= 127; });
    }
    if (dense) {
      rows_.resize(static_cast<std::size_t>(n_ * n_));
      sbmc::dense_rows_int8(inst, 0, n_, n_, rows_);
    }
  }
  std::int64_t operator()(std::span<const sbmc::Spin> s) const {
    if (rows_.empty()) {
      return sbmc::detail::cut_edges_unchecked(std::get<sbmc::Graph>(inst_), s);
    }
    return sbmc::detail::cut_dense_rows_unchecked(rows_, n_, n_, s);
  }

 private:
  const sbmc::Instance& inst_;
  std::int64_t n_;
  std::vector<std::int8_t> rows_;
};

// Buffered CSV writer of numbers.
class CsvFile {
 public:
  explicit CsvFile(const std::string& path)
      : path_(path), out_(path, std::ios::out | std::ios::binary | std::ios::trunc) {
    if (!out_.is_open()) {
      throw std::runtime_error("cannot open '" + path + "' for writing");
    }
  }
  void text(std::string_view value) { out_ << value; }
  template <typename T>
  void number(T value) {
    std::array<char, 64> buffer{};
    const auto [end, error] = std::to_chars(buffer.data(), buffer.data() + buffer.size(), value);
    if (error != std::errc{}) {
      throw std::runtime_error("cannot format a number for '" + path_ + "'");
    }
    out_.write(buffer.data(), end - buffer.data());
  }
  void close() {
    out_.close();
    if (out_.fail()) {
      throw std::runtime_error("cannot write '" + path_ + "'");
    }
  }

 private:
  std::string path_;
  std::ofstream out_;
};

int run(const Options& o, bool dense) {
  // 1. Instance, the spectrum when needed, the parameters.
  sbmc::Instance instance;
  if (dense) {
    instance = sbmc::DenseSpinGlass{o.dense_n, o.instance_seed};
  } else {
    instance = sbmc::read_rudy(o.instance_file);
  }
  const std::int64_t n = sbmc::num_spins(instance);
  const int traj_replicas = o.traj_replicas > 0 ? o.traj_replicas : std::min(o.replicas, 4);
  const std::int64_t spins = o.spins > 0 ? o.spins : std::min<std::int64_t>(16, n);
  if (o.spins > n) {
    return usage_error("--spins " + std::to_string(o.spins) +
                       " is larger than n = " + std::to_string(n));
  }
  if (traj_replicas > o.replicas) {
    return usage_error("--traj-replicas " + std::to_string(traj_replicas) +
                       " is larger than --replicas " + std::to_string(o.replicas));
  }
  const double trace_bytes =
      8.0 * static_cast<double>(o.steps) * static_cast<double>(o.replicas) * static_cast<double>(n);
  if (trace_bytes > static_cast<double>(kMaxTraceBytes)) {
    throw std::runtime_error("trace too large: 8 M R n = " + shortest(trace_bytes) +
                             " bytes, more than 2^31");
  }

  sbmc::SbParams params;
  params.algorithm = o.algo == "dsb" ? sbmc::SbAlgorithm::discrete : sbmc::SbAlgorithm::ballistic;
  params.replicas = o.replicas;
  params.steps = o.steps;
  params.a0 = *to_float(o.a0);
  params.eval_every = o.eval_every;
  params.seed = o.seed;
  params.first_replica = o.first_replica;
  std::optional<sbmc::SpectrumEstimate> spectrum;
  if (o.dt == "auto" || o.c0 == "lambda") {
    spectrum = sbmc::estimate_spectrum(instance, sbmc::kSpectrumIterations);
  }
  params.dt =
      o.dt == "auto" ? sbmc::spectral_dt(*spectrum, *to_double(o.dt_factor)) : *to_float(o.dt);
  if (o.c0 == "auto") {
    params.c0 = 0.0f;  // automatic in the library: auto_c0, the rule sigma
  } else if (o.c0 == "lambda") {
    params.c0 = sbmc::spectral_c0(*spectrum);
  } else {
    params.c0 = *to_float(o.c0);
  }

  // 2. The solver with the full trace, and the initial positions of step 0.
  const sbmc::SbResult result = o.variant == "c1"
                                    ? sbmc::run_sb_openmp(instance, params, o.threads, o.steps)
                                    : sbmc::run_sb_sequential(instance, params, o.steps);
  const std::vector<float> x0 = sbmc::make_initial_state(n, o.replicas, o.seed, o.first_replica).x0;
  const auto un = static_cast<std::size_t>(n);
  const auto ur = static_cast<std::size_t>(o.replicas);
  // The positions of step m (0 .. M) of local replica r.
  const auto positions = [&](int m, int r) -> std::span<const float> {
    if (m == 0) {
      return {x0.data() + static_cast<std::size_t>(r) * un, un};
    }
    return {result.trace_x.data() + (static_cast<std::size_t>(m - 1) * ur + r) * un, un};
  };
  const auto momenta = [&](int m, int r) -> std::span<const float> {
    return {result.trace_y.data() + (static_cast<std::size_t>(m - 1) * ur + r) * un, un};
  };

  // 3. The cuts of every step and replica, and the check.
  const Cutter cut(instance);
  std::vector<std::int64_t> cuts((static_cast<std::size_t>(o.steps) + 1) * ur);
  std::vector<sbmc::Spin> signs(un);
  for (int m = 0; m <= o.steps; ++m) {
    for (int r = 0; r < o.replicas; ++r) {
      const auto x = positions(m, r);
      std::transform(x.begin(), x.end(), signs.begin(), [](float v) { return sbmc::sb_sign(v); });
      cuts[static_cast<std::size_t>(m) * ur + r] = cut(signs);
    }
  }
  const bool discrete = params.algorithm == sbmc::SbAlgorithm::discrete;
  const auto evaluated = [&](int m) {
    return discrete || m == o.steps || (o.eval_every > 0 && m % o.eval_every == 0);
  };
  std::int64_t best_overall = 0;
  for (int r = 0; r < o.replicas; ++r) {
    const sbmc::SbReplicaResult& rep = result.per_replica[static_cast<std::size_t>(r)];
    const std::int64_t final_cut = cuts[static_cast<std::size_t>(o.steps) * ur + r];
    if (final_cut != rep.final_cut) {
      throw CheckError("replica " + std::to_string(r) + ": the cut of s(M) is " +
                       std::to_string(final_cut) + ", final_cut " + std::to_string(rep.final_cut));
    }
    std::int64_t best = 0;
    int best_step = -1;
    for (int m = 0; m <= o.steps; ++m) {
      const std::int64_t value = cuts[static_cast<std::size_t>(m) * ur + r];
      if (evaluated(m) && (best_step < 0 || value > best)) {
        best = value;
        best_step = m;
      }
    }
    if (best != rep.best_cut || best_step != rep.best_step) {
      throw CheckError("replica " + std::to_string(r) + ": the largest cut of the evaluated " +
                       "configurations is " + std::to_string(best) + " at step " +
                       std::to_string(best_step) + ", best_cut " + std::to_string(rep.best_cut) +
                       " at best_step " + std::to_string(rep.best_step));
    }
    best_overall = r == 0 ? best : std::max(best_overall, best);
  }

  // 4. The files.
  std::vector<int> recorded;
  for (int m = 0; m < o.steps; m += o.every) {
    recorded.push_back(m);
  }
  recorded.push_back(o.steps);
  std::vector<std::int64_t> chosen;
  for (std::int64_t k = 0; k < spins; ++k) {
    chosen.push_back(k * n / spins);
  }

  CsvFile traj(o.out + "_traj.csv");
  traj.text("step,replica,spin,x,y\n");
  for (const int m : recorded) {
    for (int r = 0; r < traj_replicas; ++r) {
      const auto x = positions(m, r);
      for (const std::int64_t i : chosen) {
        const float y = m == 0 ? 0.0f : momenta(m, r)[static_cast<std::size_t>(i)];
        traj.number(m);
        traj.text(",");
        traj.number(r);
        traj.text(",");
        traj.number(i);
        traj.text(",");
        traj.number(x[static_cast<std::size_t>(i)]);
        traj.text(",");
        traj.number(y);
        traj.text("\n");
      }
    }
  }
  traj.close();

  CsvFile cut_file(o.out + "_cut.csv");
  cut_file.text("step,replica,cut\n");
  for (int m = 0; m <= o.steps; ++m) {
    for (int r = 0; r < o.replicas; ++r) {
      cut_file.number(m);
      cut_file.text(",");
      cut_file.number(r);
      cut_file.text(",");
      cut_file.number(cuts[static_cast<std::size_t>(m) * ur + r]);
      cut_file.text("\n");
    }
  }
  cut_file.close();

  if (o.hist_bins > 0) {
    CsvFile hist(o.out + "_hist.csv");
    hist.text("step,bin,lo,hi,count\n");
    std::vector<std::int64_t> counts(static_cast<std::size_t>(o.hist_bins));
    for (const int m : recorded) {
      std::fill(counts.begin(), counts.end(), 0);
      for (const float x : positions(m, 0)) {
        const double place = (static_cast<double>(x) + 1.0) / 2.0 * o.hist_bins;
        const int bin = std::clamp(static_cast<int>(std::floor(place)), 0, o.hist_bins - 1);
        ++counts[static_cast<std::size_t>(bin)];
      }
      for (int b = 0; b < o.hist_bins; ++b) {
        hist.number(m);
        hist.text(",");
        hist.number(b);
        hist.text(",");
        hist.number(-1.0 + 2.0 * b / o.hist_bins);
        hist.text(",");
        hist.number(-1.0 + 2.0 * (b + 1) / o.hist_bins);
        hist.text(",");
        hist.number(counts[static_cast<std::size_t>(b)]);
        hist.text("\n");
      }
    }
    hist.close();
  }

  std::cout << "sbmc_trajectory: n=" << n << " replicas=" << o.replicas << " steps=" << o.steps
            << " algo=" << o.algo << " variant=" << o.variant << " dt=" << shortest(params.dt)
            << " c0=" << shortest(result.c0) << " a0=" << shortest(params.a0)
            << " W=" << result.total_weight << " best_cut=" << best_overall << " check=PASS\n"
            << std::flush;
  return kExitOk;
}

}  // namespace

int main(int argc, char** argv) {
  Options options;
  CLI::App app{
      "Trajectories of simulated bifurcation (C0 or C1) of one instance for the plots: positions "
      "of a few spins, the cut of every replica at every step, the histogram of the positions.",
      "sbmc_trajectory"};
  app.failure_message([](const CLI::App* parser, const CLI::Error& e) {
    const std::string message = CLI::FailureMessage::simple(parser, e);
    return message.starts_with("sbmc_trajectory: ") ? message : "sbmc_trajectory: " + message;
  });
  app.footer(
      "Outputs: PREFIX_traj.csv (step,replica,spin,x,y), PREFIX_cut.csv (step,replica,cut), "
      "PREFIX_hist.csv with --hist-bins B > 0 (step,bin,lo,hi,count) and one line on stdout "
      "\"sbmc_trajectory: n=... check=PASS\". Exit status: 0 success; 1 error of the library, of "
      "the instance, of a file or of the check (also a trace of more than 2^31 bytes); 2 error of "
      "the command line.");

  const CLI::Validator decimal = decimal_integer();
  const auto positive_float = [](const std::string& value) -> std::string {
    const std::optional<float> number = to_float(value);
    return number && std::isfinite(*number) && *number > 0.0f
               ? std::string{}
               : "expected a finite number > 0, got '" + value + "'";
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
  instance_seed->needs(dense);
  app.add_option("--name", options.name,
                 "Instance name (accepted for the command lines of "
                 "sbmc_run; not used in the outputs)")
      ->check([](const std::string& value) -> std::string {
        return value.empty() || value.find_first_of("\r\n") != std::string::npos
                   ? "the name cannot be empty or contain line breaks"
                   : std::string{};
      });
  app.add_option("--algo", options.algo, "Algorithm: dsb or bsb")
      ->required()
      ->check(CLI::IsMember({"dsb", "bsb"}));
  app.add_option("--variant", options.variant, "c0 (sequential reference) or c1 (OpenMP)")
      ->capture_default_str()
      ->check(CLI::IsMember({"c0", "c1"}));
  CLI::Option* threads =
      app.add_option("--threads", options.threads, "c1: OpenMP threads (0: the default team)")
          ->capture_default_str()
          ->transform(decimal)
          ->check(CLI::Range(0, 4096));
  app.add_option("--replicas", options.replicas, "Replicas R")
      ->required()
      ->transform(decimal)
      ->check(CLI::Range(1, std::numeric_limits<int>::max()));
  app.add_option("--steps", options.steps, "Steps M")
      ->required()
      ->transform(decimal)
      ->check(CLI::Range(1, std::numeric_limits<int>::max()));
  app.add_option("--dt", options.dt,
                 "Time step: auto (F * 1.25 sqrt(2 / (1 - lambda_min / lambda_max))) or a finite "
                 "number > 0")
      ->required()
      ->type_name("auto|X")
      ->check([positive_float](const std::string& value) {
        return value == "auto" ? std::string{} : positive_float(value);
      });
  CLI::Option* dt_factor =
      app.add_option("--dt-factor", options.dt_factor, "With --dt auto: the factor F, > 0")
          ->capture_default_str()
          ->type_name("F")
          ->check([](const std::string& value) -> std::string {
            const std::optional<double> number = to_double(value);
            return number && std::isfinite(*number) && *number > 0.0
                       ? std::string{}
                       : "expected a finite number > 0, got '" + value + "'";
          });
  app.add_option("--a0", options.a0, "a0, a finite number > 0")
      ->capture_default_str()
      ->type_name("X")
      ->check(positive_float);
  app.add_option("--c0", options.c0,
                 "c0: auto (1/(2 sigma sqrt(n))), lambda (1/lambda_max) or a "
                 "finite number > 0")
      ->capture_default_str()
      ->type_name("auto|lambda|X")
      ->check([positive_float](const std::string& value) {
        return value == "auto" || value == "lambda" ? std::string{} : positive_float(value);
      });
  app.add_option("--eval-every", options.eval_every,
                 "bsb: evaluate the signs every K steps (0: only the final configuration)")
      ->capture_default_str()
      ->type_name("K")
      ->transform(decimal)
      ->check(CLI::Range(0, std::numeric_limits<int>::max()));
  app.add_option("--seed", options.seed, "Seed of the initial positions")
      ->required()
      ->type_name("S")
      ->transform(decimal);
  app.add_option("--first-replica", options.first_replica, "Global index of local replica 0")
      ->capture_default_str()
      ->type_name("F")
      ->transform(decimal)
      ->check(CLI::Range(std::int64_t{0}, std::int64_t{4294967295}));
  app.add_option("--spins", options.spins,
                 "Spins K of traj (K <= n; default min(16, n)), i_k = floor(k n / K)")
      ->type_name("K")
      ->transform(decimal)
      ->check(CLI::Range(std::int64_t{1}, std::int64_t{2147483647}));
  app.add_option("--traj-replicas", options.traj_replicas,
                 "Replicas Q of traj, 0 .. Q - 1 (default min(R, 4); Q <= R)")
      ->type_name("Q")
      ->transform(decimal)
      ->check(CLI::Range(1, std::numeric_limits<int>::max()));
  app.add_option("--every", options.every, "Steps of traj and hist: 0, E, 2E, ... and M")
      ->capture_default_str()
      ->type_name("E")
      ->transform(decimal)
      ->check(CLI::Range(1, std::numeric_limits<int>::max()));
  app.add_option("--hist-bins", options.hist_bins, "Bins B of hist on [-1, 1] (0: no hist)")
      ->capture_default_str()
      ->type_name("B")
      ->transform(decimal)
      ->check(CLI::Range(0, 100000));
  app.add_option("--out", options.out, "Prefix of the output files")
      ->required()
      ->type_name("PREFIX");

  try {
    app.parse(argc, argv);
  } catch (const CLI::ParseError& e) {
    return app.exit(e) == kExitOk ? kExitOk : kExitUsage;
  }
  const bool use_dense = dense->count() > 0;
  if (instance->count() == 0 && !use_dense) {
    return usage_error("an instance is required: --instance FILE, or --dense N --instance-seed S");
  }
  if (threads->count() > 0 && options.variant != "c1") {
    return usage_error("--threads requires --variant c1");
  }
  if (dt_factor->count() > 0 && options.dt != "auto") {
    return usage_error("--dt-factor requires --dt auto");
  }

  try {
    return run(options, use_dense);
  } catch (const CheckError& e) {
    std::cerr << "sbmc_trajectory: check failed: " << e.what() << '\n';
    return kExitError;
  } catch (const std::exception& e) {
    std::cerr << "sbmc_trajectory: " << e.what() << '\n';
    return kExitError;
  }
}
