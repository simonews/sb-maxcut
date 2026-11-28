// GpuSampler (src/gpu/gpu_sampler.hpp) without a GPU: the parsing of the lines of nvidia-smi, the
// aggregates of a window, and the sampler with fake nvidia-smi scripts, written by the test to
// SBMC_TEST_WORKDIR (<build>/tests/telemetry/) and selected with SBMC_NVIDIA_SMI: the arguments
// of the child, the samples with values, [N/A] and empty fields, the child ended with SIGTERM
// (and with SIGKILL after 2 s when it ignores SIGTERM), its process group gone and no zombie; the
// sampler disabled, with one warning on stderr, without an executable and with one that exits at
// once.
#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>
#include <fcntl.h>
#include <signal.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "gpu/gpu_sampler.hpp"

#ifndef SBMC_TEST_WORKDIR
#error "SBMC_TEST_WORKDIR must be defined by CMake"
#endif

namespace {

using sbmc::gpu::GpuSampler;
using sbmc::gpu::parse_telemetry_line;
using sbmc::gpu::summarize_window;
using sbmc::gpu::TelemetrySample;
using std::chrono::milliseconds;
using Clock = std::chrono::steady_clock;

std::filesystem::path workdir() {
  const std::filesystem::path folder(SBMC_TEST_WORKDIR);
  std::filesystem::create_directories(folder);
  return folder;
}

// Writes an executable shell script and returns its path.
std::filesystem::path script(const std::string& name, const std::string& body) {
  const std::filesystem::path path = workdir() / name;
  {
    std::ofstream out(path, std::ios::trunc);
    out << "#!/bin/sh\n" << body;
  }
  std::filesystem::permissions(path, std::filesystem::perms::owner_all |
                                         std::filesystem::perms::group_read |
                                         std::filesystem::perms::group_exec);
  return path;
}

std::string read_file(const std::filesystem::path& path) {
  std::ifstream in(path);
  return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

// Redirects stderr (file descriptor 2) to a file while alive; text() is what was written.
class StderrCapture {
 public:
  explicit StderrCapture(const std::string& name) : path_(workdir() / name) {
    std::fflush(stderr);
    saved_ = ::dup(STDERR_FILENO);
    const int fd = ::open(path_.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    ::dup2(fd, STDERR_FILENO);
    ::close(fd);
  }
  ~StderrCapture() { restore(); }
  StderrCapture(const StderrCapture&) = delete;
  StderrCapture& operator=(const StderrCapture&) = delete;

  std::string text() {
    restore();
    return read_file(path_);
  }

 private:
  void restore() {
    if (saved_ >= 0) {
      std::fflush(stderr);
      ::dup2(saved_, STDERR_FILENO);
      ::close(saved_);
      saved_ = -1;
    }
  }

  std::filesystem::path path_;
  int saved_ = -1;
};

int count_lines(const std::string& text) {
  int lines = 0;
  for (const char c : text) {
    lines += c == '\n' ? 1 : 0;
  }
  return lines;
}

// Waits up to `limit` for `done()`.
template <class Condition>
bool wait_for(Condition done, milliseconds limit) {
  const auto deadline = Clock::now() + limit;
  while (!done()) {
    if (Clock::now() >= deadline) {
      return false;
    }
    std::this_thread::sleep_for(milliseconds(10));
  }
  return true;
}

// The child was reaped (no process with its PID, and it is no longer a child of the test: no
// zombie), and its process group is empty within 2 s (the children of the fake scripts, killed
// with the group, are reaped by init, not by the test).
bool process_and_group_gone(pid_t pid) {
  const bool process_gone = ::kill(pid, 0) == -1 && errno == ESRCH;
  int status = 0;
  const bool not_a_child = ::waitpid(pid, &status, WNOHANG) == -1 && errno == ECHILD;
  const bool group_gone =
      wait_for([pid] { return ::kill(-pid, 0) == -1 && errno == ESRCH; }, milliseconds(2000));
  return process_gone && not_a_child && group_gone;
}

class EnvironmentVariable {
 public:
  EnvironmentVariable(const char* name, const std::string& value) : name_(name) {
    ::setenv(name, value.c_str(), 1);
  }
  ~EnvironmentVariable() { ::unsetenv(name_); }
  EnvironmentVariable(const EnvironmentVariable&) = delete;
  EnvironmentVariable& operator=(const EnvironmentVariable&) = delete;

 private:
  const char* name_;
};

TelemetrySample sample_at(Clock::time_point t, const std::string& line) {
  const auto sample = parse_telemetry_line(line, t);
  REQUIRE(sample.has_value());
  return *sample;
}

}  // namespace

TEST_CASE("parse_telemetry_line: values, N/A and empty fields") {
  const Clock::time_point t = Clock::now();
  const auto full = parse_telemetry_line(
      "2026/11/28 12:00:00.123, P0, 2055, 8001, 61.5, 45.23, 98, 0x0000000000000004\r", t);
  REQUIRE(full.has_value());
  CHECK(full->arrival == t);
  CHECK(full->timestamp == "2026/11/28 12:00:00.123");
  CHECK(full->pstate == "P0");
  CHECK(full->sm_clock_mhz == doctest::Approx(2055.0));
  CHECK(full->memory_clock_mhz == doctest::Approx(8001.0));
  CHECK(full->temperature_c == doctest::Approx(61.5));
  CHECK(full->power_w == doctest::Approx(45.23));
  CHECK(full->utilization_percent == doctest::Approx(98.0));
  REQUIRE(full->clock_event_reasons.has_value());
  CHECK(*full->clock_event_reasons == 4u);

  const auto missing = parse_telemetry_line("[N/A], N/A, , [N/A], [Not Supported], , N/A, ", t);
  REQUIRE(missing.has_value());
  CHECK(missing->timestamp.empty());
  CHECK(missing->pstate.empty());
  CHECK_FALSE(missing->sm_clock_mhz.has_value());
  CHECK_FALSE(missing->memory_clock_mhz.has_value());
  CHECK_FALSE(missing->temperature_c.has_value());
  CHECK_FALSE(missing->power_w.has_value());
  CHECK_FALSE(missing->utilization_percent.has_value());
  CHECK_FALSE(missing->clock_event_reasons.has_value());

  CHECK_FALSE(parse_telemetry_line("2026/11/28, P0, 2055", t).has_value());
  CHECK_FALSE(parse_telemetry_line("a, b, c, d, e, f, g, h, i", t).has_value());
  CHECK_FALSE(parse_telemetry_line("", t).has_value());
  const auto bad_number = parse_telemetry_line("t, P2, fast, 1, 2, 3, 4, 0xzz", t);
  REQUIRE(bad_number.has_value());
  CHECK_FALSE(bad_number->sm_clock_mhz.has_value());
  CHECK_FALSE(bad_number->clock_event_reasons.has_value());
}

TEST_CASE("summarize_window: aggregates, bounds and the tail of 150 ms") {
  const Clock::time_point t0 = Clock::now();
  std::vector<TelemetrySample> samples;
  samples.push_back(sample_at(t0 - milliseconds(1), "a, P8, 210, 405, 40, 5, 0, 0x01"));
  samples.push_back(sample_at(t0, "a, P2, 1500, 8001, 50, 20.5, 90, 0x00"));
  samples.push_back(sample_at(t0 + milliseconds(100), "a, P0, 2055, 8001, 61.5, 40.5, 99, 0x04"));
  samples.push_back(sample_at(t0 + milliseconds(200), "a, [N/A], [N/A], , [N/A], [N/A], , "));
  samples.push_back(sample_at(t0 + milliseconds(300), "a, P0, 2505, 8001, 60, 39, 100, 0x10"));
  samples.push_back(sample_at(t0 + milliseconds(451), "a, P5, 100, 1, 99, 99, 0, 0x80"));
  // [t0, t0 + 300 ms] with the tail reaches t0 + 450 ms: samples 1 to 4.
  const auto window = summarize_window(samples, t0, t0 + milliseconds(300));
  CHECK(window.samples == 4);
  REQUIRE(window.sm_clock_avg_mhz.has_value());
  CHECK(*window.sm_clock_avg_mhz == doctest::Approx((1500.0 + 2055.0 + 2505.0) / 3.0));
  CHECK(window.sm_clock_min_mhz == doctest::Approx(1500.0));
  CHECK(window.temp_max_c == doctest::Approx(61.5));
  CHECK(window.power_avg_w == doctest::Approx((20.5 + 40.5 + 39.0) / 3.0));
  CHECK(window.pstates == "P2;P0");
  REQUIRE(window.clock_event_reasons.has_value());
  CHECK(*window.clock_event_reasons == 0x14u);

  const auto with_tail = summarize_window(samples, t0, t0 + milliseconds(301));
  CHECK(with_tail.samples == 5);  // t0 + 451 ms is inside the tail now
  const auto no_tail = summarize_window(samples, t0, t0 + milliseconds(100), milliseconds(0));
  CHECK(no_tail.samples == 2);

  const auto only_missing =
      summarize_window(samples, t0 + milliseconds(200), t0 + milliseconds(200), milliseconds(0));
  CHECK(only_missing.samples == 1);
  CHECK_FALSE(only_missing.sm_clock_avg_mhz.has_value());
  CHECK_FALSE(only_missing.sm_clock_min_mhz.has_value());
  CHECK_FALSE(only_missing.temp_max_c.has_value());
  CHECK_FALSE(only_missing.power_avg_w.has_value());
  CHECK(only_missing.pstates.empty());
  CHECK_FALSE(only_missing.clock_event_reasons.has_value());

  const auto empty = summarize_window(samples, t0 + milliseconds(1000), t0 + milliseconds(2000));
  CHECK(empty.samples == 0);
  CHECK_FALSE(empty.sm_clock_avg_mhz.has_value());
  CHECK(sbmc::gpu::format_event_reasons(0x14) == "0x0000000000000014");
}

TEST_CASE("GpuSampler with a fake nvidia-smi: arguments, samples, SIGTERM, no zombie") {
  const auto fake = script("fake_ok.sh",
                           "printf '%s\\n' \"$@\" > \"$0.args\"\n"
                           "i=0\n"
                           "while [ $i -lt 5 ]; do\n"
                           "  printf '2026/11/28 12:00:0%d.000, P0, %d, 8001, 6%d.5, 4%d.25, 99, "
                           "0x0000000000000001\\n' $i $((2000 + i)) $i $i\n"
                           "  i=$((i + 1))\n"
                           "  sleep 0.05\n"
                           "done\n"
                           "printf '2026/11/28 12:00:05.000, [N/A], , 8001, [N/A], [N/A], 0, "
                           "[Not Supported]\\n'\n"
                           "printf 'not a sample line\\n'\n"
                           "exec sleep 1000\n");
  std::filesystem::remove(fake.string() + ".args");
  const EnvironmentVariable variable("SBMC_NVIDIA_SMI", fake.string());
  StderrCapture capture("stderr_ok.txt");
  const Clock::time_point start = Clock::now();
  GpuSampler sampler(GpuSampler::Options{3, 100, "test: "});
  CHECK(sampler.executable() == fake.string());
  REQUIRE(wait_for([&] { return sampler.sample_count() == 6; }, milliseconds(5000)));
  CHECK(sampler.active());
  const auto window = sampler.window(start, Clock::now());
  CHECK(window.samples == 6);
  CHECK(window.sm_clock_avg_mhz == doctest::Approx(2002.0));
  CHECK(window.sm_clock_min_mhz == doctest::Approx(2000.0));
  CHECK(window.temp_max_c == doctest::Approx(64.5));
  CHECK(window.power_avg_w == doctest::Approx(42.25));
  CHECK(window.pstates == "P0");
  CHECK(window.clock_event_reasons == 1u);
  const auto samples = sampler.samples();
  REQUIRE(samples.size() == 6);
  for (std::size_t k = 1; k < samples.size(); ++k) {
    CHECK(samples[k - 1].arrival <= samples[k].arrival);
  }
  CHECK(samples[5].timestamp == "2026/11/28 12:00:05.000");
  CHECK_FALSE(samples[5].sm_clock_mhz.has_value());

  const pid_t pid = sampler.child_pid();
  REQUIRE(pid > 0);
  const Clock::time_point stop_start = Clock::now();
  sampler.stop();
  const auto stop_ms = std::chrono::duration_cast<milliseconds>(Clock::now() - stop_start).count();
  CHECK(stop_ms < 1500);
  CHECK_FALSE(sampler.active());
  CHECK(process_and_group_gone(pid));
  sampler.stop();  // idempotent
  CHECK(sampler.sample_count() == 6);
  CHECK(capture.text().empty());

  std::istringstream arguments(read_file(fake.string() + ".args"));
  std::vector<std::string> args;
  for (std::string line; std::getline(arguments, line);) {
    args.push_back(line);
  }
  const std::vector<std::string> expected = {
      "--query-gpu=timestamp,pstate,clocks.sm,clocks.mem,temperature.gpu,power.draw,"
      "utilization.gpu,clocks_event_reasons.active",
      "--format=csv,noheader,nounits",
      "-i",
      "3",
      "-lms",
      "100"};
  CHECK(args == expected);
}

TEST_CASE("GpuSampler: a child that ignores SIGTERM gets SIGKILL after 2 s") {
  const auto fake = script("fake_stubborn.sh",
                           "trap '' TERM\n"
                           "printf 't, P0, 2055, 8001, 60, 40, 99, 0x0\\n'\n"
                           "while :; do sleep 0.1; done\n");
  const EnvironmentVariable variable("SBMC_NVIDIA_SMI", fake.string());
  pid_t pid = -1;
  long long stop_ms = 0;
  {
    GpuSampler sampler(GpuSampler::Options{0, 100, "test: "});
    REQUIRE(wait_for([&] { return sampler.sample_count() == 1; }, milliseconds(5000)));
    pid = sampler.child_pid();
    const Clock::time_point stop_start = Clock::now();
    sampler.stop();
    stop_ms = std::chrono::duration_cast<milliseconds>(Clock::now() - stop_start).count();
  }
  CHECK(stop_ms >= 1900);
  CHECK(stop_ms < 5000);
  CHECK(process_and_group_gone(pid));
}

TEST_CASE("GpuSampler: the destructor ends the child") {
  const auto fake = script("fake_quiet.sh", "exec sleep 1000\n");
  const EnvironmentVariable variable("SBMC_NVIDIA_SMI", fake.string());
  pid_t pid = -1;
  {
    const GpuSampler sampler(GpuSampler::Options{0, 100, "test: "});
    pid = sampler.child_pid();
    REQUIRE(pid > 0);
  }
  CHECK(process_and_group_gone(pid));
}

TEST_CASE("GpuSampler disabled: no executable, one warning, empty windows") {
  const EnvironmentVariable variable("SBMC_NVIDIA_SMI",
                                     (workdir() / "no-such-nvidia-smi").string());
  StderrCapture capture("stderr_missing.txt");
  const Clock::time_point start = Clock::now();
  GpuSampler sampler(GpuSampler::Options{0, 100, "test: "});
  CHECK_FALSE(sampler.active());
  CHECK(sampler.child_pid() == -1);
  const auto window = sampler.window(start, Clock::now());
  CHECK(window.samples == 0);
  CHECK_FALSE(window.sm_clock_avg_mhz.has_value());
  CHECK_FALSE(window.power_avg_w.has_value());
  sampler.stop();
  const std::string text = capture.text();
  CHECK(count_lines(text) == 1);
  CHECK(text.rfind("test: telemetry disabled: cannot start ", 0) == 0);
}

TEST_CASE("GpuSampler disabled: an executable that exits at once, one warning") {
  const auto fake = script("fake_exit.sh", "exit 0\n");
  const EnvironmentVariable variable("SBMC_NVIDIA_SMI", fake.string());
  StderrCapture capture("stderr_exit.txt");
  const Clock::time_point start = Clock::now();
  GpuSampler sampler(GpuSampler::Options{0, 100, "test: "});
  CHECK(wait_for([&] { return !sampler.active(); }, milliseconds(5000)));
  const pid_t pid = sampler.child_pid();
  CHECK(sampler.sample_count() == 0);
  CHECK(sampler.window(start, Clock::now()).samples == 0);
  sampler.stop();
  CHECK(process_and_group_gone(pid));
  const std::string text = capture.text();
  CHECK(count_lines(text) == 1);
  CHECK(text.rfind("test: telemetry disabled: ", 0) == 0);
  CHECK(text.find("exited without samples") != std::string::npos);
}
