// GpuSampler (src/gpu/gpu_sampler.hpp): nvidia-smi as a child process, its lines read by a
// thread. POSIX only.
#include "gpu/gpu_sampler.hpp"

#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>

extern char** environ;

namespace sbmc::gpu {
namespace {

constexpr std::size_t kFields = 8;

std::string_view trim(std::string_view text) {
  const auto first = text.find_first_not_of(" \t\r");
  if (first == std::string_view::npos) {
    return {};
  }
  const auto last = text.find_last_not_of(" \t\r");
  return text.substr(first, last - first + 1);
}

// "[N/A]", "N/A", "[Not Supported]", any value in brackets, or nothing.
bool missing(std::string_view value) {
  return value.empty() || value == "N/A" ||
         (value.size() >= 2 && value.front() == '[' && value.back() == ']');
}

std::optional<double> number(std::string_view value) {
  if (missing(value)) {
    return std::nullopt;
  }
  double result = 0.0;
  const auto [end, error] = std::from_chars(value.data(), value.data() + value.size(), result);
  if (error != std::errc{} || end != value.data() + value.size()) {
    return std::nullopt;
  }
  return result;
}

std::optional<std::uint64_t> hex_mask(std::string_view value) {
  if (missing(value)) {
    return std::nullopt;
  }
  if (value.size() > 2 && value[0] == '0' && (value[1] == 'x' || value[1] == 'X')) {
    value.remove_prefix(2);
  }
  std::uint64_t result = 0;
  const auto [end, error] = std::from_chars(value.data(), value.data() + value.size(), result, 16);
  if (value.empty() || error != std::errc{} || end != value.data() + value.size()) {
    return std::nullopt;
  }
  return result;
}

void close_fd(int& fd) noexcept {
  if (fd >= 0) {
    (void)::close(fd);
    fd = -1;
  }
}

}  // namespace

std::optional<TelemetrySample> parse_telemetry_line(std::string_view line, SteadyTime arrival) {
  if (!line.empty() && line.back() == '\r') {
    line.remove_suffix(1);
  }
  std::array<std::string_view, kFields> fields{};
  std::size_t count = 0;
  std::size_t start = 0;
  for (;;) {
    const std::size_t comma = line.find(',', start);
    const std::string_view field = line.substr(
        start, comma == std::string_view::npos ? std::string_view::npos : comma - start);
    if (count == kFields) {
      return std::nullopt;
    }
    fields[count++] = trim(field);
    if (comma == std::string_view::npos) {
      break;
    }
    start = comma + 1;
  }
  if (count != kFields) {
    return std::nullopt;
  }
  TelemetrySample sample;
  sample.arrival = arrival;
  if (!missing(fields[0])) {
    sample.timestamp = std::string(fields[0]);
  }
  if (!missing(fields[1])) {
    sample.pstate = std::string(fields[1]);
  }
  sample.sm_clock_mhz = number(fields[2]);
  sample.memory_clock_mhz = number(fields[3]);
  sample.temperature_c = number(fields[4]);
  sample.power_w = number(fields[5]);
  sample.utilization_percent = number(fields[6]);
  sample.clock_event_reasons = hex_mask(fields[7]);
  return sample;
}

TelemetryWindow summarize_window(std::span<const TelemetrySample> samples, SteadyTime first,
                                 SteadyTime last, std::chrono::milliseconds tail) {
  TelemetryWindow window;
  double clock_sum = 0.0;
  int clock_count = 0;
  double power_sum = 0.0;
  int power_count = 0;
  std::vector<std::string> pstates;
  for (const TelemetrySample& sample : samples) {
    if (sample.arrival < first || sample.arrival > last + tail) {
      continue;
    }
    ++window.samples;
    if (sample.sm_clock_mhz) {
      clock_sum += *sample.sm_clock_mhz;
      ++clock_count;
      window.sm_clock_min_mhz = window.sm_clock_min_mhz
                                    ? std::min(*window.sm_clock_min_mhz, *sample.sm_clock_mhz)
                                    : *sample.sm_clock_mhz;
    }
    if (sample.temperature_c) {
      window.temp_max_c = window.temp_max_c ? std::max(*window.temp_max_c, *sample.temperature_c)
                                            : *sample.temperature_c;
    }
    if (sample.power_w) {
      power_sum += *sample.power_w;
      ++power_count;
    }
    if (!sample.pstate.empty() &&
        std::find(pstates.begin(), pstates.end(), sample.pstate) == pstates.end()) {
      pstates.push_back(sample.pstate);
    }
    if (sample.clock_event_reasons) {
      window.clock_event_reasons =
          window.clock_event_reasons.value_or(0) | *sample.clock_event_reasons;
    }
  }
  if (clock_count > 0) {
    window.sm_clock_avg_mhz = clock_sum / clock_count;
  }
  if (power_count > 0) {
    window.power_avg_w = power_sum / power_count;
  }
  for (const std::string& pstate : pstates) {
    window.pstates += (window.pstates.empty() ? "" : ";") + pstate;
  }
  return window;
}

std::string format_event_reasons(std::uint64_t mask) {
  std::array<char, 32> text{};
  std::snprintf(text.data(), text.size(), "0x%016llx", static_cast<unsigned long long>(mask));
  return text.data();
}

GpuSampler::GpuSampler(Options options) : options_(std::move(options)) {
  const char* const configured = std::getenv("SBMC_NVIDIA_SMI");
  executable_ = (configured != nullptr && configured[0] != '\0') ? configured : "nvidia-smi";
  const std::string query = "--query-gpu=" + std::string(kTelemetryQuery);
  const std::string device = std::to_string(options_.device);
  const std::string period = std::to_string(options_.period_ms);
  std::array<std::string, 7> arguments = {
      executable_, query, "--format=csv,noheader,nounits", "-i", device, "-lms", period};
  std::array<char*, 8> argv{};
  for (std::size_t k = 0; k < arguments.size(); ++k) {
    argv[k] = arguments[k].data();
  }

  std::array<int, 2> output{-1, -1};
  std::array<int, 2> wake{-1, -1};
  if (::pipe2(output.data(), O_CLOEXEC) != 0 || ::pipe2(wake.data(), O_CLOEXEC) != 0) {
    const int error = errno;
    close_fd(output[0]);
    close_fd(output[1]);
    close_fd(wake[0]);
    close_fd(wake[1]);
    warn_once(options_.warning_prefix + "telemetry disabled: pipe failed: " + std::strerror(error));
    return;
  }

  posix_spawn_file_actions_t actions;
  posix_spawnattr_t attributes;
  posix_spawn_file_actions_init(&actions);
  posix_spawnattr_init(&attributes);
  posix_spawn_file_actions_addopen(&actions, STDIN_FILENO, "/dev/null", O_RDONLY, 0);
  posix_spawn_file_actions_adddup2(&actions, output[1], STDOUT_FILENO);
  posix_spawn_file_actions_addopen(&actions, STDERR_FILENO, "/dev/null", O_WRONLY, 0);
  sigset_t defaults;
  sigemptyset(&defaults);
  for (const int signal : {SIGTERM, SIGINT, SIGPIPE, SIGHUP, SIGQUIT}) {
    sigaddset(&defaults, signal);
  }
  sigset_t mask;
  sigemptyset(&mask);
  posix_spawnattr_setsigdefault(&attributes, &defaults);
  posix_spawnattr_setsigmask(&attributes, &mask);
  posix_spawnattr_setpgroup(&attributes, 0);
  posix_spawnattr_setflags(
      &attributes,
      static_cast<short>(POSIX_SPAWN_SETPGROUP | POSIX_SPAWN_SETSIGDEF | POSIX_SPAWN_SETSIGMASK));
  pid_t pid = -1;
  const int status =
      ::posix_spawnp(&pid, executable_.c_str(), &actions, &attributes, argv.data(), environ);
  posix_spawn_file_actions_destroy(&actions);
  posix_spawnattr_destroy(&attributes);
  close_fd(output[1]);
  if (status != 0) {
    close_fd(output[0]);
    close_fd(wake[0]);
    close_fd(wake[1]);
    warn_once(options_.warning_prefix + "telemetry disabled: cannot start " + executable_ + ": " +
              std::strerror(status));
    return;
  }
  child_ = pid;
  read_fd_ = output[0];
  wake_read_fd_ = wake[0];
  wake_write_fd_ = wake[1];
  active_.store(true);
  try {
    reader_ = std::thread(&GpuSampler::read_loop, this);
  } catch (const std::exception& error) {
    active_.store(false);
    stop();
    warn_once(options_.warning_prefix +
              "telemetry disabled: cannot start the reader thread: " + error.what());
  }
}

GpuSampler::~GpuSampler() {
  stop();
}

void GpuSampler::warn_once(const std::string& message) noexcept {
  if (!warned_.exchange(true)) {
    std::fprintf(stderr, "%s\n", message.c_str());
    std::fflush(stderr);
  }
}

void GpuSampler::read_loop() noexcept {
  try {
    std::string pending;
    std::array<char, 4096> chunk{};
    std::array<pollfd, 2> fds{};
    fds[0] = {read_fd_, POLLIN, 0};
    fds[1] = {wake_read_fd_, POLLIN, 0};
    for (;;) {
      if (::poll(fds.data(), fds.size(), -1) < 0) {
        if (errno == EINTR) {
          continue;
        }
        break;
      }
      if (fds[1].revents != 0) {
        break;  // stop() asked to end
      }
      if (fds[0].revents == 0) {
        continue;
      }
      const ssize_t count = ::read(read_fd_, chunk.data(), chunk.size());
      if (count < 0) {
        if (errno == EINTR) {
          continue;
        }
        break;
      }
      if (count == 0) {
        break;  // end of file: the child exited
      }
      pending.append(chunk.data(), static_cast<std::size_t>(count));
      std::size_t newline = 0;
      while ((newline = pending.find('\n')) != std::string::npos) {
        const SteadyTime arrival = std::chrono::steady_clock::now();
        std::optional<TelemetrySample> sample =
            parse_telemetry_line(std::string_view(pending).substr(0, newline), arrival);
        pending.erase(0, newline + 1);
        if (sample) {
          const std::lock_guard<std::mutex> lock(mutex_);
          samples_.push_back(std::move(*sample));
        }
      }
    }
  } catch (...) {
    // Memory exhausted while storing a sample: the samples received so far stay.
  }
  active_.store(false);
  if (!stopping_.load()) {
    if (sample_count() == 0) {
      warn_once(options_.warning_prefix + "telemetry disabled: " + executable_ +
                " exited without samples");
    } else {
      warn_once(options_.warning_prefix + "telemetry stopped: " + executable_ + " exited");
    }
  }
}

void GpuSampler::stop() noexcept {
  stopping_.store(true);
  if (child_ > 0 && !reaped_) {
    (void)::kill(-child_, SIGTERM);
    const auto deadline = std::chrono::steady_clock::now() + kKillDelay;
    int status = 0;
    while (!reaped_) {
      const pid_t result = ::waitpid(child_, &status, WNOHANG);
      if (result == child_ || (result < 0 && errno != EINTR)) {
        reaped_ = true;
        break;
      }
      if (std::chrono::steady_clock::now() >= deadline) {
        break;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    if (!reaped_) {
      (void)::kill(-child_, SIGKILL);
      while (::waitpid(child_, &status, 0) < 0 && errno == EINTR) {
      }
      reaped_ = true;
    }
  }
  if (wake_write_fd_ >= 0) {
    const char byte = 'x';
    (void)!::write(wake_write_fd_, &byte, 1);
  }
  if (reader_.joinable()) {
    reader_.join();
  }
  active_.store(false);
  close_fd(read_fd_);
  close_fd(wake_read_fd_);
  close_fd(wake_write_fd_);
}

std::size_t GpuSampler::sample_count() const {
  const std::lock_guard<std::mutex> lock(mutex_);
  return samples_.size();
}

std::vector<TelemetrySample> GpuSampler::samples() const {
  const std::lock_guard<std::mutex> lock(mutex_);
  return samples_;
}

TelemetryWindow GpuSampler::window(SteadyTime first, SteadyTime last) const {
  const std::lock_guard<std::mutex> lock(mutex_);
  return summarize_window(samples_, first, last, kWindowTail);
}

}  // namespace sbmc::gpu
