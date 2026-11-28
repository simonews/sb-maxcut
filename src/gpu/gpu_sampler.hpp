// Telemetry of a GPU during a measurement (phase 08, decision U4): nvidia-smi of WSL as a child
// process, sampled every 100 ms.
//
// GpuSampler starts, with posix_spawnp and a pipe on its stdout,
//   nvidia-smi --query-gpu=timestamp,pstate,clocks.sm,clocks.mem,temperature.gpu,power.draw,
//              utilization.gpu,clocks_event_reasons.active --format=csv,noheader,nounits
//              -i <device> -lms <period>
// (the executable is $SBMC_NVIDIA_SMI when set and not empty, otherwise nvidia-smi from the PATH;
// stdin and stderr of the child are /dev/null; the child runs in its own process group). A thread
// reads the lines and stamps each one with std::chrono::steady_clock at its arrival; a line that
// does not have the 8 fields is ignored. stop(), also called by the destructor, sends SIGTERM to
// the process group of the child, SIGKILL after 2 s, waits for the child (no zombie) and joins the
// thread.
//
// window(t_a, t_b) aggregates the samples arrived in [t_a, t_b + 150 ms]: the tail covers the
// delay between a reading of nvidia-smi and its arrival. A field that is N/A ("[N/A]", "N/A",
// "[Not Supported]", any other value in brackets) or empty is missing in that sample; an aggregate
// without values is empty (std::nullopt, an empty field of the CSV).
//
// Telemetry never stops a measurement: when nvidia-smi cannot be started, or exits before the
// first sample, the sampler is disabled (active() false, every window empty) and writes one
// warning on stderr, prefixed by Options::warning_prefix; a later exit gives one warning too, and
// the samples already received stay. No exception leaves the constructor, stop() or window()
// because of nvidia-smi.
//
// Host code for Linux (POSIX), without CUDA; internal header of sbmc_gpu.
#pragma once

#include <sys/types.h>

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace sbmc::gpu {

using SteadyTime = std::chrono::steady_clock::time_point;

// The fields of the query, in order.
inline constexpr std::string_view kTelemetryQuery =
    "timestamp,pstate,clocks.sm,clocks.mem,temperature.gpu,power.draw,utilization.gpu,"
    "clocks_event_reasons.active";

struct TelemetrySample {
  SteadyTime arrival{};
  std::string timestamp;  // as printed by nvidia-smi; empty when N/A
  std::string pstate;     // "P0" ...; empty when N/A
  std::optional<double> sm_clock_mhz;
  std::optional<double> memory_clock_mhz;
  std::optional<double> temperature_c;
  std::optional<double> power_w;
  std::optional<double> utilization_percent;
  std::optional<std::uint64_t> clock_event_reasons;  // bit mask of clocks_event_reasons.active
};

struct TelemetryWindow {
  int samples = 0;  // samples arrived in the window, also those with missing fields
  std::optional<double> sm_clock_avg_mhz;
  std::optional<double> sm_clock_min_mhz;
  std::optional<double> temp_max_c;
  std::optional<double> power_avg_w;
  std::string pstates;  // distinct pstates in order of appearance, joined by ';'; empty: none
  std::optional<std::uint64_t> clock_event_reasons;  // OR of the masks
};

// One line of the query (fields separated by ',', spaces around them ignored, a trailing '\r'
// removed); std::nullopt when it does not have exactly 8 fields.
std::optional<TelemetrySample> parse_telemetry_line(std::string_view line, SteadyTime arrival);

// Aggregates of the samples with first <= arrival <= last + tail.
TelemetryWindow summarize_window(std::span<const TelemetrySample> samples, SteadyTime first,
                                 SteadyTime last,
                                 std::chrono::milliseconds tail = std::chrono::milliseconds(150));

// "0x%016x", the format of nvidia-smi for the masks of clocks_event_reasons.
std::string format_event_reasons(std::uint64_t mask);

class GpuSampler {
 public:
  struct Options {
    int device = 0;
    int period_ms = 100;
    std::string warning_prefix = "sbmc: ";
  };

  static constexpr std::chrono::milliseconds kWindowTail{150};
  static constexpr std::chrono::milliseconds kKillDelay{2000};

  explicit GpuSampler(Options options);
  ~GpuSampler();

  GpuSampler(const GpuSampler&) = delete;
  GpuSampler& operator=(const GpuSampler&) = delete;
  GpuSampler(GpuSampler&&) = delete;
  GpuSampler& operator=(GpuSampler&&) = delete;

  // Ends the child and the thread; idempotent, noexcept.
  void stop() noexcept;

  // false when disabled (not started, or exited before the first sample).
  bool active() const noexcept { return active_.load(); }
  // The PID of the child (-1 when none was started), for the tests.
  pid_t child_pid() const noexcept { return child_; }
  // The executable that was started (or that could not be started).
  const std::string& executable() const noexcept { return executable_; }

  std::size_t sample_count() const;
  std::vector<TelemetrySample> samples() const;
  TelemetryWindow window(SteadyTime first, SteadyTime last) const;

 private:
  void read_loop() noexcept;
  void warn_once(const std::string& message) noexcept;

  Options options_;
  std::string executable_;
  pid_t child_ = -1;
  bool reaped_ = false;
  int read_fd_ = -1;
  int wake_read_fd_ = -1;
  int wake_write_fd_ = -1;
  std::thread reader_;
  std::atomic<bool> active_{false};
  std::atomic<bool> stopping_{false};
  std::atomic<bool> warned_{false};
  mutable std::mutex mutex_;
  std::vector<TelemetrySample> samples_;
};

}  // namespace sbmc::gpu
