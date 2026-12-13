#include "gpu/dense_gen.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <span>
#include <string_view>
#include <vector>

#include <sbmc/error.hpp>
#include <sbmc/gpu_info.hpp>

#include "gpu/check.hpp"
#include "gpu/resources.hpp"

namespace {

using namespace sbmc;
using namespace sbmc::gpu;

struct Tally {
  int passed = 0;
  int total = 0;
  void check(bool ok, std::string_view label) {
    ++total;
    passed += ok;
    std::cout << label << ": " << (ok ? "PASS" : "FAIL") << '\n';
  }
};

struct Case {
  DenseSpinGlass g;
  std::int64_t begin, end, ld;
};

constexpr Case cases[] = {
    {{1, 0}, 0, 128, 128},         {{5, 3}, 0, 128, 128},      {{1031, 7}, 0, 1031, 1152},
    {{1031, 7}, 500, 1152, 1152},  {{4099, 3}, 0, 4224, 4224}, {{8191, 11}, 4000, 8192, 8192},
    {{20000, 1}, 0, 20096, 20096},
};

void host(Tally& h) {
  const auto invalid = [&](Case c, std::string_view detail) {
    try {
      generate_dense_j_int8(c.g, c.begin, c.end, c.ld, nullptr, nullptr);
      h.check(false, detail);
    } catch (const InvalidArgument& error) {
      h.check(error.what() == std::string("generate_dense_j_int8: ") + std::string(detail), detail);
    }
  };
  invalid({{0, 0}, -1, -2, 0}, "n must be in [1, 2^31 - 1]");
  invalid({{std::int64_t{1} << 31, 0}, 0, 0, 1}, "n must be in [1, 2^31 - 1]");
  invalid({{5, 0}, -1, 8, 4}, "ld must be in [n, 2^31 - 1]");
  invalid({{5, 0}, 0, 0, std::int64_t{1} << 31}, "ld must be in [n, 2^31 - 1]");
  invalid({{5, 0}, -1, 8, 8}, "expected 0 <= row_begin <= row_end <= ld");
  invalid({{5, 0}, 1, 0, 8}, "expected 0 <= row_begin <= row_end <= ld");
  invalid({{5, 0}, 1, 9, 8}, "expected 0 <= row_begin <= row_end <= ld");
  invalid({{5, 0}, 1, 8, 8}, "out must be nonnull for a nonempty panel");
  generate_dense_j_int8({5, 0}, 8, 8, 8, nullptr, nullptr);
  h.check(true, "H empty panel");
}

bool compare(const Case& c, const Stream& stream) {
  constexpr std::size_t guard = 4096;
  constexpr std::int8_t marker = 0x6d;
  const auto count = static_cast<std::size_t>((c.end - c.begin) * c.ld);
  DeviceBuffer<std::int8_t> device(count + guard);
  SBMC_CUDA_CHECK(cudaMemsetAsync(device.data(), marker, device.size(), stream.get()));
  generate_dense_j_int8(c.g, c.begin, c.end, c.ld, device.data(), stream.get());
  std::vector<std::int8_t> got(device.size());
  copy_to_host_async(std::span(got), device, stream);
  std::vector<std::int8_t> expected(count);
  dense_rows_int8(c.g, c.begin, c.end, c.ld, expected);
  SBMC_CUDA_CHECK(cudaStreamSynchronize(stream.get()));
  return std::equal(expected.begin(), expected.end(), got.begin()) &&
         std::all_of(got.begin() + count, got.end(), [&](auto x) { return x == marker; });
}

void performance(const Stream& stream) {
  const Case c = cases[6];
  const auto count = static_cast<std::size_t>((c.end - c.begin) * c.ld);
  DeviceBuffer<std::int8_t> device(count);
  std::vector<std::int8_t> host(count);
  std::array<double, 5> gpu_ms{}, host_ms{};
  EventTimer timer;
  for (std::size_t k = 0; k < gpu_ms.size(); ++k) {
    timer.start(stream.get());
    generate_dense_j_int8(c.g, c.begin, c.end, c.ld, device.data(), stream.get());
    timer.stop(stream.get());
    gpu_ms[k] = timer.elapsed_ms();
    const auto start = std::chrono::steady_clock::now();
    dense_rows_int8(c.g, c.begin, c.end, c.ld, host);
    copy_to_device_async(device, std::span<const std::int8_t>(host), stream);
    SBMC_CUDA_CHECK(cudaStreamSynchronize(stream.get()));
    host_ms[k] =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
  }
  std::sort(gpu_ms.begin(), gpu_ms.end());
  std::sort(host_ms.begin(), host_ms.end());
  std::cout << "INFO DENSE_GEN n=20000 device_ms=" << gpu_ms[2] << " host_ms=" << host_ms[2]
            << " speedup=" << host_ms[2] / gpu_ms[2] << '\n';
}

}  // namespace

int main() {
  Tally h, d, p;
  try {
    host(h);
  } catch (const std::exception& error) {
    h.check(false, error.what());
  }
  const bool has_gpu = sbmc::gpu_device_count() != 0;
  if (has_gpu) {
    try {
      const Stream stream;
      for (const auto& c : cases) {
        const auto label = "D n=" + std::to_string(c.g.n) + " begin=" + std::to_string(c.begin);
        try {
          d.check(compare(c, stream), label);
        } catch (const std::exception& error) {
          d.check(false, label + " " + error.what());
        }
      }
      if (d.total == d.passed) {
        performance(stream);
        p.check(true, "P timing");
      }
    } catch (const std::exception& error) {
      p.check(false, error.what());
    }
  }
  const bool failed = h.total != h.passed || d.total != d.passed || p.total != p.passed;
  std::cout << "DENSE_GEN_SUMMARY: H=" << h.passed << "/" << h.total << " D=" << d.passed << "/"
            << d.total << " P=" << p.passed << "/" << p.total << '\n';
  std::cout << "DENSE_GEN_VERDICT: " << (failed ? "FAIL" : has_gpu ? "PASS" : "SKIP") << '\n';
  return failed ? 1 : has_gpu ? 0 : 77;
}
