// O1: host plans and preconditions, exact G2 comparisons and an optional large field probe.
#include <algorithm>
#include <bit>
#include <charconv>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include <sbmc/error.hpp>
#include <sbmc/gpu_info.hpp>
#include <sbmc/rudy.hpp>
#include <sbmc/sb_gpu.hpp>

#include "gpu/sb_fp32.hpp"
#include "gpu/sb_stream.hpp"

namespace {
using namespace sbmc;
using namespace sbmc::gpu;

enum Part { H, EQ, REP, CHK, G4, BIG };
constexpr const char* labels[] = {"H", "EQ", "REP", "CHK", "G4", "BIG"};
int passed[6]{}, total[6]{};

void require(bool ok, const std::string& reason) {
  if (!ok) {
    throw std::runtime_error(reason);
  }
}

template <class Fn>
void test(Part part, const std::string& label, Fn fn) {
  ++total[part];
  try {
    fn();
    ++passed[part];
  } catch (const std::exception& e) {
    std::printf("%s %s: FAIL (%s)\n", labels[part], label.c_str(), e.what());
  }
}

bool same_bits(const std::vector<float>& a, const std::vector<float>& b) {
  return a.size() == b.size() &&
         (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0);
}

void equal_results(const SbResult& a, const SbResult& b) {
  require(a.n == b.n && a.replicas == b.replicas && a.steps == b.steps &&
              a.first_replica == b.first_replica && a.total_weight == b.total_weight &&
              std::bit_cast<std::uint32_t>(a.c0) == std::bit_cast<std::uint32_t>(b.c0),
          "metadata");
  require(a.trace_steps == b.trace_steps && same_bits(a.trace_x, b.trace_x) &&
              same_bits(a.trace_y, b.trace_y),
          "trace");
  require(a.best_spins == b.best_spins, "best spins");
  require(same_bits(a.final_x, b.final_x), "final_x");
  require(same_bits(a.final_y, b.final_y), "final_y");
  require(a.per_replica.size() == b.per_replica.size(), "replica count");
  for (std::size_t k = 0; k < a.per_replica.size(); ++k) {
    const auto& x = a.per_replica[k];
    const auto& y = b.per_replica[k];
    require(x.best_energy == y.best_energy && x.best_cut == y.best_cut &&
                x.best_step == y.best_step && x.final_cut == y.final_cut,
            "replica " + std::to_string(k));
  }
}

void host() {
  test(H, "defaults", [] {
    const SbGpuOptions o;
    const SbGpuReport r;
    require(o.stream_buffers == 2 && o.stream_panel_bytes == (1 << 28) &&
                o.stream_resident_bytes == -1 && r.stream_panels == 0 && r.stream_panel_rows == 0 &&
                r.stream_resident_panels == 0 && r.stream_buffers == 0 &&
                r.stream_pinned_bytes == 0 && r.stream_copy_ms == 0 && r.stream_panel_ms == 0,
            "defaults");
  });
  constexpr std::int64_t matrix = 1024 * 1024, full = 256 * 1024;
  constexpr auto base = 96 * matrix + 15 * 1024 * 2 + 29 * 2 + 4 * 3;
  constexpr auto room = base + (256LL << 20);
  const auto check = [&](std::int64_t cap, std::int64_t free, int k, int slots) {
    test(H, "plan k=" + std::to_string(k), [&] {
      const auto p = sb_stream_plan(1024, 2, 3, full, 2, cap, free);
      require(p.panel_rows == 256 && p.panels == 4 && !p.rest_rows && p.resident_panels == k &&
                  p.buffers == slots && p.resident_bytes == k * full &&
                  p.pinned_bytes == matrix - k * full &&
                  p.device_bytes == base + (k + slots) * full,
              "placement or device budget");
    });
  };
  check(-1, room + matrix, 4, 0);
  check(-1, room + full * 3, 1, 2);
  check(-1, room + full * 3 - 1, 0, 2);
  check(-1, 0, 0, 2);
  check(matrix - 1, 0, 3, 2);
  check(matrix, 0, 4, 0);
  test(H, "rest and saturation", [] {
    const auto p = sb_stream_plan(1024, 2, 3, 384 * 1024 + 17, 3, 2 * 384 * 1024, 0);
    require(p.panel_rows == 384 && p.panels == 3 && p.rest_rows == 256 && p.resident_panels == 2 &&
                p.pinned_bytes == 256 * 1024 && p.buffers == 3 &&
                p.device_bytes == base + 5 * 384 * 1024,
            "short panel");
    const auto huge = sb_stream_plan(1 << 30, INT32_MAX, INT32_MAX, 1, 3, INT64_MAX, 0);
    require(huge.device_bytes == INT64_MAX, "saturated bytes");
  });
  const auto bad = [](std::int64_t n, int r, int m, std::int64_t p, int b, int k, int free) {
    test(H, "bad plan", [&] {
      try {
        sb_stream_plan(n, r, m, p, b, k, free);
      } catch (const InvalidArgument& e) {
        require(std::string_view(e.what()).starts_with("sb_stream_plan: "), e.what());
        return;
      }
      throw std::runtime_error("invalid plan accepted");
    });
  };
  bad(0, 1, 1, 1, 2, 0, 0);
  bad(129, 1, 1, 1, 2, 0, 0);
  bad(1LL << 31, 1, 1, 1, 2, 0, 0);
  bad(128, 0, 1, 1, 2, 0, 0);
  bad(128, 1, 0, 1, 2, 0, 0);
  bad(128, 1, 1, 0, 2, 0, 0);
  bad(128, 1, 1, (1 << 30) + 1, 2, 0, 0);
  bad(128, 1, 1, 1, 1, 0, 0);
  bad(128, 1, 1, 1, 2, -2, 0);
  bad(128, 1, 1, 1, 2, -1, -1);

  SbParams p;
  SbGpuOptions o;
  Instance inst = Graph{128, {{0, 1, 128}}};
  const auto reject = [&](const std::string& reason) {
    test(H, reason, [&] {
      try {
        run_sb_gpu_stream(inst, p, o, 1);
      } catch (const InvalidArgument& e) {
        require("run_sb_gpu_stream: " + reason == e.what(), e.what());
        return;
      }
      throw std::runtime_error("expected InvalidArgument");
    });
  };
  p.replicas = 0;
  p.algorithm = SbAlgorithm::ballistic;
  o.device = o.check_threads = -1;
  o.lt_candidates = o.stream_buffers = 0;
  o.stream_panel_bytes = 0;
  o.stream_resident_bytes = -2;
  o.cuda_graph = true;
  reject("replicas = 0 must be at least 1");
  p.replicas = 4194304;
  reject("only dSB (bSB on the GPU: phase 18)");
  p.algorithm = SbAlgorithm::discrete;
  reject("device = -1 must be >= 0");
  o.device = 0;
  reject("check_threads = -1 must be >= 0 (0: the default number of OpenMP threads)");
  o.check_threads = 0;
  reject("lt_candidates = 0 is outside [1, 8]");
  o.lt_candidates = 1;
  reject("stream_panel_bytes = 0 is outside [1, 2^30]");
  o.stream_panel_bytes = (1 << 30) + 1;
  reject("stream_panel_bytes = 1073741825 is outside [1, 2^30]");
  o.stream_panel_bytes = 1;
  reject("stream_buffers = 0 must be 2 or 3");
  o.stream_buffers = 2;
  reject("stream_resident_bytes = -2 must be -1 (auto), 0 or positive");
  o.stream_resident_bytes = -1;
  reject("cuda_graph is not supported (copies run on a second stream)");
  o.cuda_graph = false;
  reject("edge 0 (u = 0, v = 1, w = 128): weights must fit in INT8 (|w| <= 127)");
  inst = Graph{128, {}};
  reject("4 N_pad R = 2147483648 exceeds 2^31 - 1 (cuBLASLt spans of the field, phase 16)");
  inst = Graph{100000, {}};
  p.replicas = 8192;
  reject("4 N_pad R = 3279945728 exceeds 2^31 - 1 (cuBLASLt spans of the field, phase 16)");
}

void comparisons(const Instance& inst, const std::string& label, bool large) {
  const auto n = sb_fp32_padded(num_spins(inst));
  const auto panel = n * 384;
  // R, M, panel budget, slots and residence. Include a short panel in both placements.
  struct Case {
    int r, m;
    std::int64_t bytes;
    int buffers;
    std::int64_t resident;
  };
  const Case cases[] = {{1, 1, 1, 2, 128 * n},     {130, 2, panel, 3, 0}, {33, 2, 1LL << 28, 2, -1},
                        {33, 97, panel, 3, panel}, {130, 97, 1, 3, 0},    {1, 2, panel, 2, n * n},
                        {33, 1, 1LL << 28, 3, 0}};
  for (const auto& c : cases) {
    if (large && c.m > 2) {
      continue;
    }
    const auto name = label + " R=" + std::to_string(c.r) + " M=" + std::to_string(c.m) +
                      " B=" + std::to_string(c.bytes) + " cap=" + std::to_string(c.resident);
    SbParams p;
    p.replicas = c.r;
    p.steps = c.m;
    p.first_replica = 7;
    p.dt = 0.5f;
    p.seed = 1;
    SbGpuOptions o;
    o.stream_panel_bytes = c.bytes;
    o.stream_buffers = c.buffers;
    o.stream_resident_bytes = c.resident;
    SbGpuReport report;
    o.report = &report;
    test(EQ, name, [&] {
      const int trace = std::min(p.steps, 2);
      const auto ref = run_sb_gpu_int8(inst, p, o, trace);
      require(report.stream_panels == 0 && report.stream_buffers == 0, "G2 report");
      equal_results(ref, run_sb_gpu_stream(inst, p, o, trace));
      const auto plan = sb_stream_plan(n, c.r, c.m, c.bytes, c.buffers, c.resident, INT64_MAX);
      require(report.product == "lt_int8_stream" && report.stream_panels == plan.panels &&
                  report.stream_panel_rows == plan.panel_rows && report.stream_panel_ms > 0 &&
                  (report.stream_copy_ms > 0) == (report.stream_buffers != 0) &&
                  (report.algorithm.find(" rest=") != std::string::npos) == (plan.rest_rows > 0),
              "product or timing");
      if (c.resident >= 0) {
        require(report.stream_resident_panels == plan.resident_panels &&
                    report.stream_buffers == plan.buffers &&
                    report.stream_pinned_bytes == plan.pinned_bytes,
                "placement");
      }
    });
  }
}

void repeated(const Instance& inst) {
  SbParams p;
  p.replicas = 33;
  p.steps = 17;
  SbGpuOptions o;
  o.stream_panel_bytes = 1;
  o.stream_resident_bytes = 0;
  test(REP, "repeated", [&] {
    const auto first = run_sb_gpu_stream(inst, p, o);
    equal_results(first, run_sb_gpu_stream(inst, p, o));
  });
  test(CHK, "device and host", [&] {
    o.keep_final_state = false;
    const auto device = run_sb_gpu_stream(inst, p, o);
    require(device.final_x.empty() && device.final_y.empty(), "unexpected state");
    o.check = SbGpuCheck::host;
    equal_results(device, run_sb_gpu_stream(inst, p, o));
    equal_results(device, run_sb_gpu_int8(inst, p, o));
  });
}

// Sample padded panel boundaries as well as the final real row. No O(n^2) host reference.
void big(std::int64_t n) {
  const auto ld = sb_fp32_padded(n);
  const Instance inst = DenseSpinGlass{n, 1};
  SbParams p;
  p.replicas = 8;
  SbGpuOptions o;
  auto plan = StreamProduct::check_instance(inst, o);
  StreamProduct::check_shape(plan, ld, p);
  Stream stream;
  StreamProduct product(inst, plan, ld, p.replicas, o, {}, stream.get());
  std::vector<std::int8_t> signs(ld * p.replicas);
  std::mt19937 rng(1);
  for (int r = 0; r < p.replicas; ++r) {
    for (std::int64_t i = 0; i < n; ++i) {
      signs[r * ld + i] = (rng() & 1) ? 1 : -1;
    }
  }
  DeviceBuffer<std::int8_t> s(signs.size());
  DeviceBuffer<std::int32_t> f(signs.size());
  copy_to_device_async(s, std::span<const std::int8_t>(signs), stream);
  SBMC_CUDA_CHECK(cudaStreamSynchronize(stream.get()));
  product.prepare(s.data(), f.data());
  product.run(s.data(), f.data());
  std::vector<std::int32_t> got(signs.size());
  copy_to_host_async(std::span<std::int32_t>(got), f, stream);
  SBMC_CUDA_CHECK(cudaStreamSynchronize(stream.get()));
  const auto report = product.report();
  std::set<std::int64_t> rows{n - 1};
  for (std::int64_t i = 0; i < ld; i += report.stream_panel_rows) {
    rows.insert(i);
    rows.insert(std::min(i + report.stream_panel_rows, ld) - 1);
  }
  require(rows.size() <= 512, "more than 512 panel boundary rows");
  while (rows.size() < 512) {
    rows.insert(rng() % n);
  }
  std::vector<std::int8_t> row(ld);
  int errors = 0;
  for (auto i : rows) {
    dense_rows_int8(inst, i, i + 1, ld, row);
    for (int r = 0; r < p.replicas; ++r) {
      std::int32_t sum = 0;
      for (std::int64_t j = 0; j < ld; ++j) {
        sum += row[j] * signs[r * ld + j];
      }
      errors += sum != got[r * ld + i];
    }
  }
  std::printf(
      "STREAM_BIG n=%lld panels=%lld resident=%lld pinned_bytes=%lld rows=512 "
      "mismatches=%d: %s\n",
      static_cast<long long>(n), static_cast<long long>(report.stream_panels),
      static_cast<long long>(report.stream_resident_panels),
      static_cast<long long>(report.stream_pinned_bytes), errors, errors ? "FAIL" : "OK");
  require(!errors, "field mismatch");
}

int summary(int status) {
  std::printf("SB_STREAM_SUMMARY:");
  for (auto part : {H, EQ, REP, CHK, G4, BIG}) {
    std::printf(" %s=%d/%d", labels[part], passed[part], total[part]);
    if (status != 3 && passed[part] != total[part]) {
      status = 1;
    }
  }
  std::printf("\nSB_STREAM_VERDICT: %s\n", status == 77 ? "SKIP" : status ? "FAIL" : "PASS");
  return status;
}
}  // namespace

int main() {
  try {
    host();
    if (passed[H] != total[H]) {
      return summary(1);
    }
    if (!sbmc::gpu_device_count()) {
      return summary(77);
    }
    if (const char* value = std::getenv("SBMC_STREAM_BIG")) {
      std::int64_t n = 0;
      const auto end = value + std::strlen(value);
      const auto parsed = std::from_chars(value, end, n);
      require(parsed.ec == std::errc{} && parsed.ptr == end && n >= 512 && n <= INT32_MAX,
              "invalid SBMC_STREAM_BIG");
      ++total[BIG];
      try {
        big(n);
        ++passed[BIG];
      } catch (const sbmc::GpuError& e) {
        if (!(e.library() == "CUDA" && e.code() == cudaErrorMemoryAllocation) &&
            e.name() != "CUBLAS_STATUS_ALLOC_FAILED" &&
            e.expression().find("cudaMallocHost") == std::string::npos) {
          throw;
        }
        std::printf("STREAM_BIG n=%s: ALLOC %s\n", value, e.what());
        return summary(3);
      } catch (const std::bad_alloc& e) {
        std::printf("STREAM_BIG n=%s: ALLOC %s\n", value, e.what());
        return summary(3);
      }
    } else {
      const auto g22 = sbmc::read_rudy(std::string(SBMC_DATA_DIR) + "/gset/G22");
      comparisons(g22, "G22", false);
      comparisons(sbmc::read_rudy(std::string(SBMC_DATA_DIR) + "/gset/G81"), "G81", true);
      comparisons(sbmc::DenseSpinGlass{3001, 1}, "dense3001", false);
      comparisons(sbmc::DenseSpinGlass{8000, 1}, "dense8000", false);
      test(G4, "dense40000", [] {
        const sbmc::Instance inst = sbmc::DenseSpinGlass{40000, 1};
        sbmc::SbParams p;
        p.replicas = 33;
        p.steps = 2;
        p.first_replica = 7;
        const auto ref = sbmc::gpu::run_sb_gpu_stream(inst, p, {});
        equal_results(ref, sbmc::gpu::run_sb_gpu_bits(inst, p, {}));
      });
      repeated(g22);
      repeated(sbmc::DenseSpinGlass{3001, 1});
    }
    return summary(0);
  } catch (const std::exception& e) {
    std::printf("ERROR %s\n", e.what());
    return summary(1);
  }
}
