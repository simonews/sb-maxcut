// G9. Host tests run before skip 77. SBMC_BMMA_QUICK=1 selects one tail field
// per supported specialization for memcheck and racecheck, without library kernels.
#include <cuda_runtime.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include <sbmc/error.hpp>
#include <sbmc/gpu_info.hpp>
#include <sbmc/sb_sequential.hpp>

#include "gpu/check.hpp"
#include "gpu/sb_bmma.hpp"
#include "gpu/sb_fp32.hpp"

namespace {
using namespace sbmc;
using namespace sbmc::gpu;
namespace kernels = sbmc::gpu::detail;

void require(bool ok, const std::string& message) {
  if (!ok) {
    throw std::runtime_error(message);
  }
}

// Assemble the warp registers, then emulate the hardware cross-lane dot products.
// Output lane 4g+t reads A from lanes 4g+p and B from 4(2t+q)+p, for p in [0,4).
void emulate(const SbBmmaConfig& tile, int words, int replicas) {
  std::mt19937 rng(731 + words);
  const bool wide = tile.form == BmmaForm::k256;
  const int height = wide ? 16 : 8;
  std::vector<unsigned> a(tile.rows * words), b(replicas * words);
  for (auto& x : a) {
    x = rng();
  }
  for (auto& x : b) {
    x = rng();
  }
  auto load = [&](const auto& data, int row, int w) {
    return w < words && row * words < static_cast<int>(data.size()) ? data[row * words + w] : 0u;
  };
  std::vector<int> seen(tile.rows * replicas);
  for (int warp = 0; warp < tile.threads / 32; ++warp) {
    const int width = tile.replicas / 2;
    for (int y = warp / 2 * 32; y < warp / 2 * 32 + 32; y += height) {
      for (int x = warp % 2 * width; x < (warp % 2 + 1) * width; x += 8) {
        int d[32][4] = {};
        for (int base = 0; base < words; base += 16) {
          for (int j = 0; j < 4; j += wide ? 2 : 1) {
            unsigned ar[32][4] = {}, br[32][2] = {};
            for (int l = 0; l < 32; ++l) {
              const int g = l / 4, w = base + 4 * (l % 4) + j;
              ar[l][0] = load(a, y + g, w);
              br[l][0] = load(b, x + g, w);
              if (wide) {
                ar[l][1] = load(a, y + g + 8, w);
                ar[l][2] = load(a, y + g, w + 1);
                ar[l][3] = load(a, y + g + 8, w + 1);
                br[l][1] = load(b, x + g, w + 1);
              }
            }
            for (int l = 0; l < 32; ++l) {
              for (int e = 0; e < height / 4; ++e) {
                for (int p = 0; p < 4; ++p) {
                  const auto* av = ar[4 * (l / 4) + p];
                  const auto* bv = br[4 * (2 * (l % 4) + e % 2) + p];
                  d[l][e] += std::popcount(av[e / 2] ^ bv[0]);
                  if (wide) {
                    d[l][e] += std::popcount(av[2 + e / 2] ^ bv[1]);
                  }
                }
              }
            }
          }
        }
        for (int l = 0; l < 32; ++l) {
          for (int e = 0; e < height / 4; ++e) {
            const int i = y + l / 4 + 8 * (e / 2);
            const int r = x + 2 * (l % 4) + e % 2;
            int reference = 0;
            for (int w = 0; w < words; ++w) {
              reference += kernels::sb_bits_term_b1(a[i * words + w], load(b, r, w));
            }
            require(reference == d[l][e], std::string(tile.name) + " count mismatch");
            if (r < replicas) {
              ++seen[r * tile.rows + i];
            }
          }
        }
      }
    }
  }
  require(std::all_of(seen.begin(), seen.end(), [](int n) { return n == 1; }), "tile coverage");
}

void expect(const Instance& inst, const SbParams& p, const SbGpuOptions& o,
            const std::string& reason, int trace = 0) {
  try {
    run_sb_gpu_bmma(inst, p, o, trace);
  } catch (const InvalidArgument& error) {
    require(error.what() == "run_sb_gpu_bmma: " + reason, error.what());
    return;
  }
  throw std::runtime_error("expected rejection: " + reason);
}

void host(int devices) {
  for (int r : {1, 7, 33, 4096}) {
    require(sb_bmma_candidates(r, 75) == std::vector<int>{0, 1}, "sm_75 candidates");
    require(sb_bmma_candidates(r, 89) == std::vector<int>{0, 1, 2, 3}, "sm_89 candidates");
  }
  for (const auto& tile : kSbBmmaConfigs) {
    for (int w : {4, 8, 12, 16, 20, 32, 36, 96}) {
      emulate(tile, w, tile.replicas - 3);
    }
  }
  const Instance bad = Graph{3, {{0, 1, 2}, {1, 1, 1}}};
  SbParams p;
  SbGpuOptions o;
  o.device = -1;
  o.check_threads = -2;
  o.lt_candidates = 9;
  o.bmma_config = 4;
  o.cuda_graph = true;
  p.algorithm = SbAlgorithm::ballistic;
  p.replicas = 0;
  expect(bad, p, o, "replicas = 0 must be at least 1");
  p.replicas = 1;
  expect(bad, p, o, "trace_steps = 2 is outside [0, steps = 1]", 2);
  expect(bad, p, o, "only dSB (bSB on the GPU: phase 18)");
  p.algorithm = SbAlgorithm::discrete;
  expect(bad, p, o, "device = -1 must be >= 0");
  o.device = 0;
  expect(bad, p, o, "check_threads = -2 must be >= 0 (0: the default number of OpenMP threads)");
  o.check_threads = 0;
  expect(bad, p, o, "lt_candidates = 9 is outside [1, 8]");
  o.lt_candidates = 8;
  expect(bad, p, o, "bmma_config = 4 is outside [-1, 3]", 1);
  o.bmma_config = -2;
  expect(bad, p, o, "bmma_config = -2 is outside [-1, 3]");
  o.bmma_config = -1;
  o.bit_config = 55;
  o.bit_encoding = SbBitEncoding::two_bit;
  expect(bad, p, o, "cuda_graph needs trace_steps = 0 (trace copies go to host memory)", 1);
  expect(bad, p, o, "total_weight: edge 1 (u = 1, v = 1, w = 1): expected 0 <= u < v < n = 3");
  expect(Graph{3, {{0, 1, 2}}}, p, o,
         "edge 0 (u = 0, v = 1, w = 2): weights must be +1 or -1 for the bit product");
  expect(Graph{3, {}}, p, o,
         "the 1-bit encoding requires every off-diagonal coupling to be +1 or -1");
  expect(Graph{1, {}}, p, o, "auto_c0: n = 1: at least 2 spins are needed");
  p.c0 = 0.25f;
  o.device = devices;
  expect(Graph{1, {}}, p, o,
         devices == 0 ? "no CUDA device (or no usable driver)"
                      : "device = " + std::to_string(devices) + " is outside [0, " +
                            std::to_string(devices) + "), the CUDA devices of the machine");
  require(BmmaProduct::device_bytes({0, -1}, 384, 17, 7) ==
              sb_bits_device_bytes(384, 17, 7, SbBitEncoding::one_bit),
          "unexpected global padding");
  std::cout << "BMMA_HOST: PASS blocks=32\n";
}

int fields(int sass, bool quick) {
  std::mt19937 rng(437);
  int comparisons = 0;
  const Stream stream;
  // n=513 has two stages, with only four valid words in the second.
  for (int n : {1, 31, 129, 513, 1000, 3001}) {
    if (quick && n != 513) {
      continue;
    }
    const auto pad = sb_fp32_padded(n);
    const auto j = upload_bits_j(DenseSpinGlass{n, 1}, pad, SbBitEncoding::one_bit);
    for (int r : {1, 7, 8, 9, 33, 100, 1024}) {
      if (quick && r != 9) {
        continue;
      }
      std::vector<std::int8_t> signs(pad * r);
      for (int k = 0; k < r; ++k) {
        for (int i = 0; i < n; ++i) {
          signs[k * pad + i] = (rng() & 1) ? 1 : -1;
        }
      }
      DeviceBuffer<std::int8_t> s(signs.size());
      DeviceBuffer<unsigned> packed(j.words * r);
      DeviceBuffer<int> ref(signs.size()), out(signs.size());
      copy_to_device(s, std::span<const std::int8_t>(signs));
      kernels::launch_sb_bits_pack(s.data(), packed.data(), pad, r, stream.get());
      kernels::launch_sb_bits_field(1, j, packed.data(), ref.data(), r, stream.get());
      std::vector<int> expected(signs.size()), actual(signs.size());
      SBMC_CUDA_CHECK(cudaStreamSynchronize(stream.get()));
      SBMC_CUDA_CHECK(cudaMemcpy(expected.data(), ref.data(), ref.bytes(), cudaMemcpyDeviceToHost));
      for (int k : sb_bmma_candidates(r, sass)) {
        SBMC_CUDA_CHECK(cudaMemsetAsync(out.data(), 0x7f, out.bytes(), stream.get()));
        kernels::launch_sb_bmma_field(k, sass, j, packed.data(), out.data(), r, stream.get());
        SBMC_CUDA_CHECK(cudaStreamSynchronize(stream.get()));
        SBMC_CUDA_CHECK(cudaMemcpy(actual.data(), out.data(), out.bytes(), cudaMemcpyDeviceToHost));
        require(actual == expected, std::string(kSbBmmaConfigs[k].name) +
                                        " n=" + std::to_string(n) + " R=" + std::to_string(r));
        ++comparisons;
      }
    }
  }
  return comparisons;
}

bool same(const std::vector<float>& x, const std::vector<float>& y) {
  return x.size() == y.size() &&
         (x.empty() || std::memcmp(x.data(), y.data(), x.size() * sizeof(float)) == 0);
}

void compare(const SbResult& x, const SbResult& y) {
  require(x.n == y.n && x.replicas == y.replicas && x.steps == y.steps &&
              x.first_replica == y.first_replica && x.trace_steps == y.trace_steps &&
              x.total_weight == y.total_weight && x.per_replica.size() == y.per_replica.size() &&
              std::bit_cast<unsigned>(x.c0) == std::bit_cast<unsigned>(y.c0),
          "metadata");
  require(x.best_spins == y.best_spins && same(x.final_x, y.final_x) &&
              same(x.final_y, y.final_y) && same(x.trace_x, y.trace_x) &&
              same(x.trace_y, y.trace_y),
          "state or trace mismatch");
  for (std::size_t i = 0; i < x.per_replica.size(); ++i) {
    const auto& a = x.per_replica[i];
    const auto& b = y.per_replica[i];
    require(a.best_cut == b.best_cut && a.best_energy == b.best_energy &&
                a.best_step == b.best_step && a.final_cut == b.final_cut,
            "replica " + std::to_string(i));
  }
}

int trajectories(const Instance& inst, int sass) {
  SbParams p;
  p.replicas = 33;
  p.steps = 23;
  p.dt = 0.5f;
  p.first_replica = 103;
  p.seed = 13;
  auto list = sb_bmma_candidates(p.replicas, sass);
  const int count = static_cast<int>(list.size());
  list.push_back(-1);
  int comparisons = 0;
  for (bool graph : {false, true}) {
    const int trace = graph ? 0 : 5;
    SbGpuOptions o;
    o.bit_encoding = SbBitEncoding::one_bit;
    o.cuda_graph = graph;
    o.keep_final_state = !graph;
    o.check = graph ? SbGpuCheck::host : SbGpuCheck::device;
    o.check_threads = 2;
    o.bmma_config = 99;  // Neither reference may inspect this option.
    const auto bits = run_sb_gpu_bits(inst, p, o, trace);
    const auto int8 = run_sb_gpu_int8(inst, p, o, trace);
    for (int k : list) {
      SbGpuReport report;
      o.report = &report;
      o.bmma_config = k;
      o.bit_config = 99;
      const auto result = run_sb_gpu_bmma(inst, p, o, trace);
      compare(bits, result);
      compare(int8, result);
      comparisons += 2;
#if SBMC_STRICT_FP_BUILD
      if (!graph && k == -1) {
        compare(run_sb_sequential(inst, p, trace), result);
      }
#endif
      require(report.product == "bmma_b1" && report.chosen >= 0 && report.chosen < count &&
                  (k < 0 || report.chosen == k) && report.candidates == (k < 0 ? count : 1) &&
                  report.algorithm == kSbBmmaConfigs[report.chosen].name && report.graph == graph &&
                  std::isfinite(report.tuning_ms) && report.tuning_ms >= 0,
              "invalid report");
    }
  }
  return comparisons;
}
}  // namespace

int main() {
  try {
    const int devices = gpu_device_count();
    host(devices);
    if (!devices) {
      std::cout << "BMMA_VERDICT: SKIP (no CUDA device)\n";
      return 77;
    }
    SBMC_CUDA_CHECK(cudaSetDevice(0));
    const int sass = kernels::sb_bmma_loaded_version();
    const auto list = sb_bmma_candidates(1, sass);
    for (int k : list) {
      const auto res = kernels::sb_bmma_resources(k);
      std::cout << "BMMA_RESOURCE " << kSbBmmaConfigs[k].name << " registers=" << res.registers
                << " shared=" << res.shared_bytes << " local=" << res.local_bytes
                << " sass=" << res.sass << " ptx=" << res.ptx << '\n';
      require(res.local_bytes == 0, "unexpected local memory");
    }
    if (sass < 80) {
      SbGpuOptions o;
      o.bmma_config = 2;
      expect(DenseSpinGlass{31, 1}, {}, o,
             "bmma_config k256_64x32 needs sm_80 or newer code; device 0 runs sm_" +
                 std::to_string(sass) + " code");
    } else {
      std::cout << "BMMA_H1: SKIP (loaded code supports k256)\n";
    }
    const char* mode = std::getenv("SBMC_BMMA_QUICK");
    const bool quick = mode && std::string(mode) == "1";
    int comparisons = fields(sass, quick);
    if (!quick) {
      Graph full{64, {}};
      for (int i = 0; i < 64; ++i) {
        for (int j = i + 1; j < 64; ++j) {
          full.edges.push_back({i, j, (i + j) % 2 ? 1 : -1});
        }
      }
      comparisons += trajectories(full, sass);
      comparisons += trajectories(DenseSpinGlass{257, 3}, sass);
    }
    std::cout << "BMMA_SUMMARY: sass=" << sass << " configs=" << list.size()
              << " comparisons=" << comparisons << "\nBMMA_VERDICT: PASS\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "BMMA_VERDICT: FAIL " << e.what() << '\n';
    return 1;
  }
}
