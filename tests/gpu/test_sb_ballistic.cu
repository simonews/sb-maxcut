// G6: host checks, exact signs, real-field bounds and short trajectories. No long-run
// equality between precisions. SBMC_BSB_PROBE isolates a possible illegal address.
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include <sbmc/gpu_info.hpp>
#include <sbmc/rudy.hpp>
#include <sbmc/sb_sequential.hpp>

#include "gpu/sb_ballistic.hpp"

namespace {
using namespace sbmc;
using namespace sbmc::gpu;
using P = SbPrecision;
using gpu::detail::bsb_decode;
using gpu::detail::bsb_encode;

enum Part { H, T3S, T3R, TR, EVAL, DET, CHK };
constexpr const char* labels[] = {"H", "T3S", "T3R", "TR", "EVAL", "DET", "CHK"};
int passed[7]{}, total[7]{};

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

template <class Fn>
void rejects(Fn fn, const std::string& reason) {
  try {
    fn();
  } catch (const InvalidArgument& e) {
    require(reason.empty() || e.what() == "run_sb_gpu_ballistic: " + reason, e.what());
    return;
  }
  throw std::runtime_error("expected rejection: " + reason);
}

SbParams params(int r, int m, float dt = 0.8f) {
  SbParams p;
  p.algorithm = SbAlgorithm::ballistic;
  p.replicas = r;
  p.steps = m;
  p.dt = dt;
  p.seed = 7;
  return p;
}

SbGpuOptions options(P precision) {
  SbGpuOptions o;
  o.precision = precision;
  return o;
}

// Independent binary rounding in double. The spacing stops shrinking for subnormals.
float rounded(float x, int fraction, int minimum) {
  if (x == 0) {
    return x;
  }
  const int shift = std::max(std::ilogb(std::abs(x)), minimum) - fraction;
  const auto units = std::ldexp(static_cast<double>(x), -shift);
  return static_cast<float>(std::ldexp(std::nearbyint(units), shift));
}

template <class S>
void conversions(int fraction, int minimum, int limit) {
  std::mt19937 gen(11);
  for (int i = 0; i < 1000000; ++i) {
    const float u = static_cast<float>(gen() / 2147483648.0 - 1.0);
    const float x = i % 2 ? u : std::ldexp(u, minimum);
    const auto got = bsb_decode(bsb_encode<S>(x));
    const auto want = rounded(x, fraction, minimum);
    if (std::bit_cast<unsigned>(got) != std::bit_cast<unsigned>(want)) {
      throw std::runtime_error("rounding at sample " + std::to_string(i));
    }
  }
  for (int i = -limit; i <= limit; ++i) {
    require(bsb_decode(bsb_encode<S>(static_cast<float>(i))) == i, "integer conversion");
  }
}

void host() {
  test(H, "bytes", [] {
    require(sb_ballistic_device_bytes(4, 128, 3, 5) == 100735467 &&
                sb_ballistic_device_bytes(2, 128, 3, 5) == 100702699 &&
                sb_ballistic_device_bytes(4, INT64_MAX, 1, 1) == INT64_MAX &&
                sb_ballistic_device_bytes(2, 1LL << 30, INT32_MAX, 1) == INT64_MAX,
            "device bytes");
    rejects([] { sb_ballistic_device_bytes(1, 1, 1, 1); }, "");
    rejects([] { sb_ballistic_device_bytes(2, 0, 1, 1); }, "");
    rejects([] { sb_ballistic_device_bytes(4, 1, 0, 1); }, "");
    rejects([] { sb_ballistic_device_bytes(2, 1, 1, -1); }, "");
  });
  test(H, "capability", [] {
    for (P p : {P::fp32, P::tf32, P::fp16, P::bf16}) {
      require(!sb_precision_supported(p, 7, 4) &&
                  sb_precision_supported(p, 7, 5) == (p == P::fp32 || p == P::fp16) &&
                  sb_precision_supported(p, 8, 0) && sb_precision_supported(p, 8, 9),
              "precision capability");
    }
    require(!sb_precision_supported(static_cast<P>(9), 9, 0), "invalid precision");
  });
  test(H, "order", [] {
    auto o = options(static_cast<P>(9));
    auto p = params(1, 2);
    p.algorithm = SbAlgorithm::discrete;
    const Instance bad = DenseSpinGlass{32769, 1};
    const auto call = [&] { run_sb_gpu_ballistic(bad, p, o); };
    rejects([&] { run_sb_gpu_ballistic(bad, p, o, 3); },
            "trace_steps = 3 is outside [0, steps = 2]");
    o.device = -1;
    rejects(call, "only bSB (dSB on the GPU: G1-G5)");
    p.algorithm = SbAlgorithm::ballistic;
    rejects(call, "device = -1 must be >= 0");
    o.device = 0;
    o.check_threads = -1;
    o.lt_candidates = 9;
    rejects(call, "check_threads = -1 must be >= 0 (0: the default number of OpenMP threads)");
    o.check_threads = 0;
    rejects(call, "lt_candidates = 9 is outside [1, 8]");
    o.lt_candidates = 8;
    rejects(call, "precision = 9 is not fp32, tf32, fp16 or bf16");
    o.precision = P::fp32;
    rejects(call,
            "n = 32769: the final check uses the INT8 rows of a DenseSpinGlass on the "
            "host and accepts n <= 32768");
    rejects([&] { run_sb_gpu_ballistic(Graph{0, {}}, p, o); },
            "total_weight: number of spins n = 0 is outside [1, 2147483647]");
    rejects([&] { run_sb_gpu_ballistic(Graph{1, {}}, p, o); },
            "auto_c0: n = 1: at least 2 spins are needed");
    rejects([&] { run_sb_gpu_ballistic(Graph{3, {{0, 1, 16777216}, {0, 2, 1}}}, p, o); },
            "L = max_i sum_j |J_ij| = 16777217 exceeds 2^24: the FP32 product would not be exact");
    o.device = gpu_device_count();
    rejects([&] { run_sb_gpu_ballistic(DenseSpinGlass{8, 1}, p, o); },
            o.device ? "device = " + std::to_string(o.device) + " is outside [0, " +
                           std::to_string(o.device) + "), the CUDA devices of the machine"
                     : "no CUDA device (or no usable driver)");
  });
  test(H, "fp16", [] { conversions<__half>(10, -14, 2048); });
  test(H, "bf16", [] { conversions<__nv_bfloat16>(7, -126, 256); });
}

struct Format {
  P precision;
  const char* name;
  int limit;
};
constexpr Format formats[] = {{P::fp32, "fp32", 16777216},
                              {P::tf32, "tf32", 2048},
                              {P::fp16, "fp16", 2048},
                              {P::bf16, "bf16", 256}};

void bounds(Format fmt) {
  const auto o = options(fmt.precision);
  const auto p = params(1, 1);
  const int w = -fmt.limit - 1;
  rejects([&] { run_sb_gpu_ballistic(Graph{33024, {{0, 1, w}}}, p, o); },
          "edge 0 (u = 0, v = 1, w = " + std::to_string(w) + "): |w| must be at most " +
              std::to_string(fmt.limit) + " to be exact in " + fmt.name);
  const bool wide = fmt.precision == P::fp32 || fmt.precision == P::tf32;
  rejects([&] { run_sb_gpu_ballistic(Graph{wide ? 23296 : 33024, {}}, p, o); },
          std::string("J of ") + (wide ? "2170814464" : "2181169152") +
              " bytes exceeds 2^31 - 1: cuBLASLt faults beyond (phase 16)");
}

template <class S>
void fields(const Instance& inst, int r, P precision, bool signs) {
  const auto n = num_spins(inst);
  const auto ld = sb_fp32_padded(n);
  std::vector<float> j(ld * ld);
  dense_rows_fp32(inst, 0, ld, ld, j);
  std::vector<S> a(j.size()), b(ld * r, bsb_encode<S>(0));
  std::transform(j.begin(), j.end(), a.begin(), [](float x) { return bsb_encode<S>(x); });
  std::mt19937 gen(13);
  std::vector<float> x(ld * r);
  for (int k = 0; k < r; ++k) {
    for (int i = 0; i < n; ++i) {
      const auto e = k * ld + i;
      const float v = static_cast<float>(gen() / 2147483648.0 - 1.0);
      b[e] = bsb_encode<S>(signs ? static_cast<float>(sb_sign(v)) : v);
      x[e] = bsb_decode(b[e]);
    }
  }
  std::vector<double> ref(x.size()), bound(x.size());
  for (int k = 0; k < r; ++k) {
    for (int i = 0; i < n; ++i) {
      std::int64_t exact = 0;
      double sum = 0, norm = 0;
      for (int t = 0; t < n; ++t) {
        const auto w = j[i * ld + t];
        const float v = x[k * ld + t];
        if (signs) {
          exact += static_cast<std::int64_t>(w) * static_cast<std::int64_t>(v);
        } else {
          const double term = static_cast<double>(w) * v;
          sum += term;
          norm += std::abs(term);
        }
      }
      ref[k * ld + i] = signs ? static_cast<double>(exact) : sum;
      bound[k * ld + i] = (2 * ld * 0x1p-24 + (precision == P::tf32 ? 0x1p-10 : 0)) * norm;
    }
  }
  Stream st;
  CublasLtHandle handle;
  LtRealField field(handle.get(), precision, ld, r, 8);
  DeviceBuffer<S> da(a.size()), db(b.size());
  DeviceBuffer<float> df(b.size());
  DeviceBuffer<unsigned char> work(kSbInt8WorkspaceBytes);
  copy_to_device_async(da, std::span<const S>(a), st);
  copy_to_device_async(db, std::span<const S>(b), st);
  for (int k = 0; k < field.candidates(); ++k) {
    field.run(k, da.data(), db.data(), df.data(), work.data(), st.get());
    copy_to_host_async(std::span<float>(x), df, st);
    SBMC_CUDA_CHECK(cudaStreamSynchronize(st.get()));
    for (std::size_t i = 0; i < x.size(); ++i) {
      if (!(std::abs(x[i] - ref[i]) <= bound[i])) {
        throw std::runtime_error("candidate " + std::to_string(k) + " element " +
                                 std::to_string(i) + " error " + std::to_string(x[i] - ref[i]));
      }
    }
  }
}

// One step from every state of the GPU trace: the operand rounded to the type, a double dot
// product and C0's update. Only the accumulation order differs from the GPU, so the error does not
// grow along the trajectory. A multi-step reference with rounded operands is not usable: a tiny
// accumulation difference moves x across a rounding boundary of FP16 or BF16 and the operand
// changes by one unit in the last place (1.2e-4 on the dense instance in the F18-R1 emulation).
template <class S>
void one_step(const Instance& inst, const SbParams& p, const SbResult& got) {
  const auto n = num_spins(inst);
  const auto size = static_cast<std::size_t>(n) * p.replicas;
  const auto x0 = make_initial_state(n, p.replicas, p.seed, p.first_replica).x0;
  const std::vector<float> y0(size, 0.0f);
  std::vector<float> op(size), j(n * n);
  dense_rows_fp32(inst, 0, n, n, j);
  const auto pressure = pressure_schedule(p.a0, p.steps);
  const auto c0 = auto_c0(inst);
  for (int m = 0; m < 20; ++m) {
    const float* xs = m == 0 ? x0.data() : got.trace_x.data() + (m - 1) * size;
    const float* ys = m == 0 ? y0.data() : got.trace_y.data() + (m - 1) * size;
    std::transform(xs, xs + size, op.begin(), [](float v) { return bsb_decode(bsb_encode<S>(v)); });
    for (int r = 0; r < p.replicas; ++r) {
      for (int i = 0; i < n; ++i) {
        double f = 0;
        for (int k = 0; k < n; ++k) {
          f += static_cast<double>(j[i * n + k]) * op[r * n + k];
        }
        const auto e = static_cast<std::size_t>(r) * n + i;
        float x = xs[e], y = ys[e];
        sb_update(x, y, static_cast<float>(f), pressure[m], p.dt, c0, p.dt * p.a0);
        const auto dx = std::abs(x - got.trace_x[m * size + e]);
        const auto dy = std::abs(y - got.trace_y[m * size + e]);
        if (!(dx <= 1e-5f && dy <= 1e-5f)) {
          throw std::runtime_error("one step m=" + std::to_string(m) + " index " +
                                   std::to_string(e) + " dx=" + std::to_string(dx) +
                                   " dy=" + std::to_string(dy));
        }
      }
    }
  }
}

// FP32: 20 steps against C0 within 1e-4, then one step from every state within 1e-5. FP16 and
// BF16: one step from every state only.
template <class S>
void trajectory(const Instance& inst, const SbParams& p, P precision) {
  const auto got = run_sb_gpu_ballistic(inst, p, options(precision), 20);
  const auto size = static_cast<std::size_t>(num_spins(inst)) * p.replicas * 20;
  require(got.trace_x.size() == size && got.trace_y.size() == size, "trace size");
  if (precision == P::fp32) {
    const auto ref = run_sb_sequential(inst, p, 20);
    for (std::size_t i = 0; i < size; ++i) {
      const auto dx = std::abs(ref.trace_x[i] - got.trace_x[i]);
      const auto dy = std::abs(ref.trace_y[i] - got.trace_y[i]);
      if (!(dx <= 1e-4f && dy <= 1e-4f)) {
        throw std::runtime_error("C0 index " + std::to_string(i) + " dx=" + std::to_string(dx) +
                                 " dy=" + std::to_string(dy));
      }
    }
  }
  one_step<S>(inst, p, got);
}

void evaluation(const Instance& inst, P precision, int k) {
  auto p = params(5, 20);
  p.eval_every = k;
  p.first_replica = 11;
  const auto n = num_spins(inst);
  const auto x0 = make_initial_state(n, p.replicas, p.seed, p.first_replica).x0;
  const auto out = run_sb_gpu_ballistic(inst, p, options(precision), p.steps);
  for (int r = 0; r < p.replicas; ++r) {
    std::vector<Spin> best, signs(n);
    auto energy = INT64_MAX;
    int step = -1;
    for (int m = 0; m <= p.steps; ++m) {
      if (m < p.steps && (!k || m % k)) {
        continue;
      }
      const float* x = m == 0 ? x0.data() : out.trace_x.data() + (m - 1) * p.replicas * n;
      for (int i = 0; i < n; ++i) {
        signs[i] = sb_sign(x[r * n + i]);
      }
      const auto e = ising_energy(inst, signs);
      if (e < energy) {
        energy = e;
        step = m;
        best = signs;
      }
    }
    const auto& z = out.per_replica[r];
    require(z.best_energy == energy && z.best_step == step &&
                z.best_cut == cut_direct(inst, best) && z.final_cut == cut_direct(inst, signs) &&
                std::equal(best.begin(), best.end(), out.best_spins.begin() + r * n),
            "K=" + std::to_string(k) + " replica=" + std::to_string(r));
  }
}

bool same(const SbReplicaResult& a, const SbReplicaResult& b) {
  return a.best_step == b.best_step && a.best_cut == b.best_cut && a.best_energy == b.best_energy &&
         a.final_cut == b.final_cut;
}

bool bits(const std::vector<float>& a, const std::vector<float>& b) {
  return a.size() == b.size() &&
         (a.empty() || !std::memcmp(a.data(), b.data(), a.size() * sizeof(float)));
}

void compare(const SbResult& a, const SbResult& b) {
  require(a.n == b.n && a.replicas == b.replicas && a.steps == b.steps &&
              a.first_replica == b.first_replica && a.trace_steps == b.trace_steps &&
              a.total_weight == b.total_weight &&
              std::bit_cast<unsigned>(a.c0) == std::bit_cast<unsigned>(b.c0),
          "metadata");
  require(a.best_spins == b.best_spins && bits(a.final_x, b.final_x) &&
              bits(a.final_y, b.final_y) && bits(a.trace_x, b.trace_x) &&
              bits(a.trace_y, b.trace_y) &&
              std::equal(a.per_replica.begin(), a.per_replica.end(), b.per_replica.begin(),
                         b.per_replica.end(), same),
          "results differ");
}

template <class S>
void suite(Format fmt, const Instance& g1) {
  const auto precision = fmt.precision;
  const std::string name = fmt.name;
  const Instance dense = DenseSpinGlass{1031, 7};
  const Instance limit = Graph{1031, {{0, 1, fmt.limit}, {2, 1030, -fmt.limit}}};
  for (const Instance& inst : {Instance(DenseSpinGlass{1000, 7}), dense, limit, g1}) {
    for (int r : {1, 3, 32, 33, 130}) {
      const auto label = name + " N=" + std::to_string(num_spins(inst)) +
                         (std::holds_alternative<Graph>(inst) ? " graph" : " dense") +
                         " R=" + std::to_string(r);
      test(T3S, label, [&] { fields<S>(inst, r, precision, true); });
      test(T3R, label, [&] { fields<S>(inst, r, precision, false); });
    }
  }
  if (precision != P::tf32) {
    test(TR, name + " G1", [&] { trajectory<S>(g1, params(33, 300), precision); });
    test(TR, name + " dense", [&] { trajectory<S>(dense, params(17, 300, 1.25f), precision); });
  }
  for (int k : {0, 1, 3, 7, 20, 25}) {
    test(EVAL, name, [&] { evaluation(g1, precision, k); });
  }
  const Instance small = DenseSpinGlass{131, 7};
  auto p = params(130, 20);
  p.eval_every = 3;
  auto o = options(precision);
  test(DET, name, [&] {
    const auto a = run_sb_gpu_ballistic(small, p, o, 20);
    compare(a, run_sb_gpu_ballistic(small, p, o, 20));
  });
  test(CHK, name, [&] {
    o.keep_final_state = false;
    const auto ref = run_sb_gpu_ballistic(small, p, o);
    require(ref.final_x.empty() && ref.final_y.empty(), "unexpected final state");
    for (auto mode : {SbGpuCheck::device, SbGpuCheck::host}) {
      for (int threads : {1, 4}) {
        o.check = mode;
        o.check_threads = threads;
        const auto output = run_sb_gpu_ballistic(small, p, o);
        require(output.threads >= 1 && output.threads <= threads, "host team");
        compare(ref, output);
      }
    }
  });
  p.replicas = 64;
  o = options(precision);
  const auto full = run_sb_gpu_ballistic(small, p, o);
  int equal = 0;
  p.replicas = 32;
  for (int first : {0, 32}) {
    p.first_replica = first;
    const auto half_run = run_sb_gpu_ballistic(small, p, o);
    for (int r = 0; r < 32; ++r) {
      equal += same(full.per_replica[first + r], half_run.per_replica[r]);
    }
  }
  std::printf("INFO INV %s: %d/64 equal replica results\n", fmt.name, equal);
}

void probe(const std::string& kind) {
  const bool narrow = kind == "fp16";
  const std::int64_t n = narrow ? 33024 : 23296;
  constexpr int r = 8;
  const auto width = narrow ? 2 : 4;
  DeviceBuffer<unsigned char> a(width * n * n), b(width * n * r);
  DeviceBuffer<float> f(n * r);
  Stream stream;
  const auto st = stream.get();
  SBMC_CUDA_CHECK(cudaMemsetAsync(a.data(), 0, a.bytes(), st));
  SBMC_CUDA_CHECK(cudaMemsetAsync(b.data(), 0, b.bytes(), st));
  if (kind == "g1") {
    CublasHandle handle;
    SBMC_CUBLAS_CHECK(cublasSetStream(handle.get(), st));
    SBMC_CUBLAS_CHECK(cublasSetMathMode(handle.get(), CUBLAS_DEFAULT_MATH));
    field_fp32(handle.get(), reinterpret_cast<float*>(a.data()), reinterpret_cast<float*>(b.data()),
               f.data(), n, r);
    SBMC_CUDA_CHECK(cudaStreamSynchronize(st));
  } else {
    CublasLtHandle handle;
    LtRealField field(handle.get(), narrow ? P::fp16 : P::fp32, n, r, 8);
    DeviceBuffer<unsigned char> work(kSbInt8WorkspaceBytes);
    for (int k = 0; k < field.candidates(); ++k) {
      field.run(k, a.data(), b.data(), f.data(), work.data(), st);
    }
    SBMC_CUDA_CHECK(cudaStreamSynchronize(st));
  }
}

int tests() {
  const char* probe_name = std::getenv("SBMC_BSB_PROBE");
  const std::string kind = probe_name ? probe_name : "";
  if (kind == "fp16" || kind == "fp32" || kind == "g1") {
    try {
      probe(kind);
      std::printf("PROBE_%s: OK\n", kind.c_str());
      return 0;
    } catch (const std::exception& e) {
      std::printf("PROBE_%s: FAULT %s\n", kind.c_str(), e.what());
      return 1;
    }
  }
  host();
  for (const auto& fmt : formats) {
    test(H, fmt.name, [&] { bounds(fmt); });
  }
  const bool gpu = gpu_device_count() > 0;
  if (gpu) {
    SBMC_CUDA_CHECK(cudaSetDevice(0));
    const auto device = gpu_device_info(0);
    const Instance g1 = read_rudy(std::string(SBMC_DATA_DIR) + "/gset/G1");
    for (const auto& fmt : formats) {
      if (!sb_precision_supported(fmt.precision, device.cc_major, device.cc_minor)) {
        continue;
      }
      switch (fmt.precision) {
        case P::fp32:
        case P::tf32:
          suite<float>(fmt, g1);
          break;
        case P::fp16:
          suite<__half>(fmt, g1);
          break;
        case P::bf16:
          suite<__nv_bfloat16>(fmt, g1);
          break;
      }
    }
  }
  bool ok = true;
  std::printf("SB_BALLISTIC_SUMMARY:");
  for (int i = H; i <= CHK; ++i) {
    std::printf(" %s=%d/%d", labels[i], passed[i], total[i]);
    ok = ok && passed[i] == total[i] && (!gpu || total[i] > 0);
  }
  std::printf("\nSB_BALLISTIC_VERDICT: %s\n", !ok ? "FAIL" : gpu ? "PASS" : "SKIP");
  return !ok ? 1 : gpu ? 0 : 77;
}
}  // namespace

int main() {
  try {
    return tests();
  } catch (const std::exception& e) {
    std::printf("ERROR %s\nSB_BALLISTIC_VERDICT: FAIL\n", e.what());
    return 1;
  }
}
