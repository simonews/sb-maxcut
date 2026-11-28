// The layout benchmark of sbmc_bench (phase 08, part 3; src/gpu/bench/layout.hpp): products,
// update, transposes and pack against exact host references, on every element.
//
// Cases: dense N 1000 and 1031 (DenseSpinGlass, seed kDenseSeed) and sparse G43 (n 1000, from
// data/gset/) and a random +-1 graph with n 1031 (edge (i, j) when the low 6 bits of a Philox word
// are 0, weight from its top bit); R = 1, 3, 32, 33 (N and R not multiples of the tiles, test T3
// of the reference document).
// - PRODUCT: every product, layout and algorithm accepted by the library gives F = J S exactly
//   on all N_pad x R elements (padding rows 0); the combinations rejected by the library are
//   listed on lines "REJECTED: ..." and are not failures;
// - TRANSPOSE: transpose_s8 (signs row -> col) and transpose_i32 (fields col -> row), exact;
// - PACK: the words of the signs in both layouts, exact, against pack_reference;
// - UPDATE: one step of update_f32 and update_i32 in both layouts against sb_update on the host:
//   x, y and the new signs bit for bit in the strict presets (SBMC_STRICT_FP_BUILD = 1, no FMA
//   contraction on host and device), within 1e-5 otherwise (both outcomes of a wall accepted
//   within rounding, bench::update_agrees), with 0 in the padding rows; e_r always exact, and
//   the other slot of e cleared.
// One line per check, "<KEY> <case>: PASS|FAIL (<detail>)"; the last line is
// "GPU_LAYOUT_VERDICT: PASS|FAIL|SKIP". Exit status: 0 passed, 1 failed, 77 skipped (no CUDA
// device).
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <filesystem>
#include <span>
#include <string>
#include <type_traits>
#include <vector>

#include <sbmc/error.hpp>
#include <sbmc/gpu_info.hpp>
#include <sbmc/instance.hpp>
#include <sbmc/philox.hpp>
#include <sbmc/rudy.hpp>
#include <sbmc/sb.hpp>

#include "gpu/bench/layout.hpp"
#include "gpu/check.hpp"
#include "gpu/resources.hpp"

#ifndef SBMC_STRICT_FP_BUILD
#error "SBMC_STRICT_FP_BUILD must be defined by CMake (1 in the strict presets, 0 otherwise)"
#endif
#ifndef SBMC_TEST_GSET_DIR
#error "SBMC_TEST_GSET_DIR must be defined by CMake"
#endif

namespace {

namespace bench = sbmc::gpu::bench;
using bench::Layout;
using sbmc::gpu::DeviceBuffer;

constexpr bool kStrict = SBMC_STRICT_FP_BUILD != 0;
constexpr std::uint64_t kDenseSeed = 8003;     // as sbmc_bench layout
constexpr std::uint64_t kGraphSeed = 1031008;  // the random +-1 graph
constexpr int kReplicas[] = {1, 3, 32, 33};
constexpr Layout kLayouts[] = {Layout::col, Layout::row};

int g_failures = 0;
int g_rejected = 0;

void report(const std::string& key, bool ok, const std::string& detail = {}) {
  std::printf("%s: %s%s%s\n", key.c_str(), ok ? "PASS" : "FAIL", detail.empty() ? "" : " (",
              detail.empty() ? "" : (detail + ")").c_str());
  if (!ok) {
    ++g_failures;
  }
}

template <class T>
std::vector<T> to_host(const DeviceBuffer<T>& device) {
  std::vector<T> host(device.size());
  if (!host.empty()) {
    SBMC_CUDA_CHECK(cudaMemcpy(host.data(), device.data(), device.bytes(), cudaMemcpyDeviceToHost));
  }
  return host;
}

template <class T>
void zero(const DeviceBuffer<T>& device) {
  SBMC_CUDA_CHECK(cudaMemset(device.data(), 0, device.bytes()));
}

// A random +-1 graph on n nodes.
sbmc::Graph random_graph(std::int64_t n) {
  sbmc::Graph g;
  g.n = n;
  for (std::int64_t i = 0; i < n; ++i) {
    for (std::int64_t j = i + 1; j < n; ++j) {
      const std::uint32_t word =
          sbmc::stream_word(kGraphSeed, sbmc::RngDomain::couplings, static_cast<std::uint32_t>(i),
                            static_cast<std::uint64_t>(j));
      if ((word & 63u) == 0) {
        g.edges.push_back({static_cast<std::int32_t>(i), static_cast<std::int32_t>(j),
                           (word >> 31) != 0 ? -1 : 1});
      }
    }
  }
  return g;
}

// F = J S on the host for every (i, r), element (i, r) at i * R + r.
template <class RowTimes>
std::vector<std::int64_t> reference_product(std::int64_t n, std::int64_t n_pad, int replicas,
                                            RowTimes row_times) {
  std::vector<std::int64_t> f(static_cast<std::size_t>(n_pad * replicas));
  for (int r = 0; r < replicas; ++r) {
    const std::vector<std::int8_t> s = bench::sign_column(n, n_pad, r);
    for (std::int64_t i = 0; i < n_pad; ++i) {
      f[static_cast<std::size_t>(i * replicas + r)] = row_times(i, std::span<const std::int8_t>(s));
    }
  }
  return f;
}

// Runs `product` once on fresh signs and compares F with the reference on every element.
template <class S, class F>
void check_product(const std::string& name, bench::LayoutProduct& product, Layout layout,
                   std::int64_t n, std::int64_t n_pad, int replicas, const DeviceBuffer<S>& s,
                   const DeviceBuffer<F>& f, const std::vector<std::int64_t>& reference) {
  const std::string key = name + " " + bench::layout_name(layout) + " " + product.algorithm();
  if (!product.supported()) {
    std::printf("REJECTED: %s (%s: %s)\n", key.c_str(), product.rejection()->call.c_str(),
                product.rejection()->status.c_str());
    ++g_rejected;
    return;
  }
  if constexpr (std::is_same_v<S, float>) {
    bench::launch_fill_signs(layout, n, n_pad, replicas, nullptr, s.data(), 0, nullptr);
  } else {
    bench::launch_fill_signs(layout, n, n_pad, replicas, s.data(), nullptr, 0, nullptr);
  }
  zero(f);
  SBMC_CUDA_CHECK(cudaDeviceSynchronize());
  if (!product.run(nullptr)) {
    std::printf("REJECTED: %s (%s: %s, at the first run)\n", key.c_str(),
                product.rejection()->call.c_str(), product.rejection()->status.c_str());
    ++g_rejected;
    return;
  }
  SBMC_CUDA_CHECK(cudaDeviceSynchronize());
  const std::vector<F> host = to_host(f);
  std::int64_t wrong = 0;
  std::string first;
  for (std::int64_t i = 0; i < n_pad; ++i) {
    for (int r = 0; r < replicas; ++r) {
      const F value =
          host[static_cast<std::size_t>(bench::layout_index(layout, i, r, n_pad, replicas))];
      const std::int64_t expected = reference[static_cast<std::size_t>(i * replicas + r)];
      if (static_cast<double>(value) != static_cast<double>(expected)) {
        if (wrong++ == 0) {
          first = "F(" + std::to_string(i) + ", " + std::to_string(r) +
                  ") = " + std::to_string(static_cast<double>(value)) + " instead of " +
                  std::to_string(expected);
        }
      }
    }
  }
  report("PRODUCT " + key, wrong == 0,
         wrong == 0 ? std::to_string(n_pad * replicas) + " elements"
                    : std::to_string(wrong) + " wrong, first " + first);
}

std::string case_name(const std::string& instance, std::int64_t n, int replicas) {
  return instance + " N=" + std::to_string(n) + " R=" + std::to_string(replicas);
}

void dense_case(std::int64_t n, int replicas, const std::vector<std::int8_t>& j_host,
                const DeviceBuffer<std::int8_t>& j_i8, const DeviceBuffer<float>& j_f32) {
  const std::int64_t n_pad = bench::padded(n);
  const auto count = static_cast<std::size_t>(n_pad * replicas);
  const std::string name = case_name("dense", n, replicas);
  const std::vector<std::int64_t> reference =
      reference_product(n, n_pad, replicas, [&](std::int64_t i, std::span<const std::int8_t> s) {
        return bench::dense_row_times(std::span<const std::int8_t>(j_host), n_pad, i, s);
      });
  DeviceBuffer<float> s_f32(count);
  DeviceBuffer<std::int8_t> s_i8(count);
  DeviceBuffer<float> f_f32(count);
  DeviceBuffer<std::int32_t> f_i32(count);
  const sbmc::gpu::CublasHandle cublas;
  const sbmc::gpu::CublasLtHandle lt;
  const DeviceBuffer<std::byte> workspace(bench::kLtWorkspaceBytes);
  for (const Layout layout : kLayouts) {
    bench::SgemmProduct sgemm(cublas.get(), layout, n_pad, replicas, j_f32.data(), s_f32.data(),
                              f_f32.data());
    check_product(name + " sgemm", sgemm, layout, n, n_pad, replicas, s_f32, f_f32, reference);
  }
  for (const Layout layout : kLayouts) {
    bench::LtInt8Product lt_int8(lt.get(), layout, n_pad, replicas, j_i8.data(), s_i8.data(),
                                 f_i32.data(), workspace.data(), workspace.bytes());
    check_product(name + " lt_int8", lt_int8, layout, n, n_pad, replicas, s_i8, f_i32, reference);
  }
  bench::GemmExInt8Product gemmex(cublas.get(), n_pad, replicas, j_i8.data(), s_i8.data(),
                                  f_i32.data());
  check_product(name + " gemmex_int8", gemmex, Layout::row, n, n_pad, replicas, s_i8, f_i32,
                reference);
}

void sparse_case(const std::string& instance, const sbmc::Graph& graph, int replicas) {
  const std::int64_t n = graph.n;
  const std::int64_t n_pad = bench::padded(n);
  const auto count = static_cast<std::size_t>(n_pad * replicas);
  const std::string name = case_name(instance, n, replicas);
  const bench::HostCsr csr = bench::csr_of(graph);
  const std::vector<std::int64_t> reference =
      reference_product(n, n_pad, replicas, [&](std::int64_t i, std::span<const std::int8_t> s) {
        return bench::sparse_row_times(csr, i, s);
      });
  std::vector<float> values_f32(csr.values.begin(), csr.values.end());
  std::vector<std::int8_t> values_i8(csr.values.begin(), csr.values.end());
  DeviceBuffer<std::int32_t> offsets(csr.offsets.size());
  DeviceBuffer<std::int32_t> columns(csr.columns.size());
  DeviceBuffer<float> device_f32(values_f32.size());
  DeviceBuffer<std::int8_t> device_i8(values_i8.size());
  sbmc::gpu::copy_to_device(offsets, std::span<const std::int32_t>(csr.offsets));
  sbmc::gpu::copy_to_device(columns, std::span<const std::int32_t>(csr.columns));
  sbmc::gpu::copy_to_device(device_f32, std::span<const float>(values_f32));
  sbmc::gpu::copy_to_device(device_i8, std::span<const std::int8_t>(values_i8));
  DeviceBuffer<float> s_f32(count);
  DeviceBuffer<std::int8_t> s_i8(count);
  DeviceBuffer<float> f_f32(count);
  DeviceBuffer<std::int32_t> f_i32(count);
  const sbmc::gpu::CusparseHandle cusparse;
  bench::DeviceCsr device{n, static_cast<std::int64_t>(csr.columns.size()), offsets.data(),
                          columns.data(), nullptr};
  for (const cusparseSpMMAlg_t alg :
       {CUSPARSE_SPMM_CSR_ALG1, CUSPARSE_SPMM_CSR_ALG2, CUSPARSE_SPMM_CSR_ALG3}) {
    for (const Layout layout : kLayouts) {
      device.values = device_f32.data();
      bench::SpmmProduct f32(cusparse.get(), layout, bench::SpmmValue::f32, alg, device, n_pad,
                             replicas, s_f32.data(), f_f32.data());
      check_product(name + " spmm_fp32", f32, layout, n, n_pad, replicas, s_f32, f_f32, reference);
      device.values = device_i8.data();
      bench::SpmmProduct i8(cusparse.get(), layout, bench::SpmmValue::i8, alg, device, n_pad,
                            replicas, s_i8.data(), f_i32.data());
      check_product(name + " spmm_int8", i8, layout, n, n_pad, replicas, s_i8, f_i32, reference);
    }
  }
}

void transpose_and_pack_case(std::int64_t n, int replicas) {
  const std::int64_t n_pad = bench::padded(n);
  const auto count = static_cast<std::size_t>(n_pad * replicas);
  const std::string name = case_name("dense", n, replicas);
  {
    DeviceBuffer<std::int8_t> in(count);
    DeviceBuffer<std::int8_t> out(count);
    bench::launch_fill_signs(Layout::row, n, n_pad, replicas, in.data(), nullptr, 0, nullptr);
    zero(out);
    bench::launch_transpose_s8(in.data(), out.data(), n_pad, replicas, nullptr);
    SBMC_CUDA_CHECK(cudaDeviceSynchronize());
    const std::vector<std::int8_t> result = to_host(out);
    bool ok = true;
    for (std::int64_t i = 0; i < n_pad; ++i) {
      for (int r = 0; r < replicas; ++r) {
        const std::int8_t expected = i < n ? bench::sign_value(r, i) : std::int8_t{0};
        ok = ok && result[static_cast<std::size_t>(i + r * n_pad)] == expected;
      }
    }
    report("TRANSPOSE transpose_s8 " + name, ok);
  }
  {
    const std::int32_t bound = bench::field_bound(n);
    DeviceBuffer<std::int32_t> in(count);
    DeviceBuffer<std::int32_t> out(count);
    bench::launch_fill_field(Layout::col, n, n_pad, replicas, bound, in.data(), nullptr, 0,
                             nullptr);
    zero(out);
    bench::launch_transpose_i32(in.data(), out.data(), replicas, n_pad, nullptr);
    SBMC_CUDA_CHECK(cudaDeviceSynchronize());
    const std::vector<std::int32_t> result = to_host(out);
    bool ok = true;
    for (std::int64_t i = 0; i < n_pad; ++i) {
      for (int r = 0; r < replicas; ++r) {
        const std::int32_t expected = i < n ? bench::field_value(r, i, bound) : 0;
        ok = ok && result[static_cast<std::size_t>(i * replicas + r)] == expected;
      }
    }
    report("TRANSPOSE transpose_i32 " + name, ok);
  }
  for (const Layout layout : kLayouts) {
    DeviceBuffer<std::int8_t> s(count);
    DeviceBuffer<std::uint32_t> words(count / 32);
    bench::launch_fill_signs(layout, n, n_pad, replicas, s.data(), nullptr, 0, nullptr);
    zero(words);
    bench::launch_pack(layout, s.data(), words.data(), n_pad, replicas, 0, nullptr);
    SBMC_CUDA_CHECK(cudaDeviceSynchronize());
    // Reference from the generator (sign bit [s = -1], padding 0) and from pack_reference.
    std::vector<std::uint32_t> expected(count / 32, 0);
    for (int r = 0; r < replicas; ++r) {
      for (std::int64_t i = 0; i < n; ++i) {
        if (bench::sign_value(r, i) < 0) {
          expected[static_cast<std::size_t>(r * (n_pad / 32) + i / 32)] |= 1u << (i % 32);
        }
      }
    }
    const std::vector<std::uint32_t> result = to_host(words);
    report(std::string("PACK ") + bench::layout_name(layout) + " " + name,
           result == expected &&
               bench::pack_reference(layout, to_host(s), n_pad, replicas) == expected);
  }
}

bool same_bits(float a, float b) {
  std::uint32_t ua = 0;
  std::uint32_t ub = 0;
  std::memcpy(&ua, &a, sizeof(a));
  std::memcpy(&ub, &b, sizeof(b));
  return ua == ub;
}

template <class Field, class Sign>
void update_case(std::int64_t n, int replicas, Layout layout) {
  const std::int64_t n_pad = bench::padded(n);
  const auto count = static_cast<std::size_t>(n_pad * replicas);
  const bench::UpdateParams params = bench::update_params(n);
  const std::int32_t bound = bench::field_bound(n);
  DeviceBuffer<float> x(count);
  DeviceBuffer<float> y(count);
  DeviceBuffer<Field> field(count);
  DeviceBuffer<Sign> s(count);
  DeviceBuffer<Sign> s_out(count);
  DeviceBuffer<long long> e(2 * static_cast<std::size_t>(replicas));
  bench::launch_fill_state(layout, n, n_pad, replicas, x.data(), y.data(), 0, nullptr);
  constexpr bool kF32 = std::is_same_v<Field, float>;
  if constexpr (kF32) {
    bench::launch_fill_field(layout, n, n_pad, replicas, bound, nullptr, field.data(), 0, nullptr);
    bench::launch_fill_signs(layout, n, n_pad, replicas, nullptr, s.data(), 0, nullptr);
  } else {
    bench::launch_fill_field(layout, n, n_pad, replicas, bound, field.data(), nullptr, 0, nullptr);
    bench::launch_fill_signs(layout, n, n_pad, replicas, s.data(), nullptr, 0, nullptr);
  }
  zero(s_out);
  // Slot 1 holds garbage: the kernel must clear it.
  SBMC_CUDA_CHECK(cudaMemset(e.data(), 0, replicas * sizeof(long long)));
  SBMC_CUDA_CHECK(cudaMemset(e.data() + replicas, 0x5a, replicas * sizeof(long long)));
  const int sm_count = sbmc::gpu_device_info(0).sm_count;
  if constexpr (kF32) {
    bench::launch_update_f32(layout, n, n_pad, replicas, params, x.data(), y.data(), field.data(),
                             s.data(), s_out.data(), e.data(), e.data() + replicas, sm_count,
                             nullptr);
  } else {
    bench::launch_update_i32(layout, n, n_pad, replicas, params, x.data(), y.data(), field.data(),
                             s.data(), s_out.data(), e.data(), e.data() + replicas, sm_count,
                             nullptr);
  }
  SBMC_CUDA_CHECK(cudaDeviceSynchronize());
  const std::vector<float> hx = to_host(x);
  const std::vector<float> hy = to_host(y);
  const std::vector<Sign> hs_out = to_host(s_out);
  const std::vector<long long> he = to_host(e);
  std::int64_t wrong = 0;
  std::string first;
  std::vector<long long> expected_e(static_cast<std::size_t>(replicas), 0);
  for (std::int64_t i = 0; i < n_pad; ++i) {
    for (int r = 0; r < replicas; ++r) {
      const bool real = i < n;
      const float x0 = real ? bench::position_value(r, i) : 0.0f;
      const float y0 = real ? bench::momentum_value(r, i) : 0.0f;
      const std::int32_t f = real ? bench::field_value(r, i, bound) : 0;
      const std::int8_t sign_in = real ? bench::sign_value(r, i) : std::int8_t{0};
      float xr = x0;
      float yr = y0;
      sbmc::sb_update(xr, yr, static_cast<float>(f), params.p, params.dt, params.c0, params.dt_a0);
      expected_e[static_cast<std::size_t>(r)] += static_cast<long long>(sign_in) * f;
      const auto at = static_cast<std::size_t>(bench::layout_index(layout, i, r, n_pad, replicas));
      // Strict: bit for bit, signs of the host; otherwise within 1e-5 (update_agrees, which also
      // accepts both outcomes of a wall within rounding) and the signs of the device x.
      const float sign_of = kStrict ? xr : hx[at];
      const Sign sign_out = real ? static_cast<Sign>(sbmc::sb_sign(sign_of)) : Sign{0};
      const bool state_ok = kStrict ? same_bits(hx[at], xr) && same_bits(hy[at], yr)
                                    : bench::update_agrees(x0, y0, static_cast<float>(f), params,
                                                           hx[at], hy[at], 1e-5);
      const bool ok = state_ok && hs_out[at] == sign_out;
      if (!ok && wrong++ == 0) {
        first = "(" + std::to_string(i) + ", " + std::to_string(r) + ")";
      }
    }
  }
  bool e_ok = true;
  for (int r = 0; r < replicas; ++r) {
    e_ok = e_ok && he[static_cast<std::size_t>(r)] == expected_e[static_cast<std::size_t>(r)] &&
           he[static_cast<std::size_t>(replicas + r)] == 0;
  }
  report(std::string("UPDATE ") + (kF32 ? "update_f32 " : "update_i32 ") +
             bench::layout_name(layout) + " " + case_name("dense", n, replicas),
         wrong == 0 && e_ok,
         std::string(kStrict ? "bit for bit" : "within 1e-5") +
             (wrong == 0 ? "" : ", " + std::to_string(wrong) + " wrong, first " + first) +
             (e_ok ? ", e_r exact" : ", e_r wrong or slot 1 not cleared"));
}

}  // namespace

int main() {
  if (sbmc::gpu_device_count() == 0) {
    std::printf("skip_reason: no CUDA device (or no usable driver)\n");
    std::printf("GPU_LAYOUT_VERDICT: SKIP\n");
    return 77;
  }
  try {
    SBMC_CUDA_CHECK(cudaSetDevice(0));
    for (const std::int64_t n : {std::int64_t{1000}, std::int64_t{1031}}) {
      const std::int64_t n_pad = bench::padded(n);
      const auto elements = static_cast<std::size_t>(n_pad * n_pad);
      std::vector<std::int8_t> j_host(elements);
      sbmc::dense_rows_int8(sbmc::DenseSpinGlass{n, kDenseSeed}, 0, n_pad, n_pad,
                            std::span<std::int8_t>(j_host));
      DeviceBuffer<std::int8_t> j_i8(elements);
      DeviceBuffer<float> j_f32(elements);
      sbmc::gpu::copy_to_device(j_i8, std::span<const std::int8_t>(j_host));
      bench::launch_int8_to_float(j_i8.data(), j_f32.data(), elements, 0, nullptr);
      SBMC_CUDA_CHECK(cudaDeviceSynchronize());
      for (const int replicas : kReplicas) {
        dense_case(n, replicas, j_host, j_i8, j_f32);
        transpose_and_pack_case(n, replicas);
        for (const Layout layout : kLayouts) {
          update_case<float, float>(n, replicas, layout);
          update_case<std::int32_t, std::int8_t>(n, replicas, layout);
        }
      }
    }
    const sbmc::Graph g43 = sbmc::read_rudy(std::filesystem::path(SBMC_TEST_GSET_DIR) / "G43");
    const sbmc::Graph random = random_graph(1031);
    std::printf("graphs: G43 n=%lld edges=%zu, random n=%lld edges=%zu\n",
                static_cast<long long>(g43.n), g43.edges.size(), static_cast<long long>(random.n),
                random.edges.size());
    for (const int replicas : kReplicas) {
      sparse_case("G43", g43, replicas);
      sparse_case("random", random, replicas);
    }
  } catch (const std::exception& error) {
    report("UNEXPECTED_EXCEPTION", false, error.what());
  }
  std::printf("REJECTED_TOTAL: %d\n", g_rejected);
  std::printf("GPU_LAYOUT_VERDICT: %s\n", g_failures == 0 ? "PASS" : "FAIL");
  return g_failures == 0 ? 0 : 1;
}
