// C4: validate arguments on every host, then check the kernel and full trajectories.
#define DOCTEST_CONFIG_IMPLEMENT
#include <doctest/doctest.h>

#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include <sbmc/error.hpp>
#include <sbmc/sb_openmp.hpp>

namespace sbmc::detail {
void vnni_reference(const std::int8_t*, std::size_t, const std::int32_t*, std::uint8_t*,
                    std::int32_t*) noexcept;
void vnni_row(const std::int8_t*, std::size_t, const std::uint8_t*, std::int32_t,
              std::int32_t*) noexcept;
void vnni_rows2(const std::int8_t*, const std::int8_t*, std::size_t, const std::uint8_t*,
                std::int32_t, std::int32_t, std::int32_t*) noexcept;
}  // namespace sbmc::detail

namespace {
using namespace sbmc;
constexpr int kLanes = kSbOpenmpReplicasPerBlock;
int rows = 0, comparisons = 0;

TEST_CASE("C4 preconditions precede feature detection") {
  SbParams p;
  Instance inst = DenseSpinGlass{32769, 1};
  const auto reject = [&](const std::string& reason, int threads = 0) {
    try {
      run_sb_vnni(inst, p, threads);
      FAIL("accepted: " << reason);
    } catch (const InvalidArgument& error) {
      CHECK(std::string(error.what()) == "run_sb_vnni: " + reason);
    }
  };
  p.algorithm = static_cast<SbAlgorithm>(2);
  p.replicas = p.steps = 0;
  reject("threads = -1 must be >= 0 (0: the default number of OpenMP threads)", -1);
  reject("algorithm 2 is neither ballistic (0) nor discrete (1)");
  p.algorithm = SbAlgorithm::ballistic;
  reject("replicas = 0 must be at least 1");
  p.replicas = 1;
  reject("steps = 0 must be at least 1");
  p.steps = 1;
  p.dt = p.a0 = 0.0f;
  reject("dt = 0.000000 must be finite and > 0");
  p.dt = 1.0f;
  reject("a0 = 0.000000 must be finite and > 0");
  p.a0 = 1.0f;
  p.c0 = -1.0f;
  reject("c0 = -1.000000 must be finite and >= 0 (0: automatic)");
  p.c0 = 0.0f;
  p.eval_every = -1;
  reject("eval_every = -1 must be >= 0");
  p.eval_every = 0;
  p.first_replica = -1;
  reject("first_replica = -1 is negative");
  p.first_replica = 1LL << 32;
  reject("first_replica + replicas = 4294967296 + 1 exceeds 2^32");
  p.first_replica = 0;
  reject("C4 supports dSB only");
  p.algorithm = SbAlgorithm::discrete;
  reject("n = 32769: C4 stores the J of a DenseSpinGlass as dense INT8 and accepts n <= 32768");
  inst = Graph{0, {}};
  reject("total_weight: number of spins n = 0 is outside [1, 2147483647]");
  for (const Graph& g : {Graph{5, {{0, 1, 1}}}, Graph{2, {{0, 1, 128}}}, Graph{2, {{0, 1, -128}}},
                         Graph{32769, {}}}) {
    inst = g;
    reject(
        "C4 needs a dense INT8 J: a DenseSpinGlass, or a Graph with n <= 32768, "
        "|w| <= 127 and 8m >= n(n - 1)");
  }
  inst = DenseSpinGlass{1, 0};
  if (sb_vnni_available()) {
    reject("auto_c0: n = 1: at least 2 spins are needed");
  } else {
    try {
      run_sb_vnni(inst, p);
      FAIL("unavailable C4 accepted");
    } catch (const InvalidArgument&) {
      FAIL("feature detection must precede automatic c0");
    } catch (const Error& e) {
      CHECK(std::string(e.what()) == "run_sb_vnni: AVX-VNNI is not available on this CPU or build");
    }
  }
}

TEST_CASE("C4 packed operands and dot product against dense_row_sum") {
  if (!sb_vnni_available()) {
    return;
  }
  std::mt19937 rng(27);
  for (int n : {1, 2, 3, 4, 5, 31, 32, 63, 64, 65, 257, 3001, 32768}) {
    CAPTURE(n);
    const int groups = (n + 3) / 4;
    std::vector<std::int8_t> row(groups * 4), other(groups * 4);
    std::vector<std::int32_t> signs(n * kLanes);
    struct alignas(64) Group {
      std::uint8_t data[4 * kLanes];
    };
    std::vector<Group> buffer(groups);
    auto* u = reinterpret_cast<std::uint8_t*>(buffer.data());
    for (int trial = 0; trial < 5; ++trial) {
      for (int i = 0; i < n; ++i) {
        row[i] = trial == 0 ? 127 : trial == 1 ? -127 : static_cast<int>(rng() % 255) - 127;
        other[i] =
            static_cast<std::int8_t>(trial == 0 ? -127 : static_cast<int>(rng() % 255) - 127);
      }
      for (auto& s : signs) {
        s = trial < 2 || (rng() & 1) ? 1 : -1;
      }
      std::memset(u, 0xff, groups * 4 * kLanes);
      std::int32_t reference[kLanes], actual[kLanes];
      sbmc::detail::vnni_reference(row.data(), n, signs.data(), u, reference);
      bool packed = true;
      for (int i = 0; i < groups * 4; ++i) {
        for (int l = 0; l < kLanes; ++l) {
          const int expected = i < n ? signs[i * kLanes + l] + 1 : 0;
          packed &= u[(i / 4 * kLanes + l) * 4 + i % 4] == expected;
        }
      }
      REQUIRE(packed);
      const auto sum = std::accumulate(row.begin(), row.end(), std::int32_t{0});
      sbmc::detail::vnni_row(row.data(), groups, u, sum, actual);
      REQUIRE(std::equal(reference, reference + kLanes, actual));
      // The pair kernel on (row, other): the same u, both rows against the reference.
      std::int32_t second[kLanes], pair[2 * kLanes];
      sbmc::detail::vnni_reference(other.data(), n, signs.data(), u, second);
      const auto other_sum = std::accumulate(other.begin(), other.end(), std::int32_t{0});
      sbmc::detail::vnni_rows2(row.data(), other.data(), groups, u, sum, other_sum, pair);
      REQUIRE(std::equal(reference, reference + kLanes, pair));
      REQUIRE(std::equal(second, second + kLanes, pair + kLanes));
      ++rows;
    }
  }
}

bool same_bits(const std::vector<float>& a, const std::vector<float>& b) {
  return a.size() == b.size() &&
         (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0);
}

void compare(const SbResult& a, const SbResult& b) {
  CHECK(a.n == b.n);
  CHECK(a.replicas == b.replicas);
  CHECK(a.steps == b.steps);
  CHECK(a.first_replica == b.first_replica);
  CHECK(std::bit_cast<std::uint32_t>(a.c0) == std::bit_cast<std::uint32_t>(b.c0));
  CHECK(a.total_weight == b.total_weight);
  CHECK(a.trace_steps == b.trace_steps);
  REQUIRE(a.per_replica.size() == b.per_replica.size());
  for (std::size_t i = 0; i < a.per_replica.size(); ++i) {
    const auto& x = a.per_replica[i];
    const auto& y = b.per_replica[i];
    CHECK(x.best_energy == y.best_energy);
    CHECK(x.best_cut == y.best_cut);
    CHECK(x.best_step == y.best_step);
    CHECK(x.final_cut == y.final_cut);
  }
  CHECK(a.best_spins == b.best_spins);
  CHECK(same_bits(a.final_x, b.final_x));
  CHECK(same_bits(a.final_y, b.final_y));
  CHECK(same_bits(a.trace_x, b.trace_x));
  CHECK(same_bits(a.trace_y, b.trace_y));
  ++comparisons;
}

void trajectories(const Instance& inst) {
  const auto n = num_spins(inst);
  CAPTURE(n);
  for (int r : {1, 31, 32, 33, 100}) {
    for (int m : {1, 2, 50}) {
      SbParams p;
      p.replicas = r;
      p.steps = m;
      p.first_replica = 4097;
      p.seed = 123;
      // n <= 2 has zero variance or no off-diagonal entries.
      p.c0 = n <= 2 || m == 2 ? 0.03125f : 0.0f;
      for (int threads : {1, 2, 0}) {
        CAPTURE(r);
        CAPTURE(m);
        CAPTURE(threads);
        compare(run_sb_openmp(inst, p, threads), run_sb_vnni(inst, p, threads));
      }
    }
  }
}

TEST_CASE("C4 equals C1 bit for bit with both accumulator widths") {
  if (!sb_vnni_available()) {
    return;
  }
  for (int n : {1, 2, 3, 5, 31, 257, 1000, 3001}) {
    trajectories(DenseSpinGlass{n, n == 3 ? 2u : 1u});
  }
  for (int n : {200, 400}) {
    Graph graph{n, {}};
    for (int i = 0; i < n; ++i) {
      for (int j = i + 1; j < n; ++j) {
        const int weight = n == 200 ? 1 : 127 - (i + j) % 17;
        graph.edges.push_back({i, j, (i + j) % 2 ? weight : -weight});
      }
    }
    trajectories(graph);
  }
}
}  // namespace

int main(int argc, char** argv) {
  doctest::Context context(argc, argv);
  const int status = context.run();
  const bool available = sbmc::sb_vnni_available();
  std::cout << "C4_SUMMARY: avx_vnni=" << available << " rows=" << rows
            << " comparisons=" << comparisons << '\n';
  std::cout << "C4_VERDICT: " << (status ? "FAIL" : available ? "PASS" : "SKIP") << '\n';
  return status ? 1 : available ? 0 : 77;
}
