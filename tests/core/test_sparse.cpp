#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>
#include <omp.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <tuple>

#include <sbmc/error.hpp>
#include <sbmc/rudy.hpp>
#include <sbmc/sparse.hpp>

using namespace sbmc;
namespace {
auto key(Edge e) {
  return std::tuple{e.u, e.v, e.w};
}

void roundtrip(const Graph& g, int rows) {
  const auto a = csr_int8(g, rows);
  REQUIRE(a.rows == rows);
  REQUIRE(a.offsets.size() == rows + 1u);
  REQUIRE(a.offsets.front() == 0);
  REQUIRE(a.offsets.back() == static_cast<int>(2 * g.edges.size()));
  REQUIRE(a.offsets[g.n] == a.offsets.back());
  std::size_t edge = 0;
  for (int i = 0; i < rows; ++i) {
    int prev = -1;
    for (int k = a.offsets[i]; k < a.offsets[i + 1]; ++k) {
      const auto j = a.columns[k];
      REQUIRE(j > prev);
      REQUIRE(j != i);
      auto end = a.columns.begin() + a.offsets[j + 1];
      auto other = std::lower_bound(a.columns.begin() + a.offsets[j], end, i);
      REQUIRE(other != end);
      REQUIRE(*other == i);
      REQUIRE(a.values[other - a.columns.begin()] == a.values[k]);
      if (j > i) {
        REQUIRE(key(g.edges.at(edge++)) == key({i, j, -a.values[k]}));
      }
      prev = j;
    }
  }
  REQUIRE(edge == g.edges.size());
}
}  // namespace

TEST_CASE("Philox reference graphs and nested thresholds") {
  omp_set_num_threads(1);
  auto graph = [](int n, int seed, double p) {
    return diluted_spin_glass(n, seed, density_threshold(p));
  };
  auto a = graph(1000, 7, .01);
  omp_set_num_threads(16);
  auto same = graph(1000, 7, .01);
  REQUIRE(a.edges.size() == same.edges.size());
  for (std::size_t i = 0; i < a.edges.size(); ++i) {
    REQUIRE(key(a.edges[i]) == key(same.edges[i]));
  }
  auto b = graph(1000, 7, .5);
  auto c = graph(2000, 3, .001);
  auto check = [](const Graph& g, std::size_t count, int w, std::vector<Edge> ends) {
    REQUIRE(g.edges.size() == count);
    CHECK(total_weight(g) == w);
    for (int i = 0; i < 5; ++i) {
      CHECK(key(g.edges[i < 3 ? i : count - 5 + i]) == key(ends[i]));
    }
  };
  check(a, 4969, -187, {{0, 28, 1}, {0, 56, -1}, {0, 102, -1}, {964, 998, 1}, {972, 983, -1}});
  check(b, 249987, -667, {{0, 1, -1}, {0, 2, -1}, {0, 4, 1}, {996, 999, -1}, {998, 999, -1}});
  check(c, 2091, 11, {{0, 818, -1}, {0, 1901, 1}, {1, 704, 1}, {1935, 1941, 1}, {1949, 1994, -1}});
  CHECK(std::includes(b.edges.begin(), b.edges.end(), a.edges.begin(), a.edges.end(),
                      [](Edge x, Edge y) { return key(x) < key(y); }));
  auto complete = graph(300, 11, 1);
  DenseSpinGlass d{300, 11};
  REQUIRE(complete.edges.size() == 44850);
  CHECK(total_weight(complete) == -414);
  CHECK(total_weight(complete) == total_weight(d));
  for (auto e : complete.edges) {
    REQUIRE(e.w == -coupling(d, e.u, e.v));
  }
  roundtrip(a, 1024);
  roundtrip(c, 2048);
  roundtrip(read_rudy(std::string(SBMC_DATA_DIR) + "/gset/G1"), 896);
  for (double p : {.001, .01, .1, .5}) {
    const double mean = 1999000 * p;
    CHECK(std::abs(graph(2000, 3, p).edges.size() - mean) <= 6 * std::sqrt(mean * (1 - p)));
  }
}

TEST_CASE("integer thresholds, CSR rows and invalid input") {
  CHECK(density_threshold(.01) == 42949672);
  CHECK(density_threshold(.5) == (1ULL << 31));
  CHECK(density_threshold(1.) == (1ULL << 32));
  for (double p : {0., -.1, 1.5, std::numeric_limits<double>::quiet_NaN(),
                   std::numeric_limits<double>::infinity(), 1e-10}) {
    CHECK_THROWS_WITH_AS(density_threshold(p), doctest::Contains("density_threshold:"),
                         InvalidArgument);
  }
  CHECK_THROWS_WITH(diluted_spin_glass(0, 1, 1), "diluted_spin_glass: n must be in [1, 2^31 - 1]");
  CHECK_THROWS_WITH(diluted_spin_glass(1, 1, 0),
                    "diluted_spin_glass: threshold must be in [1, 2^32]");
  Graph g{4, {{0, 1, 1}, {0, 3, -2}, {1, 3, 7}}};
  auto a = csr_int8(g, 128);
  CHECK(std::vector<int>(a.offsets.begin(), a.offsets.begin() + 5) ==
        std::vector<int>{0, 2, 4, 4, 6});
  CHECK(a.columns == std::vector<int>{1, 3, 0, 3, 0, 1});
  CHECK(a.values == std::vector<std::int8_t>{-1, 2, -1, -7, 2, -7});
  roundtrip(g, 128);
  CHECK_THROWS_WITH(csr_int8(g, 3), "csr_int8: expected 1 <= n <= rows <= 2^31 - 1");
  g.edges.back().w = 128;
  CHECK_THROWS_WITH(csr_int8(g, 4), "csr_int8: weights must satisfy 1 <= |w| <= 127");
  g.edges.back() = g.edges.front();
  CHECK_THROWS_WITH(csr_int8(g, 4), "csr_int8: invalid or unordered edge");
}
