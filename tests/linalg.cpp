#include <tiledarray.h>
#include <random>
#include "TiledArray/config.h"
#include "unit_test_config.h"

#include "TiledArray/math/linalg/non-distributed/cholesky.h"
#include "TiledArray/math/linalg/non-distributed/heig.h"
#include "TiledArray/math/linalg/non-distributed/lu.h"
#include "TiledArray/math/linalg/non-distributed/svd.h"

#include "TiledArray/math/linalg/cholesky.h"
#include "TiledArray/math/linalg/heig.h"
#include "TiledArray/math/linalg/lu.h"
#include "TiledArray/math/linalg/svd.h"

#include "TiledArray/math/linalg/rank-local.h"

namespace TA = TiledArray;
namespace non_dist = TA::math::linalg::non_distributed;
namespace rank_local = TA::math::linalg::rank_local;

#if TILEDARRAY_HAS_SCALAPACK
namespace scalapack = TA::math::linalg::scalapack;
#include "TiledArray/math/linalg/scalapack/all.h"
#define TILEDARRAY_SCALAPACK_TEST(F, E)                           \
  GlobalFixture::world->gop.fence();                              \
  compare("TiledArray::scalapack", non_dist::F, scalapack::F, E); \
  GlobalFixture::world->gop.fence();                              \
  compare("TiledArray", non_dist::F, TiledArray::F, E);
#else
#define TILEDARRAY_SCALAPACK_TEST(...)
#endif

#if TILEDARRAY_HAS_TTG
#include "TiledArray/math/linalg/ttg/cholesky.h"
#define TILEDARRAY_TTG_TEST(F, E)    \
  GlobalFixture::world->gop.fence(); \
  compare("TiledArray::ttg", non_dist::F, TiledArray::math::linalg::ttg::F, E);
#else
#define TILEDARRAY_TTG_TEST(...)
#endif

struct ReferenceFixture {
  size_t N;
  std::vector<double> htoeplitz_vector;
  std::vector<double> exact_evals;

  inline double matrix_element_generator(int64_t i, int64_t j) {
#if 0
    // Generates a Hankel matrix: absurd condition number
    return i+j;
#else
    // Generates a Circulant matrix: good condition number
    return htoeplitz_vector[std::abs(i - j)];
#endif
  }

  template <typename Tile>
  inline double make_ta_reference(Tile& t, TA::Range const& range) {
    t = Tile(range, 0.0);
    auto lo = range.lobound_data();
    auto up = range.upbound_data();
    for (auto m = lo[0]; m < up[0]; ++m) {
      for (auto n = lo[1]; n < up[1]; ++n) {
        t(m, n) = matrix_element_generator(m, n);
      }
    }

    return norm(t);
  };

  ReferenceFixture(int64_t N = 1000)
      : N(N), htoeplitz_vector(N), exact_evals(N) {
    // Generate an hermitian Circulant vector
    std::fill(htoeplitz_vector.begin(), htoeplitz_vector.begin(), 0);
    htoeplitz_vector[0] = 100;
    std::default_random_engine gen(0);
    std::uniform_real_distribution<> dist(0., 1.);
    for (int64_t i = 1; i <= (N / 2); ++i) {
      double val = dist(gen);
      htoeplitz_vector[i] = val;
      htoeplitz_vector[N - i] = val;
    }

    // Compute exact eigenvalues
    const double ff = 2. * M_PI / N;
    for (int64_t j = 0; j < N; ++j) {
      double val = htoeplitz_vector[0];
      ;
      for (int64_t k = 1; k < N; ++k)
        val += htoeplitz_vector[N - k] * std::cos(ff * j * k);
      exact_evals[j] = val;
    }

    std::sort(exact_evals.begin(), exact_evals.end());
  }
};

struct LinearAlgebraFixture : ReferenceFixture {
#if TILEDARRAY_HAS_SCALAPACK

  blacspp::Grid grid;
  scalapack::BlockCyclicMatrix<double> ref_matrix;  // XXX: Just double is fine?

  LinearAlgebraFixture(int64_t N = 1000, int64_t NB = 128)
      : ReferenceFixture(N),
        grid(blacspp::Grid::square_grid(MPI_COMM_WORLD)),  // XXX: Is this safe?
        ref_matrix(*GlobalFixture::world, grid, N, N, NB, NB) {
    for (size_t i = 0; i < N; ++i) {
      for (size_t j = 0; j < N; ++j) {
        if (ref_matrix.dist().i_own(i, j)) {
          auto [i_local, j_local] = ref_matrix.dist().local_indx(i, j);
          ref_matrix.local_mat()(i_local, j_local) =
              matrix_element_generator(i, j);
        }
      }
    }
  }
#endif

  template <class A>
  static void compare(const char* context, const A& non_dist, const A& result,
                      double e) {
    // clang-format off
    BOOST_TEST_CONTEXT(context)
    ;
    // clang-format on
    auto diff_with_non_dist = (non_dist("i,j") - result("i,j")).norm().get();
    BOOST_CHECK_SMALL(diff_with_non_dist, e);
  }

  template <typename T, typename F, int... Is>
  static void for_each_pair_of_tuples_impl(T&& t1, T&& t2, F f,
                                           std::integer_sequence<int, Is...>) {
    auto l = {(f(std::get<Is>(t1), std::get<Is>(t2)), 0)...};
  }

  template <typename... Ts, typename F>
  static void for_each_pair_of_tuples(std::tuple<Ts...> const& t1,
                                      std::tuple<Ts...> const& t2, F f) {
    for_each_pair_of_tuples_impl(
        t1, t2, f, std::make_integer_sequence<int, sizeof...(Ts)>());
  }

  template <class... As>
  static void compare(const char* context, const std::tuple<As...>& non_dist,
                      const std::tuple<As...>& result, double e) {
    for_each_pair_of_tuples(non_dist, result, [&](auto& arg1, auto& arg2) {
      compare(context, arg1, arg2, e);
    });
  }
};

TA::TiledRange gen_trange(size_t N, const std::vector<size_t>& TA_NBs) {
  TA_ASSERT(TA_NBs.size() > 0);

  std::default_random_engine gen(0);
  std::uniform_int_distribution<> dist(0, TA_NBs.size() - 1);
  auto rand_indx = [&]() { return dist(gen); };
  auto rand_nb = [&]() { return TA_NBs[rand_indx()]; };

  std::vector<size_t> t_boundaries = {0};
  auto TA_NB = rand_nb();
  while (t_boundaries.back() + TA_NB < N) {
    t_boundaries.emplace_back(t_boundaries.back() + TA_NB);
    TA_NB = rand_nb();
  }
  t_boundaries.emplace_back(N);

  std::vector<TA::TiledRange1> ranges(
      2, TA::TiledRange1(t_boundaries.begin(), t_boundaries.end()));

  return TA::TiledRange(ranges.begin(), ranges.end());
};

BOOST_FIXTURE_TEST_SUITE(linear_algebra_suite, LinearAlgebraFixture)

#if TILEDARRAY_HAS_SCALAPACK

BOOST_AUTO_TEST_CASE(bc_to_uniform_dense_tiled_array_test) {
  GlobalFixture::world->gop.fence();

  auto [M, N] = ref_matrix.dims();
  BOOST_REQUIRE_EQUAL(M, N);

  auto NB = ref_matrix.dist().nb();

  auto trange = gen_trange(N, {static_cast<size_t>(NB)});

  auto ref_ta = TA::make_array<TA::TArray<double>>(
      *GlobalFixture::world, trange,
      [this](TA::Tensor<double>& t, TA::Range const& range) -> double {
        return this->make_ta_reference(t, range);
      });

  GlobalFixture::world->gop.fence();
  auto test_ta =
      scalapack::block_cyclic_to_array<TA::TArray<double>>(ref_matrix, trange);
  GlobalFixture::world->gop.fence();

  auto norm_diff =
      (ref_ta("i,j") - test_ta("i,j")).norm(*GlobalFixture::world).get();

  BOOST_CHECK_SMALL(norm_diff, std::numeric_limits<double>::epsilon());

  GlobalFixture::world->gop.fence();
};

BOOST_AUTO_TEST_CASE(bc_to_uniform_dense_tiled_array_all_small_test) {
  GlobalFixture::world->gop.fence();

  auto [M, N] = ref_matrix.dims();
  BOOST_REQUIRE_EQUAL(M, N);

  auto NB = ref_matrix.dist().nb();

  auto trange = gen_trange(N, {static_cast<size_t>(NB / 2)});

  auto ref_ta = TA::make_array<TA::TArray<double>>(
      *GlobalFixture::world, trange,
      [this](TA::Tensor<double>& t, TA::Range const& range) -> double {
        return this->make_ta_reference(t, range);
      });

  GlobalFixture::world->gop.fence();
  auto test_ta =
      scalapack::block_cyclic_to_array<TA::TArray<double>>(ref_matrix, trange);
  GlobalFixture::world->gop.fence();

  auto norm_diff =
      (ref_ta("i,j") - test_ta("i,j")).norm(*GlobalFixture::world).get();

  BOOST_CHECK_SMALL(norm_diff, std::numeric_limits<double>::epsilon());

  GlobalFixture::world->gop.fence();
};

BOOST_AUTO_TEST_CASE(uniform_dense_tiled_array_to_bc_test) {
  GlobalFixture::world->gop.fence();

  auto [M, N] = ref_matrix.dims();
  BOOST_REQUIRE_EQUAL(M, N);

  auto NB = ref_matrix.dist().nb();

  auto trange = gen_trange(N, {static_cast<size_t>(NB)});

  auto ref_ta = TA::make_array<TA::TArray<double>>(
      *GlobalFixture::world, trange,
      [this](TA::Tensor<double>& t, TA::Range const& range) -> double {
        return this->make_ta_reference(t, range);
      });

  GlobalFixture::world->gop.fence();
  auto test_matrix = scalapack::array_to_block_cyclic(ref_ta, grid, NB, NB);
  GlobalFixture::world->gop.fence();

  double local_norm_diff =
      (test_matrix.local_mat() - ref_matrix.local_mat()).norm();
  local_norm_diff *= local_norm_diff;

  double norm_diff;
  MPI_Allreduce(&local_norm_diff, &norm_diff, 1, MPI_DOUBLE, MPI_SUM,
                MPI_COMM_WORLD);

  norm_diff = std::sqrt(norm_diff);

  BOOST_CHECK_SMALL(norm_diff, std::numeric_limits<double>::epsilon());

  GlobalFixture::world->gop.fence();
};

BOOST_AUTO_TEST_CASE(bc_to_random_dense_tiled_array_test) {
  GlobalFixture::world->gop.fence();

  auto [M, N] = ref_matrix.dims();
  BOOST_REQUIRE_EQUAL(M, N);

  [[maybe_unused]] auto NB = ref_matrix.dist().nb();

  auto trange = gen_trange(N, {107ul, 113ul, 211ul, 151ul});

  auto ref_ta = TA::make_array<TA::TArray<double>>(
      *GlobalFixture::world, trange,
      [this](TA::Tensor<double>& t, TA::Range const& range) -> double {
        return this->make_ta_reference(t, range);
      });

  GlobalFixture::world->gop.fence();
  auto test_ta =
      scalapack::block_cyclic_to_array<TA::TArray<double>>(ref_matrix, trange);
  GlobalFixture::world->gop.fence();

  auto norm_diff =
      (ref_ta("i,j") - test_ta("i,j")).norm(*GlobalFixture::world).get();

  BOOST_CHECK_SMALL(norm_diff, std::numeric_limits<double>::epsilon());

  GlobalFixture::world->gop.fence();
};

BOOST_AUTO_TEST_CASE(random_dense_tiled_array_to_bc_test) {
  GlobalFixture::world->gop.fence();

  auto [M, N] = ref_matrix.dims();
  BOOST_REQUIRE_EQUAL(M, N);

  auto NB = ref_matrix.dist().nb();

  auto trange = gen_trange(N, {107ul, 113ul, 211ul, 151ul});

  auto ref_ta = TA::make_array<TA::TArray<double>>(
      *GlobalFixture::world, trange,
      [this](TA::Tensor<double>& t, TA::Range const& range) -> double {
        return this->make_ta_reference(t, range);
      });

  GlobalFixture::world->gop.fence();
  auto test_matrix = scalapack::array_to_block_cyclic(ref_ta, grid, NB, NB);
  GlobalFixture::world->gop.fence();

  double local_norm_diff =
      (test_matrix.local_mat() - ref_matrix.local_mat()).norm();
  local_norm_diff *= local_norm_diff;

  double norm_diff;
  MPI_Allreduce(&local_norm_diff, &norm_diff, 1, MPI_DOUBLE, MPI_SUM,
                MPI_COMM_WORLD);

  norm_diff = std::sqrt(norm_diff);

  BOOST_CHECK_SMALL(norm_diff, std::numeric_limits<double>::epsilon());

  GlobalFixture::world->gop.fence();
};

BOOST_AUTO_TEST_CASE(bc_to_sparse_tiled_array_test) {
  GlobalFixture::world->gop.fence();

  auto [M, N] = ref_matrix.dims();
  BOOST_REQUIRE_EQUAL(M, N);

  auto NB = ref_matrix.dist().nb();

  auto trange = gen_trange(N, {static_cast<size_t>(NB)});

  // test with TA and btas tile
  using typelist_t =
      std::tuple<TA::Tensor<double>, btas::Tensor<double, TA::Range>>;
  typelist_t typevals;

  auto test = [&](const auto& typeval_ref) {
    using Tile = std::decay_t<decltype(typeval_ref)>;
    using Array = TA::DistArray<Tile, TA::SparsePolicy>;

    auto ref_ta = TA::make_array<Array>(
        *GlobalFixture::world, trange,
        [this](Tile& t, TA::Range const& range) -> double {
          return this->make_ta_reference(t, range);
        });

    GlobalFixture::world->gop.fence();
    auto test_ta = scalapack::block_cyclic_to_array<Array>(ref_matrix, trange);
    GlobalFixture::world->gop.fence();

    auto norm_diff =
        (ref_ta("i,j") - test_ta("i,j")).norm(*GlobalFixture::world).get();

    BOOST_CHECK_SMALL(norm_diff, std::numeric_limits<double>::epsilon());

    GlobalFixture::world->gop.fence();
  };

  test(std::get<0>(typevals));
  test(std::get<1>(typevals));
};

BOOST_AUTO_TEST_CASE(sparse_tiled_array_to_bc_test) {
  GlobalFixture::world->gop.fence();

  auto [M, N] = ref_matrix.dims();
  BOOST_REQUIRE_EQUAL(M, N);

  auto NB = ref_matrix.dist().nb();

  auto trange = gen_trange(N, {static_cast<size_t>(NB)});

  // test with TA and btas tile
  using typelist_t =
      std::tuple<TA::Tensor<double>, btas::Tensor<double, TA::Range>>;
  typelist_t typevals;

  auto test = [&](const auto& typeval_ref) {
    using Tile = std::decay_t<decltype(typeval_ref)>;
    using Array = TA::DistArray<Tile, TA::SparsePolicy>;

    auto ref_ta = TA::make_array<Array>(
        *GlobalFixture::world, trange,
        [this](Tile& t, TA::Range const& range) -> double {
          return this->make_ta_reference(t, range);
        });

    GlobalFixture::world->gop.fence();
    auto test_matrix = scalapack::array_to_block_cyclic(ref_ta, grid, NB, NB);
    GlobalFixture::world->gop.fence();

    double local_norm_diff =
        (test_matrix.local_mat() - ref_matrix.local_mat()).norm();
    local_norm_diff *= local_norm_diff;

    double norm_diff;
    MPI_Allreduce(&local_norm_diff, &norm_diff, 1, MPI_DOUBLE, MPI_SUM,
                  MPI_COMM_WORLD);

    norm_diff = std::sqrt(norm_diff);

    BOOST_CHECK_SMALL(norm_diff, std::numeric_limits<double>::epsilon());

    GlobalFixture::world->gop.fence();
  };

  test(std::get<0>(typevals));
  test(std::get<1>(typevals));
};

BOOST_AUTO_TEST_CASE(const_tiled_array_to_bc_test) {
  GlobalFixture::world->gop.fence();

  auto [M, N] = ref_matrix.dims();
  BOOST_REQUIRE_EQUAL(M, N);

  auto NB = ref_matrix.dist().nb();

  auto trange = gen_trange(N, {static_cast<size_t>(NB)});

  const TA::TArray<double> ref_ta = TA::make_array<TA::TArray<double>>(
      *GlobalFixture::world, trange,
      [this](TA::Tensor<double>& t, TA::Range const& range) -> double {
        return this->make_ta_reference(t, range);
      });

  GlobalFixture::world->gop.fence();
  auto test_matrix = scalapack::array_to_block_cyclic(ref_ta, grid, NB, NB);
  GlobalFixture::world->gop.fence();

  double local_norm_diff =
      (test_matrix.local_mat() - ref_matrix.local_mat()).norm();
  local_norm_diff *= local_norm_diff;

  double norm_diff;
  MPI_Allreduce(&local_norm_diff, &norm_diff, 1, MPI_DOUBLE, MPI_SUM,
                MPI_COMM_WORLD);

  norm_diff = std::sqrt(norm_diff);

  BOOST_CHECK_SMALL(norm_diff, std::numeric_limits<double>::epsilon());

  GlobalFixture::world->gop.fence();
};

#endif  // TILEDARRAY_HAS_SCALAPACK

BOOST_AUTO_TEST_CASE(heig_same_tiling) {
  GlobalFixture::world->gop.fence();

  auto trange = gen_trange(N, {128ul});

  const auto ref_ta = TA::make_array<TA::TArray<double>>(
      *GlobalFixture::world, trange,
      [this](TA::Tensor<double>& t, TA::Range const& range) -> double {
        return this->make_ta_reference(t, range);
      });

  auto [evals, evecs] = heig(ref_ta);
  auto [evals_non_dist, evecs_non_dist] = non_dist::heig(ref_ta);

  BOOST_CHECK(evecs.trange() == ref_ta.trange());

  // Check eigenvalue correctness
  double tol = N * N * std::numeric_limits<double>::epsilon();
  for (int64_t i = 0; i < N; ++i) {
    BOOST_CHECK_SMALL(std::abs(evals[i] - exact_evals[i]), tol);
    BOOST_CHECK_SMALL(std::abs(evals_non_dist[i] - exact_evals[i]), tol);
  }

  // check eigenvectors by reconstruction
  auto reconstruction_check = [&](const auto& s, const auto& U,
                                  const auto str) {
    using Array = TA::TArray<double>;
    auto S =
        TA::diagonal_array<Array>(U.world(), U.trange(), s.begin(), s.end());
    Array err;
    err("i,j") = U("i,k") * S("k,l") * U("j,l").conj() - ref_ta("i,j");
    auto err_l2 = TA::norm2(err);
    const double epsilon = N * N * std::numeric_limits<double>::epsilon();
    BOOST_CHECK(err_l2 < epsilon);
    // std::cout << str << " ||U s U† - A||_2 = " << err_l2 << std::endl;
  };
  reconstruction_check(evals, evecs, "heig");
  reconstruction_check(evals_non_dist, evecs_non_dist, "non_dist::heig");

  GlobalFixture::world->gop.fence();
}

BOOST_AUTO_TEST_CASE(heig_diff_tiling) {
  GlobalFixture::world->gop.fence();
  auto trange = gen_trange(N, {128ul});

  auto ref_ta = TA::make_array<TA::TArray<double>>(
      *GlobalFixture::world, trange,
      [this](TA::Tensor<double>& t, TA::Range const& range) -> double {
        return this->make_ta_reference(t, range);
      });

  auto new_trange = gen_trange(N, {64ul});
  auto [evals, evecs] = non_dist::heig(ref_ta, new_trange);
  auto [evals_non_dist, evecs_non_dist] = non_dist::heig(ref_ta, new_trange);

  BOOST_CHECK(evecs.trange() == new_trange);

  // check eigenvectors against non_dist only, for now ...
  decltype(evecs) evecs_error;
  evecs_error("i,j") = evecs_non_dist("i,j") - evecs("i,j");
  // TODO need to fix phases of the eigenvectors to be able to compare ...
  // BOOST_CHECK_SMALL(evecs_error("i,j").norm().get(),
  //                  N * N * std::numeric_limits<double>::epsilon());

  // Check eigenvalue correctness
  double tol = N * N * std::numeric_limits<double>::epsilon();
  for (int64_t i = 0; i < N; ++i) {
    BOOST_CHECK_SMALL(std::abs(evals[i] - exact_evals[i]), tol);
    BOOST_CHECK_SMALL(std::abs(evals_non_dist[i] - exact_evals[i]), tol);
  }

  GlobalFixture::world->gop.fence();
}

BOOST_AUTO_TEST_CASE(heig_generalized) {
  GlobalFixture::world->gop.fence();

  auto trange = gen_trange(N, {128ul});

  auto ref_ta = TA::make_array<TA::TSpArray<double>>(
      *GlobalFixture::world, trange,
      [this](TA::Tensor<double>& t, TA::Range const& range) -> double {
        return this->make_ta_reference(t, range);
      });

  auto dense_iden = TA::make_array<TA::TArray<double>>(
      *GlobalFixture::world, trange,
      [](TA::Tensor<double>& t, TA::Range const& range) -> double {
        t = TA::Tensor<double>(range, 0.0);
        auto lo = range.lobound_data();
        auto up = range.upbound_data();
        for (auto m = lo[0]; m < up[0]; ++m)
          for (auto n = lo[1]; n < up[1]; ++n)
            if (m == n) t(m, n) = 1.;

        return t.norm();
      });

  GlobalFixture::world->gop.fence();
  auto [evals, evecs] = non_dist::heig(ref_ta, dense_iden);
  // auto evals = heig( ref_ta );

  BOOST_CHECK(evecs.trange() == ref_ta.trange());

  // TODO: Check validity of eigenvectors, not crucial for the time being

  // Check eigenvalue correctness
  double tol = N * N * std::numeric_limits<double>::epsilon();
  for (int64_t i = 0; i < N; ++i)
    BOOST_CHECK_SMALL(std::abs(evals[i] - exact_evals[i]), tol);

  GlobalFixture::world->gop.fence();
}

BOOST_AUTO_TEST_CASE(cholesky) {
  GlobalFixture::world->gop.fence();

  auto trange = gen_trange(N, {128ul});

  auto A = TA::make_array<TA::TArray<double>>(
      *GlobalFixture::world, trange,
      [this](TA::Tensor<double>& t, TA::Range const& range) -> double {
        return this->make_ta_reference(t, range);
      });

  auto L = TiledArray::cholesky(A);

  BOOST_CHECK(L.trange() == A.trange());

  decltype(A) A_minus_LLt;
  A_minus_LLt("i,j") = A("i,j") - L("i,k") * L("j,k").conj();

  const double epsilon = N * N * std::numeric_limits<double>::epsilon();

  BOOST_CHECK_SMALL(A_minus_LLt("i,j").norm().get(), epsilon);

  // check against NON_DIST also
  auto L_ref = non_dist::cholesky(A);
  decltype(L) L_diff;
  L_diff("i,j") = L("i,j") - L_ref("i,j");

  BOOST_CHECK_SMALL(L_diff("i,j").norm().get(), epsilon);

  TILEDARRAY_SCALAPACK_TEST(cholesky(A), epsilon);

  TILEDARRAY_TTG_TEST(cholesky(A), epsilon);
}

BOOST_AUTO_TEST_CASE(cholesky_linv) {
  GlobalFixture::world->gop.fence();

  auto trange = gen_trange(N, {128ul});

  auto A = TA::make_array<TA::TArray<double>>(
      *GlobalFixture::world, trange,
      [this](TA::Tensor<double>& t, TA::Range const& range) -> double {
        return this->make_ta_reference(t, range);
      });
  decltype(A) Acopy = A.clone();

  auto Linv = TA::cholesky_linv(A);

  BOOST_CHECK(Linv.trange() == A.trange());

  TA::TArray<double> tmp(*GlobalFixture::world, trange);
  tmp("i,j") = Linv("i,k") * A("k,j");
  A("i,j") = tmp("i,k") * Linv("j,k");

  TA::foreach_inplace(A, [](TA::Tensor<double>& tile) {
    auto range = tile.range();
    auto lo = range.lobound_data();
    auto up = range.upbound_data();
    for (auto m = lo[0]; m < up[0]; ++m)
      for (auto n = lo[1]; n < up[1]; ++n)
        if (m == n) {
          tile(m, n) -= 1.;
        }
  });

  double epsilon = N * N * std::numeric_limits<double>::epsilon();
  double norm = A("i,j").norm().get();

  BOOST_CHECK_SMALL(norm, epsilon);

  TILEDARRAY_SCALAPACK_TEST(cholesky_linv<false>(Acopy), epsilon);

  TILEDARRAY_TTG_TEST(cholesky_linv<false>(Acopy), epsilon);
}

BOOST_AUTO_TEST_CASE(cholesky_linv_retl) {
  GlobalFixture::world->gop.fence();

  auto trange = gen_trange(N, {128ul});

  auto A = TA::make_array<TA::TArray<double>>(
      *GlobalFixture::world, trange,
      [this](TA::Tensor<double>& t, TA::Range const& range) -> double {
        return this->make_ta_reference(t, range);
      });

  auto [L, Linv] = TA::cholesky_linv<true>(A);

  BOOST_CHECK(Linv.trange() == A.trange());
  BOOST_CHECK(L.trange() == A.trange());

  TA::TArray<double> tmp(*GlobalFixture::world, trange);
  tmp("i,j") = Linv("i,k") * L("k,j");

  TA::foreach_inplace(tmp, [](TA::Tensor<double>& tile) {
    auto range = tile.range();
    auto lo = range.lobound_data();
    auto up = range.upbound_data();
    for (auto m = lo[0]; m < up[0]; ++m)
      for (auto n = lo[1]; n < up[1]; ++n)
        if (m == n) {
          tile(m, n) -= 1.;
        }
  });

  double epsilon = N * N * std::numeric_limits<double>::epsilon();
  double norm = tmp("i,j").norm(*GlobalFixture::world).get();

  BOOST_CHECK_SMALL(norm, epsilon);

  TILEDARRAY_SCALAPACK_TEST(cholesky_linv<true>(A), epsilon);

  TILEDARRAY_TTG_TEST(cholesky_linv<true>(A), epsilon);
}

BOOST_AUTO_TEST_CASE(cholesky_solve) {
  GlobalFixture::world->gop.fence();

  auto trange = gen_trange(N, {128ul});

  auto A = TA::make_array<TA::TArray<double>>(
      *GlobalFixture::world, trange,
      [this](TA::Tensor<double>& t, TA::Range const& range) -> double {
        return this->make_ta_reference(t, range);
      });

  auto iden = non_dist::cholesky_solve(A, A);
  BOOST_CHECK(iden.trange() == A.trange());

  auto iden_non_dist = non_dist::cholesky_solve(A, A);
  decltype(iden) iden_error;
  iden_error("i,j") = iden("i,j") - iden_non_dist("i,j");
  BOOST_CHECK_SMALL(iden_error("i,j").norm().get(),
                    N * N * std::numeric_limits<double>::epsilon());

  TA::foreach_inplace(iden, [](TA::Tensor<double>& tile) {
    auto range = tile.range();
    auto lo = range.lobound_data();
    auto up = range.upbound_data();
    for (auto m = lo[0]; m < up[0]; ++m)
      for (auto n = lo[1]; n < up[1]; ++n)
        if (m == n) {
          tile(m, n) -= 1.;
        }
  });

  double norm = iden("i,j").norm(*GlobalFixture::world).get();
  BOOST_CHECK_SMALL(norm, N * N * std::numeric_limits<double>::epsilon());

  GlobalFixture::world->gop.fence();
}

BOOST_AUTO_TEST_CASE(cholesky_lsolve) {
  GlobalFixture::world->gop.fence();

  auto trange = gen_trange(N, {128ul});

  auto A = TA::make_array<TA::TArray<double>>(
      *GlobalFixture::world, trange,
      [this](TA::Tensor<double>& t, TA::Range const& range) -> double {
        return this->make_ta_reference(t, range);
      });

  // Should produce X = L**H
  auto [L, X] = TiledArray::cholesky_lsolve(TA::NoTranspose, A, A);
  BOOST_CHECK(X.trange() == A.trange());
  BOOST_CHECK(L.trange() == A.trange());

  // first, test against NON_DIST
  auto [L_non_dist, X_non_dist] =
      non_dist::cholesky_lsolve(TA::NoTranspose, A, A);
  decltype(L) L_error;
  L_error("i,j") = L("i,j") - L_non_dist("i,j");
  BOOST_CHECK_SMALL(L_error("i,j").norm().get(),
                    N * N * std::numeric_limits<double>::epsilon());
  decltype(X) X_error;
  X_error("i,j") = X("i,j") - X_non_dist("i,j");
  BOOST_CHECK_SMALL(X_error("i,j").norm().get(),
                    N * N * std::numeric_limits<double>::epsilon());

  X("i,j") -= L("j,i");

  double norm = X("i,j").norm(*GlobalFixture::world).get();
  BOOST_CHECK_SMALL(norm, N * N * std::numeric_limits<double>::epsilon());

  GlobalFixture::world->gop.fence();
}

BOOST_AUTO_TEST_CASE(qr_solve) {
  GlobalFixture::world->gop.fence();

  auto trange = gen_trange(N, {128ul});

  auto ref_ta = TA::make_array<TA::TArray<double>>(
      *GlobalFixture::world, trange,
      [this](TA::Tensor<double>& t, TA::Range const& range) -> double {
        return this->make_ta_reference(t, range);
      });

  auto iden = non_dist::qr_solve(ref_ta, ref_ta);

  BOOST_CHECK(iden.trange() == ref_ta.trange());

  TA::foreach_inplace(iden, [](TA::Tensor<double>& tile) {
    auto range = tile.range();
    auto lo = range.lobound_data();
    auto up = range.upbound_data();
    for (auto m = lo[0]; m < up[0]; ++m)
      for (auto n = lo[1]; n < up[1]; ++n)
        if (m == n) {
          tile(m, n) -= 1.;
        }
  });

  double epsilon = N * N * std::numeric_limits<double>::epsilon();
  double norm = iden("i,j").norm(*GlobalFixture::world).get();

  BOOST_CHECK_SMALL(norm, epsilon);
  GlobalFixture::world->gop.fence();
}

BOOST_AUTO_TEST_CASE(lu_solve) {
  GlobalFixture::world->gop.fence();

  auto trange = gen_trange(N, {128ul});

  auto ref_ta = TA::make_array<TA::TArray<double>>(
      *GlobalFixture::world, trange,
      [this](TA::Tensor<double>& t, TA::Range const& range) -> double {
        return this->make_ta_reference(t, range);
      });

  auto iden = TiledArray::lu_solve(ref_ta, ref_ta);

  BOOST_CHECK(iden.trange() == ref_ta.trange());

  TA::foreach_inplace(iden, [](TA::Tensor<double>& tile) {
    auto range = tile.range();
    auto lo = range.lobound_data();
    auto up = range.upbound_data();
    for (auto m = lo[0]; m < up[0]; ++m)
      for (auto n = lo[1]; n < up[1]; ++n)
        if (m == n) {
          tile(m, n) -= 1.;
        }
  });

  double epsilon = N * N * std::numeric_limits<double>::epsilon();
  double norm = iden("i,j").norm(*GlobalFixture::world).get();

  BOOST_CHECK_SMALL(norm, epsilon);
  TILEDARRAY_SCALAPACK_TEST(lu_solve(ref_ta, ref_ta), epsilon);

  GlobalFixture::world->gop.fence();
}

BOOST_AUTO_TEST_CASE(lu_inv) {
  GlobalFixture::world->gop.fence();

  auto trange = gen_trange(N, {128ul});

  auto ref_ta = TA::make_array<TA::TArray<double>>(
      *GlobalFixture::world, trange,
      [this](TA::Tensor<double>& t, TA::Range const& range) -> double {
        return this->make_ta_reference(t, range);
      });

  TA::TArray<double> iden(*GlobalFixture::world, trange);

  auto Ainv = TiledArray::lu_inv(ref_ta);
  iden("i,j") = Ainv("i,k") * ref_ta("k,j");

  BOOST_CHECK(iden.trange() == ref_ta.trange());

  TA::foreach_inplace(iden, [](TA::Tensor<double>& tile) {
    auto range = tile.range();
    auto lo = range.lobound_data();
    auto up = range.upbound_data();
    for (auto m = lo[0]; m < up[0]; ++m)
      for (auto n = lo[1]; n < up[1]; ++n)
        if (m == n) {
          tile(m, n) -= 1.;
        }
  });

  double epsilon = N * N * std::numeric_limits<double>::epsilon();
  double norm = iden("i,j").norm(*GlobalFixture::world).get();

  BOOST_CHECK_SMALL(norm, epsilon);
  TILEDARRAY_SCALAPACK_TEST(lu_inv(ref_ta), epsilon);

  GlobalFixture::world->gop.fence();
}

#if 1
BOOST_AUTO_TEST_CASE(svd_values_only) {
  GlobalFixture::world->gop.fence();

  auto trange = gen_trange(N, {128ul});

  auto ref_ta = TA::make_array<TA::TArray<double>>(
      *GlobalFixture::world, trange,
      [this](TA::Tensor<double>& t, TA::Range const& range) -> double {
        return this->make_ta_reference(t, range);
      });

  auto S = svd<TA::SVD::ValuesOnly>(ref_ta, trange, trange);

  std::vector exact_singular_values = exact_evals;
  std::sort(exact_singular_values.begin(), exact_singular_values.end(),
            std::greater<double>());

  // Check singular value correctness
  double tol = N * N * std::numeric_limits<double>::epsilon();
  for (int64_t i = 0; i < N; ++i)
    BOOST_CHECK_SMALL(std::abs(S[i] - exact_singular_values[i]), tol);
  GlobalFixture::world->gop.fence();
}

BOOST_AUTO_TEST_CASE(svd_leftvectors) {
  GlobalFixture::world->gop.fence();

  auto trange = gen_trange(N, {128ul});

  auto ref_ta = TA::make_array<TA::TArray<double>>(
      *GlobalFixture::world, trange,
      [this](TA::Tensor<double>& t, TA::Range const& range) -> double {
        return this->make_ta_reference(t, range);
      });

  auto [S, U] = svd<TA::SVD::LeftVectors>(ref_ta, trange, trange);

  std::vector exact_singular_values = exact_evals;
  std::sort(exact_singular_values.begin(), exact_singular_values.end(),
            std::greater<double>());

  // Check singular value correctness
  double tol = N * N * std::numeric_limits<double>::epsilon();
  for (int64_t i = 0; i < N; ++i)
    BOOST_CHECK_SMALL(std::abs(S[i] - exact_singular_values[i]), tol);
  GlobalFixture::world->gop.fence();
}

BOOST_AUTO_TEST_CASE(svd_rightvectors) {
  GlobalFixture::world->gop.fence();

  auto trange = gen_trange(N, {128ul});

  auto ref_ta = TA::make_array<TA::TArray<double>>(
      *GlobalFixture::world, trange,
      [this](TA::Tensor<double>& t, TA::Range const& range) -> double {
        return this->make_ta_reference(t, range);
      });

  auto [S, VT] = svd<TA::SVD::RightVectors>(ref_ta, trange, trange);

  std::vector exact_singular_values = exact_evals;
  std::sort(exact_singular_values.begin(), exact_singular_values.end(),
            std::greater<double>());

  // Check singular value correctness
  double tol = N * N * std::numeric_limits<double>::epsilon();
  for (int64_t i = 0; i < N; ++i)
    BOOST_CHECK_SMALL(std::abs(S[i] - exact_singular_values[i]), tol);
  GlobalFixture::world->gop.fence();
}

BOOST_AUTO_TEST_CASE(svd_allvectors) {
  GlobalFixture::world->gop.fence();

  auto trange = gen_trange(N, {128ul});

  auto ref_ta = TA::make_array<TA::TArray<double>>(
      *GlobalFixture::world, trange,
      [this](TA::Tensor<double>& t, TA::Range const& range) -> double {
        return this->make_ta_reference(t, range);
      });

  auto [S, U, VT] = svd<TA::SVD::AllVectors>(ref_ta, trange, trange);

  std::vector exact_singular_values = exact_evals;
  std::sort(exact_singular_values.begin(), exact_singular_values.end(),
            std::greater<double>());

  // Check singular value correctness
  double tol = N * N * std::numeric_limits<double>::epsilon();
  for (int64_t i = 0; i < N; ++i)
    BOOST_CHECK_SMALL(std::abs(S[i] - exact_singular_values[i]), tol);
  GlobalFixture::world->gop.fence();
}
#endif

template <bool use_scalapack, typename ArrayT>
void householder_qr_q_only_test(const ArrayT& A, double tol) {
  using value_type = typename ArrayT::element_type;

#if TILEDARRAY_HAS_SCALAPACK
  auto Q = use_scalapack ? scalapack::householder_qr<true>(A)
                         : non_dist::householder_qr<true>(A);
#else
  static_assert(not use_scalapack);
  auto Q = non_dist::householder_qr<true>(A);
#endif

  // Make sure the Q is orthogonal at least
  TA::TArray<double> Iden;
  Iden("i,j") = Q("k,i") * Q("k,j");
  Iden.make_replicated();
  auto I_eig = TA::array_to_eigen(Iden);
  const auto N = A.trange().dim(1).extent();
  BOOST_CHECK_SMALL((I_eig - decltype(I_eig)::Identity(N, N)).norm(), tol);
}

template <bool use_scalapack, typename ArrayT>
void householder_qr_test(const ArrayT& A, double tol) {
#if TILEDARRAY_HAS_SCALAPACK
  auto [Q, R] = use_scalapack ? scalapack::householder_qr<false>(A)
                              : non_dist::householder_qr<false>(A);
#else
  static_assert(not use_scalapack);
  auto [Q, R] = householder_qr<false>(A);
#endif

  // Check reconstruction error
  TA::TArray<double> QR_ERROR;
  QR_ERROR("i,j") = A("i,j") - Q("i,k") * R("k,j");
  BOOST_CHECK_SMALL(QR_ERROR("i,j").norm().get(), tol);

  // Check orthonormality of Q
  TA::TArray<double> Iden;
  Iden("i,j") = Q("k,i") * Q("k,j");
  Iden.make_replicated();
  auto I_eig = TA::array_to_eigen(Iden);
  const auto N = A.trange().dim(1).extent();
  BOOST_CHECK_SMALL((I_eig - decltype(I_eig)::Identity(N, N)).norm(), tol);
}

BOOST_AUTO_TEST_CASE(householder_qr_q_only) {
  GlobalFixture::world->gop.fence();

  auto trange = gen_trange(N, {128ul});

  auto ref_ta = TA::make_array<TA::TArray<double>>(
      *GlobalFixture::world, trange,
      [this](TA::Tensor<double>& t, TA::Range const& range) -> double {
        return this->make_ta_reference(t, range);
      });

  double tol = N * N * std::numeric_limits<double>::epsilon();
  householder_qr_q_only_test<false>(ref_ta, tol);
#if TILEDARRAY_HAS_SCALAPACK
  householder_qr_q_only_test<true>(ref_ta, tol);
#endif

  GlobalFixture::world->gop.fence();
}

BOOST_AUTO_TEST_CASE(householder_qr) {
  GlobalFixture::world->gop.fence();

  auto trange = gen_trange(N, {128ul});

  auto ref_ta = TA::make_array<TA::TArray<double>>(
      *GlobalFixture::world, trange,
      [this](TA::Tensor<double>& t, TA::Range const& range) -> double {
        return this->make_ta_reference(t, range);
      });

  double tol = N * N * std::numeric_limits<double>::epsilon();
  householder_qr_test<false>(ref_ta, tol);
#if TILEDARRAY_HAS_SCALAPACK
  householder_qr_test<true>(ref_ta, tol);
#endif

  GlobalFixture::world->gop.fence();
}

template <typename ArrayT>
void cholesky_qr_q_only_test(const ArrayT& A, double tol) {
  using value_type = typename ArrayT::element_type;

  auto Q = TiledArray::cholesky_qr<true>(A);

  // Make sure the Q is orthogonal at least
  TA::TArray<double> Iden;
  Iden("i,j") = Q("k,i") * Q("k,j");
  Iden.make_replicated();
  auto I_eig = TA::array_to_eigen(Iden);
  const auto N = A.trange().dim(1).extent();
  BOOST_CHECK_SMALL((I_eig - decltype(I_eig)::Identity(N, N)).norm(), tol);
}

template <typename ArrayT>
void cholesky_qr_test(const ArrayT& A, double tol) {
  auto [Q, R] = TiledArray::cholesky_qr<false>(A);

  // Check reconstruction error
  TA::TArray<double> QR_ERROR;
  QR_ERROR("i,j") = A("i,j") - Q("i,k") * R("k,j");
  BOOST_CHECK_SMALL(QR_ERROR("i,j").norm().get(), tol);

  // Check orthonormality of Q
  TA::TArray<double> Iden;
  Iden("i,j") = Q("k,i") * Q("k,j");
  Iden.make_replicated();
  auto I_eig = TA::array_to_eigen(Iden);
  const auto N = A.trange().dim(1).extent();
  BOOST_CHECK_SMALL((I_eig - decltype(I_eig)::Identity(N, N)).norm(), tol);
}

BOOST_AUTO_TEST_CASE(cholesky_qr_q_only) {
  GlobalFixture::world->gop.fence();

  auto trange = gen_trange(N, {128ul});

  auto ref_ta = TA::make_array<TA::TArray<double>>(
      *GlobalFixture::world, trange,
      [this](TA::Tensor<double>& t, TA::Range const& range) -> double {
        return this->make_ta_reference(t, range);
      });

  double tol = N * N * std::numeric_limits<double>::epsilon();
  cholesky_qr_q_only_test(ref_ta, tol);

  GlobalFixture::world->gop.fence();
}

BOOST_AUTO_TEST_CASE(cholesky_qr) {
  GlobalFixture::world->gop.fence();

  auto trange = gen_trange(N, {128ul});

  auto ref_ta = TA::make_array<TA::TArray<double>>(
      *GlobalFixture::world, trange,
      [this](TA::Tensor<double>& t, TA::Range const& range) -> double {
        return this->make_ta_reference(t, range);
      });

  double tol = N * N * std::numeric_limits<double>::epsilon();
  cholesky_qr_test(ref_ta, tol);

  GlobalFixture::world->gop.fence();
}

namespace {

/// a full-rank \p m by \p n matrix with entries of order 1, the same in every
/// run
template <typename T>
rank_local::Matrix<T> robust_svd_test_matrix(Eigen::Index m, Eigen::Index n) {
  using real_type = TA::detail::real_t<T>;
  std::mt19937 engine(17 + 101 * m + n);
  std::uniform_real_distribution<real_type> dist(-1, 1);
  rank_local::Matrix<T> A(m, n);
  for (Eigen::Index c = 0; c != n; ++c)
    for (Eigen::Index r = 0; r != m; ++r) {
      if constexpr (TA::detail::is_complex_v<T>)
        A(r, c) = T(dist(engine), dist(engine));
      else
        A(r, c) = dist(engine);
    }
  return A;
}

/// checks rank_local::robust_svd of an \p m by \p n matrix for every
/// combination of the singular vectors that can be requested
template <typename T>
void robust_svd_test(Eigen::Index m, Eigen::Index n) {
  using real_type = TA::detail::real_t<T>;
  using Matrix = rank_local::Matrix<T>;
  using Job = rank_local::Job;
  const Eigen::Index k = std::min(m, n);
  const Matrix A = robust_svd_test_matrix<T>(m, n);
  const real_type tol =
      100 * std::max(m, n) * std::numeric_limits<real_type>::epsilon();
  const real_type norm = A.norm();

  // the singular values, by the QR iteration
  std::vector<real_type> S_ref;
  {
    Matrix A_copy = A;
    rank_local::svd<T>(A_copy, S_ref, nullptr, nullptr);
  }
  BOOST_REQUIRE_EQUAL(S_ref.size(), static_cast<std::size_t>(k));

  for (const Job jobu : {Job::NoVec, Job::SomeVec, Job::AllVec})
    for (const Job jobvt : {Job::NoVec, Job::SomeVec, Job::AllVec}) {
      BOOST_TEST_CONTEXT("m=" << m << " n=" << n << " jobu=" << char(jobu)
                              << " jobvt=" << char(jobvt)) {
        Matrix A_copy = A, U, VT;
        std::vector<real_type> S;
        rank_local::robust_svd(jobu, jobvt, A_copy, S, &U, &VT);

        BOOST_REQUIRE_EQUAL(S.size(), static_cast<std::size_t>(k));
        for (Eigen::Index i = 0; i != k; ++i) {
          BOOST_CHECK(S[i] >= 0);
          if (i != 0) BOOST_CHECK(S[i] <= S[i - 1]);
          BOOST_CHECK_SMALL(S[i] - S_ref[i], tol * S_ref[0]);
        }

        // the sizes are those of rank_local::svd
        if (jobu != Job::NoVec) {
          BOOST_REQUIRE_EQUAL(U.rows(), m);
          BOOST_REQUIRE_EQUAL(U.cols(), jobu == Job::AllVec ? m : k);
          BOOST_CHECK_SMALL(
              (U.adjoint() * U - Matrix::Identity(U.cols(), U.cols())).norm(),
              tol);
        }
        if (jobvt != Job::NoVec) {
          BOOST_REQUIRE_EQUAL(VT.rows(), jobvt == Job::AllVec ? n : k);
          BOOST_REQUIRE_EQUAL(VT.cols(), n);
          BOOST_CHECK_SMALL(
              (VT * VT.adjoint() - Matrix::Identity(VT.rows(), VT.rows()))
                  .norm(),
              tol);
        }
        if (jobu != Job::NoVec && jobvt != Job::NoVec) {
          const Eigen::Map<const Eigen::Matrix<real_type, Eigen::Dynamic, 1>>
              sigma(S.data(), k);
          const Matrix USVT =
              U.leftCols(k) * sigma.asDiagonal() * VT.topRows(k);
          BOOST_CHECK_SMALL((A - USVT).norm(), tol * norm);
        }
      }
    }

  // without the job arguments: all singular vectors that are asked for
  {
    Matrix A_copy = A, U, VT;
    std::vector<real_type> S;
    rank_local::robust_svd<T>(A_copy, S, &U, &VT);
    BOOST_CHECK_EQUAL(U.cols(), m);
    BOOST_CHECK_EQUAL(VT.rows(), n);
    A_copy = A;
    rank_local::robust_svd<T>(A_copy, S, nullptr, nullptr);
    BOOST_REQUIRE_EQUAL(S.size(), static_cast<std::size_t>(k));
    for (Eigen::Index i = 0; i != k; ++i)
      BOOST_CHECK_SMALL(S[i] - S_ref[i], tol * S_ref[0]);
  }
}

}  // namespace

BOOST_AUTO_TEST_CASE(robust_svd_rank_local) {
  // more rows than columns, square, and fewer rows than columns
  for (const auto& [m, n] :
       {std::pair{7, 4}, std::pair{5, 5}, std::pair{4, 7}, std::pair{1, 1}}) {
    robust_svd_test<double>(m, n);
    robust_svd_test<float>(m, n);
#ifdef TILEDARRAY_HAS_COMPLEX_ROBUST_SVD
    robust_svd_test<std::complex<double>>(m, n);
    robust_svd_test<std::complex<float>>(m, n);
#endif
  }

  using Matrix = rank_local::Matrix<double>;
  using Job = rank_local::Job;
  // a matrix without columns has no singular values
  {
    Matrix A(3, 0), U, VT;
    std::vector<double> S{1.0};
    rank_local::robust_svd(A, S, &U, &VT);
    BOOST_CHECK(S.empty());
    BOOST_CHECK(U.isApprox(Matrix::Identity(3, 3)));
    BOOST_CHECK_EQUAL(VT.size(), 0);
  }
  // singular vectors need somewhere to go
  {
    Matrix A = robust_svd_test_matrix<double>(3, 2), U;
    std::vector<double> S;
    Matrix* const null = nullptr;
    BOOST_CHECK_THROW(
        rank_local::robust_svd(Job::SomeVec, Job::NoVec, A, S, null, null),
        lapack::Error);
    BOOST_CHECK_THROW(
        rank_local::robust_svd(Job::NoVec, Job::AllVec, A, S, &U, null),
        lapack::Error);
  }
}

BOOST_AUTO_TEST_CASE(robust_svd_relative_accuracy) {
  using Matrix = rank_local::Matrix<double>;
  using Job = rank_local::Job;
  // A = Q R D P: Q has orthonormal columns, R is unit upper triangular (well
  // conditioned, not orthogonal), D = diag(1, 1e-9, 1e-18, 1e-27) scales the
  // columns and P permutes them. To a relative 1e-18 the singular values are
  // the diagonal of D and the left singular vectors are the columns of Q.
  // svd() (xGESVD) does not compute the small singular values of such a matrix
  // to any relative accuracy unless its columns are ordered by decreasing
  // scale.
  const Eigen::Index m = 6, n = 4;
  Matrix Q = robust_svd_test_matrix<double>(m, n), R_not_used;
  rank_local::householder_qr<true>(Q, R_not_used);
  Matrix R = Matrix::Identity(n, n);
  for (Eigen::Index c = 0; c != n; ++c)
    for (Eigen::Index r = 0; r != c; ++r) R(r, c) = 0.5;
  const Matrix QR = Q * R;
  Eigen::VectorXd scale(n);
  for (Eigen::Index i = 0; i != n; ++i) scale(i) = std::pow(10.0, -9.0 * i);

  using Order = std::array<Eigen::Index, 4>;
  for (const Order& column :
       {Order{0, 1, 2, 3}, Order{3, 2, 1, 0}, Order{2, 0, 3, 1}}) {
    BOOST_TEST_CONTEXT("columns " << column[0] << column[1] << column[2]
                                  << column[3]) {
      Matrix A(m, n);
      for (Eigen::Index i = 0; i != n; ++i)
        A.col(column[i]) = scale(i) * QR.col(i);

      Matrix A_copy = A, U, VT;
      std::vector<double> S;
      rank_local::robust_svd(Job::SomeVec, Job::SomeVec, A_copy, S, &U, &VT);

      BOOST_REQUIRE_EQUAL(S.size(), static_cast<std::size_t>(n));
      const Eigen::Map<const Eigen::VectorXd> sigma(S.data(), n);
      const Matrix USVT = U * sigma.asDiagonal() * VT;
      for (Eigen::Index i = 0; i != n; ++i) {
        BOOST_CHECK_CLOSE_FRACTION(S[i], scale(i), 1e-12);
        const double sign = U.col(i).dot(Q.col(i)) > 0 ? 1 : -1;
        BOOST_CHECK_SMALL((U.col(i) - sign * Q.col(i)).norm(), 1e-12);
        // every column is recovered to the accuracy of its own scale
        BOOST_CHECK_SMALL((A.col(i) - USVT.col(i)).norm(),
                          1e-12 * A.col(i).norm());
      }
    }
  }
}

BOOST_AUTO_TEST_CASE(robust_svd_array) {
  GlobalFixture::world->gop.fence();

  auto trange = gen_trange(N, {128ul});

  auto ref_ta = TA::make_array<TA::TArray<double>>(
      *GlobalFixture::world, trange,
      [this](TA::Tensor<double>& t, TA::Range const& range) -> double {
        return this->make_ta_reference(t, range);
      });

  std::vector exact_singular_values = exact_evals;
  std::sort(exact_singular_values.begin(), exact_singular_values.end(),
            std::greater<double>());
  const double tol = N * N * std::numeric_limits<double>::epsilon();
  auto check_singular_values = [&](const std::vector<double>& S) {
    BOOST_REQUIRE_EQUAL(S.size(), static_cast<std::size_t>(N));
    for (int64_t i = 0; i < N; ++i)
      BOOST_CHECK_SMALL(std::abs(S[i] - exact_singular_values[i]), tol);
  };

  {
    auto S = TA::robust_svd<TA::SVD::ValuesOnly>(ref_ta, trange, trange);
    check_singular_values(S);
  }
  {
    auto [S, U] = TA::robust_svd<TA::SVD::LeftVectors>(ref_ta, trange, trange);
    check_singular_values(S);
    BOOST_CHECK(U.trange() == trange);
  }
  {
    auto [S, VT] =
        TA::robust_svd<TA::SVD::RightVectors>(ref_ta, trange, trange);
    check_singular_values(S);
    BOOST_CHECK(VT.trange() == trange);
  }
  {
    auto [S, U, VT] =
        TA::robust_svd<TA::SVD::AllVectors>(ref_ta, trange, trange);
    check_singular_values(S);

    // A = U S VT
    auto S_diag = TA::diagonal_array<TA::TArray<double>>(
        *GlobalFixture::world, trange, S.begin(), S.end());
    TA::TArray<double> err;
    err("i,j") = ref_ta("i,j") - U("i,k") * S_diag("k,l") * VT("l,j");
    BOOST_CHECK_SMALL(TA::norm2(err), tol * TA::norm2(ref_ta));
  }

  // only LAPACK provides it
  {
    const auto backend = TA::get_linalg_backend();
    TA::set_linalg_backend(TA::LinearAlgebraBackend::ScaLAPACK);
    BOOST_CHECK_THROW(
        TA::robust_svd<TA::SVD::ValuesOnly>(ref_ta, trange, trange),
        TA::Exception);
    TA::set_linalg_backend(backend);
  }

  GlobalFixture::world->gop.fence();
}

BOOST_AUTO_TEST_SUITE_END()
