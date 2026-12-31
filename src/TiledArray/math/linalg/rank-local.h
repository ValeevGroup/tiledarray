#ifndef TILEDARRAY_MATH_LINALG_RANK_LOCAL_H__INCLUDED
#define TILEDARRAY_MATH_LINALG_RANK_LOCAL_H__INCLUDED

#include <TiledArray/config.h>

#include <TiledArray/external/eigen.h>
#include <TiledArray/math/linalg/forward.h>

#if defined(LAPACK_COMPLEX_CPP)
TILEDARRAY_PRAGMA_CLANG(diagnostic push)
TILEDARRAY_PRAGMA_CLANG(diagnostic ignored "-Wreturn-type-c-linkage")
#endif  // defined(LAPACK_COMPLEX_CPP)

#include <lapack.hh>

#if defined(LAPACK_COMPLEX_CPP)
TILEDARRAY_PRAGMA_CLANG(diagnostic pop)
#endif  // defined(LAPACK_COMPLEX_CPP)

#include <vector>

namespace TiledArray::math::linalg::rank_local {

using Job = ::lapack::Job;

template <typename T, int Options = ::Eigen::ColMajor>
using Matrix = ::Eigen::Matrix<T, ::Eigen::Dynamic, ::Eigen::Dynamic, Options>;

// template <typename T>
// using Vector = ::Eigen::Matrix<T, ::Eigen::Dynamic, 1, ::Eigen::ColMajor>;

template <typename T>
void cholesky(Matrix<T> &A);

template <typename T>
void cholesky_linv(Matrix<T> &A);

template <typename T>
void cholesky_solve(Matrix<T> &A, Matrix<T> &X);

template <typename T>
void cholesky_lsolve(Op transpose, Matrix<T> &A, Matrix<T> &X);

template <typename T>
void qr_solve(Matrix<T> &A, Matrix<T> &B,
              const TiledArray::detail::real_t<T> cond = 1e8);

template <typename T>
void heig(Matrix<T> &A, std::vector<TiledArray::detail::real_t<T>> &W);

template <typename T>
void heig(Matrix<T> &A, Matrix<T> &B,
          std::vector<TiledArray::detail::real_t<T>> &W);

template <typename T>
void svd(Job jobu, Job jobvt, Matrix<T> &A,
         std::vector<TiledArray::detail::real_t<T>> &S, Matrix<T> *U,
         Matrix<T> *VT);

template <typename T>
void svd(Matrix<T> &A, std::vector<TiledArray::detail::real_t<T>> &S,
         Matrix<T> *U, Matrix<T> *VT) {
  svd(U ? Job::AllVec : Job::NoVec, VT ? Job::AllVec : Job::NoVec, A, S, U, VT);
}

/// defined if jacobi_svd() is available for complex matrices: LAPACK has had
/// the complex xGEJSV since version 3.6.0
#if defined(LAPACK_VERSION) && LAPACK_VERSION >= 30600
#define TILEDARRAY_HAS_COMPLEX_JACOBI_SVD 1
#endif

/// Singular value decomposition by the preconditioned Jacobi method (LAPACK
/// xGEJSV), \f$ A = U \, \mathrm{diag}(S) \, V^\dagger \f$

/// svd() (LAPACK xGESVD, by QR iteration) computes every singular value with
/// an error proportional to the largest one. This computes the singular values
/// and vectors to high relative accuracy, the small ones too, if \p A is a
/// well-conditioned matrix whose rows and columns are scaled arbitrarily
/// (xGEJSV is called with `JOBA = 'F'`). It is the costlier of the two. The
/// arguments are those of svd().
/// \param[in] jobu which left singular vectors to compute: `Job::NoVec` (none),
///            `Job::SomeVec` (the `min(m,n)` that belong to the singular
///            values) or `Job::AllVec` (all `m`)
/// \param[in] jobvt which right singular vectors to compute: `Job::NoVec`,
///            `Job::SomeVec` (`min(m,n)`) or `Job::AllVec` (all `n`)
/// \param[in,out] A on entry, the `m` by `n` matrix, of any shape; destroyed on
///                exit
/// \param[out] S the `min(m,n)` singular values, in nonincreasing order
/// \param[out] U the left singular vectors, as columns; not referenced if
///               \p jobu is `Job::NoVec`
/// \param[out] VT the adjoints of the right singular vectors, as rows; not
///                referenced if \p jobvt is `Job::NoVec`
/// \note for complex \p T this is available only if
///       `TILEDARRAY_HAS_COMPLEX_JACOBI_SVD` is defined
/// \throw lapack::Error if xGEJSV does not converge, or if singular vectors are
///        requested with a null \p U or \p VT
template <typename T>
void jacobi_svd(Job jobu, Job jobvt, Matrix<T> &A,
                std::vector<TiledArray::detail::real_t<T>> &S, Matrix<T> *U,
                Matrix<T> *VT);

/// jacobi_svd() for all left singular vectors if \p U is not null, and all
/// right singular vectors if \p VT is not null
template <typename T>
void jacobi_svd(Matrix<T> &A, std::vector<TiledArray::detail::real_t<T>> &S,
                Matrix<T> *U, Matrix<T> *VT) {
  jacobi_svd(U ? Job::AllVec : Job::NoVec, VT ? Job::AllVec : Job::NoVec, A, S,
             U, VT);
}

template <typename T>
void lu_solve(Matrix<T> &A, Matrix<T> &B);

template <typename T>
void lu_inv(Matrix<T> &A);

template <bool QOnly, typename T>
void householder_qr(Matrix<T> &V, Matrix<T> &R);

}  // namespace TiledArray::math::linalg::rank_local

namespace madness::archive {

/// Serialize (deserialize) an lapack::Error

/// \tparam Archive The archive type.
template <class Archive>
struct ArchiveSerializeImpl<Archive, lapack::Error> {
  static inline void serialize(const Archive &ar, lapack::Error &e) {
    MAD_ARCHIVE_DEBUG(std::cout << "(de)serialize lapack::Error" << std::endl);
    if constexpr (is_output_archive_v<Archive>) {  // serialize
      const std::string msg = e.what();
      ar & msg;
    } else {
      std::string msg;
      ar & msg;
      e = lapack::Error(msg);
    }
  }
};

}  // namespace madness::archive

/// TA_LAPACK_ON_RANK_ZERO(fn,args...) invokes  linalg::rank_local::fn(args...)
/// on rank 0 and broadcasts/rethrows the exception, if any
#define TA_LAPACK_ON_RANK_ZERO(fn, world, args...) \
  std::optional<lapack::Error> error_opt;          \
  if (world.rank() == 0) {                         \
    try {                                          \
      linalg::rank_local::fn(args);                \
    } catch (lapack::Error & err) {                \
      error_opt = err;                             \
    }                                              \
  }                                                \
  world.gop.broadcast_serializable(error_opt, 0);  \
  if (error_opt) {                                 \
    throw error_opt.value();                       \
  }

#endif  // TILEDARRAY_MATH_LINALG_RANK_LOCAL_H__INCLUDED
