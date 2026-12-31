/*
 *  This file is a part of TiledArray.
 *  Copyright (C) 2020 Virginia Tech
 *
 *  This program is free software: you can redistribute it and/or modify
 *  it under the terms of the GNU General Public License as published by
 *  the Free Software Foundation, either version 3 of the License, or
 *  (at your option) any later version.
 *
 *  This program is distributed in the hope that it will be useful,
 *  but WITHOUT ANY WARRANTY; without even the implied warranty of
 *  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 *  GNU General Public License for more details.
 *
 *  You should have received a copy of the GNU General Public License
 *  along with this program.  If not, see <http://www.gnu.org/licenses/>.
 *
 *  Eduard Valeyev
 *
 *  svd.h
 *  Created:    16 October, 2020
 *
 */
#ifndef TILEDARRAY_MATH_LINALG_SVD_H__INCLUDED
#define TILEDARRAY_MATH_LINALG_SVD_H__INCLUDED

#include <TiledArray/config.h>
#if TILEDARRAY_HAS_SCALAPACK
#include <TiledArray/math/linalg/scalapack/svd.h>
#endif  // TILEDARRAY_HAS_SCALAPACK
#include <TiledArray/math/linalg/basic.h>
#include <TiledArray/math/linalg/non-distributed/svd.h>
#include <TiledArray/util/threads.h>

namespace TiledArray::math::linalg {

template <SVD::Vectors Vectors, typename Array>
auto svd(const Array& A, TiledRange u_trange = TiledRange(),
         TiledRange vt_trange = TiledRange()) {
  TILEDARRAY_MATH_LINALG_DISPATCH_WO_TTG(svd<Vectors>(A, u_trange, vt_trange),
                                         A);
}

/// The singular value decomposition by the preconditioned Jacobi method, to
/// high relative accuracy; see non_distributed::jacobi_svd(). Used as svd().

/// \throw TiledArray::Exception if the ScaLAPACK or the TTG linear algebra
///        backend is requested: only LAPACK provides this decomposition
template <SVD::Vectors Vectors, typename Array>
auto jacobi_svd(const Array& A, TiledRange u_trange = TiledRange(),
                TiledRange vt_trange = TiledRange()) {
  TA_MAX_THREADS;
  if (get_linalg_backend() == LinearAlgebraBackend::TTG)
    TA_EXCEPTION("jacobi_svd is not provided by the TTG backend");
  if (get_linalg_backend() == LinearAlgebraBackend::ScaLAPACK)
    TA_EXCEPTION("jacobi_svd is not provided by the ScaLAPACK backend");
  return non_distributed::jacobi_svd<Vectors>(A, u_trange, vt_trange);
}

}  // namespace TiledArray::math::linalg

namespace TiledArray {
using TiledArray::math::linalg::jacobi_svd;
using TiledArray::math::linalg::svd;
}  // namespace TiledArray

#endif  // TILEDARRAY_MATH_LINALG_SVD_H__INCLUDED
