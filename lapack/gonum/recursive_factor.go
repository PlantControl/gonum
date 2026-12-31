// Copyright ©2026 The Gonum Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package gonum

import (
	"plantcontrol.org/v1/gonum/blas"
	"plantcontrol.org/v1/gonum/blas/blas64"
	"plantcontrol.org/v1/gonum/internal/asm/gemm"
)

// recursiveBase is the order up to which the blocked algorithms are faster than
// the recursive ones.
const recursiveBase = 128

// useRecursive reports whether to split a factorization of order n in halves.
// That pays if the packed kernels make large matrix products much faster than
// products with a narrow block.
func useRecursive(n int) bool {
	return gemm.Float64.MR != 0 && n > recursiveBase
}

// dgetrfRecursive computes the LU factorization of Dgetrf by splitting the
// columns in halves, so that most of the work is in matrix products at every
// size.
//
// The algorithm is that of DGETRF2 in the reference LAPACK, after S. Toledo,
// Locality of reference in LU decomposition with partial pivoting, SIAM J.
// Matrix Anal. Appl. 18(4), 1997, https://doi.org/10.1137/S0895479896297744.
func (impl Implementation) dgetrfRecursive(m, n int, a []float64, lda int, ipiv []int) (ok bool) {
	mn := min(m, n)
	if !useRecursive(mn) {
		return impl.Dgetrf(m, n, a, lda, ipiv)
	}
	bi := blas64.Implementation()
	n1 := (mn/2 + 7) &^ 7
	n2 := n - n1
	ok = impl.dgetrfRecursive(m, n1, a, lda, ipiv[:n1])
	impl.Dlaswp(n2, a[n1:], lda, 0, n1-1, ipiv[:n1], 1)
	bi.Dtrsm(blas.Left, blas.Lower, blas.NoTrans, blas.Unit, n1, n2, 1, a, lda, a[n1:], lda)
	bi.Dgemm(blas.NoTrans, blas.NoTrans, m-n1, n2, n1, -1, a[n1*lda:], lda, a[n1:], lda, 1, a[n1*lda+n1:], lda)
	if !impl.dgetrfRecursive(m-n1, n2, a[n1*lda+n1:], lda, ipiv[n1:]) {
		ok = false
	}
	for i := n1; i < mn; i++ {
		ipiv[i] += n1
	}
	impl.Dlaswp(n1, a, lda, n1, mn-1, ipiv[:mn], 1)
	return ok
}

// dpotrfRecursive computes the Cholesky factorization of Dpotrf by splitting
// the matrix in halves, like DPOTRF2 in the reference LAPACK.
func (impl Implementation) dpotrfRecursive(ul blas.Uplo, n int, a []float64, lda int) (ok bool) {
	if !useRecursive(n) {
		return impl.Dpotrf(ul, n, a, lda)
	}
	bi := blas64.Implementation()
	n1 := (n/2 + 7) &^ 7
	n2 := n - n1
	if !impl.dpotrfRecursive(ul, n1, a, lda) {
		return false
	}
	if ul == blas.Upper {
		bi.Dtrsm(blas.Left, blas.Upper, blas.Trans, blas.NonUnit, n1, n2, 1, a, lda, a[n1:], lda)
		bi.Dsyrk(blas.Upper, blas.Trans, n2, n1, -1, a[n1:], lda, 1, a[n1*lda+n1:], lda)
	} else {
		bi.Dtrsm(blas.Right, blas.Lower, blas.Trans, blas.NonUnit, n2, n1, 1, a, lda, a[n1*lda:], lda)
		bi.Dsyrk(blas.Lower, blas.NoTrans, n2, n1, -1, a[n1*lda:], lda, 1, a[n1*lda+n1:], lda)
	}
	return impl.dpotrfRecursive(ul, n2, a[n1*lda+n1:], lda)
}
