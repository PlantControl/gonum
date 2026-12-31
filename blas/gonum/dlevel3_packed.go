// Copyright ©2026 The Gonum Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package gonum

import (
	"plantcontrol.org/v1/gonum/blas"
	"plantcontrol.org/v1/gonum/internal/asm/gemm"
)

// The functions in this file split a triangular or symmetric operation into
// two half-size operations and one general matrix product, which is where the
// packed kernels are fast. They keep the order in which the unblocked loops add
// the terms of each element.

// dlevel3Split returns the size of the leading part when an operation of order
// k with n vectors is split, or zero if it is better not to split it.
func dlevel3Split(k, n int) int {
	if gemm.Float64.MR == 0 || k <= gemmPackedTriangle || n < gemm.Float64.Lanes || k*k*n < gemmPackedMinSplit {
		return 0
	}
	return roundUp(k/2, gemmPackedTriangle/2)
}

// dsyrkPacked computes the Dsyrk update of a triangle with positive order n. It
// reports whether it did.
func dsyrkPacked(ul blas.Uplo, tA blas.Transpose, n, k int, alpha float64, a []float64, lda int, beta float64, c []float64, ldc int) bool {
	if gemm.Float64.MR == 0 || n < gemm.Float64.Lanes || k < gemmPackedMinDepth || n*n*k < gemmPackedMinSymmetric {
		return false
	}
	if n <= gemmPackedDiagonal {
		tB := blas.Trans
		if tA != blas.NoTrans {
			tB = blas.NoTrans
		}
		dtrianglePacked(ul, n, beta, c, ldc, func(t []float64) {
			Implementation{}.Dgemm(tA, tB, n, n, k, alpha, a, lda, a, lda, 1, t, n)
		})
		return true
	}
	n1 := roundUp(n/2, gemmPackedDiagonal/2)
	a2 := a[n1:]
	if tA == blas.NoTrans {
		a2 = a[n1*lda:]
	}
	Implementation{}.Dsyrk(ul, tA, n1, k, alpha, a, lda, beta, c, ldc)
	dsymmetricBlock(ul, tA, n1, n-n1, k, alpha, a, lda, a2, lda, beta, c, ldc)
	Implementation{}.Dsyrk(ul, tA, n-n1, k, alpha, a2, lda, beta, c[n1*ldc+n1:], ldc)
	return true
}

// dsyr2kPacked computes the Dsyr2k update of a triangle with positive order n.
// It reports whether it did.
func dsyr2kPacked(ul blas.Uplo, tA blas.Transpose, n, k int, alpha float64, a []float64, lda int, b []float64, ldb int, beta float64, c []float64, ldc int) bool {
	if gemm.Float64.MR == 0 || n < gemm.Float64.Lanes || k < gemmPackedMinDepth || n*n*k < gemmPackedMinSymmetric {
		return false
	}
	if n <= gemmPackedDiagonal {
		tB := blas.Trans
		if tA != blas.NoTrans {
			tB = blas.NoTrans
		}
		dtrianglePacked(ul, n, beta, c, ldc, func(t []float64) {
			Implementation{}.Dgemm(tA, tB, n, n, k, alpha, a, lda, b, ldb, 1, t, n)
			Implementation{}.Dgemm(tA, tB, n, n, k, alpha, b, ldb, a, lda, 1, t, n)
		})
		return true
	}
	n1 := roundUp(n/2, gemmPackedDiagonal/2)
	a2, b2 := a[n1:], b[n1:]
	if tA == blas.NoTrans {
		a2, b2 = a[n1*lda:], b[n1*ldb:]
	}
	Implementation{}.Dsyr2k(ul, tA, n1, k, alpha, a, lda, b, ldb, beta, c, ldc)
	dsymmetricBlock(ul, tA, n1, n-n1, k, alpha, a, lda, b2, ldb, beta, c, ldc)
	dsymmetricBlock(ul, tA, n1, n-n1, k, alpha, b, ldb, a2, lda, 1, c, ldc)
	Implementation{}.Dsyr2k(ul, tA, n-n1, k, alpha, a2, lda, b2, ldb, beta, c[n1*ldc+n1:], ldc)
	return true
}

// dsymmetricBlock updates the off-diagonal block of a triangle with the product
// of the first n1 vectors x and the other n2 vectors y.
func dsymmetricBlock(ul blas.Uplo, tA blas.Transpose, n1, n2, k int, alpha float64, x []float64, ldx int, y []float64, ldy int, beta float64, c []float64, ldc int) {
	tB := blas.Trans
	if tA != blas.NoTrans {
		tB = blas.NoTrans
	}
	if ul == blas.Upper {
		Implementation{}.Dgemm(tA, tB, n1, n2, k, alpha, x, ldx, y, ldy, beta, c[n1:], ldc)
	} else {
		Implementation{}.Dgemm(tA, tB, n2, n1, k, alpha, y, ldy, x, ldx, beta, c[n1*ldc:], ldc)
	}
}

// dtrianglePacked scales a triangle of C by beta, copies it to a full n×n
// matrix, calls update for that matrix and copies the triangle back.
func dtrianglePacked(ul blas.Uplo, n int, beta float64, c []float64, ldc int, update func(t []float64)) {
	buf := dgemmPackPool.Get().(*dgemmPackBuffer)
	buf.triangle = growFloat64(buf.triangle, n*n)
	t := buf.triangle
	clear(t)
	for i := range n {
		lo, hi := i, n
		if ul == blas.Lower {
			lo, hi = 0, i+1
		}
		if beta == 0 {
			continue
		}
		d := t[i*n+lo : i*n+hi]
		for j, v := range c[i*ldc+lo : i*ldc+hi] {
			d[j] = beta * v
		}
	}
	update(t)
	for i := range n {
		lo, hi := i, n
		if ul == blas.Lower {
			lo, hi = 0, i+1
		}
		copy(c[i*ldc+lo:i*ldc+hi], t[i*n+lo:])
	}
	dgemmPackPool.Put(buf)
}

// dtrsmPacked solves a triangular system by substitution from the first
// unknown to the last, and reports whether it did. It does not take the other
// systems, because splitting them would reverse the order of the updates, which
// can change a finite result to an infinite one.
func dtrsmPacked(s blas.Side, ul blas.Uplo, tA blas.Transpose, d blas.Diag, m, n int, alpha float64, a []float64, lda int, b []float64, ldb int) bool {
	noTrans := tA == blas.NoTrans
	if s == blas.Left {
		k1 := dlevel3Split(m, n)
		if k1 == 0 || (ul == blas.Lower) != noTrans {
			return false
		}
		if alpha != 1 && noTrans {
			dscaleRows(m, n, alpha, b, ldb)
		}
		b2 := b[k1*ldb:]
		Implementation{}.Dtrsm(s, ul, tA, d, k1, n, 1, a, lda, b, ldb)
		if noTrans {
			Implementation{}.Dgemm(blas.NoTrans, blas.NoTrans, m-k1, n, k1, -1, a[k1*lda:], lda, b, ldb, 1, b2, ldb)
		} else {
			Implementation{}.Dgemm(blas.Trans, blas.NoTrans, m-k1, n, k1, -1, a[k1:], lda, b, ldb, 1, b2, ldb)
		}
		Implementation{}.Dtrsm(s, ul, tA, d, m-k1, n, 1, a[k1*lda+k1:], lda, b2, ldb)
		if alpha != 1 && !noTrans {
			dscaleRows(m, n, alpha, b, ldb)
		}
		return true
	}
	if (ul == blas.Upper) != noTrans {
		return false
	}
	if gemm.Float64.MR != 0 && n > 1 && n <= gemmPackedTriangle && m >= max(8, 2*gemm.Float64.Lanes) && dtriangleRegular(ul, d, n, a, lda) {
		dtrsmRightTransposed(ul, tA, d, m, n, alpha, a, lda, b, ldb)
		return true
	}
	k1 := dlevel3Split(n, m)
	if k1 == 0 {
		return false
	}
	if alpha != 1 {
		dscaleRows(m, n, alpha, b, ldb)
	}
	Implementation{}.Dtrsm(s, ul, tA, d, m, k1, 1, a, lda, b, ldb)
	if noTrans {
		Implementation{}.Dgemm(blas.NoTrans, blas.NoTrans, m, n-k1, k1, -1, b, ldb, a[k1:], lda, 1, b[k1:], ldb)
	} else {
		Implementation{}.Dgemm(blas.NoTrans, blas.Trans, m, n-k1, k1, -1, b, ldb, a[k1*lda:], lda, 1, b[k1:], ldb)
	}
	Implementation{}.Dtrsm(s, ul, tA, d, m, n-k1, 1, a[k1*lda+k1:], lda, b[k1:], ldb)
	return true
}

// dtrsmRightTransposed solves X*op(A) = alpha*B as op(A)ᵀ*Xᵀ = alpha*Bᵀ, so that
// the updates work on long rows. The loops then skip the zero elements of A, as
// the reference BLAS does, instead of those of X. For finite X this makes no
// difference if dtriangleRegular reports true for A.
func dtrsmRightTransposed(ul blas.Uplo, tA blas.Transpose, d blas.Diag, m, n int, alpha float64, a []float64, lda int, b []float64, ldb int) {
	tA2 := blas.Trans
	if tA != blas.NoTrans {
		tA2 = blas.NoTrans
	}
	buf := dgemmPackPool.Get().(*dgemmPackBuffer)
	const rows = gemmPackedVectors
	buf.triangle = growFloat64(buf.triangle, n*min(m, rows))
	for i := 0; i < m; i += rows {
		mb := min(rows, m-i)
		t := buf.triangle[:n*mb]
		for r := range mb {
			for j, v := range b[(i+r)*ldb : (i+r)*ldb+n] {
				t[j*mb+r] = alpha * v
			}
		}
		Implementation{}.Dtrsm(blas.Left, ul, tA2, d, n, mb, 1, a, lda, t, mb)
		for r := range mb {
			row := b[(i+r)*ldb : (i+r)*ldb+n]
			for j := range row {
				row[j] = t[j*mb+r]
			}
		}
	}
	dgemmPackPool.Put(buf)
}

// dtriangleRegular reports whether all elements of a triangle are finite and,
// unless the diagonal is implicit, the diagonal has no zeros.
func dtriangleRegular(ul blas.Uplo, d blas.Diag, n int, a []float64, lda int) bool {
	var sum float64
	for i := range n {
		row := a[i*lda : i*lda+i]
		if ul == blas.Upper {
			row = a[i*lda+i+1 : i*lda+n]
		}
		for _, v := range row {
			sum += v * 0
		}
		if d == blas.NonUnit {
			v := a[i*lda+i]
			if v == 0 {
				return false
			}
			sum += v * 0
		}
	}
	return sum == 0
}

// dtrmmPacked computes a product with a triangular matrix and reports whether
// it did.
func dtrmmPacked(s blas.Side, ul blas.Uplo, tA blas.Transpose, d blas.Diag, m, n int, alpha float64, a []float64, lda int, b []float64, ldb int) bool {
	k, vecs := m, n
	if s == blas.Right {
		k, vecs = n, m
	}
	k1 := dlevel3Split(k, vecs)
	if k1 == 0 {
		return false
	}
	k2 := k - k1
	a22 := a[k1*lda+k1:]
	off := a[k1:]
	if ul == blas.Lower {
		off = a[k1*lda:]
	}
	// op(A) is block upper triangular if upper is true.
	upper := (ul == blas.Upper) == (tA == blas.NoTrans)
	if s == blas.Left {
		b2 := b[k1*ldb:]
		if upper {
			Implementation{}.Dtrmm(s, ul, tA, d, k1, n, alpha, a, lda, b, ldb)
			Implementation{}.Dgemm(tA, blas.NoTrans, k1, n, k2, alpha, off, lda, b2, ldb, 1, b, ldb)
			Implementation{}.Dtrmm(s, ul, tA, d, k2, n, alpha, a22, lda, b2, ldb)
		} else {
			Implementation{}.Dtrmm(s, ul, tA, d, k2, n, alpha, a22, lda, b2, ldb)
			Implementation{}.Dgemm(tA, blas.NoTrans, k2, n, k1, alpha, off, lda, b, ldb, 1, b2, ldb)
			Implementation{}.Dtrmm(s, ul, tA, d, k1, n, alpha, a, lda, b, ldb)
		}
		return true
	}
	b2 := b[k1:]
	if upper {
		Implementation{}.Dtrmm(s, ul, tA, d, m, k2, alpha, a22, lda, b2, ldb)
		Implementation{}.Dgemm(blas.NoTrans, tA, m, k2, k1, alpha, b, ldb, off, lda, 1, b2, ldb)
		Implementation{}.Dtrmm(s, ul, tA, d, m, k1, alpha, a, lda, b, ldb)
	} else {
		Implementation{}.Dtrmm(s, ul, tA, d, m, k1, alpha, a, lda, b, ldb)
		Implementation{}.Dgemm(blas.NoTrans, tA, m, k1, k2, alpha, b2, ldb, off, lda, 1, b, ldb)
		Implementation{}.Dtrmm(s, ul, tA, d, m, k2, alpha, a22, lda, b2, ldb)
	}
	return true
}

func dscaleRows(m, n int, alpha float64, b []float64, ldb int) {
	for i := range m {
		row := b[i*ldb : i*ldb+n]
		for j := range row {
			row[j] *= alpha
		}
	}
}
