// Copyright ©2026 The Gonum Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package gonum

import (
	"math"

	"plantcontrol.org/v1/gonum/blas"
	"plantcontrol.org/v1/gonum/internal/asm/f64"
	"plantcontrol.org/v1/gonum/internal/asm/gemm"
)

// The functions in this file split a triangular or symmetric operation into
// two half-size operations and one general matrix product, which is where the
// packed kernels are fast. Except in dtrsmBackwardPacked, they keep the order in
// which the unblocked loops add the terms of each element.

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

// dtrsmPacked solves a triangular system and reports whether it did.
func dtrsmPacked(s blas.Side, ul blas.Uplo, tA blas.Transpose, d blas.Diag, m, n int, alpha float64, a []float64, lda int, b []float64, ldb int) bool {
	noTrans := tA == blas.NoTrans
	if s == blas.Left {
		if (ul == blas.Lower) != noTrans {
			return dtrsmBackwardPacked(s, ul, tA, d, m, n, alpha, a, lda, b, ldb)
		}
		k1 := dlevel3Split(m, n)
		if k1 == 0 {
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
		return dtrsmBackwardPacked(s, ul, tA, d, m, n, alpha, a, lda, b, ldb)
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

// dtrsmModerate bounds the elements of a backward solve that is split. Any sum
// of products of such elements is finite, whatever its order.
const dtrsmModerate = 0x1p500

// dmoderate reports whether all elements of an m×n matrix are at most
// dtrsmModerate in absolute value.
func dmoderate(m, n int, a []float64, lda int) bool {
	for i := range m {
		for _, v := range a[i*lda : i*lda+n] {
			if !(-dtrsmModerate <= v && v <= dtrsmModerate) {
				return false
			}
		}
	}
	return true
}

// dtrsmBackward is a triangular system that is solved from the last unknown to
// the first.
type dtrsmBackward struct {
	s    blas.Side
	ul   blas.Uplo
	tA   blas.Transpose
	d    blas.Diag
	vecs int
	a    []float64
	lda  int
	b    []float64
	ldb  int
}

// dtrsmBackwardPacked solves a triangular system from the last unknown to the
// first, and reports whether it did. Splitting such a system changes the order
// of the updates, which could change a finite result to an infinite one, so it
// takes only systems with moderate elements and goes back to the order of the
// unblocked loops if the solution grows too large.
func dtrsmBackwardPacked(s blas.Side, ul blas.Uplo, tA blas.Transpose, d blas.Diag, m, n int, alpha float64, a []float64, lda int, b []float64, ldb int) bool {
	k, vecs := m, n
	if s == blas.Right {
		k, vecs = n, m
	}
	if k < gemmPackedMinBackward || dlevel3Split(k, vecs) == 0 || !dmoderate(m, n, b, ldb) || !(math.Abs(alpha) <= 0x1p20) {
		return false
	}
	for i := range k {
		row := a[i*lda : i*lda+i]
		if ul == blas.Upper {
			row = a[i*lda+i+1 : i*lda+k]
		}
		if !dmoderate(1, len(row), row, len(row)) {
			return false
		}
	}
	// The unblocked loops scale the solution instead of B in one case.
	scaleLast := s == blas.Left && tA != blas.NoTrans
	if alpha != 1 && !scaleLast {
		dscaleRows(m, n, alpha, b, ldb)
	}
	t := dtrsmBackward{s: s, ul: ul, tA: tA, d: d, vecs: vecs, a: a, lda: lda, b: b, ldb: ldb}
	t.solve(0, k)
	if alpha != 1 && scaleLast {
		dscaleRows(m, n, alpha, b, ldb)
	}
	return true
}

// solve computes unknowns lo to hi, given that the updates from the later ones
// are done. It reports whether these unknowns are moderate.
func (t *dtrsmBackward) solve(lo, hi int) bool {
	k := hi - lo
	diag := t.a[lo*t.lda+lo:]
	if t.s == blas.Left {
		b := t.b[lo*t.ldb:]
		k1 := dlevel3Split(k, t.vecs)
		if k1 == 0 {
			Implementation{}.Dtrsm(t.s, t.ul, t.tA, t.d, k, t.vecs, 1, diag, t.lda, b, t.ldb)
			return dmoderate(k, t.vecs, b, t.ldb)
		}
		mid := lo + k1
		if !t.solve(mid, hi) {
			t.finish(lo, mid, hi)
			return false
		}
		if t.tA == blas.NoTrans {
			Implementation{}.Dgemm(blas.NoTrans, blas.NoTrans, k1, t.vecs, hi-mid, -1, t.a[lo*t.lda+mid:], t.lda, t.b[mid*t.ldb:], t.ldb, 1, b, t.ldb)
		} else {
			Implementation{}.Dgemm(blas.Trans, blas.NoTrans, k1, t.vecs, hi-mid, -1, t.a[mid*t.lda+lo:], t.lda, t.b[mid*t.ldb:], t.ldb, 1, b, t.ldb)
		}
		return t.solve(lo, mid)
	}
	b := t.b[lo:]
	k1 := dlevel3Split(k, t.vecs)
	if k1 == 0 {
		if k > 1 && t.vecs >= 2*gemm.Float64.Lanes && dtriangleRegular(t.ul, t.d, k, diag, t.lda) {
			dtrsmRightTransposed(t.ul, t.tA, t.d, t.vecs, k, 1, diag, t.lda, b, t.ldb)
		} else {
			Implementation{}.Dtrsm(t.s, t.ul, t.tA, t.d, t.vecs, k, 1, diag, t.lda, b, t.ldb)
		}
		return dmoderate(t.vecs, k, b, t.ldb)
	}
	mid := lo + k1
	if !t.solve(mid, hi) {
		t.finish(lo, mid, hi)
		return false
	}
	if t.tA == blas.NoTrans {
		Implementation{}.Dgemm(blas.NoTrans, blas.NoTrans, t.vecs, k1, hi-mid, -1, t.b[mid:], t.ldb, t.a[mid*t.lda+lo:], t.lda, 1, b, t.ldb)
	} else {
		Implementation{}.Dgemm(blas.NoTrans, blas.Trans, t.vecs, k1, hi-mid, -1, t.b[mid:], t.ldb, t.a[lo*t.lda+mid:], t.lda, 1, b, t.ldb)
	}
	return t.solve(lo, mid)
}

// finish computes unknowns lo to mid in the order of the unblocked loops, given
// unknowns mid to hi, whose updates it applies.
func (t *dtrsmBackward) finish(lo, mid, hi int) {
	a, lda, b, ldb, vecs := t.a, t.lda, t.b, t.ldb, t.vecs
	nonUnit := t.d == blas.NonUnit
	switch {
	case t.s == blas.Left && t.tA == blas.NoTrans:
		for i := mid - 1; i >= lo; i-- {
			bi := b[i*ldb : i*ldb+vecs]
			for k := i + 1; k < hi; k++ {
				if v := a[i*lda+k]; v != 0 {
					f64.AxpyUnitary(-v, b[k*ldb:k*ldb+vecs], bi)
				}
			}
			if nonUnit {
				for j := range bi {
					bi[j] /= a[i*lda+i]
				}
			}
		}
	case t.s == blas.Left:
		for k := hi - 1; k >= mid; k-- {
			for i := lo; i < mid; i++ {
				if v := a[k*lda+i]; v != 0 {
					f64.AxpyUnitary(-v, b[k*ldb:k*ldb+vecs], b[i*ldb:i*ldb+vecs])
				}
			}
		}
		Implementation{}.Dtrsm(t.s, t.ul, t.tA, t.d, mid-lo, vecs, 1, a[lo*lda+lo:], lda, b[lo*ldb:], ldb)
	case t.tA == blas.NoTrans:
		for i := range vecs {
			bi := b[i*ldb : i*ldb+hi]
			for k := hi - 1; k >= mid; k-- {
				if bi[k] != 0 {
					f64.AxpyUnitary(-bi[k], a[k*lda+lo:k*lda+mid], bi[lo:mid])
				}
			}
		}
		Implementation{}.Dtrsm(t.s, t.ul, t.tA, t.d, vecs, mid-lo, 1, a[lo*lda+lo:], lda, b[lo:], ldb)
	default:
		for i := range vecs {
			bi := b[i*ldb : i*ldb+hi]
			for j := mid - 1; j >= lo; j-- {
				v := bi[j] - f64.DotUnitary(a[j*lda+j+1:j*lda+hi], bi[j+1:])
				if nonUnit {
					v /= a[j*lda+j]
				}
				bi[j] = v
			}
		}
	}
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

// dtriangleSparse estimates from a few rows whether less than one in
// gemmPackedTriangleSparsity elements of a triangle, without the diagonal, is not zero.
func dtriangleSparse(ul blas.Uplo, n int, a []float64, lda int) bool {
	const rows = 16
	var count, total int
	for r := range rows {
		i := (2*r + 1) * n / (2 * rows)
		row := a[i*lda : i*lda+i]
		if ul == blas.Upper {
			row = a[i*lda+i+1 : i*lda+n]
		}
		total += len(row)
		for _, v := range row {
			if v != 0 {
				count++
			}
		}
		if count > rows*n/2/gemmPackedTriangleSparsity {
			// The rows have about rows*n/2 elements together.
			return false
		}
	}
	return count*gemmPackedTriangleSparsity < total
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
