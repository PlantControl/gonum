// Copyright ©2026 The Gonum Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package gonum

import (
	"sync"

	"plantcontrol.org/v1/gonum/blas"
	"plantcontrol.org/v1/gonum/internal/asm/c128"
	"plantcontrol.org/v1/gonum/internal/asm/gemm"
)

const (
	// ztrsmBase is the order up to which a solve is not split.
	ztrsmBase = 16
	// ztrsmFewVectors is the number of vectors below which a solve works along
	// the unknowns instead of along the vectors.
	ztrsmFewVectors = 6
	// ztrsmModerate bounds the sum of the squared elements of a row of a system
	// that ztrsmPacked solves. No sum of products of such elements overflows,
	// whatever its order.
	ztrsmModerate = 0x1p1000
)

// zlevel3Pool holds buffers between calls.
var zlevel3Pool = sync.Pool{New: func() any { return new(zlevel3Buffer) }}

type zlevel3Buffer struct {
	saved, trans []complex128
}

func growComplex128(s []complex128, n int) []complex128 {
	if cap(s) < n {
		return make([]complex128, n)
	}
	return s[:n]
}

// ztrsmPacked solves a triangular system and reports whether it did. It changes
// the order of the operations, which could change a finite result to an infinite
// one, so it takes only systems with moderate elements and gives up, with B
// unchanged, if the solution grows too large.
func ztrsmPacked(s blas.Side, ul blas.Uplo, tA blas.Transpose, d blas.Diag, m, n int, alpha complex128, a []complex128, lda int, b []complex128, ldb int) bool {
	k := m
	if s == blas.Right {
		k = n
	}
	if gemm.Float64.MR == 0 || !ztrsmUsePacked(s, m, n) || !zmoderateRow([]complex128{alpha}) || !zmoderate(m, n, b, ldb) {
		return false
	}
	for i := range k {
		row := a[i*lda : i*lda+i]
		if ul == blas.Upper {
			row = a[i*lda+i+1 : i*lda+k]
		}
		if !zmoderateRow(row) {
			return false
		}
	}
	buf := zlevel3Pool.Get().(*zlevel3Buffer)
	defer zlevel3Pool.Put(buf)
	buf.saved = growComplex128(buf.saved, m*n)
	for i := range m {
		copy(buf.saved[i*n:(i+1)*n], b[i*ldb:])
	}
	// The unblocked loops scale the solution instead of B in one case.
	scaleLast := s == blas.Left && tA != blas.NoTrans
	if alpha != 1 && !scaleLast {
		zscaleRows(m, n, alpha, b, ldb)
	}
	ztrsmSplit(s, ul, tA, d, m, n, a, lda, b, ldb, buf)
	ok := zmoderate(m, n, b, ldb)
	if ok && alpha != 1 && scaleLast {
		zscaleRows(m, n, alpha, b, ldb)
	}
	if !ok {
		for i := range m {
			copy(b[i*ldb:i*ldb+n], buf.saved[i*n:])
		}
	}
	return ok
}

// ztrsmUsePacked reports whether a system is large enough to repay the checks and
// copies. The unblocked loops already work along the unknowns if A is on the
// right, which is fast for few vectors.
func ztrsmUsePacked(s blas.Side, m, n int) bool {
	if s == blas.Right {
		return m >= 16 && n >= 8 || m >= 8 && 8 <= n && n <= ztrsmBase
	}
	return m >= 40 || m >= 24 && (n <= 3 || n >= ztrsmFewVectors)
}

// ztrsmSplit solves a triangular system with an alpha of one. It splits a large
// one into two half-size systems and one general matrix product.
func ztrsmSplit(s blas.Side, ul blas.Uplo, tA blas.Transpose, d blas.Diag, m, n int, a []complex128, lda int, b []complex128, ldb int, buf *zlevel3Buffer) {
	k, vecs := m, n
	if s == blas.Right {
		k, vecs = n, m
	}
	if k <= ztrsmBase || vecs < ztrsmFewVectors {
		if s == blas.Left == (vecs < ztrsmFewVectors) {
			ztrsmTransposed(s, ul, tA, d, m, n, a, lda, b, ldb, buf)
		} else {
			ztrsmUnblocked(s, ul, tA, d, m, n, 1, a, lda, b, ldb)
		}
		return
	}
	k1 := roundUp(k/2, ztrsmBase/2)
	k2 := k - k1
	a2 := a[k1*lda+k1:]
	// off is the block of A outside the diagonal blocks.
	off := a[k1*lda:]
	if ul == blas.Upper {
		off = a[k1:]
	}
	if s == blas.Left {
		b2 := b[k1*ldb:]
		if (ul == blas.Lower) == (tA == blas.NoTrans) {
			ztrsmSplit(s, ul, tA, d, k1, n, a, lda, b, ldb, buf)
			Implementation{}.Zgemm(tA, blas.NoTrans, k2, n, k1, -1, off, lda, b, ldb, 1, b2, ldb)
			ztrsmSplit(s, ul, tA, d, k2, n, a2, lda, b2, ldb, buf)
			return
		}
		ztrsmSplit(s, ul, tA, d, k2, n, a2, lda, b2, ldb, buf)
		Implementation{}.Zgemm(tA, blas.NoTrans, k1, n, k2, -1, off, lda, b2, ldb, 1, b, ldb)
		ztrsmSplit(s, ul, tA, d, k1, n, a, lda, b, ldb, buf)
		return
	}
	b2 := b[k1:]
	if (ul == blas.Upper) == (tA == blas.NoTrans) {
		ztrsmSplit(s, ul, tA, d, m, k1, a, lda, b, ldb, buf)
		Implementation{}.Zgemm(blas.NoTrans, tA, m, k2, k1, -1, b, ldb, off, lda, 1, b2, ldb)
		ztrsmSplit(s, ul, tA, d, m, k2, a2, lda, b2, ldb, buf)
		return
	}
	ztrsmSplit(s, ul, tA, d, m, k2, a2, lda, b2, ldb, buf)
	Implementation{}.Zgemm(blas.NoTrans, tA, m, k1, k2, -1, b2, ldb, off, lda, 1, b, ldb)
	ztrsmSplit(s, ul, tA, d, m, k1, a, lda, b, ldb, buf)
}

// ztrsmTransposed solves op(A)*X = B as Xᵀ*op(A)ᵀ = Bᵀ, or X*op(A) = B as
// op(A)ᵀ*Xᵀ = Bᵀ, so that the loops work along the longer dimension of B. If op
// conjugates A, it solves the conjugate system.
func ztrsmTransposed(s blas.Side, ul blas.Uplo, tA blas.Transpose, d blas.Diag, m, n int, a []complex128, lda int, b []complex128, ldb int, buf *zlevel3Buffer) {
	other := blas.Left
	if s == blas.Left {
		other = blas.Right
	}
	tA2 := blas.NoTrans
	if tA == blas.NoTrans {
		tA2 = blas.Trans
	}
	conj := tA == blas.ConjTrans
	const block = gemmPackedVectors
	// Divide the vectors, so that the copy stays in the cache.
	rows, cols := m, min(n, block)
	if s == blas.Right {
		rows, cols = min(m, block), n
	}
	buf.trans = growComplex128(buf.trans, rows*cols)
	for i := 0; i < m; i += rows {
		for j := 0; j < n; j += cols {
			mb, nb := min(rows, m-i), min(cols, n-j)
			sub, t := b[i*ldb+j:], buf.trans[:mb*nb]
			for r := range mb {
				for q, v := range sub[r*ldb : r*ldb+nb] {
					if conj {
						v = complex(real(v), -imag(v))
					}
					t[q*mb+r] = v
				}
			}
			ztrsmUnblocked(other, ul, tA2, d, nb, mb, 1, a, lda, t, mb)
			for r := range mb {
				row := sub[r*ldb : r*ldb+nb]
				for q := range row {
					v := t[q*mb+r]
					if conj {
						v = complex(real(v), -imag(v))
					}
					row[q] = v
				}
			}
		}
	}
}

// zmoderate reports whether no sum of products of elements of an m×n matrix can
// overflow.
func zmoderate(m, n int, a []complex128, lda int) bool {
	for i := range m {
		if !zmoderateRow(a[i*lda : i*lda+n]) {
			return false
		}
	}
	return true
}

func zmoderateRow(x []complex128) bool {
	return real(c128.DotcUnitary(x, x)) <= ztrsmModerate
}

func zscaleRows(m, n int, alpha complex128, b []complex128, ldb int) {
	for i := range m {
		c128.ScalUnitary(alpha, b[i*ldb:i*ldb+n])
	}
}
