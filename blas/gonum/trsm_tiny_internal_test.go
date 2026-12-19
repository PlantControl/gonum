// Copyright ©2026 The Gonum Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package gonum

import (
	"testing"

	"plantcontrol.org/v1/gonum/blas"
)

func TestDtrsmLeftTinyDiagonal(t *testing.T) {
	testTrsmLeftTinyDiagonal(t, 0x1p-1024, impl.Dtrsm)
}

func TestStrsmLeftTinyDiagonal(t *testing.T) {
	testTrsmLeftTinyDiagonal(t, 0x1p-128, impl.Strsm)
}

func testTrsmLeftTinyDiagonal[T float32 | float64](t *testing.T, tiny T, trsm func(blas.Side, blas.Uplo, blas.Transpose, blas.Diag, int, int, T, []T, int, []T, int)) {
	t.Helper()
	for _, size := range [][2]int{{1, 2}, {3, 1}, {129, 17}} {
		m, n := size[0], size[1]
		lda, ldb := m+2, n+3
		for _, ul := range []blas.Uplo{blas.Upper, blas.Lower} {
			for _, trans := range []blas.Transpose{blas.NoTrans, blas.Trans, blas.ConjTrans} {
				a := make([]T, (m-1)*lda+m)
				b := make([]T, (m-1)*ldb+n)
				want := make([]T, len(b))
				for i := range m {
					a[i*lda+i] = 1
				}
				for k := range b {
					if k%ldb >= n {
						b[k], want[k] = 7, 7
					}
				}
				// Couple the first solved row to the last, across blocks for large m.
				src, dst := 0, m-1
				if ul == blas.Upper && trans == blas.NoTrans || ul == blas.Lower && trans != blas.NoTrans {
					src, dst = dst, src
				}
				a[src*lda+src] = tiny
				if m > 1 {
					if ul == blas.Upper {
						a[m-1] = -2
					} else {
						a[(m-1)*lda] = -2
					}
				}
				for j := 0; j < n; j += 2 {
					b[src*ldb+j], want[src*ldb+j] = tiny, 1
					if m > 1 {
						want[dst*ldb+j] = 2
					}
				}
				trsm(blas.Left, ul, trans, blas.NonUnit, m, n, 1, a, lda, b, ldb)
				for k, got := range b {
					if got != want[k] {
						t.Errorf("%dx%d %c/%c at (%d,%d): got %g want %g", m, n, ul, trans, k/ldb, k%ldb, got, want[k])
						break
					}
				}
			}
		}
	}
}
