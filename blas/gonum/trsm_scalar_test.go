// Copyright ©2026 The Gonum Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package gonum

import (
	"math"
	"math/cmplx"
	"testing"

	"plantcontrol.org/v1/gonum/blas"
)

func TestDtrsmScalarRange(t *testing.T) {
	testTrsmRealScalar(t, impl.Dtrsm, 0x1p-1074, 0x1p-1024, 0x1p1023)
}

func TestStrsmScalarRange(t *testing.T) {
	testTrsmRealScalar(t, impl.Strsm, 0x1p-149, 0x1p-128, 0x1p127)
}

func TestZtrsmScalarRange(t *testing.T) {
	testTrsmComplexScalar(t, impl.Ztrsm, 0x1p-1074, 0x1p-1024, 0x1p1023)
}

func TestCtrsmScalarRange(t *testing.T) {
	testTrsmComplexScalar(t, impl.Ctrsm, 0x1p-149, 0x1p-128, 0x1p127)
}

type trsmSolve[T any] func(blas.Side, blas.Uplo, blas.Transpose, blas.Diag, int, int, T, []T, int, []T, int)

func testTrsmRealScalar[T float32 | float64](t *testing.T, solve trsmSolve[T], tiny, small, large T) {
	t.Helper()
	for _, tc := range []struct{ alpha, d, x, want T }{
		{tiny, tiny, 0.5, 0.5},
		{tiny, 2 * tiny, 0.5, 0.25},
		{small, small, 1, 1},
		{-small, 2 * small, 3, -1.5},
		{large, large, 2, 2},
		{large / 2, -large, 8, -4},
		{large, large, 3 * tiny, 3 * tiny},
	} {
		checkTrsmScalar(t, solve, nil, blas.NonUnit, tc.alpha, tc.d, tc.x, tc.want, false)
	}
	nan := T(math.NaN())
	checkTrsmScalar(t, solve, nil, blas.NonUnit, 0, nan, nan, 0, false)
	checkTrsmScalar(t, solve, nil, blas.Unit, -2, nan, 0.25, -0.5, false)
	checkTrsmScalar(t, solve, nil, blas.NonUnit, 1.3, -1.7, 0.31, 0, true)
}

func testTrsmComplexScalar[T complex64 | complex128](t *testing.T, solve trsmSolve[T], tiny, small, large T) {
	t.Helper()
	conj := func(x T) T { return T(cmplx.Conj(complex128(x))) }
	eps := large * tiny / 2
	v := (1 + eps) + (1-eps)*1i
	for _, tc := range []struct{ alpha, d, x, want T }{
		{tiny, tiny, 0.5 - 0.25i, 0.5 - 0.25i},
		{tiny, 2 * tiny, 0.5 + 0.25i, 0.25 + 0.125i},
		{small, small, 1, 1},
		{-small, 2 * small, 2 + 4i, -1 - 2i},
		{large, large, 4 - 2i, 4 - 2i},
		{large * (1 + 1i), large, 1 + 1i, 2i},
		{large * (1 - 1i), large * (1 + 1i), large * (1 + 1i), large * (1 - 1i)},
		{large * (1 + 1i), large * (1 - 1i), 1 + 1i, -1 + 1i},
		{large * (1 + 1i), large + tiny*1i, large / 2 * (1 + 1i), tiny + large*1i},
		// real(v²/(1-2iε)) = 4ε³/(1+4ε²).
		{large / 2 * v, 1 - 2i*eps, v, 2*(large*eps*eps*eps) + large*1i},
		{tiny, tiny * (1 + 1i), 0.5 + 0.5i, 0.5},
		{tiny * (1 + 1i), tiny * (1 - 1i), 0.5, 0.5i},
		{tiny * (1 + 1i), tiny * (1 + 1i), 0.5 + 0.25i, 0.5 + 0.25i},
	} {
		checkTrsmScalar(t, solve, conj, blas.NonUnit, tc.alpha, tc.d, tc.x, tc.want, false)
	}
	nan := T(complex(math.NaN(), math.NaN()))
	checkTrsmScalar(t, solve, conj, blas.NonUnit, 0, nan, nan, 0, false)
	checkTrsmScalar(t, solve, conj, blas.Unit, -2, nan, 0.25i, -0.5i, false)
	checkTrsmScalar(t, solve, conj, blas.NonUnit, 1.3+1.9i, -1.7+2.1i, 0.31-0.68i, 0, true)
	checkTrsmScalar(t, solve, conj, blas.NonUnit,
		-0.2234508928828287-0.8485852437290611i,
		-0.5217245451440697+0.2178919485406532i,
		-0.3453174367075924+0.03348748251686828i, 0, true)
}

func checkTrsmScalar[T float32 | float64 | complex64 | complex128](t *testing.T, solve trsmSolve[T], conj func(T) T, diag blas.Diag, alpha, d, x, want T, ordinary bool) {
	t.Helper()
	for _, side := range []blas.Side{blas.Left, blas.Right} {
		m, n := 1, 3
		if side == blas.Right {
			m, n = n, m
		}
		ldb := n + 2
		for _, uplo := range []blas.Uplo{blas.Upper, blas.Lower} {
			for _, trans := range []blas.Transpose{blas.NoTrans, blas.Trans, blas.ConjTrans} {
				v := d
				if trans == blas.ConjTrans && conj != nil {
					v = conj(d)
				}
				if ordinary {
					// Use the nonscalar traversal for architecture-dependent rounding.
					ref := []T{x, x, x, x}
					solve(side, uplo, trans, diag, 2, 2, alpha, []T{v, 0, 0, v}, 2, ref, 2)
					want = ref[0]
				}
				b := make([]T, m*ldb)
				for i := range b {
					b[i] = 17
					if i%ldb < n {
						b[i] = x
					}
				}
				solve(side, uplo, trans, diag, m, n, alpha, []T{v}, 3, b, ldb)
				for i, got := range b {
					w := want
					if i%ldb >= n {
						w = 17
					}
					if got != w {
						t.Fatalf("%c%c%c%c: (%v * %v) / %v: b[%d]=%v, want %v", side, uplo, trans, diag, alpha, x, d, i, got, w)
					}
				}
			}
		}
	}
}
