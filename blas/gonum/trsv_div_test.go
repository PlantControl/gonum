// Copyright ©2026 The Gonum Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package gonum

import (
	"math/cmplx"
	"testing"

	"plantcontrol.org/v1/gonum/blas"
)

func TestZtrsvDivisionRange(t *testing.T) {
	testTrsvRange(t, impl.Ztrsv, impl.Ztbsv, impl.Ztpsv, 0x1p1023, 0x1p-1074)
}

func TestCtrsvDivisionRange(t *testing.T) {
	testTrsvRange(t, impl.Ctrsv, impl.Ctbsv, impl.Ctpsv, 0x1p127, 0x1p-149)
}

func testTrsvRange[T complex64 | complex128](t *testing.T,
	trsv func(blas.Uplo, blas.Transpose, blas.Diag, int, []T, int, []T, int),
	tbsv func(blas.Uplo, blas.Transpose, blas.Diag, int, int, []T, int, []T, int),
	tpsv func(blas.Uplo, blas.Transpose, blas.Diag, int, []T, []T, int),
	h, tiny T,
) {
	t.Helper()
	const pad = 3 - 5i
	conj := func(x T) T { return T(cmplx.Conj(complex128(x))) }
	for _, tc := range []struct{ d, x, off T }{
		{1 + 1i, h * (1 + 1i), -0.5i * h},
		{49 + 1i, h / 32 * (49 + 1i), -0.5i * (h / 32)},
		{tiny * (1 + 2i), tiny * (1 + 1i), tiny * 1i},
	} {
		want := T(exactTrsmDivision(complex128(tc.x), complex128(tc.d)))
		for _, u := range []blas.Uplo{blas.Upper, blas.Lower} {
			for _, trans := range []blas.Transpose{blas.NoTrans, blas.Trans, blas.ConjTrans} {
				d0, d1, off := tc.d, T(2), tc.off
				b0, b1 := tc.x+off, T(2)
				w0, w1 := want, T(1)
				if (u == blas.Upper) != (trans == blas.NoTrans) {
					d0, d1 = d1, d0
					b0, b1 = b1, b0
					w0, w1 = w1, w0
				}
				if trans == blas.ConjTrans {
					d0, d1, off = conj(d0), conj(d1), conj(off)
				}
				full := []T{d0, off, pad, pad, d1, pad}
				band := []T{d0, off, pad, d1, pad, pad}
				packed := []T{d0, off, d1}
				if u == blas.Lower {
					full = []T{d0, pad, pad, off, d1, pad}
					band = []T{pad, d0, pad, off, d1, pad}
				}
				for _, inc := range []int{1, 2, -2} {
					i, j := 0, inc
					if inc < 0 {
						i, j = -inc, 0
					}
					for _, kind := range []string{"trsv", "tbsv", "tpsv"} {
						x := [4]T{pad, pad, pad, pad}
						w := x
						x[i], x[j] = b0, b1
						w[i], w[j] = w0, w1
						switch kind {
						case "trsv":
							trsv(u, trans, blas.NonUnit, 2, full, 3, x[:], inc)
						case "tbsv":
							tbsv(u, trans, blas.NonUnit, 2, 1, band, 3, x[:], inc)
						case "tpsv":
							tpsv(u, trans, blas.NonUnit, 2, packed, x[:], inc)
						}
						if x != w {
							t.Errorf("%s %c%c inc=%d: got %v, want %v", kind, u, trans, inc, x, w)
						}
					}
				}
			}
		}
	}
}
